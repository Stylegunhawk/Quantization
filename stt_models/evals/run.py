"""Transcribe a folder of clips with one model and record speed, CPU, memory and text.

    python evals/run.py --model "Parakeet 0.6B" --clips evals/data --label parakeet
    python evals/run.py --model mlx-community/Qwen3-ASR-1.7B-4bit --clips captures

--model takes a name from Dictate's menu, or any Hugging Face repo mlx-audio can load. One model
per process, and a lock stops two runs at once: two loaded models can exhaust a small machine.
Writes evals/results/<date>-<time>_<label>.jsonl for score.py, and beside it a .summary.json once
every clip is done. They hold transcripts and local paths, so git ignores them. Runs wherever MLX does (macOS, Linux). See README.md.
"""

import argparse
import ast
import ctypes
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from importlib.metadata import version
from pathlib import Path

import psutil

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
MB = 1024 * 1024


def dictate_settings() -> dict:
    """Dictate's model list and decoding settings, read from its source. Importing it would need
    PyObjC, which exists only on macOS."""
    wanted = {"MODELS", "LANGUAGE", "LIVE_LANGUAGE", "LIVE_ACS"}
    found = {}
    for node in ast.parse((HERE.parent / "dictate_app.py").read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) in wanted:
            found[node.targets[0].id] = ast.literal_eval(node.value)
    assert found.keys() == wanted, f"dictate_app.py no longer defines {wanted - found.keys()}"
    return found


def footprint_mb() -> float:
    """What the OS charges this process. RSS misses Metal buffers on macOS, so ask the kernel."""
    if platform.system() != "Darwin":
        return psutil.Process().memory_info().rss / MB
    info = (ctypes.c_uint64 * 64)()
    ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage(os.getpid(), 0, ctypes.byref(info))
    return info[9] / MB      # rusage_info_v0.ri_phys_footprint, after a 16-byte uuid


class MemoryGuard(threading.Thread):
    """Track the highest footprint, and end the run before it takes the whole machine down."""

    def __init__(self, limit_mb: float) -> None:
        super().__init__(daemon=True)
        self.limit_mb, self.peak_mb, self.clip = limit_mb, 0.0, "load"
        self.lock = threading.Lock()

    def run(self) -> None:
        while True:
            with self.lock:
                self.peak_mb = max(self.peak_mb, footprint_mb())
            if self.peak_mb > self.limit_mb:
                print(f"STOPPED at the {self.limit_mb:.0f} MiB limit on {self.clip}", flush=True)
                os._exit(3)
            time.sleep(0.02)

    def restart(self, clip: str) -> float:
        """Begin a new peak for `clip`; return the last one."""
        with self.lock:
            last, self.peak_mb, self.clip = self.peak_mb, footprint_mb(), clip
        return last


def take_lock():
    """Hold the returned file for as long as the model is loaded."""
    for process in psutil.process_iter(["cmdline"]):
        if any(part.endswith("dictate_app.py") for part in process.info["cmdline"] or []):
            raise SystemExit("Dictate is running and has a model loaded. Quit it first.")
    handle = open(Path(tempfile.gettempdir()) / "stt-evals.lock", "w")
    try:
        import fcntl
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except ImportError:
        pass                 # Windows: no lock
    except OSError:
        raise SystemExit("Another evaluation is running. One model at a time.")
    return handle


def load(repo: str, precision: str):
    """Load a model, converting each weight as it is read, so a full-size copy never exists."""
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_audio.stt.utils import load_model

    model = load_model(repo, lazy=True)
    if precision != "native":
        if any(value.dtype == mx.uint32 for _, value in tree_flatten(model.parameters())):
            raise SystemExit(f"{repo} is already quantized; use --precision native")
        model.set_dtype(getattr(mx, precision))
    mx.eval(model.parameters())
    return model


def convert_features(model) -> None:
    """Convert finished audio features to the precision of the weights, whatever they were computed
    in. Computing them in float16 overflows. Only for models built like Parakeet."""
    import mlx.core as mx
    from mlx.utils import tree_flatten

    module = sys.modules[type(model).__module__]
    if not hasattr(module, "log_mel_spectrogram"):
        raise SystemExit("--features is not supported for this model")
    target = tree_flatten(model.parameters())[0][1].dtype
    original = module.log_mel_spectrogram
    module.log_mel_spectrogram = lambda audio, *args: original(audio, *args).astype(target)


def watch_encoder(model, seen: dict) -> None:
    """Record the precision the maths really ran in, and any NaN or infinity. Weights alone don't
    tell: 16-bit weights fed another 16-bit type are silently computed in 32-bit. Models that never
    call their encoder as a whole (Nemotron) leave this empty, which is reported as not checked."""
    import mlx.core as mx

    encoder = getattr(model, "encoder", None) or getattr(model, "audio_tower", None)
    if encoder is None:
        return
    original = type(encoder).__call__

    def call(self, *args, **kwargs):
        out = original(self, *args, **kwargs)
        first = out[0] if isinstance(out, tuple) else out
        if isinstance(first, mx.array):
            seen["dtypes"].add(str(first.dtype).split(".")[-1])
            seen["bad"] += not mx.all(mx.isfinite(first)).item()
        return out

    type(encoder).__call__ = call


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--clips", required=True, type=Path, help="folder of .wav files")
    parser.add_argument("--label", help="name for this run; default is the model and precision")
    parser.add_argument("--precision", default="native",
                        choices=["native", "float32", "float16", "bfloat16"])
    parser.add_argument("--features", choices=["model", "native", "float32"], default="model",
                        help="with --precision: compute audio features in that precision, or as "
                             "the unconverted model does, or in float32; the last two are then "
                             "converted")
    parser.add_argument("--vocab", type=Path, help="vocab.txt, given to models that take a prompt")
    parser.add_argument("--every", type=int, default=1, help="use every Nth clip")
    parser.add_argument("--max-seconds", type=float, default=float("inf"))
    parser.add_argument("--idle-minutes", type=float, default=0,
                        help="also time the first clip again after this long unused")
    parser.add_argument("--max-mb", type=float, default=psutil.virtual_memory().total / MB * 0.7)
    args = parser.parse_args()

    settings = dictate_settings()
    repo, mode = settings["MODELS"].get(args.model, (args.model, "batch"))
    options = {"language": settings["LANGUAGE"]}
    if mode == "live":       # what Dictate streams with; generate() gives the same tokens
        options = {"language": settings["LIVE_LANGUAGE"], "att_context_size": settings["LIVE_ACS"]}
    if args.vocab:
        lines = (line.split("#")[0].split(":")[0].strip()
                 for line in args.vocab.read_text(encoding="utf-8").splitlines())
        options["system_prompt"] = ", ".join(term for term in lines if term)

    import soundfile as sf
    clips = [c for c in sorted(args.clips.glob("*.wav"))
             if sf.info(c).duration <= args.max_seconds][::args.every]
    if not clips:
        raise SystemExit(f"no .wav files to use in {args.clips}")

    lock = take_lock()       # before MLX is imported, and held until exit
    import mlx.core as mx
    from mlx_audio.stt.generate import generate_transcription
    from mlx_audio.stt.utils import load_audio

    from metrics import measure, measure_load

    if args.precision != "native" and args.features != "native":
        # dropped by models whose generate() takes no dtype
        options["dtype"] = mx.float32 if args.features == "float32" else getattr(mx, args.precision)
    elif args.precision == "native" and args.features != "model":
        parser.error("--features needs --precision")
    started, swap_before = time.strftime("%Y-%m-%d %H:%M:%S"), psutil.swap_memory().used / MB
    guard = MemoryGuard(args.max_mb)
    guard.start()
    model, loading = measure_load(lambda: load(repo, args.precision))
    load_peak_mb = guard.restart("warm-up")
    if args.features != "model":
        convert_features(model)
    seen = {"dtypes": set(), "bad": 0}
    watch_encoder(model, seen)

    label = args.label or f"{repo.split('/')[-1]}-{args.precision}"
    out = HERE / "results" / f"{time.strftime('%Y-%m-%d-%H%M%S')}_{label}.jsonl"
    out.parent.mkdir(exist_ok=True)

    with tempfile.TemporaryDirectory() as scratch:
        def transcribe(audio):
            return generate_transcription(model=model, audio=audio, format="txt", verbose=False,
                                          output_path=str(Path(scratch) / "text"), **options)

        # The first call compiles GPU kernels and would make whichever clip came first look slow.
        first = load_audio(str(clips[0]), 16000)
        transcribe(first)
        mx.clear_cache()
        idle_mb = footprint_mb()
        if args.precision != "native" and seen["dtypes"] - {args.precision}:
            raise SystemExit(f"asked for {args.precision}, but the maths ran in "
                             f"{sorted(seen['dtypes'])}: this would not test that precision")

        rows = []
        with out.open("x", encoding="utf-8") as log:
            for clip in clips:
                audio = load_audio(str(clip), 16000)
                mx.eval(audio)
                guard.restart(clip.name)
                result, cost = measure(lambda: transcribe(audio))
                mx.clear_cache()
                rows.append({
                    "wav": clip.name, "text": result.text.strip(),
                    "audio_s": round(audio.shape[0] / 16000, 2), "latency_s": cost["latency_s"],
                    "cpu_pct": cost["cpu_pct"], "mlx_peak_mb": cost["mlx_peak_mb"],
                    "footprint_peak_mb": round(guard.peak_mb),
                    "swap_delta_mb": cost["swap_delta_mb"]})
                log.write(json.dumps(rows[-1], ensure_ascii=False) + "\n")
                log.flush()

        after_idle = None
        if args.idle_minutes:
            time.sleep(args.idle_minutes * 60)
            after_idle = measure(lambda: transcribe(first))[1]["latency_s"]

    waits = sorted(row["latency_s"] for row in rows)
    def git(*command: str) -> str:
        return subprocess.run(["git", "-C", str(HERE.parent), *command],
                              capture_output=True, text=True).stdout.strip()

    # Only changes in this folder can affect the result, not the rest of the repo.
    commit = git("rev-parse", "--short", "HEAD") + "-dirty" * bool(git("status", "--short", "."))
    checked = bool(seen["dtypes"])
    summary = json.dumps({
        "label": label, "model": repo, "clips": len(rows), "started": started,
        "arguments": {name: str(value) for name, value in vars(args).items()},
        "machine": f"{platform.platform()} {platform.machine()}, "
                   f"{psutil.virtual_memory().total / MB / 1024:.0f} GB",
        "versions": {name: version(name) for name in ("mlx", "mlx-audio")}, "commit": commit,
        "maths_dtype": sorted(seen["dtypes"]) if checked else "not checked",
        "non_finite": seen["bad"] if checked else "not checked",
        "load_s": loading["load_s"], "load_peak_mb": round(load_peak_mb), "idle_mb": round(idle_mb),
        "limit_mb": round(args.max_mb), "swap_before_mb": round(swap_before),
        "swap_after_mb": round(psutil.swap_memory().used / MB),
        "peak_mb": max(row["footprint_peak_mb"] for row in rows),
        "median_s": statistics.median(waits), "p95_s": waits[int(0.95 * (len(waits) - 1))],
        "rtf": round(sum(waits) / sum(row["audio_s"] for row in rows), 4),
        "cpu_pct": round(statistics.mean(row["cpu_pct"] for row in rows)),
        "first_clip_s": rows[0]["latency_s"], "first_clip_after_idle_s": after_idle,
        "results": out.name}, indent=2)
    out.with_suffix(".summary.json").write_text(summary, encoding="utf-8")
    print(summary)
    lock.close()


if __name__ == "__main__":
    main()
