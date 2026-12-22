"""Move Dictate's clips to a private Hugging Face bucket, then free the local disk space.

A local WAV is deleted only after the bucket reports a file with the same content hash.
Dictate's menu runs this as a separate process; it also works from a terminal.

Set up:     .venv/bin/python sync_captures.py --setup dictate-captures
Sync:       .venv/bin/python sync_captures.py
Preview:    .venv/bin/python sync_captures.py --dry-run
Old clips:  .venv/bin/python sync_captures.py --include-old [--dry-run]
Self-check: .venv/bin/python sync_captures.py --check

After a sync the bucket holds the only copy, and buckets keep no old versions.
"""

import argparse
import fcntl
import hashlib
import json
import os
import re
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import soundfile as sf

HERE = Path(__file__).parent
CAPTURE_DIR = HERE / "captures"
CAPTURE_LOG = HERE / "captures.jsonl"
BUCKET_FILE = HERE / "sync_bucket.txt"    # gitignored: the id contains the account name
STATE_FILE = HERE / "sync_state.json"
LOCK_FILE = HERE / "sync.lock"
RECORD_RATE = 48000       # what Dictate records at; anything else predates the archive
BATCH = 20
UNLOGGED_AFTER = 15 * 60  # a newer clip without a row may still be transcribing


def read_rows(log_path: Path) -> dict[str, dict]:
    """Log rows by clip name. Skips a line cut short by a crash or a write in progress."""
    rows: dict[str, dict] = {}
    if log_path.exists():
        with log_path.open(encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if isinstance(row, dict) and row.get("wav"):
                    rows[row["wav"]] = row
    return rows


def pending(capture_dir: Path, log_path: Path, now: float,
            old: bool = False) -> list[tuple[Path, dict]]:
    """Finished clips waiting to be synced, oldest first, each with its log row.

    `old` selects the clips from before 48kHz recording instead of the current ones.
    """
    rows, found = read_rows(log_path), []
    for wav in capture_dir.glob("*.wav"):
        try:
            is_old, saved = sf.info(wav).samplerate != RECORD_RATE, wav.stat().st_mtime
        except (OSError, sf.LibsndfileError):
            continue                       # still being written, or just deleted by a sync
        if is_old != old:
            continue
        row = rows.get(wav.name)
        if row is None:
            if not old and (wav.name.startswith("once-") or now - saved < UNLOGGED_AFTER):
                continue                   # a mic test, or not transcribed yet
            row = {"wav": wav.name, "status": "unlogged"}
        found.append((saved, wav, row))
    return [(wav, row) for _, wav, row in sorted(found, key=lambda item: (item[0], item[1].name))]


def month_of(wav: Path) -> str:
    """YYYY-MM from the clip's name, or from its modified time if the name has no date."""
    match = re.search(r"(\d{4})(\d{2})\d{2}-\d{6}", wav.name)
    if match:
        return f"{match[1]}-{match[2]}"
    return time.strftime("%Y-%m", time.localtime(wav.stat().st_mtime))


def manifest_of(clips: list[tuple[Path, dict]]) -> bytes:
    """One JSON file describing every old clip, readable without opening the audio."""
    entries = []
    for wav, row in clips:
        info = sf.info(wav)
        entries.append({
            "wav": wav.name, "seconds": round(info.duration, 2), "sample_rate": info.samplerate,
            "recorded": row.get("timestamp") or time.strftime(
                "%Y-%m-%d %H:%M:%S", time.localtime(wav.stat().st_mtime)),
            "model": row.get("model"), "mode": row.get("mode"), "text": row.get("text")})
    about = "Dictate clips from before 48kHz recording: the user's own voice, 16kHz mono."
    return json.dumps({"about": about, "count": len(entries), "clips": entries},
                      indent=1, ensure_ascii=False).encode()


def sync(api, bucket: str, capture_dir: Path, log_path: Path, hash_file: Callable[[Path], str],
         now: float, old: bool = False) -> dict:
    """Upload, confirm, then delete, one batch at a time. Never raises: whatever is not
    confirmed stays on disk, and running it again picks up where it stopped."""
    clips = pending(capture_dir, log_path, now, old)
    done = {"uploaded": 0, "kept": len(clips), "bytes": 0, "error": None}
    try:
        if api.bucket_info(bucket).private is not True:
            raise RuntimeError("the bucket is not private, nothing was uploaded")
        if old and clips:
            listing = manifest_of(clips)
            # Named by content: a second run after a failure lists fewer clips, and must not
            # replace the first list.
            path = f"legacy/manifest-{hashlib.sha256(listing).hexdigest()[:8]}.json"
            api.batch_bucket_files(bucket, add=[(listing, path)])
            stored = {f.path: f for f in api.get_bucket_paths_info(bucket, [path])}
            if path not in stored or stored[path].size != len(listing):
                raise RuntimeError("the list of old clips did not arrive, nothing was deleted")
        for start in range(0, len(clips), BATCH):
            batch = []
            for wav, row in clips[start:start + BATCH]:
                digest = hash_file(wav)
                # The hash in the name keeps two clips with the same clock time apart.
                base = f"{'legacy' if old else month_of(wav)}/{wav.stem}-{digest[:8]}"
                batch.append((wav, digest, base, json.dumps(row).encode()))
            api.batch_bucket_files(bucket, add=[
                pair for wav, _, base, row in batch
                for pair in ((str(wav), f"{base}.wav"), (row, f"{base}.json"))])
            stored = {f.path: f for f in api.get_bucket_paths_info(
                bucket, [base + end for _, _, base, _ in batch for end in (".wav", ".json")])}
            for wav, digest, base, row in batch:
                audio, notes = stored.get(f"{base}.wav"), stored.get(f"{base}.json")
                if audio is None or audio.xet_hash != digest or notes is None \
                        or notes.size != len(row):
                    done["error"] = "some clips could not be confirmed in the bucket"
                    continue
                size = wav.stat().st_size
                wav.unlink()
                done["uploaded"] += 1
                done["kept"] -= 1
                done["bytes"] += size
    except Exception as exc:
        done["error"] = f"{type(exc).__name__}: {exc}"
    return done


def content_hash(path: Path) -> str:
    """The same hash Hugging Face stores for a bucket file."""
    import hf_xet
    return hf_xet.hash_files([str(path)])[0].hash


def setup(name: str) -> None:
    """Create the private bucket, or reuse it, and remember its id on this Mac only."""
    from huggingface_hub import HfApi
    api = HfApi()
    bucket = name if "/" in name else f"{api.whoami()['name']}/{name}"
    api.create_bucket(bucket, private=True, exist_ok=True)
    if api.bucket_info(bucket).private is not True:
        raise SystemExit("that bucket already exists and is not private, so it was not used")
    BUCKET_FILE.write_text(bucket + "\n")
    print("private bucket ready")


def check() -> None:
    """Sync against a fake bucket that can fail in every way that would cost a recording."""
    import numpy as np

    class FakeApi:
        def __init__(self) -> None:
            self.files: dict[str, bytes] = {}
            self.private, self.uploads, self.fail_on = True, 0, None
            self.corrupt = self.drop = None      # part of a path to damage or lose

        def bucket_info(self, bucket: str) -> SimpleNamespace:
            return SimpleNamespace(private=self.private)

        def batch_bucket_files(self, bucket: str, add: list) -> None:
            self.uploads += 1
            if self.uploads == self.fail_on:
                raise ConnectionError("network down")
            for source, path in add:
                self.files[path] = source if isinstance(source, bytes) else Path(source).read_bytes()

        def get_bucket_paths_info(self, bucket: str, paths: list[str]) -> list:
            out = []
            for path in paths:
                data = self.files.get(path)
                if data is None or (self.drop and self.drop in path):
                    continue
                if self.corrupt and self.corrupt in path:
                    data = b"damaged"
                out.append(SimpleNamespace(path=path, size=len(data), xet_hash=digest(data)))
            return out

    def digest(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    now = time.time()
    with tempfile.TemporaryDirectory() as folder:
        clips, log = Path(folder) / "captures", Path(folder) / "log.jsonl"
        clips.mkdir()

        def clip(name: str, value: int = 0, rate: int = RECORD_RATE, age: float = 0,
                 logged: bool = True) -> Path:
            path = clips / name
            sf.write(path, np.full(480, value, "int16"), rate)
            os.utime(path, (now - age, now - age))
            if logged:
                with log.open("a") as f:
                    f.write(json.dumps({"wav": name, "text": f"said {value}"}) + "\n")
            return path

        def reset() -> FakeApi:
            for path in clips.iterdir():
                path.unlink()
            log.write_text("")
            return FakeApi()

        def run(api: FakeApi, old: bool = False) -> dict:
            return sync(api, "me/b", clips, log, lambda p: digest(p.read_bytes()), now, old)

        # Success: both files arrive under the month, the WAV goes, the log is untouched.
        api = reset()
        path = clip("live-20261222-101500.wav", 7)
        audio, before = path.read_bytes(), log.read_bytes()
        done = run(api)
        base = f"2026-12/live-20261222-101500-{digest(audio)[:8]}"
        assert set(api.files) == {f"{base}.wav", f"{base}.json"}, api.files.keys()
        assert api.files[f"{base}.wav"] == audio
        assert json.loads(api.files[f"{base}.json"])["text"] == "said 7"
        assert done == {"uploaded": 1, "kept": 0, "bytes": len(audio), "error": None}, done
        assert not path.exists() and log.read_bytes() == before

        # The same clock time again, after the first was synced away: both survive.
        clip("live-20261222-101500.wav", 8)
        assert run(api)["error"] is None
        assert sum(p.endswith(".wav") for p in api.files) == 2

        # The network drops on the second batch: only confirmed clips go, and a retry finishes.
        api = reset()
        for n in range(25):
            clip(f"20261222-1016{n:02}.wav", n, age=100 - n)
        api.fail_on = 2
        done = run(api)
        assert (done["uploaded"], done["kept"]) == (20, 5) and "network down" in done["error"], done
        assert len(list(clips.iterdir())) == 5
        done = run(api)
        assert (done["uploaded"], done["kept"], done["error"]) == (5, 0, None), done

        # Anything short of confirmed keeps the local clip, and does not hold up the others.
        for fault, ending in (("corrupt", ".wav"), ("drop", ".wav"), ("drop", ".json"),
                              ("corrupt", ".json")):
            api = reset()
            bad, good = clip("20261222-101700.wav", 1), clip("20261222-101800.wav", 2)
            setattr(api, fault, f"101700-{digest(bad.read_bytes())[:8]}{ending}")
            done = run(api)
            assert bad.exists() and not good.exists(), (fault, ending)
            assert (done["uploaded"], done["kept"]) == (1, 1) and done["error"], done

        # A public bucket gets nothing.
        api = reset()
        path = clip("20261222-101900.wav")
        api.private = False
        done = run(api)
        assert not api.files and path.exists() and "not private" in done["error"], done

        # What counts as ready.
        reset()
        clip("20260814-120000.wav", rate=16000)
        clip("once-20261222-120000.wav", age=9999, logged=False)
        clip("20261222-120100.wav", age=60, logged=False)
        clip("20261222-120200.wav", age=1200, logged=False)
        clip("20261222-120300.wav", age=30)
        (clips / "20261222-120400.wav").write_bytes(b"RIFF")          # still being written
        with log.open("a") as f:
            f.write('{"wav": "20261222-1201')                          # a write cut short
        ready = pending(clips, log, now)
        assert [w.name for w, _ in ready] == ["20261222-120200.wav", "20261222-120300.wav"], ready
        assert ready[0][1] == {"wav": "20261222-120200.wav", "status": "unlogged"}

        # Old clips: listed in a manifest, which must arrive before anything is deleted.
        api = reset()
        clip("20260814-120000.wav", 3, rate=16000)
        clip("once-20260813-120000.wav", 4, rate=16000, logged=False)
        new = clip("20261222-120000.wav", 5)
        api.drop = "legacy/manifest"
        assert run(api, old=True)["uploaded"] == 0 and len(list(clips.iterdir())) == 3
        api.drop = None
        done = run(api, old=True)
        assert (done["uploaded"], done["error"]) == (2, None) and new.exists(), done
        listing, = [json.loads(v) for k, v in api.files.items() if "manifest" in k]
        assert listing["count"] == 2 and listing["clips"][0]["sample_rate"] == 16000
        assert {c["text"] for c in listing["clips"]} == {"said 3", None}
        assert all(k.startswith("legacy/") for k in api.files)

        # Interrupted part way, then run again: the first, complete list is still there.
        api = reset()
        for n in range(25):
            clip(f"20260814-1200{n:02}.wav", n, rate=16000, age=100 - n)
        api.fail_on = 3        # manifest, first batch, then the network drops
        assert run(api, old=True)["uploaded"] == 20
        assert run(api, old=True)["uploaded"] == 5
        assert sorted(json.loads(v)["count"] for k, v in api.files.items()
                      if "manifest" in k) == [5, 25]
    print("sync checks passed")


def main() -> int:
    parser = argparse.ArgumentParser(description="Move Dictate's clips to a private bucket.")
    parser.add_argument("--setup", metavar="NAME", help="create the private bucket")
    parser.add_argument("--include-old", action="store_true",
                        help="upload the clips from before 48kHz recording instead")
    parser.add_argument("--dry-run", action="store_true", help="list what would be uploaded")
    parser.add_argument("--check", action="store_true", help="test against a fake bucket")
    args = parser.parse_args()
    if args.check:
        check()
        return 0
    if args.setup:
        setup(args.setup)
        return 0
    if args.dry_run:
        clips = pending(CAPTURE_DIR, CAPTURE_LOG, time.time(), args.include_old)
        for wav, row in clips:
            print(f"{wav.name}  {wav.stat().st_size / 1e6:.2f}MB  {row.get('status', 'logged')}")
        print(f"{len(clips)} clips, {sum(w.stat().st_size for w, _ in clips) / 1e6:.1f}MB")
        return 0

    with LOCK_FILE.open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(json.dumps({"uploaded": 0, "error": "a sync is already running"}))
            return 1
        if not BUCKET_FILE.exists():
            print(json.dumps({"uploaded": 0, "error": "not set up: run --setup NAME first"}))
            return 1
        os.nice(10)     # dictation comes first
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")   # keep Dictate's log readable
        from huggingface_hub import HfApi
        done = sync(HfApi(), BUCKET_FILE.read_text().strip(), CAPTURE_DIR, CAPTURE_LOG,
                    content_hash, time.time(), args.include_old)
        if done["error"] is None:
            STATE_FILE.write_text(json.dumps(
                {"last_synced": time.time(), "uploaded": done["uploaded"]}))
        print(json.dumps(done))
        return 1 if done["error"] else 0


if __name__ == "__main__":
    sys.exit(main())
