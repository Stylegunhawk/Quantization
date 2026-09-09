#!/usr/bin/env python
"""Rebuild a full Qwen3-TTS checkpoint from the frozen base + a 95MB LoRA adapter.

WHY THIS EXISTS
    Training changes exactly two things: the LoRA adapter (23.8M params, ~95MB fp32)
    and one row of codec_embedding (row 3000, the speaker identity, 4KB). The other
    905.8M params are frozen. So the adapter repo holds everything a run produced,
    and this script turns it back into the 4.1GB checkpoint gen.py expects.

    A Colab VM recycle on 2026-09-08 destroyed four 4.1GB checkpoints mid-session and
    cost a full 50-minute run. Re-downloading 95MB costs about a minute.

WHY THE SPEAKER ROW IS A SEPARATE FILE
    LoraConfig targets only q/k/v/o and gate/up/down projections, so codec_embedding
    is NOT a LoRA target. sft_12hz.py writes the speaker vector straight into the
    frozen base weight at save time. base + adapter alone rebuilds a model whose row
    3000 is still the base's (norm 0.0151, effectively zero) and generate_custom_voice
    then produces garbage. The 4KB speaker_embedding.safetensors is not optional.

USAGE
    python rebuild_checkpoint.py --epoch 11 --out ./ckpt-11
    python gen.py ./ckpt-11 --fp32 --text "whatever you want to hear"

    --epoch      which checkpoint-epoch-N to pull from ADAPTER_REPO
    --out        where to write the rebuilt checkpoint (needs ~4.2GB free)
    --repo       override ADAPTER_REPO
    --speaker    speaker name to register (default: $SPEAKER, else "myvoice")
    --arm        which trim A/B arm to pull (default: $ARM). Adapters are pushed
                 to {arm}/checkpoint-epoch-N/, so with both arms present this is
                 required -- otherwise the wrong arm rebuilds silently.

WHERE TO RUN IT
    Colab is the practical choice: peft, librosa and transformers<5 are already there
    and generation is GPU-fast. Locally this needs its own venv -- tts_models/.venv
    has transformers 5.12.1 (qwen_tts needs <5) and no peft or librosa, and it is the
    interpreter Kokoro Speak runs on, so do NOT change it. See --check.
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

REQUIRED = {
    "torch": "torch",
    "transformers": "transformers<5   (qwen_tts breaks on 5.x -- see upstream PR #157)",
    "peft": "peft",
    "safetensors": "safetensors",
    "librosa": "librosa   (imported by qwen_tts.inference.qwen3_tts_model)",
    "huggingface_hub": "huggingface_hub",
}


def check_deps() -> list[str]:
    """Return a list of human-readable missing/incompatible dependencies."""
    import importlib.util

    bad = []
    for mod, hint in REQUIRED.items():
        if importlib.util.find_spec(mod) is None:
            bad.append(f"missing: {hint}")
    if importlib.util.find_spec("transformers") is not None:
        import transformers

        if int(transformers.__version__.split(".")[0]) >= 5:
            bad.append(
                f"transformers {transformers.__version__} is too new; "
                "qwen_tts needs <5 (upstream PR #157)"
            )
    return bad


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epoch", type=int, required="--check" not in sys.argv)
    ap.add_argument("--out", default=None)
    ap.add_argument("--repo", default=os.environ.get("ADAPTER_REPO"))
    ap.add_argument("--base", default="Qwen/Qwen3-TTS-12Hz-0.6B-Base")
    ap.add_argument("--speaker", default=os.environ.get("SPEAKER", "myvoice"))
    ap.add_argument("--arm", default=os.environ.get("ARM"),
                    help="trim A/B arm the adapter was pushed under "
                         "(untrimmed|trimmed). Auto-detected when unambiguous.")
    ap.add_argument("--check", action="store_true",
                    help="report dependency status and exit")
    a = ap.parse_args()

    bad = check_deps()
    if a.check:
        print("dependencies OK" if not bad else "\n".join("  " + b for b in bad))
        raise SystemExit(0 if not bad else 1)
    if bad:
        raise SystemExit(
            "cannot rebuild here:\n" + "\n".join("  " + b for b in bad) +
            "\n\nRun this in Colab, or make a dedicated venv for it. Do NOT install\n"
            "into tts_models/.venv -- Kokoro Speak runs on that interpreter."
        )
    if not a.repo:
        raise SystemExit("set --repo or the ADAPTER_REPO env var")

    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from safetensors.torch import load_file, save_file

    out = Path(a.out or f"./ckpt-{a.epoch}")

    # The trim A/B namespaces adapters by arm, so a checkpoint lives at
    # {arm}/checkpoint-epoch-N/ and no longer at checkpoint-epoch-N/. Both
    # layouts are accepted: runs pushed before the A/B have no prefix, and
    # guessing wrong here downloads nothing and fails 4GB later.
    import re

    from huggingface_hub import list_repo_files

    pat = re.compile(rf"^(?:(?P<arm>[^/]+)/)?checkpoint-epoch-{a.epoch}/")
    arms = {m.group("arm") for f in list_repo_files(a.repo)
            if (m := pat.match(f))}
    if not arms:
        raise SystemExit(f"no checkpoint-epoch-{a.epoch}/ in {a.repo}")
    if a.arm is not None and a.arm not in arms:
        raise SystemExit(
            f"--arm {a.arm!r} not found for epoch {a.epoch} in {a.repo}\n"
            f"available: {', '.join(sorted(x or '(no arm prefix)' for x in arms))}")
    if a.arm is None and len(arms) > 1:
        raise SystemExit(
            f"epoch {a.epoch} exists under several arms in {a.repo}: "
            f"{', '.join(sorted(x or '(no arm prefix)' for x in arms))}\n"
            "pass --arm to say which, or the two arms of the A/B would be mixed up.")
    arm = a.arm if a.arm is not None else next(iter(arms))
    sub = f"{arm}/checkpoint-epoch-{a.epoch}" if arm else f"checkpoint-epoch-{a.epoch}"
    print(f"arm     {arm or '(no arm prefix)'}")

    print(f"base    {a.base}")
    base = snapshot_download(a.base)
    print(f"adapter {a.repo}/{sub}")
    adir = Path(snapshot_download(a.repo, allow_patterns=f"{sub}/*")) / sub
    spk_file = adir / "speaker_embedding.safetensors"
    if not spk_file.exists():
        raise SystemExit(
            f"{spk_file} is missing.\n"
            "Without it row 3000 stays at the base value and the rebuilt checkpoint\n"
            "cannot speak in the fine-tuned voice. It is written by patch (j); a\n"
            "checkpoint pushed before that patch existed will not have it."
        )

    # Copy the base snapshot, skipping the weight file we are about to replace.
    if out.exists():
        shutil.rmtree(out)
    _skip = lambda d, names: (["model.safetensors"]
                              if os.path.abspath(d) == os.path.abspath(base) else [])
    shutil.copytree(base, out, ignore=_skip)

    # config.json: mark it CustomVoice and register the speaker, exactly as
    # sft_12hz.py does at save time.
    cfg = json.loads((Path(base) / "config.json").read_text())
    cfg["tts_model_type"] = "custom_voice"
    tc = cfg.get("talker_config", {})
    # .lower() BOTH keys. Upstream registers the name verbatim but generation
    # looks it up case-folded (modeling_qwen3_tts.py:2090, `speaker.lower() not
    # in ...spk_id`), so a capitalised name yields a checkpoint that loads,
    # prints its speaker, and raises NotImplementedError on every generate.
    # Measured with SPEAKER=Sid; sft_12hz.py:136 has the same defect.
    tc["spk_id"] = {a.speaker.lower(): 3000}
    tc["spk_is_dialect"] = {a.speaker.lower(): False}
    cfg["talker_config"] = tc
    (out / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False))

    # Load base weights, apply the adapter to the talker, merge, write it back out.
    from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel

    print("loading base on CPU (fp32) ...")
    tts = Qwen3TTSModel.from_pretrained(base, device_map="cpu", dtype=torch.float32,
                                        attn_implementation="sdpa")
    print("applying adapter ...")
    tts.model.talker = PeftModel.from_pretrained(tts.model.talker, str(adir))
    tts.model.talker = tts.model.talker.merge_and_unload()

    sd = {k: v.detach().cpu().clone() for k, v in tts.model.state_dict().items()}
    sd = {k.replace("talker.base_model.model.", "talker.")
           .replace(".base_layer.", ""): v for k, v in sd.items()}
    for k in [k for k in sd if k.startswith("speaker_encoder")]:
        del sd[k]

    key = "talker.model.codec_embedding.weight"
    if key not in sd:
        raise SystemExit(f"{key} not in the rebuilt state dict -- key naming changed")
    spk = load_file(str(spk_file))["speaker_embedding"]
    sd[key][3000] = spk.to(sd[key].dtype)
    print(f"wrote speaker row 3000 (norm {float(spk.norm()):.4f}; "
          "base is ~0.0151, trained is ~9.9)")

    save_file(sd, str(out / "model.safetensors"))
    print(f"\nrebuilt -> {out}")
    print(f"  python gen.py {out} --fp32 --text \"...\"")


if __name__ == "__main__":
    main()
