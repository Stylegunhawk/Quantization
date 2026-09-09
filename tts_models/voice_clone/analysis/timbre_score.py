#!/usr/bin/env python
"""Score any WAV for how much it sounds like the reference speaker.

Raw speaker-embedding cosine is uninterpretable on its own, so both ends of the
scale are anchored in MATCHED conditions:

  ceiling  split-half of the reference itself -- same person, mic, room, bandwidth.
           Not 1.0, because nobody matches themselves exactly.
  floor    mean of four synthetic voices that are definitively not the speaker.

    pct = 100 * (cos - floor) / (ceiling - floor)      0% = generic TTS, 100% = you

Three calibration traps this exists to avoid:
  * a "negative control" that is actually the same speaker (scored 0.9795 once);
  * comparing across bandwidths -- a 48kHz reference vs a 16kHz capture once
    produced "123% of the way to you". Split-half keeps both sides identical.
  * FEEDING THE ENCODER THE WRONG SAMPLE RATE. Fixed 2026-09-08. This one hid
    behind the split-half ceiling for the whole life of the project.

    extract_speaker_embedding(audio, sr=24000) RAISES unless sr == 24000, but the
    default makes the guard vacuous if you never pass sr -- which this file did
    not. ref3_48k.wav is 48kHz and was the only 48kHz input, so the reference was
    decoded at half speed: formants halved, pitch halved, 0-24kHz folded onto a
    0-12kHz mel scale. cos(ref_48k_raw, ref_24k_resampled) = 0.9407 -- same file,
    same person, pure rate misinterpretation.

    Split-half was blind to it: both halves are equally distorted, so the ceiling
    read a healthy 0.9956 in BOTH conditions. Only candidate-vs-reference moved,
    and that is every score.

    Effect on the zero-shot ICL baseline: 55.1% -> 93.6% (median of 3, which
    is what this tool prints; the mean is 93.2%).
    EVERY PERCENTAGE PUBLISHED BEFORE 2026-09-08 IS INVALID: 55.1% zero-shot ICL,
    39.1% x-vector, 12.7% Kokoro, 9.5% full-FT-on-1.7-min, and the 97.9% -> 74.0%
    Voice Isolation result. The Voice Isolation *conclusion* survives (it was a
    within-condition comparison); its absolute numbers do not.

Usage:
    ../../.venv/bin/python timbre_score.py                    # baseline table
    ../../.venv/bin/python timbre_score.py path/to/new.wav ...
"""
import os
import statistics as st
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import soundfile as sf
from mlx_audio.tts.utils import load_model
from scipy.signal import resample_poly

HERE = Path(__file__).resolve().parent
EXP = HERE.parent                       # voice_clone/
TTS = EXP.parent                        # tts_models/ -- the floor voices live here

# Your own reference take. Override with VOICE_REF=/path/to/take.wav
# DO NOT change this once you have results: the ceiling is derived from the
# reference and the floor is measured against it, so every historical
# percentage moves with it. A new reference means rescoring everything.
REFERENCE = Path(os.environ.get("VOICE_REF", EXP / "recordings/voice_ref3/ref3_48k.wav"))
FLOOR_VOICES = [TTS / f"output_{n}.wav" for n in ("kokoro", "piper", "say", "inflect")]
ZERO_SHOT = [EXP / f"recordings/voice_ref3/s2_icl_{i}.wav" for i in (1, 2, 3)]

_model = None


ENCODER_SR = 24000              # the ONLY rate extract_speaker_embedding accepts

# Set LEGACY_RATE=1 to reproduce pre-2026-09-08 numbers (reference decoded at
# whatever rate it happens to be, i.e. half speed for a 48kHz take). Kept so the
# historical figures stay reproducible rather than merely wrong.
LEGACY_RATE = os.environ.get("LEGACY_RATE") == "1"


def _to_encoder_sr(audio: np.ndarray, sr: int) -> np.ndarray:
    """Resample to the encoder's 24kHz. A no-op when already there."""
    if sr == ENCODER_SR:
        return audio
    from math import gcd
    g = gcd(sr, ENCODER_SR)
    return resample_poly(audio, ENCODER_SR // g, sr // g).astype("float32")


def _embed_array(audio: np.ndarray, sr: int = ENCODER_SR) -> np.ndarray:
    """L2-normalised speaker embedding for a mono float32 waveform at `sr`."""
    global _model
    if _model is None:
        _model = load_model("mlx-community/Qwen3-TTS-12Hz-0.6B-Base-8bit")
    if not LEGACY_RATE:
        audio = _to_encoder_sr(audio, sr)
    # Pass sr EXPLICITLY. The parameter defaults to 24000, so omitting it makes the
    # API's own "only 24kHz is supported" guard unable to ever fire -- which is
    # precisely how the reference-rate bug survived unnoticed.
    v = np.array(_model.extract_speaker_embedding(mx.array(audio), sr=ENCODER_SR),
                 copy=False).reshape(-1)
    return v / (np.linalg.norm(v) + 1e-9)


def embed(path: Path) -> np.ndarray:
    """Speaker embedding for a WAV file, downmixed to mono and resampled to 24kHz."""
    a, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if a.ndim > 1:
        a = a.mean(1)
    return _embed_array(a, sr)


def calibrate() -> tuple[np.ndarray, float, float]:
    """Return (reference embedding, ceiling, floor) for the configured reference."""
    if not REFERENCE.exists():
        raise SystemExit(
            f"reference take not found: {REFERENCE}\n"
            "The author's recordings are not in the repo. Record ~30s of your own\n"
            "speech and point at it:  VOICE_REF=/path/to/your.wav python timbre_score.py"
        )
    a, sr = sf.read(str(REFERENCE), dtype="float32")
    if a.ndim > 1:
        a = a.mean(1)
    if not LEGACY_RATE:
        a, sr = _to_encoder_sr(a, sr), ENCODER_SR
    half = len(a) // 2
    ceiling = float(_embed_array(a[:half], sr) @ _embed_array(a[half:], sr))
    ref = _embed_array(a, sr)
    missing = [p for p in FLOOR_VOICES if not p.exists()]
    if missing:
        raise SystemExit(
            "missing floor voices: " + ", ".join(p.name for p in missing) +
            "\nregenerate them from tts_models/ with run_kokoro.py, run_piper.py, "
            "run_say.py, run_inflect.py (they are gitignored as generated output)."
        )
    floor = st.mean(float(ref @ embed(p)) for p in FLOOR_VOICES)
    return ref, ceiling, floor


def main(argv: list[str]) -> None:
    ref, ceiling, floor = calibrate()
    pct = lambda v: 100 * (v - floor) / (ceiling - floor)
    mode = "LEGACY (pre-2026-09-08, reference at native rate)" if LEGACY_RATE \
        else "fixed (all inputs resampled to 24kHz)"
    print(f"rate handling: {mode}")
    print(f"reference: {REFERENCE.name}")
    print(f"CEILING {ceiling:.4f}   FLOOR {floor:.4f}   RANGE {ceiling - floor:.4f}")

    for p in FLOOR_VOICES:
        v = float(ref @ embed(p))
        print(f"  floor  {p.name:28s} {v:.4f} = {pct(v):6.1f}%")

    present = [p for p in ZERO_SHOT if p.exists()]
    if present:
        vs = [float(ref @ embed(p)) for p in present]
        med = st.median(vs)
        spread = pct(max(vs)) - pct(min(vs))
        print(f"\n  zero-shot ICL (n={len(vs)}) median {med:.4f} = {pct(med):6.1f}%"
              f"  (spread {spread:.1f}pp)")

    for arg in argv:
        p = Path(arg)
        if not p.exists():
            print(f"  {arg}: not found")
            continue
        v = float(ref @ embed(p))
        print(f"  {p.name:34s} {v:.4f} = {pct(v):6.1f}%")


if __name__ == "__main__":
    main(sys.argv[1:])
