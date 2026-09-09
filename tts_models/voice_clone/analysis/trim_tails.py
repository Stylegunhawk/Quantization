#!/usr/bin/env python
"""Trim trailing non-speech from training clips, keeping a natural sentence-final pause.

WHY
    The training set carried 0.780s of trailing room tone at the median (p90
    1.624s, max 2.620s, 11.9% of clip duration). Those frames are near-identical
    and low-entropy, so greedy decoding after room tone picks another room-tone
    frame and enters an absorbing loop that only the token cap ends. Measured:
    the fine-tune needed 8.04s for a sentence the base model finished in 5.84s --
    it learned to hold the room, not to speak slowly.

WHAT MATTERS IS CONSISTENCY, NOT MINIMISATION
    Upstream issue #39 reports that ADDING 1s of trailing silence fixed a
    fine-tune that spoke too fast. Our defect was the VARIANCE (0.30s to 2.62s
    across clips), which teaches unpredictable termination. So this trims to a
    CONSTANT pad, not to the least possible audio.

WHY A VAD AND NOT AN ENERGY THRESHOLD
    Three hand-rolled energy detectors failed here, each on a different clip, and
    each failure was caught by the speaker's ear rather than by any statistic.
    The reason is measurable: in these recordings the trailing non-speech is
    LOW-FREQUENCY RUMBLE (fan/HVAC/breath) carrying 90-96% of its energy in
    80-300Hz, at the same broadband RMS as the speaker's quiet voice.

        s1_p038      <80Hz  80-300  .3-1k   1-3k     rms
          2.00s speech  0.005   0.505   0.477   0.013  0.02130
          5.96s speech  0.015   0.542   0.424   0.019  0.01570
          6.60s tail    0.014   0.907   0.068   0.011  0.01371
          7.72s tail    0.009   0.962   0.024   0.005  0.01327

    RMS weights all frequencies equally, so rumble reads as speech: separation on
    a smoothed envelope was 1.1x. A 300Hz high-pass raises that to 7-15x and is
    much better, but it still lands 0.2-0.7s EARLY on every clip and swings with
    the multiplier (s1_p011: 11.28s at 2.5x, 9.40s at 4.0x). Under-cutting is the
    exact failure the speaker kept reporting -- a clipped final consonant -- so
    the residual bias disqualifies it. Silero VAD keys on spectral shape instead
    of loudness and matched every clip whose ground truth we had.

FOUR REAL BUGS THIS REPLACES -- all four were amplitude artifacts
    1. Floor from LEADING frames: a clip starting mid-speech had its floor set by
       speech. s1_p005 was trimmed from 7.12s to 0.60s, still labelled with its
       full sentence.
    2. A minimum-run longer than a stop release (80ms vs ~40ms): on s3_p054
       ("...as a sound.") the pad cut through the final /d/ release.
    3. Raw per-frame RMS plus an uncapped decay walk: fluctuating rumble on
       s1_p011 kept clearing the threshold, so 1.95s of tail went untrimmed.
    4. Floor from the p10 of the WHOLE clip: on s1_p038, which is quiet and
       nearly gapless, the p10 landed inside speech AND was inflated by rumble,
       cutting "-red" off "tired". Both guards passed it (28% of duration,
       3.3 w/s), which is why only the speaker's ear caught it.

SAFETY
    The guards below are load-bearing. The failure they prevent is SILENT: a
    shortened clip still paired with its full script text, i.e. exactly the wrong
    text->audio mapping build_dataset.py exists to prevent.

USAGE
    from trim_tails import trim_tail
    y, info = trim_tail(x, sr, n_words=len(text.split()))

    CHECK=1 ../../.venv/bin/python trim_tails.py     # self-test

    Needs the Silero VAD jit model. torch is already in tts_models/.venv; the
    model is fetched once to ~/.cache/torch/hub by:
        python -c "import torch; torch.hub.load('snakers4/silero-vad','silero_vad')"
    (that call may fail on missing torchaudio AFTER downloading -- harmless, the
    .jit file is what we need). Override with SILERO_JIT=/path/to/silero_vad.jit
"""
import os
import pathlib
from pathlib import Path

import numpy as np

VAD_SR = 16000         # Silero is trained at 16k. 24000 -> 16000 is exactly 2/3.
VAD_WIN = 512          # samples the model expects per call = 32ms at 16k
SPEECH_P = 0.5         # frame is speech above this
TAIL_P = 0.2           # hangover: keep following the tail down to this...
TAIL_SPAN = 0.30       # ...but only this far past the last confident frame, so a
                       # distant low-confidence blip cannot drag the end out
PAD = 0.250            # retained trailing silence. A natural sentence-final
                       # pause; 0.150 cut into final consonants (bug 2).
MAX_FRAC = 0.60        # GUARD A: crude backstop. Loose on purpose -- a real clip
                       # measured 36% removed, and the catastrophe it exists to
                       # catch (bug 1) removed 92%. GUARD B is the meaningful one.
MAX_WPS = 4.5          # GUARD B: measured median is 2.65 w/s (sd 0.49)

_DEFAULT_JIT = (Path.home() / ".cache/torch/hub/snakers4_silero-vad_master"
                / "src/silero_vad/data/silero_vad.jit")
_model = None


def _vad():
    """Load the Silero jit model once. Deliberately not imported at module top:
    build_dataset.py should not pay a torch import to do anything else."""
    global _model
    if _model is None:
        import torch

        path = Path(os.environ.get("SILERO_JIT", _DEFAULT_JIT))
        if not path.exists():
            raise SystemExit(
                f"Silero VAD model not found at {path}\nFetch it once with:\n"
                "  python -c \"import torch; "
                "torch.hub.load('snakers4/silero-vad','silero_vad')\"\n"
                "or set SILERO_JIT to an existing silero_vad.jit"
            )
        _model = torch.jit.load(str(path))
        _model.eval()
    return _model


def speech_probs(x: np.ndarray, sr: int) -> np.ndarray:
    """One speech probability per 32ms frame. Stateful RNN, so no batching."""
    import torch
    from scipy.signal import resample_poly

    m = _vad()
    if sr != VAD_SR:
        from math import gcd

        g = gcd(sr, VAD_SR)
        x = resample_poly(x, VAD_SR // g, sr // g)
    x = np.ascontiguousarray(x, dtype="float32")
    m.reset_states()
    out = []
    with torch.no_grad():
        for k in range(0, len(x) - VAD_WIN + 1, VAD_WIN):
            chunk = torch.from_numpy(x[k:k + VAD_WIN]).unsqueeze(0)
            out.append(float(m(chunk, VAD_SR)))
    return np.asarray(out)


def trim_tail(x: np.ndarray, sr: int, n_words: int = 0) -> tuple[np.ndarray, dict]:
    """Return (trimmed audio, info). Returns x unchanged if a guard rejects."""
    x = np.asarray(x, dtype="float32")
    dur = len(x) / sr
    hop = VAD_WIN / VAD_SR                      # 0.032s
    p = speech_probs(x, sr)
    if len(p) < 3:
        return x, {"removed": 0.0, "verdict": "too short to analyse"}

    conf = np.where(p > SPEECH_P)[0]
    if not len(conf):
        return x, {"removed": 0.0, "verdict": "no speech detected"}
    last = int(conf[-1])

    # Hangover: an unvoiced final consonant scores below SPEECH_P. Follow the
    # tail down to TAIL_P, but only within TAIL_SPAN of the confident end.
    span = int(round(TAIL_SPAN / hop))
    for j in range(last + 1, min(len(p), last + 1 + span)):
        if p[j] > TAIL_P:
            last = j
    end_s = (last + 1) * hop

    cut = min(len(x), int(round((end_s + PAD) * sr)))
    removed = dur - cut / sr

    # INVARIANT: never cut before the last frame the VAD called speech.
    assert cut >= int((conf[-1] + 1) * hop * sr), "cut would discard detected speech"

    if removed <= 0.005:
        return x, {"removed": 0.0, "verdict": "nothing to trim",
                   "before": round(dur, 2), "after": round(dur, 2)}
    if removed / dur > MAX_FRAC:
        return x, {"removed": 0.0,
                   "verdict": f"rejected: would cut {100 * removed / dur:.0f}%"}
    y = x[:cut]
    wps = n_words / (len(y) / sr) if n_words else 0.0
    if n_words and wps > MAX_WPS:
        return x, {"removed": 0.0, "verdict": f"rejected: implies {wps:.1f} w/s"}
    return y, {"removed": round(removed, 3), "verdict": "ok",
               "before": round(dur, 2), "after": round(len(y) / sr, 2),
               "wps": round(wps, 2) if n_words else None}


def _check() -> None:
    """Self-test against REAL clips, with the expectations the speaker verified.

    Synthetic audio is useless here: a VAD keys on spectral shape, so a
    synthesised buzz scores as non-speech and every case would pass vacuously.
    Each case below is a bug that actually shipped and was caught by ear."""
    import soundfile as sf

    wavs = pathlib.Path(__file__).parent.parent / "dataset/finetune_data/wavs"
    if not wavs.is_dir():
        print(f"skip: {wavs} not present (voice data is gitignored)")
        return

    # (clip, n_words, min_after, max_after, why)
    CASES = [
        ("s3_p054", 21, 5.55, 5.61,
         "bug 2: final /d/ of 'sound'. Speaker verified: leave alone."),
        ("s1_p038", 20, 6.70, 7.20,
         "bug 4: '-red' of 'tired' was cut at 6.01s. Must survive."),
        ("s1_p005", 18, 6.50, 7.13,
         "bug 1: starts mid-speech; an RMS floor destroyed it to 0.60s."),
        ("s1_p011", 25, 9.20, 10.40,
         "bug 3: 1.95s rumble tail went untrimmed. Speech ends ~9.7s."),
        ("s1_p017", 22, 10.20, 10.33,
         "no meaningful tail: must be left alone."),
    ]
    for name, n_words, lo, hi in [(c[0], c[1], c[2], c[3]) for c in CASES]:
        f = wavs / f"{name}.wav"
        if not f.exists():
            print(f"skip {name}: not present")
            continue
        x, sr = sf.read(f)
        y, i = trim_tail(x, sr, n_words=n_words)
        after = len(y) / sr
        assert lo <= after <= hi, f"{name}: after={after:.2f}s not in [{lo}, {hi}]  {i}"

    # GUARD B: a real clip mislabelled with far too many words must be refused
    # rather than silently paired with text it cannot contain.
    x, sr = sf.read(wavs / "s1_p011.wav")
    y, i = trim_tail(x, sr, n_words=200)
    assert i["verdict"].startswith("rejected"), i
    assert len(y) == len(x), "rejection must return the clip untouched"

    print("trim_tails ok")


if __name__ == "__main__":
    if os.environ.get("CHECK") == "1":
        _check()
    else:
        print(__doc__.strip().split("\n")[0])
        print("\nrun with CHECK=1 to self-test")
