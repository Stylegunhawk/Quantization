# Trimming trailing non-speech — `analysis/trim_tails.py`

**Status: written, self-tested, wired into `build_dataset.py`, and NOT yet used
to build a dataset.** No training run has consumed a trimmed clip. Verify it by
ear or skip it — see [Verify or skip](#verify-or-skip). Nothing downstream
depends on it.

## What it does

`trim_tail(x, sr, n_words)` cuts trailing non-speech from a clip and leaves a
**constant 0.250s pad**. It returns the clip untouched, with a reason, when a
guard refuses.

```python
from trim_tails import trim_tail
y, info = trim_tail(x, sr, n_words=len(text.split()))
# info: {"removed": 0.486, "verdict": "ok", "before": 8.32, "after": 6.81, "wps": 2.94}
```

Over the current 244-clip set: **171 trimmed, 73 already short enough, 0
rejected**, 6.3% of total audio removed, 28.66 min → 26.85 min. 13 seconds to run.

## Why the tails are there in the first place

This is the question worth understanding, because it is a property of the
*pipeline*, not of the room.

Measured on all 244 clips in the dataset, non-speech at the clip end **before**
any trimming (`wavs/` also holds 4 orphaned files from `dropped_truncated.json`
which are excluded here and from every figure below):

| | tail |
|---|---|
| p10 | 0.016s |
| median | 0.560s |
| p90 | 1.438s |
| p99 | 2.240s |
| max | 3.376s (`s3_p081`) |
| sd | 0.562s |

`build_dataset.py` sets `end = words[best[-1]]["e"] + PAD` with `PAD = 0.12`.
That 0.12s is the only padding it adds deliberately, so everything above it is
**Parakeet's last-word end timestamp overshooting into the following silence** —
median **0.440s**, p90 **1.318s**, worst **3.256s**.

Four factors stack up, in order of size:

1. **ASR word-end overshoot (dominant).** A final word followed by silence has
   no acoustic right edge to anchor to, so the token's `end` lands somewhere in
   the silence after it. The overshoot is not constant — it depends on the final
   phoneme and on how much tone follows — which is why the tail *varies* rather
   than being a fixed offset that could simply be subtracted.
2. **The recording instruction guarantees tone is available.** The scripts say
   "~1s between passages", so there is always ~1s of room tone after every
   passage for the overshoot to land in. Without that gap the aligner could not
   separate passages at all, so this is a deliberate trade, not a mistake.
3. **Partial coverage at the passage end.** A passage kept at coverage between
   `REVIEW` (0.70) and `TRUST` (0.90) may have its last words unmatched. Then
   `best[-1]` is an earlier word and the span ends early — the opposite failure,
   and the one that clips speech.
4. **Non-stationary background.** The room's floor is a distant bus engine at
   80–300 Hz, so some tails are *loud* tone rather than quiet tone. This is what
   defeated three energy-based detectors (below).

## Why this matters to the model, and why it is not about noise

Room-tone frames are near-identical and low-entropy. Greedy decoding after room
tone therefore picks another room-tone frame, and that is self-sustaining: the
sequence only ends when the token cap fires. Measured on the 9.5% run: **8.04s
for a sentence the base model finished in 5.84s.** It had not learned to speak
slowly, it had learned to hold the room.

The speaker independently reports hearing **background noise in the LoRA clone's
output just before termination** — i.e. the model reproducing the room tone as
part of the voice. That is the same defect heard rather than measured, and it is
the strongest evidence for trimming that exists so far.

What trimming does **not** fix:

* **Not noise.** The bus sits in inter-word gaps as much as in the tail. Measured
  rumble/speech ratio over the clip set barely moves: median 0.374 → 0.393, worst
  clip 2.31 → 2.34 (`s1_p038`). Two clips exceed 5× the median.
* **Not timbre.** The metric is saturated — zero-shot ICL 93.6% versus 93.4% for
  real recordings of the speaker. Judge a trimmed run on **WER** and **duration
  versus a same-session base baseline**.
* **You cannot filter the rumble instead.** It occupies 80–300 Hz, the same band
  as this voice's fundamental. A 300 Hz high-pass costs **45pp** of measured
  timbre; 150 Hz costs 9.7pp. Removing the noise costs more than the noise does.

## Consistency, not minimisation

Upstream issue #39 reports that *adding* 1s of trailing silence fixed a
fine-tune that spoke too fast. That is not a contradiction. The defect here was
the **variance** (0.016s to 3.376s, sd 0.562s), which teaches unpredictable
termination. So this trims to a constant pad rather than to the least possible
audio. After trimming, the pad is 0.250s ± 16 ms of frame quantisation **by
construction**, not by measurement.

## Four versions, four bugs, and why it ended up on a VAD

Every version was defeated by real audio, and **every single failure was caught
by the speaker's ear, never by a statistic.** v1 and v3 both looked healthy in
aggregate at the moment they were shipping corrupted clips.

| v | approach | bug | how it showed up |
|---|---|---|---|
| 1 | RMS, floor from the **leading** 20 frames | a clip starting mid-speech had its floor set by *speech*: threshold 0.0344 vs that clip's own p95 of 0.0211, 4 of 712 frames cleared | `s1_p005` cut 7.12s → **0.60s**, still labelled with its full sentence. The warning was in my own summary ("max removed 6.520s") and I read it as a long tail. |
| 2 | + floor from p10 of the whole clip, `MINRUN=8` (80 ms) | 80 ms cannot match a ~40 ms stop release | `s3_p054` ("...as a sound.") — detector stopped at 5.15s, the 0.150s pad cut through the release at 5.31s, **the final "d" vanished**. Reported by ear. |
| 3 | + decay-following, 50 ms smoothed envelope, `PAD=0.250` | floor from p10 of a quiet, nearly gapless clip lands **inside speech**, and rumble inflates it | `s1_p038` ("...when I am tired.") cut at 6.01s, **"-red" vanished**. Both guards passed it (28% of duration, 3.3 w/s). Reported by ear. |
| 4 | **Silero VAD** on spectral shape | — | 5 real-clip regression cases pass |

Also caught in v2 by ear: `s1_p011` was left **completely untrimmed** (11.36s,
1.95s of tail) because fluctuating rumble kept clearing the threshold and the
uncapped decay walk followed it to the end of the file.

**Why amplitude could never work.** In these recordings the trailing non-speech
is low-frequency rumble at the *same broadband RMS* as the speaker's quiet
voice:

```
s1_p038          <80Hz  80-300  .3-1k   1-3k     rms
  2.00s speech   0.005   0.505   0.477   0.013   0.02130   <- formants
  5.96s speech   0.015   0.542   0.424   0.019   0.01570
  6.60s tail     0.014   0.907   0.068   0.011   0.01371   <- 91% below 300Hz
  7.72s tail     0.009   0.962   0.024   0.005   0.01327   <- 96%, no harmonics
```

RMS weights all frequencies equally, so separation on a smoothed envelope was
**1.1×**. A 300 Hz high-pass raises it to 7–15×, which is much better and still
disqualified: it lands 0.2–0.7s **early** on every clip and swings with the
multiplier (`s1_p011`: 11.28s at 2.5×, 9.40s at 4.0×). Under-cutting is exactly
the failure the speaker kept reporting, so a detector with a residual early bias
is the wrong tool regardless of its average error.

Silero keys on spectral shape rather than loudness and matched every clip whose
ground truth existed. It also **correctly leaves alone** the two clips that must
not be touched (`s3_p054`, `s1_p017`) and the one that starts mid-speech
(`s1_p005`).

## Dependency

`torch` (already in `tts_models/.venv`) plus a 2 MB JIT model cached outside the
repo. The import is lazy, so `build_dataset.py` pays nothing unless it trims.

```sh
python -c "import torch; torch.hub.load('snakers4/silero-vad','silero_vad')"
```

That call may fail on a missing `torchaudio` **after** downloading — harmless,
the `.jit` file is what is needed. Override with `SILERO_JIT=/path/to/silero_vad.jit`.

## Verify or skip

**The four-bug history above is the reason not to take this on trust.** Two of
the four bugs produced clips that were *shorter than their labels* while every
aggregate statistic looked fine, which is precisely the silent text→audio
mismatch `build_dataset.py` exists to prevent.

**To verify by ear** — the ~10-pair listening sets in `~/Desktop/trim_check/`
(`version_1/` … `version_4/`) were built for exactly this. Regenerate for any
clip with `trim_tail`, write ORIG and TRIM side by side, and listen for a
clipped final word. The cases that matter are: a clip ending in a voiced stop
(`s1_p038`), one ending in a fricative (`s1_p064`), the biggest cut in the set,
and one the detector declines to touch.

**To skip it entirely:**

```sh
NO_TRIM=1 ../../.venv/bin/python build_dataset.py
```

This reproduces the pre-trim dataset exactly, mirroring `timbre_score.py`'s
`LEGACY_RATE=1`. The 20-min control run trained on untrimmed clips, so
reproducing it has to stay possible. **Skipping costs nothing except the
termination behaviour** — no other part of the pipeline reads the trim.

**The self-test is real clips, not synthetic:**

```sh
CHECK=1 ../../.venv/bin/python trim_tails.py     # -> "trim_tails ok"
```

Synthetic audio would pass vacuously — a VAD keys on spectral shape, so a
synthesised buzz scores as non-speech and every case would trivially succeed. So
the five cases are the real clips with the bounds the speaker verified, and each
one is a bug that actually shipped. It skips cleanly when the voice data is
absent, since that data is gitignored.

## Related change in the same edit

`build_dataset.py` now writes the **train/val split itself**, and stickily.
Previously the 20-clip split was made by an ad-hoc command (`RUNS.md`: "exists
locally, not yet wired into `sft_12hz.py`"), so re-running the builder would
have rewritten `train_raw.jsonl` with all 244 clips while `val_raw.jsonl` still
named 20 of them — a **train/val leak whose only symptom is a val loss that
reads better than it should**. An existing `val_raw.jsonl` is now honoured
clip-for-clip, because a val set that reshuffles on rebuild cannot compare two
runs. Verified: the sticky path reproduces the existing 224/20 exactly, and the
generate-from-scratch path independently gives the same s1:7 / s2:7 / s3:6.
