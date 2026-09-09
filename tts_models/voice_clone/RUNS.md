# Run log

Append-only. One section per training run. Perceptual notes are the user's own
listening pass — nobody can regenerate them, so they are recorded verbatim in
substance even where a metric later disagrees.

## 2026-09-08 — LoRA, 20.0 min, first run with the FIXED objective

The control run: data held constant at the 167-clip / 20.0-min set so the
objective fix (patches i.1 / i.3, upstream issue #337 / PR #278, unmerged) is
the only changed variable.

### Verdict: the fix landed

`codec_eos` emission, the metric this run existed to move:

| | stopped on codec_eos |
|---|---|
| previous run, old objective | 1 of 10 |
| this run, GPU fp32 | **7 of 8** (4 checkpoints × {greedy, sampled}) |
| 7b's CPU fp32 run | also stopped on `codec_eos` (4.96 s) — cited separately, not pooled: it replicates epoch-15-sampled differing only in device, so it adds no independent observation. What it proves is that fp32 terminates on CPU too. |

Cap moved from 81.84s to 21.33s between runs, but eos fires at 4.96-11.84s —
far inside either cap — so the rate is not a cap artifact.

Second, independent signal, available at update 0 before any generation: the
logged loss is `outputs.loss + 0.3 * sub_talker_loss` (sft_12hz.py:113), a
weighted sum of CE over vocab 3072 (talker, configuration_qwen3_tts.py:373) and
vocab 2048 (code predictor, :189). Uniform guessing is therefore
`ln(3072) + 0.3*ln(2048) = 10.3175`.

| | loss | vs random |
|---|---|---|
| previous run, old objective | 12.3000 | **+1.98 nats — worse than random** |
| this run, start | 3.4708 | -6.85 nats |
| this run, end (335 updates) | 1.2020 | -9.12 nats |

Starting *above* random is the signature of double-shifted labels. This run
starts well below it, i.e. the frozen base already matches the labels before any
adapter has moved.

### Training health

    trainable params 23,789,568 / 929,578,240 = 2.5592%
    bad_grads: 0 across 144 log lines
    peak host RSS 7.92GB, flat across all four saves
    peak GPU 9.0GB over 361 samples (1805s), max util 100%
    335 updates, 16 epochs, saves at 3/7/11/15, 4.1G each
    4/4 checkpoints: 3/3 probed q_proj tensors differ from base
    ~29 min wall on a T4

### Perceptual pass (user, by ear, normalized playback)

Prompt: "Please leave the parcel by the side gate and ring the bell twice
before you go."

| file | rms | speech | total | notes |
|---|---|---|---|---|
| ft_3_fp32_sampled | 0.0121 | ~6s | 6.40 | correct, clean |
| ft_7_fp32_sampled | 0.0198 | ~5s | 5.84 | correct, clean |
| ft_15_fp32_sampled | 0.0141 | ~5s | 5.44 | correct, clean |
| ft_11_fp32_greedy | 0.0158 | ~4s | 4.96 | correct, some background noise. **User's pick as best.** |
| ft_15_fp32_greedy | 0.0114 | ~4s | 9.68 | correct, then ~5s of noise tail |
| ft_3_fp32_greedy | 0.0102 | ~6s | 11.84 | correct but SLOWER than the others, then ~6s noise tail |
| ft_7_fp32_greedy | 0.0066 | ~6s | 20.40 | correct, then ~14s noise tail |
| ft_11_fp32_sampled | 0.0229 | ~6s | 6.24 | **"by the side GREY"** for "gate", loud background, trailing "off.." utterance |
| ft_15_fp16_greedy | 0.0131 | — | 20.40 | noise only, like a band or a rustling fan. fp16 is unusable, as expected |

**The user's own voice is recognisable in every fp32 file.** Prior runs produced
garbage, so this is the first run where the voice is present at all.

### What the perceptual pass revealed that the numbers did not

Every duration overrun is a TRAILING NOISE TAIL, not bad speech. All four
sampled runs are clean; the greedy spread (11.84 / 20.40 / 4.96 / 9.68) is
almost entirely tail length.

So greedy is not unstable in *quality* — eos TIMING is what is erratic. The
model has learned to say the sentence and has not fully learned when to stop.
That is the expected residual of a newly-fixed eos objective on 20 minutes of
audio, and it is a more specific finding than "greedy is unstable".

Consequence for WER: Whisper on a 14s noise tail will hallucinate words. If
greedy WER comes back bad while sampled is clean, read the transcripts before
blaming pronunciation. `ft_11_fp32_sampled` holds the only genuine substitution.

### Levels are not a defect

Generated files sit at rms 0.0066-0.0229. The 167 training clips have rms median
0.0160 (0.0095-0.0501) and ref.wav is 0.0167, so the sampled median of 0.0141 is
0.88x the source. The model reproduces the recording level faithfully; the takes
are simply quiet. Normalize before judging by ear or you will under-rate against
anything mastered louder.

### fp16 is fatal on sm_75, and the 2x2 says why

| | sampled | greedy |
|---|---|---|
| fp16 | `TensorCompare.cu:109` assert, RC 1 | survives, runs away, noise only |
| fp32 | clean | clean speech, erratic tail |

Confirms the chain end to end: fp16 -> non-finite logits -> `multinomial` on NaN
-> garbage token id -> embedding assert. fp16+greedy surviving is the control
proving sampling is the necessary second ingredient. Once that assert fires the
CUDA context is dead for the whole process — restart the runtime, not the cell.
7b's CPU run also stopped on codec_eos (4.96s), so fp32 terminates correctly on
both devices.

### Open, deliberately

* No validation loss in this run. Training loss descends forever by
  construction, so overfitting is currently UNOBSERVABLE — do not extend epochs
  on the strength of "still descending at 335 updates". A 20-clip stratified val
  split (seed 0, spanning all three scripts) exists locally, not yet wired into
  sft_12hz.py, held back so a new val loop and a new objective are not debugged
  in the same run.
* Timbre deliberately not judged here. 20 min is below the volume threshold; the
  55.1% zero-shot bar was not expected to fall. The 26.56-min / 224-clip split
  is what that is for, and it stays local until this run's numbers are recorded.

### Held-out sentence (7d greedy, 7d-b sampled) + same-session baselines

"The kitchen smells of burnt garlic again, and the rain has not stopped since
Thursday morning." (15 words)

| | greedy (7d) | sampled (7d-b) |
|---|---|---|
| epoch 3 | RUNAWAY 20.40s | eos 8.16s |
| epoch 7 | RUNAWAY 20.40s | eos 8.88s |
| epoch 11 | eos 6.24s | eos 6.88s |
| epoch 15 | eos 10.80s | eos 8.24s |
| | **2/4** | **4/4** |

7d's `run()` hardcodes `--greedy`, so 7d alone scores the generalisation test
only on the loop-prone path and reports half the checkpoints as
non-terminating. 7d-b was added to separate decode path from checkpoint
quality. Fold it into the notebook.

### ROOT CAUSE: trailing room tone in the training clips

The user's own hypothesis, listening to the tails: "the room background we kept
while my voice was been recorded". Correct, and measurable.

Mechanism: room-tone frames are near-identical and low-entropy, so the argmax
continuation after room tone is *another* room-tone frame. Greedy enters an
absorbing loop that only the cap ends. Sampling breaks it stochastically and
reaches eos. Hence greedy erratic, sampled tight — not erratic *quality*,
erratic *eos timing*, learned faithfully from the data.

Measured (`dataset/finetune_data`, 224 rows, 20ms frames, threshold =
geometric mean of p5/p95 frame rms):

    leading room tone    median 0.220s  p90 0.440s  max 0.580s
    TRAILING room tone   median 0.860s  p90 1.580s  max 2.620s
       >0.3s: 170/224   >0.6s: 149/224   >1.0s: 79/224
    noise floor rms 0.005 | speech rms (p95) 0.037
    SNR median 16.78 dB (p90 19.4, max 26.8)

Leading is 0.22s, trailing 0.86s — it is specifically the tail. At 16.8 dB SNR
the room tone is a real signal the model can learn, not dither.

Caveat: measured on the local 224-clip set, not the exact 167 on HF. Same
recordings, mic and room, so the practice is identical, but the 167 were not
measured directly.

**The baselines quantify it.** Same sentence, same session, same runtime:

| | duration |
|---|---|
| ft_base_zs_icl | eos 5.76s |
| ft_base_zs_xvec | eos 5.92s |
| **base mean** | **5.84s** |
| fine-tuned sampled (8.16/8.88/6.88/8.24) | **mean 8.04s** |
| **delta** | **+2.2s** |

The base model never saw these recordings and terminates in 5.84s; the
fine-tune needs 8.04s for identical text. +2.2s against 0.86s median / 1.58s
p90 / 2.62s max trailing tone in the clips. The model did not learn to speak
slowly — it learned to hold the room.

Consequence: trimming trailing room tone to a short fixed pad before tokenising
is a cheaper, more targeted lever than more audio, and orthogonal to it. The
eos-timing defect is explained by the data and does not need more data to fix.
It should move as its own variable so it stays attributable.

### Epoch 11 is shortest-tail on four independent reads

    4.96s  greedy, default text (also the user's subjective pick)
    6.24s  greedy, held-out (one of only two greedy runs that stopped)
    6.88s  sampled, held-out (shortest of four)

The "peak at 11, falls at 15" shape — but this is TAIL behaviour, not timbre or
intelligibility. Overfitting remains unobservable without the val loss, so this
is a flag for 7f, not a conclusion.

---

## METRIC DEFECT found while reviewing this run — timbre_score.py reads the reference at the wrong rate

Found on 2026-09-08 during this run's review, then independently reproduced
byte-exactly by the reviewer session. **It invalidates every timbre percentage
this project has ever recorded.**

### The bug

`mlx_audio/tts/models/qwen3_tts/qwen3_tts.py:285`

    def extract_speaker_embedding(self, audio: mx.array, sr: int = 24000):
        if sr != 24000:
            raise ValueError("Only 24kHz audio is supported ...")

`timbre_score.py:57` does `a, _ = sf.read(...)` — **discarding the rate** — and
`_embed_array()` never passes `sr`. So `sr` always takes its default of 24000 and
the guard can never fire, whatever the file actually is.

    48000 Hz  28.69s  ref3_48k.wav        <-- THE REFERENCE, the only 48k input
    24000 Hz          output_kokoro.wav   (floor)
    22050 Hz          output_piper.wav    (floor)
    22050 Hz          output_say.wav      (floor)
    24000 Hz          output_inflect.wav  (floor)
    24000 Hz          every generated file and every s2_icl_* clip

The mel front-end is hardcoded `sample_rate=24000, fmax=12000`, so the 48kHz
reference is interpreted at **half speed**: formants at half their true
frequency, pitch halved, true 0-24kHz content folded onto a 0-12kHz scale. The
reference embedding is not the speaker's embedding — it is the embedding of a
pitch-halved version of the speaker.

    cos(ref_48k_raw, ref_24k_resampled) = 0.9407
      ^ same file, same person, same audio. 0.94 is pure rate misinterpretation.

### Measured (reviewer's replication, floors read raw as the original does)

| | ceiling | floor | range | zero-shot ICL |
|---|---|---|---|---|
| AS-IS (broken) | 0.9956 | 0.8432 | 0.1524 | 55.5 / 55.1 / 54.5 → **55.1%** |
| FIXED (ref → 24k) | 0.9956 | 0.8832 | 0.1124 | 93.6 / 91.8 / 94.3 → **93.2%** |

AS-IS reproduces the documented 0.8432 floor and 55.1% mean exactly, confirming
that path IS the historical one. (An earlier estimate of 54.1% / floor 0.8464
came from also resampling the 22050 Hz floor voices, which the original does
not — that discrepancy was the resampling, not the finding.)

**Why the documented calibration trap concealed this one.** The docstring warns
about exactly this class of error and fixes the *ceiling* via split-half. But
split-half compares two equally-distorted halves of the same 48k array, so the
ceiling reads 0.9956 in **both** conditions — unchanged and healthy-looking.
Only the candidate-vs-reference cosine is affected, and that is every score.

Also: `build_dataset.py` ALREADY resamples 48k→24k for this exact bug class, and
a project memory records that 48kHz "fails silently" in the tokenizer. The bug
was found once, fixed in the dataset path, and missed in the scoring path.

### THE METRIC IS SATURATED — this is the consequence that matters

Reviewer scored 25 random real training clips (genuine recordings of the
speaker) under the fixed metric:

| | score |
|---|---|
| real recordings of the speaker | median **93.4%** (p10 86.7, min 79.0, max 96.7) |
| zero-shot ICL | **93.2%** |
| headroom | **+0.2pp** |

Zero-shot ICL sits at the median of genuine recordings. The metric has
essentially no headroom above zero-shot, so **it cannot demonstrate that
fine-tuning improved timbre even if it did.** "Beat 55.1%" was never the goal it
appeared to be; "beat 93.2%" is not a goal this metric can adjudicate.

Caveats against overclaiming: 25 clips, one reference, one encoder (8-bit MLX
Qwen3-TTS), and the real-clip spread is wide (79.0-96.7), so sitting at the
median is not "identical". What it establishes is that the score can no longer
distinguish the interesting cases.

### The earlier tail-inflation claim REVERSES SIGN under the fixed reference

Same experiment, same harvested room floor (rms 0.00565), same clip:

| appended tail | broken ref | fixed ref |
|---|---|---|
| 0.8s | +0.95pp | **-0.20pp** |
| 2.0s | +2.16pp | **-0.58pp** |
| 6.0s | +4.60pp | **-1.74pp** |
| 14.0s | +7.55pp | **-4.04pp** |

Tails **depress** the score once the reference is correct. Discard both the
magnitude and the sign of the original +7.5pp claim. The mechanism (no VAD
between `sf.read` and the encoder; same-room reference) is real, but its
consequence is the opposite of what the broken measurement showed.

Inverted prediction: under the fixed metric, epoch 11 (shortest tail) should
score **highest**, which agrees with the user's perceptual pick rather than
contradicting it.

### How evaluation changes

* **WER becomes the primary quantitative metric.** Untouched by both confounds —
  the reference rate never enters it, and room tone cannot inflate it.
* **Duration/pacing vs the base baseline** stays valid, and is how the tail
  defect was caught in the first place.
* **Timbre score demotes to a sanity check** for gross failure (is it 90% or
  10%), not a ranking instrument.
* **The user's perceptual notes are now more informative than the number.**
* `generate_voice_clone` is hard-gated to `tts_model_type == "base"`
  (`qwen3_tts_model.py:401,548`), so fine-tuning **costs** ICL access. With ICL
  already at the metric's ceiling, the honest case for fine-tuning is
  deployment-only: a named speaker with no reference audio at inference,
  instruct/style control, no ICL prompt overhead. Not timbre.

### Not fixed here, deliberately

`timbre_score.py` is unmodified. `tts_models/CLAUDE.md` flags the metric as
load-bearing and every historical number moves with it (55.1%, 39.1%, 12.7%,
9.5%, and the 97.9%→74.0% Voice Isolation result). Recommendation put to the
user: resample to 24k, pass `sr` explicitly so the guard can fire, and report
old-rate and fixed-rate side by side for one release. Awaiting his decision.

---

## RUN LOST — Colab VM recycled before cell 8

The runtime was replaced mid-session, after 7d-b and before 7e. `/content` held
only `sample_data`; `pip`'s `dist-packages` was fresh (transformers back to
Colab's preinstalled 5.16.1, `ModuleNotFoundError: No module named 'qwen_tts'`),
so it was a new VM, not a kernel restart.

Lost: the clone, the patched `sft_12hz.py`, the base model cache, all four 4.1GB
checkpoints, and all 19 generated wav files. **Cell 8 had not run**, so nothing
reached HF.

Survived: the HF dataset repo (167 clips, untouched — control intact), and every
finding above.

**Never measured: WER (7e) and the 7f curve.** Regenerating wavs requires the
checkpoints, so recovery is a full ~50 min rerun.

Decision: do NOT rerun immediately. The run's stated question — did the
objective fix land — is answered (7/8 GPU fp32 eos vs 1/10; loss 6.85 nats below random
where the old objective was 1.98 above). A rerun today would buy one valid
number (WER) plus timbre scores computed against the mis-rated reference, on a
dataset whose tail defect is already proven. Fix the metric, trim the tails,
then run once for numbers that mean something on both axes.

**Notebook change this argued for — now implemented.** Artifacts upload as they
are produced rather than in cell 8 at the end: patch (j) pushes the 91 MiB
adapter at each epoch save, and `push_samples()` (defined in cell 1a, called at
the end of 7a / 7d / 7d-b) pushes each generated wav as soon as it exists. Both
swallow failures so a network blip cannot cost a generation or kill a run. Cell 8
survives as an idempotent final sweep. Ephemeral Colab disk cost this experiment
one complete run; it should not cost a second.

---

## Follow-up: metric fixed, adapter checkpointing added (same day)

* **`timbre_score.py` fixed.** Resamples every input to 24 kHz (gcd-reduced
  `resample_poly`, so 22050 floors convert correctly too) and passes
  `sr=ENCODER_SR` explicitly so the API guard can fire instead of being vacuous.
  `calibrate()` resamples before the split-half, or the ceiling would still be
  computed on half-speed audio. `LEGACY_RATE=1` reproduces the historical
  numbers digit for digit (floor 0.8432, kokoro 12.7%, zero-shot 55.1%, spread
  1.0pp), so the old figures stay reproducible rather than merely wrong. Output
  now prints the rate mode and reference filename, so a score cannot be quoted
  without its basis.
* **Correction to the figure above:** fixed-mode zero-shot is **93.6% median**
  (the tool's own statistic). The 93.2% recorded earlier is the *mean* of the
  three clips — both correct, different statistics. Prefer the median.
* **Patch (j): per-epoch LoRA adapter save + push.** The adapter is 91 MiB
  (23,789,568 params x 4 bytes) against a 4.1 GB merged checkpoint, so a VM
  recycle becomes "re-download and continue" instead of "lose the run" — the
  failure this run actually suffered. Order is save → merge → unmerge → atomic
  rename → upload, with the push in `try/except` so a network failure cannot
  kill a run 300 updates deep.
* **The trap that nearly shipped with it, and it is subtle.** `LoraConfig`
  targets only q/k/v/o and gate/up/down, so `codec_embedding` is NOT a LoRA
  target — the speaker row 3000 is written straight into the *frozen base
  weight* at `sft_12hz.py:205`. base + adapter alone therefore rebuilds a model
  with row 3000 still at base values (norm 0.0151 vs 9.9163 trained), and
  `generate_custom_voice` emits garbage while every gate passes. Patch (j) also
  writes a 4 KB `speaker_embedding.safetensors` beside the adapter, with an
  assert. **If a rebuilt checkpoint ever sounds like a stranger, check that file
  first.**
* New: `analysis/rebuild_checkpoint.py` (base + adapter → full checkpoint dir
  `gen.py` loads unchanged) and `notebooks/qwen3tts_infer_colab.ipynb` (loads
  the base once, registers every adapter by name, serves both the fine-tune and
  the ICL baseline from one 2.34 GiB load).
* The `generate_voice_clone` base-only gate has been moved out of this run log
  into `FINETUNING.md` §2, where it belongs.

### The two-arm trim A/B — what is and is not comparable

| | repo | `ARM` | commit | train audio |
|---|---|---|---|---|
| arm B, untrimmed | `…-voice-tts` @ `main` | `"untrimmed"` | `df16cf3e9a12` | 26.56 min |
| arm A, trimmed | `…-voice-tts-trimmed` @ `main` | `"trimmed"` | `3b66688e4042` | 24.89 min |
| control, 20 min | `…-voice-tts` @ tag `v1-167clip-20min` | — | — | 20.0 min |

Adapters: `…-voice-lora`, both arms, namespaced `{arm}/checkpoint-epoch-N`.
Samples: `…-voice-samples`. All private. Separate *dataset* repos rather than
branches because nothing in the codebase plumbs a `revision=`
(`rebuild_checkpoint.py:106` and both notebooks take a bare repo id), so `main`
would silently be the wrong arm.

GATE 4 must print `224 clips, 26.6 min` (arm B) or `224 clips, 24.9 min` (arm A).
**If either prints 167 you are on the control tag, not `main`.**

**The A/B holds exactly one variable, and that is measured rather than asserted.**
Verified locally across both arms: `train_raw.jsonl` **content-identical** (224
rows), `val_raw.jsonl` content-identical (20 rows), `ref.wav` byte-identical,
overlap 0, val composition s1:7 / s2:7 / s3:6, 0 missing wavs, all 24 kHz. Same
clips, same val split, same conditioning reference ⇒ same 84 dataloader steps per
epoch and the same 335 updates in both arms.

Stronger, and the reason the build method matters: **all 244 clips in arm A are
exact sample-level prefixes of arm B** (checked with `np.array_equal` on the
float32 arrays; 0 mismatches, 73 unchanged in length). Arm A was *derived* from
arm B's published clips by applying `trim_tail` to each saved wav, **not** rebuilt
with `build_dataset.py`. That was the right call: a rebuild re-runs Parakeet, and
any alignment drift would have introduced a second variable into the one design
that exists to avoid exactly that. Because trimming is truncation, deriving is
equivalent — and the prefix check turns "only the trailing non-speech differs"
from a hope into a guarantee. Neither arm needed a Parakeet re-run, so nothing
local was rebuilt or destroyed.

Per-clip effect, for orientation:

    s1_p038   8.32 -> 6.81      s3_p054   5.60 -> 5.60  (within the pad)
    s3_p081  13.52 -> 10.39     s1_p017  10.32 -> 10.32
    s1_p011  11.36 -> 10.01     s1_p005   7.12 -> 7.12

171 clips trimmed, 73 already within the pad, 0 rejected by the guards. Removed
median 0.486 s, p90 1.318 s, max 3.126 s; 1.67 min total = 6.3%.

Local: `dataset/finetune_data/` is arm B, `dataset/finetune_data_trimmed/` is
arm A. Both gitignored.

**Do not compare loss across the arms.** Trimmed clips have fewer codec frames,
so the per-step denominators differ and a cross-arm loss curve will mislead — and
it is the obvious thing to plot. Comparable: `codec_eos` rate, WER, duration
against a same-session base baseline. Loss stays valid *within* an arm.

**Statistics note:** some earlier tail/rumble figures globbed `wavs/*.wav` = 248
files, 4 of which are `dropped_truncated` orphans not in the dataset. Corrected
over the 244 real clips: tail before trim p10 0.016 s, median 0.560 s, p90
1.438 s, p99 2.240 s, max 3.376 s, sd 0.562 s; ASR overshoot median 0.440 s, p90
1.318 s, max 3.256 s. Trim counts were always computed over the jsonl and are
unchanged: 171 trimmed, 73 untouched, 0 rejected, 28.66 → 26.85 min, 6.3%.

### Fixed in passing: a train/val leak

`build_dataset.py` now writes the train/val split itself, stickily. The 20-clip
val split had been made by an ad-hoc command and was never wired in, so
re-running the builder would have rewritten `train_raw.jsonl` with **all** clips
while `val_raw.jsonl` still named 20 of them — a leak whose only symptom is a val
loss reading better than it should. An existing `val_raw.jsonl` is now honoured
clip-for-clip; the sticky path reproduces the existing 224/20 exactly.

### Still open, both needing the user

1. **The tail trim.** Now `analysis/trim_tails.py` (Silero VAD), wired into
   `build_dataset.py`, documented in `TRIMMING.md`. **Not yet used to build a
   dataset — the HF dataset is unchanged.** It took *four* designs: v1 floored on
   leading frames (7.12 s → 0.60 s), v2's 80 ms minimum run ate a final /d/, v3's
   whole-clip p10 landed inside speech and lost "-red" **past both guards**.
   Every one was caught by the user's ear; not one by a statistic. Two produced
   clips shorter than their labels while aggregates looked healthy. Verify by ear
   or skip with `NO_TRIM=1`. Listening sets: `~/Desktop/trim_check/version_1..4`.

   *Why amplitude could never work:* the trailing rumble is 80–300 Hz at the same
   broadband RMS as this quiet voice (91–96% of energy below 300 Hz vs ~50% for
   speech), giving 1.1× separation on an envelope. It also cannot be filtered —
   same band as the voice's fundamental, so a 300 Hz high-pass costs 45pp of
   timbre.
2. **Do not generalise the trim to interior silence.** The recording scripts
   document Voice Isolation punching digital-zero holes *inside* sentences (44
   interior gaps, median 223 ms) and erasing the breaths and plosive stops the
   model learns pause structure from. Trimming the tail must not touch those,
   and the 150 ms pad must stay — a hard cut at speech offset teaches abrupt
   termination, trading a too-late-eos defect for a too-early-eos one.
