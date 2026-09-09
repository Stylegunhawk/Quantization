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

~~Consequence for WER: Whisper on a 14s noise tail will hallucinate words.~~
**MEASURED FALSE, 2026-09-09.** It does not. `ft_15_fp32_greedy` (20.4 s, ~15 s
of tail) scored **0.0%**; `ft_15_heldout` 0.0%; `ft_3_heldout` 6.2%. The room
tone is too quiet to transcribe, so **WER reads articulation only, cleanly
separated from the termination defect** — which makes WER a *better* metric than
this prediction assumed, not a compromised one. Termination must be judged by
`codec_eos` and duration-vs-base; WER cannot see it. `ft_11_fp32_sampled` did
hold a genuine substitution, which stands.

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
contradicting it. **RETIRED 2026-09-09 — epoch identity does not survive the
A/B.** Untrimmed failed at epochs 3 and 15, trimmed at epoch 11, on the same
clips, the same val split and the same 448 updates. With 4 checkpoints × 1
sentence per cell, per-epoch claims are unsupported; the **arm-level aggregate is
the interpretable unit.**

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
clips, same val split, same conditioning reference ⇒ same 112 dataloader steps
per epoch and the same 448 updates in both arms. (224 rows / batch 2 = 112 steps;
`sft_12hz.py:44` hardcodes `gradient_accumulation_steps=4` ⇒ 28 updates/epoch
× 16 = 448. The 84/335 figures elsewhere in this file are the 167-clip
control's and are correct there: 167/2 = 84, /4 = 21, × 16 = 336.)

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

---

## 2026-09-09 — ARM B, untrimmed, 224 clips / 26.6 min

`DATASET_REPO=…-voice-tts` @ `main`, `ARM="untrimmed"`. GATE 4 printed
`224 clips, 26.6 min, all 24kHz, ref.wav present` — the right repo (24.9 would be
trimmed, 167 the control tag). 448 updates, 16 epochs, saves at 3/7/11/15,
~32 min wall on a T4 at ~0.78 s/step.

### Verdict: the objective fix held, and MORE DATA DID NOT FIX TERMINATION

| | control, 167 clips / 20.0 min | **arm B, 224 clips / 26.6 min** |
|---|---|---|
| initial loss (random = 10.3175) | 3.4708 | **4.0358** |
| greedy `codec_eos` | 3/4 | **2/4** |
| sampled `codec_eos` | 4/4 | **4/4** |
| GPU fp32 total | 7/8 | **6/8** |

Initial loss well below random confirms patch (i.1)/(i.3) still holds — the old
broken objective started at 12.30, *above* random. But **34% more audio did not
improve `codec_eos` emission; it moved slightly the other way.** n is tiny, so
read that as "no improvement", not "a regression". The useful reading: volume is
not the lever for termination — which is exactly what the trim arm exists to
test.

### Training health

    bad_grads 0 across 192 log lines
    peak GPU 9.5GB of 15.0
    peak host RSS 8.08 -> 8.88 -> 8.88 -> 8.88GB   (flat after the second save)
    disk 50.9 -> 67.3GB, 4 x 4.2GB checkpoints
    GATE 6: 3/3 probed q_proj tensors differ from base, all four checkpoints

Loss: 0 → 4.036, 112 → 2.260, 224 → 1.721, 336 → 1.420, 374 → 1.373,
412 → 1.418. **It plateaus from ~update 336 and the last bucket ticks up** —
epochs 12–15 bought ~0.05 nats. There is still no validation loss, so
overfitting stays formally unobservable; record the plateau as a *prior for
reading 7f*, not a conclusion. Loss is comparable **within this arm only.**

### `codec_eos` — default sentence, fp32, cap 21.33 s

| epoch | greedy | sampled |
|---|---|---|
| 3 | **RUNAWAY** 20.40 s | eos 5.44 s |
| 7 | eos 8.40 s | eos 6.24 s |
| 11 | eos 12.32 s | eos 5.60 s |
| 15 | **RUNAWAY** 20.40 s | eos 9.20 s |

fp16 replicated its documented 2×2 exactly: sampled died on `probability tensor
contains inf, nan` (`TensorCompare.cu:109`), greedy survived and ran away to
20.40 s of noise.

**"GATE 7: 9/9 usable" does not mean nine good files.** That gate checks only
not-silence and not-a-stub; three of the nine are 20.40 s runaways.

**The control's "peak at epoch 11" did NOT replicate.** Epoch 11 is not
shortest-tail here — 12.32 s greedy against the control's 4.96 s. It was on
record as a flag to check at 7f, so it is closed as not reproduced.

### The perceptual pass — the most informative result of the run

User's own listening, normalised playback:

| file | rms | dur | by ear |
|---|---|---|---|
| `ft_3_fp32_sampled` | 0.0150 | 5 s | correct, clean |
| `ft_11_fp32_sampled` | 0.0156 | 5 s | correct, clean |
| `ft_15_cpu` | 0.0142 | 5 s | correct, clean |
| `ft_7_fp32_greedy` | 0.0097 | 8 s | correct; noise 5–8 s |
| `ft_15_fp32_sampled` | 0.0097 | 9 s | correct; background noise 5–9 s |
| `ft_11_fp32_greedy` | 0.0118 | 12 s | correct; noise 5–12 s |
| `ft_15_fp32_greedy` | 0.0115 | 20 s | correct; noise 5–20 s, **rising intensity** |
| `ft_3_fp32_greedy` | 0.0078 | 20 s | **PARTIAL** — text stops at "ring the bell", then noise to 20 s |
| `ft_7_fp32_sampled` | 0.0144 | 6 s | correct but a **different voice tone** |
| `ft_15_fp16_greedy` | 0.0129 | 12 s | garbage throughout (expected fp16 control) |

**Lead with this: speech ends at ~5 s in every correct file, and 100% of the
duration spread is trailing noise.** Tail by ear: 0 s (all three clean sampled
files), then ~3, ~4, ~7, ~15, ~15 s.

That **decomposes** the control run's "+2.2 s versus base" into *speech length
unchanged, tail is the entire variable* — strictly stronger than duration-vs-base
can support, because that metric sums speech and tail and cannot say which moved.
It is also the clearest evidence yet that what the trim targets is the room tone
rather than the speech model.

Levels are not a defect: rms 0.0078–0.0156 against training clips at 0.0160
median.

### Two defects room tone does NOT explain — do not fold these into the tail story

1. **`ft_3_fp32_greedy` loses text.** It stops at "ring the bell" and never says
   "twice before you go" — a truncated *utterance*, not a long tail.
2. **`ft_7_fp32_sampled` timbre drifts** — correct words, different voice tone,
   under sampling only.

Both are single observations on one arm. Watch for them in arm A; if they recur
they are their own problem, not the trim's.

### Recommendation: score speech and tail separately, with the VAD already written

Run `analysis/trim_tails.py`'s `speech_probs()` over the **generated** wavs and
report **speech seconds and tail seconds per file**. The Silero VAD is already
validated against this speaker's material, so this converts the observation above
into a number, ranks checkpoints **without** touching the saturated timbre metric
(93.6% zero-shot against 93.4% for real recordings), and makes *tail seconds* the
direct A/B statistic. Duration-vs-base stays the cross-check. **This is the
readout arm A should be judged on.**

### Four bugs found this run, all fixed, all of which cost real time

1. **`SPEAKER` case silently poisons every generation.** `sft_12hz.py:150-151`
   writes `talker_config["spk_id"] = {args.speaker_name: 3000}` **verbatim**,
   while `modeling_qwen3_tts.py:2091` looks it up as
   `speaker.lower() not in ...spk_id`. So `SPEAKER="Sid"` trained for 32 minutes,
   saved four checkpoints that passed *every gate*, then failed all ten
   generations with `NotImplementedError: Speaker Sid not implemented` — one line
   after printing `speakers: dict_keys(['Sid'])`. Repaired by rewriting each
   checkpoint's `config.json` to lowercase `spk_id` and `spk_is_dialect`, no
   retraining. `rebuild_checkpoint.py` carried the identical defect and would
   have reproduced it after a 2.34 GiB download and a CPU merge; it now
   lowercases at registration. Cell 1 asserts `SPEAKER == SPEAKER.lower()`.
2. **Every adapter push failed for the whole run.** peft's `save_pretrained`
   writes a model card whose YAML has an empty `base_model:`, and the Hub
   validates repo metadata and rejects the **entire commit**: `Invalid metadata
   in README.md - base_model is not allowed to be empty`. All four per-epoch
   pushes failed while training continued — so the protection patch (j) exists to
   provide was silently absent for this run too, the second consecutive run where
   recoverability was theoretical. Fixed with `ignore_patterns=["README.md"]`.
   The four adapters were recovered from local disk and verified on the Hub under
   `untrimmed/checkpoint-epoch-{3,7,11,15}`, each carrying
   `adapter_config.json`, `adapter_model.safetensors` and
   `speaker_embedding.safetensors`.
3. **`huggingface_hub` version skew — and both obvious repairs are wrong.** Colab
   preinstalls hub 1.28.0; step 2 installs the `transformers==4.57.3` that
   qwen-tts pins, and transformers <5 requires hub <1.0, so pip *replaces the
   files* with 0.36.2 while the 1.28.0 module objects stay live in the kernel.
   Because hub lazy-loads submodules the mismatch surfaces much later — at 3b, as
   `AttributeError: module "huggingface_hub.constants" has no attribute
   "HF_HUB_ENABLE_HF_TRANSFER"`. Reinstalling 1.28.0 breaks the transformers pin
   and moves the failure into the training subprocess; restarting the runtime can
   hand you a new VM. Fixed with `hub_py()`, which runs hub calls in a subprocess
   at one consistent on-disk version. 3b and step 4 use it; GATE 2b reports the
   skew without repairing it.
4. **In-kernel uploads are not exempt from (3).** `upload_file` lazily imports
   the xet upload path, and `XetUploadProgressReporter` is a 1.x symbol, so all
   nine sample pushes failed with `cannot import name
   "XetUploadProgressReporter"`. 6b's `upload_folder` survived only because that
   repo is not xet-backed. `push_samples()` and step 8 need the same subprocess
   treatment.

Artifacts: adapters at `…-voice-lora` under `untrimmed/`, samples at
`…-voice-tts` under `finetuned/untrimmed/`.

---

## 2026-09-09 — ARM A, trimmed, and the TWO-ARM RESULT

`DATASET_REPO=…-voice-tts-trimmed` @ `main`, `ARM="trimmed"`. GATE 4: 224 clips,
**24.9 min**. 448 updates, 16 epochs, saves 3/7/11/15, ~35 min. Loss 3.4906 →
1.326; `bad_grads 0`; peak GPU 9.5 GB; GATE 6 OK on all four.

First row code len **86** against untrimmed's **93** — the fewer-codec-frames
fact made concrete, and precisely why the two loss curves must never be plotted
together (untrimmed ran 4.0358 → 1.313; the endpoints look comparable and are
not).

### The result: the trim moved what it was designed to move — VARIANCE

The stated mechanism was replacing tail *variance* (0.016–3.376 s, sd 0.562 s)
with a constant 0.250 s pad, predicting **more predictable** termination rather
than merely shorter. Held-out sentence, sampled, against a same-session base
baseline of **5.84 s** (5.76 ICL / 5.92 x-vector — identical in both arms *and*
identical to the control run, which is what validates it as a stable reference):

| | untrimmed | trimmed |
|---|---|---|
| sampled mean | 6.80 s | **6.24 s** |
| overshoot vs base | +0.96 s | **+0.40 s** (−58%) |
| **sampled spread** | **1.44 s** | **0.48 s** (3× tighter) |
| greedy `codec_eos` | 2/4 | **3/4** |

**The spread row is the result.** Trimmed epoch 15's *greedy* held-out run is
5.92 s against a base of 5.84 s — within **80 ms of the base model**, on the very
decode path the room-tone loop lives on.

Default sentence agrees: greedy eos 3/4 vs 2/4, sampled mean 5.30 s vs 6.62 s
(−1.32 s, −20%). Capped 20.4 s files (excluding the fp16 control): **4 untrimmed
→ 2 trimmed**. User's audible tails: **5 of 10 files → 2 of 10**.

### Three-run chain, objective held constant

| | overshoot vs base |
|---|---|
| 167 clips, untrimmed | **+2.20 s** |
| 224 clips, untrimmed | **+0.96 s** |
| 224 clips, trimmed | **+0.40 s** |

Volume closed most of the gap; trimming closed most of what remained.
**Confound, stated plainly:** arm A is also 6.3% less audio, so "trim" and "very
slightly less data" are not fully separable. Mitigating it: the arms are verified
sample-level prefixes of one another, so trailing non-speech is the *only*
content difference, and the removed audio is by construction the part carrying no
speech.

### WER — read the counts, not the means

From `intelligibility.json` on the Hub, both arms, excluding fp16 and `*_cpu`:

| | untrimmed | trimmed |
|---|---|---|
| files at 0.0% | 10/16 | **11/16** |
| files >15% (degraded) | 3 | **1** |
| mean | 6.2% | 7.0% |
| mean, worst file dropped | 4.6% | **2.9%** |
| base ICL / x-vector | 0.0% / 0.0% | 0.0% / 0.0% |

At n=16 each arm is dominated by a single outlier, which is why the means invert
the ranking the counts give. Untrimmed's three degraded files: `ft_3_fp32_greedy`
**25.0%** — Whisper stops at "ring the bell", *objectively confirming the
truncation the user heard*; `ft_11_heldout_samp` 31.2% ("burnt garlic onion",
"the ring in just top"); `ft_7_heldout_samp` 18.8%. Trimmed's one:
`ft_3_heldout` **68.8%**, "The kitchen smells of… burnt. Burnt." in a 20.4 s
capped file — a repetition collapse, worse than anything untrimmed produced, and
at epoch 3, the least-trained checkpoint in both arms.

### Two corrections to the earlier record

1. **WER is decoupled from NOISE tails but COUPLED to REPETITION tails.** This
   file previously predicted Whisper would hallucinate words over a long noise
   tail; measured false — `no_speech_prob` suppression handles broadband noise,
   so a 20.4 s file with ~15 s of room tone scores 0.0%. But the stronger claim
   ("WER reads articulation only, fully decoupled from termination") **overshoots,
   and this arm's own worst file disproves it**: `ft_3_heldout` at 68.8% is
   "burnt. Burnt." — a termination failure expressed as *text* rather than as
   noise. That distinction matters directly here: trimmed's single outlier is the
   coupled kind, and it is what lifts trimmed's raw mean (7.0%) above untrimmed's
   (6.2%) while trimmed wins on every other cut.
2. **Epoch identity does not survive the A/B.** Untrimmed failed at 3 and 15;
   trimmed failed at 11 — same clips, same val split, same 448 updates, only
   tails differ. With 4 checkpoints × 1 sentence per cell, per-epoch claims are
   unsupported and the **arm-level aggregate is the interpretable unit.** This
   retires the control run's "epoch 11 is best" flag for good.

Also resolved: the ambiguous duplicate line in the earlier 7c pass was
`ft_15_cpu.wav` (trimmed), which scores 43.8% — "You will be able to absorb the
father's side gate". It is the 7b CPU diagnostic, not a GPU checkpoint, so it
does not count against the arm.

### Artifacts and housekeeping

Adapters under `untrimmed/` and `trimmed/` in `…-voice-lora`, four checkpoints
each with `adapter_config.json`, `adapter_model.safetensors` and
`speaker_embedding.safetensors`. Samples and `intelligibility.json` under
`finetuned/{arm}/` in each arm's dataset repo, 20 wavs + 1 json each.

**To delete:** `finetuned/ft_2_cpu.wav` sits un-namespaced at the root of the
untrimmed dataset repo, a stray from an earlier session. Remove it so nobody
later reads it as arm data.

### Notebook changes made during these runs

`push_samples()` and step 8 upload via a subprocess (in-kernel `upload_file` dies
on the xet import against hub 0.36.2); 7e writes `wer.py` and runs it in a
subprocess for the same class of reason, with the measured 11–12 GB host-RAM
warning in the comment; cell 1 asserts `SPEAKER == SPEAKER.lower()`; patch (j)
passes `ignore_patterns=['README.md']`; `hub_py()` plus GATE 2b report the
version skew; `rebuild_checkpoint.py` lowercases the speaker at registration.

---

## 2026-09-09 — THE FREE-TEXT PROBE: the cleanest evidence in the project

Cell 9 ran **4 unseen sentences on epoch 15 in both arms**, on both decode paths,
plus base ICL on the same text. This isolates the room-tone absorbing loop better
than anything else measured, because *nothing but the decode path varies* — same
sentence, same checkpoint index, same arm.

| epoch 15, unseen text | untrimmed samp / greedy | trimmed samp / greedy |
|---|---|---|
| probe1 (digits, "4:45", 212) | 7.12 / 8.24 | 6.24 / 6.56 |
| probe2 (a question) | 5.68 / 8.00 | 4.48 / 4.16 |
| probe3 (proper nouns) | 5.60 / 12.72 | 5.12 / 5.44 |
| probe4 ("Absolutely not.") | 2.96 / **RAN 20.40** | 1.68 / 1.68 |

**Greedy-minus-sampled gap** — the statistic that matters, because a greedy run
that agrees with its own sampled run has no loop to fall into:

    untrimmed  +1.12  +2.32  +7.12  +17.44    mean |gap| 7.00s
    trimmed    +0.32  -0.32  +0.32    0.00    mean |gap| 0.24s
                                              => 29x tighter

*Stated precisely:* trimmed's **signed** mean is 0.08 s and its **mean absolute**
is 0.24 s; the 29× uses mean absolute for **both** arms, which is the right
choice because a −0.32 s gap is still a discrepancy — at 12 Hz the sign on a
±0.32 s gap is frame quantisation, not direction. Untrimmed's gaps are all positive, so both means are
7.00 s there.

Trimmed terminated **8/8** including every greedy run; untrimmed 7/8.

**The argument is complete separation, not a p-value.** Untrimmed's *smallest*
gap (1.12 s) exceeds trimmed's *largest* (0.32 s) — the two sets do not overlap
at all. Contrast the held-out sampled durations, where they do: 6.00 s occurs in
both arms. Complete separation on a mechanism registered *in advance* is a
stronger argument than a spread comparison whose distributions touch.

The exact statistics, so nobody has to reconstruct them: the probe is **paired**
(same 4 sentences in both arms), so the paired sign-flip test is primary, and its
p **floor** at 4 pairs is 0.125 — it is already at that floor and cannot become
more impressive with this design. An unpaired permutation test gives 0.029 but
only by discarding the pairing the design exists to exploit, so **do not quote
it.**

### The fine-tune is now a MORE reliable terminator than zero-shot ICL

**Base ICL ran away on probe1 and probe3 in both arms** (20.40 s — identical
across arms because greedy on the same base and text is deterministic), while
trimmed epoch 15 stopped on every single run.

**Claim it narrowly.** The probes deliberately included digits and proper nouns —
text pre-selected for a failure mode base then went on to show — and base greedy
is deterministic, so 2/4 vs 0/4 is an *observation, not an effect size.* The
supportable claim is: **ICL is not an unconditional bar; it fails on digit and
proper-noun text where the fine-tune does not.** Not a general unseen-text
result.

Narrow as it is, it is the **first measured axis on which the fine-tune beats
base**, and it sharpens the deployment case in `FINETUNING.md` §2 beyond "no
reference audio needed at inference". It does not touch timbre, where the metric
remains saturated.

`probe4` at **1.68 s on both decode paths** is short-utterance behaviour
surviving intact — exactly what script_3 #73–77 were recorded to capture.

### Trimmed arm, perceptual pass (user's own listening, normalised)

Quoted here because the source is an untracked, gitignored scratch file and this
is the only durable record:

| file | rms | dur | by ear |
|---|---|---|---|
| `ft_11_fp32_sampled` | 0.0145 | 4 s | correct |
| `ft_15_fp32_sampled` | 0.0242 | 4 s | correct |
| `ft_3_fp32_sampled` | 0.0093 | 4 s | correct; "twice" → "duice" |
| `ft_15_fp32_greedy` | 0.0137 | 5 s | correct |
| `ft_7_fp32_sampled` | 0.0119 | 6 s | correct; "ring_ding" |
| `ft_7_fp32_greedy` | 0.0085 | 9 s | correct; noise 5–9 s |
| `ft_3_fp32_greedy` | 0.0104 | 12 s | correct but **spoken slowly** |
| `ft_11_fp32_greedy` | 0.0076 | 20 s | correct; noise 5–20 s |
| `ft_15_cpu` | 0.0145 | 5 s | **first half garbage** ("another language"), then correct — the 7b CPU diagnostic, scores 43.8%, not a GPU checkpoint |
| `ft_15_fp16_greedy` | 0.0148 | 20 s | whole file noise, no words (expected fp16 control) |

**Audible tails: 2 of 10, against 5 of 10 untrimmed.** Three of the four sampled
files come in at 4 s — shorter than the untrimmed arm's clean files at 5 s — and
the two remaining tails are on greedy. The `ft_15_cpu` line was the ambiguous
duplicate in the raw notes; it is resolved as the CPU diagnostic.

### Significance: consistent in direction, no single measure significant

Stated plainly because the result is worth not overselling. Exact tests:

| comparison | p |
|---|---|
| held-out range (**predicted in advance**) | **0.057** |
| held-out mean | 0.143 |
| held-out sd | 0.143 |
| greedy `codec_eos` 3/4 v 2/4 (Fisher) | 1.000 |
| audible tails 2/10 v 5/10 | 0.350 |
| files >15% WER 1/16 v 3/16 | 0.600 |

The p **floor** at 4 v 4 is 0.029, so **nothing in this design can be strongly
significant.** The honest sentence is: *consistent in direction across seven
correlated measures, no single measure significant at n=4.* A sign test across
those seven would report p≈0.008, but every one of them is a function of tail
length, so that figure is inflated and **must not be quoted.**

`greedy codec_eos` at p=1.000 independently confirms there is no power to rank
individual checkpoints at 4 checkpoints × 1 sentence — consistent with epoch
identity not replicating across the arms.

### An unplanned control worth keeping

Base ICL produced **identical 20.40 s** runaways on probe1 and probe3 in *both*
arms. Greedy on the same base weights and the same text is deterministic, so that
identity confirms base weights, decode path and environment were the same across
the two arms. It was not designed as a control, and it strengthens every other
comparison in this section.

### Artifact inventory — verified name-by-name against the Hub

| where | what |
|---|---|
| `…-voice-lora` (model) | **8 adapters**, `{untrimmed,trimmed}/checkpoint-epoch-{3,7,11,15}/`, 90.8 MiB each, all with `adapter_config.json` + `adapter_model.safetensors` + `speaker_embedding.safetensors` |
| each arm's dataset repo | `finetuned/<arm>/` 20 run wavs + `intelligibility.json`; `finetuned/<arm>/probe/` 12 probe wavs + `probe_texts.json` |
| local mirror | `dataset/finetune_out/finetuned/` — verified 20 + 12 per arm, **65 wavs / 27 MB**, both `intelligibility.json` and both `probe_texts.json` present |

0 missing, 0 byte-size mismatches. The local mirror is gitignored
(`.gitignore:14`) and must stay that way — it is his voice and **the repo is
public.**

**Two inventory accuracy notes.** The untrimmed repo carries **12 duplicate probe
paths** at `finetuned/untrimmed/` (same names, same bytes as the `probe/` copies)
because step 8 was re-run after the probe cell and the probes match its `ft_*.wav`
glob — harmless, but **do not report 32 distinct samples for that arm.** And
`finetuned/ft_2_cpu.wav` still sits un-namespaced at that repo's root from an
earlier session; **delete it** so nobody later reads it as arm data.

**Deliberately not saved:** the eight 4.2 GB merged checkpoints — rebuild from
base + adapter with `analysis/rebuild_checkpoint.py`, which is the entire point of
the per-epoch adapter push; `train_with_codes.jsonl` (re-tokenises in ~2 min); and
`gen.py` / `wer.py`, which the cells write.

⚠️ **`rebuild_checkpoint.py` has never been run end to end**, and it was edited
today by *two* sessions (an `--arm` change and the speaker-case fix). It is the
stated fallback for the eight 4.2 GB merged checkpoints that were deliberately
not saved — i.e. **an untested recovery path for the only artifacts not on
disk.**

**Recommendation: run it once end to end against `trimmed/checkpoint-epoch-15`
now, while the adapters are fresh.** Finding its bugs the day you actually need a
checkpoint back is the worst time to find them.
