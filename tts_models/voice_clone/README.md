# Voice cloning experiment — Qwen3-TTS

Cloning **my own voice** with Qwen3-TTS. This is an *experiment*, not a utility.
Nothing in here is wired into the Kokoro Speak app or the MCP server — see
`../CLAUDE.md` for what must not move.

**Status (2026-09-08): the timbre metric was broken and every percentage on this
page is invalid.** `timbre_score.py` never passed a sample rate to
`extract_speaker_embedding`, whose `sr` parameter defaults to 24000 and whose guard
therefore never fired, so the 48kHz reference was decoded at half speed. Corrected,
zero-shot ICL is **93.6%**, not 55.1% — and 25 real recordings of the speaker score
**93.4% median**, so the metric has no headroom left and cannot rank fine-tunes at
all. Use WER, duration-vs-base and listening. `LEGACY_RATE=1` reproduces the old
numbers exactly for archaeology.

Separately, the LoRA training objective was wrong until 2026-09-08 (upstream shifts
labels twice — issue #337 / PR #278), which invalidates every fine-tune result taken
before that date, including the 9.5%.

**The objective fix is now validated.** A control run holding the data constant at
167 clips / 20.0 min took `codec_eos` emission from **1 of 10 to 7 of 8** GPU fp32
generations, and
initial loss from 12.30 — which is *above* the 10.3175 of uniform guessing on this
weighted-sum objective, i.e. worse than random — to 3.4708. The speech is correct
and in the right voice in every fp32 file. What remains is a **trailing room-tone
tail** learned from the clips (median 0.780 s, 11.9% of audio), which makes greedy
decoding loop; see `FINETUNING.md` §5 and `RUNS.md`.

---

## The two mechanisms

| | Zero-shot clone | Fine-tune |
|---|---|---|
| What changes | nothing — weights are frozen | the weights themselves |
| Input at generation | reference clip, every single time | just `speaker=SPEAKER` |
| Model | `Qwen3-TTS-12Hz-0.6B-Base` | Base → a CustomVoice-style checkpoint |
| Speaker encoder | present (8.9M params) | **`None`** — `tts_model_type != "base"` |
| The other mode | — | **unavailable: they are mutually exclusive** |
| Result | ~~55.1%~~ | ~~9.5%~~ (all timbre percentages below predate the 2026-09-08 reference-rate fix and are INVALID; see `analysis/timbre_score.py` and `FINETUNING.md` §8) |

**Fine-tuning costs you zero-shot ICL, and that is now the decisive trade.**
`generate_voice_clone` requires `tts_model_type == "base"`
(`qwen3_tts_model.py:548`) and `generate_custom_voice` requires `custom_voice`
(`:788`), so one checkpoint cannot do both — and a `custom_voice` checkpoint has
`speaker_encoder = None` (`modeling_qwen3_tts.py:1822`), so it cannot embed a
reference take even in principle. With ICL already at the metric's ceiling, the
honest case for fine-tuning is **deployment**: a named speaker with no reference
audio at inference, style control, no ICL prompt overhead. Not timbre. To evaluate
both from one load, load the *base* and register adapters at runtime —
`notebooks/qwen3tts_infer_colab.ipynb` does this.

`-Base` is the voice-clone model (it ships a `speaker_encoder`, 8.9M params).
`-CustomVoice` is the named-speaker model — it is Base *minus* the encoder,
carrying 9 preset Qwen voices at ids 2861–3066. Fine-tuning starts from Base
(Qwen's docs designate it as the FT base) and produces a CustomVoice-style
checkpoint with your `SPEAKER` name registered at id 3000.

## The measurement

`analysis/timbre_score.py`. Raw cosine between speaker embeddings means nothing
on its own, so both ends are anchored in **matched conditions**:

```
pct = 100 * (cos - floor) / (ceiling - floor)
```

* **ceiling 0.9956** — split-half of the reference against itself. Same person,
  mic, room, bandwidth. This is the highest score physically achievable.
* **floor 0.8432** — mean of Kokoro, Piper, macOS `say`, Inflect.

0% = generic TTS, 100% = indistinguishable from me.

Two calibration errors that inflated the number before they were caught:

1. The first negative control was `sample_for_tts.wav`, which scored **0.9795 —
   higher than either clone**, because it was my own voice. A negative control
   has to be a different speaker.
2. Comparing a 48kHz reference against a 16kHz capture produced *"123.2% of the
   way to you"*. Bandwidth mismatch breaks the scale; split-half fixes it.

Four floor voices rather than one, because any single voice may sit unusually
close or far. The spread is real, though these particular numbers are pre-fix: Kokoro alone is 12.7%, Piper is −6.4%.

## Results

> **These figures are archived, not current.** All of them were computed against a
> half-speed reference (see Status). The *cosines* are real measurements; the
> *percentages* are not, because the reference embedding they were compared to was
> wrong. Reproduce them with `LEGACY_RATE=1`. Corrected, zero-shot ICL is 93.6% and
> the scale is saturated.

| | cosine | scale (INVALID) |
|---|---|---|
| ceiling (me vs me) | 0.9956 | 100% |
| **zero-shot ICL** | 0.9272 | **55.1%** (spread 1.0pp over 3 runs) |
| zero-shot x-vector | 0.9028 | 39.1% (spread 12.3pp) |
| Kokoro | 0.8626 | 12.7% |
| **full fine-tune, 1.7 min** | 0.8577 | **9.5%** |
| floor | 0.8432 | 0% |

### Zero-shot: 55% is a method ceiling

Three references, escalating in quality, all scored on the same scale:

Pre-fix percentages again — but the *ranking* here survives the metric fix, because
all three were measured the same wrong way, and picking a reference take is what this
table was for.

| Reference | ICL (INVALID scale) |
|---|---|
| `voice_ref/` — conversational, 16kHz | ~39% |
| `voice_ref2/` — phonetically varied, *performed* | ~39% |
| `voice_ref3/` — purpose-written conversational, 48kHz | **55.1%** |

Then it stopped moving. Bandwidth raised 16k→48k, transcript verified
word-accurate, script rewritten conversational, duration extended — the last two
bought nothing. A single reference clip carries a bounded amount of speaker
information, and reference-side levers are exhausted.

**ICL beats x-vector by 16 points** and is far more stable (1.0pp vs 12.3pp
spread). The branch is literally `use_icl = ref_audio is not None and ref_text is
not None`. One x-vector run produced 12.08s of audio for a 5.5s sentence.

Note that *performed* delivery scored no better than an ordinary take. Read the
recording scripts conversationally, not theatrically.

### Fine-tune: failed on data volume, not method

29 utterances / 1.7 min, lr 2e-5, 3 epochs, T4. Loss 11.59 → 4.07. Output was
noisy and unintelligible, scoring **below Kokoro**.

The loss curve is the tell. `zero0303/qwen3-tts-ljspeech-finetuned` on the Hub
used **200 samples** over 3 epochs and went 20.4 → 10.7. Ours fell *further* on
*less* data — the signature of memorising 29 clips rather than learning a voice.

Every comparable run on the Hub also uses a far lower LR:

| Model | Data | LR | Epochs |
|---|---|---|---|
| `zero0303/…ljspeech-finetuned` | 200 samples | 5e-6 | 3 |
| `duarteocarmo/…0.6B_e10_l1e6` | 200 samples | 1e-6 | 10 |
| `kgptalkie/…baraq-obama` | single speaker | 2e-6 | 5 |
| `g-group-ai-lab/gwen-tts-0.6B` | ~1000 hours | — | — |
| **ours** | **29 / 1.7 min** | **2e-5** | **3** |

**More epochs cannot fix this.** 29 clips contain a fixed amount of information
about how I sound; extra passes fit those 29 harder without adding a single new
phoneme or intonation pattern.

## Layout

```
voice_clone/
  notebooks/    qwen3tts_finetune_colab.ipynb   full FT, 13GB peak, run on T4
                qwen3tts_lora_colab.ipynb       LoRA trial, ~5GB peak, UNTESTED
  scripts/      script_{1,2,3}_*.txt            ~40 min of recording material
  recordings/   voice_ref/   take 1, conversational 16kHz    -> ~39%
                voice_ref2/  take 2, phonetic + performed    -> ~39%
                voice_ref3/  take 3, conversational 48kHz    -> 55.1%  (the reference)
  dataset/      finetune_data/  29 utts at 48kHz + train_raw.jsonl
                finetune_24k/   same, resampled to the tokenizer's native 24kHz
  analysis/     timbre_score.py    the metric — run this on anything new
                build_dataset.py   Parakeet-segmented utterances -> train_raw.jsonl
                history/           exploratory scripts, kept as a record
  reference/    Qwen3-TTS-EasyFinetuning/  full wrapper: WebUI, Docker, avg embeddings
                Qwen3-TTS-finetune/        thin wrapper, 1.7B-only
                upstream_sft_12hz.py       pristine copy, for diffing the patches
```

Training data lives in a **private** HF dataset repo, set as `DATASET_REPO` in
cell 1 of the notebook (Colab cannot use the browser upload widget from a
terminal-connected client).

## The five upstream patches

`sft_12hz.py` is written for the **1.7B on an A100**. Cell 3 of the notebook
resets it from git and re-applies all five, so it is always patched from pristine:

| | |
|---|---|
| **a** | `flash_attention_2` → `sdpa`. FA2 needs Ampere+; T4 is Turing. |
| **b** | Drop `log_with="tensorboard"` — needs a `logging_dir`, and `init_trackers` is never called. Dead config that only crashes. |
| **c** | `mixed_precision="bf16"` → `fp16`, weights → **fp32**. T4 has no bf16 hardware, and `accelerate` wraps the optimizer in a `GradScaler` which throws on fp16 gradients — AMP needs fp32 masters. |
| **d** | **Upstream bug.** `text_embedding` outputs `text_hidden_size`=2048 in both sizes, but talker `hidden_size` is 2048 on the 1.7B and **1024** on the 0.6B. A `text_projection` MLP bridges it and every inference path uses it; `sft_12hz.py:89` does not. Invisible on the 1.7B, a shape error on the 0.6B. Confirmed independently — `Qwen3-TTS-EasyFinetuning/src/sft_12hz.py:706` has the identical fix. |
| **e** | 8-bit Adam. See below. |

`shutil.copytree(MODEL_PATH, ...)` also needs `--init_model_path` to be a real
local directory, not a hub id — otherwise it raises `FileNotFoundError` *after*
the epoch has trained. Cell 3b snapshot-downloads it first.

## Memory: "0.6B" is marketing

Read straight from the safetensors header:

| | 0.6B-Base | 0.6B-CustomVoice |
|---|---|---|
| `talker.model` | 754.8M | 754.8M |
| `talker.code_predictor` | 141.6M | 141.6M |
| `talker.text_projection` | 6.3M | 6.3M |
| `talker.codec_head` | 3.1M | 3.1M |
| `speaker_encoder` | **8.9M** | absent |
| **total** | **914.6M** | 905.8M |

Full fp32 AdamW = weights 3.7 + grads 3.7 + states 7.3 = **14.6GB**, against
14.56GB usable on a T4. It OOMs inside `optimizer.step()`, where Adam lazily
allocates `exp_avg`/`exp_avg_sq`. **Batch size is irrelevant** — optimizer state
does not depend on it. 8-bit Adam drops states to 1.8GB; observed peak ~13GB.

## Using your own voice

My recordings and the dataset built from them are deliberately not in this repo
(`.gitignore` covers `recordings/` and `dataset/`). To run it on yourself:

1. Record the passages in `scripts/*.txt` — one continuous file per script,
   same room and mic throughout. Drop them in `recordings/raw/`.
2. `VOICE_REF=recordings/raw/<your first take>.wav python analysis/build_dataset.py`
3. Set `DATASET_REPO` and `SPEAKER` in cell 1 of either notebook, push
   `dataset/finetune_data/` to your own private HF dataset repo, and run it.
4. Score the output: `VOICE_REF=... python analysis/timbre_score.py out.wav`

Pick the reference take once and never change it — the ceiling and floor are both
measured against it, so every percentage in this README moves if it does.

## Why the dataset is 24kHz, not 48kHz

Record at 48kHz, but **train on 24kHz**. This is a real requirement, not a
size saving.

`speech_tokenizer/preprocessor_config.json` is an `EncodecFeatureExtractor`
with `"sampling_rate": 24000`. Nothing in the pipeline resamples for you:

* `reference/upstream_dataset.py:45` loads with `sr=None` and `:105` asserts
  `sr == 24000` — *"Only support 24kHz audio"*. Both third-party forks inherit
  it verbatim; the fork's reworded message ("Audio should be resampled before
  calling") says the same thing more explicitly, but is not upstream's text.
* `reference/Qwen3-TTS-EasyFinetuning/src/dataset.py:46` forces
  `librosa.load(x, sr=24000)`, and its pipeline resamples to 24k up front.

Feeding 48kHz does not corrupt anything quietly — it fails loudly. Training
imports that same loader (`upstream_sft_12hz.py:23` is `from dataset import
TTSDataset`), so a 48kHz set dies on an `AssertionError` at the first batch,
roughly 15 minutes in, after the base download and tokenisation have already
burned GPU time.

Nothing is lost: 24kHz gives 12kHz Nyquist and the mel `fmax` is 12000, so the
model never looks higher. The Voice Memos source is 62kbps lossy AAC with real
content only to ~8kHz regardless of its 48000 container.

Use `scipy.signal.resample_poly(a, 24000, 48000)` — polyphase at an exact 2:1
ratio. Recovered verbatim in `analysis/history/make_24k.py`. Do not substitute a
different resampler: `dataset/finetune_24k/` is what produced the (invalidly scored) 9.5% result, so
changing resamplers would make a new run differ by more than its content.

## Reproducing

```bash
cd analysis
../../.venv/bin/python timbre_score.py                 # baseline table
../../.venv/bin/python timbre_score.py /path/to/new.wav
```

The four floor voices (`../../output_*.wav`) are **gitignored generated output**.
If missing, regenerate from `tts_models/`: `run_kokoro.py`, `run_piper.py`,
`run_say.py`, `run_inflect.py`.

## Next

0. **Trim the trailing room tone first** — it is a proven defect and a cheaper
   lever than more audio. The clips teach `speech → 0.780 s of room tone → eos`
   (11.9% of all audio), which makes greedy decoding loop; see `FINETUNING.md`
   §5. `analysis/trim_tails.py` (Silero VAD) is wired into `build_dataset.py`
   and documented in **`TRIMMING.md`** — parameters live there, not here.
   **Validated 2026-09-09 by a two-arm A/B: it works.** Sampled termination
   spread went 1.44 s → 0.48 s (3× tighter) and overshoot vs a same-session base
   baseline +0.96 s → +0.40 s; degraded-WER files 3 → 1. Three *earlier* designs
   were found broken *by ear, not by any statistic* — two silently produced clips
   shorter than their own labels — so re-verify by ear if the parameters change.
   `NO_TRIM=1` rebuilds the pre-trim dataset. Do not touch interior silence.
1. Record `scripts/script_{1,2,3}_*.txt` — same room, mic and distance as
   `voice_ref3`. ~40 minutes total. **No longer clearly the binding
   constraint:** "data volume is the limit" was inferred from the 9.5% run,
   which trained a shifted objective *and* was scored on the broken metric.
   Keep volume as its own variable, moved after the trim.
2. `analysis/build_dataset.py` to re-segment. The current three-script set gives
   224 clips / 26.56 min (167 / 20.0 min trained the validated run).
3. Run the **LoRA** notebook first: 23,789,568 trainable params of 929,578,240
   (2.56%) means far less capacity to memorise, which is exactly what went wrong
   at 1.7 min. Peak GPU 9.0 GB. Note the *merged* checkpoints patch (g) writes
   are 4.1 GB each — it is the bare **adapter** that is small, at 91 MiB, and
   patch (j) pushes it per epoch so a recycled Colab VM costs a download rather
   than the whole run.
4. Drop LR to 5e-6 for full FT (LoRA wants 1e-4 — adapters start at zero).
5. Do **not** score against 55.1% — it was a measurement artifact. Generate a
   same-session zero-shot ICL baseline and compare against that instead; the
   training notebook's 7d cell does exactly this. And do not expect the timbre
   score to settle anything: corrected zero-shot already sits at the median of
   real recordings of the speaker.

### Open threads

* ~~All six GPU generation runs failed silently; only CPU/fp32 completed.~~
  **Diagnosed and closed 2026-09-08.** It was fp16, and the mechanism is a
  chain: fp16 → non-finite logits → `multinomial` on NaN probabilities (CUDA
  does *not* validate) → an out-of-range token id → the embedding assert at
  `modeling_qwen3_tts.py:1684`. A 2×2 over precision and sampling separated
  them: fp16+sampled dies at `TensorCompare.cu:109`, fp16+greedy *survives*
  (so sampling is the necessary second ingredient), and fp32 generates cleanly
  on GPU in both modes. Once that assert fires the CUDA context is dead for the
  whole process, so **restart the runtime, not the cell** — which is why
  generation runs in a subprocess. Earlier "greedy" runs were never greedy:
  `subtalker_dosample` defaults to `True` independently
  (`qwen3_tts_model.py:325/346`), so the code predictor sampled every time.
* `EasyFinetuning/src/embed_speaker.py:231` **averages** the speaker embedding
  across all clips; we use a single 10s `ref.wav`. Free improvement, untried.
* `sruckh/Qwen3-TTS-finetune` changes `hidden_states[codec_mask[:, :-1]]` to
  `[:, 1:]` in the sub-talker loss. Tracing `dataset.py`, `[:, 1:]` looks
  correct — `hidden[p]` predicts position `p+1`, so code at `q` needs
  `hidden[q-1]`. But EasyFinetuning keeps `[:, :-1]`, so the forks disagree and
  this is unverified. Both shapes match, so it never crashes; it would just
  train the sub-talker on leaked input.
* Community **LoRA/QLoRA** adapters for this base exist even though upstream
  ships no PEFT path: `aguken-ai/…-hi-LoRA-Finetuned-BNB-NF4` (4-bit),
  `loubna1101/Qwen3-TTS-Darija-LoRa` (single-speaker custom voice — closest
  match to this use case).
