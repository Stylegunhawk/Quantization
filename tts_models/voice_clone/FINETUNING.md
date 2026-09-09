# Fine-tuning Qwen3-TTS — pipeline notes

Companion to `README.md`. That file covers the *experiment* (what we're cloning,
how it's scored, why zero-shot beat the first fine-tune). This file covers the
*pipeline*: what upstream actually does, every patch we apply to it and why, and
— the part worth your time — the mistakes made getting here and what each cost.

Everything below was verified against the pinned clone at
`reference/Qwen3-TTS` (commit `022e286`), not recalled. **Line numbers are
pinned to that commit.** `reference/upstream_sft_12hz.py` is a byte-identical
copy; the notebook's simulator asserts they match, so an upstream push cannot
silently invalidate a citation here.

Status as of **2026-09-08**: **patch (i) is validated. The objective fix
works.** A control run — same 167 clips / 20.0 min as before, so the objective
was the only changed variable — took `codec_eos` emission from **1 of 10 to 8 of
9** on fp32. Two independent reads agree:

| | old objective | patch (i) |
|---|---|---|
| generations emitting `codec_eos` | 1 / 10 | **8 / 9** |
| initial loss vs random (10.3175, §6) | 12.30 = **+1.98 nats, worse than random** | 3.4708 = **−6.85 nats** |
| final loss | 2.32 | 1.2020 (335 updates) |

Starting *above* random is the signature of a shifted objective; starting well
below it means the frozen base already matches the labels at update 0. Health
was clean throughout: `bad_grads: 0` across 144 log lines, host RSS flat at
7.92 GB, peak GPU 9.0 GB, 4/4 checkpoints verified trained.

**Two defects remain, and neither is the method.** (1) The training clips carry a
trailing room-tone tail, which the model learned — see §5. (2) The timbre metric
was reading its reference at the wrong sample rate and is now known to be
saturated — see §8. Full write-up: `RUNS.md`.

Two evaluation defects were also fixed: the default test sentence was *verbatim*
the first line of `ref.wav`'s own transcript, and the zero-shot baseline needs
`ref_text` (ICL is the published mode; x-vector is the weaker one — the
percentages once quoted here were invalid, see §8) — a matched
`ref_icl.wav`/`ref_icl.txt` pair now lives in the HF dataset.

---

## 1. Run it

Notebook: `notebooks/qwen3tts_lora_colab.ipynb`, on a Colab T4. One pass, top
to bottom; its header carries the cell-by-cell order and the expected output of
each gate.

If the notebook changes mid-session, replace the affected cells rather than
restarting — a live runtime keeps its clone, patched file, base model and
tokenised dataset, and cell 4 re-patches from pristine so it is always safe to
re-run. (A separate `_PATCH.ipynb` was used for this and then deleted: a
hot-swap file that lags the notebook it patches is worse than no file.)

Order: GPU check → install/clone → patch → base download → dataset pull →
tokenise → verify → train → generate → listen (7c) → held-out greedy (7d) →
held-out sampled (7d-b) → WER → curve → push.

**7d-b is not optional.** 7d's `run()` hardcodes `--greedy`, and greedy is the
room-tone absorbing loop (§5), so 7d alone scores the generalisation test only
on the path that fails: it reported 2/4 checkpoints terminating where the sampled
pass reported 4/4.

**A recycled Colab VM has already cost this experiment one complete run** — 29
minutes of training plus every generated sample, because the upload was the last
cell. Patch (j) pushes the 91 MiB adapter per epoch, so recovery is a download
rather than a retrain.

Set `DATASET_REPO`, `ADAPTER_REPO`, `SPEAKER` and `ARM` in cell 1. **The repo ids
are placeholders on purpose — this repo is public and they are not.** Cell 1
asserts you changed both. `ARM` (`"untrimmed"` / `"trimmed"`) namespaces the
adapter and sample uploads for the trim A/B; without it the second arm's
`checkpoint-epoch-3` silently overwrites the first arm's.

Cell **1a** asks for the HF token once and every later step reuses it, via
`HF_TOKEN` so the `sft_12hz.py` subprocess inherits it. **It must be a WRITE
token, and 1a checks that** — see (j) below for why checking it there rather than
at epoch 3 matters. Re-run 1a with a fresh token if a push 403s; nothing caches
the old one.

---

## 1b. What is upstream's and what is ours

`reference/Qwen3-TTS/finetuning/` is the entire official fine-tuning offering —
four files, ~18KB:

| File | What it is | How we use it |
|---|---|---|
| `README.md` | a 4-step workflow: JSONL → codes → SFT → inference | followed in outline, diverged from in specifics (below) |
| `prepare_data.py` | extracts `audio_codes` with the 12Hz tokenizer | **run verbatim**, upstream flags, never edited |
| `dataset.py` | `TTSDataset` + `collate_fn` — builds the text/codec channels, the EOS label, the speaker slot | **never touched.** Imported by `sft_12hz.py`. §2 quotes it because it defines the label layout, not because we change it |
| `sft_12hz.py` | the training loop | **patched in place**, 9 patches (§3), from pristine each run |

Written by us, with no upstream counterpart:

* **the notebook** — orchestration, the eight verification gates (§4), resource probing
* **`gen.py`** — replaces the README's 6-line inference snippet, which cannot run
  here (below)
* **`analysis/build_dataset.py`** — produces `train_raw.jsonl` in upstream's
  documented format from raw recordings plus script text
* **`analysis/timbre_score.py`** — the metric. Upstream ships none

Upstream has **no PEFT path at all**: `sft_12hz.py` is full fine-tuning only, and
the README never mentions LoRA. Patches (f) and (f2) inject it.

### Where we deliberately diverge from the README

Not stylistic — each of these fails outright as written, on this hardware or with
this checkpoint:

| README says | We do | Why |
|---|---|---|
| `--init_model_path Qwen/Qwen3-TTS-12Hz-1.7B-Base` (a **hub id**) | a local `snapshot_download` path | `sft_12hz.py:128` does `copytree(MODEL_PATH, ...)`, which needs a real directory. A hub id raises `FileNotFoundError` **after** the first epoch has already trained. The README's own command cannot complete. |
| `dtype=torch.bfloat16` | fp32 | T4 is sm_75; bf16 is emulated and crawls (§3c) |
| `attn_implementation="flash_attention_2"` | `sdpa` | flash-attn needs sm_80+ (§3a) |
| `--lr 2e-6` (step 3) / `2e-5` (shell script) | `1e-4` | those are full-FT rates, and the README contradicts itself between its two examples. LoRA adapters start at zero and must travel |
| `--batch_size 32` (step 3) / `2` (shell script) | `2` | 32 will not fit in 15GB at any precision |
| `--num_epochs 10` / `3` | `16` | with `gradient_accumulation_steps=4` hardcoded, 3 epochs is ~63 weight updates (§2) |
| inference from `output/checkpoint-epoch-2` | newest complete checkpoint | hardcoding it 404s when a run saved fewer epochs — `from_pretrained` treats the missing directory as a hub repo id. We inherited this bug from the README and hit it |
| inference with default sampling | `--greedy` sets **both** sampling flags | the README's snippet samples, which on T4 fp16 asserts (§5) |

The README is written for an Ampere+ GPU and the 1.7B model. On a T4 with the
0.6B, following it literally fails at the `text_projection` shape error (§3d)
before any of the above matters.

### What upstream gets right and we follow exactly

* the JSONL schema — `audio`, `text`, `ref_audio` — which is why GATE 4 asserts
  the key is `audio` (§4)
* "Strongly recommended: use the same `ref_audio` for all samples." We use one
  shared 10s `ref.wav` for all 167 clips
* the three-stage shape: raw JSONL → `prepare_data.py` → `sft_12hz.py`
* single-speaker only. The README says multi-speaker is future work, and the
  speaker is registered at a single id (3000) accordingly

---

## 2. Upstream facts you need before touching anything

### `step` is not a weight update

`sft_12hz.py:44` sets `gradient_accumulation_steps=4`, `:71` wraps the loop body
in `with accelerator.accumulate(model)`, and `:117` guards the clip with
`if accelerator.sync_gradients`. So `optimizer.step()` is a no-op 3 times in 4.

**167 clips at batch 2 = 84 dataloader steps per epoch, but only 21 weight
updates.** Upstream's progress print uses the dataloader counter. Reading a loss
curve against it overstates the run by 4×. Our patched log prints `updates:`
alongside `Step` for exactly this reason.

There is no LR scheduler and no warmup — constant `--lr`. (Checked: nothing
matches scheduler/warmup, and `:62` prepares only model/optimizer/dataloader.)

### The stop token is taught, and it's 2150

`dataset.py` `collate_fn` writes, as the final `codec_0` label of every clip:

```python
codec_0_labels[i, 8+text_ids_len-1+codec_ids_len] = config.talker_config.codec_eos_token_id
```

Training does `labels=codec_0_labels[:, 1:]` against
`inputs_embeds=input_embeddings[:, :-1, :]`, so the **last codec frame is
supervised to predict EOS**, and that position is inside the attention mask.

The base `config.json` gives `codec_eos_token_id: 2150` (not the 4198 default in
`configuration_qwen3_tts.py:393` — the checkpoint overrides it), which matches
the `eos_token_id:2150` generation stops on. Training and inference agree.

EOS is **one label in ~94** per clip, so it's ~1% of the gradient signal. A
model that runs to `max_new_tokens` early in training has not yet relearned it;
that is not evidence of a broken pipeline.

Other ids: `codec_pad_id 2148`, `codec_bos_id 2149`, `codec_nothink_id 2155`.

### The speaker embedding never comes from the table during training

`sft_12hz.py` overwrites the slot directly:

```python
input_codec_embedding[:, 6, :] = speaker_embedding      # from speaker_encoder(ref_mels)
```

and `dataset.py` sets `codec_embedding_mask[i, 6] = False` so the table lookup
there is zeroed first. At save time, `:156` writes that vector into
`codec_embedding.weight[3000]`. At inference,
`modeling_qwen3_tts.py:2095` does `talker.get_input_embeddings()(spk_id)` →
`codec_embedding[3000]` → placed at the same position (`:2171`).

**Consequence that will mislead you:** row 3000 has norm ~9.9 while real codec
rows average 0.49 (sd 0.043) — a z-score of ~220. That is *correct*. Speaker
embeddings and codec token embeddings are different kinds of vector with no
reason to share a scale, and the model was pretrained to receive one at that
position. Base row 3000 is ~0.015 because it's an unused slot.

The speaker encoder has no dropout or batchnorm, so `model.train()` cannot
perturb the captured embedding.

### The two vocabularies never touch

`talker.vocab_size = 3072`, `code_predictor.vocab_size = 2048`
(`configuration_qwen3_tts.py:373` and `:189`). The split is explicit:

| Site | Goes to | Size |
|---|---|---|
| `modeling_qwen3_tts.py:1670` | talker's own embeddings — `codec_0` | 3072 |
| `modeling_qwen3_tts.py:1684` | code predictor's embeddings — groups 1..N | 2048 |

Same split at `:1623`/`:1625` and `:1986`/`:1988`. The predictor's `lm_head` is
`Linear(hidden, 2048)` (`:1168`), so its own tokens are structurally in range,
and speaker id 3000 lands in the talker's 3072 table.

**There is no path for a `codec_0` in the 2048–3071 band to index a 2048-row
table.** We spent two sessions on that hypothesis. It is false.

### `do_sample=False` is not greedy

`do_sample` (talker) and `subtalker_dosample` (code predictor) are independent.
`qwen3_tts_model.py:325` hard-defaults `subtalker_dosample=True` and `:346`
picks it separately, so passing only `do_sample=False` leaves the code predictor
sampling at top_k=50, temperature=0.9 — and its sampled ids feed the embedding
lookup at `:1684`.

Any "greedy" result obtained without setting both flags rules nothing out.

### Base snapshot is 2.34 GiB

`model.safetensors` 1.8 GB + `speech_tokenizer/model.safetensors` 682.3 MB. The
**3.7 GB figure is the fp32 checkpoint we write** (905.8M non-LoRA params × 4),
not the bf16 model we read. Do not use one as a threshold for the other.

---

### Fine-tuning COSTS you zero-shot ICL — the model types are mutually exclusive

This is the most consequential fact in this document and it is not in upstream's
README. `tts_model_type` is a single value in `config.json`, and the generation
methods are hard-gated on it:

| method | requires | source |
|---|---|---|
| `generate_voice_clone` (ICL / x-vector) | `tts_model_type == "base"` | `qwen3_tts_model.py:548` |
| `generate_custom_voice` (named speaker) | `tts_model_type == "custom_voice"` | `qwen3_tts_model.py:788` |

A checkpoint cannot be both. Our patch flips the saved config to
`custom_voice` so the trained speaker is addressable — which means the
fine-tuned checkpoint **cannot do ICL at all**.

It is worse than a missing method. `modeling_qwen3_tts.py:1822`:

    if config.tts_model_type == "base":
        self.speaker_encoder = Qwen3TTSSpeakerEncoder(...)
    else:
        self.speaker_encoder = None

So a `custom_voice` checkpoint has **no speaker encoder at all** — it cannot
embed a reference take even in principle.

**Why this matters more than it looks.** Zero-shot ICL scores 93.6% on the
corrected timbre metric (§6), which is the median of real recordings of the
speaker. Fine-tuning trades away the thing that already works, and the metric
has no headroom left to prove it gained anything in exchange. The honest case
for fine-tuning is therefore **deployment, not timbre**: a named speaker with no
reference audio at inference, instruct/style control, and no ICL prompt
overhead. If none of those matter for a use case, use ICL.

**Updated 2026-09-09 — one measured axis where the fine-tune beats base, claimed
narrowly.** On the free-text probe (4 unseen sentences, epoch 15), base ICL ran
away to the token cap on two of four — the two carrying digits and proper
nouns — while the trimmed fine-tune terminated on 8 of 8 across both decode
paths. **The supportable claim is that ICL is not an unconditional bar: it fails
on digit and proper-noun text where the fine-tune does not.** It is *not* a
general unseen-text result — the probes were pre-selected for exactly that
failure mode, and base greedy is deterministic, so 2/4 vs 0/4 is an observation
rather than an effect size. Timbre is unchanged and still unmeasurable at this
metric's saturation. See `RUNS.md`.

**The consequence for evaluation**: load the BASE and register the adapter at
runtime rather than loading a merged `custom_voice` checkpoint. A base load is a
strict superset — it has the speaker encoder — so flipping `tts_model_type` in
memory serves both the fine-tune and the ICL baseline from one 2.34 GiB load.
`notebooks/qwen3tts_infer_colab.ipynb` does this; `supported_speakers` is a
plain attribute (`:1830`) re-read per call, so the runtime override takes.

## 3. The patches

All applied to `sft_12hz.py` in one cell, from pristine (`git checkout` first —
re-running the cell is idempotent and safe).

| | What | Why |
|---|---|---|
| **a** | `flash_attention_2` → `sdpa` | flash-attn needs sm_80+; T4 is sm_75 |
| **b** | drop `log_with="tensorboard"` | needs a `logging_dir`; `init_trackers` is never called and nothing `.log()`s |
| **c** | `mixed_precision="no"`, fp32 weights | see below |
| **d** | add `text_projection` | **upstream bug** — see below |
| **e** | `AdamW` → `AdamW8bit` | fp32 Adam states are 7.3 GB against 14.56 usable |
| **f** | wrap talker in LoRA | trains 2.56% of weights (23,789,568 / 929,578,240) |
| **f2** | resolve unwrapped talker for `.model` hops | see below |
| **g** | merged save, key renaming, `.clone()` | see below |
| **g2** | atomic checkpoint via `.tmp` + rename | see below |
| **g2b** | don't copytree the base weights | save was writing 1.70 GiB for nothing |
| **g2c** | `del state_dict` + `gc.collect()` | **this is what killed two runs** |
| **g3** | save every 4th epoch + last | 16 × 4.4 GB = 70 GB against ~55 GB free |
| **h** | log grad_norm, updates, bad_grads | upstream computes the norm and discards it |
| **i** | fix label alignment, both losses | **upstream bug — the objective was shifted** |

### (c) Why pure fp32 and not fp16

T4 is Turing: `is_bf16_supported()` returns **True but only via emulation**,
which crawls — so check `get_device_capability()[0] < 8`, never that flag.

Weights must be fp32 regardless: `accelerator.prepare` wraps the optimizer in a
GradScaler, and fp16 weights + a scaler raises *"Attempting to unscale FP16
gradients"*. So fp16 buys only autocast matmuls — measured at ~5–7 minutes on a
~30-minute run. What it costs is the whole GradScaler failure class: on overflow
accelerate **skips `optimizer.step()` and halves the scale, silently**, while
the step counter keeps counting.

fp32 also matches inference, which must be fp32 on pre-Ampere anyway (§5).

**Do not instrument `GradScaler.get_scale()` as a health metric.** It starts at
65536, halves on overflow, and doubles only after `growth_interval=2000`
*consecutive* good steps. A 336-update run never reaches that, so the scale can
only fall or stay flat by construction, and the early drops (the scaler
calibrating — designed behaviour) look identical to the pathology. `grad_norm`
plus a non-finite counter is the honest signal.

### (d) The upstream bug

`text_embedding` is `nn.Embedding(vocab, text_hidden_size=2048)` in both model
sizes, but talker `hidden_size` is 2048 on the 1.7B and **1024 on the 0.6B**.
The model has a `text_projection` MLP (`modeling_qwen3_tts.py:1575`) and every
inference path uses it (`:1978`, `:2079`, `:2124`, …). `sft_12hz.py:89` does
not. On the 1.7B that's invisible (2048→2048); on the 0.6B it's a shape error.

Project first, then mask — the MLP has `bias=True`, so masking last is required
to keep padded positions at zero.

### (f2) PEFT shadows `.model`

`get_peft_model` returns a `PeftModel` whose own `.model` **is** the LoraModel
wrapper, so `model.talker.model.text_embedding` stops reaching the talker's
inner model and raises `AttributeError` at the first training step. One-hop
attribute forwarding rescues `.text_projection` and `.code_predictor`; it cannot
rescue a `.model` hop. Resolve the unwrapped talker once via `get_base_model()`
and use it for embedding lookups — but leave `model.talker(...)` wrapped, since
that is the call LoRA must intercept for anything to train.

### (g) Three ways to save a checkpoint identical to the base model

All three produce a directory that loads clean, generates clean, reports the
right speaker, and contains base weights. **This is the most dangerous failure
mode in the pipeline** because nothing errors.

1. **PEFT key names.** `lora/layer.py:129` does `self.base_layer = base_layer`,
   registering it as a submodule, so every targeted projection saves as
   `q_proj.base_layer.weight`. Stripping only the `talker.base_model.model.`
   prefix leaves that infix; the base model never finds `q_proj.weight` and
   `from_pretrained` leaves those layers at init. **Two** renames are needed.
2. **`.to('cpu')` aliasing.** `Tensor.to('cpu')` returns `self` when already on
   CPU, so the saved dict holds *references* to the merged weights and the
   following `unmerge_adapter()` rewinds the very values being written.
   `.clone()` is load-bearing. Latent on CUDA (where `.to('cpu')` copies), fires
   the moment training runs CPU-only.
3. **The copytree window.** `copytree` brings the base `model.safetensors`,
   `save_file` overwrites it ~30 s later. Die in between and the directory is
   *full size* and wrong. A size heuristic cannot see this. (g2) fixes it.

Guard with in-training asserts on key names, and verify **values** afterwards —
see GATE 6 in §4.

### (g2) Atomic checkpoints

Build in `checkpoint-epoch-N.tmp`, `os.rename` to the final name after
`save_file` returns. Rename within a filesystem is atomic, so a checkpoint
directory either doesn't exist or is complete.

`rmtree(final_dir)` must come **before** `copytree`, not after `save_file` —
`rename` onto a non-empty directory is `ENOTEMPTY`, so deleting last just moves
the window. Step 6 clears `output/` up front so there's nothing to delete.

This retires the old `>= 0.9 * max(size)` filter, which failed in both
directions: it passed a full-size directory holding base weights, and with
exactly one checkpoint `max` was that checkpoint itself, so a truncated
directory cleared its own threshold.

### (g2c) The host-RAM bug that killed two runs

`state_dict` is a plain local in `train()` and nothing frees it, so it survives
from one save to the next — **3.37 GiB** of fp32 CPU tensors. At the next save,
`state_dict = {...}` builds the replacement *in full before rebinding the name*,
so both exist simultaneously:

```
9.02 GiB (after first save) + 3.37 GiB (building second) = 12.39 GiB
                                        Colab cap        = 12.70 GiB
```

**The signature is exact: both runs died at their second save, never a first.**
Run 1 wrote `checkpoint-epoch-0` then died in epoch-1's copytree; run 2 wrote
`checkpoint-epoch-3` then died in epoch-7's. It appeared as a bare `^C` with no
traceback, which reads like a user interrupt and is not one.

This is a cost of choosing fp32 (c): upstream's bf16 state dict is 1.69 GiB, so
even two copies fit. **The fp32 decision was priced in GPU memory and never in
host RAM.**

Fix: `del state_dict, weight` + `gc.collect()` after the rename. Each save also
prints `peak host RSS so far` so you can watch it flatten rather than climb.

### (i) The labels are off by one, in two places

**This is the bug that made three runs produce unusable audio.** It is
upstream's, and it is silent: the shifted objective is perfectly learnable, so
the loss curve looks healthy all the way down.

**Root cause, both times.** `self.loss_function` is HuggingFace's. transformers
resolves it from the class name via `LOSS_MAPPING`, and both
`Qwen3TTSTalkerForConditionalGeneration` (`ForConditionalGeneration` matches) and
`Qwen3TTSTalkerCodePredictorModelForConditionalGeneration` land on
**`ForCausalLMLoss`, which shifts internally**:

```python
if shift_labels is None:
    labels = nn.functional.pad(labels, (0, 1), value=ignore_index)
    shift_labels = labels[..., 1:].contiguous()
```

Verified in transformers **4.57.3** — the version `qwen-tts` pins — and unchanged
in 5.12.1. Both call sites pass labels that are *already* aligned, so the shift
happens twice.

**(i.1) Talker / `codec_0`.** `sft_12hz.py` feeds `inputs_embeds[:, :-1]` with
`labels=codec_0_labels[:, 1:]` — the manual-shift idiom, correct for a raw
`cross_entropy` call and wrong when the loss shifts too. Simulated on
`L = [0..7]`:

```
upstream : logits[j] -> L[j+2]      two positions ahead
correct  : logits[j] -> L[j+1]
```

Every frame is predicted from the wrong context. And `codec_eos` is supervised
on the **second-to-last** codec frame instead of the last — verified numerically
at realistic dimensions (T=121, eos at 120): logits index 118 under upstream,
119 after the fix. The model learns to stop from a context that never occurs at
inference, which is why 335 updates with a converged loss still never emitted
it.

Fix: pass **full-length** inputs and **unshifted** labels, letting the internal
shift be the only shift. Full length rather than `labels[:, :-1]` because eos
sits at the final position of the longest item in a batch, and truncating drops
its supervision. `hidden_states[codec_mask[:, :-1]]` becomes
`hidden_states[codec_mask]` to match — row counts are identical either way
(verified: 186 = 2 × 93).

**(i.2) Sub-talker / groups 1–15.** Deeper — inside the model file, not the
script. `forward_finetune` builds `logits[j] = lm_head[j](hidden[j+1])`, and
`hidden[j+1]` has seen `codec_0..codec_j`, so `logits[j]` is *already* the
prediction for group `j+1` == `labels[j]`. `loss_function` then shifts it onto
`labels[j+1]`. Not reachable by argument, so the patch computes this loss in
`sft_12hz.py` and discards the one `forward_sub_talker_finetune` returns.

**What this invalidates.** Every checkpoint from the three runs to date. The loss
curves were real measurements of the wrong objective. Nothing else in this
document is affected — the RAM fix, the atomic save, the key renaming, the fp32
decision and every gate stand.

---

### (j) Push the bare adapter, not just the merged checkpoint

**The token has to be a WRITE token, and the check belongs at the top of the
notebook.** The push is deliberately wrapped so a network blip cannot kill a long
run — which means a read-only token yields four `adapter push FAILED` lines
buried in `train.log` and no adapters on the Hub. The original notebook asked for
a *read* token at step 4 and a write token only at step 8, so patch (j) inherited
the read one and could never have uploaded. Cell 1a now asks once, and asserts
the token's role is not `read`.

**Status: patch (j) has never run.** It was written after the VM recycle that
motivated it, so no adapter has yet been produced and the size below is
*arithmetic, not an observed file*. The first real run will confirm whether PEFT
serialises fp32 as assumed.

Patch (g) saves a *merged* checkpoint, which is 4.1 GB. The adapter alone is
23,789,568 params × 4 bytes = 95,158,272 B = **91 MiB** (95.16 MB decimal). When the Colab VM was recycled
mid-session, four merged checkpoints and 19 samples died with it and the run was
unrecoverable; 364 MiB of adapters on the Hub would have made it a download.

Order is **save → merge → unmerge → atomic rename → upload**, and
save-before-merge is *defensive sequencing, not a correctness requirement.*
`merge_adapter()` folds `B@A` into `base_layer.weight` and leaves `lora_A` /
`lora_B` untouched, and `save_pretrained` serialises only the `lora_` params, so
saving after the merge would produce a byte-identical adapter. **Verified
empirically on peft 0.20.0** (throwaway venv, Kokoro's interpreter untouched):
`lora_A`/`lora_B` identical after `merge_adapter()`, `base_layer.weight` changed
(max delta 0.234, so the merge is real), `save_pretrained` emits *only*
`lora_A.weight`/`lora_B.weight`, pre- and post-merge adapter files
byte-identical, and `unmerge_adapter()` restores the base to 1.49e-08. It also
follows from patch (g) itself: `unmerge_adapter()` restores the base by *subtracting* `B@A`,
which is only possible if the LoRA weights survived the merge intact — and
GATE 6 confirms unmerge works. Saving first simply means no future change to the
merge path can affect what gets serialised. **Do not "fix" this order on the
belief that a post-merge save yields a corrupt adapter — it does not.** The push
is wrapped in `try/except` so a network failure cannot kill a run 300 updates
deep.

**The trap that nearly shipped with it.** `LoraConfig` targets only
`q/k/v/o` + `gate/up/down`, so **`codec_embedding` is not a LoRA target** — the
speaker row 3000 is written straight into the *frozen base weight* at
`sft_12hz.py:205`. So base + adapter alone rebuilds a model whose row 3000 is
still at base values (norm **0.0151** vs **9.9163** trained), and
`generate_custom_voice` then emits garbage *while every gate passes*. Patch (j)
also writes a 4 KB `speaker_embedding.safetensors` beside the adapter, with an
assert for it. **If a rebuilt checkpoint ever sounds like a stranger, check that
file first.** `analysis/rebuild_checkpoint.py` reassembles base + adapter + that
row into a directory `gen.py` loads unchanged.

---

## 4. Verification gates

Placed inline at the point each artifact is produced, so they can't be skipped.

| Gate | Cell | Catches |
|---|---|---|
| 2 | install/clone | wrong cwd, incomplete clone, pip that left dist-info but no working import |
| 3 | patch | **patched file doesn't compile**; counters outside the sync block |
| 3b | base download | partial snapshot — copytrees fine, then won't load |
| 4 | dataset pull | **not 24 kHz**, missing wavs, missing `ref.wav`, wrong jsonl key |
| 5b | tokenise | row count mismatch, empty codes |
| 6 | after training | **checkpoint numerically identical to base** |
| 6b | after training | loss vs *updates*, non-finite grad count |
| 7 | generation | silence, truncation, runaway, clipping |

**GATE 3** matters more than it looks: every assert in the patch cell checks a
string was *replaced*, none check the result is valid Python. A patch landing at
the wrong indentation passes all of them and dies at step 6, ~10 minutes and a
2.34 GiB download later.

**GATE 6** is the one that covers all three §3(g) failure modes. It opens each
checkpoint and compares `q_proj` tensors against the base — `q_proj` because
LoRA targeted it, so a merged save *must* have moved it. `codec_embedding` would
be a false pass: row 3000 is written unconditionally even by a no-op run. Call
`.float()` on both sides — the checkpoint is fp32 and the base bf16, and
`Tensor.equal` across dtypes is version-dependent; where it returns False for a
mismatch rather than promoting, `not equal` is always True and the gate silently
passes everything.

**GATE 4**'s jsonl key is `audio` — `build_dataset.py:284` writes it and
`prepare_data.py:46` reads `line['audio']`. Asserting the name checks tokenizer
compatibility rather than guessing a schema.

---

## 5. Generation

**fp16 generation is broken on T4 and the failure is loud but misleading.**

```
TensorCompare.cu:109: _assert_async_cuda_kernel:
Assertion `probability tensor contains either `inf`, `nan` or element < 0` failed
```

fp16 logits go non-finite → softmax produces `inf`/`nan` → `multinomial`
validates and asserts. Torch **does** validate; execution never reaches an
embedding lookup, which is why no vocabulary-range theory can explain it.

Greedy survives fp16 (argmax never builds a probability tensor) but produces
garbage from the same NaN logits — and never emits EOS, so it runs to
`max_new_tokens`. That asymmetry is the confirmation: sampling is what turns a
numerical problem into a crash.

**Always pass `--fp32` on pre-Ampere.** fp32 inference is only ~5.1 GB.

Run generation in a **subprocess**: a device-side assert tears down the CUDA
context for the whole process, so every later CUDA call in that kernel fails,
including a fresh `from_pretrained` on a different checkpoint. In a subprocess
the assert kills only the child.

Use `CUDA_LAUNCH_BLOCKING=1` for diagnostics only — without it the assert
surfaces at an unrelated later op with no kernel name. It serialises every
launch; never leave it on for training. And **grep stderr for `Assertion`**
rather than tailing it: an assert prints one line per offending block/thread,
thousands of them, so a `stderr[-800:]` truncates away the one line that names
the fault.

`--max-new 256` (21.3 s at 12 Hz) caps the cost of a checkpoint that never
stops. Detect runaway as `duration > 0.9 * cap`, **not** equality: the decoder
emitted 982 frames against a 1024-token cap, so an exact test calls a runaway
"stopped".

---

### Why greedy runs away and sampled does not — trailing room tone

Symptom: with the objective fixed, fp32 greedy durations were 4.96 / 9.68 /
11.84 / 20.40 s while fp32 sampled clustered at 5.44–6.40 s. The user listened to
all nine files: **the speech is correct in every fp32 file** and every duration
overrun is a *trailing room-tone tail*, not degraded speech.

Cause is the dataset, not the decoder. Measured on the 167 clips that trained:

    leading room tone    median 0.220s   p90 0.448s   max 0.560s
    TRAILING room tone   median 0.780s   p90 1.624s   max 2.620s
      >0.6s: 108/167     >1.0s: 60/167
      = 11.9% of clip duration, 138s of 1198s
    noise floor rms 0.005 | speech rms 0.037 | SNR median ~16.8 dB

Every clip teaches **speech → ~0.8 s of room tone → eos**. Room-tone frames are
near-identical and low-entropy, so the argmax continuation after room tone is
*another* room-tone frame: greedy enters an absorbing loop that only
`max_new_tokens` ends. Sampling escapes it stochastically and reaches eos. The
base model never does this because its training had no such tails.

Quantified against a same-session baseline on identical text: `ft_base_zs_icl`
and `ft_base_zs_xvec` terminate at 5.76 s and 5.92 s (mean **5.84 s**); the
fine-tune's sampled runs mean **8.04 s**. That **+2.2 s** is the tail. The model
did not learn to speak slowly — it learned to hold the room.

*Caveat on that delta specifically:* it is **single-run, read from `gen.py`'s own
stop reporting, and no longer independently checkable** — the wavs died with the
recycled VM. It is the cleanest evidence we have for the room-hold, but it is a
log, not a dataset. The clip measurements above it are independent and stand.

`build_dataset.py`'s `PAD` is 0.12 s and the trailing median is 6.5× that, so
this is ASR word-end overshoot plus the inter-passage gap, **not** the pad: the
fix is a VAD/energy trim, not a smaller `PAD`. Keep a fixed ~150 ms pad rather
than cutting to zero — a hard cut at speech offset teaches abrupt termination,
trading a too-late-eos defect for a too-early one. **Do not generalise the trim
to interior silence:** the recording scripts document Voice Isolation punching
digital-zero holes *inside* sentences (44 interior gaps, median 223 ms) and
erasing the breaths and plosive stops the model learns pause structure from.

---

## 6. Measured numbers

Colab T4 (15360 MiB, sm_75), torch 2.11.0+cu128, peft 0.20.0, 167 clips /
20.0 min / 24 kHz.

| | |
|---|---|
| trainable params | 23,789,568 of 929,578,240 (2.5592%) |
| non-LoRA params | 905,788,672 |
| tokenised length | ~93 codes per clip |
| dataloader steps | 84 / epoch |
| **weight updates** | **21 / epoch** |
| speed (fp32) | ~0.73 s/step, ~61 s/epoch |
| peak GPU | **9.0 GB** fp32 (8.8 GB under fp16 — barely different) |
| host `state_dict` | 3.37 GiB fp32 (1.69 GiB bf16) |
| checkpoint on disk | 4.1 GB |
| save duration | 2m44s before (g2b) |
| loss (patch (i)) | **3.4708 → 1.2020** over 335 updates, still falling |
| loss (old objective) | 12.30 → 2.32 — *above* random at the start |

**Loss context — and the obvious reference value is the wrong one.** The logged
number is not a single cross-entropy. `sft_12hz.py:113` is

    loss = outputs.loss + 0.3 * sub_talker_loss

a weighted sum of the talker's CE over vocab **3072**
(`configuration_qwen3_tts.py:373`) and the code predictor's CE over vocab
**2048** (`:189`). So uniform guessing on the logged scale is

    ln(3072) + 0.3 * ln(2048) = 8.0301 + 2.2874 = **10.3175**

not `ln(2048) = 7.62`. Using 7.62 understates the reference by 2.7 nats and can
make a *worse-than-random* run look like it is learning — which is exactly what
happened: the old objective's 12.30 is **+1.98 nats above random**, and reading
it against 7.62 hid that. Judge checkpoints against 10.3175. Patch (i) starts at
3.4708 (−6.85) and ends at 1.2020 (−9.12).

**Loss is NOT comparable between the two trim arms.** Trimmed clips have fewer
codec frames, so the per-step denominators differ — a loss curve plotted across
arms will mislead, and it is the obvious thing to plot. `codec_eos` rate, WER and
duration against a same-session base baseline *are* comparable. Loss stays valid
*within* one arm, judged against 10.3175.

---

## 7. Mistakes made, and what each cost

The most useful section. Most of these looked right at the time.

**Reasoning that was locally sound but empirically wrong**

- **Removed the overlap dedup in `build_dataset.py`** because the file's own
  comment said duplicate words were harmless. Result: 127 clips instead of 166.
  difflib aligns globally, so a duplicated span lets it match half a passage
  against each copy, splitting runs beyond the gap threshold. *Two independent
  fixes had been conflated into one change.* Both measurements are now in the
  file's comment.
- **Predicted the CUDA assert would fire at the embedding lookup** (`Indexing.cu`,
  out-of-range index) because "CUDA's multinomial doesn't validate". It does, via
  `_assert_async_cuda_kernel`. Cause was right (fp16), mechanism wrong.
- **Predicted fp32 would fix the runaway** and generation would stop at 5–6 s.
  It didn't — all three surviving runs hit `max_new_tokens`. Precision and
  stopping are independent problems. *Resolved 2026-09-08: the prediction was
  right about fp32 and right about 5–6 s, but for two reasons that had to be
  fixed in sequence. Patch (i) got 7 of 8 GPU fp32 runs to emit `codec_eos`, and
  fp32 sampled now lands at 5.44–6.40 s. The overruns that survived were never
  precision at all — they are the room-tone tail (§5). Three variables looked
  like one.*
- **Told the user to watch `fp16_scale` as a health metric.** It could only fall
  or stay flat in a 336-update run; it would have looked alarming and been
  correct simultaneously.
- **Used a z-score to judge speaker embedding row 3000.** The criterion was
  meaningless — speaker and codec embeddings have no reason to share a scale.
  Established what to expect *after* running the check, not before.

**Estimates that were wrong**

- **Wall clock, twice.** First counted optimizer steps when wall clock is set by
  forward steps (4× under). Then estimated 60–95 min for the fp32 run; actual is
  ~30. Derived from a rate measured under a different precision.
- **GPU memory, twice.** Said ~5 GB, actual 8.8. Then said 11–13 GB for fp32,
  actual 9.0.
- **Never priced host RAM at all** when choosing fp32 — which is what killed
  two runs (§3 g2c).

**Self-inflicted by a fix**

- **The atomic-save patch broke the cells that read its output.**
  `checkpoint-epoch-7.tmp` matches `checkpoint-epoch-*` and `int("7.tmp")`
  raises. Filter on `.isdigit()`.
- **Three of six verification gates would have hard-stopped a healthy run**: the
  base-size threshold used the checkpoint's size (3.0 GiB) instead of the
  snapshot's (2.34), the dataset gate guessed `audio_path`/`wav` when the key is
  `audio`, and the import gate imported `peft` one cell before it was installed.
  *Each failed on correct input.* The lesson: testing that a check runs is not
  testing that it passes — validate thresholds against real artifacts.
- **A `_good` filter that only checked duration** would have passed six seconds
  of digital silence to the scorer, which returns a percentage for silence
  rather than refusing it.

**Environmental**

- `torchao` 0.10.0 ships in Colab; peft's `dispatch_torchao` calls
  `is_torchao_available()`, which **raises** below 0.16.0 rather than returning
  False (`import_utils.py:147`). Uninstall it (the function short-circuits on
  `find_spec` being None); do not upgrade, which drags a torch upgrade onto a
  working CUDA stack. Uninstall in the *install* cell, before anything imports
  peft.
- `pkill`/cleanup after a training command runs only if training returns, so it
  tells you nothing about a killed run.

---

## 8. Open

**Answered 2026-09-08:**

- ~~Does 336 updates recover the stop token?~~ **Yes** — **7 of 8** GPU fp32
  generations emitted `codec_eos` (4 checkpoints × {greedy, sampled}), against
  1 of 10 under the old objective. EOS being ~1% of the gradient signal was not
  the obstacle; the shifted objective was. 7b's CPU run also stopped on
  `codec_eos` (4.96 s), which is cited separately rather than pooled: it
  replicates an already-counted configuration (epoch 15, sampled) differing only
  in device, so it adds no independent observation — what it *does* prove is that
  fp32 terminates on CPU too, closing the fp16 chain end to end.
- ~~Predicted fp32 would stop generation at 5–6 s and it didn't~~ (§7). It does
  now: fp32 sampled lands at 5.44–6.40 s on the default sentence. The residual
  overruns were never precision — they are the room-tone tail (§5).

**Still open:**

- Does timbre score peak before epoch 15? **Do not build that curve from
  `_fp32_greedy` alone.** Determinism is not stability: greedy is the room-tone
  absorbing loop (§5) and its durations were 4.96 / 9.68 / 11.84 / 20.40 s,
  so the curve would carry a hole where a checkpoint ran to the cap and read
  decode noise as a quality trend. Score the sampled set as a cross-check and
  report duration beside each score. On tail length alone, epoch 11 is the best
  checkpoint on four independent reads (shortest greedy on both sentences,
  shortest sampled held-out, and the user's subjective pick).
  **Do not use 55.1% as the bar — it was an artifact.** `timbre_score.py` fed
  its 48 kHz reference to a 24 kHz-only encoder, so every historical percentage
  (55.1%, 39.1%, 12.7%, 9.5%) was computed against a half-speed reference.
  Corrected, zero-shot ICL is **93.6%** and sits at the median of real
  recordings of the speaker, so the metric cannot rank fine-tunes at all. Use
  WER and duration-vs-base-baseline as the quantitative metrics; read timbre
  only as a gross-failure check. `LEGACY_RATE=1` reproduces the old numbers.
- Whether 20 minutes is enough. Target was 30–45. **Reframed:** the tail defect
  (§5) is a proven, cheaper lever than more audio and is orthogonal to it, so
  trim first and keep volume as its own variable. And note the metric cannot
  currently adjudicate a timbre gain either way (§8, below).
- The tail trim. **Parameters live in `TRIMMING.md` — do not duplicate them
  here; this section has already documented two designs that were then found
  broken.** Status: written, self-tested, wired into `build_dataset.py`, and
  **validated by a two-arm A/B on 2026-09-09 — it works.** Held-out sampled
  termination spread tightened **1.44 s → 0.48 s** and overshoot against a
  same-session base baseline fell **+0.96 s → +0.40 s**, with greedy `codec_eos`
  2/4 → 3/4 and degraded-WER files 3 → 1, on clips verified as sample-level
  prefixes of the untrimmed arm. Full numbers in `RUNS.md`. Confound to state
  when quoting it: arm A is also 6.3% less audio.

  **Four designs, four bugs, every one caught by the user's ear and none by a
  statistic.** This is the calibration that matters more than the parameters:

  | | approach | how it failed |
  |---|---|---|
  | v1 | floor from the *leading* 20 frames | a clip starting mid-speech had its floor set by speech; `s1_p005` cut 7.12 s → 0.60 s, still labelled with its full sentence. Aggregates looked fine. |
  | v2 | 80 ms minimum run | cannot match a ~40 ms stop release; `s3_p054` "…as a sound." lost its final /d/. Also left `s1_p011` untrimmed — fluctuating rumble kept clearing the threshold. |
  | v3 | floor from p10 of the whole clip | on a quiet, nearly gapless clip the p10 lands *inside* speech; `s1_p038` "…when I am tired." lost "-red". **Both guards passed it** (28% of duration, 3.3 w/s). |
  | v4 | Silero VAD | 5 real-clip regression cases pass. Unverified on a built dataset. |

  Two of the four produced clips **shorter than their labels while every
  aggregate looked healthy** — the silent text→audio mismatch `build_dataset.py`
  exists to prevent. Verify by ear or skip: `NO_TRIM=1` rebuilds the pre-trim
  dataset, mirroring `timbre_score.py`'s `LEGACY_RATE=1`. Skipping costs *only*
  the termination behaviour; nothing else in the pipeline reads the trim.

  **Amplitude thresholding could never have worked, and that is why v1–v3 all
  failed.** The trailing rumble sits at the *same broadband RMS* as this quiet
  voice — 91–96% of its energy below 300 Hz against ~50% for speech — so
  separation on a smoothed envelope is 1.1×. A 300 Hz high-pass reaches 7–15×
  and is still disqualified: it lands 0.2–0.7 s early on every clip and swings
  with the multiplier. Under-cutting was the failure the user kept reporting.

  **Do not oversell what trimming fixes.** Not noise — the rumble sits in
  inter-word gaps too (rumble/speech ratio over the 244 real clips barely moves,
  0.374 → 0.393). Not timbre — the metric is saturated (§8). Judge a trimmed run
  on WER and duration against a same-session base baseline. And the rumble
  cannot be filtered out: it occupies the same 80–300 Hz band as this voice's
  fundamental, so a 300 Hz high-pass costs 45pp of measured timbre and 150 Hz
  costs 9.7pp.

Not worth revisiting: the `codec_0 >= 2048` theory (§2), and fp16 for either
training or inference on this hardware (§3c, §5).
