# tts_models — read before moving anything

Two unrelated things share this folder:

* **Kokoro Speak — a working utility.** Menu-bar app, hotkey, launchd agent, MCP
  server. People use it. Treat the layout below as load-bearing.
* **`voice_clone/` — an experiment.** Cloning my own voice with Qwen3-TTS.
  Self-contained; nothing outside it depends on anything inside it.

## Do not move these — the app resolves them by relative path

`Kokoro Speak.app/Contents/MacOS/kokoro-speak` computes:

```sh
HERE="$(cd "$(cd -P "$(dirname "$0")" && pwd)/../../.." && pwd)"
"$HERE/.venv/bin/python" -u "$HERE/speak_app.py" &
```

Three levels up from `Contents/MacOS/` is **this directory**. So all of these
must stay at the root, as siblings:

| | |
|---|---|
| `Kokoro Speak.app/` | the bundle Spotlight has registered with LaunchServices |
| `speak_app.py` | what the launcher runs |
| `.venv/` | the interpreter the launcher runs it with |

`com.kokoro.speak.plist` hardcodes `__REPO__/Kokoro Speak.app/Contents/MacOS/kokoro-speak`
with `WorkingDirectory __REPO__` (substituted at install time). Moving the bundle
breaks the launchd agent, and re-registering with Spotlight is not automatic.

The launcher starts python as a **child, deliberately not `exec`** — there is a
long comment in the stub explaining why, and it cost an hour to find. Do not
"simplify" it to an exec.

## `output_*.wav` are gitignored but not disposable

They are TTS benchmark outputs, regenerable via `run_kokoro.py`, `run_piper.py`,
`run_say.py`, `run_inflect.py`. Four of them are **also the floor voices** for
`voice_clone/analysis/timbre_score.py`. Deleting them does not lose data, but it
does break the experiment's metric until they are regenerated — and regenerating
them changes the floor slightly, which shifts every historical percentage.

## The venv is half-broken

66 of 69 console scripts in `.venv/bin/` have a shebang pointing at
`~/Documents/quant/tts_models/.venv/bin/python3` — a stale path
from before the repo moved. **`.venv/bin/python` itself works** (it is a symlink
to the Homebrew interpreter), so `.venv/bin/python -m <module>` is fine and
`.venv/bin/<script>` is not. Use `~/.local/bin/hf` for the HF CLI. Not yet fixed.

## Experiment invariants

* **Do not score against 55.1% — that bar was a measurement artifact.**
  `timbre_score.py` passed its 48 kHz reference to a 24 kHz-only encoder, so
  every percentage published before 2026-09-08 was computed against a half-speed
  reference and is invalid (55.1%, 39.1%, 12.7%, 9.5%). `LEGACY_RATE=1`
  reproduces them for continuity. Corrected, zero-shot ICL is **93.6%**, which
  is the *median of real recordings of the speaker* — so the scale is saturated
  and cannot rank fine-tunes at all.
* Use **WER** and **duration vs a same-session base baseline** as the
  quantitative metrics; both are immune to the reference rate and to room tone.
  Read the timbre score only as a gross-failure check (is it 90% or 10%). On
  material this quiet the user's own ears outrank the number.
* Do not retrain on the 1.7-minute dataset. More epochs cannot add information
  that is not in 29 clips. **But note the reason is no longer established:**
  "the constraint is data volume" was inferred from the 9.5% run, which trained
  a shifted objective (upstream issue #337 / PR #278) *and* was scored on the
  broken metric. No pre-2026-09-08 result says anything about method or volume.
  **This does not exonerate volume** — 1.7 min / 29 clips is tiny by any TTS
  standard, so volume remains the leading hypothesis *on priors*; it simply was
  never measured. What would settle it: 20.0 min vs 26.56 min with the objective
  held constant, which is what the next two runs give.
* Fine-tuning **costs** zero-shot ICL. `generate_voice_clone` requires
  `tts_model_type == "base"` and `generate_custom_voice` requires
  `custom_voice`; a `custom_voice` checkpoint also has `speaker_encoder = None`,
  so it cannot embed a reference take even in principle. With ICL already at the
  metric's ceiling, fine-tuning's case is deployment (named speaker, no
  reference audio at inference, style control), not timbre.
* Full write-up of both defects and the run that found them:
  `voice_clone/RUNS.md`.
* **`recordings/raw/` is auto-ingested — do not put probe takes there.**
  `build_dataset.py:38-39` globs every `*.wav`/`*.m4a` in `recordings/raw/` and
  pairs them by stem, so any take dropped in becomes training clips silently.
  A/B probes belong in `recordings/isolation_test/`; reference takes in
  `voice_ref*/`.
* Trailing non-speech is trimmed by `analysis/trim_tails.py` (Silero VAD) —
  parameters in `voice_clone/TRIMMING.md`. **Validated by a two-arm A/B on
  2026-09-09: it works.** Sampled termination spread tightened 1.44 s → 0.48 s
  and overshoot against a same-session base baseline fell +0.96 s → +0.40 s, on
  identical clips (verified sample-level prefixes). Keep it on; `NO_TRIM=1`
  rebuilds the pre-trim dataset. Note three *earlier* designs were caught by ear
  after passing every aggregate check, two of them producing clips shorter than
  their own labels — so re-verify by ear if the parameters ever change.
* `voice_clone/reference/` holds two cloned third-party repos, kept for
  comparison. They are not dependencies — nothing imports from them.

## Git

Repo-wide rule from `../CLAUDE.md` applies here and is absolute: **never run
`git commit`.** The user commits manually.
