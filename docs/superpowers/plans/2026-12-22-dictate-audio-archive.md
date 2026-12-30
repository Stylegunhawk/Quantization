# Dictate Audio Archive Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Save every dictation as a 48 kHz WAV with a rich log row, and move clips to a private Hugging Face bucket from Dictate's menu.

**Architecture:** `dictate_app.py` changes how it records and logs. A new `sync_captures.py` owns upload, verification and deletion, and runs as a subprocess.

**Tech Stack:** Python 3.11, numpy, sounddevice, soundfile, mlx-audio 0.4.8, huggingface_hub 1.27.0, PyObjC. All installed.

**Spec:** `docs/superpowers/specs/2026-12-22-dictate-audio-archive-design.md`

## Global Constraints

- No new dependencies, and no `scipy.signal` import.
- Exactly one speech model in memory. Never run two model commands at once.
- Nothing slow in the audio callback.
- `RECORD_RATE = 48000` for saved audio; `SAMPLE_RATE = 16000` for models.
- The bucket id never appears in a tracked file, test or doc.
- Type hints on all functions, short docstrings.
- ~~No commits.~~ Changed by the user 2026-12-22: work on `feature/dictate-audio-archive`, one-line commit messages without trailers, push every commit. Merge to `main` only after the reviewer's final sign-off.
- Do not touch the four modified or untracked files under `tts_models/voice_clone/`.
- Tests follow the repo's pattern: `assert`s behind `--check`, no pytest.

All commands run from `stt_models/`.

## Review Focus

1. Network drops mid-sync: every unconfirmed WAV stays, and a second run finishes the job. (Task 4)
2. The user dictates while a sync runs: the new clip is neither lost nor half-uploaded. (Task 4)
3. The bucket is public: nothing is uploaded. (Task 4)
4. Transcription crashes, including mid-sentence in live mode: the full WAV and a `failed` row survive. (Task 3)
5. An old log row without the new fields: nothing breaks, and old clips are not synced. (Task 4)
6. A new recording starts before the last one finishes: neither gets the other's audio, text or context. (Task 3)

---

### Task 1: Record at 48 kHz

**Files:** Modify `stt_models/dictate_app.py`

**Interfaces, produces:**
- `RECORD_RATE: int = 48000`; `BLOCK_FRAMES = RECORD_RATE // 10`
- `block_levels(block: np.ndarray) -> tuple[float, float]`: RMS and peak of an int16 block, scaled to 0-1
- `save_wav(path: Path, blocks: list[np.ndarray]) -> None`: PCM_16 mono at `RECORD_RATE`, written block by block; opens with mode `x`, so it never overwrites
- `clip_path(prefix: str = "") -> Path`: timestamped path in `CAPTURE_DIR`, adding `-2`, `-3`… if the name exists on disk or in `captures.jsonl`
- `model_audio(blocks: list[np.ndarray]) -> mx.array`: 16 kHz float32, through `Downsampler` one block at a time
- `class Downsampler` with `push(self, block: np.ndarray) -> np.ndarray`: int16 48 kHz in, float32 16 kHz out

- [x] **Step 1: Add failing checks to `cli_check`**

```python
assert block_levels(np.zeros((4800, 1), "int16")) == (0.0, 0.0)
assert block_levels(np.full((4800, 1), -32768, "int16")) == (1.0, 1.0)

def tone(hz: int) -> np.ndarray:
    t = np.arange(RECORD_RATE) / RECORD_RATE
    return (np.sin(2 * np.pi * hz * t) * 16000).astype("int16")

def down(x: np.ndarray, size: int) -> np.ndarray:
    d = Downsampler()
    return np.concatenate([d.push(x[i:i + size]) for i in range(0, len(x), size)])

speech = down(tone(1000), 4800)
assert len(speech) == SAMPLE_RATE and speech.dtype == np.float32
assert abs(np.abs(speech[500:]).max() - 16000 / 32768) < 0.01      # passes speech
assert np.abs(down(tone(9000), 4800)[500:]).max() < 0.001          # no aliasing
assert np.allclose(speech, down(tone(1000), RECORD_RATE), atol=1e-5)  # no seams at block edges
```
Also check that two `clip_path()` calls in the same second, saving after each, give two files, and that a name present only in the log is skipped. Check that `model_audio` on ten 4800-sample blocks has length 16000 and that `"scipy.signal" not in sys.modules` afterwards. Check `save_wav` in a temporary directory: two blocks in, then `sf.info` reports 48000 Hz, PCM_16, 1 channel and 9600 frames.

- [x] **Step 2:** Run `.venv/bin/python dictate_app.py --check`. Expected: `NameError` on `block_levels`.
- [x] **Step 3: Implement the helpers.** Filter: windowed sinc, 97 taps, 7400 Hz cutoff, Kaiser beta 8.0, normalised to sum 1. `push` prepends the last 96 samples (zeros at first), runs `np.convolve(..., "valid")` and takes every third sample. Block length must be a multiple of 3; assert it.
- [x] **Step 4: Switch the callers.**
  - `open_input_stream`: `samplerate=RECORD_RATE`, `dtype="int16"`.
  - `Recorder._on_block` uses `block_levels`.
  - `Recorder._finish` takes duration from the summed block lengths over `RECORD_RATE`, peak from the blocks, and saves with `save_wav`. It no longer concatenates. Order: `save_wav`, `model_audio(blocks)`, `blocks.clear()`, then transcribe that array, so the 48 kHz copy is freed first.
  - `LiveSession._chunks` puts a `Downsampler` between the queue and `mel.push`. `_save` uses `save_wav`.
  - `transcribe` accepts `Path | mx.array`. Warm-up and `--file` keep passing paths.
  - `cli_once` uses `save_wav` and `model_audio`, and computes duration with `RECORD_RATE`.
  - `cli_live` keeps reading 16 kHz files with a block of `SAMPLE_RATE // 10`, and also accepts 48 kHz files through `Downsampler`, reading int16 and zero-padding the last block to a multiple of 3.
- [x] **Step 5:** Run `--check`. Expected: `checks passed`.
- [x] **Step 6: Confirm recognition is unchanged.** Resample `../tts_models/voice_clone/recordings/voice_ref3/ref3_48k.wav` to 16 kHz with `afconvert` into the scratchpad. In one process holding one model, transcribe the 48 kHz file through `model_audio` and the 16 kHz file by path, with Parakeet. Expected: the same words; report any difference. **Result 2026-12-22:** 92 of 92 words identical. Also assert `scipy.signal` is still not loaded.
- [x] **Step 7:** Show the diff.

### Task 2: Word timings and a richer transcript

**Files:** Modify `stt_models/dictate_app.py`

**Interfaces, produces:**
- `@dataclass class Transcript`: `text: str`, `raw_text: str | None`, `words: list[list] | None`
- `word_timings(result: object) -> list[list] | None`: `[text, start, end]` per word, times rounded to 0.01 s
- `transcribe(model, audio: Path | mx.array) -> Transcript`

- [x] **Step 1: Failing checks.** Build fake results with `types.SimpleNamespace`:

```python
tok = lambda t, s, e: NS(text=t, start=s, end=e)
r = NS(sentences=[NS(tokens=[tok(" Qw", 0.0, 0.2), tok("en", 0.2, 0.4), tok(" is", 0.9, 1.0), tok(".", 1.0, 1.1)])])
assert word_timings(r) == [["Qwen", 0.0, 0.4], ["is.", 0.9, 1.1]]
assert word_timings(NS(text="x")) is None          # Qwen: no token times
assert word_timings(NS(sentences=[])) is None
```
- [x] **Step 2:** Run `--check`. Expected: `NameError` on `word_timings`.
- [x] **Step 3: Implement.** A token starting with a space starts a new word; any other token joins the previous one. Update all callers of `transcribe`: `load_and_warm` (ignores the result), `cli_file` and `cli_once` (use `.text`), `_finish`.
- [x] **Step 4:** Run `--check`, then `--file sample_for_tts.wav` with Parakeet selected. Print the first five `words`. Expected: whole words with rising times. If real tokens don't mark word starts with a space, fix the rule and the check to match what they do.
- [x] **Step 5:** Show the diff.

### Task 3: Log every outcome, with recording conditions

**Files:** Modify `stt_models/dictate_app.py`

**Interfaces, produces:**
- `recording_context(app_name: str | None) -> dict`: returns `app`, `mic`, `mic_rate` and `input_volume` (null at first). A daemon thread fills `input_volume` from `osascript -e 'input volume of (get volume settings)'` with a 2 s timeout; it stays null on any error. The thread writes only to the dict it was given. The function never raises: `mic` and `mic_rate` are also null on any error.
- `@dataclass class LiveTake`: one live recording's `blocks`, `queue`, `typed`, `context`, `stop: threading.Event`, `closed: threading.Event`, `stopped_at`, `failed: bool`
- `log_capture(wav_path: Path | None, transcript: Transcript, seconds: float, latency: float, repo: str, mode: str, status: str, context: dict, log_path: Path | None = None) -> None`; `None` means the current `CAPTURE_LOG`, looked up at call time

- [x] **Step 1: Failing checks** against a temporary log file: an `ok` row contains every field in the spec's table plus the eight existing ones; a `cancelled` row has `wav` null; a non-ASCII transcript survives a round trip through `json.loads`.
- [x] **Step 2: Failing behaviour check.** With a stub UI, a temporary `CAPTURE_DIR` and log, `Recorder._finish` on 1 s of noise, and `transcribe` replaced by a function that raises: expect one WAV on disk and one row with `status == "failed"`. Repeat with one returning empty text: `status == "empty"`. Restore the globals in `finally`, and assert the real `captures.jsonl` is unchanged.
- [x] **Step 2b: Failing overlap and failure checks,** with a stub model, stream and UI:
  - Batch: clip B starts while clip A is still transcribing. Each row keeps its own `app`.
  - Live: a 3.0 s clip, then a restart 0.1 s later while the first worker is still finishing. Two rows, each with its own duration and text.
  - Live: the decoder raises after 10 blocks, 20 more arrive, then stop. One `failed` row covering 3.0 s.
  - Live: the final typing step raises. The clip is still saved.
  - `recording_context` with a mic query that raises returns null `mic` and `mic_rate`.
- [x] **Step 3:** Run `--check`. Expected: failure on the new signature.
- [x] **Step 4: Implement.**
  - Call `recording_context` in both `_start` methods **after** the stream opens, so PortAudio has refreshed its device list. Batch uses `self.target`; live reads `frontmostApplication()` at start.
  - `Recorder.toggle` and `cancel` take `context` together with `blocks` inside the lock and pass both on.
  - `LiveSession` creates one `LiveTake` per recording and hands it to that recording's callback and worker. Nothing about a recording lives on `self` except the current take.
  - `LiveSession._run`: on an exception set `take.failed`, stop queueing audio, wait until the stream has closed (`take.closed`, set by `toggle` after `stream.close()`), then save everything, including the last block. The final `_emit` has its own exception guard.
  - `_finish`: on a transcription exception, log `failed`, print the error and flash `transcription failed: audio saved`. On empty text, log `empty`.
  - `Recorder.cancel`: log `cancelled` with the elapsed seconds.
  - `LiveSession._save`: save whenever there is audio above `SILENCE_PEAK` and at least `MIN_SECONDS` long. Status is `failed` if the worker raised, `empty` if nothing was typed, otherwise `ok`.
- [x] **Step 5:** Run `--check`. Expected: `checks passed`.
- [x] **Step 6:** Show the diff.

### Task 4: Sync script

**Files:** Create `stt_models/sync_captures.py`. Modify `stt_models/.gitignore` (add `sync_bucket.txt`, `sync_state.json`, `sync.lock`).

**Interfaces, produces:**
- `pending(capture_dir: Path, log_path: Path, now: float) -> list[tuple[Path, dict]]`: WAV and its row, oldest first
- `sync(api, bucket: str, capture_dir: Path, log_path: Path, hash_file: Callable[[Path], str], now: float) -> dict`: returns `{"uploaded": int, "kept": int, "bytes": int, "error": str | None}`
- CLI: no arguments syncs; `--setup NAME` creates the private bucket and writes `sync_bucket.txt`; `--dry-run` lists what would upload; `--include-old` also takes the pre-2026-12-22 16 kHz clips (D-8); `--check` runs the tests
- `huggingface_hub` and `hf_xet` are imported inside functions, so Dictate can import `pending` cheaply

- [x] **Step 1: Write `--check` with a fake API** that stores files in a dict and can be told to fail, corrupt a file, drop a file or report itself public. Assert:
  - Two different clips with the same filename, synced one after the other: both remain in the bucket.
  - Success: the WAV and JSON are stored under `2026-12/` as `<clip>-<hash8>`, the local WAV is gone and the log file is byte-identical.
  - Upload raises on the second batch of 25 clips: 20 local WAVs gone, 5 kept, `error` set. A second run clears the rest.
  - Wrong hash, missing WAV or missing JSON in the bucket: the local WAV is kept.
  - Public bucket: zero uploads, `error` set, all WAVs kept.
  - `pending` skips a 16 kHz WAV, a `once-*` WAV and a log-less WAV from 1 minute ago; it includes a log-less one from 20 minutes ago with row `{"wav": name, "status": "unlogged"}`.
  - `--include-old`: 16 kHz clips, including log-less and `once-*` ones, go to `legacy/` with a manifest entry each. The manifest is confirmed in the bucket before any of them is deleted locally.
  - A half-written last log line is ignored rather than raising.
- [x] **Step 2:** Run `.venv/bin/python sync_captures.py --check`. Expected: failure.
- [x] **Step 3: Implement.** Use `api.bucket_info(bucket).private`, `api.batch_bucket_files(bucket, add=[...])`, `api.get_bucket_paths_info(bucket, paths)` and `hf_xet.hash_files([path])[0].hash`. The month comes from the filename's timestamp (with or without the `live-` prefix), falling back to the file's modified time. `main` takes a non-blocking `fcntl` lock, calls `os.nice(10)`, writes `sync_state.json` (`last_synced`, `uploaded`) on success, and prints the summary as its last line. Exit 1 if `error` is set.
- [x] **Step 4:** Run `--check`. Expected: `sync checks passed`.
- [x] **Step 5: Live test. Approved by the user 2026-12-22; the bucket must be private.** Run `--setup`, then sync one generated 48 kHz tone, not a voice clip, from a temporary directory. Expected: the hash matches and the temporary WAV is deleted. If Hugging Face's hash and the local hash are not comparable, stop and report. Do not weaken the check. Then remove the test file from the bucket. **Result 2026-12-22:** hashes matched, a downloaded copy was byte-identical, local file deleted, bucket emptied; 2.9 s, 86 MB peak in the sync process.
- [x] **Step 5b: Old clips.** After the reviewer has passed this batch, run `--include-old --dry-run`, check it lists exactly the 76 clips, then run it for real. Confirm the bucket count and that only verified local files are gone. **Done 2026-12-22:** 76 WAVs, 76 row files and 1 manifest in the private bucket; 76 of 76 byte-identical on download; 0 local WAVs left; log unchanged.
- [x] **Step 6:** Show the diff.

### Task 5: Menu item

**Files:** Modify `stt_models/dictate_app.py`

**Interfaces:**
- Consumes: `sync_captures.pending`, the CLI's final JSON line, `sync_state.json`
- Produces: `sync_title(count: int, size: int, configured: bool, running: bool, failed: bool, last: str | None) -> str`

- [x] **Step 1: Failing checks** for each title in the spec, with singular `Sync 1 clip to cloud (1 MB)`. Priority: not set up, running, failed, pending, all synced.
- [x] **Step 2:** Run `--check`. Expected: `NameError`.
- [x] **Step 3: Implement.** Add the item between Vocabulary and Quit. Make `MenuTarget` the menu's delegate and set the title in `menuNeedsUpdate_`. `sync_` starts one daemon thread that runs `[sys.executable, str(HERE / "sync_captures.py")]` with a 30-minute timeout, and ignores clicks while one is running or when sync isn't set up. Log stdout and stderr with `print`. Any non-zero exit, timeout or unreadable summary counts as failed.
- [x] **Step 4:** Run `--check`. Expected: `checks passed`.
- [x] **Step 5:** Show the diff.

### Task 6: Measure, decide on cache clearing, document

**Files:** Modify `stt_models/dictate_app.py`, `stt_models/README.md`, `stt_models/docs/RESULTS.md`

- [x] **Step 1: Baseline.** One process, Parakeet: record footprint, MLX cache and median latency over five runs of one 14 s clip.
- [x] **Step 2: Same process, with `mx.clear_cache()` after each run.** Keep the change only if it saves at least 200 MB and adds no more than 0.15 s. If kept, call it at the end of `Recorder._finish` and `LiveSession._run`. **Kept, 2026-12-22:** four alternating runs of five clips. Footprint 4201 and 3164 MB without, 2860 and 2772 MB with; median latency 0.449 and 0.417 s without, 0.384 and 0.426 s with.
- [x] **Step 3: Check the limits.** Compare every row of the spec's resource table with a measurement. Measure the 10-minute buffer with generated audio and no model loaded.
- [ ] **Step 4:** Run `dictate_app.py --models --swap` only for models already downloaded. Only Parakeet is today, so report the swap check as not run rather than downloading several GB. **Not run, 2026-12-22**, for that reason. **2026-12-30:** three of the four models are now downloaded. Switching between Parakeet and Nemotron was measured through `Engine.switch` and freed the old model each time; the command itself is still not run.
- [x] **Step 5: Document.** README: what is saved, the log fields, sync setup, "after a sync the bucket is the only copy", and keep Voice Isolation off. RESULTS: the measurements. Correct outdated 16 kHz statements.
- [ ] **Step 6: User test, by hand:** dictate in Claude's terminal and in Devin; press Esc once; try live mode if the model is downloaded; sync; confirm the clips appear in the bucket and the local WAVs are gone. **Partly done by real use, 2026-12-30:** dictation in three apps, live mode, and a menu sync of 9 clips with none kept back. Esc is still untested.
- [ ] **Step 7:** Show the full diff and hand over for the whole-change review.

## Batches for review

1. Tasks 1-3: recording and logging
2. Tasks 4-5: sync and menu
3. Task 6: measurements and docs

## Open items

| Who | Item | Default until answered |
|---|---|---|
| ~~User~~ | ~~Try live mode with the real model (not downloaded) before relying on it~~ Done, 2026-12-30: in daily use | ~~Tested with a stub only~~ |
| User | Press Esc once during a batch recording | Tested with a stub only |

Answered 2026-12-22: upload old clips then delete (D-8); private bucket approved; work on `feature/dictate-audio-archive`, pushed.
