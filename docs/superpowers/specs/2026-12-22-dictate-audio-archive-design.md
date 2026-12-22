# Dictate audio archive: design

Status: **reviewed 2026-12-22 (0 BLOCKER, 0 SHOULD open); approved by the user 2026-12-22.** Cited against `main` at `0934311`.
Plan: `docs/superpowers/plans/2026-12-22-dictate-audio-archive.md` (its "Open items" section is the blockers list).
Memory: `dictate-audio-archive.md`.

## Intent

Keep a high-quality, well-labelled archive of the user's everyday dictation without filling the
Mac's disk or slowing it down. The archive feeds a later, separate voice-report app, and stays
usable for voice cloning and for testing or tuning speech models.

## Decisions

| Id | Decision | Who, when |
|---|---|---|
| D-1 | Dictate captures; analysis is a separate later project | User, 2026-12-22 |
| D-2 | Store in a private Hugging Face bucket, triggered from Dictate's menu; local audio is deleted after upload | User, 2026-12-22 |
| D-3 | Keep Parakeet as the daily model; the user closes Dictate by hand if the Mac struggles | User, 2026-12-22 |
| D-4 | Record the best useful quality, because cloning is a future use | User, 2026-12-22 |
| D-5 | RAM and CPU are requirements, not afterthoughts | User, 2026-12-22 |
| D-6 | 48 kHz, 16-bit mono WAV | User left the choice to us, 2026-12-22: a model-neutral format that can be converted later. 48 kHz is the mic's native rate and divides evenly to 24 and 16 kHz |
| D-7 | Extend `captures.jsonl`; no separate `log.txt` | Approved with the spec, 2026-12-22 |
| D-8 | Upload the 76 existing clips with a JSON manifest describing them, verify, then delete the local audio | User, 2026-12-22 (~~default: leave alone~~) |
| D-9 | The bucket is private and only for the user; client details in it are acceptable | User, 2026-12-22 |
| D-10 | The later app may re-transcribe the saved WAVs with a stronger model | User, 2026-12-22; out of scope here |

## Goals

1. Every dictation with sound in it is saved as 48 kHz WAV, in batch and live mode, whatever app is in front.
2. Each has a log row with the transcript before and after vocabulary fixes, word timings where the model provides them, and recording conditions.
3. One menu click uploads finished clips and frees the local disk space.
4. Dictate uses no more memory than today.

## Non-goals

- Voice analysis, reports, filler detection, or the later app.
- Automatic or scheduled sync.
- Unloading the model when idle (D-3).
- Recovering audio that live mode has queued but not decoded when you stop. That behaviour already exists; it affects the transcript, not the saved WAV.

## Must never happen

- A local WAV is deleted without its exact content being confirmed in the bucket.
- Audio goes to a public bucket.
- The bucket id, which contains the user's account name, enters this public repo.
- Two speech models are in memory at once.

## How it works today

- The mic is opened at 16 kHz float32 (`dictate_app.py:244-258`).
- Batch mode saves the WAV, then transcribes it (`:918-924`). A failed or empty transcription leaves a WAV with no log row (`:928-931`).
- Live mode saves only if it typed something (`:1070-1083`).
- `log_capture` writes the row (`:453-468`). It has no mic, app or outcome.
- `captures/` and `captures.jsonl` are gitignored (`stt_models/.gitignore:3-4`).

## Design

### Recording
- Capture int16 at 48 kHz in 100 ms blocks (`RECORD_RATE = 48000`). Speech models still get 16 kHz (`SAMPLE_RATE`).
- A small numpy FIR downsampler (48 to 16 kHz, 97 taps) feeds the model in both modes. It runs block by block on a worker thread, never in the audio callback, and keeps state between blocks.
- ~~Batch: pass the 48 kHz WAV path; `mlx_audio` downsamples it, so no new code.~~ Withdrawn 2026-12-22 (review B1): that path imports `scipy.signal`, which the reviewer measured at +50 MB resident and about +0.1 s per 14 s clip. Batch passes a 16 kHz array instead.
- Each recording owns its audio, text, stop signal and context, so overlapping or restarted recordings can't mix (review S1, S2).
- If live transcription fails while you are still talking, recording continues until you stop and the whole clip is saved (review B2).
- WAVs are written block by block, without first joining them into a second full copy.

### Log row
Existing fields keep their names and meaning. New fields:

| Field | Meaning |
|---|---|
| `status` | `ok`, `empty`, `failed` or `cancelled` |
| `raw_text` | Transcript before vocabulary fixes; null in live mode, where fixes are applied while typing |
| `words` | `[text, start, end]` per word, from Parakeet; null for other models |
| `sample_rate` | Rate of the saved WAV |
| `mic`, `mic_rate` | Input device name and its native rate; null if unavailable. A 16 or 24 kHz rate suggests a Bluetooth mic |
| `input_volume` | macOS input volume, 0-100; null if unavailable |
| `app` | Name of the app in front when recording began. No window titles |

- Cancelled recordings get a row with `wav: null` and no audio. Esc still means "don't keep this".
- Clips that are silent or under 0.3 s are neither saved nor logged, as now.
- macOS mic mode (Voice Isolation) is not recorded: reading it needs a new dependency. The README will say to keep it off, because it harmed cloning in earlier tests.

### Sync
A new file, `sync_captures.py`, run by Dictate as a **separate low-priority process**. Its memory is
returned when it exits, and it can't stall the hotkey. It also works from a terminal.

1. Take a lock, so two syncs can't overlap.
2. Read the bucket id from `sync_bucket.txt` (gitignored). Stop if the bucket is not private.
3. Select 48 kHz WAVs in `captures/`, except `once-*` mic tests. This excludes every older clip, all of which are 16 kHz.
   A WAV with no log row is included only once it is 15 minutes old, since a newer one may still be transcribing.
4. Upload in batches of 20 to `YYYY-MM/<clip>-<hash8>.wav`, each with a matching `.json` holding its log row. `hash8` is the first 8 characters of the content hash, so two clips with the same clock time can't overwrite each other (review S5).
5. Ask the bucket for each file's content hash and compare it with the local hash. Delete the local WAV only if both files are present and the WAV's hash matches.
6. Print one JSON summary line; exit non-zero if anything failed.

**Old clips (D-8):** `--include-old` also selects the 16 kHz clips. They go to `legacy/`, through the same verify-then-delete path, with `legacy/manifest-<hash8>.json`, uploaded and confirmed first, listing each clip's name, date, length, sample rate, model and transcript. The menu never uses this option.

`captures.jsonl` is never deleted. An interrupted sync is safe to run again.

### Menu
```
Model                        ▸
Vocabulary…
Sync 12 clips to cloud (23 MB)
Quit Dictate
```
The title is worked out when the menu opens. Other states: `Sync: not set up`, `All clips synced · last 22 Dec 18:40`,
`Syncing 12 clips…`, `Sync failed: 12 clips kept on this Mac`. Clicking while a sync runs does nothing.

## Resource limits

| | Today | Requirement |
|---|---|---|
| Parakeet footprint after dictating | 3249 MB measured | No higher |
| Audio buffer, 10-minute maximum clip | 38 MB, about 77 MB while saving | At most 60 MB while recording and while transcribing; about 96 MB briefly during conversion. **Missed 2026-12-22:** 60 MB recording, 136 MB transcribing, steady; the old code measured 191-227 MB and rising |
| Audio buffer, typical 14 s clip | about 1 MB | about 1.3 MB |
| CPU with the model idle | about 0% | Unchanged |
| Downsampling | none | Under 1% of one core in live mode (prototype: 7 ms per 10 s of audio) |
| Sync | none | Separate process, runs only on click |

**Memory saving to test:** MLX held 240 MB of reusable cache after warm-up and 489 MB after three clips. Clearing it after
each dictation may return several hundred MB. Keep the change only if it saves at least 200 MB and adds
no more than 0.15 s to a typical clip.

## Approaches considered

| Approach | Trade-off | Outcome |
|---|---|---|
| Extend Dictate, sync in a separate process | Small change; sync memory is temporary | **Picked** |
| Upload inside Dictate after each clip | No clicks, but needs a network for every dictation and competes with the hotkey | Rejected |
| Separate always-on recorder | Duplicates Dictate and must guess when dictation happens | Rejected |
| Google Drive | Not installed here; needs a new login and client | Rejected |

## Risks

- The everyday check compares the hash the bucket registered with the local file's hash. It proves the right content was registered, not that the stored bytes were read back. The 76 old clips were also downloaded and compared: 76 of 76 byte-identical, 2026-12-22.
- After a sync the bucket holds the only copy, and buckets keep no old versions. Deleting there is permanent.
- Dictated prompts may contain client details. "Private" means other users can't see them, not that they are encrypted from the host.
- Transcripts are the model's guesses. Check them before using them as cloning or training data.
