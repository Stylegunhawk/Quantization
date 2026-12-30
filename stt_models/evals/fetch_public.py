"""Download public speech with known scripts into evals/data, for run.py and score.py.

    uv pip install -r evals/requirements.txt
    python evals/fetch_public.py
    python evals/fetch_public.py --extra "skbose/indian-english-nptel-test/data/test-00000-of-00054.parquet:transcription:indian"

By default: LibriSpeech test-clean (CC BY 4.0) as short clips, and the same speech joined into clips
of about a minute, because models lose whole passages on long clips that short ones never show.
--extra adds any Hugging Face dataset file with an "audio" column, as path:text_column:group. Check
that dataset's licence and how its scripts were made. Only the parts needed are downloaded.
"""

import argparse
import io
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import HfFileSystem

DATA = Path(__file__).resolve().parent / "data"
LIBRISPEECH = "openslr/librispeech_asr@71cacbfb7e2354c4226d01e70d77d5fca3d04ba1/clean/test/0000.parquet"   # pinned
GAP_SECONDS = 0.4
PER_CHAPTER = 6        # short clips from one speaker's chapter, so one voice can't dominate


def read_audio(raw: bytes) -> tuple[np.ndarray, int]:
    audio, rate = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    return audio.mean(axis=1), rate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--short", type=int, default=150, help="number of short clips")
    parser.add_argument("--long", type=int, default=25, help="number of joined clips")
    parser.add_argument("--long-seconds", type=float, default=55)
    parser.add_argument("--extra", action="append", default=[], metavar="PATH:TEXT_COLUMN:GROUP")
    parser.add_argument("--extra-count", type=int, default=100)
    args = parser.parse_args()

    DATA.mkdir(exist_ok=True)
    listing = DATA / "refs.json"
    refs = json.loads(listing.read_text(encoding="utf-8")) if listing.exists() else {}
    files = HfFileSystem()

    def save(group: str, number: int, audio: np.ndarray, rate: int, text: str) -> None:
        name = f"{group}-{number:03d}.wav"
        sf.write(DATA / name, audio, rate, subtype="PCM_16")
        refs[name] = text

    table = pq.ParquetFile(files.open(f"datasets/{LIBRISPEECH}"))
    chapters = defaultdict(list)
    for group in range(0, table.num_row_groups, max(1, table.num_row_groups // 6)):
        columns = ["audio", "text", "speaker_id", "chapter_id"]
        for row in table.read_row_group(group, columns=columns).to_pylist():
            audio, rate = read_audio(row["audio"]["bytes"])
            chapters[row["speaker_id"], row["chapter_id"]].append((audio, rate, row["text"]))

    shorts = [clip for clips in chapters.values() for clip in clips[:PER_CHAPTER]][:args.short]
    for number, (audio, rate, text) in enumerate(shorts):
        save("short", number, audio, rate, text)

    longs = []
    for clips in chapters.values():
        parts, texts, seconds = [], [], 0.0
        for audio, rate, text in clips:
            parts += [audio, np.zeros(int(GAP_SECONDS * rate), "float32")]
            texts.append(text)
            seconds += len(audio) / rate + GAP_SECONDS
            if seconds >= args.long_seconds:
                longs.append((np.concatenate(parts), rate, " ".join(texts)))
                parts, texts, seconds = [], [], 0.0
    for number, (audio, rate, text) in enumerate(longs[:args.long]):
        save("long", number, audio, rate, text)

    for spec in args.extra:
        path, column, group = spec.split(":")
        rows = pq.ParquetFile(files.open(f"datasets/{path}")).iter_batches(
            batch_size=args.extra_count, columns=["audio", column])
        for number, row in enumerate(next(rows).to_pylist()):
            save(group, number, *read_audio(row["audio"]["bytes"]), row[column])

    listing.write_text(json.dumps(refs, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(refs)} clips with scripts in {DATA}")


if __name__ == "__main__":
    main()
