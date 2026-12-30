# Speech model evaluation

Compares any of Dictate's models, or any other model `mlx-audio` can load, on speed, CPU, memory
and accuracy. Three tools:

| Tool | What it does |
|---|---|
| `fetch_public.py` | Downloads public clips with known scripts into `data/` |
| `run.py` | Runs one model over a folder of clips and records text, time, CPU and memory |
| `score.py` | Compares runs: word error rate, lost passages, speed and memory |

## Use

From `stt_models/`, with its virtual environment active and Dictate closed:

    uv pip install -r requirements.txt -r evals/requirements.txt
    python evals/fetch_public.py
    python evals/run.py --model "Parakeet 0.6B" --clips evals/data --label parakeet
    python evals/run.py --model "Qwen3-ASR 1.7B" --clips evals/data --label qwen
    python evals/score.py evals/results/*_parakeet.jsonl evals/results/*_qwen.jsonl --refs evals/data/refs.json

The model names are the ones in Dictate's menu, read from `dictate_app.py`, so a model added there
works here with no change. To test your own recordings, point `--clips` at any folder of WAV files;
add a `refs.json` (`{"clip.wav": "what was said"}`) to score them. Give silent clips an empty script
to catch invented words.

The app loads Parakeet in 16-bit: `--precision float16 --features native`. Without options `run.py`
tests the model as published, in 32-bit.

Other options in `run.py`: `--precision` converts unquantized weights, `--features native` or
`float32` computes the audio features first and converts them after (Parakeet only; without it, `float16` overflows and can lose a whole clip), `--vocab vocab.txt` gives the word list to models that take one, `--idle-minutes 15` times
the first clip after the model has sat unused, and `--max-mb` changes the memory limit.

## Reading the results

- **Lost** counts clips where 5 or more words in a row are missing. Check it before the error rate:
  a model can average well and still drop the end of a dictation.
- **The interval** is the range the difference probably lies in. If it includes 0, the test did not
  separate the two models. It treats every clip as independent, so with few speakers the real
  uncertainty is larger. `long` repeats some of the speech in `short`; never add the two together.
- **Without a script** you learn only where two runs differ, not which one is right.
- **Speed** depends on what else is running and on which run went first. To compare two models, run
  A, B, B, A and look at whether each agrees with itself.
- **CPU** can be above 100% on several cores, and does not include work done on the GPU.
- **`maths_dtype`** is the precision the encoder really ran in. `run.py` stops if it is not the one
  you asked for. Nemotron can't be checked this way and says so.
- **Memory is in MiB** (1,048,576 bytes). Dictate's own log uses MB, which reads about 5% higher.
- **Not identical to Dictate:** 48 kHz clips go through `mlx-audio`'s resampler here, which can change
  the odd word and adds about 50 MB. For Nemotron, the time is for the whole clip; in Dictate you wait
  only for the last bit, because it works while you speak.

## Safety

`run.py` refuses to start while Dictate or another evaluation is running, and stops itself at 70% of
the machine's memory. A stopped run has no `.summary.json`, and `score.py` refuses it unless you
pass `--partial`. `data/` and `results/` are ignored by git: they hold audio and transcripts, and
this repo is public. Put only totals in `docs/RESULTS.md`.

## Platforms

Developed on macOS (Apple silicon). `score.py` needs only numpy and runs anywhere. `run.py` needs
MLX, which also has Linux builds (`mlx[cpu]`, `mlx[cuda]`), but **it has not been tried on Linux yet**.
Windows is untested. Memory is the kernel's footprint on macOS and resident memory elsewhere, so
don't compare that column between systems.
