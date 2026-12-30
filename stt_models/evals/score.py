"""Compare runs made by run.py: word error rate, lost passages, speed and memory.

    python evals/score.py results/a.jsonl results/b.jsonl --refs evals/data/refs.json
    python evals/score.py --check

The first run is the baseline. Clips named in refs.json are scored against their script. Without a
script, runs are only compared with the baseline: that shows where they differ, not which is right.
Needs only numpy, on any OS.
"""

import argparse
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

LOST_WORDS = 5       # a run of this many missing words counts as a lost passage
ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
        "fifteen sixteen seventeen eighteen nineteen").split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def spell(n: int) -> str:
    """Numbers as words, so "18" and "eighteen" match."""
    if n < 20:
        return ONES[n]
    if n < 100:
        return TENS[n // 10] + (f" {ONES[n % 10]}" if n % 10 else "")
    if n < 1000:
        return f"{ONES[n // 100]} hundred" + (f" {spell(n % 100)}" if n % 100 else "")
    if n < 1_000_000:
        return f"{spell(n // 1000)} thousand" + (f" {spell(n % 1000)}" if n % 1000 else "")
    return " ".join(ONES[int(digit)] for digit in str(n))


def words(text: str) -> list[str]:
    """Lower case, no punctuation, numbers spelled out."""
    text = re.sub(r"(?<=\d),(?=\d)", "", text.lower().replace("\u2019", "'"))
    text = re.sub(r"[0-9]+", lambda m: f" {spell(int(m[0]))} ", text)
    return [w for w in (part.strip("'") for part in re.sub(r"[^\w\s']", " ", text).split()) if w]


def compare(expected: list[str], heard: list[str]) -> tuple[int, int]:
    """Word errors, and the longest run of expected words that is simply missing."""
    n, m = len(expected), len(heard)
    ids = {word: i for i, word in enumerate(dict.fromkeys(expected + heard))}
    a, b = [ids[w] for w in expected], np.array([ids[w] for w in heard], dtype=int)
    cost = np.zeros((n + 1, m + 1), dtype=int)
    cost[:, 0], cost[0] = np.arange(n + 1), np.arange(m + 1)
    steps = np.arange(m + 1)
    for i in range(1, n + 1):
        best = cost[i - 1] + 1
        best[1:] = np.minimum(best[1:], cost[i - 1, :-1] + (b != a[i - 1]))
        cost[i] = np.minimum.accumulate(best - steps) + steps      # extra words, left to right
    i, j, run, longest = n, m, 0, 0
    while i:
        if j and cost[i, j] == cost[i - 1, j - 1] + (a[i - 1] != b[j - 1]):
            i, j, run = i - 1, j - 1, 0
        elif cost[i, j] == cost[i - 1, j] + 1:
            i, run = i - 1, run + 1
            longest = max(longest, run)
        else:
            j -= 1
    return int(cost[n, m]), longest


def interval(difference: np.ndarray, sizes: np.ndarray) -> tuple[float, float]:
    """95% interval for a change in error rate, resampling whole clips."""
    picks = np.random.default_rng(0).integers(0, len(sizes), (4000, len(sizes)))
    rates = 100 * difference[picks].sum(1) / sizes[picks].sum(1)
    return tuple(np.percentile(rates, [2.5, 97.5]))


def report(paths: list[Path], refs: dict[str, str], partial: bool = False) -> None:
    # "2026-12-30-172724_parakeet" is shown as "172724_parakeet": the time tells repeats apart
    runs = {re.sub(r"^\d{4}-\d\d-\d\d-", "", path.stem): {row["wav"]: row for row in
                        map(json.loads, path.read_text(encoding="utf-8").splitlines())}
            for path in paths}
    base = next(iter(runs))
    stopped = [path.stem for path in paths if not path.with_suffix(".summary.json").exists()]
    if stopped and not partial:
        raise SystemExit(f"unfinished, no summary beside them: {', '.join(stopped)}. They may lack "
                         "the longest clips; rerun, or pass --partial")
    for path in paths:
        summary = path.with_suffix(".summary.json")
        bad = json.loads(summary.read_text(encoding="utf-8"))["non_finite"] if summary.exists() else 0
        if isinstance(bad, int) and bad:
            print(f"WARNING: {path.stem} overflowed (NaN or infinity) on {bad} clips; "
                  "their text can't be trusted")
    shared = [wav for wav in runs[base] if all(wav in run for run in runs.values())]
    uneven = {name: len(run) for name, run in runs.items() if len(run) != len(shared)}
    if not shared or (uneven and not partial):
        # A run stopped by the memory limit lacks its longest clips, so the rest would flatter it.
        raise SystemExit(f"runs cover different clips ({len(shared)} in common, but {uneven}); "
                         "rerun, or pass --partial to compare the common ones")

    groups = defaultdict(list)       # "long-03.wav" belongs to the group "long"
    for wav in shared:
        if words(refs.get(wav, "")):
            groups[wav.rsplit("-", 1)[0]].append(wav)
    print(f"\n{'group':10}{'run':32}{'WER':>8}{'vs first (95% interval)':>28}{'lost':>6}{'worst':>7}")
    for group, wavs in groups.items():
        sizes = np.array([len(words(refs[wav])) for wav in wavs])
        results = {name: [compare(words(refs[wav]), words(run[wav]["text"])) for wav in wavs]
                   for name, run in runs.items()}
        first = np.array([errors for errors, _ in results[base]])
        for name, result in results.items():
            errors = np.array([e for e, _ in result])
            low, high = interval(errors - first, sizes)
            change = 100 * (errors - first).sum() / sizes.sum()
            print(f"{group:10}{name[:31]:32}{100 * errors.sum() / sizes.sum():7.2f}%"
                  f"{f'{change:+.2f} [{low:+.2f}, {high:+.2f}]':>28}"
                  f"{sum(lost >= LOST_WORDS for _, lost in result):6}"
                  f"{max(lost for _, lost in result):7}")

    silent = [wav for wav in shared if wav in refs and not words(refs[wav])]
    if silent:
        print(f"\n{len(silent)} clips where nothing is said:")
        for name, run in runs.items():
            made_up = [f"{wav} ({len(words(run[wav]['text']))} words)" for wav in silent
                       if words(run[wav]["text"])]
            print(f"  {name} invented: {', '.join(made_up) or 'nothing'}")

    unscripted = [wav for wav in shared if wav not in refs]
    if unscripted:
        print(f"\n{len(unscripted)} clips without a script, compared with {base}:")
        for name, run in list(runs.items())[1:]:
            pairs = [(words(runs[base][wav]["text"]), words(run[wav]["text"])) for wav in unscripted]
            ahead = [compare(first, other) for first, other in pairs]
            back = [compare(other, first) for first, other in pairs]    # what the baseline lost
            print(f"  {name}: {sum(e == 0 for e, _ in ahead)} the same, "
                  f"{sum(e for e, _ in ahead)} words differ")
            for who, result in ((name, ahead), (base, back)):
                lost = [f"{wav} ({n} words)" for wav, (_, n) in zip(unscripted, result)
                        if n >= LOST_WORDS]
                print(f"    missing from {who}: {', '.join(lost) or 'nothing'}")

    print(f"\n{'run':32}{'median':>9}{'p95':>8}{'RTF':>8}{'CPU':>6}{'peak MiB':>10}")
    for name, run in runs.items():
        rows = [run[wav] for wav in shared]
        waits = [row["latency_s"] for row in rows]
        print(f"{name[:31]:32}{statistics.median(waits):8.2f}s{np.percentile(waits, 95):7.2f}s"
              f"{sum(waits) / sum(row['audio_s'] for row in rows):8.4f}"
              f"{statistics.mean(row['cpu_pct'] for row in rows):5.0f}%"
              f"{max(row['footprint_peak_mb'] for row in rows):10.0f}")


def check() -> None:
    assert words("It\u2019s 1,254 MB, OK?") == "it's one thousand two hundred fifty four mb ok".split()
    a = "one two three four five six seven".split()
    assert compare(a, a) == (0, 0)
    assert compare(a, a[:2]) == (5, 5)                       # the end is missing
    assert compare(a, a[:1] + a[6:]) == (5, 5)               # the middle is missing
    assert compare(a, "one two tree four five six seven".split()) == (1, 0)
    assert compare(a, a + ["eight"]) == (1, 0)               # an extra word is not a loss
    assert compare(a, []) == (7, 7) and compare([], a) == (7, 0)
    low, high = interval(np.zeros(50), np.full(50, 10))
    assert low == high == 0
    low, high = interval(np.ones(50), np.full(50, 10))
    assert low == high == 10
    print("score self-check passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="*", type=Path)
    parser.add_argument("--refs", type=Path, help="JSON object: clip name to its script")
    parser.add_argument("--partial", action="store_true",
                        help="compare only the clips every run has")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        check()
    elif args.runs:
        report(args.runs, json.loads(args.refs.read_text(encoding="utf-8")) if args.refs else {},
               args.partial)
    else:
        parser.error("give at least one results file, or --check")
