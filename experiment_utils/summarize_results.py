"""experiment_utils/summarize_results.py

Summary of the staff scheduling results as reported in the dissertation.

For every seed and method the best schedule found during the whole run is
taken (the lowest penalty over all generations / iterations). The script then
prints, per method: mean, standard deviation, coefficient of variation,
median, best and worst result, the number of seeds in which the method is the
best, and paired Wilcoxon signed-rank tests between the methods.

Usage (one or more run folders; if a seed/method pair appears in several
folders, the folder given last is used):

    python experiment_utils/summarize_results.py runs/<run_folder> [runs/<run_folder> ...]
"""

from __future__ import annotations

import csv
import glob
import os
import statistics
import sys
from itertools import combinations
from typing import Dict, Tuple

from scipy.stats import wilcoxon


def load_best_ever(run_dirs) -> Dict[Tuple[int, str], float]:
    best: Dict[Tuple[int, str], float] = {}
    for run_dir in run_dirs:
        files = sorted(glob.glob(os.path.join(run_dir, "seed_*", "tables", "best_penalty_history_long.csv")))
        if not files:
            print(f"[warning] no per-seed history tables found in {run_dir}")
        for path in files:
            run_best: Dict[Tuple[int, str], float] = {}
            with open(path, newline="", encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    key = (int(row["seed"]), row["algorithm"].strip())
                    value = float(row["best_penalty"])
                    if key not in run_best or value < run_best[key]:
                        run_best[key] = value
            best.update(run_best)  # later folders replace earlier ones
    return best


def main(argv) -> int:
    if not argv:
        print(__doc__)
        return 1
    best = load_best_ever(argv)
    methods = sorted({m for _, m in best})
    seeds = sorted({s for s, _ in best})
    complete = [s for s in seeds if all((s, m) in best for m in methods)]
    print(f"Methods: {methods}")
    print(f"Seeds with results for all methods: {len(complete)} -> {complete}\n")

    values = {m: [best[(s, m)] for s in complete] for m in methods}
    wins = {m: 0 for m in methods}
    for i, s in enumerate(complete):
        winner = min(methods, key=lambda m: values[m][i])
        wins[winner] += 1

    header = f"{'Method':<22}{'Mean':>11}{'Std':>10}{'CV %':>7}{'Median':>11}{'Best':>11}{'Worst':>11}{'Wins':>6}"
    print(header)
    print("-" * len(header))
    for m in methods:
        v = values[m]
        mean = statistics.mean(v)
        std = statistics.stdev(v) if len(v) > 1 else 0.0
        print(f"{m:<22}{mean:>11,.0f}{std:>10,.0f}{100 * std / mean:>7.1f}"
              f"{statistics.median(v):>11,.0f}{min(v):>11,.0f}{max(v):>11,.0f}{wins[m]:>6}")

    if len(complete) > 1:
        print("\nPaired Wilcoxon signed-rank tests (two-sided):")
        for a, b in combinations(methods, 2):
            p = wilcoxon(values[a], values[b]).pvalue
            better = sum(x < y for x, y in zip(values[a], values[b]))
            print(f"  {a} vs {b}: p = {p:.3f}; {a} better in {better} of {len(complete)} seeds")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
