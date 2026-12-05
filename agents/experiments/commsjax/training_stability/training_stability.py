"""Summarize late-training swings in the original two-pad apple game.

Usage: python3 training_stability.py [PATH_TO_SCORES_CSV]

The adjacent CSV records Tillicum jobs 570366 (sender bonus 1.5) and 570367
(bonus 2). Each job trained eight pairs from scratch with separate networks,
fixed roles, and apple probability 0.3 for 99,942,400 environment steps per
seed. Each row averages training success over updates ending in the indicated
million-step window, weighted by the number of completed episodes.

Always choosing lower gives 0.70 expected success without messages. This
summary reports whether each seed's window averages were both above and
below that baseline in the final 20 million steps. It describes fluctuations
in observed training performance over a finite window.
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

BASELINE = 0.70
LATE_WINDOW_START = 80_000_000


def summarize(rows):
    traces = defaultdict(list)
    for row in rows:
        if int(row["window_end_steps"]) > LATE_WINDOW_START:
            key = float(row["sender_bias"]), int(row["seed"])
            traces[key].append(float(row["receiver_success"]))

    by_bias = defaultdict(list)
    for (bias, seed), success in sorted(traces.items()):
        by_bias[bias].append((seed, min(success), max(success)))
    return by_bias


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path, nargs="?",
                        default=Path(__file__).with_name("training_stability_scores.csv"))
    args = parser.parse_args()
    with args.scores.open(newline="") as file:
        by_bias = summarize(csv.DictReader(file))

    print("Final 20 million steps, episode-weighted million-step windows")
    print(f"{'Bonus':>5}  {'Seed':>4}  {'Lowest':>7}  {'Highest':>7}")
    for bias, ranges in by_bias.items():
        for seed, lowest, highest in ranges:
            print(f"{bias:>5g}  {seed:>4}  {lowest:>7.1%}  {highest:>7.1%}")
        crossed = sum(lowest < BASELINE < highest for _, lowest, highest in ranges)
        print(f"Bonus {bias:g}: {crossed}/{len(ranges)} seeds above and below {BASELINE:.0%}")


if __name__ == "__main__":
    main()
