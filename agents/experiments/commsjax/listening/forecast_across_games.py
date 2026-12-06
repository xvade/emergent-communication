"""Compare the same forecasting procedure on all three saved training series.

At each checkpoint with two earlier checkpoints available, predict response
strength two checkpoints later. Each game's regressions are fit separately.
Both apple bonuses or aligned runs sharing a seed index are held out together.
Message frequency and reward summaries are invariant to renaming symbols.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from forecast_training_response import HISTORY, HORIZON, PSEUDO_ROUNDS, predict


ROOT = Path(__file__).resolve().parent


def apple_runs(paths, apple_probability):
    raw = defaultdict(list)
    for path in paths:
        with path.open(newline="") as f:
            for row in csv.DictReader(f):
                key = path.name, int(row["seed"]), int(row["checkpoint"])
                raw[key].append(row)
    runs = defaultdict(dict)
    weights = [1 - apple_probability, apple_probability]
    for (source, seed, checkpoint), states in raw.items():
        if {int(r["apple"]) for r in states} != {0, 1} or len(states) != 2:
            raise ValueError(f"{source}, {seed}, {checkpoint}: expected two apple strata")
        response = sum(
            weights[int(r["apple"])] *
            abs(int(r["upper_if_1"]) - int(r["upper_if_0"])) / int(r["eligible"])
            for r in states
        )
        counts, rewards = [np.array([sum(int(r[name + str(bit)]) for r in states)
                                     for bit in (0, 1)])
                           for name in ("natural_", "natural_wins_")]
        runs[source, seed][checkpoint] = (response, counts, rewards)
    return runs


def forage_runs(path):
    doc = json.loads(path.read_text())
    rows = doc["rows"]
    steps = sorted({row["env_steps"] for row in rows})
    index = {step: i for i, step in enumerate(steps)}
    runs = defaultdict(dict)
    for row in rows:
        counts = np.asarray(row["natural_message_counts"])
        if counts.sum() != doc["episodes"]:
            raise ValueError("message counts do not cover all replay episodes")
        # The 50-step game pays at most one apple to the receiver per step.
        rewards = np.asarray(row["natural_post_message_rewards"]) / (50 - doc["step"])
        runs["forage", row["seed"]][index[row["env_steps"]]] = (
            row["move_tv"], counts, rewards)
    return runs


def examples(runs):
    data = []
    for (run, seed), trace in sorted(runs.items()):
        for checkpoint in sorted(trace):
            previous = [checkpoint - i for i in range(HISTORY)]
            future = checkpoint + HORIZON
            if future not in trace or any(i not in trace for i in previous):
                continue
            current = trace[checkpoint][0]
            counts = sum(trace[i][1] for i in previous)
            rewards = sum(trace[i][2] for i in previous)
            reward = rewards.sum() / counts.sum()
            frequency = counts / counts.sum()
            conditional = (rewards + PSEUDO_ROUNDS * reward) / (counts + PSEUDO_ROUNDS)
            reward_spread = np.sqrt(frequency @ (conditional - reward) ** 2)
            data.append((run, seed, checkpoint, trace[future][0], current,
                         reward, checkpoint / max(trace), 1 - frequency.max(), reward_spread))
    return data


MODELS = (
    ("Reward and time", (5, 6)),
    ("Add current response", (5, 6, 4)),
    ("Add message frequency", (5, 6, 4, 7)),
    ("Add rewards by message", (5, 6, 4, 7, 8)),
)


def evaluate(rows):
    raw = np.array([r[1:] for r in rows])
    seeds, y = raw[:, 0], raw[:, 2]
    predictions = np.column_stack([raw[:, 3]] + [np.empty(len(raw)) for _ in MODELS])
    for seed in np.unique(seeds):
        test = seeds == seed
        for i, (_, columns) in enumerate(MODELS, 1):
            x = raw[:, [col - 1 for col in columns]]
            predictions[test, i] = predict(x[~test], y[~test], x[test])
    error = 100 * np.abs(predictions - y[:, None])
    return predictions, np.array([error[seeds == seed].mean(axis=0) for seed in np.unique(seeds)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--foraging", type=Path, required=True, help="Foraging replay scores JSON")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    settings = (
        ("Aligned apple", apple_runs(sorted((ROOT / "aligned-replay").glob("aligned-*.csv")), .5)),
        ("Conflicting apple", apple_runs(sorted((ROOT / "response-forecast").glob("bias-*.csv")), .3)),
        ("Foraging", forage_runs(args.foraging)),
    )
    names = ["Persistence", *(name for name, _ in MODELS)]
    with args.out.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("game", "run", "seed", "checkpoint", "actual", *names))
        for label, runs in settings:
            rows = examples(runs)
            predictions, fold_errors = evaluate(rows)
            print(f"{label}: {len(rows)} cases, {len(runs)} runs")
            for name, error in zip(names, fold_errors.mean(axis=0)):
                print(f"  {name}: {error:.3f} percentage points")
            print(f"  Adding current response helped "
                  f"{sum(fold_errors[:, 2] < fold_errors[:, 1])}/{len(fold_errors)} folds.")
            print(f"  Adding per-message rewards helped "
                  f"{sum(fold_errors[:, 4] < fold_errors[:, 3])}/{len(fold_errors)} folds.")
            for row, forecast in zip(rows, predictions):
                writer.writerow((label, *row[:4], *forecast))


if __name__ == "__main__":
    main()
