"""Predict later step-2 bit influence from earlier checkpoint replays.

Primary test uses checkpoints with at most five percentage points of current
influence (mean of the absolute effects by apple state, weighted 70/30).
Predict the continuous influence two checkpoints later. Use the latest three
checkpoints for outcome history, including the starting checkpoint. Hold out
both bonus runs of each seed index together. Use fixed ridge regularization
and compare equally weighted seed-level absolute errors.
"""

import argparse
import csv
from pathlib import Path

import numpy as np


STATE_WEIGHTS = np.array([0.7, 0.3])
HISTORY = 3
HORIZON = 2
WEAK_INFLUENCE = 0.05
PSEUDO_ROUNDS = 20
RIDGE = 1.0


def load_checkpoints(paths):
    blocks = {}
    for path in paths:
        with path.open(newline="") as f:
            for row in csv.DictReader(f):
                key = float(row["bias"]), int(row["seed"]), int(row["checkpoint"])
                block = blocks.setdefault(key, {})
                state = int(row["apple"])
                if state in block:
                    raise ValueError(f"duplicate checkpoint and state: {key} {state}")
                block[state] = {name: int(row[name]) for name in (
                    "eligible", "upper_if_0", "upper_if_1", "natural_0", "natural_1",
                    "natural_wins_0", "natural_wins_1",
                )}
    checkpoints = {}
    for key, states in blocks.items():
        if set(states) != {0, 1}:
            raise ValueError(f"missing apple stratum: {key}")
        effects = np.array([(r["upper_if_1"] - r["upper_if_0"]) / r["eligible"]
                            for r in (states[0], states[1])])
        counts = np.array([sum(r[f"natural_{bit}"] for r in states.values())
                           for bit in (0, 1)])
        wins = np.array([sum(r[f"natural_wins_{bit}"] for r in states.values())
                         for bit in (0, 1)])
        if counts.sum() != sum(r["eligible"] for r in states.values()) or (wins > counts).any():
            raise ValueError(f"inconsistent reward counts: {key}")
        checkpoints[key] = effects, counts, wins
    return checkpoints


def make_examples(checkpoints):
    rows = []
    for key, (effects, _, _) in sorted(checkpoints.items()):
        bias, seed, checkpoint = key
        previous = [(bias, seed, checkpoint - offset) for offset in range(HISTORY)]
        future = (bias, seed, checkpoint + HORIZON)
        if future not in checkpoints or any(p not in checkpoints for p in previous):
            continue
        if abs(effects) @ STATE_WEIGHTS > WEAK_INFLUENCE:
            continue
        counts = sum(checkpoints[p][1] for p in previous)
        wins = sum(checkpoints[p][2] for p in previous)
        win_rate = wins.sum() / counts.sum()
        conditional_win = (wins + PSEUDO_ROUNDS * win_rate) / (counts + PSEUDO_ROUNDS)
        base = [win_rate, *effects, abs(effects) @ STATE_WEIGHTS]
        extended = [*base, conditional_win[1] - conditional_win[0], counts[1] / counts.sum()]
        target = abs(checkpoints[future][0]) @ STATE_WEIGHTS
        rows.append((bias, seed, checkpoint, base, extended, target))
    return rows


def predict(train_x, train_y, test_x):
    mean = train_x.mean(axis=0)
    scale = train_x.std(axis=0)
    scale[scale == 0] = 1
    x = (train_x - mean) / scale
    intercept = train_y.mean()
    coefficients = np.linalg.solve(x.T @ x + RIDGE * np.eye(x.shape[1]), x.T @ (train_y - intercept))
    return np.clip(intercept + (test_x - mean) / scale @ coefficients, 0, 1)


def cross_validate(rows):
    seed = np.array([r[1] for r in rows])
    target = np.array([r[5] for r in rows])
    features = [np.array([r[col] for r in rows]) for col in (3, 4)]
    forecasts = np.empty((len(rows), 2))
    for holdout in np.unique(seed):
        test = seed == holdout
        for col, x in enumerate(features):
            forecasts[test, col] = predict(x[~test], target[~test], x[test])
    errors = abs(target[:, None] - forecasts)
    seed_errors = np.array([errors[seed == s].mean(axis=0) for s in np.unique(seed)])
    return forecasts, seed_errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replays", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    checkpoints = load_checkpoints(args.replays)
    rows = make_examples(checkpoints)
    if len({r[1] for r in rows}) < 2:
        raise ValueError("need at least two distinct seed indices")
    if len(checkpoints) != 496 or len({(k[0], k[1]) for k in checkpoints}) != 16:
        raise ValueError(f"expected 496 checkpoints across 16 runs, found {len(checkpoints)}")
    forecasts, errors = cross_validate(rows)
    with args.out.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("bias", "seed", "checkpoint", "later_influence",
                         "forecast_simple", "forecast_per_bit"))
        for row, predictions in zip(rows, forecasts):
            writer.writerow((*row[:3], row[-1], *predictions))
    print(f"Checkpoints: {len(checkpoints)}. Forecast cases: {len(rows)}.")
    print(f"Later influence exceeds 10 points in {sum(r[-1] > .1 for r in rows)} cases.")
    print("Seed-index held-out absolute error, in percentage points:")
    for seed, error in zip(sorted({r[1] for r in rows}), errors):
        print(f"  {seed}: simple {100*error[0]:.2f}, per-bit {100*error[1]:.2f}")
    base, extended = 100 * errors.mean(axis=0)
    print(f"Mean: simple {base:.2f}, per-bit {extended:.2f}; improvement {base - extended:+.2f} points.")
    print(f"Per-bit forecast improved {sum(errors[:, 1] < errors[:, 0])}/{len(errors)} held-out splits.")
    print("Follow-up check separating the two added inputs:")
    for label, feature in (("Bit frequency only", -1), ("Per-bit reward only", -2)):
        ablation = [(bias, seed, checkpoint, simple, [*simple, extra[feature]], target)
                    for bias, seed, checkpoint, simple, extra, target in rows]
        _, ablation_errors = cross_validate(ablation)
        print(f"  {label}: {100 * ablation_errors[:, 1].mean():.2f} points")


if __name__ == "__main__":
    main()
