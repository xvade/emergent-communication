"""Plot message interventions across the nine payoff variants."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np


MODES = ("common", "mixed", "zero-sum")
TASKS = ("apple", "circle", "forage")
TITLES = ("Common payoff", "Mixed incentives", "Zero-sum")
LABELS = {"apple": "Apple", "circle": "Circle", "forage": "Foraging"}


def read(path):
    return json.loads(path.read_text())


def series(root, task, mode):
    folder = root / task / mode
    if task == "circle":
        runs = read(folder / "summary.json")["runs"]
        return [("Receiver", {run["seed"]: [(p["env_steps"], p["listening_tv"])
                                            for p in run["history"]] for run in runs})]
    files = (["listening.json"] if task == "apple" else
             ["listening-player-0.json", "listening-player-1.json"])
    measurements = []
    for index, filename in enumerate(files):
        by_seed = defaultdict(list)
        for row in read(folder / filename)["rows"]:
            if row["move_tv"] is not None:
                by_seed[row["seed"]].append((row["env_steps"], row["move_tv"]))
        measurements.append(("Receiver" if task == "apple" else f"Player {index + 1}", by_seed))
    return measurements


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    fig, axes = plt.subplots(3, 3, figsize=(10.5, 8), sharex="row", sharey="row")
    colors = ("#245b9c", "#b95817")
    for row, task in enumerate(TASKS):
        maximum = 0.0
        for column, mode in enumerate(MODES):
            ax = axes[row, column]
            if row == 0:
                ax.set_title(TITLES[column], fontweight="semibold")
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color="#e0e5eb", linewidth=0.7)
            for (label, runs), color in zip(series(args.results, task, mode), colors):
                by_step = defaultdict(list)
                for values in runs.values():
                    if not values:
                        continue
                    steps, tv = np.asarray(values).T
                    maximum = max(maximum, float(tv.max()))
                    ax.plot(steps / 1e6, tv, color=color, alpha=0.16, linewidth=0.8)
                    for step, value in values:
                        by_step[step].append(value)
                steps = sorted(by_step)
                ax.plot(np.asarray(steps) / 1e6, [np.mean(by_step[s]) for s in steps],
                        color=color, linewidth=1.8, label=label)
            ax.set_xlabel("Training interactions (millions)")
            ax.tick_params(labelbottom=True)
        axes[row, 0].set_ylabel(LABELS[task] + "\nTotal variation")
        axes[row, 0].set_ylim(0, min(1.025, max(0.025, 1.08 * maximum)))
        axes[row, 0].yaxis.set_major_locator(MaxNLocator(5))
    axes[-1, -1].legend(frameon=False, loc="upper right")
    fig.suptitle("Receiver response to a one-bit intervention",
                 fontsize=14, fontweight="semibold")
    fig.text(0.5, 0.018, "Thin lines show individual seeds. Solid lines show seed means. "
             "Vertical scales differ by task.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.045, 1, 0.95))
    fig.savefig(args.out, dpi=180)


if __name__ == "__main__":
    main()
