"""Plot checkpoint estimates of information value and response loss."""
import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_listening import LABELS, MODES, TITLES, read


METRICS = ("Value of information", "Receiver loss")
COLORS = ("#245b9c", "#b95817")


def measurements(folder, task):
    if task == "apple":
        rows = read(folder / "voi-candidates/voi_summary.json")["senders"]
        final = read(folder / "voi-final-response/voi_summary.json")["senders"]
        return [(rows, ("VoI", "L"), "-"), (final, ("VoI", "L"), "o")]
    runs = read(folder / "summary.json")["runs"]
    rows = [point for run in runs for point in run["history"]]
    return [(rows, ("value_of_information", "interpretation_loss"), "-")]


def means(rows, key):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["env_steps"]].append(row[key])
    steps = sorted(grouped)
    return np.asarray(steps) / 1e6, [np.mean(grouped[step]) for step in steps]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 5.9), sharex="row", sharey="row")
    units = {"apple": "Success probability", "circle": "Normalized return"}
    for row, task in enumerate(("apple", "circle")):
        for column, mode in enumerate(MODES):
            ax = axes[row, column]
            if row == 0:
                ax.set_title(TITLES[column], fontweight="bold")
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color="#e0e5eb", linewidth=0.7)
            ax.axhline(0, color="#64748b", linewidth=0.7)
            for points, keys, style in measurements(args.results / task / mode, task):
                for key, label, color in zip(keys, METRICS, COLORS):
                    x, y = means(points, key)
                    ax.plot(x, y, style, color=color, linewidth=1.8, label=label,
                            markersize=4)
            ax.set_xlabel("Training interactions (millions)")
            ax.tick_params(labelbottom=True)
        axes[row, 0].set_ylabel(f"{LABELS[task]}\n{units[task]}")
    handles, labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="upper center", ncols=2,
               bbox_to_anchor=(0.5, 0.942))
    fig.suptitle("Value of information and receiver loss", y=0.976, fontsize=15,
                 fontweight="bold")
    fig.text(0.5, 0.038, "Apple uses checkpoint receiver candidates. Dots include a newly trained receiver. "
             "Circle values are exact.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.065, 1, 0.90))
    fig.savefig(args.out, dpi=180)


if __name__ == "__main__":
    main()
