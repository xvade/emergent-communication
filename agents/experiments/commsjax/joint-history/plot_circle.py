"""Summarize matched joint-training circle runs and plot exact metrics."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).parent
source = root / "data" / "circle"
modes = ("common", "mixed", "zero-sum")
fig, axes = plt.subplots(2, 3, figsize=(10, 5.4), sharex=True, sharey="row",
                         layout="constrained")
for column, mode in enumerate(modes):
    for memory, color, label in ((0, "#626573", "Without history"),
                                  (1, "#126e73", "With history")):
        paths = sorted(source.glob(f"{mode}-*-{memory}.json"))
        series = np.array([json.loads(path.read_text()) for path in paths])
        assert np.isfinite(series).all() and (series[:, :, 0] <= series[:, :, 1] + 1e-6).all()
        x = np.arange(1, series.shape[1] + 1) * 1024
        mean = series.mean(0)
        for row, index in ((0, 0), (1, 2)):
            axis = axes[row, column]
            axis.plot(x, mean[:, index], color=color, label=label, lw=1.5)
            axis.fill_between(x, series[:, :, index].min(0),
                              series[:, :, index].max(0), color=color, alpha=0.13)
            axis.spines[["top", "right"]].set_visible(False)
        if memory:
            axes[0, column].plot(x, mean[:, 1], color="#975921", linestyle="--",
                                 label="Best response, with-history sender")
        print(f"{mode:8} history={memory}: n={len(paths)} late reward, best response, "
              f"message response, sender reward = {series[:, -100:].mean((0, 1)).round(4)}")
    axes[0, column].set_title(mode.capitalize())
    axes[0, column].axhline(0.5, ls=":", color="#444")
    axes[1, column].set_xlabel("Joint training rounds")
axes[0, 0].set_ylabel("Expected receiver reward")
axes[1, 0].set_ylabel("Response to message (TV)")
axes[0, 0].set_ylim(0.44, 0.77)
axes[1, 0].set_ylim(-0.02, 1.05)
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False)
fig.savefig(root / "circle-joint.png", dpi=200)
