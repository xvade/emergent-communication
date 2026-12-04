"""Which phase of the trust-and-exploitation cycle is a pair in?

When the sender is paid a bonus above 1 for the upper pad, pairs don't
settle: the receiver trusts, the sender starts to lie, the receiver stops
listening, the sender turns honest again. This script labels every saved
point of such a training run with its phase.
(Background and results: agents/docs/experiment_plan.md, experiment E3.)

  python -m commsjax.cycle --out DIR VOI_DIR [VOI_DIR ...]

VOI_DIRs are `voi.py --checkpoints` outputs. For every checkpoint (saved
point of training) of every pair they hold:
  Delta  gain from listening: the own receiver's success rate minus what it
         would get by ignoring the bit
  VoI    value of the signal: the same gain for the best candidate receiver
         (a lower bound on the true value)
  L      loss: VoI - Delta

Each checkpoint is put in one phase (`--delta` = 0.05, `--low` = 0.05,
`--high` = 0.2 by default):
  A  relied on         Delta >  delta
  B  exploited         Delta < -delta
  C  ignored, no value |Delta| <= delta and VoI < low
  D  ignored, valuable |Delta| <= delta and VoI > high
  E  in between        |Delta| <= delta and low <= VoI <= high

A second, independent bound on the bit's value needs no receiver training:
for every candidate receiver, take the bit it saw when it entered a pad, and
compute what a receiver with that timing would earn by choosing the better pad
for each bit value. `bit_value` is the largest such gain over the candidates.
A checkpoint in C with bit_value above `--low` is counted as "C, unsure": the
trained candidates found nothing, but the bit could have paid.

Printed and saved in DIR/cycle.json: counts and means per phase, the phase
sequence of every pair, and how often each phase follows another at the next
checkpoint. DIR/cycle.png shows Delta and VoI over training for every pair of
the first VOI_DIR. numpy and matplotlib only.
"""
import argparse
import json
import os
from collections import Counter

import numpy as np


def load(d):
  with open(os.path.join(d, "voi_summary.json")) as f:
    s = json.load(f)
  z = np.load(os.path.join(d, "voi.npz"))
  S, J0 = s["senders"], s["J0"]
  p = 1 - J0                                                      # apple probability, below 1/2
  get = lambda k: np.array([r[k] for r in S])
  ma, mn = z["score_msg_apple"], z["score_msg_noapple"]          # (senders, candidates)
  # Gain of the best rule "bit value -> pad" for each candidate's timing.
  # Written for an apple probability below 1/2 (J0 = 1 - p).
  gain = (np.maximum(p * ma, (1 - p) * mn) + np.maximum(p * (1 - ma), (1 - p) * (1 - mn)) - J0)
  return dict(name=os.path.basename(os.path.normpath(d)), seed=get("seed_index"),
              steps=get("env_steps"), delta=get("Delta"), voi=get("VoI"), L=get("L"),
              bit_value=gain.max(1), upper_apple=z["score_upper_apple"][:, 0],
              upper_noapple=z["score_upper_noapple"][:, 0])


def phases(r, delta, low, high):
  ph = np.full(len(r["delta"]), "E")
  ph[r["delta"] > delta] = "A"
  ph[r["delta"] < -delta] = "B"
  mid = np.abs(r["delta"]) <= delta
  ph[mid & (r["voi"] < low)] = "C"
  ph[mid & (r["voi"] > high)] = "D"
  return ph


NAMES = dict(A="relied on", B="exploited", C="ignored, no value", D="ignored, valuable",
             E="in between")


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("dirs", nargs="+")
  ap.add_argument("--out", required=True)
  ap.add_argument("--delta", type=float, default=0.05)
  ap.add_argument("--low", type=float, default=0.05)
  ap.add_argument("--high", type=float, default=0.2)
  a = ap.parse_args()

  out, runs = [], []
  for d in a.dirs:
    r = load(d); ph = phases(r, a.delta, a.low, a.high); r["phase"] = ph; runs.append(r)
    n = len(ph)
    print(f"\n== {r['name']}: {n} checkpoints, {len(set(r['seed']))} pairs; "
          f"mean Delta {r['delta'].mean():+.3f}, mean VoI {r['voi'].mean():.3f}; "
          f"VoI below 0.02 in {(r['voi'] < 0.02).sum()}, above {a.high} in {(r['voi'] > a.high).sum()}")
    print("phase                  n   Delta    VoI      L   bit value   upper pad: apple / no apple")
    rows = {}
    for k in "ABCDE":
      m = ph == k
      if not m.any():
        continue
      rows[k] = dict(n=int(m.sum()), delta=float(r["delta"][m].mean()), voi=float(r["voi"][m].mean()),
                     L=float(r["L"][m].mean()), bit_value=float(r["bit_value"][m].mean()),
                     upper_apple=float(r["upper_apple"][m].mean()),
                     upper_noapple=float(r["upper_noapple"][m].mean()))
      w = rows[k]
      print(f"{k} {NAMES[k]:18s} {w['n']:3d}  {w['delta']:+.3f}  {w['voi']:.3f}  {w['L']:.3f}   "
            f"{w['bit_value']:.3f}       {w['upper_apple']:.2f} / {w['upper_noapple']:.2f}")
    unsure = (ph == "C") & (r["bit_value"] > a.low)
    b_val = (ph == "B") & (r["bit_value"] > a.low)
    print(f"C, unsure (bit value above {a.low}): {unsure.sum()}, by pair "
          f"{dict(Counter(r['seed'][unsure].tolist()))}; B with bit value above {a.low}: {b_val.sum()}")
    seqs, trans = {}, Counter()
    for s in sorted(set(r["seed"])):
      m = r["seed"] == s
      q = "".join(ph[m][np.argsort(r["steps"][m])])
      seqs[int(s)] = q
      print(f"  pair {s}: {q}")
      trans.update(x + y for x, y in zip(q[:-1], q[1:]) if x != y)
    print("phase changes between neighbouring checkpoints:",
          ", ".join(f"{k[0]}->{k[1]} {v}" for k, v in trans.most_common()))
    out.append(dict(run=r["name"], phases=rows, c_unsure=int(unsure.sum()),
                    b_with_bit_value=int(b_val.sum()), sequences=seqs, changes=dict(trans)))

  os.makedirs(a.out, exist_ok=True)
  with open(os.path.join(a.out, "cycle.json"), "w") as f:
    json.dump(dict(thresholds=dict(delta=a.delta, low=a.low, high=a.high), runs=out), f, indent=1)

  import matplotlib
  matplotlib.use("Agg")
  import matplotlib.pyplot as plt
  r = runs[0]
  seeds = sorted(set(r["seed"]))
  cols = 4
  nrow = -(-len(seeds) // cols)
  fig, axes = plt.subplots(nrow, cols, figsize=(3.3 * cols, 2.3 * nrow), sharex=True, sharey=True,
                           squeeze=False)
  blue, orange, ink = "#2a78d6", "#eb6834", "#52514e"
  for ax, s in zip(axes.ravel(), seeds):
    m = r["seed"] == s; o = np.argsort(r["steps"][m])
    t = r["steps"][m][o] / 1e6
    ax.axhline(0, color=ink, lw=0.6)
    ax.plot(t, r["voi"][m][o], color=orange, lw=2, label="VoI (best receiver)")
    ax.plot(t, r["delta"][m][o], color=blue, lw=2, label="Delta (own receiver)")
    for x, k in zip(t, r["phase"][m][o]):
      ax.text(x, 0.335, k, fontsize=6, ha="center", color=ink)
    ax.set_title(f"pair {s}", fontsize=9, color=ink)
    ax.set_ylim(-0.47, 0.37)
    for side in ("top", "right"):
      ax.spines[side].set_visible(False)
  for ax in axes[-1]:
    ax.set_xlabel("training steps (millions)")
  for ax in axes[:, 0]:
    ax.set_ylabel("gain over ignoring the bit")
  axes[0][0].legend(fontsize=7, loc="lower left", frameon=False)
  fig.suptitle(f"{r['name']}: the gap between the lines is L. Letters: phase of each checkpoint",
               fontsize=9, color=ink)
  fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(os.path.join(a.out, "cycle.png"), dpi=130)
  print("saved to", a.out)


if __name__ == "__main__":
  main()
