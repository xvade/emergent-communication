"""How much does the receiver gain from listening when the sender is paid a
bonus for one of the two pads?

The bonus B is extra reward for the sender, and only the sender, whenever the
receiver enters the upper pad, right or wrong. It gives the sender a reason
to lie. This script summarises training runs at several values of B.
(Background and results: agents/docs/experiment_plan.md, experiment E3.)

  python -m commsjax.bias --out DIR RUN_DIR [RUN_DIR ...]

RUN_DIRs are `ppo.py --separate --fixed-roles --exists-prob P --sender-bias B`
outputs. Runs are grouped by B and by arm:
  scratch  both networks start untrained;
  init     both start from a trained pair (`ppo.py --init`), so the pair
           already communicates when the bonus is switched on.

Terms: P is the probability that the apple exists; J0 = 1 - P is the best
success rate without the channel (always pick the lower pad; P < 1/2); Delta
is the receiver's success rate minus J0, its gain from listening.

Prediction (result P2 in agents/docs/theory.md, proven for a one-shot version
of the game without the grid): for B < 1 the sender can stay honest and
Delta = P (an outcome without communication, Delta = 0, is also stable); for
B > 1 every stable outcome has Delta = 0.

Per seed, from the last `--last` updates of training (sampled actions):
  J      receiver's success rate;  Delta = J - J0
  x, y   share of episodes that end on the upper pad with and without the apple
  check  P x + (1 - P)(1 - y) - J0, which equals Delta when no episode times out
  S      sender's mean reward per episode, J + B (P x + (1 - P) y)
and over the whole run: the lowest Delta (mean over `--smooth` updates) and
when it happened. A seed "relies" if its final Delta is above P / 2.
A second table covers the second half of each run, which is steadier than
the final values when Delta keeps swinging: mean Delta, the share of updates
with smoothed Delta below -0.05 and above +0.05, the sender's mean reward,
and when the smoothed Delta first fell below -0.3 and first came back above
-0.05 after its lowest point.

Saved in DIR: bias.json (per seed and per group) and bias.png (Delta over
training, one panel per group). numpy and matplotlib only.
"""
import argparse
import json
import os

import numpy as np


def load(d, last, smooth):
  with open(os.path.join(d, "summary.json")) as f:
    cfg_all = json.load(f)
  cfg = cfg_all["config"]
  m = np.load(os.path.join(d, "metrics.npz"))
  p, b = cfg["exists_prob"], cfg.get("sender_bias", 0.0)
  J0 = max(p, 1 - p)
  succ = m["success"]                                   # (seeds, updates)
  spu = cfg["num_envs"] * cfg["num_steps"]
  k = min(smooth, succ.shape[1])
  sm = np.stack([np.convolve(r, np.ones(k) / k, mode="valid") for r in succ]) - J0
  tail = lambda key: m[key][:, -last:].mean(1)
  h = succ.shape[1] // 2                                # first update of the second half

  def first(cond, start):                               # env steps at the first True from `start` on
    i = np.flatnonzero(cond[start:])
    return int((i[0] + start + k) * spu) if len(i) else None
  J, x, y, to = tail("success"), tail("upper_apple"), tail("upper_noapple"), tail("timeout")
  seeds = []
  for s in range(succ.shape[0]):
    seeds.append(dict(
        run=os.path.basename(os.path.normpath(d)), index=s,
        J=float(J[s]), delta=float(J[s] - J0), x=float(x[s]), y=float(y[s]),
        timeout=float(to[s]), check=float(p * x[s] + (1 - p) * (1 - y[s]) - J0),
        sender_reward=float(J[s] + b * (p * x[s] + (1 - p) * y[s])),
        talk_apple=float(tail("sender_comm_apple")[s]),
        talk_noapple=float(tail("sender_comm_noapple")[s]),
        half_delta=float(succ[s, h:].mean() - J0),
        half_below=float((sm[s, h:] < -0.05).mean()), half_above=float((sm[s, h:] > 0.05).mean()),
        half_sender_reward=float(succ[s, h:].mean() + b * (p * m["upper_apple"][s, h:].mean()
                                                           + (1 - p) * m["upper_noapple"][s, h:].mean())),
        steps_to_below_m0p3=first(sm[s] < -0.3, 0),
        steps_back_above_m0p05=first(sm[s] > -0.05, int(sm[s].argmin())),
        delta_start=float(sm[s, 0]), delta_min=float(sm[s].min()),
        delta_min_steps=int((sm[s].argmin() + k) * spu),
        relies=bool(J[s] - J0 > p / 2)))
  arm = "init" if cfg_all.get("init") else "scratch"
  return dict(arm=arm, b=b, p=p, J0=J0, spu=spu, seeds=seeds, curve=sm, k=k)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("dirs", nargs="+")
  ap.add_argument("--out", required=True)
  ap.add_argument("--last", type=int, default=50, help="updates averaged for the final values")
  ap.add_argument("--smooth", type=int, default=10, help="updates averaged for the Delta curve")
  a = ap.parse_args()

  groups = {}
  for d in a.dirs:
    r = load(d, a.last, a.smooth)
    g = groups.setdefault((r["arm"], r["b"]), dict(arm=r["arm"], b=r["b"], p=r["p"], J0=r["J0"],
                                                   spu=r["spu"], k=r["k"], seeds=[], curves=[]))
    assert g["p"] == r["p"], "runs with different exists_prob in one group"
    g["seeds"] += r["seeds"]; g["curves"].append(r["curve"])

  out = []
  print("arm      b     n  rely  Delta: relying / others     x      y   timeout  sender reward  lowest Delta (median, min)")
  for key in sorted(groups):
    g = groups[key]; S = g["seeds"]
    rel = [s for s in S if s["relies"]]; oth = [s for s in S if not s["relies"]]
    mean = lambda v, f: float(np.mean([s[f] for s in v])) if v else float("nan")
    row = dict(arm=g["arm"], b=g["b"], p=g["p"], n=len(S), relying=len(rel),
               delta_relying=mean(rel, "delta"), delta_others=mean(oth, "delta"),
               delta_all=mean(S, "delta"), x=mean(S, "x"), y=mean(S, "y"),
               timeout=mean(S, "timeout"), sender_reward=mean(S, "sender_reward"),
               delta_min_median=float(np.median([s["delta_min"] for s in S])),
               delta_min_lowest=float(min(s["delta_min"] for s in S)),
               max_check_error=float(max(abs(s["check"] - s["delta"]) for s in S)),
               theory_delta=(g["p"] if g["b"] < 1 else 0.0) if g["b"] != 1 else None)
    out.append(dict(row, seeds=S))
    print(f"{row['arm']:8s} {row['b']:4.2f} {row['n']:3d} {row['relying']:4d}   "
          f"{row['delta_relying']:6.3f} / {row['delta_others']:6.3f}        "
          f"{row['x']:.3f}  {row['y']:.3f}  {row['timeout']:.3f}    {row['sender_reward']:.3f}"
          f"          {row['delta_min_median']:6.3f}, {row['delta_min_lowest']:6.3f}")
  print("\nsecond half of training: mean Delta | share of updates below -0.05 / above +0.05: mean (range over "
        "seeds) | sender reward | seeds that fell below -0.3 (steps, range) | came back above -0.05 (steps, range)")
  for key in sorted(groups):
    S = groups[key]["seeds"]
    g = lambda f: np.array([s[f] for s in S])
    rng = lambda f: (lambda v: f"{len(v)}/{len(S)}" + (f" ({min(v):.2g}-{max(v):.2g})" if v else ""))(
        [s[f] for s in S if s[f] is not None])
    print(f"{key[0]:8s} {key[1]:4.2f}   {g('half_delta').mean():+.3f} | {g('half_below').mean():.2f} "
          f"({g('half_below').min():.2f}-{g('half_below').max():.2f}) / {g('half_above').mean():.2f} "
          f"({g('half_above').min():.2f}-{g('half_above').max():.2f}) | "
          f"{g('half_sender_reward').mean():.3f} | {rng('steps_to_below_m0p3')} | {rng('steps_back_above_m0p05')}")
  print("\nper seed (arm, b, run:index): Delta  x  y  timeout  lowest Delta @ steps")
  for key in sorted(groups):
    for s in groups[key]["seeds"]:
      print(f"  {key[0]:8s} {key[1]:4.2f} {s['run']}:{s['index']}  {s['delta']:6.3f}  {s['x']:.3f}  "
            f"{s['y']:.3f}  {s['timeout']:.3f}  {s['delta_min']:6.3f} @ {s['delta_min_steps']:.3g}")

  os.makedirs(a.out, exist_ok=True)
  with open(os.path.join(a.out, "bias.json"), "w") as f:
    json.dump(out, f, indent=1)

  import matplotlib
  matplotlib.use("Agg")
  import matplotlib.pyplot as plt
  keys = sorted(groups)
  fig, axes = plt.subplots(1, len(keys), figsize=(3.6 * len(keys), 3.2), sharey=True, squeeze=False)
  for ax, key in zip(axes[0], keys):
    g = groups[key]
    for c in g["curves"]:
      steps = (np.arange(c.shape[1]) + g["k"]) * g["spu"]
      for r in c:
        ax.plot(steps, r, lw=0.7, alpha=0.7)
    ax.axhline(0, color="k", lw=0.6); ax.axhline(g["p"], color="k", lw=0.6, ls=":")
    ax.set_title(f"{key[0]}, b = {key[1]:g}"); ax.set_xlabel("training steps")
  axes[0][0].set_ylabel("Delta = success - J0 (dotted: p)")
  fig.tight_layout(); fig.savefig(os.path.join(a.out, "bias.png"), dpi=130)
  print("saved to", a.out)


if __name__ == "__main__":
  main()
