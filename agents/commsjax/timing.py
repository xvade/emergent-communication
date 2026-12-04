"""When does the sender start to signal, and when does the pair start to succeed?

  python -m commsjax.timing TRAIN_DIR [TRAIN_DIR ...] [--voi VOI_DIR ...]

Numpy only. TRAIN_DIRs are `ppo.py --out` runs with separate networks and
fixed roles. `metrics.npz` records, for every update (65,536 steps by
default), the pair's success and the sender's talk rate per step in each
apple state. This script uses them to time two events per pair:

  signal   the first update from which |talk rate with apple - talk rate
           without| stays at or above --gap (default 0.25) for 3 updates
  success  the first update from which success stays at or above --success
           (default 0.75, i.e. Delta = 0.25) for 3 updates

Terms: Delta is the receiver's gain from listening (its success rate minus
0.5, the best it can do without the channel). VoI, the value of the signal,
is the gain the best available receiver gets from a sender; `voi.py`
measures it.

The talk-rate gap is a proxy for the sender being informative. It is not VoI
and not a bound on it: a receiver can wait for the bit or let its position
add up several steps, so a sender with a gap of 0.5 can be worth the full
0.5. With `--voi` (outputs of `voi.py --checkpoints` for the same runs, in
the same order) the script reports how the gap relates to the VoI measured at
each checkpoint, which shows how far the proxy can be trusted.
"""
import argparse
import json
import os

import numpy as np


def first_sustained(x, th, k=3):
  """Index of the first position from which x >= th for k positions in a row (None if never)."""
  ok = x >= th
  for i in range(len(x) - k + 1):
    if ok[i:i + k].all():
      return i
  return None


def main():
  p = argparse.ArgumentParser()
  p.add_argument("dirs", nargs="+")
  p.add_argument("--voi", nargs="*", default=[])
  p.add_argument("--gap", type=float, default=0.25)
  p.add_argument("--success", type=float, default=0.75)
  a = p.parse_args()

  leads, gap_at_ckpt, voi_at_ckpt, delta_at_ckpt = [], [], [], []
  print(f"{'pair':16s} {'signal at':>10s} {'success at':>11s} {'lead':>9s}   (env steps)")
  for k, d in enumerate(a.dirs):
    m = np.load(os.path.join(d, "metrics.npz"))
    with open(os.path.join(d, "summary.json")) as f:
      summ = json.load(f)
    spu = summ["config"]["num_envs"] * summ["config"]["num_steps"]
    gap = np.abs(m["sender_comm_apple"] - m["sender_comm_noapple"])     # (seeds, updates)
    succ = m["success"]
    run = os.path.basename(os.path.normpath(d))
    for i in range(gap.shape[0]):
      g, s = first_sustained(gap[i], a.gap), first_sustained(succ[i], a.success)
      steps = lambda u: "never" if u is None else f"{(u + 1) * spu:.3g}"
      lead = None if g is None or s is None else (s - g) * spu
      if lead is not None:
        leads.append(lead)
      print(f"{run + ':' + str(i):16s} {steps(g):>10s} {steps(s):>11s} "
            f"{'' if lead is None else format(lead, '.3g'):>9s}")
    if k < len(a.voi):                                   # gap against measured VoI
      with open(os.path.join(a.voi[k], "voi_summary.json")) as f:
        for r in json.load(f)["senders"]:
          u = int(round(r["env_steps"] / spu)) - 1       # update that ended at this checkpoint
          gap_at_ckpt.append(gap[r["seed_index"], u])
          voi_at_ckpt.append(r["VoI"]); delta_at_ckpt.append(r["Delta"])

  leads = np.array(leads)
  print(f"\nlead of signal over success, {len(leads)} pairs: median {np.median(leads):.3g} steps, "
        f"range {leads.min():.3g} to {leads.max():.3g}; signal first in {(leads > 0).sum()}, "
        f"same update in {(leads == 0).sum()}, success first in {(leads < 0).sum()}")
  if gap_at_ckpt:
    g, v, dl = map(np.array, (gap_at_ckpt, voi_at_ckpt, delta_at_ckpt))
    print(f"\ntalk-rate gap against VoI at {len(g)} checkpoints:")
    print("  gap range     checkpoints  mean VoI  min VoI  max VoI  mean Delta")
    for lo, hi in ((0, 0.05), (0.05, 0.25), (0.25, 0.5), (0.5, 0.9), (0.9, 1.01)):
      sel = (g >= lo) & (g < hi)
      if sel.any():
        print(f"  {lo:.2f}-{min(hi, 1):.2f}   {sel.sum():8d}     {v[sel].mean():.3f}    "
              f"{v[sel].min():.3f}    {v[sel].max():.3f}    {dl[sel].mean():.3f}")
    rank = lambda x: np.argsort(np.argsort(x))
    print(f"  rank correlation of gap and VoI: {np.corrcoef(rank(g), rank(v))[0, 1]:.3f}")


if __name__ == "__main__":
  main()
