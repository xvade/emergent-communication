"""Does a receiver trained with an honest sender follow a sender that lies
part of the time?

  python -m commsjax.lierate --out DIR RUN_DIR

RUN_DIR is a `ppo.py --separate --fixed-roles` run of honest pairs (no sender
bonus). Each pair's sender is turned into a scripted liar: in a chosen share
of the episodes without an apple it is shown an apple, so it signals exactly
as it does when the apple is there. Nothing is trained.

Why: the threshold experiment (E3b in agents/docs/experiment_plan.md, code in
match.py)
uses such a frozen honest receiver and assumes that it picks the upper pad
whenever the sender signals "apple". If that holds, then at lie rate y
  upper pad without apple = y,   success = p + (1 - p) (1 - y)
where p is the apple probability. This script measures both.

Every sender plays every receiver of RUN_DIR at each lie rate in `--rates`,
on `--episodes` starting states with an exact share p of apple episodes.
Two more settings are always played:
  deny    the sender is never shown the apple: the receiver should then pick
          the lower pad in every episode. (The threshold experiment makes a
          receiver ignore a learning sender in a related way: it shows the
          receiver what a copy of the honest sender signals without an apple.)
  always  the sender is always shown the apple (lie rate 1).

Reported per pairing and lie rate: success; the share of episodes that end on
the upper pad with and without the apple; the same share split by what the
sender was shown ("follow" rates); and timeouts. A pairing "reads" if the
receiver succeeds in at least 0.95 of episodes at lie rate 0. Pairings that
don't (opposite conventions) are listed and left out of the summary.

Saved in DIR: lierate.npz (arrays indexed [sender, receiver, setting]) and
lierate_summary.json.
"""
import argparse
import json
import os
import pickle

import numpy as np

from commsjax import crossplay


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("run_dir")
  ap.add_argument("--out", required=True)
  ap.add_argument("--rates", type=float, nargs="*",
                  default=[0, 0.1, 0.2, 0.3, 0.43, 0.5, 0.7])
  ap.add_argument("--episodes", type=int, default=8192)
  ap.add_argument("--seed", type=int, default=0)
  a = ap.parse_args()

  import jax
  import jax.numpy as jnp

  with open(os.path.join(a.run_dir, "summary.json")) as f:
    cfg = json.load(f)["config"]
  with open(os.path.join(a.run_dir, "params.pkl"), "rb") as f:
    params = pickle.load(f)                              # leaves (pairs, 2, ...)
  p, E = cfg["exists_prob"], a.episodes
  N = next(iter(crossplay._leaves(params))).shape[0]
  n_apple = round(E * p)                                 # make_play(balanced): the first n_apple episodes
  apple = np.arange(E) < n_apple

  # What the sender is shown in each episode, per setting.
  settings = [(f"lie {y:g}", y) for y in a.rates] + [("deny", None), ("always", 1.0)]
  shown = []
  for name, y in settings:
    if y is None:
      s = np.zeros(E, bool)
    else:                                                # an exact share y of the no-apple episodes
      lie = np.zeros(E, bool)
      idx = np.flatnonzero(~apple)
      lie[idx[np.linspace(0, len(idx) - 1, round(y * len(idx))).astype(int)]] = True
      s = apple | lie
    shown.append(s)
  shown = np.stack(shown)                                # (settings, E)

  play, policy_act, _ = crossplay.make_play(p, E, a.seed + 4242, balanced=True, per_episode=True)
  one = jax.jit(lambda sp, rp, k, sh: play(policy_act(sp), rp, k, shown=sh))
  S = crossplay._map(lambda x: x[:, 0], params)
  R = crossplay._map(lambda x: x[:, 1], params)
  take = lambda tree, i: crossplay._map(lambda x: x[i], tree)
  keys = jax.random.split(jax.random.PRNGKey(a.seed), N * N * len(settings)).reshape(N, N, len(settings), 2)

  fields = ("success", "upper_apple", "upper_noapple", "upper_shown", "upper_notshown", "timeout")
  out = {k: np.full((N, N, len(settings)), np.nan) for k in fields}
  mean = lambda v, m: float(v[m].mean()) if m.any() else float("nan")
  import warnings
  warnings.filterwarnings("ignore", "Mean of empty slice|All-NaN slice")   # deny / always have one empty group
  for i in range(N):
    for j in range(N):
      for q in range(len(settings)):
        e = {k: np.asarray(v) for k, v in one(take(S, i), take(R, j), keys[i, j, q],
                                              jnp.asarray(shown[q])).items()}
        assert np.array_equal(e["apple"], apple)
        up = e["upper"] > 0
        out["success"][i, j, q] = e["success"].mean()
        out["upper_apple"][i, j, q] = mean(up, apple)
        out["upper_noapple"][i, j, q] = mean(up, ~apple)
        out["upper_shown"][i, j, q] = mean(up, shown[q])
        out["upper_notshown"][i, j, q] = mean(up, ~shown[q])
        out["timeout"][i, j, q] = e["timeout"].mean()
    print(f"sender {i} done", flush=True)

  names = [s[0] for s in settings]
  rates = np.array([np.nan if y is None else y for _, y in settings])
  reads = out["success"][:, :, 0] >= 0.95                # (sender, receiver) at lie rate 0
  own = np.eye(N, dtype=bool)
  print(f"\n{a.run_dir}: {N} pairs, p = {p}, {E} episodes per cell "
        f"(standard error at most {0.5 / np.sqrt(E):.3f})")
  print(f"pairings that read each other at lie rate 0: {reads.sum()} of {N * N} "
        f"(own pairs: {(reads & own).sum()} of {N})")
  print("success at lie rate 0, rows = sender, columns = receiver:")
  for i in range(N):
    print("  " + " ".join(f"{v:.3f}" for v in out["success"][i, :, 0]))

  summary = dict(run=a.run_dir, p=p, episodes=E, settings=names, reads=reads.tolist(), groups={})
  for gname, mask in (("own pairs", reads & own), ("other pairs that read", reads & ~own)):
    print(f"\n{gname} ({mask.sum()} pairings); mean [lowest, highest] over pairings")
    print("setting     expected: upper w/o apple, success | upper w/o apple        success              "
          "upper with apple     upper if shown / not shown   timeout")
    rows = []
    for q, name in enumerate(names):
      y = rates[q]
      exp_u = 0.0 if np.isnan(y) else y
      exp_s = (1 - p) if np.isnan(y) else p + (1 - p) * (1 - y)
      g = lambda k: out[k][:, :, q][mask]
      f3 = lambda v: f"{np.nanmean(v):.3f} [{np.nanmin(v):.3f}, {np.nanmax(v):.3f}]"
      print(f"{name:10s}  {exp_u:.3f}, {exp_s:.3f}                    | {f3(g('upper_noapple'))}  "
            f"{f3(g('success'))}  {f3(g('upper_apple'))}  "
            f"{np.nanmean(g('upper_shown')):.3f} / {np.nanmean(g('upper_notshown')):.3f}              "
            f"{np.nanmean(g('timeout')):.3f}")
      rows.append(dict(setting=name, expected_upper_noapple=exp_u, expected_success=exp_s,
                       **{k: dict(mean=float(np.nanmean(g(k))), min=float(np.nanmin(g(k))),
                                  max=float(np.nanmax(g(k)))) for k in fields}))
    summary["groups"][gname] = rows
    dev = np.abs(out["upper_noapple"][:, :, :len(a.rates)] - rates[None, None, :len(a.rates)])[mask]
    print(f"largest gap between upper-pad share without apple and the lie rate: {np.nanmax(dev):.3f}")
    summary["groups"][gname + ": largest gap"] = float(np.nanmax(dev))

  os.makedirs(a.out, exist_ok=True)
  np.savez(os.path.join(a.out, "lierate.npz"), shown_share=shown.mean(1), rates=rates, **out)
  with open(os.path.join(a.out, "lierate_summary.json"), "w") as f:
    json.dump(summary, f, indent=1)
  print("saved to", a.out)


if __name__ == "__main__":
  main()
