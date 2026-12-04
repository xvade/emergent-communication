"""Where do the stalled receivers of a flip run fail?

  python -m commsjax.diagnose FLIP_DIR [--mode mismatch-frozen] [--below 0.95]

FLIP_DIR is a `flip.py` output with params.pkl. Every pair whose final
training success in `--mode` is below `--below` is replayed for `--episodes`
episodes, and success is broken down by the apple state and by the receiver's
starting orientation (0-3). A stall at 0.875 would fit a failure in one of
those 2 x 4 = 8 cases; this checks it.

Also printed: the share of apple states among the 4,096 unbalanced scoring
states that `voi.py` used before 2026-11-29 (seed 12345), to check whether an
uneven share explains why unlearned pairs scored 0.507, not 0.500.
"""
import argparse
import json
import os
import pickle

import numpy as np

from commsjax import crossplay


def main():
  p = argparse.ArgumentParser()
  p.add_argument("flip_dir")
  p.add_argument("--mode", default="mismatch-frozen")
  p.add_argument("--below", type=float, default=0.95)
  p.add_argument("--episodes", type=int, default=8192)
  p.add_argument("--seed", type=int, default=0)
  a = p.parse_args()

  import jax
  from commsjax import toy_env as T

  with open(os.path.join(a.flip_dir, "flip_summary.json")) as f:
    summ = json.load(f)
  with open(os.path.join(a.flip_dir, "params.pkl"), "rb") as f:
    params = pickle.load(f)[a.mode]                    # leaves (rows, 2, ...)
  last10 = np.array(summ["modes"][a.mode]["last10_success"])
  row_pair = summ.get("row_pair", list(range(len(last10))))
  stalled = np.flatnonzero(last10 < a.below)
  print(f"{a.mode}: {len(stalled)} of {len(last10)} runs ended below {a.below}")

  play, policy_act, _ = crossplay.make_play(0.5, a.episodes, a.seed + 777, balanced=True,
                                            per_episode=True)
  run = jax.jit(lambda sp, rp, k: play(policy_act(sp), rp, k))
  for r in stalled:
    sp = crossplay._map(lambda x: x[r, 0], params)
    rp = crossplay._map(lambda x: x[r, 1], params)
    e = {k: np.asarray(v) for k, v in run(sp, rp, jax.random.PRNGKey(a.seed + int(r))).items()}
    pair = summ["pairs"][row_pair[r]]
    print(f"\nrun {r}: {pair['sender']} -> {pair['receiver']} "
          f"(training success {last10[r]:.3f}, replay success {e['success'].mean():.3f}, "
          f"timeouts {e['timeout'].mean():.3f})")
    print("  success by apple state (rows) and receiver's starting orientation (columns 0-3);"
          " timeouts in brackets")
    for ap in (True, False):
      cells = []
      for d in range(4):
        m = (e["apple"] == ap) & (e["dir0"][:, 1] == d)
        cells.append(f"{e['success'][m].mean():.3f} [{e['timeout'][m].mean():.2f}]")
      print(f"    apple {'yes' if ap else 'no ':3s}: " + "   ".join(cells))
    print("  success by apple state and sender's starting orientation:")
    for ap in (True, False):
      print(f"    apple {'yes' if ap else 'no ':3s}: " + "   ".join(
          f"{e['success'][(e['apple'] == ap) & (e['dir0'][:, 0] == d)].mean():.3f}" for d in range(4)))

  # Apple share of the old, unbalanced scoring states.
  env = T.ToyCommsEnv(exists_prob=0.5, fixed_roles=True)
  _, st = jax.vmap(env.reset)(jax.random.split(jax.random.PRNGKey(12345), 4096))
  share = float(np.asarray(st.apple).mean())
  print(f"\napple share of the old scoring states (seed 12345, 4096 states): {share:.4f}; "
        f"best score without a channel on them: {max(share, 1 - share):.4f}")


if __name__ == "__main__":
  main()
