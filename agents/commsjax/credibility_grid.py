"""Does the rule "stop listening when the measured gain is clearly too low"
work on episodes of real trained pairs?

The rule and its guarantee are result P5 in agents/docs/theory.md, which
calls this check T2. The measured gain is the receiver's success rate while
listening minus what it would get by ignoring the sender.

  python -m commsjax.credibility_grid --crossplay XPLAY_DIR --out DIR RUN_DIR [RUN_DIR ...]

RUN_DIRs are separate-network, fixed-role `ppo.py --out` runs with
communication; XPLAY_DIR is a `crossplay.py` output that covers them (it
supplies each network's convention).

A round is one gridworld episode: the receiver relies on the sender (it sees
the real bit) and earns 1 for the correct pad. For `--pairs` pairings with the
same convention and as many with opposite conventions (sender and receiver
always from different seeds), this script plays `--episodes` episodes and
feeds the per-episode outcomes, in the order played, to the rule of
Proposition 5 (see credibility.py): rely until estimate + radius < 0.

Expected: same-convention pairings are never dropped and are certified
helpful; opposite-convention pairings are dropped within the bound N.
With fixed policies the episodes are independent draws, so this mainly checks
that gridworld outcomes behave like the binary game's.

Saved in DIR: grid.json (per pairing: J, when it was dropped or certified) and
grid.npz (the per-episode outcomes).
"""
import argparse
import json
import os

import numpy as np

from commsjax import credibility as C
from commsjax import crossplay


def pick(names, xdir, n, seed):
  """-> (sender index, receiver index, 'same' | 'opposite') for 2n pairings."""
  with open(os.path.join(xdir, "entries.json")) as f:
    e = json.load(f)
  with open(os.path.join(xdir, "crossplay_summary.json")) as f:
    s = json.load(f)
  xi = np.array([e["names"].index(nm) for nm in names])
  s_conv, r_conv = np.array(s["s_conv"])[xi], np.array(s["r_conv"])[xi]
  ok = (np.array(s["own_J"])[xi] > 0.9) & (s_conv != "unclear") & (r_conv != "unclear")
  rng = np.random.default_rng(seed)
  out = []
  for kind in ("same", "opposite"):
    cand = [(i, j) for i in np.flatnonzero(ok) for j in np.flatnonzero(ok)
            if i != j and (s_conv[i] == r_conv[j]) == (kind == "same")]
    for k in rng.choice(len(cand), n, replace=False):
      out.append((int(cand[k][0]), int(cand[k][1]), kind))
  return out


def main():
  p = argparse.ArgumentParser()
  p.add_argument("dirs", nargs="+")
  p.add_argument("--crossplay", required=True)
  p.add_argument("--out", required=True)
  p.add_argument("--pairs", type=int, default=32)
  p.add_argument("--episodes", type=int, default=4096)
  p.add_argument("--delta", type=float, default=0.05)
  p.add_argument("--seed", type=int, default=0)
  a = p.parse_args()

  import jax
  import jax.numpy as jnp
  import distrax
  from commsjax import toy_env as T
  from commsjax.ppo import ActorCritic

  names, _, S, R = crossplay.load_entries(a.dirs)
  pairs = pick(names, a.crossplay, a.pairs, a.seed)
  si, ri = np.array([q[0] for q in pairs]), np.array([q[1] for q in pairs])
  send, recv = crossplay._map(lambda x: x[si], S), crossplay._map(lambda x: x[ri], R)
  E = a.episodes
  env = T.ToyCommsEnv(exists_prob=0.5, fixed_roles=True)     # agent 0 is the sender
  net = ActorCritic(env.num_actions)
  J0 = 0.5
  print(f"{len(pairs)} pairings, {E} episodes each, devices: {jax.devices()}", flush=True)

  def play(x):
    """One pairing -> success (0 or 1) of each of E episodes."""
    sp, rp, key = x
    k_reset, key = jax.random.split(key)
    obs, st = jax.vmap(env.reset)(jax.random.split(k_reset, E))

    def f(c, _):
      obs, st, key, over, succ = c
      key, ks, kr = jax.random.split(key, 3)
      a_s = distrax.Categorical(logits=net.apply(sp, obs[:, 0])[0].logits).sample(seed=ks)
      a_r = distrax.Categorical(logits=net.apply(rp, obs[:, 1])[0].logits).sample(seed=kr)
      obs, st, _, done, info = jax.vmap(env.step_env)(st, jnp.stack([a_s, a_r], 1))
      succ = jnp.where(done & ~over, info["success"], succ)   # each env's first episode only
      return (obs, st, key, over | done, succ), None

    init = (obs, st, key, jnp.zeros((E,), bool), jnp.zeros((E,)))
    (_, _, _, _, succ), _ = jax.lax.scan(f, init, None, env.max_steps)
    return succ

  keys = jax.random.split(jax.random.PRNGKey(a.seed), len(pairs))
  x = np.asarray(jax.lax.map(play, (send, recv, keys)))        # (pairings, E)

  n = np.arange(1, E + 1)
  w = C.radius(n, a.delta)
  est = np.cumsum(x, 1) / n - J0
  dropped = C.first_true(est + w < 0)                           # 0 = never
  certified = C.first_true(est - w > 0)
  recs = [dict(sender=names[i], receiver=names[j], kind=kind, J=float(x[q].mean()),
               dropped_at=int(dropped[q]), certified_at=int(certified[q]))
          for q, (i, j, kind) in enumerate(pairs)]
  print(f"rule: rely until estimate + radius < 0; delta = {a.delta}; J0 = {J0}")
  for kind in ("same", "opposite"):
    m = np.array([r["kind"] == kind for r in recs])
    J = x[m].mean(1)
    line = (f"{kind:8s} conventions: {int(m.sum())} pairings, J mean {J.mean():.3f} "
            f"(min {J.min():.3f}, max {J.max():.3f}); dropped {int((dropped[m] > 0).sum())}, "
            f"certified helpful {int((certified[m] > 0).sum())}")
    if (dropped[m] > 0).any():
      d = dropped[m][dropped[m] > 0]
      bound = max(C.exact_stop_bound(J0 - j, a.delta) for j in J[dropped[m] > 0])
      line += (f"; dropped after {int(np.median(d))} episodes (median), {int(d.max())} (max); "
               f"largest exact bound N {bound}")
    if (certified[m] > 0).any():
      c = certified[m][certified[m] > 0]
      line += f"; certified after {int(np.median(c))} episodes (median), {int(c.max())} (max)"
    print(line, flush=True)

  os.makedirs(a.out, exist_ok=True)
  with open(os.path.join(a.out, "grid.json"), "w") as f:
    json.dump(dict(delta=a.delta, J0=J0, episodes=E, pairings=recs), f, indent=1)
  np.savez(os.path.join(a.out, "grid.npz"), success=x.astype(np.int8))
  print("saved to", a.out, flush=True)


if __name__ == "__main__":
  main()
