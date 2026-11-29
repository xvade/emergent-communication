"""Recovery after a convention flip (E2, second part, in agents/docs/experiment_plan.md).

  python -m commsjax.flip --crossplay XPLAY_DIR --out DIR RUN_DIR [RUN_DIR ...]

RUN_DIRs are separate-network, fixed-role runs with communication. XPLAY_DIR
is a `crossplay.py` output that covers them (it supplies each network's
convention and the cross-play success of each pairing).

A trained receiver that suddenly faces a sender of the opposite convention is
the state right after a flip. This script builds `--pairs` such mismatched
pairs (a sender from one seed, a receiver from another seed with the opposite
convention, cross-play success below 0.1) and trains from there in three ways:

  mismatch-frozen  trained receiver, sender frozen: how long does the receiver
                   take to relearn the bit's meaning?
  fresh-frozen     new, untrained receiver against the same frozen senders:
                   how long does learning from scratch take? (Is misreading
                   worse than not knowing?)
  mismatch-both    both keep learning: which side changes its convention?

Half of the pairs have a talk-when-apple sender, half the inverse. Optimizer
state starts fresh in every mode. Saved: flip.npz (success and sender talk
rates per update for each mode), flip_summary.json and params.pkl (final
parameters per mode).
"""
import argparse
import json
import os
import pickle

import numpy as np

from commsjax import crossplay

MODES = ("mismatch-frozen", "fresh-frozen", "mismatch-both")


def pick_pairs(names, xdir, n, seed):
  """Choose n mismatched (sender, receiver) pairs from a cross-play output.

  Returns tuples (sender index, receiver index, sender convention, cross-play
  J). Indices refer to `names`. Both networks must have learned with their own
  partner (own-pair J > 0.9) and fail together (cross-play J < 0.1).
  """
  with open(os.path.join(xdir, "entries.json")) as f:
    xnames = json.load(f)["names"]
  with open(os.path.join(xdir, "crossplay_summary.json")) as f:
    summ = json.load(f)
  J = np.load(os.path.join(xdir, "crossplay.npz"))["J"]
  xi = np.array([xnames.index(nm) for nm in names])   # our entry -> row in the cross-play matrix
  s_conv = np.array(summ["s_conv"])[xi]
  r_conv = np.array(summ["r_conv"])[xi]
  ok = np.array(summ["own_J"])[xi] > 0.9
  rng = np.random.default_rng(seed)
  pairs = []
  for conv in ("apple", "noapple"):          # sender's convention
    cand = [(i, j) for i in np.flatnonzero(ok & (s_conv == conv))
            for j in np.flatnonzero(ok & (r_conv != conv) & (r_conv != "unclear"))
            if J[xi[i], xi[j]] < 0.1]
    rng.shuffle(cand)
    used_s, used_r, got = set(), set(), 0
    for i, j in cand:                        # distinct senders and receivers
      if got < n // 2 and i not in used_s and j not in used_r:
        pairs.append((int(i), int(j), conv, float(J[xi[i], xi[j]])))
        used_s.add(i); used_r.add(j); got += 1
  return pairs


def main():
  p = argparse.ArgumentParser()
  p.add_argument("dirs", nargs="+")
  p.add_argument("--crossplay", required=True)
  p.add_argument("--out", required=True)
  p.add_argument("--pairs", type=int, default=8)
  p.add_argument("--total-steps", type=float, default=1e7)
  p.add_argument("--seed", type=int, default=0)
  a = p.parse_args()

  import jax
  import jax.numpy as jnp
  from commsjax import ppo

  names, _, S, R = crossplay.load_entries(a.dirs)
  pairs = pick_pairs(names, a.crossplay, a.pairs, a.seed)
  n = len(pairs)
  print(f"{n} mismatched pairs (sender, receiver, sender convention, cross-play J):")
  for i, j, conv, jx in pairs:
    print(f"  {names[i]} -> {names[j]}  {conv}  {jx:.3f}")
  si = np.array([q[0] for q in pairs])
  ri = np.array([q[1] for q in pairs])
  take = lambda tree, idx: crossplay._map(lambda x: x[idx], tree)
  send, recv = take(S, si), take(R, ri)                      # leaves (n, ...)

  cfg = dict(ppo.DEFAULTS, separate=True, fixed_roles=True, total_steps=a.total_steps,
             print_every=0)
  net = ppo.ActorCritic(8)
  fresh = jax.vmap(lambda k: net.init(k, jnp.zeros((1, 11, 11, 7))))(
      jax.random.split(jax.random.PRNGKey(a.seed + 7), n))
  stack2 = lambda s, r: jax.tree.map(lambda x, y: jnp.stack([x, y], 1), s, r)  # (n, 2, ...)
  keys = jax.random.split(jax.random.PRNGKey(a.seed), n)

  finals = {}
  out, summary = {}, dict(pairs=[dict(sender=names[i], receiver=names[j], sender_conv=c,
                                      crossplay_J=jx) for i, j, c, jx in pairs],
                          total_steps=a.total_steps, modes={})
  # All modes use the same senders and the same random keys, so their results
  # are not independent of each other.
  for mode in MODES:
    c = dict(cfg, freeze_sender=mode.endswith("frozen"))
    train, _, num_updates = ppo.make_train(c)
    init = stack2(send, fresh if mode == "fresh-frozen" else recv)
    final, m = jax.block_until_ready(jax.jit(jax.vmap(train))(keys, init))
    finals[mode] = jax.device_get(final)
    succ = np.asarray(m["success"])
    ta, tn = np.asarray(m["sender_comm_apple"]), np.asarray(m["sender_comm_noapple"])
    spu = cfg["num_envs"] * cfg["num_steps"]   # env steps per update

    def first(th):                           # env steps until success first reaches th (None = never)
      return [int((np.flatnonzero(r >= th)[0] + 1) * spu) if (r >= th).any() else None
              for r in succ]

    # Sender's convention over the last 10 updates, from its talk rates.
    end_conv = ["apple" if x > y else "noapple" for x, y in zip(ta[:, -10:].mean(1),
                                                              tn[:, -10:].mean(1))]
    res = dict(first_update_success=succ[:, 0].tolist(),
               steps_to_0p9=first(0.9), steps_to_0p99=first(0.99),
               last10_success=succ[:, -10:].mean(1).tolist(),
               sender_conv_at_end=end_conv,
               sender_kept_convention=[e == q[2] for e, q in zip(end_conv, pairs)])
    summary["modes"][mode] = res
    out[f"{mode}/success"], out[f"{mode}/talk_apple"], out[f"{mode}/talk_noapple"] = succ, ta, tn
    print(f"== {mode} ({num_updates} updates of {spu} steps)")
    for k, v in res.items():
      print(f"  {k}: {[round(x, 3) if isinstance(x, float) else x for x in v]}", flush=True)

  os.makedirs(a.out, exist_ok=True)
  np.savez(os.path.join(a.out, "flip.npz"), **out)
  with open(os.path.join(a.out, "flip_summary.json"), "w") as f:
    json.dump(summary, f, indent=1)
  with open(os.path.join(a.out, "params.pkl"), "wb") as f:
    pickle.dump(finals, f)
  print("saved to", a.out)


if __name__ == "__main__":
  main()
