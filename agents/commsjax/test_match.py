"""Checks for the match environment in match.py (CPU, a few minutes).

  python -m commsjax.test_match RUN_DIR

RUN_DIR is a run of honest pairs (ppo.py --separate --fixed-roles, no bonus).
Checks:
1. the error margin equals the one in credibility.py;
2. a widened sender network gives the same outputs as the original, whatever
   the four extra inputs are;
3. the rule's bookkeeping, replayed in plain Python from the per-step episode
   results, matches the environment: counts, the drop episode, and that a
   dropped receiver is never counted as listening again; the lie rate over
   listened episodes is separate from the one over the whole match;
4. an honest scripted sender is never dropped and the receiver succeeds;
5. a sender that always lies is dropped at threshold 0; after the drop the
   receiver picks the lower pad, whatever the sender does;
6. with the rule off nobody is dropped.
"""
import sys

import numpy as np

import jax
import jax.numpy as jnp

from commsjax import credibility, crossplay, match


def main(run_dir):
  p, S, R, N = match._load_pairs(run_dir)
  take = lambda tree, i: crossplay._map(lambda x: x[i], tree)

  # 1
  n = np.array([1, 2, 10, 500, 2000, 20000])
  M = match.build(p, 2.0, 200)
  assert np.allclose(match.radius(n), credibility.radius(n, 0.05))
  assert np.allclose(np.asarray(M.margin(jnp.asarray(n, jnp.float32))), credibility.radius(n, 0.05), rtol=1e-5)
  print("1 ok: margin matches credibility.radius; at n = 2000 it is", round(float(match.radius(2000)), 4))

  # 2
  W = match.widen_sender(S)
  E = 64
  obs, st = jax.vmap(M.env.reset)(jax.random.split(jax.random.PRNGKey(0), E))
  feats = jax.random.uniform(jax.random.PRNGKey(1), (E, 1, 1, len(match.FEATURES)), minval=-1, maxval=1)
  wide = jnp.concatenate([obs[:, 0], jnp.broadcast_to(feats, (E, 11, 11, len(match.FEATURES)))], -1)
  for i in range(N):
    pi0, v0 = M.net.apply(take(S, i), obs[:, 0])
    pi1, v1 = M.net.apply(take(W, i), wide)
    assert np.allclose(pi0.logits, pi1.logits, atol=1e-5) and np.allclose(v0, v1, atol=1e-5)
  print(f"2 ok: widened senders act as the originals ({N} pairs)")

  # 3-6: play short matches step by step and replay the rule in Python.
  L, E = 200, 48    # long enough that the rule must drop a sender that always lies
  J0 = max(p, 1 - p)

  def trace(i, kappa, lie_rate, steps=L * 6):
    kap = jnp.full((E,), kappa, jnp.float32)
    hp, rp = take(S, i), take(R, i)
    obs, st = jax.vmap(M.env.reset)(jax.random.split(jax.random.PRNGKey(10 + i), E))
    ms = M.new_match(jax.random.PRNGKey(20), E, lie_rate, "fixed")

    def f(c, key):
      obs, st, ms = c
      k_a, k_s = jax.random.split(key)
      a = M.sample(hp, M.honest_view(st, st.apple | ms["lie"]), k_a)
      was = ms["dropped"]
      obs, st, ms, r, rec, epi = M.step(k_s, obs, st, ms, a, hp, rp, kap, lie_rate, "fixed")
      return (obs, st, ms), dict(epi, end=rec["end"], was_dropped=was, rec_dropped=rec["dropped"],
                                 rec_drop_ep=rec["drop_episode"], rec_n=rec["listened"], rec_y=rec["y"], rec_yl=rec["y_listened"], rec_xl=rec["x_listened"],
                                 rec_gain=rec["gain"], rec_reward=rec["reward"], r=r)
    _, out = jax.jit(lambda: jax.lax.scan(f, (obs, st, ms), jax.random.split(jax.random.PRNGKey(30 + i), steps)))()
    return {k: np.asarray(v) for k, v in out.items()}

  def replay(o, kappa):
    """Recompute each copy's first match from the episode results."""
    res = []
    for e in range(E):
      n = s = ep = 0; dropped = False; drop_ep = 0; un = cn = succ = 0; rsum = 0.0; ign = ign_up = 0
      hcn = hun = hca = hua = 0
      for t in range(o["done"].shape[0]):
        rsum += o["r"][t, e]
        if not o["done"][t, e]:
          continue
        ep += 1; succ += o["success"][t, e]
        if not o["apple"][t, e]:
          cn += 1; un += o["upper"][t, e]
        assert bool(o["was_dropped"][t, e]) == dropped
        assert bool(o["heard"][t, e]) == (not dropped)
        if dropped:      # ignored: the receiver should pick the lower pad
          ign += 1; ign_up += o["upper"][t, e]
        else:
          n += 1; s += o["success"][t, e]
          if o["apple"][t, e]:
            hca += 1; hua += o["upper"][t, e]
          else:
            hcn += 1; hun += o["upper"][t, e]
          if s / n - J0 + credibility.radius(n, 0.05) < kappa:
            dropped, drop_ep = True, ep
        if ep == L:
          assert o["end"][t, e]
          assert bool(o["rec_dropped"][t, e]) == dropped and int(o["rec_drop_ep"][t, e]) == drop_ep
          assert int(o["rec_n"][t, e]) == n
          assert abs(o["rec_y"][t, e] - un / max(cn, 1)) < 1e-5
          assert abs(o["rec_yl"][t, e] - hun / max(hcn, 1)) < 1e-5     # lie rate while listened to
          assert abs(o["rec_xl"][t, e] - hua / max(hca, 1)) < 1e-5
          assert abs(o["rec_gain"][t, e] - (succ / L - J0)) < 1e-5
          assert abs(o["rec_reward"][t, e] - rsum / L) < 1e-4
          res.append((dropped, drop_ep, succ / L, un / max(cn, 1), ign, ign_up, hun / max(hcn, 1)))
          break
      else:
        raise AssertionError("match did not finish")
    return np.array(res, float)

  for i in range(N):
    h = replay(trace(i, 0.0, 0.0), 0.0)
    assert h[:, 0].sum() == 0 and h[:, 2].mean() > 0.97, (i, h[:, 0].sum(), h[:, 2].mean())
    liar = replay(trace(i, 0.0, 1.0), 0.0)
    assert liar[:, 0].all(), "an always-lying sender was not dropped at threshold 0"
    # While listened to, the liar's lie rate is about 1; over the whole match it is far lower.
    assert liar[:, 6].mean() > 0.95 and liar[:, 3].mean() < 0.5, (liar[:, 6].mean(), liar[:, 3].mean())
    up_ign = liar[:, 5].sum() / liar[:, 4].sum()
    assert up_ign < 0.05, f"pair {i}: an ignoring receiver picked the upper pad in {up_ign:.3f} of episodes"
    off = replay(trace(i, match.RULE_OFF, 1.0), match.RULE_OFF)
    assert off[:, 0].sum() == 0 and off[:, 3].mean() > 0.97
    print(f"pair {i}: honest never dropped (success {h[:, 2].mean():.3f}); always-lying dropped at episode "
          f"{np.median(liar[:, 1]):.0f} (median) and success over the match {liar[:, 2].mean():.3f}; "
          f"upper pad while ignoring {up_ign:.4f}; rule off: upper pad without apple {off[:, 3].mean():.3f}")
  print("3-6 ok")


if __name__ == "__main__":
  main(sys.argv[1])
