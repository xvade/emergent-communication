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

Second mode: how fast is a flip detected? (result P7 in the theory notes)

  python -m commsjax.credibility_grid --flip --crossplay XPLAY_DIR --out DIR \
         [--ppo-flip FLIP_DIR ...] RUN_DIR [RUN_DIR ...]

A receiver first plays a sender with its own convention, which helps it. After
tau episodes that sender is replaced by one with the opposite convention,
which harms it: the receiver now reads every bit the wrong way round. Two
rules decide when to stop listening:
  all-history  the rule above, which averages every episode so far;
  window       stop when the success rate of the last W episodes is below
               J0 - r. W and r are fixed in advance from a horizon T and the
               smallest harm to catch (`--horizon`, `--min-harm`).
P7 predicts that the window rule stops within W episodes of the flip whatever
tau is, and that the all-history rule needs at least tau * (gain before -
margin) / J0 more episodes, so its delay grows with tau. That bound is
checked run by run against each receiver's own gain before the flip, and may
fail in at most `--delta` of the runs.

For each of `--pairs` receivers the script plays real episodes with both
senders and joins the first tau helpful episodes to the harmful ones. Each
receiver's episodes are also reshuffled `--shuffles` times, which is allowed
because episodes of networks that no longer learn are independent draws.
Delays are reported in episodes and in environment steps.

`--ppo-flip` adds the comparison that the theory check lacked: receivers that
relearn by PPO after the same kind of flip. FLIP_DIRs are `flip.py` outputs;
their "mismatch-frozen" runs are receivers that keep training against a
sender of the opposite convention. Reported: environment steps until such a
receiver's success rate is back at J0 (it is no longer harmed) and at 0.9.
Those runs train on 512 copies of the game at once and log once per update,
so their delay is known only to the nearest update.

Saved in DIR: flip_grid.json.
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
  p.add_argument("--flip", action="store_true", help="second mode: detection delay after a flip")
  p.add_argument("--taus", type=int, nargs="*", default=[100, 300, 1000, 3000, 10000])
  p.add_argument("--after", type=int, default=16384, help="--flip: harmful episodes played per receiver")
  p.add_argument("--horizon", type=int, default=50000, help="--flip: T, used to size the window")
  p.add_argument("--min-harm", type=float, default=0.2, help="--flip: smallest harm the window must catch")
  p.add_argument("--shuffles", type=int, default=16)
  p.add_argument("--ppo-flip", nargs="*", default=[], metavar="FLIP_DIR")
  a = p.parse_args()

  import jax
  import jax.numpy as jnp
  import distrax
  from commsjax import toy_env as T
  from commsjax.ppo import ActorCritic

  names, _, S, R = crossplay.load_entries(a.dirs)
  if a.flip:
    return flip(a, names, S, R)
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


def pick_flip(names, xdir, n, seed):
  """-> n triples (receiver, sender with its convention, sender with the opposite one)."""
  with open(os.path.join(xdir, "entries.json")) as f:
    e = json.load(f)
  with open(os.path.join(xdir, "crossplay_summary.json")) as f:
    s = json.load(f)
  xi = np.array([e["names"].index(nm) for nm in names])
  s_conv, r_conv = np.array(s["s_conv"])[xi], np.array(s["r_conv"])[xi]
  ok = (np.array(s["own_J"])[xi] > 0.9) & (s_conv != "unclear") & (r_conv != "unclear")
  rng = np.random.default_rng(seed)
  good = np.flatnonzero(ok)
  out = []
  for j in rng.permutation(good):
    same = [i for i in good if i != j and s_conv[i] == r_conv[j]]
    opp = [i for i in good if i != j and s_conv[i] != r_conv[j]]
    if same and opp:
      out.append((int(j), int(rng.choice(same)), int(rng.choice(opp))))
    if len(out) == n:
      break
  return out


def ppo_relearning(dirs, J0):
  """Env steps until PPO receivers recover after a flip, from flip.py outputs."""
  to_J0, to_09, n = [], [], 0
  for d in dirs:
    with open(os.path.join(d, "flip_summary.json")) as f:
      total = json.load(f)["total_steps"]
    z = np.load(os.path.join(d, "flip.npz"))
    if "mismatch-frozen/success" not in z.files:
      continue
    succ = z["mismatch-frozen/success"]                                        # (runs, updates)
    spu = total / succ.shape[1]
    for r in succ:
      n += 1
      for thr, lst in ((J0, to_J0), (0.9, to_09)):
        i = np.flatnonzero(r >= thr)
        lst.append((i[0] + 1) * spu if len(i) else np.inf)
  return dict(runs=n, steps_per_update=spu, to_J0=to_J0, to_09=to_09)


def flip(a, names, S, R):
  import jax
  import jax.numpy as jnp
  import distrax
  from commsjax import toy_env as T
  from commsjax.ppo import ActorCritic

  trip = pick_flip(names, a.crossplay, a.pairs, a.seed)
  env = T.ToyCommsEnv(exists_prob=0.5, fixed_roles=True)
  net = ActorCritic(env.num_actions)
  J0, taus = 0.5, sorted(a.taus)
  E1, E2 = max(taus), a.after
  print(f"{len(trip)} receivers; {E1} episodes with a helpful sender and {E2} with a harmful one; "
        f"devices: {jax.devices()}", flush=True)

  def make_play(E):
    def play(x):
      """One pairing -> success (0 or 1) and length in steps of each of E episodes."""
      sp, rp, key = x
      k_reset, key = jax.random.split(key)
      obs, st = jax.vmap(env.reset)(jax.random.split(k_reset, E))

      def f(c, _):
        obs, st, key, over, succ, length = c
        key, ks, kr = jax.random.split(key, 3)
        a_s = distrax.Categorical(logits=net.apply(sp, obs[:, 0])[0].logits).sample(seed=ks)
        a_r = distrax.Categorical(logits=net.apply(rp, obs[:, 1])[0].logits).sample(seed=kr)
        obs, st, _, done, info = jax.vmap(env.step_env)(st, jnp.stack([a_s, a_r], 1))
        new = done & ~over
        return (obs, st, key, over | done, jnp.where(new, info["success"], succ),
                jnp.where(new, info["episode_length"], length)), None

      init = (obs, st, key, jnp.zeros((E,), bool), jnp.zeros((E,)), jnp.zeros((E,), jnp.int32))
      (_, _, _, _, succ, length), _ = jax.lax.scan(f, init, None, env.max_steps)
      return succ, length
    return play

  sub = lambda tree, idx: crossplay._map(lambda x: x[np.array(idx)], tree)
  rj, si, sk = ([t[q] for t in trip] for q in range(3))
  k1, k2 = jax.random.split(jax.random.PRNGKey(a.seed))
  n_r = len(trip)
  x1, l1 = (np.asarray(v) for v in jax.lax.map(make_play(E1), (sub(S, si), sub(R, rj), jax.random.split(k1, n_r))))
  x2, l2 = (np.asarray(v) for v in jax.lax.map(make_play(E2), (sub(S, sk), sub(R, rj), jax.random.split(k2, n_r))))
  d1, d2 = x1.mean() - J0, x2.mean() - J0

  W = int(np.ceil(2 * np.log(a.horizon / a.delta) / a.min_harm ** 2))
  r = float(np.sqrt(np.log(a.horizon / a.delta) / (2 * W)))
  print(f"gain before the flip {d1:+.3f} (per receiver {x1.mean(1).min() - J0:+.3f} to {x1.mean(1).max() - J0:+.3f}), "
        f"after {d2:+.3f} ({x2.mean(1).min() - J0:+.3f} to {x2.mean(1).max() - J0:+.3f}); "
        f"steps per episode before {l1.mean():.1f}, after {l2.mean():.1f}")
  print(f"window rule: W = {W} episodes, r = {r:.3f} (horizon {a.horizon}, smallest harm {a.min_harm}); "
        f"all-history rule: delta = {a.delta}")

  rng = np.random.default_rng(a.seed)
  rows = []
  print(f"{'tau':>6s} | all-history: delay in episodes median / 95% / max   in steps median   lower bound "
        f"| window: delay in episodes median / 95% / max   in steps median   bound W | stopped before the flip (all-history, window)")
  for tau in taus + [None]:                              # None: the sender never turns
    da, dw, sa, sw, early_a, early_w, miss_a, miss_w = [], [], [], [], 0, 0, 0, 0
    runs, under, ratio, missed_by = 0, 0, [], {}
    for q in range(n_r):
      for _ in range(a.shuffles):
        runs += 1
        o1, o2 = rng.permutation(E1), rng.permutation(E2)
        t = E1 if tau is None else tau
        x = np.concatenate([x1[q][o1][:t], x2[q][o2]]) if tau is not None else x1[q][o1]
        ln = np.concatenate([l1[q][o1][:t], l2[q][o2]]) if tau is not None else l1[q][o1]
        n = np.arange(1, len(x) + 1)
        cx = np.cumsum(x)
        s_all = int(C.first_true((cx / n - J0 + C.radius(n, a.delta) < 0)[None])[0])
        win = (cx[W - 1:] - np.concatenate([[0.0], cx[:-W]])) / W
        s_win = int(C.first_true((win - J0 + r < 0)[None])[0])
        s_win = s_win + W - 1 if s_win else 0
        cl = np.cumsum(ln)
        for stop, dl, st, name in ((s_all, da, sa, "a"), (s_win, dw, sw, "w")):
          if stop == 0:
            if tau is not None:
              if name == "a":
                miss_a += 1; missed_by[names[trip[q][0]]] = missed_by.get(names[trip[q][0]], 0) + 1
              else: miss_w += 1
          elif stop <= t and tau is not None or (tau is None):
            if name == "a": early_a += 1
            else: early_w += 1
          else:
            dl.append(stop - t); st.append(int(cl[stop - 1] - cl[t - 1]))
            if name == "a":       # P7(3) for this receiver: its own gain before the flip
              lb = t * (x1[q].mean() - J0 - C.radius(t, a.delta)) / J0
              if lb > 0:
                under += stop - t < lb; ratio.append((stop - t) / lb)
    q3 = lambda v: (f"{np.median(v):.0f} / {np.percentile(v, 95):.0f} / {np.max(v):.0f}" if len(v) else "-")
    med = lambda v: f"{np.median(v):.0f}" if len(v) else "-"
    # Shown in the table: the bound of a receiver with the median gain before the flip.
    lower = tau * (np.median(x1.mean(1)) - J0 - C.radius(tau, a.delta)) / J0 if tau is not None else None
    row = dict(tau=tau, runs=runs,
               all_history=dict(delay_episodes=da, delay_steps=sa, missed=miss_a, early=early_a),
               window=dict(delay_episodes=dw, delay_steps=sw, missed=miss_w, early=early_w),
               all_history_lower_bound=lower, runs_below_own_bound=int(under),
               lowest_delay_over_own_bound=float(min(ratio)) if ratio else None, never_stopped_by_receiver=missed_by)
    rows.append(row)
    print(f"{'never' if tau is None else tau:>6} |              {q3(da):>22s}   {med(sa):>8s}   "
          f"{'-' if lower is None else format(max(lower, 0), '.0f'):>8s}    |         {q3(dw):>22s}   {med(sw):>8s}   {W:6d} "
          f"| {early_a}, {early_w} of {runs}" + (f"; never stopped: {miss_a}, {miss_w}" if miss_a or miss_w else "")
          + (f" | all-history delay below the receiver's own bound in {under} of {len(ratio)} runs "
             f"(allowed: {a.delta:.0%}); smallest delay / bound {min(ratio):.2f}" if ratio else "")
          + (f"; never stopped, by receiver: {missed_by}" if missed_by else ""), flush=True)

  out = dict(J0=J0, delta=a.delta, W=W, window_radius=r, horizon=a.horizon, min_harm=a.min_harm,
             gain_before=float(d1), gain_after=float(d2), steps_per_episode_before=float(l1.mean()),
             steps_per_episode_after=float(l2.mean()),
             triples=[dict(receiver=names[j], helpful=names[i], harmful=names[k]) for j, i, k in trip], rows=rows)
  if a.ppo_flip:
    pr = ppo_relearning(a.ppo_flip, J0)
    out["ppo"] = pr
    for key, label in (("to_J0", f"back at J0 = {J0}"), ("to_09", "back at 0.9")):
      v = np.array(pr[key])
      fin = v[np.isfinite(v)]
      print(f"PPO receivers after a flip ({pr['runs']} runs from {len(a.ppo_flip)} flip.py outputs, logged every "
            f"{pr['steps_per_update']:.0f} steps): {label} after {np.median(v):.3g} steps (median), "
            f"{fin.min():.3g} to {fin.max():.3g}; never within the run: {int((~np.isfinite(v)).sum())}")
  os.makedirs(a.out, exist_ok=True)
  with open(os.path.join(a.out, "flip_grid.json"), "w") as f:
    json.dump(out, f, indent=1)
  print("saved to", a.out, flush=True)


if __name__ == "__main__":
  main()
