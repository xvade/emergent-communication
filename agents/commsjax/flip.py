"""How long does a receiver need to relearn after the sender's signal flips
its meaning?

A "convention" is which bit value a pair uses for "apple". Pairs trained
separately often pick opposite conventions.
(Background and results: agents/docs/experiment_plan.md, experiment E2.)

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
  nocomm-frozen    (with --nocomm RUN_DIR ...) a receiver trained to
                   convergence without the channel, against the same frozen
                   senders. It is a converged network that has no reading of
                   the bit, so it separates "slow because it misreads" from
                   "slow because any converged network retrains slowly".
                   RUN_DIRs are `ppo.py --separate --fixed-roles --no-comm`.
  randtalk-frozen  (with --randtalk RUN_DIR ...) a receiver trained with a
                   sender that talks at random (`ppo.py --random-sender`).
                   It has seen the bit change and learned that it means
                   nothing, which the no-channel receiver never did.

`--modes` restricts the run to some of these. `--replicates R` trains every
pair R times in each mode with different random keys (and different control
receivers), which shows whether an outcome belongs to the pair or to chance.
Every mode and replicate uses its own keys. `--pairs 0` takes as many
mismatched pairs with distinct senders and distinct receivers as exist.

Half of the pairs have a talk-when-apple sender, half the inverse. Optimizer
state starts fresh in every mode. Saved: flip.npz (success and sender talk
rates per update for each mode, one row per pair and replicate),
flip_summary.json and params.pkl (final parameters per mode, leaves
(rows, 2, ...): agent 0 sender, agent 1 receiver; row = pair * R + replicate).

  python -m commsjax.flip --analyze FLIP_DIR [FLIP_DIR ...]      # numpy only

`--analyze` compares the modes of one or more outputs that used the same
pairs and replicates (for example one job for the misreading and new
receivers and one for the two control kinds). It prints, per mode, how many
runs reached 0.99 and the median steps to 0.9 and 0.99; for each pair of
modes, the ratio of steps run by run against the same frozen sender; the
medians split by the sender's convention; and every run that ended below
0.999 with its sender.
"""
import argparse
import json
import os
import pickle

import numpy as np

from commsjax import crossplay


def pick_pairs(names, xdir, n, seed):
  """Choose n mismatched (sender, receiver) pairs from a cross-play output
  (n = 0: as many as possible).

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
      if (n == 0 or got < n // 2) and i not in used_s and j not in used_r:
        pairs.append((int(i), int(j), conv, float(J[xi[i], xi[j]])))
        used_s.add(i); used_r.add(j); got += 1
  return pairs


def analyze(dirs):
  """Compare relearning speed between the modes of one or more flip outputs."""
  modes, pairs, rows = {}, None, None
  for d in dirs:
    with open(os.path.join(d, "flip_summary.json")) as f:
      s = json.load(f)
    if pairs is None:
      pairs, rows = s["pairs"], s.get("row_pair", list(range(len(s["pairs"]))))
    assert [p["sender"] for p in s["pairs"]] == [p["sender"] for p in pairs], "outputs use different pairs"
    modes.update(s["modes"])
  n = len(rows)
  conv = np.array([pairs[q]["sender_conv"] for q in rows])
  steps = {m: {th: np.array([np.nan if v is None else v for v in r[f"steps_to_{th}"]], float)
               for th in ("0p9", "0p99")} for m, r in modes.items()}
  med = lambda v: np.nanmedian(v) if np.isfinite(v).any() else float("nan")
  print(f"{len(pairs)} pairs, {n} runs per mode")
  print("mode               reached 0.99   median steps to 0.9   to 0.99   | to 0.9 with talk-when-apple "
        "senders / with the inverse")
  for m in modes:
    s9, s99 = steps[m]["0p9"], steps[m]["0p99"]
    print(f"{m:18s} {np.isfinite(s99).sum():3d}/{n}        {med(s9):.3g}              {med(s99):.3g}"
          f"   | {med(s9[conv == 'apple']):.3g} / {med(s9[conv == 'noapple']):.3g}")
  print("\nratio of steps, run by run against the same frozen sender (a run that never reached the "
        "threshold counts as slower; the ratio uses runs where both reached it)")
  names = list(modes)
  for i, a_ in enumerate(names):
    for b_ in names[i + 1:]:
      for th in ("0p9", "0p99"):
        x, y = steps[a_][th], steps[b_][th]
        both = np.isfinite(x) & np.isfinite(y)
        r = x[both] / y[both]
        x, y = np.where(np.isnan(x), np.inf, x), np.where(np.isnan(y), np.inf, y)   # never reached = slowest
        slower, faster = int((x > y).sum()), int((x < y).sum())
        print(f"  {a_} / {b_}, to {th.replace('p', '.')}: median {np.median(r):.2f} "
              f"(range {r.min():.2f}-{r.max():.2f}); first is slower in {slower}, faster in {faster} of {n}")
  print("\nruns that ended below 0.999 (mean success of the last 10 updates):")
  for m, r in modes.items():
    last = np.array(r["last10_success"])
    low = np.flatnonzero(last < 0.999)
    print(f"  {m}: {len(low)} of {n}" + "".join(
        f"\n    row {q}: {pairs[rows[q]]['sender']} ({conv[q]}) -> {pairs[rows[q]]['receiver']}  {last[q]:.3f}"
        for q in low))


BATCH = 8   # training runs per compiled call; 8 fit on a 48 GB L40S, 16 don't
ALL_MODES = ("mismatch-frozen", "fresh-frozen", "mismatch-both", "nocomm-frozen", "randtalk-frozen")


def load_receivers(dirs):
  """Agent 1 (the receiver) of every seed in separate-network runs, stacked."""
  trees = []
  for d in dirs:
    with open(os.path.join(d, "params.pkl"), "rb") as f:
      trees.append(crossplay._map(lambda x: x[:, 1], pickle.load(f)))
  return crossplay._map_n(lambda *xs: np.concatenate(xs), trees)


def main():
  p = argparse.ArgumentParser()
  p.add_argument("dirs", nargs="*")
  p.add_argument("--crossplay")
  p.add_argument("--out")
  p.add_argument("--analyze", nargs="+", help="flip outputs to compare (no training)")
  p.add_argument("--nocomm", nargs="*", default=[], help="--no-comm runs (enables nocomm-frozen)")
  p.add_argument("--randtalk", nargs="*", default=[], help="--random-sender runs (enables randtalk-frozen)")
  p.add_argument("--modes", nargs="*", default=None, help=f"subset of {ALL_MODES}")
  p.add_argument("--pairs", type=int, default=8)
  p.add_argument("--replicates", type=int, default=1)
  p.add_argument("--total-steps", type=float, default=1e7)
  p.add_argument("--seed", type=int, default=0)
  a = p.parse_args()
  if a.analyze:
    return analyze(a.analyze)
  if not (a.dirs and a.crossplay and a.out):
    p.error("RUN_DIRs, --crossplay and --out are required unless --analyze is given")

  import jax
  import jax.numpy as jnp
  from commsjax import ppo

  names, _, S, R = crossplay.load_entries(a.dirs)
  pairs = pick_pairs(names, a.crossplay, a.pairs, a.seed)
  n, reps = len(pairs), a.replicates
  print(f"{n} mismatched pairs (sender, receiver, sender convention, cross-play J), "
        f"{reps} replicate(s) each:")
  for i, j, conv, jx in pairs:
    print(f"  {names[i]} -> {names[j]}  {conv}  {jx:.3f}")
  take = lambda tree, idx: crossplay._map(lambda x: x[idx], tree)
  rows = np.repeat(np.arange(n), reps)                 # row -> pair
  n_rows = len(rows)
  send = take(S, np.array([pairs[q][0] for q in rows]))                    # leaves (rows, ...)
  recv = take(R, np.array([pairs[q][1] for q in rows]))

  net = ppo.ActorCritic(8)
  fresh = jax.device_get(jax.vmap(lambda k: net.init(k, jnp.zeros((1, 11, 11, 7))))(
      jax.random.split(jax.random.PRNGKey(a.seed + 7), n_rows)))
  starts = {"mismatch-frozen": recv, "fresh-frozen": fresh, "mismatch-both": recv}
  for mode, dirs in (("nocomm-frozen", a.nocomm), ("randtalk-frozen", a.randtalk)):
    if dirs:
      pool = load_receivers(dirs)
      m = next(iter(crossplay._leaves(pool))).shape[0]
      # Row r gets control receiver r mod m, so replicates of a pair differ.
      starts[mode] = take(pool, np.arange(n_rows) % m)
      print(f"{mode}: {m} control receivers")
  modes = [m for m in (a.modes or starts) if m in starts]

  cfg = dict(ppo.DEFAULTS, separate=True, fixed_roles=True, total_steps=a.total_steps,
             print_every=0)
  spu = cfg["num_envs"] * cfg["num_steps"]             # env steps per update
  pad = (-n_rows) % BATCH                              # fill the last batch with copies of the last row
  idx_p = np.concatenate([np.arange(n_rows), np.full(pad, n_rows - 1)])
  trainers = {}                                        # one compiled function per freeze setting
  finals = {}
  out, summary = {}, dict(pairs=[dict(sender=names[i], receiver=names[j], sender_conv=c,
                                      crossplay_J=jx) for i, j, c, jx in pairs],
                          replicates=reps, row_pair=rows.tolist(),
                          total_steps=a.total_steps, modes={})
  for mode in modes:
    frozen = mode.endswith("frozen")
    if frozen not in trainers:
      train, _, num_updates = ppo.make_train(dict(cfg, freeze_sender=frozen))
      trainers[frozen] = jax.jit(jax.vmap(train))
    # Keys differ between modes and between rows.
    keys = jax.random.split(jax.random.PRNGKey(a.seed + 1000 * (1 + ALL_MODES.index(mode))), len(idx_p))
    fin, succ, ta, tn = [], [], [], []
    for b in range(0, len(idx_p), BATCH):
      idx = idx_p[b:b + BATCH]
      init = crossplay._map_n(lambda x, y: np.stack([x, y], 1),          # (BATCH, 2, ...)
                              [take(send, idx), take(starts[mode], idx)])
      final, m = jax.block_until_ready(trainers[frozen](keys[b:b + BATCH], init))
      fin.append(jax.device_get(final))
      succ.append(np.asarray(m["success"]))
      ta.append(np.asarray(m["sender_comm_apple"])); tn.append(np.asarray(m["sender_comm_noapple"]))
    finals[mode] = crossplay._map_n(lambda *xs: np.concatenate(xs)[:n_rows], fin)
    succ, ta, tn = (np.concatenate(x)[:n_rows] for x in (succ, ta, tn))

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
               sender_kept_convention=[e == pairs[q][2] for e, q in zip(end_conv, rows)])
    summary["modes"][mode] = res
    out[f"{mode}/success"], out[f"{mode}/talk_apple"], out[f"{mode}/talk_noapple"] = succ, ta, tn
    reached = [x for x in res["steps_to_0p99"] if x is not None]
    print(f"== {mode} ({succ.shape[1]} updates of {spu} steps): reached 0.99 in "
          f"{len(reached)}/{n_rows} runs"
          + (f", median {np.median(reached):.3g} steps, range {min(reached):.3g}-{max(reached):.3g}"
             if reached else ""))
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
