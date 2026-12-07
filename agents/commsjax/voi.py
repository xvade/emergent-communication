"""When a receiver gains little from listening, is the sender's signal worth
little, or does the receiver fail to use it?

For every trained sender this script measures what the best available
receiver earns with it, and compares that with what the sender's own receiver
earns. (Background and results: agents/docs/experiment_plan.md, experiment E1.)

  python -m commsjax.voi --crossplay XPLAY_DIR --out DIR RUN_DIR [RUN_DIR ...]
  python -m commsjax.voi --checkpoints RUN_DIR --out DIR
  python -m commsjax.voi --combine VOI_DIR [VOI_DIR ...] --out DIR   # numpy only

First form (final networks): RUN_DIRs are `ppo.py --out` directories with
communication; XPLAY_DIR is a `crossplay.py` output that covers them.
Second form (during training): RUN_DIR is one separate-network, fixed-role
run made with `ppo.py --checkpoints N`. Every checkpoint of every seed is
analysed as its own sender, which gives VoI, L and Delta against training
steps (voi_curves.png).
Third form: pools several second-form outputs into one table and one figure.

Terms:
  p      probability that the apple exists in an episode
  J      success rate: share of episodes in which the receiver picks the
         correct pad (also its mean reward per episode)
  J0     baseline: the best success rate without the channel, max(p, 1 - p)
  Delta  gain from listening: J(sender with its own receiver) - J0
  VoI    value of the signal: J(sender with the best receiver) - J0
  L      loss: VoI - Delta, what the own receiver leaves unused or gives away
A low Delta therefore has two possible causes: the sender's signal is worth
little (low VoI), or its receiver misreads or ignores it (high L).
"Frozen" means a network that gets no further training.

The best receiver is unknown, so VoI is a lower bound: the score of the best
of these candidates, each playing with the frozen sender.
  own     the receiver the sender was trained with
  new0..  `--replicates` new receivers trained here against the frozen sender
          for `--total-steps` steps (the sender gets no updates)
  cross   (first form) the receiver from another seed that scored highest
          with this sender in XPLAY_DIR
  final   (second form) the same seed's receiver at the end of training
  extra0.. (with `--extra-receivers RUN_DIR`) the final receiver of every seed
          of another separate-network, fixed-role run, e.g. receivers trained
          with honest senders. They cost no training.
A receiver can always ignore the bit and earn J0, so VoI is never below 0
(proven as result P1 in agents/docs/theory.md). If no candidate beats J0 on the reported set, VoI is set to 0
and the best receiver is listed as "ignore".
`--replicates 0` trains nothing and scores only the existing receivers.
`--min-steps X` (second form) analyses only checkpoints at X env steps or later.
`--senders NAME ...` (second form) analyses only the checkpoints with these
names, as printed in an earlier run's table (for example 43666723:7@1.61e+07).
Use it with a new `--seed` to train more receivers for checkpoints where one
new receiver may not have been enough.
All candidates are scored by the same function (`crossplay.make_play`) on two
sets of `--episodes` starting states. The best candidate is chosen on the
first set; Delta, VoI and L are computed on the second. Choosing the best of
several noisy scores therefore doesn't inflate VoI, and L can come out
slightly negative from noise. Both sets contain exactly the apple
probability's share of apple states, so J0 is exact on them.

`--receivers VOI_DIR` skips the training and rescores the new receivers saved
by an earlier run of the same command (used to rescore older results with the
two-set method).

Senders analysed in the first form: every separate-network, fixed-role sender (the
control: these pairs learned, so L should be near 0), and every seed with an
entry whose own pair scored below 0.9 in XPLAY_DIR (for separate networks
with random roles, both room assignments of that seed).

Saved in DIR: voi_summary.json (one record per sender), voi.npz (scores of
every candidate, and each new receiver's success per training update) and
receivers.pkl (the new receivers' final parameters). Training runs that only
fill up the last batch ("spare" in the log and the summary) are reported by
their training success but never enter VoI.
"""
import argparse
import json
import os
import pickle

import numpy as np

from commsjax import crossplay

BATCH = 8   # training runs per compiled call; 8 fit on a 48 GB L40S, 16 don't


def choose_senders(xdir, names):
  """-> (indices into `names` to analyse, index of each one's `cross` receiver)."""
  with open(os.path.join(xdir, "entries.json")) as f:
    e = json.load(f)
  with open(os.path.join(xdir, "crossplay_summary.json")) as f:
    own_J = np.array(json.load(f)["own_J"])
  J = np.load(os.path.join(xdir, "crossplay.npz"))["J"]
  assert e["names"] == names, "RUN_DIRs must be the ones the cross-play was run on"
  seed = np.array([m["seed_id"] for m in e["meta"]])
  setup = np.array([m["setup"] for m in e["meta"]])
  failed_seeds = set(seed[own_J < 0.9])
  pick = np.flatnonzero((setup == "separate-fixed") | np.isin(seed, list(failed_seeds)))
  # Best receiver from a different seed, by the cross-play scores.
  cross = np.array([np.argmax(np.where(seed != seed[i], J[i], -1.0)) for i in pick])
  return pick, cross


def load_checkpoints(d):
  """Senders and receivers at every checkpoint of a separate/fixed run.

  Returns names, per-sender info, sender params, own receiver params (the
  receiver at the same checkpoint), the seed's final receiver, and the apple
  probability. Parameter leaves have one row per (seed, checkpoint).
  """
  with open(os.path.join(d, "summary.json")) as f:
    summ = json.load(f)
  cfg, steps = summ["config"], summ["checkpoint_steps"]
  assert cfg["separate"] and cfg["fixed_roles"], "needs --separate --fixed-roles"
  with open(os.path.join(d, "checkpoints.pkl"), "rb") as f:
    ck = pickle.load(f)                                # leaves (seeds, n_ckpt, 2, ...)
  with open(os.path.join(d, "params.pkl"), "rb") as f:
    fin = pickle.load(f)                               # leaves (seeds, 2, ...)
  n_seed, n_ck = next(iter(crossplay._leaves(ck))).shape[:2]
  flat = lambda x: x.reshape((n_seed * n_ck,) + x.shape[2:])
  send = crossplay._map(lambda x: flat(x[:, :, 0]), ck)
  own = crossplay._map(lambda x: flat(x[:, :, 1]), ck)
  final = crossplay._map(lambda x: np.repeat(x[:, 1], n_ck, axis=0), fin)
  run = os.path.basename(os.path.normpath(d))
  names = [f"{run}:{i}@{steps[c]:.3g}" for i in range(n_seed) for c in range(n_ck)]
  info = [dict(setup="separate-fixed", seed_index=i, checkpoint=c, env_steps=steps[c])
          for i in range(n_seed) for c in range(n_ck)]
  return names, info, send, own, final, cfg["exists_prob"]


def plot_curves(records, J0, path):
  """VoI, Delta and L against training steps: one line per seed, plus the mean."""
  import matplotlib
  matplotlib.use("Agg")
  import matplotlib.pyplot as plt
  seeds = sorted({r["seed_index"] for r in records})
  fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharex=True)
  for ax, key, title in zip(axes, ("VoI", "Delta", "L"),
                            ("VoI: best receiver's J - J0", "Delta: own receiver's J - J0",
                             "L = VoI - Delta")):
    curves = []
    for sd in seeds:
      rs = sorted((r for r in records if r["seed_index"] == sd), key=lambda r: r["env_steps"])
      x = [r["env_steps"] for r in rs]
      curves.append([r[key] for r in rs])
      ax.plot(x, curves[-1], color="tab:blue", alpha=0.35, lw=1)
    if len({len(c) for c in curves}) == 1:   # a mean needs the same checkpoints for every pair
      ax.plot(x, np.mean(curves, 0), color="black", lw=2, label=f"mean of {len(seeds)} pairs")
    ax.axhline(0, color="gray", lw=0.5)
    ax.set_title(title); ax.set_xlabel("training steps of the pair"); ax.set_ylim(-0.1, 1 - J0 + 0.05)
    if ax.get_legend_handles_labels()[0]:
      ax.legend(loc="center right", fontsize=8)
  fig.tight_layout()
  fig.savefig(path, dpi=150)


def curve_table(records):
  """Print the mean of Delta, VoI and L over seeds at each checkpoint."""
  print("\nmean over seeds by training steps:   steps   Delta   VoI     L   seeds with L > 0.1")
  for st in sorted({r["env_steps"] for r in records}):
    rs = [r for r in records if r["env_steps"] == st]
    print(f"  {st:10.3g}  {np.mean([r['Delta'] for r in rs]):+.3f}  "
          f"{np.mean([r['VoI'] for r in rs]):.3f}  {np.mean([r['L'] for r in rs]):.3f}  "
          f"{sum(r['L'] > 0.1 for r in rs)}/{len(rs)}")


def combine(dirs, out):
  """Pool several --checkpoints outputs: one table, one figure, one JSON."""
  records = []
  for k, d in enumerate(dirs):
    with open(os.path.join(d, "voi_summary.json")) as f:
      summ = json.load(f)
    for r in summ["senders"]:
      records.append(dict(r, seed_index=(k, r["seed_index"])))   # unique across runs
  os.makedirs(out, exist_ok=True)
  curve_table(records)
  plot_curves(records, summ["J0"], os.path.join(out, "voi_curves.png"))
  with open(os.path.join(out, "voi_summary.json"), "w") as f:
    json.dump(dict(J0=summ["J0"], sources=dirs, senders=records), f, indent=1)
  print("saved to", out)


def main():
  p = argparse.ArgumentParser()
  p.add_argument("dirs", nargs="*")
  p.add_argument("--crossplay")
  p.add_argument("--checkpoints", help="a ppo.py --checkpoints run (second form)")
  p.add_argument("--combine", action="store_true", help="dirs are second-form outputs to pool")
  p.add_argument("--out", required=True)
  p.add_argument("--receivers", help="an earlier output of the same command: reuse its new receivers")
  p.add_argument("--no-plot", action="store_true", help="write scores without generating a plot")
  p.add_argument("--replicates", type=int, default=2)
  p.add_argument("--total-steps", type=float, default=5e6)
  p.add_argument("--episodes", type=int, default=4096)
  p.add_argument("--min-steps", type=float, default=0, help="second form: skip earlier checkpoints")
  p.add_argument("--senders", nargs="*", default=[], help="second form: analyse only these checkpoints")
  p.add_argument("--extra-receivers", help="run whose final receivers are extra candidates")
  p.add_argument("--limit", type=int, default=0, help="analyse only the first N senders (for tests)")
  p.add_argument("--seed", type=int, default=0)
  a = p.parse_args()
  if a.combine:
    return combine(a.dirs, a.out)

  import jax
  import jax.numpy as jnp
  from commsjax import ppo

  take = lambda tree, idx: crossplay._map(lambda x: x[idx], tree)
  if a.checkpoints:
    third = "final"
    names, info, send, own, crs, prob = load_checkpoints(a.checkpoints)
    third_names = ["same seed, end of training"] * len(names)
    if a.min_steps or a.senders:
      missing = set(a.senders) - set(names)
      assert not missing, f"--senders not found in the run: {sorted(missing)}"
      keep = np.array([i for i, x in enumerate(info) if x["env_steps"] >= a.min_steps
                       and (not a.senders or names[i] in a.senders)])
      names, info = [names[i] for i in keep], [info[i] for i in keep]
      third_names = third_names[:len(keep)]
      send, own, crs = (take(t, keep) for t in (send, own, crs))
  else:
    third = "cross"
    all_names, meta, S, R = crossplay.load_entries(a.dirs)
    with open(os.path.join(a.crossplay, "entries.json")) as f:
      prob = json.load(f)["exists_prob"]
    pick, cross = choose_senders(a.crossplay, all_names)
    names = [all_names[i] for i in pick]
    info = [dict(setup=meta[i]["setup"]) for i in pick]
    third_names = [all_names[i] for i in cross]
    send, own, crs = take(S, pick), take(R, pick), take(R, cross)   # leaves (M, ...)
  J0 = max(prob, 1 - prob)
  if a.limit:
    names, info, third_names = names[:a.limit], info[:a.limit], third_names[:a.limit]
    send, own, crs = (take(t, slice(0, a.limit)) for t in (send, own, crs))
  M, K = len(names), a.replicates
  print(f"{M} senders, {K} new receivers each, {a.total_steps:.3g} steps, "
        f"devices: {jax.devices()}", flush=True)

  # ---- Train K new receivers against each frozen sender -------------------
  if K == 0 and not a.receivers:   # no new receivers: score the existing candidates only
    new_recv = crossplay._map(lambda v: v[:, None][:, :0], own)    # leaves (M, 0, ...)
    curves, spare = np.zeros((M, 0, 1)), []
  elif a.receivers:      # reuse an earlier run's receivers instead of training
    with open(os.path.join(a.receivers, "receivers.pkl"), "rb") as f:
      saved = pickle.load(f)
    assert saved["senders"] == names, "--receivers was made for different senders"
    new_recv = saved["params"]                                     # leaves (M, K, ...)
    K = next(iter(crossplay._leaves(new_recv))).shape[1]
    curves = np.load(os.path.join(a.receivers, "voi.npz"))["new_receiver_success"]
    spare = []
  else:
    cfg = dict(ppo.DEFAULTS, separate=True, fixed_roles=True, freeze_sender=True,
               exists_prob=prob, total_steps=a.total_steps, print_every=0)
    train, _, num_updates = ppo.make_train(cfg)
    train_v = jax.jit(jax.vmap(train))                 # compiled once, reused per batch
    net = ppo.ActorCritic(8)
    rows = np.repeat(np.arange(M), K)                  # row r trains a receiver for sender rows[r]
    n_rows = len(rows)
    pad = (-n_rows) % BATCH                            # repeat the last row to fill the last batch
    rows_p = np.concatenate([rows, np.full(pad, rows[-1])])
    init_keys = jax.random.split(jax.random.PRNGKey(a.seed + 7), len(rows_p))
    train_keys = jax.random.split(jax.random.PRNGKey(a.seed), len(rows_p))
    new_recv, curves = [], []
    spare = []                                         # (sender row, last-10 success) of fill-up runs
    for b in range(0, len(rows_p), BATCH):
      idx = rows_p[b:b + BATCH]
      s_b = take(send, idx)
      fresh = jax.vmap(lambda k: net.init(k, jnp.zeros((1, 11, 11, 7))))(init_keys[b:b + BATCH])
      init = jax.tree.map(lambda x, y: jnp.stack([jnp.asarray(x), y], 1), s_b, fresh)   # (BATCH, 2, ...)
      final, m = jax.block_until_ready(train_v(train_keys[b:b + BATCH], init))
      final = jax.device_get(final)
      # The sender (agent 0) must come out exactly as it went in.
      for x, y in zip(crossplay._leaves(crossplay._map(lambda v: v[:, 0], final)),
                      crossplay._leaves(s_b)):
        assert np.array_equal(x, y), "frozen sender changed during training"
      new_recv.append(crossplay._map(lambda v: v[:, 1], final))
      curves.append(np.asarray(m["success"]))
      print(f"trained rows {b}-{b + BATCH - 1}: last-10 success "
            f"{[round(float(v), 3) for v in curves[-1][:, -10:].mean(1)]}", flush=True)
    all_last10 = np.concatenate(curves)[:, -10:].mean(1)
    spare = [(int(rows_p[r]), float(all_last10[r])) for r in range(n_rows, len(rows_p))]
    for i, v in spare:
      print(f"spare run against {names[i]}: last-10 success {v:.3f}")
    cat = lambda trees: crossplay._map_n(lambda *xs: np.concatenate(xs)[:n_rows], trees)
    new_recv = crossplay._map(lambda v: v.reshape((M, K) + v.shape[1:]), cat(new_recv))  # (M, K, ...)
    curves = np.concatenate(curves)[:n_rows].reshape(M, K, -1)

  # ---- Score every candidate receiver with its sender ---------------------
  cand_names = ["own"] + [f"new{k}" for k in range(K)] + [third]
  cands = crossplay._map_n(                                        # leaves (M, C, ...)
      lambda o, n, c: np.concatenate([o[:, None], n, c[:, None]], 1), [own, new_recv, crs])
  if a.extra_receivers:                    # the same extra receivers for every sender
    with open(os.path.join(a.extra_receivers, "params.pkl"), "rb") as f:
      extra = crossplay._map(lambda x: x[:, 1], pickle.load(f))    # leaves (X, ...)
    X = next(iter(crossplay._leaves(extra))).shape[0]
    cand_names += [f"extra{k}" for k in range(X)]
    cands = crossplay._map_n(
        lambda c, e: np.concatenate([c, np.broadcast_to(e[None], (M,) + e.shape)], 1), [cands, extra])
  C = len(cand_names)
  # Two sets of starting states, both different from the cross-play run's
  # (its seed is 0). The best receiver is chosen on the first set and every
  # reported score comes from the second, so choosing the best of several
  # noisy scores doesn't inflate VoI. Both sets have exactly the apple
  # probability's share of apple states, so J0 is exact on them.
  F = crossplay.FIELDS
  scores = []
  for offset in (12345, 54321):
    play, policy_act, _ = crossplay.make_play(prob, a.episodes, a.seed + offset, balanced=True)

    def score_sender(x):
      sp, rps, key = x
      return jax.vmap(lambda rp, k: play(policy_act(sp), rp, k))(rps, jax.random.split(key, C))

    keys = jax.random.split(jax.random.PRNGKey(a.seed + offset + 1), M)
    scores.append(np.asarray(jax.lax.map(score_sender, (send, cands, keys))))   # (M, C, fields)
  sel, sc = scores
  J_sel = sel[..., F.index("J")]                                   # (M, C), used only to choose
  Jc = sc[..., F.index("J")]                                       # (M, C), reported
  best = J_sel.argmax(1)                                           # (M,)

  # ---- Report -------------------------------------------------------------
  se = float(np.sqrt(0.25 / a.episodes))
  print(f"\nJ0 = {J0:.2f}; {a.episodes} episodes per score "
        f"(standard error at most {se:.3f})")
  print(f"{'sender':42s} {'own':>6s} " + " ".join(f"{n:>6s}" for n in cand_names[1:])
        + f" {'Delta':>7s} {'VoI':>6s} {'L':>6s}  talk apple/noapple")
  records = []
  for i in range(M):
    delta, voi = Jc[i, 0] - J0, max(Jc[i, best[i]] - J0, 0.0)   # ignoring the bit earns J0
    ta, tn = sc[i, 0, F.index("talk_apple")], sc[i, 0, F.index("talk_noapple")]
    rec = dict(sender=names[i], **info[i], **{f"{third}_receiver": third_names[i]},
               J={n: float(v) for n, v in zip(cand_names, Jc[i])},
               J_select={n: float(v) for n, v in zip(cand_names, J_sel[i])},
               best=cand_names[int(best[i])] if Jc[i, best[i]] > J0 else "ignore",
               Delta=float(delta), VoI=float(voi), L=float(voi - delta),
               talk_apple=float(ta), talk_noapple=float(tn),
               new_receiver_last10=curves[i, :, -10:].mean(1).tolist())
    records.append(rec)
    print(f"{rec['sender']:42s} " + " ".join(f"{v:6.3f}" for v in Jc[i])
          + f" {delta:+7.3f} {voi:6.3f} {voi - delta:6.3f}  {ta:.2f}/{tn:.2f}")
  ctrl = [r for r in records if r["setup"] == "separate-fixed"]
  if ctrl:
    print(f"\ncontrol (separate-fixed, {len(ctrl)} senders): "
          f"mean Delta {np.mean([r['Delta'] for r in ctrl]):.3f}, "
          f"mean VoI {np.mean([r['VoI'] for r in ctrl]):.3f}, "
          f"mean L {np.mean([r['L'] for r in ctrl]):.3f}, "
          f"max L {np.max([r['L'] for r in ctrl]):.3f}; "
          f"new receivers above 0.9: "
          f"{sum(v > 0.9 for r in ctrl for k, v in r['J'].items() if k.startswith('new'))}"
          f"/{len(ctrl) * K}")

  os.makedirs(a.out, exist_ok=True)
  with open(os.path.join(a.out, "voi_summary.json"), "w") as f:
    json.dump(dict(J0=J0, episodes=a.episodes, total_steps=a.total_steps,
                   candidates=cand_names, spare_runs=spare, senders=records), f, indent=1)
  np.savez(os.path.join(a.out, "voi.npz"), new_receiver_success=curves,
           **{f"score_{n}": sc[..., j] for j, n in enumerate(F)})
  with open(os.path.join(a.out, "receivers.pkl"), "wb") as f:
    pickle.dump(dict(senders=names, params=new_recv), f)
  if a.checkpoints:
    if not a.no_plot:
      plot_curves(records, J0, os.path.join(a.out, "voi_curves.png"))
    curve_table(records)


if __name__ == "__main__":
  main()
