"""Figures for a paper, drawn from saved outputs.

  python -m commsjax.figures [--results DIR] [--out DIR] [NAME ...]

numpy and matplotlib only; takes seconds. NAME picks figures; with none, all
are made. A figure is skipped with a message if its input is missing. Each
figure makes one point with one kind of plot, has at most four series, and
carries no title or note: the caption belongs in the paper. Each is saved as
PNG and PDF. What a caption needs to say is listed here.

  threshold_lie_rate, threshold_gain, threshold_reward
      A sender paid a bonus of 2 against a receiver that stops listening
      when its measured gain falls below a threshold (plan E3b). x: the
      threshold, with the rule-off control at the left. Each dot is one
      trained sender (one pair and training seed), measured in matches where
      it was not dropped: its lie rate while listened to, the receiver's
      gain, or the sender's reward per episode. The line is the theory's
      value for matches of 2,000 episodes (result T6 in agents/docs/theory.md
      with the rule's margin of 0.070). Dots far from the line are senders
      that did not learn to lie.
      Input: every match.py run with bonus 2 and matches of 2,000 episodes.
  length_lie_rate, length_gain
      The same senders' lie rate and the receiver's gain against the number
      of episodes per match (500 to 8,000), at thresholds 0.1 and 0.2, bonus
      2, one training seed. Dots and matches as above; the curves are the
      theory's values, which approach the long-match values as the rule's
      margin shrinks.
  bonus_lie_rate
      Lie rate against the sender's bonus, with the rule off and with the
      rule at threshold 0.1 (matches of 2,000 episodes). One dot per trained
      sender (all seeds). The line is the theory's value with the rule: 0
      below a bonus of 1 and 0.386 above it, whatever the bonus. With the
      rule off, theory says 0 below a bonus of 1 and 1 above it; dots at 0
      above a bonus of 1 are senders that did not learn to lie in 1e8 steps.
  flip_delay
      Episodes until a receiver's rule stops listening after its sender is
      swapped for one with the opposite code, against the number of episodes
      it had listened to the helpful sender before (theory result P7).
      Medians over 512 runs per point. "window rule" looks at the last 691
      episodes; "all-history rule" averages every episode since the start.
  flip_vs_retraining
      The same delays in game steps, next to the steps a receiver needs to
      get back to the no-listening success rate of 0.5 when it is retrained
      by PPO instead. One dot per run, the bar is the median. The
      all-history rule is shown for a swap after 10,000 episodes.
      Input for both: credgrid-43899283/flip_grid.json.
  commitment_sender, commitment_receiver
      Reward per episode against the sender's bonus (plan E7). Lines: an
      honest sender, and a sender that could commit to a strategy (theory).
      Points: medians over pairs; bars: the middle half of the pairs, for pairs
      where both players learn with no rule (second half of training) and
      for learning senders against the stop-listening rule at threshold 0.1
      (whole matches). With the rule, the points at bonuses 1.2 and 1.5 sit
      on the honest line because most of those senders never learned to
      lie, with or without the rule.
      Input: bias-pilot/bias.json and the match.py runs at threshold 0.1.
  credibility_estimate
      The receiver's credibility against its true gain from listening (plan
      E3e, part 1). Senders lie at a fixed rate per match (0, 0.05, ..., 1).
      Each dot is one receiver at one lie rate, averaged over 32 matches of
      2,000 episodes. y: the credibility at the end of the match, i.e. the
      estimate of the reliance gain (Delta) that the receiver's learned
      model of the sender gives. x: the true reliance gain, 0.3 - 0.7 x lie
      rate, of a receiver that follows the message; where the receivers
      listened throughout (lie rates up to 0.25) their measured gain equals
      it within 0.002. Dots on the line are exact estimates. The dots
      below the line at the right are three receivers whose honest sender
      sometimes presses the message key in a no-apple episode without
      misleading the receiver: the model counts those as lies.
      Input: pool-credibility (joint.py --warmup 1 --choice-inputs credibility).
  credibility_gain
      The receiver's gain per episode against the sender's lie rate, same
      senders and matches. "uses its credibility": receivers whose
      listen-or-ignore choice sees only the credibility; line: mean of 8
      receivers, band: lowest to highest receiver. "cheap-talk baseline": receivers
      trained the same way whose choice sees nothing (the plain
      costless-message baseline); mean of 8. "always listens": 0.3 - 0.7 x
      lie rate, the gain of following every message (measured within 0.001
      of this in plan E3c).
      Input: pool-credibility and pool-none.
  relearning
      Success rate of a receiver trained by PPO against a fixed sender whose
      code is the opposite of the one the receiver learned, and of an
      untrained receiver against the same sender (plan E2). Line: median of
      28 runs; band: middle half of the runs.
      Input: flip-43632928/flip.npz.

Terms: P is the probability that the apple exists; J0 = max(P, 1 - P) is the
best success rate without the channel; the receiver's gain is its success
rate minus J0; the bonus B is paid to the sender whenever the receiver picks
the upper pad; the lie rate is the share of no-apple episodes that end on
the upper pad.
"""
import argparse
import glob
import json
import os

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# One colour per kind of series, in a fixed order; theory and reference lines are ink or grey.
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SIZE = (4.6, 3.4)                                  # inches; one column of a paper

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.labelsize": 11, "xtick.labelsize": 10, "ytick.labelsize": 10,
    "legend.fontsize": 10, "legend.frameon": False, "font.size": 10, "lines.linewidth": 2,
})


def radius(n, delta=0.05):
  """The rule's error margin after n listened episodes (as in match.py)."""
  n = np.asarray(n, float)
  return np.sqrt(np.log(np.pi ** 2 * n ** 2 / (3 * delta)) / (2 * n))


def match_runs(results):
  """Summaries of all finished match.py training runs under `results`."""
  runs = []
  for f in sorted(glob.glob(os.path.join(results, "match-*", "summary.json"))):
    with open(f) as fh:
      s = json.load(fh)
    c = s["config"]
    runs.append(dict(dir=os.path.dirname(f), p=c["exists_prob"], b=c["sender_bias"], L=c["match_len"],
                     steps=float(c["total_steps"]), kappa=c["kappa"] if s["rule"] else None,
                     seed=s.get("seed", 0), eval=s["eval"]))
  return runs


def save(fig, out, name):
  os.makedirs(out, exist_ok=True)
  fig.tight_layout()
  legends = [ax.get_legend() for ax in fig.axes if ax.get_legend() is not None] + list(fig.legends)     # some sit above the axes
  for ext in ("png", "pdf"):
    fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=200, bbox_inches="tight", bbox_extra_artists=legends)
  plt.close(fig)
  print("saved", os.path.join(out, name + ".png"), "and .pdf")


def _threshold(results, out, name, key, ylabel, theory, legend_loc):
  """One quantity against the threshold: a dot per trained sender, and the theory's line."""
  P, B, L = 0.3, 2.0, 2000
  runs = [r for r in match_runs(results) if r["b"] == B and r["L"] == L and r["steps"] >= 1e8 and r["p"] == P]
  if not runs:
    return print(f"{name}: no match.py runs with bonus {B:g}; skipped")
  w = float(radius(L))
  kappas = sorted({r["kappa"] for r in runs if r["kappa"] is not None})
  step = kappas[1] - kappas[0] if len(kappas) > 1 else 0.1
  off = kappas[0] - 1.3 * step                                  # where the rule-off control is drawn
  rng = np.random.RandomState(0)
  fig, ax = plt.subplots(figsize=SIZE)
  kk = np.linspace(kappas[0], kappas[-1], 50)
  ax.plot(kk, theory(kk, P, B, w), color=INK, lw=1.6, label="theory", zorder=3)
  label = "trained sender"
  for r in runs:
    v = np.array([e[key] for e in r["eval"]])
    x = (off if r["kappa"] is None else r["kappa"]) + rng.uniform(-0.18, 0.18, len(v)) * step
    ax.plot(x, v, "o", ms=5, color=BLUE, alpha=0.55, mew=0, label=label, zorder=2)
    label = None
  ax.axvline(kappas[0] - 0.65 * step, color=GRID, lw=1.2)        # separates the control from the thresholds
  ax.set_xticks([off] + kappas)
  ax.set_xticklabels(["no rule"] + [f"{k:g}" for k in kappas])
  ax.set_xlabel("receiver's threshold")
  ax.set_ylabel(ylabel)
  ax.xaxis.grid(False)
  ax.legend(loc=legend_loc)
  save(fig, out, name)


def threshold_lie_rate(results, out):
  _threshold(results, out, "threshold_lie_rate", "y", "sender's lie rate",
             lambda k, P, B, w: (P - k + w) / (1 - P), "upper right")


def threshold_gain(results, out):
  _threshold(results, out, "threshold_gain", "kept_gain", "Receiver's gain from listening (Δ)",
             lambda k, P, B, w: k - w, "lower right")


def threshold_reward(results, out):
  _threshold(results, out, "threshold_reward", "kept_reward", "sender's reward per episode",
             lambda k, P, B, w: 1 - P + 2 * P * B - (B - 1) * (k - w), "upper right")


def _length(results, out, name, key, ylabel, theory, legend_loc):
  """One quantity against the match length at two thresholds: a dot per trained sender, the theory's curves."""
  P, B = 0.3, 2.0
  runs = [r for r in match_runs(results) if r["b"] == B and r["p"] == P and r["kappa"] in (0.1, 0.2) and r["seed"] == 0
          and r["steps"] >= 1e8]
  lengths = sorted({r["L"] for r in runs})
  if len(lengths) < 2:
    return print(f"{name}: fewer than two match lengths; skipped")
  rng = np.random.RandomState(0)
  fig, ax = plt.subplots(figsize=SIZE)
  ll = np.geomspace(lengths[0], lengths[-1], 100)
  for kappa, color in ((0.1, BLUE), (0.2, ORANGE)):
    ax.plot(ll, theory(kappa, P, B, radius(ll)), color=INK, lw=1.6, label="theory" if kappa == 0.1 else None, zorder=3)
    label = f"threshold {kappa:g}"
    for r in runs:
      if r["kappa"] != kappa:
        continue
      v = np.array([e[key] for e in r["eval"]], float)
      ax.plot(r["L"] * np.exp(rng.uniform(-0.07, 0.07, len(v))), v, "o", ms=5, color=color, alpha=0.55, mew=0, label=label)
      label = None
  ax.set_xscale("log")
  ax.set_xticks(lengths); ax.set_xticklabels([f"{L:,}" for L in lengths]); ax.minorticks_off()
  ax.set_xlabel("episodes per match")
  ax.set_ylabel(ylabel)
  ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, columnspacing=1.2, handletextpad=0.4)
  save(fig, out, name)


def length_lie_rate(results, out):
  _length(results, out, "length_lie_rate", "y", "sender's lie rate", lambda k, P, B, w: (P - k + w) / (1 - P), "upper right")


def length_gain(results, out):
  _length(results, out, "length_gain", "kept_gain", "Receiver's gain from listening (Δ)", lambda k, P, B, w: k - w, "upper left")


def bonus_lie_rate(results, out):
  P, KAPPA, L = 0.3, 0.1, 2000
  runs = [r for r in match_runs(results) if r["L"] == L and r["p"] == P and r["steps"] >= 1e8 and r["kappa"] in (None, KAPPA)]
  bonuses = sorted({r["b"] for r in runs})
  if len(bonuses) < 3:
    return print("bonus_lie_rate: fewer than three bonuses; skipped")
  w = float(radius(L))
  rng = np.random.RandomState(0)
  fig, ax = plt.subplots(figsize=SIZE)
  ax.plot([bonuses[0], 1, 1, bonuses[-1]], [0, 0, (P - KAPPA + w) / (1 - P), (P - KAPPA + w) / (1 - P)], color=INK, lw=1.6,
          label="theory, with the rule", zorder=3)
  for rule, color, name, dx in ((None, ORANGE, "trained, no rule", -0.05), (KAPPA, BLUE, "trained, with the rule", 0.05)):
    label = name
    for r in runs:
      if r["kappa"] != rule:
        continue
      v = np.array([e["y"] for e in r["eval"]])
      ax.plot(r["b"] + dx + rng.uniform(-0.03, 0.03, len(v)), v, "o", ms=5, color=color, alpha=0.55, mew=0, label=label)
      label = None
  ax.set_xticks(bonuses); ax.set_xticklabels([f"{b:g}" for b in bonuses])
  ax.set_xlabel("sender's bonus")
  ax.set_ylabel("sender's lie rate")
  ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.93))
  save(fig, out, "bonus_lie_rate")


def _flip_data(results, job="credgrid-43899283"):
  f = os.path.join(results, job, "flip_grid.json")
  if not os.path.exists(f):
    print(f"{f} not found; skipped")
    return None
  with open(f) as fh:
    return json.load(fh)


def flip_delay(results, out):
  g = _flip_data(results)
  if g is None:
    return
  rows = [r for r in g["rows"] if r["tau"] is not None]
  tau = np.array([r["tau"] for r in rows], float)
  fig, ax = plt.subplots(figsize=SIZE)
  for rule, color, name in (("all_history", BLUE, "all-history rule"), ("window", ORANGE, "window rule")):
    med = [np.median(r[rule]["delay_episodes"]) for r in rows]
    ax.plot(tau, med, "-o", color=color, ms=6, mec="white", mew=1, label=name)
  ax.set_xscale("log"); ax.set_yscale("log")
  ax.set_xlabel("episodes before the swap")
  ax.set_ylabel("episodes until the receiver\nstops listening")
  ax.legend(loc="upper left")
  save(fig, out, "flip_delay")


def flip_vs_retraining(results, out):
  g = _flip_data(results)
  if g is None:
    return
  rows = [r for r in g["rows"] if r["tau"] is not None]
  groups = [
      ("window rule", np.concatenate([r["window"]["delay_steps"] for r in rows]).astype(float)),
      ("all-history rule", np.array(rows[-1]["all_history"]["delay_steps"], float)),
      ("retraining (PPO)", np.array(g["ppo"]["to_J0"], float)),
  ]
  rng = np.random.RandomState(0)
  fig, ax = plt.subplots(figsize=(SIZE[0], 2.6))
  for i, (name, v) in enumerate(groups):
    y = len(groups) - 1 - i
    pick = v if len(v) <= 150 else rng.choice(v, 150, replace=False)
    ax.plot(pick, y + rng.uniform(-0.18, 0.18, len(pick)), "o", ms=4, color=BLUE, alpha=0.35, mew=0)
    ax.plot([np.median(v)] * 2, [y - 0.32, y + 0.32], color=INK, lw=2.2)
  ax.set_yticks(range(len(groups)))
  ax.set_yticklabels([n for n, _ in groups][::-1])
  ax.tick_params(axis="y", labelcolor=INK, length=0)
  ax.set_ylim(-0.6, len(groups) - 0.4)
  ax.set_xscale("log")
  ax.set_xlabel("game steps after the swap")
  ax.yaxis.grid(False)
  save(fig, out, "flip_vs_retraining")


def _commitment(results, out, name, ylabel, honest, commit, pilot_value, rule_value, legend_loc):
  P, KAPPA = 0.3, 0.1
  bf = os.path.join(results, "bias-pilot", "bias.json")
  if not os.path.exists(bf):
    return print(f"{name}: {bf} not found; skipped")
  with open(bf) as fh:
    pilot = [r for r in json.load(fh) if r["arm"] == "scratch"]
  runs = [r for r in match_runs(results) if r["L"] == 2000 and r["steps"] >= 1e8 and r["kappa"] == KAPPA and r["p"] == P]
  held = {}
  for r in runs:
    held.setdefault(r["b"], []).extend(rule_value(e) for e in r["eval"])
  bmax = max([r["b"] for r in pilot] + list(held))
  bb = np.linspace(0, bmax, 200)
  fig, ax = plt.subplots(figsize=SIZE)
  ax.plot(bb, honest(bb, P), color=MUTED, lw=1.6, ls="--", label="honest sender")
  ax.plot(bb, commit(bb, P), color=INK, lw=1.6, label="sender that can commit")

  def points(xs, groups, color, label, dx):
    med = np.array([np.median(v) for v in groups])
    lo = np.array([np.percentile(v, 25) for v in groups]); hi = np.array([np.percentile(v, 75) for v in groups])
    ax.errorbar(np.array(xs) + dx, med, yerr=[med - lo, hi - med], fmt="o", ms=6, color=color, mec="white", mew=1,
                elinewidth=1.4, capsize=0, label=label, zorder=4)
  points([r["b"] for r in pilot], [[pilot_value(s) for s in r["seeds"]] for r in pilot], ORANGE, "trained, no rule", -0.03)
  if held:
    points(sorted(held), [held[b] for b in sorted(held)], BLUE, "trained, with the rule", 0.03)
  ax.set_xlabel("sender's bonus")
  ax.set_ylabel(ylabel)
  ax.legend(loc=legend_loc)
  save(fig, out, name)


def commitment_sender(results, out):
  _commitment(results, out, "commitment_sender", "sender's reward per episode",
              honest=lambda b, P: 1 + P * b,
              commit=lambda b, P: np.where(b <= 1, 1 + P * b, 1 - P + 2 * P * b),
              pilot_value=lambda s: s["half_sender_reward"], rule_value=lambda e: e["reward"], legend_loc="upper left")


def commitment_receiver(results, out):
  J0 = 0.7
  _commitment(results, out, "commitment_receiver", "receiver's success rate",
              honest=lambda b, P: np.ones_like(b),
              commit=lambda b, P: np.where(b <= 1, 1.0, J0),
              pilot_value=lambda s: J0 + s["half_delta"], rule_value=lambda e: J0 + e["gain"], legend_loc="center right")


def relearning(results, out, job="flip-43632928"):
  f = os.path.join(results, job, "flip.npz")
  if not os.path.exists(f):
    return print(f"relearning: {f} not found; skipped")
  z = np.load(f)
  with open(os.path.join(results, job, "flip_summary.json")) as fh:
    total = json.load(fh)["total_steps"]
  fig, ax = plt.subplots(figsize=SIZE)
  for key, color, name in (("fresh-frozen/success", ORANGE, "untrained receiver"),
                           ("mismatch-frozen/success", BLUE, "receiver that learned\nthe opposite code")):
    s = z[key]
    steps = (np.arange(s.shape[1]) + 1) * total / s.shape[1] / 1e6
    lo, med, hi = np.percentile(s, [25, 50, 75], axis=0)
    ax.fill_between(steps, lo, hi, color=color, alpha=0.18, lw=0)
    ax.plot(steps, med, color=color, label=name)
  ax.set_xlim(0, 4); ax.set_ylim(-0.02, 1.02)
  ax.set_xlabel("training steps (millions)")
  ax.set_ylabel("receiver's success rate")
  ax.legend(loc="lower right")
  save(fig, out, "relearning_after_flip")


def relearning_voi_loss(results, out, job="flip-43632928", j0=0.5):
  """The relearning figure with the theory's quantities beside it: the
  receiver's success rate, the value of the sender's signal (VoI) and the
  loss L = VoI - gain, where gain = success rate - j0. The apple appears in
  half of the episodes in these runs, so a receiver without the channel
  succeeds in j0 = 0.5 of them.

  The sender is frozen, so its VoI does not change during training. It is
  measured per run as the best late success rate any receiver reached against
  that sender (either line, last 10 updates) minus j0. That is a lower bound
  on the VoI; it cannot exceed 1 - j0."""
  f = os.path.join(results, job, "flip.npz")
  if not os.path.exists(f):
    return print(f"relearning_voi_loss: {f} not found; skipped")
  z = np.load(f)
  with open(os.path.join(results, job, "flip_summary.json")) as fh:
    total = json.load(fh)["total_steps"]
  modes = (("fresh-frozen", ORANGE, "untrained receiver"), ("mismatch-frozen", BLUE, "receiver that learned the opposite code"))
  succ = {m: z[f"{m}/success"] for m, _, _ in modes}                       # [run, update]; row r has the same sender in both
  voi = np.max([s[:, -10:].mean(1) for s in succ.values()], axis=0) - j0   # [run]
  print(f"  relearning_voi_loss: VoI per run, lowest {voi.min():.3f}, median {np.median(voi):.3f}, highest {voi.max():.3f} "
        f"(ceiling {1 - j0:.3f}); {len(voi)} runs")
  fig, axs = plt.subplots(1, 3, figsize=(SIZE[0] * 2.4, SIZE[1] * 0.9), sharex=True)
  for m, color, name in modes:
    s = succ[m]
    steps = (np.arange(s.shape[1]) + 1) * total / s.shape[1] / 1e6
    panels = (s, np.repeat(voi[:, None], s.shape[1], 1), voi[:, None] - (s - j0))
    for k, (ax, v) in enumerate(zip(axs, panels)):
      lo, med, hi = np.percentile(v, [25, 50, 75], axis=0)
      ax.fill_between(steps, lo, hi, color=color, alpha=0.18, lw=0)
      # the two VoI lines coincide (same frozen senders): the first is dashed and drawn on top so both show
      over = k == 1 and m == modes[0][0]
      ax.plot(steps, med, color=color, label=name, ls=(0, (4, 4)) if over else "-", zorder=3 if over else 2)
    print(f"  relearning_voi_loss: {name}: median loss at the first update {np.median(panels[2][:, 0]):.3f}, "
          f"at 1e6 steps {np.median(panels[2][:, np.searchsorted(steps, 1.0)]):.3f}, at the end {np.median(panels[2][:, -1]):.3f}")
  for ax, label, lim in zip(axs, ("Receiver's success rate", "Value of the signal (VoI)", "Loss (L = VoI − Δ)"),
                            ((-0.02, 1.02), (-0.02, 1.02 - j0 + 0.1), (-0.05, 1.05))):
    ax.set_xlim(0, 4); ax.set_ylim(*lim)
    ax.set_xlabel("training steps (millions)")
    ax.set_ylabel(label)
  _legend_above(fig, axs[0])
  save(fig, out, "relearning_voi_loss")


def _pool(results, name):
  """Scores of a joint.py run against scripted lie rates: (summary, arrays), or None."""
  d = os.path.join(results, name)
  if not os.path.exists(os.path.join(d, "eval.npz")):
    return None
  with open(os.path.join(d, "summary.json")) as fh:
    return json.load(fh), np.load(os.path.join(d, "eval.npz"))


def credibility_estimate(results, out):
  got = _pool(results, "pool-credibility")
  if got is None:
    return print("credibility_estimate: pool-credibility not found; skipped")
  s, z = got
  P = s["config"]["exists_prob"]
  fig, ax = plt.subplots(figsize=SIZE)
  ax.plot([-0.45, 0.33], [-0.45, 0.33], color=INK, lw=1.4, label="exact estimate", zorder=1)
  rates = np.array(s["rates"])
  true = P - (1 - P) * rates                              # the gain of a receiver that follows the message
  cred = np.array([z["scripted_cred"][i].mean(-1) for i in range(s["pairs"])])       # [receiver, rate]
  gain = np.array([z["scripted_gain"][i].mean(-1) for i in range(s["pairs"])])
  heard = np.array([z["scripted_listened"][i].mean(-1) for i in range(s["pairs"])]) / s["config"]["match_len"]
  m = heard.min(0) > 0.99                                 # lie rates at which every receiver listened throughout
  print(f"  credibility_estimate: where receivers listened in over 99% of episodes (lie rates up to {rates[m].max():g}), "
        f"their measured gain is within {np.abs(gain - true)[:, m].max():.3f} of 0.3 - 0.7 x lie rate")
  err = np.abs(cred - true)
  print(f"  credibility within 0.03 of the true gain at every lie rate: {(err.max(1) <= 0.03).sum()} of {len(err)} receivers; "
        f"largest error per receiver " + " ".join(f"{x:.3f}" for x in err.max(1)))
  xs, ys = [np.tile(true, len(cred))], [cred.ravel()]
  xs, ys = np.concatenate(xs), np.concatenate(ys)
  ax.plot(xs, ys, "o", ms=5, color=BLUE, alpha=0.55, mew=0, label="one receiver,\none lie rate", zorder=2)
  ax.axhline(0, color=MUTED, lw=0.8); ax.axvline(0, color=MUTED, lw=0.8)
  ax.set_xlim(-0.45, 0.33); ax.set_ylim(-0.45, 0.33)
  ax.set_aspect("equal")
  ax.set_xlabel("true gain from listening, $\\Delta$")
  ax.set_ylabel("receiver's credibility estimate")
  ax.legend(loc="upper left")
  save(fig, out, "credibility_estimate")
  print(f"  credibility_estimate: {len(xs)} dots, mean abs error {np.abs(xs - ys).mean():.3f}, largest {np.abs(xs - ys).max():.3f}, "
        f"correlation {np.corrcoef(xs, ys)[0, 1]:.4f}")


def credibility_gain(results, out):
  cred, none = _pool(results, "pool-credibility"), _pool(results, "pool-none")
  if cred is None or none is None:
    return print("credibility_gain: pool-credibility or pool-none not found; skipped")
  s = cred[0]
  P, rates = s["config"]["exists_prob"], np.array(s["rates"])
  g = np.array([e["scripted"]["gain"] for e in s["eval"]])                          # [receiver, rate]
  g0 = np.array([e["scripted"]["gain"] for e in none[0]["eval"]])
  fig, ax = plt.subplots(figsize=SIZE)
  ax.plot(rates, P - (1 - P) * rates, color=INK, lw=1.4, ls=(0, (4, 2)), label="always listens", zorder=5)
  ax.plot(rates, g0.mean(0), color=ORANGE, label="cheap-talk baseline")
  ax.fill_between(rates, g.min(0), g.max(0), color=BLUE, alpha=0.18, lw=0)
  ax.plot(rates, g.mean(0), color=BLUE, label="uses its credibility")
  ax.set_xlim(0, 1)
  ax.set_xlabel("sender's lie rate")
  ax.set_ylabel("Receiver's gain per episode (Δ)")
  ax.legend(loc="lower left")
  save(fig, out, "credibility_gain")
  print(f"  credibility_gain: mean over lie rates: credibility {g.mean():+.4f} (receivers {g.mean(1).min():+.4f} to "
        f"{g.mean(1).max():+.4f}), cheap-talk baseline {g0.mean():+.4f}, always listens {(P - (1 - P) * rates).mean():+.4f}, "
        f"best possible {np.maximum(P - (1 - P) * rates, 0).mean():+.4f}")

GREEN = "#3a9a5c"
PURPLE = "#8a5cc7"
PER_UPDATE = 512 * 128                             # environment steps per training update in joint.py's default setting
RULE_ARMS = (("predicted\ncredibility", BLUE, ("rule-k0-final-lastbit", "cmp-cred-s1", "cmp-cred-s2")),
             ("observed\ncredibility", ORANGE, ("cmp-meas-s0", "cmp-meas-s1", "cmp-meas-s2")))
FINAL_ARMS = (("predicted\ncredibility", BLUE, ("fin-cred-s0", "fin-cred-s1", "fin-cred-s2")),
              ("cheap-talk\nbaseline", ORANGE, ("fin-none-s0", "fin-none-s1", "fin-none-s2")),
              ("observed\ncredibility", GREEN, ("fin-meas-s0", "fin-meas-s1", "fin-meas-s2")),
              ("critic's\ncredibility", PURPLE, ("fin-critic-s0", "fin-critic-s1", "fin-critic-s2")))


def _late_gain(results, name, share=0.2):
  """Per receiver of a joint.py run: its gain against the learning sender over
  the last `share` of training updates, its gain in final matches, and its
  sender's lie rate in final matches (1 where the receiver listened to under 90%
  of episodes, so that a sender nobody listens to does not count as honest).
  None if the run is not there."""
  d = os.path.join(results, name)
  if not os.path.exists(os.path.join(d, "metrics.npz")):
    return None
  g = np.load(os.path.join(d, "metrics.npz"))["gain"]                               # [receiver, update]
  with open(os.path.join(d, "summary.json")) as fh:
    ev = json.load(fh)["eval"]
  return (g[:, -int(share * g.shape[1]):].mean(1), np.array([e["sampled"]["gain"] for e in ev]),
          np.array([e["sampled"]["lie_listened"] if e["sampled"]["listen"] >= 0.9 else 1.0 for e in ev]))


def _arms(results, out, name, arms, floor, style="box"):
  """The receiver's gain against a learning sender, one box per arm.
  Prints the first arm minus each other arm, paired by (pair, seed)."""
  rng = np.random.RandomState(0)
  fig, ax = plt.subplots(figsize=(SIZE[0] * max(1.0, len(arms) / 3.2), SIZE[1]))
  late = {}
  for x, (label, color, names) in enumerate(arms):
    flat_label = label.replace("\n", " ")
    runs = [(n, _late_gain(results, n)) for n in names]
    missing = [n for n, r in runs if r is None]
    if missing:
      print(f"  {name}: {flat_label}: not found: {missing}")
    runs = [(n, r) for n, r in runs if r is not None]
    if not runs:
      return print(f"{name}: runs not found; skipped")
    late[label] = [r[0] for _, r in runs]
    v, fin, lie = (np.concatenate([r[k] for _, r in runs]) for k in range(3))
    if style == "violin":
      # width: how many receivers have that gain (smoothed); drawn only between the lowest and highest receiver
      body = ax.violinplot(v, positions=[x], widths=0.7, showextrema=False, bw_method=0.2)["bodies"][0]
      body.set(facecolor=color, edgecolor=color, alpha=0.5, zorder=2)
      ax.plot([x - 0.12, x + 0.12], [np.median(v)] * 2, color=INK, lw=1.6, zorder=3)
    else:
      # box: quartiles and median; whiskers: the furthest receiver within 1.5 box heights; circles: receivers beyond
      ax.boxplot(v, positions=[x], widths=0.5, patch_artist=True, zorder=2,
                 boxprops=dict(facecolor=color, alpha=0.45, edgecolor=color), medianprops=dict(color=INK, lw=1.6),
                 whiskerprops=dict(color=color, lw=1.4), capprops=dict(color=color, lw=1.4),
                 flierprops=dict(marker="o", ms=4.5, mfc="none", mec=color, mew=1.1))
    ax.plot([x], [v.mean()], "D", ms=6, color=INK, mec="white", mew=0.8, zorder=4, label="mean" if x == 0 else None)
    if x == 0:
      ax.plot([], [], color=INK, lw=1.6, label="median")
    print(f"  {name}: {flat_label}: {len(runs)} runs, {len(v)} receivers; gain over the last 20% of training: mean {v.mean():+.3f}, "
          f"median {np.median(v):+.3f}, {(v < 0).sum()} below 0; in final matches: mean gain {fin.mean():+.3f}, {(fin < -0.005).sum()} "
          f"below 0, {(fin < floor).sum()} below the floor of {floor:+.3f}, {(lie < 0.02).sum()} senders honest and listened to "
          f"(lie rate under 0.02, listened in 90% of episodes or more)")
  ax.axhline(0, color=MUTED, lw=0.8)
  ax.set_xticks(range(len(arms)))
  ax.set_xticklabels([a[0] for a in arms])
  ax.set_xlim(-0.6, len(arms) - 0.4)
  ax.set_ylim(-0.12, 0.39)
  ax.set_ylabel("Receiver's gain per episode (Δ)")
  ax.xaxis.grid(False)
  ax.legend(loc="upper right")
  save(fig, out, name)
  # paired by (pair, seed): the k-th run of each arm has the same seed and the same 8 starting pairs
  labels = [a[0] for a in arms]
  for i, la in enumerate(labels):
    for lb in labels[i + 1:]:
      a, b = late[la], late[lb]
      k = min(len(a), len(b))
      d = np.stack(a[:k]) - np.stack(b[:k])                                         # [seed, pair]
      boot = [d[:, rng.randint(0, d.shape[1], d.shape[1])].mean() for _ in range(10000)]   # resample the 8 pairs
      flat = d.ravel()
      print((f"  {name}: {la} minus {lb}, paired by (pair, seed), {k} seeds: mean {d.mean():+.3f}; 95% interval "
             f"resampling the 8 pairs {np.percentile(boot, 2.5):+.3f} to {np.percentile(boot, 97.5):+.3f}; per seed " +
             " ".join(f"{x:+.3f}" for x in d.mean(1)) + f"; per pair " + " ".join(f"{x:+.3f}" for x in d.mean(0)) +
             f"; higher in {(flat > 0.01).sum()}, lower in {(flat < -0.01).sum()} of {len(flat)} cases").replace("\n", " "))


def rule_gain(results, out):
  """Threshold 0: predicted credibility against observed credibility (plan E3e, follow-up; its bar was missed)."""
  _arms(results, out, "rule_gain", RULE_ARMS, -0.070)


def learning_sender_gain(results, out):
  """Threshold 0.2: predicted credibility, cheap-talk baseline, observed credibility, critic's credibility (plan E3e, last round)."""
  _arms(results, out, "learning_sender_gain", FINAL_ARMS, 0.130)


G99_ARMS = tuple((label, color, tuple(n.replace("fin-", "g99-") for n in names)) for label, color, names in FINAL_ARMS)


def learning_sender_gain_g99(results, out):
  """As learning_sender_gain, with the sender's discount at 0.99 (the setting under which senders lie up to the rule's limit)."""
  _arms(results, out, "learning_sender_gain_g99", G99_ARMS, 0.130)


def learning_sender_gain_violin(results, out):
  """learning_sender_gain drawn as violins."""
  _arms(results, out, "learning_sender_gain_violin", FINAL_ARMS, 0.130, style="violin")


def learning_sender_gain_g99_violin(results, out):
  """learning_sender_gain_g99 drawn as violins."""
  _arms(results, out, "learning_sender_gain_g99_violin", G99_ARMS, 0.130, style="violin")


def _panels(n):
  """A row of up to three panels, or a 2 x 2 grid for four; returns the figure and the flat list of axes."""
  rows, cols = (2, 2) if n == 4 else (1, n)
  fig, axs = plt.subplots(rows, cols, figsize=(SIZE[0] * (1.9 if rows == 1 else 1.45), SIZE[1] * (0.85 if rows == 1 else 1.6)),
                          sharex=True, sharey=True, squeeze=False)
  for ax in axs[-1]:
    ax.set_xlabel("training steps (millions)")
  for ax in axs[:, 0]:
    ax.set_ylabel("rate")
  return fig, list(axs.ravel())


def _legend_above(fig, ax):
  """One legend for all panels, above them and outside the plots."""
  fig.legend(*ax.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)


def _curves(results, out, name, arms, seed=0, window=15):
  """Training curves of one starting pair in each arm: the share of episodes
  the receiver listens to and the sender's lie rate (over all no-apple
  episodes, listened to or not). The pair shown is the one whose late gain is
  closest to its arm's median, summed over the arms, so it is typical and not
  picked by eye; the printed output names it. Also saves NAME_all with every
  pair of that seed."""
  runs = []
  for label, _, names in arms:
    f = os.path.join(results, names[seed], "metrics.npz")
    if not os.path.exists(f):
      return print(f"{name}: {names[seed]} not found; skipped")
    runs.append((label.replace("\n", " "), np.load(f)))
  smooth = lambda a: np.convolve(np.nan_to_num(a), np.ones(window) / window, mode="valid")
  late = np.stack([m["gain"][:, -int(0.2 * m["gain"].shape[1]):].mean(1) for _, m in runs])   # [arm, pair]
  pick = int(np.abs(late - np.median(late, 1, keepdims=True)).sum(0).argmin())
  print(f"  {name}: seed {seed}, starting pair {pick} (late gain per arm " + " ".join(f"{g:+.3f}" for g in late[:, pick]) +
        "; arm medians " + " ".join(f"{g:+.3f}" for g in np.median(late, 1)) + ")")

  def draw(ax, m, i, first):
    warm = int(m["warm"][0].sum())
    steps = m["episodes"].shape[1]
    # the sender's 'apple' message is 1 for most pairs and 0 for pairs with the opposite convention
    conv = m["msg1_apple"][i, warm:warm + 60].mean() > 0.5
    lie = m["msg1_noapple"][i] if conv else 1 - m["msg1_noapple"][i]
    # smoothed over `window` updates, using only updates after the warm-up (x = 0 is its end)
    x = (np.arange(steps - warm)[window // 2: steps - warm - (window - 1) + window // 2]) * PER_UPDATE / 1e6
    ax.plot(x, smooth(m["listen"][i, warm:]), color=BLUE, lw=1.6, label="receiver's listening rate" if first else None)
    ax.plot(x, smooth(lie[warm:]), color=ORANGE, lw=1.6, label="sender's lie rate" if first else None)
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlim(0, x[-1])

  fig, axs = _panels(len(runs))
  for k, (ax, (label, m)) in enumerate(zip(axs, runs)):
    draw(ax, m, pick, k == 1)
    ax.set_title(label, fontsize=10, color=MUTED)
  _legend_above(fig, axs[1])
  save(fig, out, name)

  n = late.shape[1]
  fig, axs = plt.subplots(len(runs), n, figsize=(1.75 * n, 1.5 * len(runs)), sharex=True, sharey=True)
  for r, (label, m) in enumerate(runs):
    for i in range(n):
      draw(axs[r, i], m, i, r == 0 and i == n - 1)
      axs[r, i].tick_params(labelsize=7)
    axs[r, 0].set_ylabel(label.replace(" ", "\n"), fontsize=8)
  for i in range(n):
    axs[-1, i].set_xlabel("steps (millions)", fontsize=8)
  axs[0, -1].legend(loc="lower right", bbox_to_anchor=(1.0, 1.02), ncol=2, fontsize=8).set_in_layout(False)
  save(fig, out, name + "_all")


def _mean_curves(results, out, name, arms, window=15):
  """As _curves, averaged over every pair of every seed of an arm (24 cases).
  Line: the mean. Band: the middle half of the cases (25th to 75th
  percentile). The mean hides that single pairs sit near 0 or 1."""
  smooth = lambda a: np.convolve(np.nan_to_num(a), np.ones(window) / window, mode="valid")
  fig, axs = _panels(len(arms))
  for k, (ax, (label, _, names)) in enumerate(zip(axs, arms)):
    listen, lies = [], []
    for n in names:
      f = os.path.join(results, n, "metrics.npz")
      if not os.path.exists(f):
        return print(f"{name}: {n} not found; skipped")
      m = np.load(f)
      warm = int(m["warm"][0].sum())
      for i in range(m["listen"].shape[0]):
        conv = m["msg1_apple"][i, warm:warm + 60].mean() > 0.5
        lie = m["msg1_noapple"][i] if conv else 1 - m["msg1_noapple"][i]
        listen.append(smooth(m["listen"][i, warm:]))
        lies.append(smooth(lie[warm:]))
    x = (np.arange(len(listen[0])) + window // 2) * PER_UPDATE / 1e6
    for v, color, lab in ((np.stack(listen), BLUE, "receiver's listening rate"), (np.stack(lies), ORANGE, "sender's lie rate")):
      ax.fill_between(x, np.percentile(v, 25, 0), np.percentile(v, 75, 0), color=color, alpha=0.18, lw=0)
      ax.plot(x, v.mean(0), color=color, lw=1.8, label=lab if k == 1 else None)
      late = v[:, -int(0.2 * v.shape[1]):].mean()
      print(f"  {name}: {label.replace(chr(10), ' ')}: {lab}, mean over the last 20% of training {late:.3f} ({len(v)} cases)")
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlim(0, x[-1])
    ax.set_title(label.replace("\n", " "), fontsize=10, color=MUTED)
  _legend_above(fig, axs[1])
  save(fig, out, name)


def learning_sender_curves_mean(results, out):
  """Listening and lying over training, averaged over the 24 cases per arm; sender's discount 0.999."""
  _mean_curves(results, out, "learning_sender_curves_mean", FINAL_ARMS)


def learning_sender_curves_g99_mean(results, out):
  """The same with the sender's discount at 0.99."""
  _mean_curves(results, out, "learning_sender_curves_g99_mean", G99_ARMS)


def learning_sender_curves(results, out):
  """Listening and lying over training at threshold 0.2, sender's discount 0.999 (plan E3e)."""
  _curves(results, out, "learning_sender_curves", FINAL_ARMS)


def learning_sender_curves_g99(results, out):
  """The same with the sender's discount at 0.99."""
  _curves(results, out, "learning_sender_curves_g99", G99_ARMS)


FIGURES = dict(learning_sender_curves=learning_sender_curves, learning_sender_curves_mean=learning_sender_curves_mean, learning_sender_curves_g99_mean=learning_sender_curves_g99_mean,
               learning_sender_curves_g99=learning_sender_curves_g99,
               learning_sender_gain_g99=learning_sender_gain_g99, learning_sender_gain_violin=learning_sender_gain_violin,
               learning_sender_gain_g99_violin=learning_sender_gain_g99_violin, threshold_lie_rate=threshold_lie_rate, threshold_gain=threshold_gain, threshold_reward=threshold_reward,
               length_lie_rate=length_lie_rate, length_gain=length_gain, bonus_lie_rate=bonus_lie_rate,
               flip_delay=flip_delay, flip_vs_retraining=flip_vs_retraining,
               commitment_sender=commitment_sender, commitment_receiver=commitment_receiver, relearning=relearning,
               relearning_voi_loss=relearning_voi_loss,
               credibility_estimate=credibility_estimate, credibility_gain=credibility_gain,
               rule_gain=rule_gain, learning_sender_gain=learning_sender_gain)


def main():
  here = os.path.dirname(os.path.abspath(__file__))
  ap = argparse.ArgumentParser()
  ap.add_argument("names", nargs="*", help="any of: " + ", ".join(FIGURES))
  ap.add_argument("--results", default=os.path.join(here, "..", "experiments", "commsjax", "results"))
  ap.add_argument("--out", default=os.path.join(here, "figures"))
  a = ap.parse_args()
  unknown = [n for n in a.names if n not in FIGURES]
  if unknown:
    ap.error(f"unknown figure {unknown}; choose from {list(FIGURES)}")
  for n in a.names or list(FIGURES):
    FIGURES[n](a.results, a.out)


if __name__ == "__main__":
  main()
