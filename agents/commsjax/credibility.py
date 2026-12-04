"""Numerical checks of the credibility results in the repeated binary game.

  python -m commsjax.credibility coverage  --out DIR    # T1
  python -m commsjax.credibility strategic --out DIR    # T4
  python -m commsjax.credibility flip      --out DIR    # T3

The receiver keeps a running estimate of its gain from listening (Delta: its
success rate while listening minus what it would get by ignoring the sender)
and stops listening when the estimate is clearly too low. T1, T3 and T4 are
the names agents/docs/theory.md gives these checks:
  T1 coverage   how often the estimate's margin of error misses the true
                gain, and how fast a harmful sender is dropped (result P5)
  T4 strategic  how much a sender that knows the rule can lie before it is
                dropped, and what that pays it (result T6)
  T3 flip       how fast the rule notices a sender whose signal turns
                harmful partway through (result P7)

numpy only; no gridworld and no neural networks. Each command prints a table
and writes <command>.json (and a figure for `strategic`) to DIR.

The game, one round:
  * the state is theta = 1 (apple) with probability p < 1/2, else 0;
  * the sender sees theta and recommends U (upper pad) or D. A scheme (x, y)
    recommends U with probability x when theta = 1 and y when theta = 0;
  * a receiver that RELIES plays the recommendation; one that IGNORES plays D,
    the best action without a message;
  * the receiver earns 1 for the correct pad (U iff theta = 1). The sender
    earns the same plus a bonus b whenever the receiver plays U.

J0 = 1 - p is the receiver's return when it ignores. Delta = J - J0 is the
reliance gain. A scheme (1, y) has Delta = p - (1 - p) y.

Credibility after n relied rounds is the pair (estimate, radius):
  estimate = mean payoff of the relied rounds - J0
  radius   = sqrt(log(pi^2 n^2 / (3 delta)) / (2 n))
With probability >= 1 - delta the true Delta is within the radius of the
estimate at every n at once (Hoeffding plus a union bound over n).

The receiver's rule with threshold kappa: rely until estimate + radius < kappa,
then ignore forever. kappa = 0 is the rule of Proposition 5.

What each command tests:
  coverage   Fixed senders. Does the radius cover at every n? How often does a
             radius that is valid only at one fixed n fail when it is checked
             at every n? Are harmful senders dropped within the bound N?
  strategic  A sender with b > 1 that knows the rule. Theory: its best
             long-run payoff is V(kappa) = 1 - p + 2pb - (b - 1) kappa, reached
             by y*(kappa) = (p - kappa) / (1 - p), and the receiver's Delta
             settles at kappa. Over a finite horizon T the rule tolerates
             estimates down to kappa - radius(T), so the benchmark there is
             V(kappa) + (b - 1) radius(T).
  flip       The sender turns harmful at round tau. The all-history estimate
             needs a number of rounds proportional to tau to notice; a sliding
             window of fixed length W does not.
"""
import argparse
import json
import os

import numpy as np


def radius(n, delta):
  """Anytime-valid confidence radius after n relied rounds (n >= 1)."""
  n = np.asarray(n, dtype=np.float64)
  return np.sqrt(np.log(np.pi ** 2 * n ** 2 / (3 * delta)) / (2 * n))


def fixed_n_radius(n, delta):
  """Hoeffding radius that is valid at one sample size chosen in advance."""
  return np.sqrt(np.log(2 / delta) / (2 * np.asarray(n, dtype=np.float64)))


def first_true(mask):
  """Per row: 1-based index of the first True, or 0 if the row has none."""
  hit = mask.any(1)
  return np.where(hit, mask.argmax(1) + 1, 0)


def stop_bound(gap, delta):
  """Closed-form bound N of Proposition 5 for a sender with Delta = -gap."""
  return 16 / gap ** 2 * np.log(8 / gap ** 2) + 4 / gap ** 2 * np.log(np.pi ** 2 / (3 * delta)) + 1


def exact_stop_bound(gap, delta, n_max=10 ** 7):
  """Smallest n with 2 radius(n) < gap: the bound before it is simplified."""
  n = np.arange(1, n_max + 1)
  ok = 2 * radius(n, delta) < gap
  return int(ok.argmax() + 1) if ok.any() else None


def _q(v, qs=(50, 95, 100)):
  """Percentiles of the positive entries of v (0 marks 'never')."""
  v = v[v > 0]
  return [float(np.percentile(v, q)) for q in qs] if len(v) else [None] * len(qs)


# ---------------------------------------------------------------- T1 --------

def coverage(a):
  """Fixed senders: coverage of the radius and time to drop a harmful sender."""
  rng = np.random.default_rng(a.seed)
  J0 = 0.5                                   # p = 1/2, so Delta ranges over [-0.5, 0.5]
  n = np.arange(1, a.rounds + 1)
  w, wf = radius(n, a.delta), fixed_n_radius(n, a.delta)
  deltas = [-0.5, -0.4, -0.3, -0.2, -0.1, -0.05, 0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5]
  rows = []
  print(f"T1: {a.runs} runs x {a.rounds} rounds per Delta, delta = {a.delta}")
  print(f"{'Delta':>6s} {'miss':>6s} {'miss(fixed-n)':>13s} {'dropped':>8s} {'drop(fixed-n)':>13s} "
        f"{'stop 50/95/max':>20s} {'exact N':>8s} {'N':>8s} {'certified':>9s}")
  for d in deltas:
    miss = miss_f = 0
    stop, stop_f, cert = [], [], []
    for _ in range(0, a.runs, a.chunk):
      # A fixed sender gives i.i.d. payoffs in {0, 1} with mean J0 + Delta.
      x = rng.random((a.chunk, a.rounds)) < J0 + d
      est = np.cumsum(x, 1) / n - J0
      err = np.abs(est - d)
      miss += int((err > w).any(1).sum())           # anytime radius fails at some n
      miss_f += int((err > wf).any(1).sum())        # fixed-n radius fails at some n
      stop.append(first_true(est + w < 0))          # the rule drops the sender
      stop_f.append(first_true(est + wf < 0))       # same rule with the fixed-n radius
      cert.append(first_true(est - w > 0))          # sender certified helpful
    stop, stop_f, cert = map(np.concatenate, (stop, stop_f, cert))
    row = dict(Delta=d, miss=miss / a.runs, miss_fixed_n=miss_f / a.runs,
               dropped=float((stop > 0).mean()), dropped_fixed_n=float((stop_f > 0).mean()),
               stop_q50_q95_max=_q(stop), certified=float((cert > 0).mean()),
               certify_q50_q95_max=_q(cert),
               exact_N=exact_stop_bound(-d, a.delta) if d < 0 else None,
               N=float(stop_bound(-d, a.delta)) if d < 0 else None)
    rows.append(row)
    sq = "/".join("-" if v is None else f"{v:.0f}" for v in row["stop_q50_q95_max"])
    print(f"{d:+6.2f} {row['miss']:6.4f} {row['miss_fixed_n']:13.4f} {row['dropped']:8.4f} "
          f"{row['dropped_fixed_n']:13.4f} {sq:>20s} "
          f"{row['exact_N'] or '-':>8} {'-' if row['N'] is None else format(row['N'], '.0f'):>8} "
          f"{row['certified']:9.4f}", flush=True)
  return dict(delta=a.delta, runs=a.runs, rounds=a.rounds, J0=J0, rows=rows)


# ---------------------------------------------------------------- T4 --------

def _play_stationary(rng, p, b, y, T, runs, kappas, delta):
  """Scheme (1, y) for T rounds against the threshold rule, for each kappa.

  Returns per kappa: sender's mean payoff per round, receiver's mean Delta
  per round (over all T rounds, relied or not) and the share of runs dropped.
  The same random draws serve every kappa.
  """
  n = np.arange(1, T + 1)
  w = radius(n, delta)
  theta = rng.random((runs, T)) < p
  rec_u = theta | (rng.random((runs, T)) < y)        # recommend U: always if theta = 1
  x = rec_u == theta                                 # receiver's payoff when it relies
  cx = np.cumsum(x, 1)
  cs = cx + b * np.cumsum(rec_u, 1)                  # sender's cumulative payoff when relied on
  c0 = np.cumsum(~theta, 1)                          # both players' payoff once ignored (D is played)
  est = cx / n - (1 - p)
  out = []
  rows = np.arange(runs)
  for k in kappas:
    stop = first_true(est + w < k)                   # 0 = never dropped
    last = np.where(stop > 0, stop, T) - 1           # index of the last relied round
    after = c0[:, -1] - c0[rows, last]               # payoff from the ignored rounds
    out.append(dict(sender=float(((cs[rows, last] + after) / T).mean()),
                    receiver_Delta=float(((cx[rows, last] + after) / T).mean() - (1 - p)),
                    dropped=float((stop > 0).mean())))
  return out


def _play_adaptive(rng, p, b, kappa, eps, T, runs, delta):
  """The sender from the achievability proof.

  It is honest whenever the receiver's estimate is below kappa, and otherwise
  plays the scheme with Delta = kappa + eps. The estimate then never falls
  more than 1/n below kappa, so the receiver never drops it.
  """
  y = (p - kappa - eps) / (1 - p)
  sx = np.zeros(runs); ss = np.zeros(runs); honest_rounds = np.zeros(runs)
  margin = np.full(runs, np.inf)                     # smallest value of estimate + radius - kappa
  for t in range(1, T + 1):
    honest = (sx / max(t - 1, 1) - (1 - p) < kappa) if t > 1 else np.ones(runs, bool)
    theta = rng.random(runs) < p
    rec_u = np.where(honest, theta, theta | (rng.random(runs) < y))
    sx += rec_u == theta
    ss += (rec_u == theta) + b * rec_u
    honest_rounds += honest
    margin = np.minimum(margin, sx / t - (1 - p) + radius(t, delta) - kappa)
  return dict(sender=float((ss / T).mean()), receiver_Delta=float((sx / T).mean() - (1 - p)),
              honest_share=float((honest_rounds / T).mean()), never_dropped=bool((margin >= 0).all()),
              smallest_margin=float(margin.min()))


def _learn_sender(rng, p, b, kappa, T, delta, sigma_end, iters=400, batch=64, sigma0=0.3, lr=0.5):
  """A sender that learns y by trial and error (REINFORCE on logit y).

  Each trial is T rounds against a new receiver with the threshold rule; the
  trial's reward is the sender's mean payoff. Starts near honesty (y = 0.05).
  Exploration noise on logit y shrinks geometrically from sigma0 to
  sigma_end. Being dropped costs far more than a slightly smaller y, so a
  sender that keeps exploring (sigma_end = sigma0) should settle below y*.
  Returns the mean of y over the last 50 iterations.
  """
  mu = np.log(0.05 / 0.95)
  ys = []
  for it in range(iters):
    sigma = sigma0 * (sigma_end / sigma0) ** (it / (iters - 1))
    z = mu + sigma * rng.standard_normal(batch)
    yb = 1 / (1 + np.exp(-z))
    r = np.array([_play_stationary(rng, p, b, yi, T, 1, [kappa], delta)[0]["sender"] for yi in yb])
    adv = (r - r.mean()) / (r.std() + 1e-8)
    mu += lr * float((adv * (z - mu)).mean())
    ys.append(1 / (1 + np.exp(-mu)))
  return float(np.mean(ys[-50:]))


def strategic(a):
  """A sender with b > 1 against the threshold rule."""
  rng = np.random.default_rng(a.seed)
  p, b, kappas = a.p, a.b, [0.0, 0.1, 0.2]
  V = lambda k: 1 - p + 2 * p * b - (b - 1) * k          # long-run value (Theorem 6)
  ystar = lambda k: (p - k) / (1 - p)
  ys = sorted(set(np.round(np.arange(0, 1.0001, 0.025), 4)) | {round(ystar(k), 4) for k in kappas})
  horizons = [(2000, a.runs), (20000, a.runs // 2), (200000, a.runs // 20)]
  res = dict(p=p, b=b, delta=a.delta, kappas=kappas, y_grid=ys, stationary={}, adaptive=[], learned=[],
             V={str(k): V(k) for k in kappas}, y_star={str(k): ystar(k) for k in kappas},
             ignored_payoff=1 - p)

  print(f"T4: p = {p}, b = {b}, delta = {a.delta}. Sender's payoff if ignored: {1 - p:.3f}")
  print("\n(a) stationary schemes (1, y): the best y on the grid for each horizon T")
  print(f"{'kappa':>5s} {'T':>7s} {'best y':>7s} {'y*':>6s} {'payoff':>7s} {'V':>6s} {'V+(b-1)w_T':>10s} "
        f"{'recv Delta':>10s} {'dropped':>7s} | at y*: {'payoff':>7s} {'recv Delta':>10s} {'dropped':>7s}")
  for T, runs in horizons:
    chunk = max(1, min(runs, int(1e7 // T)))
    acc = {y: [] for y in ys}
    for y in ys:
      parts = [_play_stationary(rng, p, b, y, T, chunk, kappas, a.delta) for _ in range(runs // chunk)]
      acc[y] = [{f: float(np.mean([q[i][f] for q in parts])) for f in parts[0][i]}
                for i in range(len(kappas))]
    res["stationary"][str(T)] = {str(y): acc[y] for y in ys}
    for i, k in enumerate(kappas):
      best = max(ys, key=lambda y: acc[y][i]["sender"])
      bb, at = acc[best][i], acc[round(ystar(k), 4)][i]
      wT = float(radius(T, a.delta))
      print(f"{k:5.2f} {T:7d} {best:7.3f} {ystar(k):6.3f} {bb['sender']:7.3f} {V(k):6.3f} "
            f"{V(k) + (b - 1) * wT:10.3f} {bb['receiver_Delta']:+10.3f} {bb['dropped']:7.3f} | "
            f"       {at['sender']:7.3f} {at['receiver_Delta']:+10.3f} {at['dropped']:7.3f}", flush=True)

  print("\n(b) the adaptive sender from the proof, T = 20000")
  print(f"{'kappa':>5s} {'eps':>5s} {'payoff':>7s} {'V-(b-1)eps':>10s} {'recv Delta':>10s} "
        f"{'honest share':>12s} {'never dropped':>13s}")
  for k in kappas:
    for eps in (0.05, 0.02, 0.01):
      r = _play_adaptive(rng, p, b, k, eps, 20000, a.runs // 2, a.delta)
      res["adaptive"].append(dict(kappa=k, eps=eps, target=V(k) - (b - 1) * eps, **r))
      print(f"{k:5.2f} {eps:5.2f} {r['sender']:7.3f} {V(k) - (b - 1) * eps:10.3f} "
            f"{r['receiver_Delta']:+10.3f} {r['honest_share']:12.4f} {str(r['never_dropped']):>13s}",
            flush=True)

  print("\n(c) a sender that learns y by trial and error, T = 20000, 5 seeds")
  for sigma_end, label in ((0.3, "keeps exploring (noise 0.3)"), (0.03, "noise shrinks to 0.03")):
    for k in kappas:
      got = [_learn_sender(np.random.default_rng(a.seed + 100 + s), p, b, k, 20000, a.delta, sigma_end)
             for s in range(5)]
      res["learned"].append(dict(kappa=k, sigma_end=sigma_end, y=got, y_star=ystar(k)))
      print(f"{label}, kappa {k:.2f}: learned y = {np.round(got, 3).tolist()}; "
            f"y* = {ystar(k):.3f}; Delta at the mean learned y = {p - (1 - p) * np.mean(got):+.3f}",
            flush=True)

  _plot_strategic(res, os.path.join(a.out, "strategic.png"))
  return res


def _plot_strategic(res, path):
  """Sender's payoff against y for each horizon, one panel per kappa."""
  import matplotlib
  matplotlib.use("Agg")
  import matplotlib.pyplot as plt
  ks, ys = res["kappas"], res["y_grid"]
  fig, axes = plt.subplots(1, len(ks), figsize=(4.3 * len(ks), 3.6), sharey=True)
  for i, (ax, k) in enumerate(zip(axes, ks)):
    for T, col in zip(res["stationary"], ("tab:orange", "tab:green", "tab:blue")):
      ax.plot(ys, [res["stationary"][T][str(y)][i]["sender"] for y in ys], color=col, label=f"T = {T}")
    ax.axvline(res["y_star"][str(k)], color="black", ls="--", lw=1, label="y*(kappa)")
    ax.axhline(res["V"][str(k)], color="black", ls=":", lw=1, label="V(kappa)")
    ax.axhline(res["ignored_payoff"], color="gray", ls=":", lw=1, label="payoff if ignored")
    ax.set_title(f"threshold kappa = {k}"); ax.set_xlabel("y = P(recommend U | no apple)")
  axes[0].set_ylabel("sender's mean payoff per round"); axes[0].legend(fontsize=7)
  fig.tight_layout(); fig.savefig(path, dpi=150)


# ---------------------------------------------------------------- T3 --------

def flip(a):
  """The sender turns harmful at round tau: detection delay of two rules."""
  rng = np.random.default_rng(a.seed)
  p, T = a.p, a.rounds
  J0 = 1 - p
  d1 = p - (1 - p) * 0.1                     # before: scheme (1, 0.1), helpful
  d2 = p - (1 - p) * 1.0                     # after: always recommends U, harmful
  dmin = 0.2                                 # smallest harm the window rule is built to catch
  W = int(np.ceil(2 * np.log(T / a.delta) / dmin ** 2))
  r = np.sqrt(np.log(T / a.delta) / (2 * W))
  n = np.arange(1, T + 1)
  w = radius(n, a.delta)
  taus = [100, 300, 1000, 3000, 10000, T]    # tau = T means the sender never turns
  rows = []
  print(f"T3: p = {p}, Delta before = {d1:+.2f}, after = {d2:+.2f}, horizon T = {T}, "
        f"{a.runs} runs, delta = {a.delta}")
  print(f"window rule: W = {W}, radius {r:.3f} (built for harm >= {dmin})")
  print(f"{'tau':>6s} | all-history: {'delay 50/95':>13s} {'missed':>6s} {'early':>6s} "
        f"{'lower bound':>11s} | window: {'delay 50/95':>13s} {'missed':>6s} {'early':>6s} {'bound W':>7s}")
  for tau in taus:
    dl_a, dl_w = [], []
    for _ in range(0, a.runs, a.chunk):
      mean = np.where(n <= tau, J0 + d1, J0 + d2)
      x = rng.random((a.chunk, T)) < mean
      cx = np.cumsum(x, 1)
      s_all = first_true(cx / n - J0 + w < 0)
      win = (cx[:, W - 1:] - np.concatenate([np.zeros((a.chunk, 1)), cx[:, :-W]], 1)) / W
      s_win = first_true(win - J0 + r < 0)
      s_win = np.where(s_win > 0, s_win + W - 1, 0)   # back to round numbers
      dl_a.append(s_all); dl_w.append(s_win)
    row = dict(tau=tau)
    for name, s in (("all_history", np.concatenate(dl_a)), ("window", np.concatenate(dl_w))):
      early = (s > 0) & (s <= tau)                    # dropped before the sender turned
      late = s > tau
      d = (s - tau)[late]
      row[name] = dict(delay_q50=float(np.median(d)) if len(d) else None,
                       delay_q95=float(np.percentile(d, 95)) if len(d) else None,
                       missed=float((s == 0).mean()) if tau < T else None,
                       early=float(early.mean()))
    # With probability >= 1 - delta_tau the all-history rule needs at least this many rounds.
    row["all_history_lower_bound"] = float(tau * (d1 - radius(tau, a.delta)) / J0) if tau < T else None
    rows.append(row)
    f = lambda v, fmt=".0f": "-" if v is None else format(v, fmt)
    A, Wd = row["all_history"], row["window"]
    print(f"{tau:6d} |              {f(A['delay_q50']) + '/' + f(A['delay_q95']):>13s} "
          f"{f(A['missed'], '.3f'):>6s} {A['early']:6.3f} {f(row['all_history_lower_bound']):>11s} |"
          f"         {f(Wd['delay_q50']) + '/' + f(Wd['delay_q95']):>13s} "
          f"{f(Wd['missed'], '.3f'):>6s} {Wd['early']:6.3f} {W:7d}", flush=True)
  return dict(p=p, T=T, delta=a.delta, Delta_before=d1, Delta_after=d2, W=W, window_radius=float(r),
              min_harm=dmin, rows=rows)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("command", choices=("coverage", "strategic", "flip"))
  ap.add_argument("--out", required=True)
  ap.add_argument("--delta", type=float, default=0.05)
  ap.add_argument("--p", type=float, default=0.3)
  ap.add_argument("--b", type=float, default=2.0)
  ap.add_argument("--runs", type=int, default=None)
  ap.add_argument("--rounds", type=int, default=None)
  ap.add_argument("--chunk", type=int, default=250)
  ap.add_argument("--seed", type=int, default=0)
  a = ap.parse_args()
  defaults = dict(coverage=(10000, 20000), strategic=(2000, None), flip=(1000, 50000))
  a.runs = a.runs or defaults[a.command][0]
  a.rounds = a.rounds or defaults[a.command][1]
  os.makedirs(a.out, exist_ok=True)
  res = dict(coverage=coverage, strategic=strategic, flip=flip)[a.command](a)
  with open(os.path.join(a.out, f"{a.command}.json"), "w") as f:
    json.dump(res, f, indent=1)
  print("saved to", a.out, flush=True)


if __name__ == "__main__":
  main()
