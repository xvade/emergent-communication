"""Can a receiver learn when to stop listening to a sender that lies?

In match.py the receiver's stop-listening rule is written by hand and the
sender learns. Here it is the other way round: the senders do not learn, and
the receiver learns when to listen. The experiment is E3c in
agents/docs/experiment_plan.md.

Setup. A match is a series of about `--match-len` episodes between one sender
and one receiver. The sender is the honest sender of a trained pair, made to
lie in a fixed share of the no-apple episodes (it is shown an apple for the
whole episode). That share, the lie rate, is drawn uniformly between 0 and 1
at the start of every match and the receiver is not told it.

What learns. Before each episode the receiver chooses to listen or to ignore.
Only this choice is learned, by a small network trained with PPO. The
receiver's movement is still the frozen network of the honest pair: when it
listens it sees the sender's bit, and when it ignores it is shown the bit an
honest sender produces without an apple, so it picks the lower pad (exactly
as a dropped sender is treated in match.py).

What the choice network sees: only the record of the episodes it listened to
in this match, as four numbers:
  gain      success rate over those episodes minus J0 (0 before the first);
  margin    the rule's error margin for that many episodes, capped at 1;
  log_n     log(1 + episodes listened to), scaled;
  n         episodes listened to / (1.5 x match length).
The record does not change while the receiver ignores. A receiver that always
takes its most likely choice therefore never listens again once it ignores,
so "the episode at which it stopped" is well defined, as for the rule.

Reward: 1 for a correct pad, minus J0 = max(P, 1 - P), per episode. Ignoring
earns 0 on average. Listening to a sender with lie rate y earns
P - (1 - P) y on average, which is positive only for y < P / (1 - P) (3/7 at
P = 0.3). So the best a receiver can do here is a threshold of 0 on its gain:
this experiment cannot produce a positive threshold.

How training differs from match.py:
* One decision per episode, not per step. A decision's reward is the result
  of the episode it governed. Rewards are discounted by `--gamma` per
  episode (0.998: the receiver looks about 500 episodes ahead), and nothing
  is cut off at the end of a match.
* Match lengths are drawn between half and one and a half times
  `--match-len`, as in match.py.

After training, each receiver plays matches of exactly `--match-len` episodes
against lie rates 0, 0.05, ..., 1, always taking its most likely choice. The
same matches are played by three hand-written receivers: the rule of match.py
at threshold 0, one that always listens and one that never listens.

Also computed (numpy and scipy): the best possible stopping policy for a
match of exactly `--match-len` episodes when the lie rate is uniform on
[0, 1], by working backwards from the last episode over (episodes listened
to, successes). It gives the reference gain and the reference boundary.

"Boundary" everywhere below: for a number of episodes listened to, the
highest measured gain at which the receiver ignores. The rule at threshold 0
has the boundary -margin(n).

  python -m commsjax.trust --init RUN_DIR --out DIR [--total-steps 1e8]
  python -m commsjax.trust --test --init RUN_DIR       # checks, a few minutes
  python -m commsjax.trust --analyze DIR [DIR ...]     # tables again (numpy only)

RUN_DIR is a `ppo.py --separate --fixed-roles --exists-prob P` run without a
bonus. Each pair gives one sender and one movement network; one choice
network is trained per pair, in parallel.

Saved in DIR: metrics.npz (per update, including the boundary), eval.npz
(per match), summary.json, params.pkl (the choice networks).
"""
import argparse
import json
import os
import pickle
import time

import numpy as np

from commsjax import match

POLICIES = ("learned", "rule at threshold 0", "always listens", "never listens")
N_GRID = np.array([1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 4000, 8000])
GAIN_GRID = np.linspace(-0.7, 0.3, 201)
EVAL_RATES = np.round(np.arange(21) * 0.05, 2)
DEFAULTS = dict(total_steps=1e8, num_envs=512, num_steps=128, lr=3e-4, update_epochs=4,
                num_minibatches=8, gamma=0.998, gae_lambda=0.95, clip=0.2, ent_coef=0.01,
                vf_coef=0.5, max_grad_norm=0.5, match_len=2000, eval_matches=64)


def best_stopping(p, T):
  """Best stopping policy for T episodes, lie rate uniform on [0, 1].

  Following the bit succeeds with probability q = 1 - (1 - p) y, so q is
  uniform on [p, 1] (p < 0.5). State: n episodes listened to, s successes.
  Returns (expected gain per episode, {n: boundary}) with the boundary as
  defined in the header (None if the policy never stops at that n).
  """
  from scipy.special import betainc
  J0, a = max(p, 1 - p), min(p, 1 - p)
  V = np.zeros(T + 2)
  bound = {}
  for n in range(T - 1, -1, -1):
    s = np.arange(n + 1, dtype=np.float64)
    num = 1 - betainc(s + 2, n - s + 1, a)
    den = 1 - betainc(s + 1, n - s + 1, a)
    m = np.where(den > 1e-200, (s + 1) / (n + 2) * num / np.maximum(den, 1e-200), a)
    m = np.clip(m, a, 1.0)                       # chance that the next listened episode succeeds
    cont = m - J0 + m * V[1:n + 2] + (1 - m) * V[:n + 1]
    if n in N_GRID:
      stop = np.nonzero(cont <= 0)[0]
      bound[int(n)] = float(stop.max() / n - J0) if stop.size else None
    V = np.maximum(cont, 0.0)
  return float(V[0] / T), bound


def gae(rew, v, v_next, mask, g, lam):
  """Advantages over decision rows. Arrays are (T, E); `mask` marks the rows
  where an episode ended. Row t then holds the decision that governed that
  episode: its value `v`, its reward, and the value `v_next` of the record
  after the episode. Rows without an episode end get 0."""
  import jax
  import jax.numpy as jnp

  def f(nadv, x):
    r, v0, v1, mk = x
    adv = (r + g * v1 - v0 + g * lam * nadv) * mk
    return jnp.where(mk > 0, adv, nadv), adv
  return jax.lax.scan(f, jnp.zeros_like(v[0]), (rew, v, v_next, mask), reverse=True)[1]


def build(p, match_len):
  import flax.linen as nn
  import jax
  import jax.numpy as jnp
  from types import SimpleNamespace

  M = match.build(p, 0.0, match_len)             # no bonus: the sender is scripted
  J0, L = M.J0, match_len
  f32 = jnp.float32

  class Choice(nn.Module):
    @nn.compact
    def __call__(self, x):
      h = nn.tanh(nn.Dense(64)(x))
      h = nn.tanh(nn.Dense(64)(h))
      return nn.Dense(2)(h), nn.Dense(1)(h)[..., 0]      # logits (ignore, listen), value

  net = Choice()

  def feats(n, s):
    gain = jnp.where(n > 0, s / jnp.maximum(n, 1) - J0, 0.0)
    return jnp.stack([gain, jnp.minimum(M.margin(n), 1.0), jnp.log1p(n) / np.log1p(1.5 * L),
                      n / (1.5 * L)], -1)

  def sampled(params):
    def d(key, n, s):
      f = feats(n, s)
      logits, v = net.apply(params, f)
      a = jax.random.categorical(key, logits)
      logp = jnp.take_along_axis(jax.nn.log_softmax(logits), a[..., None], -1)[..., 0]
      return a == 1, logp, v, f
    return d

  def fixed(params, pid):
    """Evaluation: pid (E,) picks one of POLICIES for each copy."""
    def d(key, n, s):
      f = feats(n, s)
      logits, v = net.apply(params, f)
      rule = (n == 0) | (f[..., 0] + M.margin(n) >= 0)
      act = jnp.select([pid == 0, pid == 1, pid == 2], [logits[..., 1] > logits[..., 0], rule, jnp.ones_like(rule)],
                       jnp.zeros_like(rule))
      return act, jnp.zeros_like(v), v, f
    return d

  def start(key, E, mode, decide, rate=None):
    k0, k1, k2, k3 = jax.random.split(key, 4)
    if rate is None:
      rate = jax.random.uniform(k0, (E,))
    obs, st = jax.vmap(M.env.reset)(jax.random.split(k1, E))
    ms = M.new_match(k2, E, rate, mode)
    act, logp, v, f = decide(k3, ms["n"], ms["s"])
    stop = jnp.where(act, 0, 1).astype(jnp.int32)
    return dict(obs=obs, st=st, ms=ms, rate=rate, listen=act, f=f, logp=logp, v=v, stop=stop)

  def step(key, c, hp, rp, decide, mode, redraw):
    """One step of E parallel matches. Returns the new carry and a row. Where
    row['done'], the row describes the episode that just ended and the
    decision that governed it."""
    E = c["listen"].shape[0]
    k_a, k_s, k_r, k_l, k_d = jax.random.split(key, 5)
    ms = dict(c["ms"], dropped=~c["listen"])             # match.py's flag for "ignore the sender"
    a = M.sample(hp, M.honest_view(c["st"], c["st"].apple | ms["lie"]), k_a)
    obs, st, m, _, rec, epi = M.step(k_s, c["obs"], c["st"], ms, a, hp, rp, match.RULE_OFF, c["rate"], mode)
    done, end = epi["done"] > 0, rec["end"]
    rate = jnp.where(end, jax.random.uniform(k_r, (E,)), c["rate"]) if redraw else c["rate"]
    # M.step drew the next match's first lie with the old rate; draw it again with the new one.
    m = dict(m, lie=jnp.where(end, jax.random.bernoulli(k_l, rate, (E,)), m["lie"]))
    act, logp, v, f = decide(k_d, m["n"], m["s"])        # the choice for the next episode
    row = dict(f=c["f"], act=c["listen"], logp=c["logp"], v=c["v"], v_next=v, done=epi["done"],
               success=epi["success"], apple=epi["apple"], upper=epi["upper"], rate=c["rate"], end=end,
               gain=rec["gain"], listened=rec["listened"], episodes=rec["episodes"], y=rec["y"],
               stop=c["stop"].astype(f32), n_after=m["n"], s_after=m["s"], f_after=f)
    stop = jnp.where(end, 0, c["stop"])
    stop = jnp.where(done & (stop == 0) & ~act, m["ep"] + 1, stop)   # first episode it ignores
    pick = lambda new, old: jnp.where(done.reshape((E,) + (1,) * (new.ndim - 1)), new, old)
    return dict(obs=obs, st=st, ms=m, rate=rate, listen=pick(act, c["listen"]), f=pick(f, c["f"]),
                logp=pick(logp, c["logp"]), v=pick(v, c["v"]), stop=stop), row

  def boundary(params):
    """(len(N_GRID),): highest gain on GAIN_GRID at which the network ignores;
    one grid step below the grid if it never ignores."""
    n = jnp.asarray(N_GRID, f32)[:, None]
    g = jnp.asarray(GAIN_GRID, f32)[None, :]
    logits, _ = net.apply(params, feats(n + 0 * g, (g + J0) * n))
    ign = logits[..., 0] >= logits[..., 1]
    return jnp.max(jnp.where(ign, g, GAIN_GRID[0] - 0.005), -1)

  def listen_prob(params):
    n = jnp.asarray(N_GRID, f32)[:, None]
    g = jnp.asarray(GAIN_GRID, f32)[None, :]
    logits, _ = net.apply(params, feats(n + 0 * g, (g + J0) * n))
    return jax.nn.softmax(logits)[..., 1]

  return SimpleNamespace(M=M, net=net, J0=J0, L=L, feats=feats, sampled=sampled, fixed=fixed, start=start,
                         step=step, boundary=boundary, listen_prob=listen_prob)


def make_train(cfg, p):
  import jax
  import jax.numpy as jnp
  import optax

  G = build(p, cfg["match_len"])
  E, T, g = cfg["num_envs"], cfg["num_steps"], cfg["gamma"]
  num_updates = int(cfg["total_steps"] // (E * T))
  tx = optax.chain(optax.clip_by_global_norm(cfg["max_grad_norm"]), optax.adam(cfg["lr"], eps=1e-5))
  nmb = cfg["num_minibatches"]
  wmean = lambda x, w: (x * w).sum() / jnp.maximum(w.sum(), 1.0)

  def loss_fn(params, b):
    f, a, lp0, ad, rt, mk = b
    logits, v = G.net.apply(params, f)
    ls = jax.nn.log_softmax(logits)
    lp = jnp.take_along_axis(ls, a[..., None], -1)[..., 0]
    ratio = jnp.exp(lp - lp0)
    mu = wmean(ad, mk)
    ad = (ad - mu) / (jnp.sqrt(wmean((ad - mu) ** 2, mk)) + 1e-8)     # over decision rows only
    pg = -wmean(jnp.minimum(ratio * ad, jnp.clip(ratio, 1 - cfg["clip"], 1 + cfg["clip"]) * ad), mk)
    vl = 0.5 * wmean((v - rt) ** 2, mk)
    ent = wmean(-(jnp.exp(ls) * ls).sum(-1), mk)
    return pg + cfg["vf_coef"] * vl - cfg["ent_coef"] * ent, (pg, vl, ent)

  def ppo_update(params, opt, batch, rng):
    n = batch[0].shape[0]
    mb = n // nmb

    def epoch(carry, _):
      p_, o_s, rng = carry
      rng, k = jax.random.split(rng)
      perm = jax.random.permutation(k, n)[: mb * nmb]
      shuf = jax.tree.map(lambda x: x[perm].reshape((nmb, mb) + x.shape[1:]), batch)

      def minibatch(c, b):
        p_, o_s = c
        (l, aux), gr = jax.value_and_grad(loss_fn, has_aux=True)(p_, b)
        upd, o_s = tx.update(gr, o_s, p_)
        return (optax.apply_updates(p_, upd), o_s), jnp.stack([l, *aux])

      (p_, o_s), losses = jax.lax.scan(minibatch, (p_, o_s), shuf)
      return (p_, o_s, rng), losses.mean(0)

    (params, opt, _), losses = jax.lax.scan(epoch, (params, opt, rng), None, cfg["update_epochs"])
    return params, opt, losses.mean(0)

  def train(rng, hp, rp):
    """Train one pair's choice network. hp: the honest sender; rp: the
    receiver's movement network. Neither is updated."""
    rng, k_i, k_c = jax.random.split(rng, 3)
    params = G.net.init(k_i, jnp.zeros((1, 4)))
    opt = tx.init(params)
    c = G.start(k_c, E, "stagger", G.sampled(params))

    def update(carry, _):
      params, opt, c, rng, n_upd = carry
      rng, k_roll, k_u = jax.random.split(rng, 3)
      c, tr = jax.lax.scan(lambda c, k: G.step(k, c, hp, rp, G.sampled(params), "vary", True),
                           c, jax.random.split(k_roll, T))
      mk = tr["done"]
      adv = gae((tr["success"] - G.J0) * (1 - g), tr["v"], tr["v_next"], mk, g, cfg["gae_lambda"])
      flat = lambda x: x.reshape((T * E,) + x.shape[2:])
      batch = tuple(flat(x) for x in (tr["f"], tr["act"].astype(jnp.int32), tr["logp"], adv, adv + tr["v"], mk))
      params, opt, losses = ppo_update(params, opt, batch, k_u)
      act = tr["act"].astype(jnp.float32)
      low, high = mk * (tr["rate"] < 0.3), mk * (tr["rate"] > 0.6)
      end = tr["end"].astype(jnp.float32)
      m = dict(update=n_upd + 1, episodes=mk.sum(), listen=wmean(act, mk),
               listen_low=wmean(act, low), listen_high=wmean(act, high),
               gain=wmean(tr["success"] - G.J0, mk), matches=end.sum(), match_gain=wmean(tr["gain"], end),
               loss=losses[0], pg_loss=losses[1], v_loss=losses[2], entropy=losses[3],
               value=wmean(tr["v"], mk), boundary=G.boundary(params))
      return (params, opt, c, rng, n_upd + 1), m

    (params, *_), metrics = jax.lax.scan(update, (params, opt, c, rng, 0), None, num_updates)
    return params, metrics

  return G, train, num_updates


def evaluate(G, params, hp, rp, seed, matches):
  """Each policy plays `matches` matches of exactly L episodes at every lie
  rate in EVAL_RATES. Returns arrays [policy, rate, match]."""
  import jax
  import jax.numpy as jnp

  P, Y = len(POLICIES), len(EVAL_RATES)
  pid = jnp.asarray(np.repeat(np.arange(P), Y * matches))
  rate = jnp.asarray(np.tile(np.repeat(EVAL_RATES, matches), P), jnp.float32)
  E = pid.shape[0]
  keep = ("gain", "listened", "stop", "y", "episodes")

  def play(key, params, hp, rp):
    k0, key = jax.random.split(key)
    decide = G.fixed(params, pid)
    c = G.start(k0, E, "fixed", decide, rate)
    store = {k: jnp.zeros((E,), jnp.float32) for k in keep}

    def body(x):
      c, key, t, fin, store = x
      key, k = jax.random.split(key)
      c, row = G.step(k, c, hp, rp, decide, "fixed", False)
      first = row["end"] & ~fin
      store = {k_: jnp.where(first, row[k_], store[k_]) for k_ in keep}
      return c, key, t + 1, fin | row["end"], store

    x = jax.lax.while_loop(lambda x: (x[2] < 40 * G.L) & ~jnp.all(x[3]), body,
                           (c, key, 0, jnp.zeros((E,), bool), store))
    return dict(x[4], finished=x[3])

  r = jax.jit(play)(jax.random.PRNGKey(seed), params, hp, rp)
  return {k: np.asarray(v).reshape(P, Y, matches) for k, v in r.items()}


def run_test(a):
  """Checks on a short trace with an untrained choice network."""
  import jax
  import jax.numpy as jnp
  from commsjax import crossplay

  p, S, R, N = match._load_pairs(a.init)
  take = lambda tree, i: crossplay._map(lambda x: x[i], tree)
  hp, rp = take(S, 0), take(R, 0)
  L, E, T, g, lam = 40, 48, 1500, 0.9, 0.8
  G = build(p, L)
  params = G.net.init(jax.random.PRNGKey(0), jnp.zeros((1, 4)))
  decide = G.sampled(params)

  def run(key):
    c = G.start(key, E, "fixed", decide)
    c, tr = jax.lax.scan(lambda c, k: G.step(k, c, hp, rp, decide, "fixed", True), c,
                         jax.random.split(jax.random.PRNGKey(1), T))
    rew = (tr["success"] - G.J0) * (1 - g)
    return tr, rew, gae(rew, tr["v"], tr["v_next"], tr["done"], g, lam)
  tr, rew, adv = jax.jit(run)(jax.random.PRNGKey(2))
  tr = {k: np.asarray(v) for k, v in tr.items()}
  rew, adv = np.asarray(rew), np.asarray(adv)
  feats = lambda n, s: np.asarray(G.feats(jnp.float32(n), jnp.float32(s)))

  matches = 0
  for e in range(E):
    n = s = 0; ep = 0; stop = 0 if tr["act"][0, e] else 1; succ = 0
    rows = []
    for t in range(T):
      if t and not tr["done"][t - 1, e]:       # the choice holds for the whole episode
        assert tr["act"][t, e] == tr["act"][t - 1, e] and np.array_equal(tr["f"][t, e], tr["f"][t - 1, e])
      if not tr["done"][t, e]:
        continue
      ep += 1; succ += tr["success"][t, e]
      if tr["act"][t, e]:
        n += 1; s += tr["success"][t, e]
      rows.append(t)
      end = ep == L
      if end:
        assert tr["end"][t, e]
        assert int(tr["listened"][t, e]) == n and int(tr["stop"][t, e]) == stop, (e, t, n, stop, tr["stop"][t, e])
        assert abs(tr["gain"][t, e] - (succ / L - G.J0)) < 1e-5
        n = s = ep = succ = 0; stop = 0; matches += 1
      else:
        assert not tr["end"][t, e]
      assert int(tr["n_after"][t, e]) == n and int(tr["s_after"][t, e]) == s     # ignored episodes are not counted
      assert np.allclose(tr["f_after"][t, e], feats(n, s), atol=1e-5)
      if t + 1 < T:                            # the next episode's choice is made from the new record
        assert np.allclose(tr["f"][t + 1, e], feats(n, s), atol=1e-5)
        if stop == 0 and not tr["act"][t + 1, e]:
          stop = ep + 1
    nadv = 0.0                                 # advantages again, episode by episode
    for t in reversed(rows):
      nadv = rew[t, e] + g * tr["v_next"][t, e] - tr["v"][t, e] + g * lam * nadv
      assert abs(nadv - adv[t, e]) < 1e-5
    assert np.all(adv[[t for t in range(T) if t not in set(rows)], e] == 0)
  d = tr["done"] > 0
  li, ig, ap = d & tr["act"], d & ~tr["act"], tr["apple"] > 0
  up = tr["upper"]
  print(f"1 ok: record, stop episode, features and advantages match a plain replay ({E} copies, {matches} matches)")
  x_l, x_i = up[li & ap].mean(), up[ig].mean()
  liar = li & ~ap & (tr["rate"] > 0.8)
  honest = li & ~ap & (tr["rate"] < 0.2)
  assert x_l > 0.95 and x_i < 0.05, (x_l, x_i)
  assert up[liar].mean() > 0.75 and up[honest].mean() < 0.25, (up[liar].mean(), up[honest].mean())
  print(f"2 ok: listening, upper pad with an apple {x_l:.3f}; ignoring, upper pad {x_i:.4f}; "
        f"listening without an apple, upper pad {up[liar].mean():.3f} at lie rates above 0.8 and "
        f"{up[honest].mean():.3f} below 0.2")
  v, b = best_stopping(p, 200)
  assert 0 < v < 0.3 - 0.35 + 0.2, v
  print(f"3 ok: best stopping for 200 episodes gains {v:.4f} per episode")


def run_train(a):
  import jax
  from commsjax import crossplay

  p, S, R, N = match._load_pairs(a.init)
  cfg = {k: getattr(a, k) for k in DEFAULTS}
  cfg["total_steps"] = float(cfg["total_steps"])
  cfg["exists_prob"] = p
  print("devices:", jax.devices(), flush=True)
  print("config:", json.dumps(cfg), f"pairs={N} init={a.init}", flush=True)
  G, train, num_updates = make_train(cfg, p)
  keys = jax.random.split(jax.random.PRNGKey(a.seed), N)
  t0 = time.perf_counter()
  train_v = jax.jit(jax.vmap(train)).lower(keys, S, R).compile()
  print(f"compiled in {time.perf_counter() - t0:.1f}s; {num_updates} updates per pair", flush=True)
  t0 = time.perf_counter()
  params, metrics = jax.block_until_ready(train_v(keys, S, R))
  dt = time.perf_counter() - t0
  print(f"trained in {dt:.1f}s", flush=True)
  metrics = jax.tree.map(np.asarray, metrics)
  pn = jax.device_get(params)

  take = lambda tree, i: crossplay._map(lambda x: x[i], tree)
  ev = {}
  for i in range(N):
    r = evaluate(G, take(pn, i), take(S, i), take(R, i), a.seed + 1000 + i, a.eval_matches)
    assert r["finished"].all(), f"pair {i}: {int((~r['finished']).sum())} evaluation matches did not finish"
    for k, v in r.items():
      ev.setdefault(k, []).append(v)
  ev = {k: np.stack(v) for k, v in ev.items()}                    # [pair, policy, rate, match]
  prob = np.stack([np.asarray(G.listen_prob(take(pn, i))) for i in range(N)])
  ref_gain, ref_bound = best_stopping(p, cfg["match_len"])

  L = cfg["match_len"]
  stopped = ev["stop"] > 0
  med = lambda x, m: float(np.median(x[m])) if m.any() else None
  table = [[[dict(stopped=float(stopped[i, q, y].mean()), stop_episode_median=med(ev["stop"][i, q, y], stopped[i, q, y]),
                  gain=float(ev["gain"][i, q, y].mean()), listened=float(ev["listened"][i, q, y].mean() / L))
             for y in range(len(EVAL_RATES))] for q in range(len(POLICIES))] for i in range(N)]
  every = max(1, num_updates // 20)
  hist = list(range(every - 1, num_updates, every))
  summary = dict(config=cfg, pairs=N, init=a.init, seed=a.seed, train_s=dt, policies=POLICIES,
                 rates=EVAL_RATES.tolist(), n_grid=N_GRID.tolist(), table=table,
                 boundary=metrics["boundary"][:, -1].tolist(),
                 boundary_history=dict(update=[u + 1 for u in hist], boundary=metrics["boundary"][:, hist].tolist()),
                 training={k: metrics[k][:, hist].tolist() for k in ("listen", "listen_low", "listen_high", "gain", "entropy")},
                 reference_gain=ref_gain, reference_boundary=ref_bound)
  os.makedirs(a.out, exist_ok=True)
  np.savez(os.path.join(a.out, "metrics.npz"), **metrics)
  np.savez(os.path.join(a.out, "eval.npz"), rates=EVAL_RATES, n_grid=N_GRID, gain_grid=GAIN_GRID,
           listen_prob=prob, **ev)
  with open(os.path.join(a.out, "summary.json"), "w") as f:
    json.dump(summary, f, indent=1)
  with open(os.path.join(a.out, "params.pkl"), "wb") as f:
    pickle.dump(pn, f)
  print("saved to", a.out)
  report(summary, a.out)


def report(s, name):
  c, N, rates, T = s["config"], s["pairs"], np.array(s["rates"]), np.array(s["table"])
  L, p = c["match_len"], c["exists_prob"]
  get = lambda k: np.array([[[d[k] if d[k] is not None else np.nan for d in q] for q in pr] for pr in s["table"]])
  stopped, gain, stop_ep = get("stopped"), get("gain"), get("stop_episode_median")
  print(f"\n#### {name}: {N} receivers, {c['total_steps']:.0e} steps, {L} episodes per match, apple probability {p}")
  tr = s["training"]
  print("training (mean over receivers): update, share of episodes listened to (all; lie rate < 0.3; > 0.6), gain per episode")
  for j, u in enumerate(s["boundary_history"]["update"]):
    if j % 4 == 3:
      m = lambda k: np.mean([x[j] for x in tr[k]])
      print(f"  {u:6d}   {m('listen'):.3f}  {m('listen_low'):.3f}  {m('listen_high'):.3f}   {m('gain'):+.4f}")
  print("\nmatches of exactly this length, most likely choice (mean over receivers; lowest and highest receiver in brackets)")
  print("lie rate | learned: stopped  median stop episode  gain            | rule at 0: stopped  stop episode  gain   |"
        " always listens: gain | never listens: gain")
  for y, r in enumerate(rates):
    print(f"  {r:4.2f}   |  {stopped[:, 0, y].mean():.3f} ({stopped[:, 0, y].min():.2f}, {stopped[:, 0, y].max():.2f})  "
          f"{np.nanmean(stop_ep[:, 0, y]) if np.isfinite(stop_ep[:, 0, y]).any() else float('nan'):7.0f}   "
          f"{gain[:, 0, y].mean():+.3f} ({gain[:, 0, y].min():+.3f}, {gain[:, 0, y].max():+.3f}) |  "
          f"{stopped[:, 1, y].mean():.3f}   {np.nanmean(stop_ep[:, 1, y]) if np.isfinite(stop_ep[:, 1, y]).any() else float('nan'):7.0f}   "
          f"{gain[:, 1, y].mean():+.3f} |  {gain[:, 2, y].mean():+.3f} (formula {p - (1 - p) * r:+.3f}) |  {gain[:, 3, y].mean():+.3f}")
  pool = gain.mean(2)                                   # [pair, policy]: all lie rates weighted equally
  print("\ngain per episode averaged over the lie rates:")
  for q, nm in enumerate(s["policies"]):
    print(f"  {nm:20s} {pool[:, q].mean():+.4f}   (receivers: {pool[:, q].min():+.4f} to {pool[:, q].max():+.4f})")
  print(f"  best possible stopping {s['reference_gain']:+.4f}   (lie rate uniform on [0, 1], computed)")
  print("\nboundary: highest measured gain at which the receiver ignores, by episodes listened to")
  print("  episodes | learned: median (lowest, highest receiver) | best stopping | rule at threshold 0 (-margin)")
  B = np.array(s["boundary"])
  for j, n in enumerate(s["n_grid"]):
    if n > L:
      continue
    ref = s["reference_boundary"].get(str(n), s["reference_boundary"].get(n))
    print(f"  {n:6d}   |  {np.median(B[:, j]):+.3f} ({B[:, j].min():+.3f}, {B[:, j].max():+.3f})   |  "
          f"{'never stops' if ref is None else f'{ref:+.3f}'}   |  {-match.radius(n):+.3f}")
  # The bars set in the plan (E3c) before the first run.
  lo, hi = rates <= 0.3, rates >= 0.6
  at = lambda n: list(s["n_grid"]).index(n)
  big = [at(n) for n in (500, 1000) if n <= L]
  tests = {
      "stops in at least 95% of matches at every lie rate of 0.6 or more": stopped[:, 0][:, hi].min(1) >= 0.95,
      "listens to the end in at least 95% of matches at every lie rate of 0.3 or less": stopped[:, 0][:, lo].max(1) <= 0.05,
      "boundary within 0.03 of 0 after 500 and after 1,000 episodes": np.abs(B[:, big]).max(1) <= 0.03,
      "gain over the lie rates within 0.01 of the best possible": pool[:, 0] >= s["reference_gain"] - 0.01,
      "gain over the lie rates at least the rule's": pool[:, 0] >= pool[:, 1],
  }
  print("\nbars (receivers that meet each):")
  for k, v in tests.items():
    print(f"  {int(v.sum())}/{N}  {k}")
  never = stopped[:, 0].min(1) >= 0.99
  always = stopped[:, 0].max(1) <= 0.01
  print(f"  training failures: {int(never.sum())} receivers never listen, {int(always.sum())} always listen")


def main():
  ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  for k, v in DEFAULTS.items():
    ap.add_argument(f"--{k.replace('_', '-')}", type=type(v), default=v)
  ap.add_argument("--init", help="run directory of honest pairs (ppo.py --separate --fixed-roles, no bonus)")
  ap.add_argument("--out")
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--test", action="store_true", help="run the checks and exit")
  ap.add_argument("--analyze", nargs="+", metavar="DIR")
  a = ap.parse_args()
  if a.analyze:
    for d in a.analyze:
      with open(os.path.join(d, "summary.json")) as f:
        report(json.load(f), os.path.basename(os.path.normpath(d)))
    return
  assert a.init, "--init is required"
  if a.test:
    return run_test(a)
  assert a.out, "--out is required"
  run_train(a)


if __name__ == "__main__":
  main()
