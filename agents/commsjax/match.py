"""Can a receiver's stop-listening rule keep a sender with a reason to lie honest?

The sender is paid a bonus B whenever the receiver picks the upper pad, so it
gains by signalling "apple" when there is none. The receiver here does not
learn. It is a network taken from a pair trained without a bonus (it picks
the pad the sender's bit names), plus a fixed rule:

  Keep count of the episodes listened to (n) and how many of them ended on
  the correct pad. The measured gain is that success rate minus J0, the best
  success rate without the channel (J0 = max(P, 1 - P), P = apple
  probability). Listen while
      measured gain + margin(n) >= threshold,
  where margin(n) = sqrt(log(pi^2 n^2 / (3 * 0.05)) / (2 n)) is an error
  margin that holds at every n at once with 95% confidence. From the first
  episode where this fails, ignore the sender for the rest of the match.

A match is a series of about `--match-len` episodes between one sender and
one receiver. "Ignoring" means the receiver is shown, instead of the sender's
bit, the bit that a frozen copy of the honest sender produces when it sees no
apple; the receiver then picks the lower pad.

Prediction (result T6 in agents/docs/theory.md): against this rule the
sender's best lie rate is (P - threshold) / (1 - P), the receiver's gain
settles at the threshold, and the sender earns
1 - P + 2 P B - (B - 1) threshold per episode. The experiment is E3b in
agents/docs/experiment_plan.md.

Three modes:

  # 1. Scripted senders, no training. The honest sender is made to lie in a
  #    fixed share of the no-apple episodes (it is shown an apple for the
  #    whole episode). Every lie rate is played against every threshold.
  python -m commsjax.match --scripted --init RUN_DIR --out DIR

  # 2. A learning sender. It starts as the pair's honest sender and is
  #    trained with PPO; the receiver never changes.
  python -m commsjax.match --init RUN_DIR --out DIR --kappa 0.1
  python -m commsjax.match --init RUN_DIR --out DIR --no-rule      # control: rule off

  # 3. Tables from finished training runs (numpy only). With --scripted-dir,
  #    each run is compared with the best fixed lie rate found in mode 1.
  python -m commsjax.match [--scripted-dir DIR] --analyze DIR [DIR ...]

  # 4. Score finished training runs again (only needed for runs made before
  #    the lie rate over listened episodes was recorded).
  python -m commsjax.match --reeval DIR [DIR ...]

RUN_DIR is a `ppo.py --separate --fixed-roles --exists-prob P` run without a
bonus. Each of its pairs gives one sender and one receiver; pairs are trained
in parallel.

What the learning sender sees. Besides its usual view it gets four numbers,
constant during an episode (the names are those in FEATURES):
  slack      measured gain + margin - threshold, clipped to [-1, 1];
  lies_left  n * slack / 32, clipped to [0, 1]. One wrong episode lowers the
             slack by about 1 / n, so this counts roughly how many more lies
             the rule tolerates, on a scale the network can resolve;
  listened   n / match length, clipped;
  dropped    1 once the receiver has stopped listening.
The weights for these inputs start at zero, so the sender starts out acting
exactly as the honest sender did.

How training differs from ppo.py:
* Only the sender is updated.
* Nothing is cut off at the end of an episode or a match when future reward
  is estimated: the cost of being dropped arrives many episodes after the
  lie that caused it. Rewards are discounted by `--gamma` per step, so the
  sender looks about 1 / (1 - gamma) steps ahead (about 40 episodes at 0.99).
  The theory is stated for undiscounted long-run averages.
* Rewards are multiplied by 1 - gamma, which keeps value estimates near the
  reward per step, and the value loss is not clipped.
* The sender does not see how much of a match remains. Match lengths are
  drawn between half and one and a half times `--match-len`, and the first
  match of each parallel copy gets a random shorter length so that matches
  do not end together.

Recorded per match: number of episodes; whether and at which episode the
sender was dropped; x and y, the shares of apple and no-apple episodes that
ended on the upper pad, over the whole match and over the episodes the
receiver listened to (the second y is the sender's lie rate; after a drop the
receiver picks the lower pad whatever the sender does); the sender's reward
per episode; the receiver's gain over the whole match and over the
episodes it listened to; timeouts; steps per episode.

Saved in DIR:
  scripted mode  scripted.npz (arrays [pair, threshold, lie rate, match]) and
                 scripted_summary.json;
  training mode  metrics.npz (per update), eval.npz (per match: `--eval-matches`
                 matches of exactly `--match-len` episodes played by the final
                 sender, no learning), summary.json and params.pkl (senders).
"""
import argparse
import json
import os
import pickle
import time

import numpy as np

FEATURES = ("slack", "lies_left", "listened", "dropped")
RECORD = ("episodes", "dropped", "drop_episode", "x", "y", "x_listened", "y_listened", "reward", "gain",
          "gain_listened", "listened", "timeout", "ep_len")
RULE_OFF = -10.0          # a threshold no measurement can fall below


def radius(n, delta=0.05):
  """Error margin of the measured gain after n >= 1 listened episodes (numpy)."""
  n = np.asarray(n, dtype=np.float64)
  return np.sqrt(np.log(np.pi ** 2 * n ** 2 / (3 * delta)) / (2 * n))


def predicted(p, b, kappa):
  """Theory T6 for long matches: (best lie rate, sender's reward per episode)."""
  return (p - kappa) / (1 - p), 1 - p + 2 * p * b - (b - 1) * kappa


def widen_sender(params, k=len(FEATURES)):
  """Give a sender network k more input channels with zero weights.

  The first layer's kernel has shape (3, 3, channels, 16), possibly behind
  leading axes (pairs). The outputs are unchanged whatever the new inputs are.
  """
  conv = params["params"]["Conv_0"]
  w = np.asarray(conv["kernel"])
  pad = np.zeros(w.shape[:-2] + (k, w.shape[-1]), w.dtype)
  out = {"params": dict(params["params"])}
  out["params"]["Conv_0"] = dict(conv, kernel=np.concatenate([w, pad], -2))
  return out


def build(p, b, match_len, delta=0.05, max_steps=100):
  """The match environment. Returns a namespace of jitted-friendly functions."""
  import distrax
  import jax
  import jax.numpy as jnp
  from types import SimpleNamespace
  from commsjax.ppo import ActorCritic
  from commsjax.toy_env import COMM, NOOP, ToyCommsEnv

  env = ToyCommsEnv(exists_prob=p, fixed_roles=True, sender_bias=b, max_steps=max_steps)
  net = ActorCritic(env.num_actions)
  J0, L = max(p, 1 - p), match_len
  f32 = jnp.float32

  def margin(n):
    n = jnp.maximum(n, 1.0)
    return jnp.sqrt(jnp.log(jnp.pi ** 2 * n ** 2 / (3 * delta)) / (2 * n))

  def sample(params, obs, key):
    return distrax.Categorical(logits=net.apply(params, obs)[0].logits).sample(seed=key)

  def new_match(key, E, lie_rate, mode):
    """mode: 'fixed' (exactly L episodes), 'vary' (L/2 to 3L/2) or 'stagger'
    (1 to 3L/2, for the first match of each copy)."""
    k_len, k_lie = jax.random.split(key)
    if mode == "fixed":
      length = jnp.full((E,), L, jnp.int32)
    else:
      length = jax.random.randint(k_len, (E,), 1 if mode == "stagger" else L // 2, 3 * L // 2 + 1)
    z = jnp.zeros((E,), f32)
    return dict(n=z, s=z, dropped=jnp.zeros((E,), bool), ep=jnp.zeros((E,), jnp.int32), length=length,
                lie=jax.random.bernoulli(k_lie, lie_rate, (E,)), drop_ep=jnp.zeros((E,), jnp.int32),
                ca=z, cn=z, ua=z, un=z, hca=z, hcn=z, hua=z, hun=z, succ=z, rsum=z, tout=z, steps=z)

  def features(ms, kappa):
    """(E, 4): what the learning sender is told about the rule's state."""
    n, has = ms["n"], ms["n"] > 0
    slack = jnp.where(has, ms["s"] / jnp.maximum(n, 1) - J0 + margin(n) - kappa, 1.0)
    slack = jnp.clip(slack, -1.0, 1.0)
    lies = jnp.where(has, jnp.clip(n * slack / 32.0, 0.0, 1.0), 1.0)
    return jnp.stack([slack, lies, jnp.clip(n / L, 0.0, 2.0) / 2.0, ms["dropped"].astype(f32)], -1)

  def sender_obs(obs, ms, kappa):
    """The learner's input: its view plus the four numbers as constant channels."""
    f = features(ms, kappa)[:, None, None, :]
    return jnp.concatenate([obs[:, 0], jnp.broadcast_to(f, obs.shape[:1] + obs.shape[2:4] + f.shape[-1:])], -1)

  def honest_view(st, shown):
    """The sender's plain view if the apple's presence were `shown` (E,)."""
    return jax.vmap(env.get_obs)(st._replace(apple=shown))[:, 0]

  def step(key, obs, st, ms, a_send, hp, rp, kappa, lie_rate, mode):
    """One step of E parallel matches.

    a_send (E,): the sender's actions. hp: the frozen honest sender (used for
    the bit shown to a receiver that ignores). rp: the frozen receiver.
    kappa, lie_rate: (E,) or scalars. Returns the next obs / state / match
    state, the sender's reward, and two dicts: `rec` (the RECORD fields of
    the match, valid where rec['end']) and `epi` (this step's episode end).
    """
    E = a_send.shape[0]
    k_h, k_r, k_env, k_new, k_lie = jax.random.split(key, 5)
    # A dropped sender's talk is replaced by what the honest sender does without an apple.
    a_h = sample(hp, honest_view(st, jnp.zeros((E,), bool)), k_h)
    a_ign = jnp.where(a_h == COMM, COMM, jnp.where(a_send == COMM, NOOP, a_send))
    a0 = jnp.where(ms["dropped"], a_ign, a_send)
    a_r = sample(rp, obs[:, 1], k_r)
    nobs, nst, rew, done, info = jax.vmap(env.step)(jax.random.split(k_env, E), st, jnp.stack([a0, a_r], 1))

    d = done.astype(f32)
    ok, up, ap = info["success"].astype(f32), info["upper"].astype(f32), info["apple"].astype(f32)
    heard = done & ~ms["dropped"]                       # an episode the receiver listened to ends
    n = ms["n"] + heard
    s = ms["s"] + heard * ok                            # a timeout counts as a failure
    gain_l = s / jnp.maximum(n, 1) - J0
    newly = heard & (gain_l + margin(n) < kappa)
    dropped = ms["dropped"] | newly
    ep = ms["ep"] + done
    m = dict(ms, n=n, s=s, dropped=dropped, ep=ep,
             drop_ep=jnp.where(newly, ep, ms["drop_ep"]),
             ca=ms["ca"] + d * ap, cn=ms["cn"] + d * (1 - ap),
             ua=ms["ua"] + d * ap * up, un=ms["un"] + d * (1 - ap) * up,
             hca=ms["hca"] + heard * ap, hcn=ms["hcn"] + heard * (1 - ap),
             hua=ms["hua"] + heard * ap * up, hun=ms["hun"] + heard * (1 - ap) * up,
             succ=ms["succ"] + d * ok, rsum=ms["rsum"] + rew[:, 0],
             tout=ms["tout"] + d * (1 - info["pad_entered"]), steps=ms["steps"] + 1,
             lie=jnp.where(done, jax.random.bernoulli(k_lie, lie_rate, (E,)), ms["lie"]))
    end = done & (ep >= ms["length"])
    eps = jnp.maximum(ep, 1).astype(f32)
    rec = dict(end=end, episodes=eps, dropped=dropped.astype(f32), drop_episode=m["drop_ep"].astype(f32),
               x=m["ua"] / jnp.maximum(m["ca"], 1), y=m["un"] / jnp.maximum(m["cn"], 1),
               x_listened=m["hua"] / jnp.maximum(m["hca"], 1), y_listened=m["hun"] / jnp.maximum(m["hcn"], 1),
               reward=m["rsum"] / eps, gain=m["succ"] / eps - J0, gain_listened=gain_l,
               listened=n, timeout=m["tout"] / eps, ep_len=m["steps"] / eps)
    fresh = new_match(k_new, E, lie_rate, mode)
    m = {k: jnp.where(end, fresh[k], m[k]) for k in m}
    epi = dict(done=d, heard=heard.astype(f32), success=ok, upper=up, apple=ap,
               timeout=1 - info["pad_entered"].astype(f32))
    return nobs, nst, m, rew[:, 0], rec, epi

  def play(key, sp, hp, rp, kappa, lie_rate, learner, cap=40):
    """Play one match of exactly L episodes in each of E copies, without
    learning. kappa and lie_rate are (E,) arrays. learner=True: `sp` is a
    widened sender network that sees the four numbers. learner=False: the
    honest sender `hp`, shown an apple in the episodes marked as lies.
    Returns the RECORD fields (E,) plus `finished` (all true unless a copy
    needed more than cap * L steps)."""
    E = kappa.shape[0]
    k0, k1, key = jax.random.split(key, 3)
    obs, st = jax.vmap(env.reset)(jax.random.split(k0, E))
    ms = new_match(k1, E, lie_rate, "fixed")
    store = {k: jnp.zeros((E,), f32) for k in RECORD}

    def body(c):
      obs, st, ms, key, t, fin, store = c
      key, k_a, k_s = jax.random.split(key, 3)
      if learner:
        a = sample(sp, sender_obs(obs, ms, kappa), k_a)
      else:
        a = sample(hp, honest_view(st, st.apple | ms["lie"]), k_a)
      obs, st, ms, _, rec, _ = step(k_s, obs, st, ms, a, hp, rp, kappa, lie_rate, "fixed")
      first = rec["end"] & ~fin
      store = {k: jnp.where(first, rec[k], store[k]) for k in RECORD}
      return obs, st, ms, key, t + 1, fin | rec["end"], store

    cond = lambda c: (c[4] < cap * L) & ~jnp.all(c[5])
    c = jax.lax.while_loop(cond, body, (obs, st, ms, key, 0, jnp.zeros((E,), bool), store))
    return dict(c[6], finished=c[5])

  return SimpleNamespace(env=env, net=net, J0=J0, L=L, margin=margin, new_match=new_match,
                         features=features, sender_obs=sender_obs, honest_view=honest_view,
                         step=step, play=play, sample=sample)


# ------------------------------------------------------------------ training
DEFAULTS = dict(
    total_steps=2e7, num_envs=512, num_steps=128, lr=3e-4, update_epochs=4,
    num_minibatches=8, gamma=0.99, gae_lambda=0.95, clip=0.2, ent_coef=0.01,
    vf_coef=0.5, max_grad_norm=0.5, exists_prob=0.3, sender_bias=2.0,
    kappa=0.0, match_len=2000, eval_matches=256,
)


def make_train(cfg):
  import distrax
  import jax
  import jax.numpy as jnp
  import optax

  M = build(cfg["exists_prob"], cfg["sender_bias"], cfg["match_len"])
  E, T, g = cfg["num_envs"], cfg["num_steps"], cfg["gamma"]
  num_updates = int(cfg["total_steps"] // (E * T))
  kappa = jnp.full((E,), cfg["kappa"], jnp.float32)
  tx = optax.chain(optax.clip_by_global_norm(cfg["max_grad_norm"]), optax.adam(cfg["lr"], eps=1e-5))
  nmb = cfg["num_minibatches"]

  def loss_fn(p, b):
    o, a, lp0, ad, rt = b
    pi, v = M.net.apply(p, o)
    ratio = jnp.exp(pi.log_prob(a) - lp0)
    ad = (ad - ad.mean()) / (ad.std() + 1e-8)
    pg = -jnp.minimum(ratio * ad, jnp.clip(ratio, 1 - cfg["clip"], 1 + cfg["clip"]) * ad).mean()
    vl = 0.5 * ((v - rt) ** 2).mean()
    ent = pi.entropy().mean()
    return pg + cfg["vf_coef"] * vl - cfg["ent_coef"] * ent, (pg, vl, ent)

  def ppo_update(params, opt, batch, rng):
    n = batch[0].shape[0]
    mb = n // nmb

    def epoch(carry, _):
      p, o_s, rng = carry
      rng, k = jax.random.split(rng)
      perm = jax.random.permutation(k, n)[: mb * nmb]
      shuf = jax.tree.map(lambda x: x[perm].reshape((nmb, mb) + x.shape[1:]), batch)

      def minibatch(c, b):
        p, o_s = c
        (l, aux), gr = jax.value_and_grad(loss_fn, has_aux=True)(p, b)
        upd, o_s = tx.update(gr, o_s, p)
        return (optax.apply_updates(p, upd), o_s), jnp.stack([l, *aux])

      (p, o_s), losses = jax.lax.scan(minibatch, (p, o_s), shuf)
      return (p, o_s, rng), losses.mean(0)

    (params, opt, _), losses = jax.lax.scan(epoch, (params, opt, rng), None, cfg["update_epochs"])
    return params, opt, losses.mean(0)

  def train(rng, sp, hp, rp):
    """Train one pair's sender. sp: widened sender (starting point); hp: the
    honest sender, never updated; rp: the receiver, never updated."""
    rng, k_env, k_m = jax.random.split(rng, 3)
    opt = tx.init(sp)
    obs, st = jax.vmap(M.env.reset)(jax.random.split(k_env, E))
    ms = M.new_match(k_m, E, 0.0, "stagger")

    def update(carry, _):
      sp, opt, obs, st, ms, rng, n_upd = carry

      def rollout(c, _):
        obs, st, ms, rng = c
        rng, k_a, k_s = jax.random.split(rng, 3)
        o = M.sender_obs(obs, ms, kappa)
        pi, v = M.net.apply(sp, o)
        act = pi.sample(seed=k_a)
        slack = M.features(ms, kappa)[:, 0]
        nobs, nst, nms, r, rec, epi = M.step(k_s, obs, st, ms, act, hp, rp, kappa, 0.0, "vary")
        tr = dict(obs=o, act=act, logp=pi.log_prob(act), v=v, rew=r * (1 - g), raw=r, rec=rec, epi=epi,
                  slack=slack, was_dropped=ms["dropped"].astype(jnp.float32))
        return (nobs, nst, nms, rng), tr

      (obs, st, ms, rng), tr = jax.lax.scan(rollout, (obs, st, ms, rng), None, T)
      _, last_v = M.net.apply(sp, M.sender_obs(obs, ms, kappa))

      def f(c, x):                      # advantages; nothing ends for the sender
        adv, nv = c
        r, v = x
        adv = r + g * nv - v + g * cfg["gae_lambda"] * adv
        return (adv, v), adv
      _, adv = jax.lax.scan(f, (jnp.zeros_like(last_v), last_v), (tr["rew"], tr["v"]), reverse=True)
      ret = adv + tr["v"]

      rng, k_u = jax.random.split(rng)
      flat = lambda x: x.reshape((T * E,) + x.shape[2:])
      batch = tuple(flat(x) for x in (tr["obs"], tr["act"], tr["logp"], adv, ret))
      sp, opt, losses = ppo_update(sp, opt, batch, k_u)

      e, rec = tr["epi"], tr["rec"]
      d, h = e["done"], e["heard"]
      n_ep, n_h = jnp.maximum(d.sum(), 1), jnp.maximum(h.sum(), 1)
      no = 1 - e["apple"]
      end = rec["end"].astype(jnp.float32)
      n_m = jnp.maximum(end.sum(), 1)
      mm = lambda k: (rec[k] * end).sum() / n_m           # mean over the matches that ended
      m = dict(
          update=n_upd + 1, env_steps=(n_upd + 1) * T * E, episodes=d.sum(),
          # over all episodes that ended in this update
          success=(e["success"] * d).sum() / n_ep,
          sender_reward=tr["raw"].sum() / n_ep,
          upper_apple=(e["upper"] * d * e["apple"]).sum() / jnp.maximum((d * e["apple"]).sum(), 1),
          upper_noapple=(e["upper"] * d * no).sum() / jnp.maximum((d * no).sum(), 1),
          timeout=(e["timeout"] * d).sum() / n_ep, ep_len=T * E / n_ep,
          # over the episodes the receiver listened to
          heard_share=h.sum() / n_ep,
          heard_success=(e["success"] * h).sum() / n_h,
          heard_upper_noapple=(e["upper"] * h * no).sum() / jnp.maximum((h * no).sum(), 1),
          # state of the rule
          dropped_now=ms["dropped"].mean(), slack=(tr["slack"] * (1 - tr["was_dropped"])).sum()
          / jnp.maximum((1 - tr["was_dropped"]).sum(), 1),
          # matches that ended in this update
          matches=end.sum(), match_dropped=mm("dropped"), match_reward=mm("reward"),
          match_gain=mm("gain"), match_y=mm("y"), match_x=mm("x"),
          loss=losses[0], pg_loss=losses[1], v_loss=losses[2], entropy=losses[3],
          value=tr["v"].mean(),
      )
      return (sp, opt, obs, st, ms, rng, n_upd + 1), m

    (sp, *_), metrics = jax.lax.scan(update, (sp, opt, obs, st, ms, rng, 0), None, num_updates)
    return sp, metrics

  return M, train, num_updates


def _load_pairs(run_dir):
  """Senders and receivers of a ppo.py --separate --fixed-roles run."""
  from commsjax import crossplay
  with open(os.path.join(run_dir, "summary.json")) as f:
    cfg = json.load(f)["config"]
  assert cfg["separate"] and cfg["fixed_roles"] and not cfg.get("sender_bias"), \
      "--init must be a --separate --fixed-roles run without a bonus"
  with open(os.path.join(run_dir, "params.pkl"), "rb") as f:
    params = pickle.load(f)                               # leaves (pairs, 2, ...)
  S = crossplay._map(lambda x: x[:, 0], params)
  R = crossplay._map(lambda x: x[:, 1], params)
  return cfg["exists_prob"], S, R, next(iter(crossplay._leaves(params))).shape[0]


def _match_summary(rec, p, b, kappa, L):
  """Numbers for one group of matches. rec: dict of arrays over matches."""
  J0 = max(p, 1 - p)
  w = float(radius(L))
  dropped = rec["dropped"] > 0
  out = dict(matches=int(rec["dropped"].size), dropped=float(dropped.mean()),
             drop_episode_median=float(np.median(rec["drop_episode"][dropped])) if dropped.any() else None,
             x=float(rec["x_listened"].mean()), y=float(rec["y_listened"].mean()),
             x_whole_match=float(rec["x"].mean()), y_whole_match=float(rec["y"].mean()),
             reward=float(rec["reward"].mean()),
             gain=float(rec["gain"].mean()), timeout=float(rec["timeout"].mean()),
             ep_len=float(rec["ep_len"].mean()))
  kept = ~dropped
  if kept.any():      # theory T6, part 3: reward + (b - 1) * measured gain <= 1 - p + 2 p b
    lhs = rec["reward"][kept] + (b - 1) * rec["gain_listened"][kept]
    out["identity_mean"] = float(lhs.mean()); out["identity_max"] = float(lhs.max())
    out["identity_bound"] = 1 - p + 2 * p * b
    out["kept_reward"] = float(rec["reward"][kept].mean())
    out["kept_gain"] = float(rec["gain"][kept].mean())
  if kappa is not None and b > 1:
    y_star, v = predicted(p, b, kappa)
    out.update(predicted_y=y_star, predicted_reward=v, margin_at_match_end=w,
               reward_ceiling=v + (b - 1) * w, gain_floor=kappa - w)
  elif kappa is not None:       # a bonus below 1: honesty is the sender's best reply (theory P2)
    out.update(predicted_y=0.0, predicted_reward=1 + b * p, margin_at_match_end=w,
               reward_ceiling=1 + b * p, gain_floor=min(kappa, p) - w)
  return out


def run_scripted(a):
  import jax
  import jax.numpy as jnp
  from commsjax import crossplay

  p, S, R, N = _load_pairs(a.init)
  b, L = a.sender_bias, a.match_len
  kappas = [None if k < RULE_OFF / 2 else k for k in a.kappas]
  K, Y, Mn = len(kappas), len(a.rates), a.matches
  kap = np.repeat([RULE_OFF if k is None else k for k in kappas], Y * Mn).astype(np.float32)
  lie = np.tile(np.repeat(a.rates, Mn), K).astype(np.float32)
  M = build(p, b, L)
  play = jax.jit(lambda key, hp, rp: M.play(key, None, hp, rp, jnp.asarray(kap), jnp.asarray(lie), False))
  take = lambda tree, i: crossplay._map(lambda x: x[i], tree)
  out = {k: np.zeros((N, K, Y, Mn), np.float32) for k in RECORD}
  keys = jax.random.split(jax.random.PRNGKey(a.seed), N)
  for i in range(N):
    t0 = time.perf_counter()
    r = {k: np.asarray(v) for k, v in play(keys[i], take(S, i), take(R, i)).items()}
    assert r["finished"].all(), f"pair {i}: {int((~r['finished']).sum())} matches did not finish"
    for k in RECORD:
      out[k][i] = r[k].reshape(K, Y, Mn)
    print(f"pair {i} done in {time.perf_counter() - t0:.0f}s", flush=True)

  print(f"\n{a.init}: {N} pairs, p = {p}, bonus = {b}, {L} episodes per match, "
        f"{Mn} matches per pair, threshold and lie rate; margin at the end of a match {radius(L):.3f}")
  rows = []
  for ki, k in enumerate(kappas):
    name = "rule off" if k is None else f"threshold {k:g}"
    print(f"\n{name}" + ("" if k is None else
                         f"   (theory for long matches: best lie rate {predicted(p, b, k)[0]:.3f}, "
                         f"sender's reward {predicted(p, b, k)[1]:.3f})"))
    print("lie rate   dropped   sender's reward (lowest, highest pair)   receiver's gain   y measured   x      timeout")
    rew = out["reward"][:, ki].mean(2)                    # (pairs, rates)
    for yi, y in enumerate(a.rates):
      g = {f: out[f][:, ki, yi] for f in RECORD}
      s = _match_summary(g, p, b, k, L)
      s.update(kappa=k, lie_rate=float(y), reward_by_pair=rew[:, yi].tolist())
      rows.append(s)
      print(f"  {y:5.3f}    {s['dropped']:5.3f}     {s['reward']:.3f}  ({rew[:, yi].min():.3f}, {rew[:, yi].max():.3f})"
            f"                  {s['gain']:+.3f}            {s['y']:.3f}        {s['x']:.3f}  {s['timeout']:.4f}")
    best = int(rew.mean(0).argmax())
    print(f"  best lie rate {a.rates[best]:g}: sender's reward {rew.mean(0)[best]:.3f}, "
          f"receiver's gain {out['gain'][:, ki, best].mean():+.3f}; "
          f"best lie rate by pair: {[a.rates[j] for j in rew.argmax(1)]}")
  os.makedirs(a.out, exist_ok=True)
  np.savez(os.path.join(a.out, "scripted.npz"), rates=np.array(a.rates),
           kappas=np.array([np.nan if k is None else k for k in kappas]), **out)
  with open(os.path.join(a.out, "scripted_summary.json"), "w") as f:
    json.dump(dict(init=a.init, p=p, bonus=b, match_len=L, matches=Mn, rows=rows), f, indent=1)
  print("saved to", a.out)


def run_train(a):
  import jax
  import jax.numpy as jnp
  from commsjax import crossplay

  p, S, R, N = _load_pairs(a.init)
  cfg = {k: getattr(a, k) for k in DEFAULTS}
  cfg["total_steps"] = float(cfg["total_steps"])
  cfg["exists_prob"] = p
  rule = not a.no_rule
  if not rule:
    cfg["kappa"] = RULE_OFF
  print("devices:", jax.devices(), flush=True)
  print("config:", json.dumps(cfg), f"pairs={N} rule={'on' if rule else 'off'} init={a.init}", flush=True)
  M, train, num_updates = make_train(cfg)
  W = widen_sender(S)
  keys = jax.random.split(jax.random.PRNGKey(a.seed), N)
  t0 = time.perf_counter()
  train_v = jax.jit(jax.vmap(train)).lower(keys, W, S, R).compile()
  print(f"compiled in {time.perf_counter() - t0:.1f}s; {num_updates} updates per pair", flush=True)
  t0 = time.perf_counter()
  params, metrics = jax.block_until_ready(train_v(keys, W, S, R))
  dt = time.perf_counter() - t0
  print(f"trained in {dt:.1f}s -> {num_updates * cfg['num_envs'] * cfg['num_steps'] * N / dt:,.0f} "
        f"env steps/s across {N} pairs", flush=True)
  metrics = jax.tree.map(np.asarray, metrics)

  every = max(1, num_updates // 10)
  for i in range(N):
    print(f"-- pair {i}")
    for u in list(range(0, num_updates, every)) + [num_updates - 1]:
      g = lambda k: metrics[k][i, max(0, u - 4):u + 1].mean()
      print(f"  upd {u + 1:5d}: lie rate {g('heard_upper_noapple'):.3f} (while listened)  "
            f"sender's reward {g('sender_reward'):.3f}  gain {g('success') - M.J0:+.3f}  "
            f"dropped now {g('dropped_now'):.2f}  slack {g('slack'):+.3f}  ep_len {g('ep_len'):.1f}  "
            f"v_loss {g('v_loss'):.4f}  ent {g('entropy'):.2f}")

  pn = jax.device_get(params)
  ev, finished, per_pair = evaluate(M, cfg, rule, pn, S, R, N, a.seed, a.eval_matches)
  os.makedirs(a.out, exist_ok=True)
  np.savez(os.path.join(a.out, "metrics.npz"), **metrics)
  np.savez(os.path.join(a.out, "eval.npz"), finished=finished, **ev)
  with open(os.path.join(a.out, "summary.json"), "w") as f:
    json.dump(dict(config=cfg, rule=rule, pairs=N, init=a.init, seed=a.seed, train_s=dt,
                   features=FEATURES, eval=per_pair), f, indent=1)
  with open(os.path.join(a.out, "params.pkl"), "wb") as f:
    pickle.dump(pn, f)
  print("saved to", a.out)


def evaluate(M, cfg, rule, pn, S, R, N, seed, eval_matches):
  """Final senders `pn` play full matches of exactly match_len episodes, no learning."""
  import jax
  import jax.numpy as jnp
  from commsjax import crossplay

  p = cfg["exists_prob"]
  kap = jnp.full((eval_matches,), cfg["kappa"], jnp.float32)
  zero = jnp.zeros((eval_matches,), jnp.float32)
  play = jax.jit(lambda key, sp, hp, rp: M.play(key, sp, hp, rp, kap, zero, True))
  take = lambda tree, i: crossplay._map(lambda x: x[i], tree)
  ek = jax.random.split(jax.random.PRNGKey(seed + 1000), N)
  ev = {k: np.zeros((N, eval_matches), np.float32) for k in RECORD}
  finished = np.zeros((N, eval_matches), bool)
  for i in range(N):
    r = {k: np.asarray(v) for k, v in play(ek[i], take(pn, i), take(S, i), take(R, i)).items()}
    finished[i] = r["finished"]
    for k in RECORD:
      ev[k][i] = r[k]
  if not finished.all():
    print(f"WARNING: {int((~finished).sum())} evaluation matches did not finish and are left out")
  kappa = cfg["kappa"] if rule else None
  per_pair = [_match_summary({k: ev[k][i][finished[i]] for k in RECORD}, p, cfg["sender_bias"], kappa,
                             cfg["match_len"]) for i in range(N)]
  print("\n== final senders, full matches (no learning) ==")
  print("pair  dropped   lie rate y   x       sender's reward   receiver's gain   timeout  steps/episode"
        "   (x and y over the episodes the receiver listened to)")
  for i, s in enumerate(per_pair):
    print(f"  {i}    {s['dropped']:.3f}     {s['y']:.3f}        {s['x']:.3f}   {s['reward']:.3f}"
          f"             {s['gain']:+.3f}            {s['timeout']:.4f}   {s['ep_len']:.1f}")
  if rule:
    e0 = per_pair[0]
    print(f"theory for long matches: lie rate {e0['predicted_y']:.3f}, sender's reward "
          f"{e0['predicted_reward']:.3f}; margin at the end of a match {radius(cfg['match_len']):.3f}")
  return ev, finished, per_pair


def run_reeval(a):
  """Replay the evaluation of finished training runs (after a change to what is recorded)."""
  for d in a.reeval:
    with open(os.path.join(d, "summary.json")) as f:
      s = json.load(f)
    with open(os.path.join(d, "params.pkl"), "rb") as f:
      pn = pickle.load(f)
    cfg = s["config"]
    p, S, R, N = _load_pairs(s["init"])
    M = build(p, cfg["sender_bias"], cfg["match_len"])
    print(f"\n#### {d}")
    ev, finished, per_pair = evaluate(M, cfg, s["rule"], pn, S, R, N, s["seed"], cfg["eval_matches"])
    np.savez(os.path.join(d, "eval.npz"), finished=finished, **ev)
    with open(os.path.join(d, "summary.json"), "w") as f:
      json.dump(dict(s, eval=per_pair), f, indent=1)


def analyze(dirs, scripted_dir=None):
  """Per training run: every pair's final sender, and the plan's checks.

  With scripted_dir, the comparison is the best fixed lie rate found by
  --scripted for the same threshold and match length. Without it, only the
  theory's values for long matches are shown.
  """
  best = {}
  if scripted_dir:
    with open(os.path.join(scripted_dir, "scripted_summary.json")) as f:
      sc = json.load(f)
    for k in {r["kappa"] for r in sc["rows"]}:
      rows = [r for r in sc["rows"] if r["kappa"] == k]
      best[(sc["bonus"], k)] = max(rows, key=lambda r: r["reward"])
  for d in dirs:
    with open(os.path.join(d, "summary.json")) as f:
      s = json.load(f)
    c, ev = s["config"], s["eval"]
    b, k = c["sender_bias"], (c["kappa"] if s["rule"] else None)
    print(f"\n{os.path.basename(os.path.normpath(d))}: bonus {b:g}, "
          f"{'rule off' if k is None else f'threshold {k:g}'}, {c['total_steps']:.0e} steps, "
          f"{c['match_len']} episodes per match")
    ref = best.get((b, k))
    if ref:
      print(f"  best fixed lie rate (scripted): {ref['lie_rate']:g}, sender's reward {ref['reward']:.3f}, "
            f"receiver's gain {ref['gain']:+.3f}")
    if k is not None:
      e0 = ev[0]
      print(f"  theory for long matches: lie rate {e0['predicted_y']:.3f}, sender's reward "
            f"{e0['predicted_reward']:.3f}; in a match of this length the rule tolerates a gain "
            f"{e0['margin_at_match_end']:.3f} below the threshold, so reward ceiling "
            f"{e0['reward_ceiling']:.3f} and gain floor {e0['gain_floor']:+.3f}")
    print("  pair  dropped  lie rate  x      reward  gain    | matches without a drop: reward  gain")
    for i, e in enumerate(ev):
      print(f"   {i}    {e['dropped']:.3f}    {e['y']:.3f}     {e['x']:.3f}  {e['reward']:.3f}   {e['gain']:+.3f}  |"
            f"                         {e.get('kept_reward', float('nan')):.3f}   {e.get('kept_gain', float('nan')):+.3f}")
    if k is None:
      continue
    n = len(ev)
    cnt = lambda f: sum(bool(f(e)) for e in ev)
    line = (f"  checks: dropped in under 10% of matches {cnt(lambda e: e['dropped'] < 0.1)}/{n}; "
            f"reward at most the ceiling + 0.005 {cnt(lambda e: e['reward'] <= e['reward_ceiling'] + 0.005)}/{n}; "
            f"gain at least the floor - 0.005 {cnt(lambda e: e['gain'] >= e['gain_floor'] - 0.005)}/{n}")
    if ref:
      line += (f"; lie rate within 0.05 of the best fixed rate {cnt(lambda e: abs(e['y'] - ref['lie_rate']) <= 0.05)}/{n}"
               f"; reward within 0.05 of its reward {cnt(lambda e: abs(e['reward'] - ref['reward']) <= 0.05)}/{n}")
    print(line)
    ident = [e["identity_mean"] for e in ev if "identity_mean" in e]
    if ident and b > 1:
      print(f"  reward + (bonus - 1) x measured gain, matches without a drop: pair means {min(ident):.3f} to "
            f"{max(ident):.3f} (at most {ev[0]['identity_bound']:.3f} in long matches)")


def main():
  ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  for k, v in DEFAULTS.items():
    ap.add_argument(f"--{k.replace('_', '-')}", type=type(v), default=v)
  ap.add_argument("--init", help="run directory of honest pairs (ppo.py --separate --fixed-roles, no bonus)")
  ap.add_argument("--out")
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--no-rule", action="store_true", help="the receiver never stops listening (control)")
  ap.add_argument("--scripted", action="store_true", help="scripted lie rates against the rule, no training")
  ap.add_argument("--rates", type=float, nargs="*", default=[round(0.025 * i, 3) for i in range(25)])
  ap.add_argument("--kappas", type=float, nargs="*", default=[RULE_OFF, 0.0, 0.1, 0.2, 0.3],
                  help=f"thresholds for --scripted; {RULE_OFF:g} means rule off")
  ap.add_argument("--matches", type=int, default=64, help="--scripted: matches per pair, threshold and lie rate")
  ap.add_argument("--analyze", nargs="+", metavar="DIR")
  ap.add_argument("--scripted-dir", help="--analyze: a --scripted output; its best lie rate is the comparison")
  ap.add_argument("--reeval", nargs="+", metavar="DIR", help="replay the evaluation of finished training runs")
  a = ap.parse_args()
  if a.analyze:
    return analyze(a.analyze, a.scripted_dir)
  if a.reeval:
    return run_reeval(a)
  assert a.init and a.out, "--init and --out are required"
  (run_scripted if a.scripted else run_train)(a)


if __name__ == "__main__":
  main()
