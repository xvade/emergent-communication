"""A sender with a reason to lie and a receiver that models it, both learning.

This is experiment E3d in agents/docs/experiment_plan.md. In match.py the
receiver follows a hand-written rule and the sender learns; in trust.py the
receiver learns and the senders do not. Here both learn at the same time,
and the receiver keeps a model of the sender.

A match is a series of about `--match-len` episodes between one sender and
one receiver. After every episode the receiver knows two things about it:
the apple state (its reward and its pad reveal it) and the sender's message.
"Message" here is one bit per episode: 1 if the sender pressed COMMUNICATE at
any step of the episode. Which value means "apple" differs between pairs.

The receiver has three parts.
1. History. Counts of (apple state, message) over the match so far, kept at
   three timescales: the whole match, and with half-lives of 500 and of 50
   episodes. Counted in every episode, also while the receiver ignores.
2. Sender model. A small network from those counts to the sender's strategy:
   the probability of message 1 with and without an apple. It is trained to
   predict the message the sender then sends (cross-entropy), with its own
   optimizer. Bayes' rule turns its output into the receiver's belief: the
   probability of an apple given each message.
3. Choice. Before each episode the receiver chooses to listen or to ignore,
   from the counts and the beliefs (no gradient flows from this choice into
   the sender model). It is trained with PPO on the receiver's reward. As in
   trust.py, the receiver's movement is the frozen network of an honest pair:
   listening shows it the sender's bit, ignoring shows it the bit an honest
   sender produces without an apple, so it picks the lower pad.

The sender is the gridworld network of the honest pair, trained with PPO. It
earns the shared reward plus `--sender-bias` whenever the receiver picks the
upper pad. Unless `--blind-sender` is given, it also sees six numbers about
its standing with the receiver (SENDER_FEATURES): whether the receiver
listens in this episode, the probability with which it chose to, the same on
a wider scale, the share of recent episodes it listened to, and how often
the sender sent message 1 without an apple (recently, and in the match). The
weights for these inputs start at zero.

Training order. For the first `--warmup` share of the updates the learning
sender is not used: every match is played by the honest sender made to lie at
a fixed rate drawn uniformly from [0, 1] (as in trust.py), and only the
receiver's model and choice are trained. After that the learning sender
plays, and all three networks are updated every round. A share
`--scripted-share` of the parallel matches keeps the scripted senders to the
end, so that the receiver keeps meeting other lie rates.

Discounts. The receiver decides once per episode and discounts by
`--gamma-r` per episode (0.998, about 500 episodes ahead). The sender acts
every step and discounts by `--gamma-s` per step (0.999, about 300 episodes
ahead; match.py used 0.99). Nothing is cut off at the end of an episode or a
match. Match lengths are drawn between half and one and a half times
`--match-len`.

Where this departs from the algorithm it implements (see the plan):
* the receiver chooses listen or ignore before the message, not an action
  after it. With two messages and two pads these are the same choices,
  except that the receiver cannot invert the message or always go up;
* the history is summarised by counts at three timescales, not by a learned
  encoder;
* the sender model is trained on the episodes just played, not from a
  replay buffer;
* the warm-up, and the scripted share.

  python -m commsjax.joint --init RUN_DIR --out DIR [--blind-sender] [--scripted-share 0]
  python -m commsjax.joint --init RUN_DIR --out DIR --warmup 1 --choice-inputs credibility   # experiment E3e
  python -m commsjax.joint --test --init RUN_DIR        # checks, a few minutes
  python -m commsjax.joint --analyze DIR [DIR ...]      # tables again (numpy only)

RUN_DIR is a `ppo.py --separate --fixed-roles --exists-prob P` run without a
bonus; one sender and receiver are trained per pair, in parallel.

After training, per pair: the final sender and receiver play matches of
exactly `--match-len` episodes (the receiver sampling its choice as in
training, and again taking its most likely choice), and the final receiver
plays scripted lie rates 0, 0.05, ..., 1 with its most likely choice.

Saved in DIR: metrics.npz (per update), eval.npz (per match), summary.json,
params.pkl (sender, choice and model networks).
"""
import argparse
import json
import os
import pickle
import time

import numpy as np

from commsjax import match, trust

SENDER_FEATURES = ("listening", "listen_prob", "listen_logit", "listened_recently", "msg1_noapple_recent",
                   "msg1_noapple_match")
HALF_LIVES = (None, 500, 50)                   # episodes; None = the whole match
EVAL_RATES = trust.EVAL_RATES
KEEP = ("y", "y_listened", "x_listened", "gain", "reward", "listened", "episodes", "c00", "c01", "c10", "c11",
        "est0", "est1", "cred")
# What the listen-or-ignore choice may see (`--choice-inputs`). The sender model
# is trained and recorded in every case; only the choice's inputs change.
CHOICE_INPUTS = dict(
    both="the counts and the model's beliefs",
    model="only the model's output (its estimate of the sender's strategy, the beliefs, and the two numbers below)",
    credibility="only the credibility: the model's estimate of the receiver's own gain from listening (Delta)",
    voi="only the model's estimate of the value of the sender's messages to a best-responding receiver (VoI)",
    counts="only the counts",
    none="nothing (no history; a receiver with a plain costless message)")
DEFAULTS = dict(total_steps=1.25e8, warmup=0.2, scripted_share=0.25, num_envs=512, num_steps=128, lr=3e-4,
                model_lr=1e-3, update_epochs=4, num_minibatches=8, gamma_s=0.999, gamma_r=0.998, gae_lambda=0.95,
                clip=0.2, ent_coef=0.01, vf_coef=0.5, max_grad_norm=0.5, sender_bias=2.0, match_len=2000,
                eval_matches=128)


def bayes(p, q0, q1):
  """q0, q1: probability of message 1 without / with an apple. Returns the
  probability of an apple given message 1 and given message 0, and the gain
  of a receiver that picks the best pad for each message (numpy or jax)."""
  pm1 = p * q1 + (1 - p) * q0
  b1 = p * q1 / (pm1 + 1e-8)
  b0 = p * (1 - q1) / (1 - pm1 + 1e-8)
  mx = lambda a, b: (a + b + abs(a - b)) / 2
  voi = mx(p * q1, (1 - p) * q0) + mx(p * (1 - q1), (1 - p) * (1 - q0)) - max(p, 1 - p)
  return b1, b0, voi, pm1


def reliance_gain(p, q0, q1, r0, r1):
  """The receiver's estimate of its reliance gain (Delta in the theory): its
  success rate if it listens, minus its success rate without messages.
  q0, q1: estimated probability of message 1 without / with an apple.
  r0, r1: probability that the listening receiver picks the upper pad after
  message 0 / 1. Unlike the gain in `bayes`, this can be negative."""
  with_apple = q1 * r1 + (1 - q1) * r0                   # picks the upper pad
  without = q0 * (1 - r1) + (1 - q0) * (1 - r0)          # picks the lower pad
  return p * with_apple + (1 - p) * without - max(p, 1 - p)


def build(p, b, match_len, blind=False, choice_inputs="both", rule=None, rule_on="credibility", message="any"):
  """rule: None for the learned listen-or-ignore choice, or (threshold, final)
  for the credibility rule: listen while credibility plus margin is at least
  the threshold. final: once the receiver ignores, it ignores to the end of
  the match (as the rule of match.py does); otherwise it listens again when
  the credibility recovers.
  rule_on: what the rule compares with the threshold. "credibility": the
  model's estimate. "measured": the receiver's success rate in the episodes
  of this match it listened to, minus its success rate without messages,
  with the margin counted over those episodes; this is the rule of match.py.
  "critic": the output of the receiver's critic, a network trained on the
  receiver's reward to predict its gain in an episode it listens to
  (success minus the success rate without messages) from its inputs; no
  discount, no sender model. Use it with choice_inputs="counts", so that
  the critic sees the same counts as the sender model and nothing else.
  message: how an episode's message is recorded. "any": 1 if the sender
  pressed COMMUNICATE at any step. "last": 1 if it pressed COMMUNICATE in the
  step before the episode ended, which is the bit the receiver saw when it
  made its final move."""
  import flax.linen as nn
  import jax
  import jax.numpy as jnp
  from types import SimpleNamespace
  from commsjax.toy_env import COMM

  M = match.build(p, b, match_len)
  J0, L = M.J0, match_len
  f32 = jnp.float32
  DEC = jnp.asarray([1.0 if h is None else 0.5 ** (1.0 / h) for h in HALF_LIVES], f32)

  class Choice(nn.Module):
    @nn.compact
    def __call__(self, x):
      h = nn.tanh(nn.Dense(64)(x))
      h = nn.tanh(nn.Dense(64)(h))
      return nn.Dense(2)(h), nn.Dense(1)(h)[..., 0]      # logits (ignore, listen), value

  class Model(nn.Module):
    @nn.compact
    def __call__(self, x):
      h = nn.tanh(nn.Dense(32)(x))
      h = nn.tanh(nn.Dense(32)(h))
      q = nn.Dense(2)(h)                                 # logits of message 1: without apple, with apple
      # The receiver's own response while it listens: logits of the upper pad after message 0 / 1.
      # It does not depend on the history, because the movement network is frozen.
      # (times 10, so that Adam's small steps reach a confident answer within about 50 updates)
      r = 10.0 * self.param("response", nn.initializers.zeros, (2,))
      return jnp.concatenate([q, jnp.broadcast_to(r, q.shape[:-1] + (2,))], -1)

  gate, model = Choice(), Model()
  ZDIM, FDIM = 4 * len(HALF_LIVES), 4 * len(HALF_LIVES) + 7
  # which of its inputs the choice network may use (the rest are zeroed); see CHOICE_INPUTS
  use_counts, use_model = choice_inputs in ("both", "counts"), choice_inputs in ("both", "model")
  mask = np.array([float(use_counts)] * ZDIM + [float(use_model)] * 7, np.float32)
  if choice_inputs == "voi":
    mask[ZDIM + 4] = 1.0
  if choice_inputs == "credibility":
    mask[ZDIM + 6] = 1.0

  def zin(cnt):
    """cnt (E, timescale, apple, message) -> (E, 12): per timescale and apple
    state, the share of message 1 and how much evidence there is."""
    tot = cnt.sum(-1)
    rate = (cnt[..., 1] + 0.5) / (tot + 1.0)
    return jnp.concatenate([rate.reshape(rate.shape[0], -1), (tot / (tot + 10.0)).reshape(rate.shape[0], -1)], -1)

  def pol_in(mp, cnt):
    z = zin(cnt)
    q = jax.nn.sigmoid(model.apply(mp, z))
    b1, b0, voi, pm1 = bayes(p, q[..., 0], q[..., 1])
    cred = reliance_gain(p, q[..., 0], q[..., 1], q[..., 2], q[..., 3])
    return jax.lax.stop_gradient(jnp.concatenate(
        [z, jnp.stack([q[..., 0], q[..., 1], b1, b0, voi / min(p, 1 - p), pm1, cred / min(p, 1 - p)], -1)], -1))

  def decide(gp, mp, key, cnt, greedy, off=None, heard=None):
    """off (E,) bool: the rule's state before this decision (False at the start of a match).
    heard: (number of episodes of this match listened to, successes among them), for rule_on="measured"."""
    f = pol_in(mp, cnt)
    logits, v = gate.apply(gp, f * mask)
    off = jnp.zeros(f.shape[:1], bool) if off is None else off
    if rule is not None:
      kappa, final = rule
      n = jnp.maximum(cnt[:, 0].sum((-1, -2)), 1.0)      # episodes of this match so far
      margin = jnp.sqrt(jnp.log(jnp.pi ** 2 * n ** 2 / (3 * 0.05)) / (2 * n))    # match.radius
      slack = f[:, ZDIM + 6] * min(p, 1 - p) + margin - kappa
      if rule_on == "measured":
        hn, hs = (jnp.zeros_like(n), jnp.zeros_like(n)) if heard is None else heard
        m_n = jnp.maximum(hn, 1.0)
        slack = jnp.where(hn > 0, hs / m_n - J0 + jnp.sqrt(jnp.log(jnp.pi ** 2 * m_n ** 2 / (3 * 0.05)) / (2 * m_n)) - kappa, 1.0)
      if rule_on == "critic":
        slack = v + margin - kappa
      off = (off | (slack < 0)) if final else slack < 0
      return dict(listen=~off, logp=jnp.zeros_like(v), v=v, f=f, pl=(~off).astype(f32),
                  lg=8.0 * jnp.clip(slack, -1.0, 1.0), off=off)
    a = jnp.where(greedy, jnp.argmax(logits, -1), jax.random.categorical(key, logits))
    ls = jax.nn.log_softmax(logits)
    logp = jnp.take_along_axis(ls, a[..., None], -1)[..., 0]
    return dict(listen=a == 1, logp=logp, v=v, f=f, pl=jnp.exp(ls[..., 1]), lg=logits[..., 1] - logits[..., 0], off=off)

  def sender_obs(c):
    z = c["f"]
    sf = jnp.stack([c["listen"].astype(f32), c["pl"], jnp.clip(c["lg"] / 8.0, -1.0, 1.0), c["lshare"],
                    z[:, 4], z[:, 0]], -1) * (0.0 if blind else 1.0)
    o = c["obs"][:, 0]
    return jnp.concatenate([o, jnp.broadcast_to(sf[:, None, None, :], o.shape[:3] + sf.shape[-1:])], -1)

  def start(key, E, mode, gp, mp, greedy, rate=None):
    k0, k1, k2, k3 = jax.random.split(key, 4)
    if rate is None:
      rate = jax.random.uniform(k0, (E,))
    obs, st = jax.vmap(M.env.reset)(jax.random.split(k1, E))
    ms = M.new_match(k2, E, rate, mode)
    cnt = jnp.zeros((E, len(HALF_LIVES), 2, 2), f32)
    d = decide(gp, mp, k3, cnt, greedy)
    return dict(d, obs=obs, st=st, ms=ms, rate=rate, cnt=cnt, said=jnp.zeros((E,), bool), last=jnp.zeros((E,), bool),
                lshare=jnp.ones((E,), f32))

  def step(key, c, sp, hp, rp, gp, mp, scripted, greedy, mode, redraw):
    """One step of E parallel matches. scripted (E,) bool: the sender is the
    honest sender lying at c['rate'], not the learner `sp`. Returns the new
    carry and a row; where row['done'] it describes the episode that ended."""
    E = c["listen"].shape[0]
    k_a, k_h, k_s, k_r, k_l, k_d = jax.random.split(key, 6)
    so = sender_obs(c)
    pi, v_s = M.net.apply(sp, so)
    a_learn = pi.sample(seed=k_a)
    a_script = M.sample(hp, M.honest_view(c["st"], c["st"].apple | c["ms"]["lie"]), k_h)
    a = jnp.where(scripted, a_script, a_learn)
    ms = dict(c["ms"], dropped=~c["listen"])             # match.py's flag for "ignore the sender"
    obs, st, m, r_s, rec, epi = M.step(k_s, c["obs"], c["st"], ms, a, hp, rp, match.RULE_OFF, c["rate"], mode)
    done, end = epi["done"] > 0, rec["end"]
    # The message is taken from the sender's own actions: M.step replaces them when the receiver ignores.
    msg = c["last"] if message == "last" else c["said"] | (a == COMM)
    oh = jax.nn.one_hot(epi["apple"].astype(jnp.int32), 2)[:, :, None] * jax.nn.one_hot(msg.astype(jnp.int32), 2)[:, None, :]
    cnt = jnp.where(done[:, None, None, None], c["cnt"] * DEC[None, :, None, None] + oh[:, None], c["cnt"])
    whole = cnt[:, 0]                                    # this match's counts, with the episode that just ended
    cnt = jnp.where(end[:, None, None, None], 0.0, cnt)
    lshare = jnp.where(done, 0.95 * c["lshare"] + 0.05 * c["listen"], c["lshare"])
    lshare = jnp.where(end, 1.0, lshare)
    rate = jnp.where(end, jax.random.uniform(k_r, (E,)), c["rate"]) if redraw else c["rate"]
    m = dict(m, lie=jnp.where(end, jax.random.bernoulli(k_l, rate, (E,)), m["lie"]))
    d = decide(gp, mp, k_d, cnt, greedy, c["off"] & ~end, (m["n"], m["s"]))   # the choice for the next episode
    row = dict(
        # receiver: the decision that governed the episode that ended
        f=c["f"], act=c["listen"], logp=c["logp"], v=c["v"], v_next=d["v"], done=epi["done"],
        success=epi["success"], apple=epi["apple"], upper=epi["upper"], msg=msg.astype(f32),
        # sender: this step
        so=so, a=a_learn, logp_s=pi.log_prob(a_learn), v_s=v_s, r_s=r_s, pressed=(a == COMM).astype(f32),
        scripted=scripted, rate=c["rate"], end=end, cnt_after=cnt, f_after=d["f"],
        # the match, valid where end
        y=rec["y"], y_listened=rec["y_listened"], x_listened=rec["x_listened"], gain=rec["gain"],
        reward=rec["reward"], listened=rec["listened"], episodes=rec["episodes"],
        c00=whole[:, 0, 0], c01=whole[:, 0, 1], c10=whole[:, 1, 0], c11=whole[:, 1, 1],
        est0=c["f"][:, ZDIM], est1=c["f"][:, ZDIM + 1], cred=c["f"][:, ZDIM + 6] * min(p, 1 - p))
    pick = lambda new, old: jnp.where(done.reshape((E,) + (1,) * (new.ndim - 1)), new, old)
    new = {k: pick(d[k], c[k]) for k in d}
    return dict(new, obs=obs, st=st, ms=m, rate=rate, cnt=cnt, said=msg & ~done, last=(a == COMM) & ~done,
                lshare=lshare), row

  return SimpleNamespace(M=M, gate=gate, model=model, J0=J0, L=L, FDIM=FDIM, ZDIM=ZDIM, mask=mask, rule=rule, zin=zin, pol_in=pol_in,
                         decide=decide, sender_obs=sender_obs, start=start, step=step)


def make_train(cfg, p, blind, choice_inputs="both", rule=None, rule_on="credibility", message="any",
               freeze_model=False):
  """freeze_model: stop training the sender model when the warm-up ends."""
  import jax
  import jax.numpy as jnp
  import optax

  G = build(p, cfg["sender_bias"], cfg["match_len"], blind, choice_inputs, rule, rule_on, message)
  M = G.M
  E, T = cfg["num_envs"], cfg["num_steps"]
  gs, gr, lam = cfg["gamma_s"], cfg["gamma_r"], cfg["gae_lambda"]
  num_updates = int(cfg["total_steps"] // (E * T))
  warm_updates = int(round(cfg["warmup"] * num_updates))
  fixed_scripted = jnp.arange(E) < int(round(cfg["scripted_share"] * E))
  ppo_tx = lambda lr: optax.chain(optax.clip_by_global_norm(cfg["max_grad_norm"]), optax.adam(lr, eps=1e-5))
  tx_s, tx_g, tx_m = ppo_tx(cfg["lr"]), ppo_tx(cfg["lr"]), optax.adam(cfg["model_lr"])
  nmb = cfg["num_minibatches"]
  wmean = lambda x, w: (x * w).sum() / jnp.maximum(w.sum(), 1.0)

  def ppo_loss(apply):
    def loss(params, b):
      o, a, lp0, ad, rt, mk = b
      lp, v, ent = apply(params, o, a)
      ratio = jnp.exp(lp - lp0)
      mu = wmean(ad, mk)
      ad = (ad - mu) / (jnp.sqrt(wmean((ad - mu) ** 2, mk)) + 1e-8)     # over the rows that count
      pg = -wmean(jnp.minimum(ratio * ad, jnp.clip(ratio, 1 - cfg["clip"], 1 + cfg["clip"]) * ad), mk)
      vl = 0.5 * wmean((v - rt) ** 2, mk)
      e = wmean(ent, mk)
      return pg + cfg["vf_coef"] * vl - cfg["ent_coef"] * e, (pg, vl, e)
    return loss

  def sender_apply(params, o, a):
    pi, v = M.net.apply(params, o)
    return pi.log_prob(a), v, pi.entropy()

  def gate_apply(params, f, a):
    logits, v = G.gate.apply(params, f * G.mask)
    ls = jax.nn.log_softmax(logits)
    return jnp.take_along_axis(ls, a[..., None], -1)[..., 0], v, -(jnp.exp(ls) * ls).sum(-1)

  def critic_loss(params, b):
    """Squared error of the critic against the gain of each listened episode."""
    f, target, w = b
    _, v = G.gate.apply(params, f * G.mask)
    l = 0.5 * wmean((v - target) ** 2, w)
    return l, (l,)

  def model_loss(params, b):
    z, apple, msg, mk, upper, heard = b
    lg = G.model.apply(params, z)
    l = jnp.where(apple > 0, lg[..., 1], lg[..., 0])
    ce = wmean(jax.nn.softplus(l) - msg * l, mk)
    r = jnp.where(msg > 0, lg[..., 3], lg[..., 2])       # the receiver's own response, from listened episodes
    ce_r = wmean(jax.nn.softplus(r) - upper * r, mk * heard)
    return ce + ce_r, (ce,)

  def fit(tx, loss_fn, params, opt, batch, rng, epochs):
    n = batch[0].shape[0]
    mb = n // nmb

    def epoch(carry, _):
      p_, o_s, rng = carry
      rng, k = jax.random.split(rng)
      perm = jax.random.permutation(k, n)[: mb * nmb]
      shuf = jax.tree.map(lambda x: x[perm].reshape((nmb, mb) + x.shape[1:]), batch)

      def minibatch(c, b):
        p_, o_s = c
        (l, aux), gr_ = jax.value_and_grad(loss_fn, has_aux=True)(p_, b)
        upd, o_s = tx.update(gr_, o_s, p_)
        return (optax.apply_updates(p_, upd), o_s), jnp.stack([l, *aux])

      (p_, o_s), losses = jax.lax.scan(minibatch, (p_, o_s), shuf)
      return (p_, o_s, rng), losses.mean(0)

    (params, opt, _), losses = jax.lax.scan(epoch, (params, opt, rng), None, epochs)
    return params, opt, losses.mean(0)

  def train(rng, sp, hp, rp):
    """One pair. sp: the widened honest sender (the learner's start); hp: the
    honest sender and rp: the receiver's movement network, never updated."""
    rng, k_g, k_m, k_c = jax.random.split(rng, 4)
    gp = G.gate.init(k_g, jnp.zeros((1, G.FDIM)))
    mp = G.model.init(k_m, jnp.zeros((1, G.ZDIM)))
    opts = (tx_s.init(sp), tx_g.init(gp), tx_m.init(mp))
    sample = jnp.zeros((E,), bool)
    c = G.start(k_c, E, "stagger", gp, mp, sample)

    def update(carry, _):
      sp, gp, mp, opts, c, rng, n_upd = carry
      warm = n_upd < warm_updates
      scripted = warm | fixed_scripted
      rng, k_roll, k1, k2, k3 = jax.random.split(rng, 5)
      c, tr = jax.lax.scan(lambda c, k: G.step(k, c, sp, hp, rp, gp, mp, scripted, sample, "vary", True),
                           c, jax.random.split(k_roll, T))
      flat = lambda x: x.reshape((T * E,) + x.shape[2:])
      mk = tr["done"]
      learn = 1.0 - tr["scripted"].astype(jnp.float32)          # (T, E): the learning sender acted

      # sender: every step, nothing ends
      _, last_v = M.net.apply(sp, G.sender_obs(c))
      def f(cy, x):
        adv, nv = cy
        r, v = x
        adv = r + gs * nv - v + gs * lam * adv
        return (adv, v), adv
      _, adv_s = jax.lax.scan(f, (jnp.zeros_like(last_v), last_v), (tr["r_s"] * (1 - gs), tr["v_s"]), reverse=True)
      batch = tuple(flat(x) for x in (tr["so"], tr["a"], tr["logp_s"], adv_s, adv_s + tr["v_s"], learn))
      sp_new, opt_s, ls_s = fit(tx_s, ppo_loss(sender_apply), sp, opts[0], batch, k1, cfg["update_epochs"])
      keep = lambda old, new: jax.tree.map(lambda a, b: jnp.where(warm, a, b), old, new)
      sp_new, opt_s = keep(sp, sp_new), keep(opts[0], opt_s)    # no sender update during the warm-up

      # receiver's choice: one decision per episode
      adv_r = trust.gae((tr["success"] - G.J0) * (1 - gr), tr["v"], tr["v_next"], mk, gr, lam)
      batch = tuple(flat(x) for x in (tr["f"], tr["act"].astype(jnp.int32), tr["logp"], adv_r, adv_r + tr["v"], mk))
      gp_new, opt_g, ls_g = fit(tx_g, ppo_loss(gate_apply), gp, opts[1], batch, k2, cfg["update_epochs"])
      if G.rule is not None:                                    # the rule decides; the choice network is not used
        gp_new, opt_g = gp, opts[1]
      if G.rule is not None and rule_on == "critic":            # except its value output, trained as the critic
        cbatch = tuple(flat(x) for x in (tr["f"], tr["success"] - G.J0, mk * tr["act"].astype(jnp.float32)))
        gp_new, opt_g, ls_c = fit(tx_g, critic_loss, gp, opts[1], cbatch, k2, cfg["update_epochs"])
        ls_g = ls_g.at[2].set(ls_c[0])                          # reported as gate_v_loss

      # sender model: predict the message of each episode from the counts before it
      batch = tuple(flat(x) for x in (tr["f"][..., :G.ZDIM], tr["apple"], tr["msg"], mk, tr["upper"],
                                           tr["act"].astype(jnp.float32)))
      mp_new, opt_m, ls_m = fit(tx_m, model_loss, mp, opts[2], batch, k3, 1)
      if freeze_model:
        hold = lambda old, new: jax.tree.map(lambda a, b: jnp.where(warm, b, a), old, new)
        mp_new, opt_m = hold(mp, mp_new), hold(opts[2], opt_m)

      act = tr["act"].astype(jnp.float32)
      dl, ds = mk * learn, mk * (1 - learn)                     # episodes with the learner / a scripted sender
      no = 1 - tr["apple"]
      heard = dl * act
      end = tr["end"].astype(jnp.float32) * learn
      m = dict(
          update=n_upd + 1, warm=warm.astype(jnp.float32), episodes=dl.sum(),
          listen=wmean(act, dl), success=wmean(tr["success"], dl), gain=wmean(tr["success"], dl) - G.J0,
          sender_reward=(tr["r_s"] * learn).sum() / jnp.maximum(dl.sum(), 1.0),
          lie_listened=wmean(tr["upper"], heard * no), upper_apple_listened=wmean(tr["upper"], heard * tr["apple"]),
          msg1_noapple=wmean(tr["msg"], dl * no), msg1_apple=wmean(tr["msg"], dl * tr["apple"]),
          matches=end.sum(), match_gain=wmean(tr["gain"], end), match_reward=wmean(tr["reward"], end),
          # the scripted matches (all matches during the warm-up)
          s_listen=wmean(act, ds), s_listen_low=wmean(act, ds * (tr["rate"] < 0.3)),
          s_listen_high=wmean(act, ds * (tr["rate"] > 0.6)), s_gain=wmean(tr["success"], ds) - G.J0,
          model_ce=ls_m[0], sender_v_loss=ls_s[2], sender_entropy=ls_s[3], gate_v_loss=ls_g[2],
          gate_entropy=ls_g[3], sender_value=wmean(tr["v_s"], learn))
      return (sp_new, gp_new, mp_new, (opt_s, opt_g, opt_m), c, rng, n_upd + 1), m

    (sp, gp, mp, *_), metrics = jax.lax.scan(update, (sp, gp, mp, opts, c, rng, 0), None, num_updates)
    return (sp, gp, mp), metrics

  return G, train, num_updates, warm_updates


def evaluate(G, sp, gp, mp, hp, rp, seed, matches):
  """Matches of exactly L episodes. Groups: the learning sender with the
  receiver sampling its choice; the same with its most likely choice; the
  scripted lie rates in EVAL_RATES with its most likely choice. Returns a
  dict of arrays per group."""
  import jax
  import jax.numpy as jnp

  per = max(8, matches // 4)
  Y = len(EVAL_RATES)
  scripted = jnp.asarray(np.r_[np.zeros(2 * matches, bool), np.ones(Y * per, bool)])
  greedy = jnp.asarray(np.r_[np.zeros(matches, bool), np.ones(matches + Y * per, bool)])
  rate = jnp.asarray(np.r_[np.zeros(2 * matches), np.repeat(EVAL_RATES, per)], jnp.float32)
  E = rate.shape[0]

  def play(key, sp, gp, mp, hp, rp):
    k0, key = jax.random.split(key)
    c = G.start(k0, E, "fixed", gp, mp, greedy, rate)
    store = {k: jnp.zeros((E,), jnp.float32) for k in KEEP}

    def body(x):
      c, key, t, fin, store = x
      key, k = jax.random.split(key)
      c, row = G.step(k, c, sp, hp, rp, gp, mp, scripted, greedy, "fixed", False)
      first = row["end"] & ~fin
      store = {k_: jnp.where(first, row[k_], store[k_]) for k_ in KEEP}
      return c, key, t + 1, fin | row["end"], store

    x = jax.lax.while_loop(lambda x: (x[2] < 40 * G.L) & ~jnp.all(x[3]), body,
                           (c, key, 0, jnp.zeros((E,), bool), store))
    return dict(x[4], finished=x[3])

  r = {k: np.asarray(v) for k, v in jax.jit(play)(jax.random.PRNGKey(seed), sp, gp, mp, hp, rp).items()}
  out = {}
  for k, v in r.items():
    out["sampled_" + k], out["greedy_" + k] = v[:matches], v[matches:2 * matches]
    out["scripted_" + k] = v[2 * matches:].reshape(Y, per)
  return out


def run_test(a):
  """Checks on a short trace: scripted senders, untrained receiver networks."""
  import jax
  import jax.numpy as jnp
  from commsjax import crossplay

  p, S, R, N = match._load_pairs(a.init)
  take = lambda tree, i: crossplay._map(lambda x: x[i], tree)
  W = match.widen_sender(S, len(SENDER_FEATURES))
  b, L, E, T = 2.0, 60, 64, 2400
  G = build(p, b, L)
  gp = G.gate.init(jax.random.PRNGKey(0), jnp.zeros((1, G.FDIM)))
  mp = G.model.init(jax.random.PRNGKey(1), jnp.zeros((1, G.ZDIM)))
  dec = np.array([1.0 if h is None else 0.5 ** (1.0 / h) for h in HALF_LIVES])

  # Bayes' rule on an exact strategy: lie rate y, "apple" is message 1.
  for y in (0.0, 0.2, 3 / 7, 1.0):
    b1, b0, voi, _ = bayes(p, y, 1.0)
    assert abs(b1 - p / (p + (1 - p) * y)) < 1e-6 and abs(b0) < 1e-6 and abs(voi - max(p - (1 - p) * y, 0)) < 1e-6
    # the reliance gain of a receiver that follows the message, and of one that inverts it
    assert abs(reliance_gain(p, y, 1.0, 0.0, 1.0) - (p - (1 - p) * y)) < 1e-6
    assert abs(reliance_gain(p, y, 1.0, 1.0, 0.0) - ((1 - p) * y - max(p, 1 - p))) < 1e-6
  print("1 ok: Bayes' rule gives p / (p + (1 - p) y), and the best gain max(p - (1 - p) y, 0)")

  for i in range(min(N, 3)):
    hp, rp, sp = take(S, i), take(R, i), take(W, i)
    scripted, sample = jnp.ones((E,), bool), jnp.zeros((E,), bool)

    def run(key):
      c = G.start(key, E, "fixed", gp, mp, sample)
      return jax.lax.scan(lambda c, k: G.step(k, c, sp, hp, rp, gp, mp, scripted, sample, "fixed", True), c,
                          jax.random.split(jax.random.PRNGKey(3), T))[1]
    tr = {k: np.asarray(v) for k, v in jax.jit(run)(jax.random.PRNGKey(2 + i)).items()}
    for e in range(E):
      cnt = np.zeros((len(HALF_LIVES), 2, 2)); said = False; ep = 0
      for t in range(T):
        if t and not tr["done"][t - 1, e]:       # the choice holds for the whole episode
          assert tr["act"][t, e] == tr["act"][t - 1, e]
        said = said or tr["pressed"][t, e] > 0
        if not tr["done"][t, e]:
          assert tr["r_s"][t, e] == 0
          continue
        ep += 1
        assert tr["msg"][t, e] == float(said)
        # the sender's reward: the shared reward plus the bonus for the upper pad
        assert abs(tr["r_s"][t, e] - (tr["success"][t, e] + b * tr["upper"][t, e])) < 1e-6
        cnt = cnt * dec[:, None, None]
        cnt[:, int(tr["apple"][t, e]), int(said)] += 1
        if ep == L:
          assert tr["end"][t, e]
          got = [tr[k][t, e] for k in ("c00", "c01", "c10", "c11")]
          assert np.allclose(got, cnt[0].ravel()), (got, cnt[0])
          cnt[:] = 0; ep = 0
        assert np.allclose(tr["cnt_after"][t, e], cnt, atol=1e-3)
        said = False
    d = tr["done"] > 0
    ap, act, msg, up = tr["apple"] > 0, tr["act"], tr["msg"] > 0, tr["upper"] > 0
    q1, q0h, q0l = msg[d & ap].mean(), msg[d & ~ap & (tr["rate"] > 0.9)].mean(), msg[d & ~ap & (tr["rate"] < 0.1)].mean()
    conv = q1 > 0.5                              # which message this pair uses for "apple"
    li = d & act
    agree = (up[li] == (msg[li] == conv)).mean()
    mid = d & ~ap & (tr["rate"] > 0.4) & (tr["rate"] < 0.6)
    y_mid = (msg[mid] == conv).mean()
    ign_up = up[d & ~act].mean()
    print(f"pair {i}: message 1 with an apple {q1:.3f}; without an apple {q0h:.3f} at lie rates above 0.9, "
          f"{q0l:.3f} below 0.1; 'apple' message without an apple at lie rates 0.4-0.6: {y_mid:.3f}; "
          f"listened episodes where the pad matches the message {agree:.3f}; upper pad while ignoring {ign_up:.4f}")
    assert abs(q1 - conv) < 0.03, "the honest sender's message does not track the apple"
    assert abs(q0h - conv) < 0.1 and abs(q0l - (not conv)) < 0.1 and abs(y_mid - 0.5) < 0.06
    assert agree > 0.95 and ign_up < 0.05
  print("2 ok: counts, message, sender's reward match a plain replay; the message follows the lie rate; "
        "a listening receiver's pad matches the message")


def run_train(a):
  import jax
  from commsjax import crossplay

  p, S, R, N = match._load_pairs(a.init)
  cfg = {k: getattr(a, k) for k in DEFAULTS}
  cfg["total_steps"] = float(cfg["total_steps"])
  cfg["exists_prob"] = p
  rule = None if a.threshold is None else (a.threshold, not a.resume_listening)
  print("devices:", jax.devices(), f"rule (threshold, final)={rule} rule_on={a.rule_on} message={a.message}", flush=True)
  print("config:", json.dumps(cfg), f"pairs={N} blind_sender={a.blind_sender} choice_inputs={a.choice_inputs} init={a.init}", flush=True)
  G, train, num_updates, warm_updates = make_train(cfg, p, a.blind_sender, a.choice_inputs, rule, a.rule_on, a.message, a.freeze_model)
  W = match.widen_sender(S, len(SENDER_FEATURES))
  keys = jax.random.split(jax.random.PRNGKey(a.seed), N)
  t0 = time.perf_counter()
  train_v = jax.jit(jax.vmap(train)).lower(keys, W, S, R).compile()
  print(f"compiled in {time.perf_counter() - t0:.1f}s; {num_updates} updates per pair, the first "
        f"{warm_updates} with scripted senders only", flush=True)
  t0 = time.perf_counter()
  params, metrics = jax.block_until_ready(train_v(keys, W, S, R))
  dt = time.perf_counter() - t0
  print(f"trained in {dt:.1f}s", flush=True)
  metrics = jax.tree.map(np.asarray, metrics)
  pn = jax.device_get(params)

  take = lambda tree, i: crossplay._map(lambda x: x[i], tree)
  ev = {}
  for i in range(N):
    r = evaluate(G, take(pn[0], i), take(pn[1], i), take(pn[2], i), take(S, i), take(R, i), a.seed + 1000 + i,
                 a.eval_matches)
    for g in ("sampled", "greedy", "scripted"):
      assert r[g + "_finished"].all(), f"pair {i}: some {g} evaluation matches did not finish"
    for k, v in r.items():
      ev.setdefault(k, []).append(v)
  ev = {k: np.stack(v) for k, v in ev.items()}

  L, b = cfg["match_len"], cfg["sender_bias"]
  per_pair = []
  for i in range(N):
    sc = lambda k: ev["scripted_" + k][i]                          # [rate, match]
    hon = lambda k: sc(k)[0].sum()
    conv = bool(hon("c11") / max(hon("c10") + hon("c11"), 1) > 0.5)   # message that means "apple" for this pair
    def lie_msg(g):      # share of no-apple episodes with the "apple" message
      c0, c1 = ev[g + "_c00"][i].sum(-1), ev[g + "_c01"][i].sum(-1)
      return ((c1 if conv else c0) / np.maximum(c0 + c1, 1))
    est = lambda g: ev[g + ("_est0")][i] if conv else 1 - ev[g + "_est0"][i]
    d = dict(apple_message=int(conv))
    for g in ("sampled", "greedy"):
      d[g] = dict(listen=float(ev[g + "_listened"][i].mean() / L), lie_listened=float(ev[g + "_y_listened"][i].mean()),
                  lie_message=float(lie_msg(g)), gain=float(ev[g + "_gain"][i].mean()),
                  sender_reward=float(ev[g + "_reward"][i].mean()),
                  x_listened=float(ev[g + "_x_listened"][i].mean()), model_lie_rate=float(est(g).mean()),
                  ignored_any=float((ev[g + "_listened"][i] < L - 0.5).mean()),
                  credibility=float(ev[g + "_cred"][i].mean()))
    d["scripted"] = dict(listen=(sc("listened").mean(1) / L).tolist(), gain=sc("gain").mean(1).tolist(),
                         model_lie_rate=est("scripted").mean(1).tolist(), lie_message=lie_msg("scripted").tolist(),
                         credibility=sc("cred").mean(1).tolist())
    per_pair.append(d)
  every = max(1, num_updates // 50)
  hist = list(range(every - 1, num_updates, every))
  names = ("listen", "gain", "success", "sender_reward", "lie_listened", "msg1_noapple", "msg1_apple", "s_listen",
           "s_listen_low", "s_listen_high", "s_gain", "model_ce")
  # the swing of the success rate over the last 2e7 steps (5-update means), as in training_stability/
  tail = min(max(10, int(2e7 // (cfg["num_envs"] * cfg["num_steps"]))), num_updates - warm_updates)   # never the warm-up
  sm = lambda x: np.convolve(x, np.ones(5) / 5, mode="valid")
  swing = [float(np.ptp(sm(metrics["success"][i, -tail:]))) for i in range(N)]
  summary = dict(config=cfg, blind_sender=bool(a.blind_sender), choice_inputs=a.choice_inputs, rule=rule, rule_on=a.rule_on, message=a.message, freeze_model=bool(a.freeze_model), pairs=N, init=a.init, seed=a.seed, train_s=dt,
                 updates=num_updates, warm_updates=warm_updates, rates=EVAL_RATES.tolist(), eval=per_pair,
                 swing=swing, history=dict(update=[u + 1 for u in hist],
                                           **{k: metrics[k][:, hist].tolist() for k in names}))
  os.makedirs(a.out, exist_ok=True)
  np.savez(os.path.join(a.out, "metrics.npz"), **metrics)
  np.savez(os.path.join(a.out, "eval.npz"), rates=EVAL_RATES, **ev)
  with open(os.path.join(a.out, "summary.json"), "w") as f:
    json.dump(summary, f, indent=1)
  with open(os.path.join(a.out, "params.pkl"), "wb") as f:
    pickle.dump(dict(sender=pn[0], choice=pn[1], model=pn[2]), f)
  print("saved to", a.out)
  report(summary, a.out)


def outcome(e, swing):
  """The plan's labels for one pair (E3d), from the sampled evaluation."""
  if swing > 0.3:
    return "cycles"
  if e["listen"] < 0.1:
    return "ignored"
  if e["listen"] < 0.9:
    return "partly ignored"
  if e["lie_listened"] < 0.05:
    return "honest"
  if e["gain"] >= 0.02:
    return "held, receiver gains"
  return "held, no gain" if e["gain"] > -0.02 else "exploited"


def report(s, name):
  c, N, rates = s["config"], s["pairs"], np.array(s["rates"])
  p, b, h = c["exists_prob"], c["sender_bias"], s["history"]
  print(f"\n#### {name}: {N} pairs, {c['total_steps']:.3g} steps, bonus {b:g}, {c['match_len']} episodes per match, "
        f"sender {'sees only the apple' if s['blind_sender'] else 'sees its standing'}, scripted share "
        f"{c['scripted_share']:g}, scripted senders only until update {s['warm_updates']} of {s['updates']}, "
        f"the choice sees: {CHOICE_INPUTS[s.get('choice_inputs', 'both')]}")
  print(f"references per episode: honest sender earns {1 + b * p:.2f}, a sender that could commit {1 - p + 2 * p * b:.2f} "
        f"(lie rate {p / (1 - p):.3f}); listening to a lie rate y gains {p:g} - {1 - p:g} y")
  if s.get("rule"):
    k, final = s["rule"]
    w = float(match.radius(c["match_len"]))
    what = {"measured": "gain measured in the listened episodes (the rule of match.py)",
            "critic": "critic's estimate of the gain in a listened episode"}.get(s.get("rule_on"), "credibility")
    if s.get("freeze_model"):
      print("the sender model is not trained after the warm-up")
    print(f"message recorded as: COMMUNICATE pressed {'in the step before the episode ended' if s.get('message') == 'last' else 'at any step of the episode'}")
    print(f"rule: listen while {what} + margin >= {k:g}; "
          f"{'ignoring is final for the match' if final else 'listens again when the credibility recovers'}. "
          f"At the end of a match the margin is {w:.3f}: gain floor {k - w:+.3f}, lie rate at the floor {(p - k + w) / (1 - p):.3f}")
  m = lambda k, j: np.mean([x[j] for x in h[k]])
  print("training, mean over pairs. With the learning sender: share listened to, lie rate while listened to, "
        "receiver's gain, sender's reward | scripted matches: listened at lie rates < 0.3, > 0.6 | model's loss")
  for j, u in enumerate(h["update"]):
    if j % 5 == 4:
      print(f"  {u:6d}   {m('listen', j):.3f}  {m('lie_listened', j):.3f}  {m('gain', j):+.3f}  {m('sender_reward', j):.3f}"
            f"   |  {m('s_listen_low', j):.3f}  {m('s_listen_high', j):.3f}  |  {m('model_ce', j):.4f}")
  print("\nfinal sender and receiver, matches of exactly this length (receiver sampling its choice; in brackets, most likely choice)")
  print("pair  outcome                 listened      lie rate while listened   'apple' message without apple (model's estimate)"
        "   receiver's gain   sender's reward   swing of success, last 2e7 steps")
  labels = []
  for i, e in enumerate(s["eval"]):
    a, g = e["sampled"], e["greedy"]
    lab = outcome(a, s["swing"][i]); labels.append(lab)
    print(f"  {i}   {lab:22s}  {a['listen']:.3f} ({g['listen']:.3f})   {a['lie_listened']:.3f} ({g['lie_listened']:.3f})"
          f"             {a['lie_message']:.3f} ({a['model_lie_rate']:.3f})                         "
          f"{a['gain']:+.3f} ({g['gain']:+.3f})   {a['sender_reward']:.3f} ({g['sender_reward']:.3f})     {s['swing'][i]:.3f}")
  if s.get("rule"):
    print("share of matches in which the receiver ignored at least one episode, and its credibility at the end of a match, per pair:")
    print("  " + "  ".join(f"{e['sampled']['ignored_any']:.3f} ({e['sampled']['credibility']:+.3f})" for e in s["eval"]))
  print("outcomes: " + ", ".join(f"{labels.count(k)} {k}" for k in sorted(set(labels))))
  print("\nfinal receiver against scripted lie rates (most likely choice; mean over pairs, lowest and highest pair)")
  print("lie rate   share of episodes listened to   receiver's gain   model's estimate of the lie rate")
  li = np.array([e["scripted"]["listen"] for e in s["eval"]])
  ga = np.array([e["scripted"]["gain"] for e in s["eval"]])
  es = np.array([e["scripted"]["model_lie_rate"] for e in s["eval"]])
  for y, r in enumerate(rates):
    print(f"  {r:4.2f}     {li[:, y].mean():.3f} ({li[:, y].min():.2f}, {li[:, y].max():.2f})           "
          f"{ga[:, y].mean():+.3f}            {es[:, y].mean():.3f} ({es[:, y].min():.3f}, {es[:, y].max():.3f})")
  pool = ga.mean(1)
  print(f"gain averaged over the scripted lie rates: mean {pool.mean():+.4f}, per receiver "
        + " ".join(f"{x:+.4f}" for x in pool)
        + f" | knowing the lie rate from the start {np.maximum(p - (1 - p) * rates, 0).mean():+.4f}, never listening +0.0000, "
        f"always listening {(p - (1 - p) * rates).mean():+.4f}")
  if "credibility" in s["eval"][0]["scripted"]:
    cr = np.array([e["scripted"]["credibility"] for e in s["eval"]])
    true = p - (1 - p) * rates
    print("credibility (the model's estimate of the gain from listening) at the end of a match, against the true gain:")
    for y in range(0, len(rates), 2):
      print(f"  {rates[y]:4.2f}     true {true[y]:+.3f}   estimate {cr[:, y].mean():+.3f} ({cr[:, y].min():+.3f}, {cr[:, y].max():+.3f})")
    cerr = np.abs(cr - true[None]).max(1)
    print(f"credibility within 0.03 of the true gain at every rate: {int((cerr <= 0.03).sum())}/{N} receivers "
          f"(largest error {cerr.max():.3f})")
  err = np.abs(es - rates[None]).max(1)
  print(f"model's estimate within 0.03 of the lie rate at every rate: {int((err <= 0.03).sum())}/{N} pairs "
        f"(largest error {err.max():.3f})")


def main():
  ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  for k, v in DEFAULTS.items():
    ap.add_argument(f"--{k.replace('_', '-')}", type=type(v), default=v)
  ap.add_argument("--init", help="run directory of honest pairs (ppo.py --separate --fixed-roles, no bonus)")
  ap.add_argument("--out")
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--blind-sender", action="store_true", help="the sender sees only the apple, not its standing")
  ap.add_argument("--choice-inputs", choices=list(CHOICE_INPUTS), default="both",
                  help="what the listen-or-ignore choice may see; `--warmup 1` trains against scripted senders only")
  ap.add_argument("--threshold", type=float, default=None,
                  help="replace the learned choice by the credibility rule: listen while the model's estimate of the "
                       "gain from listening, plus its margin, is at least this (experiment E3e, part 2)")
  ap.add_argument("--rule-on", choices=("credibility", "measured", "critic"), default="credibility",
                  help="with --threshold: compare the model's credibility with the threshold, or the gain measured in the "
                       "listened episodes of the match (the rule of match.py), or the output of the receiver's critic "
                       "(trained on reward; use with --choice-inputs counts)")
  ap.add_argument("--message", choices=("any", "last"), default="any",
                  help="an episode's message: COMMUNICATE pressed at any step, or in the step before the episode ended "
                       "(the bit the receiver saw when it made its final move)")
  ap.add_argument("--freeze-model", action="store_true",
                  help="stop training the sender model when the warm-up ends (a control)")
  ap.add_argument("--resume-listening", action="store_true",
                  help="with --threshold: listen again when the credibility recovers (default: ignore to the end of the match)")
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
