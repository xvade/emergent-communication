"""IPPO for the JAX foraging game (forage_env.py), fully jitted.

The training loop and the PPO loss follow ppo.py. That file is tied to the
toy (its roles, pads and metrics), so the foraging game has its own trainer.

Network, chosen per run:
* Feed-forward (default): two 3x3 convolutions (16 and 32 channels) over the
  planes of the view that differ from cell to cell (the apples and the other
  agents), a dense layer of 128, then the policy and value heads.
* `--lstm`: the same convolutions and dense layer, then an LSTM of `--hidden`
  (128) units, then the heads. The LSTM state is set to zero at the first
  observation of every episode.

What the network is given: forage_env.py's observation has planes that hold
one value in every cell (the agent's position, can_move, speed and the
messages). The trainer keeps one copy of each (`pack`), which is all a
rollout stores, and the network joins them to the output of the convolutions
before the dense layer. Each message (an integer, -1 for none) goes in as
`--vocab` numbers, a 1 for the message received and 0 for the rest, all 0
for "none". ppo.py and the first, one-bit runs of this game fed every plane
through the convolutions instead. With 4 agents and 16 messages that is 56
planes, too much for a 24 GB GPU at 8 seeds.
With `--hide-apples` and `--hide-other` together the view is empty, and the
network leaves the convolutions out. `--pos-onehot` gives the network the
agent's position a second time, as one number per column and one per row
(a 1 for the agent's own, 0 for the rest), next to x / width and y / height.

Parameters: one network acts for all agents by default. `--separate` gives
each agent its own network and optimizer.

Game: `--height --width --apple-prob --view-radius --eat-radius --max-steps`
set the grid, the view (radius 3 = 7x7), the eating square (radius 1 = 3x3,
radius 0 = the agent's own cell) and the episode length. `--num-agents` sets
the number of agents and `--vocab` the number of different messages (16;
2 is one bit). `--slow-every k` lets agent 0 move only on every k-th step.
`--apple-spread s` draws each episode's apple probability uniformly from
`--apple-prob` - s to `--apple-prob` + s. `--no-comm` removes the channel,
`--hide-other` hides the other agents from the view and `--hide-apples` the
apples. `--no-wrap` puts walls round the grid. `--show-other-pos` gives each
agent the other agents' positions among the scalars, whatever the view
shows: the oracle a learned channel is measured against, and the only way
to supply it without also turning the convolutions back on. The defaults
are forage_env.py's.

How the update differs between the two networks:
* Feed-forward: the transitions of a rollout are shuffled and split into
  minibatches, as in ppo.py.
* LSTM: a minibatch is a set of whole sequences, one per env and agent, each
  `--num-steps` long. The network is run again over each sequence from the
  LSTM state it had when the rollout began, with the same resets at episode
  starts. Gradients therefore reach back at most `--num-steps` steps.

Two things ppo.py doesn't do:
* Staggered episodes. Every episode has the same length, so envs that start
  together stay in step, and a rollout shorter than an episode would hold
  one slice of the episode from every env. At the start of training each env
  is therefore given a random step count, which cuts its first episode short.
  Those shortened episodes are left out of the logged returns.
  `--no-stagger` switches this off.
* `--reward-scale` (0.1) multiplies the rewards the learner sees. One step
  can pay up to 9 here, against at most 1 in the toy, and the value loss
  clips each value change at `--clip` (0.2), which is far too slow for
  returns in the tens. Logged returns are in apples, unscaled.

Logged per update, over the episodes that ended in it: each agent's return
(`ret`, one entry per agent), apples that lay in two or more agents' squares
when eaten (`shared`), apples left at the end (`left`), the share of the
episode's apples that were eaten (`frac`) and the step at which the last
apple was eaten (`clear_step`, equal to the episode length if apples were
left). These are nan in an update in which no whole episode ended. Over all
of an update's steps: `msg_ent`, per agent, the entropy in bits of the
messages it sent (0 if it always sends the same one, log2(vocab) if it sends
all of them equally often), the losses, the policy entropy and how much of
the variance of the returns the value head explains (`ev`).
On a map the agents empty before the episode ends, the returns always add up
to the number of apples, so `clear_step` is the measure of how well they
forage.

The evaluation also reports, per episode, how many different cells each
agent stood on after a move (`visited`; an agent that never stands still,
turns back or walks into a wall reaches `--max-steps`) and how many cells
two or more agents stood on (`overlap`). With `--eat-radius 0` and an apple
on every cell these account for every apple: with two agents the apples
eaten are visited[0] + visited[1] - overlap.

After training each seed plays `--eval-episodes` episodes per env four ways:
* as trained;
* `comm_swapped`: every agent receives the messages that were sent in
  another env at the same step, in place of its own env's. The messages
  still look like real ones but say nothing about this episode, so a change
  in the result shows that the receivers rely on what the messages say.
  `swap_drop` is the trained return minus this one;
* `comm_removed`: every agent receives "no message" on every step. Agents
  see that only at the first step of an episode during training, so a change
  here can also come from the input being unfamiliar;
* with uniformly random actions.
None of these is a comparison with agents trained without the channel
(`--no-comm`).

Usage (SocialJax env, which has jax/flax/optax/distrax):
  python -m commsjax.forage_ppo --total-steps 2e7 --seeds 4 --out results/run1
"""
import argparse
import json
import os
import pickle
import time
from types import SimpleNamespace

import distrax
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.linen.initializers import constant, orthogonal

from commsjax.forage_env import NO_MSG, ForageCommsEnv


def entropy_bits(p):
  """Entropy in bits of the distributions along the last axis (0 for all-zero rows)."""
  return -jnp.sum(jnp.where(p > 0, p * jnp.log2(jnp.where(p > 0, p, 1.0)), 0.0), -1)


NUM_SCALARS = 4               # pos_x, pos_y, can_move, speed
# With --show-other-pos the env adds two more scalars per other agent, so
# the count comes from the env (env.num_scalars) wherever the split between
# scalars and messages matters. NUM_SCALARS stays the base count.


def pos_onehot(vec, width, height, offset=0):
  """A position in packed observations, vec (n, >= offset + 2) with x /
  width and y / height at `offset`, as (n, width + height): one-hot column,
  then one-hot row. The division is undone by rounding: cutting the product
  off instead can land one cell low."""
  x = jnp.round(vec[:, offset] * width).astype(jnp.int32)
  y = jnp.round(vec[:, offset + 1] * height).astype(jnp.int32)
  return jnp.concatenate([jax.nn.one_hot(x, width), jax.nn.one_hot(y, height)], -1)


class ActorCritic(nn.Module):
  """Convolutions over obs["view"] (n, V, V, planes); their output joined
  with obs["vec"] (n, NUM_SCALARS + senders): the scalars as they are, and
  each message (-1: none) as `vocab` one-hot numbers; a dense layer; an
  optional LSTM; the heads. `carry` is the LSTM state (c, h), leaves
  (n, hidden). `reset` (n,) marks rows whose state is zeroed before this
  step. Without the LSTM, carry and reset pass through unused.
  use_view=False leaves the convolutions out (for a game whose view is
  empty). grid=(width, height) adds the position as one-hot column and row,
  and does the same for any other-agent positions the env supplies.
  num_scalars is where the messages start in obs["vec"]; it grows past
  NUM_SCALARS when the env is built with show_other_pos."""
  num_actions: int
  vocab: int
  lstm: bool = False
  hidden: int = 128
  use_view: bool = True
  grid: tuple = ()
  num_scalars: int = NUM_SCALARS

  @nn.compact
  def __call__(self, carry, obs, reset):
    x, vec = obs["view"], obs["vec"]
    parts = []
    if self.use_view:
      x = nn.relu(nn.Conv(16, (3, 3), kernel_init=orthogonal(np.sqrt(2)))(x))
      x = nn.relu(nn.Conv(32, (3, 3), kernel_init=orthogonal(np.sqrt(2)))(x))
      parts.append(x.reshape((x.shape[0], -1)))
    parts.append(vec[:, :self.num_scalars])
    if self.grid:                       # own position, then any others given
      for offset in [0, *range(NUM_SCALARS, self.num_scalars, 2)]:
        parts.append(pos_onehot(vec, *self.grid, offset=offset))
    msg = jax.nn.one_hot(vec[:, self.num_scalars:].astype(jnp.int32), self.vocab)
    parts.append(msg.reshape((msg.shape[0], -1)))
    x = jnp.concatenate(parts, -1)
    x = nn.relu(nn.Dense(128, kernel_init=orthogonal(np.sqrt(2)))(x))
    if self.lstm:
      carry = jax.tree.map(lambda c: jnp.where(reset[:, None], 0.0, c), carry)
      carry, x = nn.OptimizedLSTMCell(self.hidden)(carry, x)
    logits = nn.Dense(self.num_actions, kernel_init=orthogonal(0.01),
                      bias_init=constant(0.0))(x)
    v = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(x)
    return carry, logits, v.squeeze(-1)


def make_train(cfg):
  env = ForageCommsEnv(
      height=cfg["height"], width=cfg["width"], apple_prob=cfg["apple_prob"],
      view_radius=cfg["view_radius"], eat_radius=cfg["eat_radius"],
      max_steps=cfg["max_steps"], comm_enabled=not cfg["no_comm"],
      see_other=not cfg["hide_other"], num_agents=cfg["num_agents"],
      vocab=cfg["vocab"], slow_every=cfg["slow_every"],
      apple_spread=cfg["apple_spread"], wrap=not cfg["no_wrap"],
      see_apples=not cfg["hide_apples"], payoff_mode=cfg.get("payoff_mode", "mixed"),
      show_other_pos=cfg.get("show_other_pos", False))
  E, T, A = cfg["num_envs"], cfg["num_steps"], env.num_agents
  lstm, sep, stagger = cfg["lstm"], cfg["separate"], not cfg["no_stagger"]
  response_player = cfg.get("response_player")
  mask_incoming = cfg.get("mask_incoming", False)
  if response_player is not None and (not sep or A != 2 or response_player not in (0, 1)):
    raise ValueError("response training requires separate networks and a two-player game")
  if mask_incoming and response_player is None:
    raise ValueError("masking incoming messages requires a response player")
  H = cfg["hidden"] if lstm else 1          # width of the carry (a dummy without the LSTM)
  num_updates = int(cfg["total_steps"] // (E * T))
  n_ckpt = cfg.get("checkpoints", 0)
  if n_ckpt and not 2 <= n_ckpt <= num_updates + 1:
    raise ValueError("checkpoints must be in [2, updates + 1], including initialization")
  checkpoint_updates = np.linspace(0, num_updates, n_ckpt, dtype=np.int32)
  snapshot_slots = np.full(num_updates + 1, -1, dtype=np.int32)
  snapshot_slots[checkpoint_updates] = np.arange(n_ckpt)
  snapshot_slots = jnp.asarray(snapshot_slots)
  net = ActorCritic(env.num_actions, env.vocab, lstm=lstm, hidden=cfg["hidden"],
                    use_view=env.see_apples or env.see_other,
                    grid=(env.width, env.height) if cfg["pos_onehot"] else (),
                    num_scalars=env.num_scalars)
  assert env.num_spatial == A              # apple, others | scalars | messages
  assert env.num_plain == A + env.num_scalars
  tx = optax.chain(optax.clip_by_global_norm(cfg["max_grad_norm"]),
                   optax.adam(cfg["lr"], eps=1e-5))
  tm = lambda x: jnp.swapaxes(x, 0, 1)      # (n, L, ...) <-> (L, n, ...)

  def zero_carry(*lead):
    z = jnp.zeros(lead + (H,), jnp.float32)
    return (z, z)

  def pack(obs):
    """Env observations (..., V, V, C) -> what the network takes: the planes
    that differ from cell to cell, and one value of each of the others."""
    return dict(view=obs[..., :A], vec=obs[..., 0, 0, A:])

  def pack_game(obs):
    packed = pack(obs)
    if mask_incoming:
      packed["vec"] = packed["vec"].at[:, response_player, env.num_scalars:].set(NO_MSG)
    return packed

  def init(rng):
    args = (zero_carry(1), pack(jnp.zeros((1,) + env.obs_shape)), jnp.zeros((1,), bool))
    if sep:
      params = jax.vmap(lambda k: net.init(k, *args))(jax.random.split(rng, A))
      return params, jax.vmap(tx.init)(params)
    params = net.init(rng, *args)
    return params, tx.init(params)

  def policy(params, carry, obs, fresh):
    """One step for all agents. Packed obs, leaves (e, A, ...), carry
    leaves (e, A, H), fresh (e,) -> carry, logits (e, A, k), value (e, A)."""
    lead = obs["view"].shape[:2]
    reset = jnp.broadcast_to(fresh[:, None], lead)
    if sep:                                 # params stacked (A, ...)
      c, logits, v = jax.vmap(net.apply)(params, jax.tree.map(tm, carry),
                                         jax.tree.map(tm, obs), tm(reset))
      return jax.tree.map(tm, c), tm(logits), tm(v)
    flat = lambda x: x.reshape((lead[0] * lead[1],) + x.shape[2:])
    c, logits, v = net.apply(params, jax.tree.map(flat, carry), jax.tree.map(flat, obs),
                             flat(reset))
    back = lambda x: x.reshape(lead + x.shape[1:])
    return jax.tree.map(back, c), back(logits), back(v)

  def unroll(p, carry0, obs, reset):
    """One network over sequences. Packed obs, leaves (L, n, ...), reset
    (L, n), carry0 leaves (n, H) -> logits (L, n, k), value (L, n)."""
    if reset.shape[0] == 1:
      _, logits, v = net.apply(p, carry0, jax.tree.map(lambda x: x[0], obs), reset[0])
      return logits[None], v[None]

    def f(c, x):
      c, logits, v = net.apply(p, c, x[0], x[1])
      return c, (logits, v)
    _, out = jax.lax.scan(f, carry0, (obs, reset))
    return out

  # Rollout data (T, E, A, ...) -> what one network's update takes,
  # (n sequences, L steps, ...), with a leading agent axis for separate
  # networks. LSTM: n = envs (x agents if shared), L = T. Feed-forward: every
  # transition is its own sequence of length 1.
  def to_seqs(x):
    x = jnp.moveaxis(x, 0, 2)               # (E, A, T, ...)
    if sep:
      x = tm(x)                             # (A, E, T, ...)
    lead = x.shape[:1] if sep else ()
    return x.reshape(lead + (-1, T if lstm else 1) + x.shape[3:])

  def carry_seqs(carry):                    # leaves (E, A, H): state at the rollout's start
    if lstm:
      f = tm if sep else (lambda c: c.reshape((E * A, H)))
      return jax.tree.map(f, carry)
    return zero_carry(A, E * T) if sep else zero_carry(E * A * T)

  def gae(rew, val, done, last_val):
    def f(carry, x):
      g, nv = carry
      r, v, d = x
      delta = r + cfg["gamma"] * nv * (1 - d) - v
      g = delta + cfg["gamma"] * cfg["gae_lambda"] * (1 - d) * g
      return (g, v), g
    _, adv = jax.lax.scan(f, (jnp.zeros_like(last_val), last_val),
                          (rew, val, done), reverse=True)
    return adv, adv + val

  def start(rng):
    """Fresh envs and zero LSTM state. `fresh` marks envs whose current
    observation is the first of an episode. `ep` adds up the running episode."""
    k_env, k_t = jax.random.split(rng)
    obs, st = jax.vmap(env.reset)(jax.random.split(k_env, E))
    if stagger:
      st = st._replace(t=jax.random.randint(k_t, (E,), 0, env.max_steps))
    ep = dict(ret=jnp.zeros((E, A), jnp.float32), raw_ret=jnp.zeros((E, A), jnp.float32),
              shared=jnp.zeros((E,), jnp.float32),
              busy=jnp.zeros((E,), jnp.float32),      # steps that left apples on the map
              whole=jnp.full((E,), not stagger))      # False: first episode is cut short
    return dict(obs=pack_game(obs), st=st, carry=zero_carry(E, A), fresh=jnp.ones((E,), bool), ep=ep)

  def collect(params, loop, rng):
    """T steps in every env. Returns the loop state after them, the
    per-step record (T, E, ...) and the batch for the update."""
    def step(c, k):
      k_a, k_s = jax.random.split(k)
      carry, logits, v = policy(params, c["carry"], c["obs"], c["fresh"])
      pi = distrax.Categorical(logits=logits)
      act = pi.sample(seed=k_a)
      obs, st, rew, done, info = jax.vmap(env.step)(jax.random.split(k_s, E), c["st"], act)
      ret = c["ep"]["ret"] + rew
      raw_ret = c["ep"]["raw_ret"] + info["raw_rewards"]
      eaten = raw_ret.sum(-1) / env.reward            # apples eaten so far this episode
      shared = c["ep"]["shared"] + info["shared"]
      busy = c["ep"]["busy"] + (info["apples_left"] > 0)
      tr = dict(obs=c["obs"], reset=c["fresh"], act=act, logp=pi.log_prob(act), v=v,
                rew=rew, done=done, whole=done & c["ep"]["whole"], ep_ret=ret,
                ep_shared=shared, ep_clear=jnp.minimum(busy + 1, env.max_steps),
                ep_frac=eaten / jnp.maximum(eaten + info["apples_left"], 1e-6),
                left=info["apples_left"], sent=info["sent"])
      ep = dict(ret=jnp.where(done[:, None], 0.0, ret),
                raw_ret=jnp.where(done[:, None], 0.0, raw_ret), shared=jnp.where(done, 0.0, shared),
                busy=jnp.where(done, 0.0, busy), whole=c["ep"]["whole"] | done)
      return dict(obs=pack_game(obs), st=st, carry=carry, fresh=done, ep=ep), tr

    carry0 = loop["carry"]
    loop, tr = jax.lax.scan(step, loop, jax.random.split(rng, T))
    _, _, last_v = policy(params, loop["carry"], loop["obs"], loop["fresh"])
    per_agent = lambda x: jnp.broadcast_to(x[..., None], tr["rew"].shape)
    adv, ret = gae(tr["rew"] * cfg["reward_scale"], tr["v"],
                   per_agent(tr["done"]).astype(jnp.float32), last_v)
    batch = dict(carry0=carry_seqs(carry0), obs=jax.tree.map(to_seqs, tr["obs"]),
                 reset=to_seqs(per_agent(tr["reset"])), act=to_seqs(tr["act"]),
                 logp=to_seqs(tr["logp"]), adv=to_seqs(adv), ret=to_seqs(ret),
                 v=to_seqs(tr["v"]))
    return loop, tr, batch

  def ppo_update(params, opt, batch, rng):
    """One network's PPO update. Batch leaves start with (n sequences, ...)."""
    n = batch["act"].shape[0]
    nm = cfg["num_minibatches"]
    mb = n // nm

    def loss_fn(p, b):
      logits, v = unroll(p, b["carry0"], jax.tree.map(tm, b["obs"]), tm(b["reset"]))
      logits, v = tm(logits), tm(v)
      pi = distrax.Categorical(logits=logits)
      ratio = jnp.exp(pi.log_prob(b["act"]) - b["logp"])
      ad = (b["adv"] - b["adv"].mean()) / (b["adv"].std() + 1e-8)
      pg = -jnp.minimum(ratio * ad, jnp.clip(ratio, 1 - cfg["clip"], 1 + cfg["clip"]) * ad).mean()
      v_clip = b["v"] + jnp.clip(v - b["v"], -cfg["clip"], cfg["clip"])
      vl = 0.5 * jnp.maximum((v - b["ret"]) ** 2, (v_clip - b["ret"]) ** 2).mean()
      ent = pi.entropy().mean()
      return pg + cfg["vf_coef"] * vl - cfg["ent_coef"] * ent, (pg, vl, ent)

    def epoch(carry, k):
      perm = jax.random.permutation(k, n)[: mb * nm]
      shuf = jax.tree.map(lambda x: x[perm].reshape((nm, mb) + x.shape[1:]), batch)

      def minibatch(c, b):
        p, o_s = c
        (l, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(p, b)
        upd, o_s = tx.update(g, o_s, p)
        return (optax.apply_updates(p, upd), o_s), jnp.stack([l, *aux])

      carry, losses = jax.lax.scan(minibatch, carry, shuf)
      return carry, losses.mean(0)

    (params, opt), losses = jax.lax.scan(
        epoch, (params, opt), jax.random.split(rng, cfg["update_epochs"]))
    return params, opt, losses.mean(0)

  def train(rng, opponent=None):
    """Train one seed. Returns the final parameters and per-update metrics."""
    rng, k_init, k_start = jax.random.split(rng, 3)
    params, opt = init(k_init)
    if response_player is not None:
      if opponent is None:
        raise ValueError("response training requires frozen opponent parameters")
      frozen = 1 - response_player
      params = jax.tree.map(lambda both, other: both.at[frozen].set(other), params, opponent)
      opt = jax.tree.map(lambda x: x[response_player], opt)

    def update(c, _):
      params, opt, loop, rng, n_upd = c
      rng, k_r, k_u = jax.random.split(rng, 3)
      loop, tr, batch = collect(params, loop, k_r)
      if response_player is not None:
        pick = lambda tree: jax.tree.map(lambda x: x[response_player], tree)
        response, opt, losses = ppo_update(pick(params), opt, pick(batch), k_u)
        params = jax.tree.map(
            lambda both, new: both.at[response_player].set(new), params, response)
      elif sep:
        params, opt, losses = jax.vmap(ppo_update, in_axes=(0, 0, 0, None))(params, opt, batch, k_u)
        losses = losses.mean(0)
      else:
        params, opt, losses = ppo_update(params, opt, batch, k_u)

      w = tr["whole"].astype(jnp.float32)             # (T, E) whole episodes that ended
      n_ep = w.sum()
      # nan while no whole episode has ended (the first updates of a run
      # whose episodes are longer than a rollout).
      per_ep = lambda x: jnp.where(n_ep > 0, (x * w).sum() / jnp.maximum(n_ep, 1), jnp.nan)
      m = dict(
          update=n_upd + 1,
          env_steps=(n_upd + 1) * T * E,
          episodes=n_ep,
          ret=jnp.stack([per_ep(tr["ep_ret"][..., i]) for i in range(A)]),
          shared=per_ep(tr["ep_shared"]),
          left=per_ep(tr["left"]),
          frac=per_ep(tr["ep_frac"]),
          clear_step=per_ep(tr["ep_clear"]),
          msg_ent=entropy_bits(jax.nn.one_hot(tr["sent"], env.vocab).mean((0, 1))),
          rew_step=tr["rew"].mean(),
          ev=1 - batch["adv"].var() / (batch["ret"].var() + 1e-8),
          loss=losses[0], pg_loss=losses[1], v_loss=losses[2], entropy=losses[3],
      )
      if cfg.get("print_every"):
        jax.debug.callback(_print_progress, m, cfg["print_every"])
      return (params, opt, loop, rng, n_upd + 1), m

    initial = (params, opt, start(k_start), rng, 0)
    if not n_ckpt:
      (params, *_), metrics = jax.lax.scan(update, initial, None, num_updates)
      return params, metrics

    snapshots = jax.tree.map(
        lambda x: jnp.zeros((n_ckpt,) + x.shape, x.dtype).at[0].set(x), params)

    def record(carry, _):
      training, snapshots = carry
      training, metrics = update(training, None)
      slot = snapshot_slots[training[-1]]
      snapshots = jax.lax.cond(
          slot >= 0,
          lambda saved: jax.tree.map(lambda buf, p: buf.at[slot].set(p), saved, training[0]),
          lambda saved: saved, snapshots)
      return (training, snapshots), metrics

    ((params, *_), snapshots), metrics = jax.lax.scan(
        record, (initial, snapshots), None, num_updates)
    return params, metrics, snapshots

  def ablate(obs, mode):
    """Change the messages in packed observations, leaves (E, A, ...).
    mode 0: leave them. 1: every env gets the messages received in the env
    before it, for the same agent and sender. 2: every agent gets "no
    message"."""
    vec = obs["vec"]
    msg = vec[..., env.num_scalars:]
    msg = jnp.where(mode == 1, jnp.roll(msg, 1, axis=0),
                    jnp.where(mode == 2, float(NO_MSG), msg))
    return dict(obs, vec=jnp.concatenate([vec[..., :env.num_scalars], msg], -1))

  def evaluate(params, rng, comm_mode, random_act):
    """`eval_episodes` whole episodes in each of E envs, sampled actions.
    comm_mode changes the messages the agents receive, as in ablate().
    random_act=1.0 makes every action uniformly random. Returns per-episode
    means: return per agent (A,), shared apples, apples left, the share of
    the apples that were eaten, the step at which the last apple was eaten
    (the episode length if any were left), the number of different cells
    each agent stood on after a move (A,) and the number of cells two or
    more agents stood on; and over all steps, how often each agent sent each
    message (A, vocab) and the entropy of that in bits."""
    steps = cfg["eval_episodes"] * env.max_steps
    cells = env.height * env.width
    obs, st = jax.vmap(env.reset)(jax.random.split(rng, E))

    def f(c, k):
      obs, st, carry, fresh, seen = c
      k_a, k_s = jax.random.split(k)
      carry, logits, _ = policy(params, carry, ablate(pack_game(obs), comm_mode), fresh)
      act = distrax.Categorical(logits=logits * (1.0 - random_act)).sample(seed=k_a)
      obs, st, rew, done, info = jax.vmap(env.step)(jax.random.split(k_s, E), st, act)
      # info["pos"] is where the agents stand on this step. On an episode's
      # last step st already holds the next episode's spawn cells.
      here = info["pos"][..., 1] * env.width + info["pos"][..., 0]       # (E, A)
      seen = seen | jax.nn.one_hot(here, cells, dtype=bool)              # (E, A, cells)
      out = (rew, info["raw_rewards"], info["shared"], info["sent"], info["apples_left"],
             seen.sum(-1), (seen.sum(1) >= 2).sum(-1))
      return (obs, st, carry, done, seen & ~done[:, None, None]), out

    _, (rew, raw_rew, shared, sent, left, visited, overlap) = jax.lax.scan(
        f, (obs, st, zero_carry(E, A), jnp.ones((E,), bool), jnp.zeros((E, A, cells), bool)),
        jax.random.split(jax.random.fold_in(rng, 1), steps))
    n = E * cfg["eval_episodes"]
    # Envs start together here, so episode i is steps [i * max_steps, (i + 1) * max_steps).
    by_ep = lambda x: x.reshape((cfg["eval_episodes"], env.max_steps) + x.shape[1:])
    left = by_ep(left)                                   # (episodes, steps, E)
    eaten = by_ep(raw_rew).sum((1, 3)) / env.reward      # (episodes, E)
    clear = jnp.minimum((left > 0).sum(1) + 1, env.max_steps)
    hist = jax.nn.one_hot(sent, env.vocab).mean((0, 1))  # (A, vocab)
    return dict(ret=rew.sum((0, 1)) / n, raw_ret=raw_rew.sum((0, 1)) / n,
                shared=shared.sum() / n, left=left[:, -1].mean(),
                frac=(eaten / jnp.maximum(eaten + left[:, -1], 1e-6)).mean(),
                clear_step=clear.mean(), msg_ent=entropy_bits(hist), msg_hist=hist,
                visited=by_ep(visited)[:, -1].mean((0, 1)),              # (A,)
                overlap=by_ep(overlap)[:, -1].mean())

  def replay_gap(rng, shift_reset=False):
    """Does the update see what the rollout saw? With the parameters
    unchanged, running the update's forward pass over a rollout's batch must
    give back the values and log-probabilities stored during the rollout. The
    second of two rollouts is used, so it starts with a non-zero LSTM state
    and in the middle of episodes. shift_reset=True moves the episode-start
    flags one step, which must break the match for an LSTM.
    Returns (largest value gap, largest log-prob gap, episode starts inside
    the rollout, largest starting LSTM state)."""
    k_i, k_s, k1, k2 = jax.random.split(rng, 4)
    params, _ = init(k_i)
    loop, _, _ = collect(params, start(k_s), k1)
    _, tr, batch = collect(params, loop, k2)
    if shift_reset:
      batch = dict(batch, reset=jnp.roll(batch["reset"], 1, axis=-1))

    def one(p, b):
      logits, v = unroll(p, b["carry0"], jax.tree.map(tm, b["obs"]), tm(b["reset"]))
      lp = distrax.Categorical(logits=tm(logits)).log_prob(b["act"])
      return jnp.abs(tm(v) - b["v"]).max(), jnp.abs(lp - b["logp"]).max()

    gv, gl = jax.vmap(one)(params, batch) if sep else one(params, batch)
    return gv.max(), gl.max(), tr["reset"][1:].sum(), jnp.abs(batch["carry0"][1]).max()

  return SimpleNamespace(train=train, evaluate=evaluate, replay_gap=replay_gap,
                         pack=pack, ablate=ablate, num_updates=num_updates, env=env,
                         checkpoint_updates=checkpoint_updates, policy=policy,
                         zero_carry=zero_carry)


def _per_agent(x, d=2):
  return "/".join(f"{float(v):.{d}f}" for v in np.asarray(x))


def _print_progress(m, every):
  u = int(m["update"])
  if u == 1 or u % every == 0:
    print(f"[upd {u:5d} | {float(m['env_steps']):.3g} steps] "
          f"return={_per_agent(m['ret'])} "
          f"shared={float(m['shared']):.2f} left={float(m['left']):.1f} "
          f"clear={float(m['clear_step']):.0f} "
          f"msg_ent={_per_agent(m['msg_ent'])} "
          f"ent={float(m['entropy']):.2f} ev={float(m['ev']):.2f}", flush=True)


DEFAULTS = dict(
    total_steps=2e7, num_envs=512, num_steps=128, lr=3e-4, update_epochs=4,
    num_minibatches=8, gamma=0.99, gae_lambda=0.95, clip=0.2, ent_coef=0.01,
    vf_coef=0.5, max_grad_norm=0.5, reward_scale=0.1,
    height=40, width=40, apple_prob=0.2, view_radius=3, eat_radius=1,
    max_steps=50, no_comm=False, hide_other=False,
    num_agents=2, vocab=16, slow_every=1, apple_spread=0.0,
    no_wrap=False, hide_apples=False, pos_onehot=False, payoff_mode="mixed",
    show_other_pos=False,
    lstm=False, hidden=128, separate=False, no_stagger=False,
    eval_episodes=4, checkpoints=0,
)


def main():
  p = argparse.ArgumentParser()
  for k, v in DEFAULTS.items():
    if k == "payoff_mode":
      p.add_argument("--payoff-mode", choices=("mixed", "common", "zero-sum"), default=v)
    elif isinstance(v, bool):
      p.add_argument(f"--{k.replace('_', '-')}", action="store_true", default=v)
    else:
      p.add_argument(f"--{k.replace('_', '-')}", type=type(v), default=v)
  p.add_argument("--seeds", type=int, default=4)
  p.add_argument("--seed", type=int, default=0)
  p.add_argument("--out", default=None)
  a = p.parse_args()
  cfg = {k: getattr(a, k) for k in DEFAULTS}
  cfg["total_steps"] = float(cfg["total_steps"])
  print("devices:", jax.devices(), flush=True)
  print("config:", json.dumps(cfg), f"seeds={a.seeds}", flush=True)
  print(f"apples per episode: {cfg['apple_prob'] * cfg['height'] * cfg['width']:.0f} on average",
        flush=True)

  # Progress printing only for single-seed runs (callbacks under vmap would
  # print once per seed and interleave).
  cfg["print_every"] = 0 if a.seeds > 1 else 20
  t = make_train(cfg)
  num_updates = t.num_updates
  keys = jax.random.split(jax.random.PRNGKey(a.seed), a.seeds)

  t0 = time.perf_counter()
  train_v = jax.jit(jax.vmap(t.train)).lower(keys).compile()
  compile_s = time.perf_counter() - t0
  print(f"compiled in {compile_s:.1f}s; {num_updates} updates/seed", flush=True)
  t0 = time.perf_counter()
  output = jax.block_until_ready(train_v(keys))
  params, metrics = output[:2]
  dt = time.perf_counter() - t0
  total = num_updates * cfg["num_envs"] * cfg["num_steps"] * a.seeds
  print(f"trained in {dt:.1f}s -> {total / dt:,.0f} env steps/s across {a.seeds} seeds "
        "(incl. learning)", flush=True)

  peak = None
  try:
    ms = jax.devices()[0].memory_stats() or {}
    peak = ms.get("peak_bytes_in_use", 0) / 2**30
    print(f"peak GPU memory: {peak:.1f} GiB", flush=True)
  except Exception as e:  # CPU backend has no stats
    print("peak GPU memory: n/a", e, flush=True)

  metrics = jax.tree.map(np.asarray, metrics)
  every = max(1, num_updates // 10)
  for s in range(a.seeds):
    print(f"-- seed {s}")
    for u in list(range(0, num_updates, every)) + [num_updates - 1]:
      g = lambda k: metrics[k][s, u]
      print(f"  upd {u + 1:5d}: return={_per_agent(g('ret'))} "
            f"shared={g('shared'):.2f} left={g('left'):.1f} clear={g('clear_step'):.0f} "
            f"msg_ent={_per_agent(g('msg_ent'))} ent={g('entropy'):.2f} "
            f"v_loss={g('v_loss'):.4f} ev={g('ev'):.2f}")

  t0 = time.perf_counter()
  ev = jax.jit(jax.vmap(t.evaluate, in_axes=(0, 0, None, None)))
  ek = jax.random.split(jax.random.PRNGKey(a.seed + 1000), a.seeds)
  runs = {name: jax.tree.map(np.asarray, ev(params, ek, mode, ra))
          for name, mode, ra in [("trained", 0, 0.0), ("comm_swapped", 1, 0.0),
                                 ("comm_removed", 2, 0.0), ("random", 0, 1.0)]}
  print(f"evaluated in {time.perf_counter() - t0:.1f}s", flush=True)
  results = []
  rnd = lambda x, d=3: [round(float(v), d) for v in x]
  print("== evaluation (sampled actions; returns are payoffs per episode, per agent) ==")
  for s in range(a.seeds):
    tr = runs["trained"]
    r = dict(seed=a.seed, index=s, ret=rnd(tr["ret"][s]), raw_ret=rnd(tr["raw_ret"][s]),
             swap_drop=round(float(tr["ret"][s].mean() - runs["comm_swapped"]["ret"][s].mean()), 3),
             swap_drop_per_agent=rnd(tr["ret"][s] - runs["comm_swapped"]["ret"][s]),
             shared=round(float(tr["shared"][s]), 3), left=round(float(tr["left"][s]), 2),
             frac=round(float(tr["frac"][s]), 4), clear_step=round(float(tr["clear_step"][s]), 1),
             visited=rnd(tr["visited"][s], 2), overlap=round(float(tr["overlap"][s]), 2),
             msg_ent=rnd(tr["msg_ent"][s]), msg_hist=[rnd(h) for h in tr["msg_hist"][s]],
             episodes=cfg["num_envs"] * cfg["eval_episodes"],
             train_ret_last10=round(float(np.nanmean(metrics["ret"][s, -10:])), 3))
    for name in ("comm_swapped", "comm_removed", "random"):
      r[f"ret_{name}"] = rnd(runs[name]["ret"][s])
      r[f"raw_ret_{name}"] = rnd(runs[name]["raw_ret"][s])
      r[f"frac_{name}"] = round(float(runs[name]["frac"][s]), 4)
      r[f"clear_step_{name}"] = round(float(runs[name]["clear_step"][s]), 1)
      r[f"left_{name}"] = round(float(runs[name]["left"][s]), 2)
      r[f"visited_{name}"] = rnd(runs[name]["visited"][s], 2)
      r[f"overlap_{name}"] = round(float(runs[name]["overlap"][s]), 2)
    results.append(r)
    print(json.dumps(r))

  if a.out:
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "metrics.npz"), "wb") as f:
      np.savez(f, **metrics)
    with open(os.path.join(a.out, "summary.json"), "w") as f:
      json.dump(dict(config=cfg, seeds=a.seeds, compile_s=compile_s, train_s=dt,
                     steps_per_s=total / dt, peak_gpu_gib=peak,
                     checkpoint_steps=(t.checkpoint_updates * cfg["num_envs"] *
                                       cfg["num_steps"]).tolist(),
                     eval=results), f, indent=1)
    with open(os.path.join(a.out, "params.pkl"), "wb") as f:
      pickle.dump(jax.device_get(params), f)
    if cfg["checkpoints"]:
      with open(os.path.join(a.out, "checkpoints.pkl"), "wb") as f:
        pickle.dump(jax.device_get(output[2]), f)
    print("saved to", a.out)


if __name__ == "__main__":
  main()
