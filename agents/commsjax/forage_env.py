"""JAX foraging game for two or more agents that send each other integers.

This game is new. It is not a port of a Melting Pot substrate, so there is no
Lua version to compare it with.

* Grid: `height` x `width` cells (40 x 40) on a torus. Moving off one edge
  brings an agent back on the opposite edge, and views and eating wrap the
  same way. With `wrap=False` the grid has walls instead: a move into the
  edge leaves the agent where it is, an eating square is cut off at the
  edge, and the cells of a view that lie outside the grid are empty.
* Apples: at reset every cell holds an apple with probability p,
  independently. Apples never come back within an episode. p is `apple_prob`
  (0.2) in every episode by default. With `apple_spread` s > 0, each episode
  draws its own p uniformly from [apple_prob - s, apple_prob + s]. The
  agents are not told p.
* Agents: `num_agents` (2). Each spawns on a cell drawn uniformly at random.
  The draws are independent, so agents can start on, and later share, a cell.
* Step order: all agents move, then all eat. An agent eats every apple
  within `eat_radius` (1, a 3x3 square) of its new position. Nothing is eaten
  at reset, so the apples around the spawn cell are first eaten on step 1,
  where they are still in range after the move.
* Reward: `reward` (1) per apple, paid to the agent that eats it. An apple
  inside the squares of k agents on the same step is removed once and pays
  each of them 1/k. Rewards are individual, not shared.
* Communication: every step each agent sends one integer in [0, `vocab`)
  (16) along with its move. Every other agent sees it in the observation
  this step returns, so it can act on it on the next step. An agent does not
  see its own message. In the first observation of an episode no message has
  been sent, which is shown as -1.
* Slow agent: with `slow_every` k > 1, agent 0 moves only on every k-th
  step: steps 1, k + 1, 2k + 1, ... of an episode. On the other steps its
  move is ignored and it stays where it is. It eats and sends on every step.
  The other agents move on every step.
* Episode: exactly `max_steps` (50) steps. Nothing ends it early.
* Observation: (num_agents, V, V, C) float32 with V = 2 * `view_radius` + 1
  (7) and C = 2 * num_agents + 3. The view is centred on the agent, is not
  rotated (row 0 is north), and wraps round the torus unless wrap=False.
  "Other j" below is the agent j places after this one, agent
  (i + j) mod num_agents for agent i, with j = 1 .. num_agents - 1. The
  channels, `env.channels`, in order:
    apple        1 where the cell holds an apple. All 0 with
                 `see_apples=False`.
    other_j      1 on other j's cell when that cell is inside the view (the
                 centre cell if it stands on this agent's cell). All 0 with
                 `see_other=False`.
    pos_x, pos_y the agent's own x / width and y / height, in [0, 1), the
                 same value in every cell
    can_move     1 if a move chosen now will be carried out, 0 if it will be
                 ignored (the slow agent between its moves), in every cell
    speed        1 / k for the slow agent, 1 for the others, in every cell
    msg_j        the integer other j sent on the last step, or -1 if there
                 is none (first observation, or the channel is off), in
                 every cell
  The first `env.num_plain` channels are everything before msg_1.
  An agent is never given another agent's coordinates. It sees another
  agent only while that agent is inside the view.
* If the grid is narrower than the view and wraps, a cell shows up in the
  view more than once.

Actions: one integer in [0, 5 * vocab) = move * vocab + message.
  move:    0 STAY, 1 NORTH (y - 1), 2 EAST (x + 1), 3 SOUTH (y + 1), 4 WEST (x - 1)
  message: 0 .. vocab - 1
Sending a message does not cost a move. Agents have no facing direction.
With vocab=2 the message is one bit and the actions are the ten of the
first version of this game.

The API is the one in toy_env.py:
  obs, state = env.reset(key)
  obs, state, reward, done, info = env.step(key, state, actions)
with actions of shape (num_agents,). step() resets the game when an episode
ends. step_env() is the same step without that reset.

Cost of the reset: under vmap, step() draws a fresh apple grid on every call
and keeps it only when the episode has ended. All episodes have the same
length, so a caller that needs the speed can use step_env() and call reset()
itself every `max_steps` steps.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

STAY, NORTH, EAST, SOUTH, WEST = range(5)
NUM_MOVES = 5
NO_MSG = -1
# (dx, dy) per move. y points down, so NORTH is y - 1.
_DELTA = jnp.array([[0, 0], [0, -1], [1, 0], [0, 1], [-1, 0]], dtype=jnp.int32)


def encode_action(move, msg, vocab):
  """Action index for a move (0..4) sent together with a message (0..vocab-1)."""
  return move * vocab + msg


def decode_action(action, vocab):
  """(move, message) for an action index."""
  return action // vocab, action % vocab


def channel_names(num_agents, show_other_pos=False):
  """Observation channels, in order, for a game of `num_agents` agents.
  show_other_pos adds each other agent's position next to the scalars, so
  it reaches the network the same way the agent's own position does and
  not through the view."""
  others = range(1, num_agents)
  other_pos = ()
  if show_other_pos:
    other_pos = tuple(name for j in others
                      for name in (f"other_{j}_x", f"other_{j}_y"))
  return ("apple", *(f"other_{j}" for j in others), "pos_x", "pos_y",
          "can_move", "speed", *other_pos, *(f"msg_{j}" for j in others))


class State(NamedTuple):
  pos: jnp.ndarray          # (N, 2) int32 x, y
  apples: jnp.ndarray       # (H, W) bool
  msg: jnp.ndarray          # (N,) int32, what each agent sent last step; -1: nothing
  t: jnp.ndarray            # () int32 steps taken this episode


class ForageCommsEnv:
  """Foraging on a torus, or on a walled grid with wrap=False. All methods
  are pure and jit/vmap friendly."""

  def __init__(self, height=40, width=40, apple_prob=0.2, view_radius=3,
               eat_radius=1, reward=1.0, max_steps=50, comm_enabled=True,
               see_other=True, num_agents=2, vocab=16, slow_every=1,
               apple_spread=0.0, wrap=True, see_apples=True, payoff_mode="mixed",
               show_other_pos=False):
    """comm_enabled=False removes the channel: every agent receives -1 (no
    message) whatever is sent. Observation and action spaces are unchanged,
    so the same network trains as a no-communication baseline.
    see_other=True (the default) marks the other agents' cells in the view
    when they are in range. False leaves those channels empty; the
    observation shape is the same either way. see_apples=False does the
    same to the apple channel. With both False an agent is given only its
    own position, can_move, speed and the messages.
    show_other_pos=True adds every other agent's position to the scalars,
    whatever see_other and the view radius are. It is the oracle against
    which a learned channel is measured: what an agent could do if it were
    told what the messages might carry.
    wrap=False puts walls round the grid."""
    if payoff_mode not in ("mixed", "common", "zero-sum"):
      raise ValueError("payoff_mode must be mixed, common, or zero-sum")
    if payoff_mode != "mixed" and num_agents != 2:
      raise ValueError("common and zero-sum payoff modes require two agents")
    if num_agents < 2 or vocab < 1 or slow_every < 1:
      raise ValueError("need num_agents >= 2, vocab >= 1 and slow_every >= 1")
    if not 0.0 <= apple_prob - apple_spread <= apple_prob + apple_spread <= 1.0:
      raise ValueError("apple_prob +/- apple_spread must stay within [0, 1]")
    self.height = height
    self.width = width
    self.apple_prob = apple_prob
    self.apple_spread = apple_spread
    self.view_radius = view_radius
    self.eat_radius = eat_radius
    self.reward = reward
    self.payoff_mode = payoff_mode
    self.max_steps = max_steps
    self.comm_enabled = comm_enabled
    self.see_other = see_other
    self.num_agents = num_agents
    self.vocab = vocab
    self.slow_every = slow_every
    self.wrap = wrap
    self.see_apples = see_apples
    self.show_other_pos = show_other_pos
    self.num_actions = NUM_MOVES * vocab
    self.view_size = 2 * view_radius + 1
    self.channels = channel_names(num_agents, show_other_pos)
    self.num_plain = self.channels.index("msg_1")
    # Planes that vary from cell to cell; the rest are one value each.
    self.num_spatial = self.channels.index("pos_x")
    self.num_scalars = self.num_plain - self.num_spatial
    self.obs_shape = (self.view_size, self.view_size, len(self.channels))
    # Steps between moves, per agent: slow_every for agent 0, 1 for the rest.
    self._period = np.array([slow_every] + [1] * (num_agents - 1), np.int32)
    self._speed = (1.0 / self._period).astype(np.float32)
    self._size = jnp.array([width, height], dtype=jnp.int32)       # x, y order
    self._xs = jnp.arange(width, dtype=jnp.int32)
    self._ys = jnp.arange(height, dtype=jnp.int32)
    self._view_off = jnp.arange(-view_radius, view_radius + 1, dtype=jnp.int32)

  # ------------------------------------------------------------------ reset
  def reset(self, key):
    k_pos, k_apple, k_p = jax.random.split(key, 3)
    pos = jax.random.randint(k_pos, (self.num_agents, 2), 0, self._size)
    p = self.apple_prob + self.apple_spread * jax.random.uniform(
        k_p, (), minval=-1.0, maxval=1.0)
    apples = jax.random.bernoulli(k_apple, p, (self.height, self.width))
    state = State(pos=pos.astype(jnp.int32), apples=apples,
                  msg=jnp.full((self.num_agents,), NO_MSG, jnp.int32),
                  t=jnp.int32(0))
    return self.get_obs(state), state

  # ------------------------------------------------------------------- step
  def _covered(self, p):
    """(H, W) bool: cells within eat_radius of position p, round the torus
    if the grid wraps."""
    dx = jnp.abs(self._xs - p[0])
    dy = jnp.abs(self._ys - p[1])
    if self.wrap:
      dx = jnp.minimum(dx, self.width - dx)
      dy = jnp.minimum(dy, self.height - dy)
    return (dy[:, None] <= self.eat_radius) & (dx[None, :] <= self.eat_radius)

  def step_env(self, state, actions):
    actions = actions.astype(jnp.int32)
    move, msg = decode_action(actions, self.vocab)
    can_move = (state.t % self._period) == 0             # (N,)
    pos = state.pos + _DELTA[jnp.where(can_move, move, STAY)]
    # Off the edge: round to the other side, or stopped by the wall.
    pos = pos % self._size if self.wrap else jnp.clip(pos, 0, self._size - 1)

    cover = jax.vmap(self._covered)(pos)                 # (N, H, W)
    n_cover = jnp.sum(cover, axis=0)                     # (H, W) squares over each cell
    eaten = cover & state.apples
    share = 1.0 / jnp.maximum(n_cover, 1)                # an apple in k squares pays 1/k each
    rewards = (self.reward * jnp.sum(eaten * share, axis=(1, 2))).astype(jnp.float32)
    raw_rewards = rewards
    if self.payoff_mode == "common":
      rewards = jnp.full_like(raw_rewards, raw_rewards.sum())
    elif self.payoff_mode == "zero-sum":
      rewards = raw_rewards - raw_rewards[::-1]
    apples = state.apples & (n_cover == 0)

    sent = msg if self.comm_enabled else jnp.full_like(msg, NO_MSG)
    t = state.t + 1
    done = t >= self.max_steps
    new_state = State(pos=pos, apples=apples, msg=sent, t=t)
    info = {
        "raw_rewards": raw_rewards,
        "episode_done": done,
        "episode_length": t,
        "eaten": jnp.sum(eaten, axis=(1, 2)),            # apples in each agent's square
        "shared": jnp.sum(state.apples & (n_cover >= 2)),  # apples in two or more squares
        "apples_left": jnp.sum(apples),
        "sent": sent,                        # message each agent sent; -1 if the channel is off
        "pos": pos,                          # (N, 2) where each agent stands and eats this step
    }
    return self.get_obs(new_state), new_state, rewards, done, info

  def step(self, key, state, actions):
    obs_st, st, rewards, done, info = self.step_env(state, actions)
    obs_re, st_re = self.reset(key)
    st = jax.tree.map(lambda a, b: jnp.where(done, a, b), st_re, st)
    obs = jnp.where(done, obs_re, obs_st)
    return obs, st, rewards, done, info

  # -------------------------------------------------------------------- obs
  def _obs_one(self, state, a):
    n = self.num_agents
    p = state.pos[a]
    shape = (self.view_size, self.view_size)
    ys = p[1] + self._view_off                           # grid row of each view row
    xs = p[0] + self._view_off
    if self.wrap:
      ys, xs = ys % self.height, xs % self.width
      apple = state.apples[ys[:, None], xs[None, :]]
    else:                                                # rows and columns off the grid are empty
      inside = (((ys >= 0) & (ys < self.height))[:, None]
                & ((xs >= 0) & (xs < self.width))[None, :])
      apple = inside & state.apples[jnp.clip(ys, 0, self.height - 1)[:, None],
                                    jnp.clip(xs, 0, self.width - 1)[None, :]]
    full = lambda v: jnp.full(shape, v, jnp.float32)
    planes = [apple.astype(jnp.float32) if self.see_apples else jnp.zeros(shape, jnp.float32)]
    for j in range(1, n):
      o = state.pos[(a + j) % n]
      if self.see_other:                # a row or column off the grid matches no agent
        planes.append(((ys == o[1])[:, None] & (xs == o[0])[None, :]).astype(jnp.float32))
      else:
        planes.append(jnp.zeros(shape, jnp.float32))
    planes += [full(p[0] / self.width), full(p[1] / self.height),
               full((state.t % self._period[a]) == 0), full(self._speed[a])]
    if self.show_other_pos:              # scaled as the agent's own position is
      for j in range(1, n):
        o = state.pos[(a + j) % n]
        planes += [full(o[0] / self.width), full(o[1] / self.height)]
    planes += [full(state.msg[(a + j) % n]) for j in range(1, n)]
    return jnp.stack(planes, -1)

  def get_obs(self, state):
    return jnp.stack([self._obs_one(state, a) for a in range(self.num_agents)])
