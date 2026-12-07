"""Checks for the JAX foraging env (run inside a Slurm job):
  python -m commsjax.test_forage_env
Prints PASS/FAIL per check; exit status 1 if anything failed.

The main check replays random episodes in a second, loop-based numpy version
of the rules written here, and compares positions, apples, rewards and
observations at every step. It runs on the default 40x40 grid and on small
grids, where wrapping and shared apples happen all the time and a mix-up of
x and y would show, with 2, 3 and 4 agents, with a slow agent, with the
one-bit messages of the first version of the game, and with walls in place
of the wrapping edges.

The last section plays scripted routes on the third experiment's game (10x10
with walls, an apple on every cell, agents that see neither apples nor each
other) from every pair of spawn cells, to give its returns a scale.
"""
import sys

import jax
import jax.numpy as jnp
import numpy as np

from commsjax import forage_env as F

DELTA = {F.STAY: (0, 0), F.NORTH: (0, -1), F.EAST: (1, 0), F.SOUTH: (0, 1),
         F.WEST: (-1, 0)}
failed = []


def check(cond, name, detail=""):
  print(("PASS" if cond else "FAIL"), name, detail, flush=True)
  if not cond:
    failed.append(name)


def ch(env, name):
  return env.channels.index(name)


def state(env, pos, apples, msg=None, t=0):
  """A hand-made state. `apples` is an (H, W) bool array or a list of (x, y)."""
  if not isinstance(apples, np.ndarray):
    grid = np.zeros((env.height, env.width), bool)
    for x, y in apples:
      grid[y, x] = True
    apples = grid
  msg = [F.NO_MSG] * env.num_agents if msg is None else msg
  return F.State(pos=jnp.array(pos, jnp.int32), apples=jnp.asarray(apples),
                 msg=jnp.array(msg, jnp.int32), t=jnp.int32(t))


def act(env, *ms):
  """Actions from move, message, move, message, ... (one pair per agent)."""
  assert len(ms) == 2 * env.num_agents
  return jnp.array([F.encode_action(m, s, env.vocab) for m, s in zip(ms[::2], ms[1::2])])


def still(env):
  return act(env, *([F.STAY, 0] * env.num_agents))


def rollout(env, seed, n_envs, n_steps, actions=None, auto_reset=False):
  """Random actions unless `actions` (num_agents,) is given. Returns the first
  observation and state, and per-step actions, states, rewards, done, info
  and observations with a leading (n_steps, n_envs) shape."""
  def run(key):
    k0, k1 = jax.random.split(key)
    obs0, st0 = jax.vmap(env.reset)(jax.random.split(k0, n_envs))

    def f(st, k):
      ka, ks = jax.random.split(k)
      a = (jax.random.randint(ka, (n_envs, env.num_agents), 0, env.num_actions)
           if actions is None else jnp.tile(actions, (n_envs, 1)))
      if auto_reset:
        obs, st2, rew, done, info = jax.vmap(env.step)(
            jax.random.split(ks, n_envs), st, a)
      else:
        obs, st2, rew, done, info = jax.vmap(env.step_env)(st, a)
      return st2, (a, st2, rew, done, info, obs)

    _, out = jax.lax.scan(f, st0, jax.random.split(k1, n_steps))
    return obs0, st0, out
  return jax.tree.map(np.asarray, jax.jit(run)(jax.random.PRNGKey(seed)))


# ------------------------------------------------- reference rules in numpy
def period(env, a):
  return env.slow_every if a == 0 else 1


def ref_step(env, pos, apples, moves, t):
  """One step of the rules. Also returns the largest number of agents that
  split one apple."""
  H, W, r, N = env.height, env.width, env.eat_radius, env.num_agents
  moves = [m if t % period(env, a) == 0 else F.STAY for a, m in enumerate(moves)]
  inside = lambda x, y: 0 <= x < W and 0 <= y < H
  new = []
  for (x, y), m in zip(pos, moves):
    nx, ny = x + DELTA[m][0], y + DELTA[m][1]
    if env.wrap:
      new.append((nx % W, ny % H))
    else:                                   # a wall: the agent stays where it is
      new.append((nx, ny) if inside(nx, ny) else (x, y))
  pos = new
  cells = []
  for x, y in pos:
    square = [(x + dx, y + dy) for dx in range(-r, r + 1) for dy in range(-r, r + 1)]
    cells.append({(cx % W, cy % H) for cx, cy in square} if env.wrap
                 else {c for c in square if inside(*c)})
  rew = [0.0] * N
  most = 0
  for a in range(N):
    for c in cells[a]:
      if apples[c[1], c[0]]:
        k = sum(c in cells[b] for b in range(N))
        rew[a] += env.reward / k
        most = max(most, k)
  apples = apples.copy()
  for cx, cy in set().union(*cells):
    apples[cy, cx] = False
  return pos, apples, rew, most


def ref_obs(env, pos, apples, msg, t, a):
  H, W, r, N = env.height, env.width, env.view_radius, env.num_agents
  x, y = pos[a]
  out = np.zeros(env.obs_shape, np.float32)
  for i in range(env.view_size):
    for j in range(env.view_size):
      cx, cy = x + j - r, y + i - r
      if env.wrap:
        cx, cy = cx % W, cy % H
      elif not (0 <= cx < W and 0 <= cy < H):
        continue                            # off the grid: nothing there
      out[i, j, ch(env, "apple")] = env.see_apples and apples[cy, cx]
      for k in range(1, N):
        out[i, j, ch(env, f"other_{k}")] = env.see_other and (cx, cy) == pos[(a + k) % N]
  out[..., ch(env, "pos_x")] = x / W
  out[..., ch(env, "pos_y")] = y / H
  out[..., ch(env, "can_move")] = t % period(env, a) == 0
  out[..., ch(env, "speed")] = 1 / period(env, a)
  for k in range(1, N):
    out[..., ch(env, f"msg_{k}")] = msg[(a + k) % N]
  return out


def obs_diff(env, want, got):
  """(all channels but the position identical, largest gap in the position
  channels). The position channels are x / width in float32; the env and
  numpy can round that division differently in the last bit, so they get a
  tolerance."""
  position = [ch(env, "pos_x"), ch(env, "pos_y")]
  exact = [i for i in range(len(env.channels)) if i not in position]
  return (np.array_equal(want[..., exact], got[..., exact]),
          float(np.abs(want[..., position] - got[..., position]).max()))


def compare_with_reference(env, label, n_envs, n_steps, seed, want_split=2):
  N = env.num_agents
  obs0, st0, (a, st, rew, done, info, obs) = rollout(env, seed, n_envs, n_steps)
  ok_pos = ok_apples = ok_rew = ok_obs = ok_obs0 = True
  n_shared = n_wrapped = n_stopped = most = 0
  gap = 0.0
  for e in range(n_envs):
    pos = [tuple(int(v) for v in st0.pos[e, i]) for i in range(N)]
    apples = st0.apples[e].copy()
    msg = [F.NO_MSG] * N
    for i in range(N):
      same, g = obs_diff(env, ref_obs(env, pos, apples, msg, 0, i), obs0[e, i])
      ok_obs0 &= same
      gap = max(gap, g)
    for t in range(n_steps):
      moves, sent = a[t, e] // env.vocab, a[t, e] % env.vocab
      old = pos
      pos, apples, r, k = ref_step(env, pos, apples, moves, t)
      most = max(most, k)
      msg = [int(s) for s in sent] if env.comm_enabled else [F.NO_MSG] * N
      n_wrapped += sum(abs(p[0] - q[0]) > 1 or abs(p[1] - q[1]) > 1
                       for p, q in zip(pos, old))
      n_stopped += sum(p == q and m != F.STAY and t % period(env, i) == 0
                       for i, (p, q, m) in enumerate(zip(pos, old, moves)))
      n_shared += int(info["shared"][t, e])
      ok_pos &= all(tuple(st.pos[t, e, i]) == pos[i] for i in range(N))
      ok_apples &= np.array_equal(st.apples[t, e], apples)
      ok_rew &= np.allclose(rew[t, e], r)
      for i in range(N):
        same, g = obs_diff(env, ref_obs(env, pos, apples, msg, t + 1, i), obs[t, e, i])
        ok_obs &= same
        gap = max(gap, g)
  detail = (f"{n_envs} episodes x {n_steps} steps, {n_wrapped} edge crossings, "
            f"{n_stopped} moves stopped by a wall, "
            f"{n_shared} shared apples, up to {most} agents on one apple")
  check(ok_obs0, f"{label}: first observation matches the reference (all channels but position)")
  check(ok_pos, f"{label}: positions match the reference", detail)
  check(ok_apples, f"{label}: apple grids match the reference")
  check(ok_rew, f"{label}: rewards match the reference")
  check(ok_obs, f"{label}: observations match the reference (all channels but position)")
  check(gap < 1e-6, f"{label}: position channels match the reference",
        f"largest gap {gap:.1e}")
  # (most >= 2 is the same as n_shared > 0: some apple lay in two squares.)
  edges = (n_wrapped > 0 and n_stopped == 0) if env.wrap else (n_stopped > 0 and n_wrapped == 0)
  check(edges and most >= want_split,
        f"{label}: the comparison covered {'edge crossings' if env.wrap else 'moves into a wall'}"
        + (f" and apples split {want_split} ways" if want_split > 1 else ""))
  # Reward paid out equals apples removed, every step.
  before = np.concatenate([st0.apples[None], st.apples[:-1]]).sum((2, 3))
  removed = before - st.apples.sum((2, 3))
  check(np.allclose(rew.sum(-1), env.reward * removed, atol=1e-4),
        f"{label}: reward paid equals apples removed, every step")
  grown = np.concatenate([st0.apples[None], st.apples[:-1]]) < st.apples
  check(not grown.any(), f"{label}: no apple ever appears during an episode")


env = F.ForageCommsEnv()
H, W = env.height, env.width
APPLE, OTHER, MSG = ch(env, "apple"), ch(env, "other_1"), ch(env, "msg_1")
check(env.num_agents == 2 and env.vocab == 16 and env.num_actions == 80
      and env.slow_every == 1 and env.apple_spread == 0 and env.see_other
      and env.wrap and env.see_apples,
      "defaults: 2 agents, messages 0..15, 80 actions, nobody slow, fixed apple rate, "
      "others and apples visible, edges wrap")
check(env.channels == ("apple", "other_1", "pos_x", "pos_y", "can_move", "speed", "msg_1")
      and env.num_plain == 6 and env.obs_shape == (7, 7, 7),
      "2 agents: the seven observation channels, in order")
moves, msgs = F.decode_action(np.arange(80), 16)
check(sorted(zip(moves.tolist(), msgs.tolist())) == [(m, s) for m in range(5) for s in range(16)]
      and all(F.encode_action(m, s, 16) == i for i, (m, s) in enumerate(zip(moves, msgs))),
      "the 80 actions are every move with every message, and encode/decode agree")

small = F.ForageCommsEnv(height=8, width=11, apple_prob=0.6, max_steps=30)
small_hidden = F.ForageCommsEnv(height=8, width=11, apple_prob=0.6, max_steps=30,
                                see_other=False)
compare_with_reference(env, "40x40", n_envs=12, n_steps=50, seed=1, want_split=1)
compare_with_reference(small, "11x8", n_envs=24, n_steps=30, seed=2)
compare_with_reference(small_hidden, "11x8 see_other=False", n_envs=24, n_steps=30, seed=3)
# The second experiment's view and eating square (5x5 and the agent's own
# cell), on a grid small enough that the two agents often meet.
tiny = F.ForageCommsEnv(height=5, width=6, apple_prob=0.8, view_radius=2,
                        eat_radius=0, max_steps=30)
compare_with_reference(tiny, "6x5, 5x5 view, 1x1 eating", n_envs=64, n_steps=30, seed=4)
# One-bit messages, as in the first version of the game.
bit = F.ForageCommsEnv(height=8, width=11, apple_prob=0.6, max_steps=30, vocab=2)
check(bit.num_actions == 10, "vocab=2: ten actions, 2 * move + bit")
compare_with_reference(bit, "11x8 one-bit messages", n_envs=24, n_steps=30, seed=5)
# More agents, a slow agent, and no channel. Three or four squares over one
# uneaten apple happen almost only on an episode's first step, so these use
# small grids and many episodes.
three = F.ForageCommsEnv(height=6, width=7, apple_prob=0.6, max_steps=30, num_agents=3,
                         vocab=5)
four = F.ForageCommsEnv(height=5, width=6, apple_prob=0.8, view_radius=2, max_steps=30,
                        num_agents=4, vocab=3)
slow2 = F.ForageCommsEnv(height=8, width=11, apple_prob=0.6, max_steps=30, slow_every=2)
slow3 = F.ForageCommsEnv(height=6, width=7, apple_prob=0.6, max_steps=30, slow_every=3,
                         num_agents=3, comm_enabled=False)
compare_with_reference(three, "7x6, 3 agents", n_envs=96, n_steps=30, seed=6, want_split=3)
compare_with_reference(four, "6x5, 4 agents", n_envs=96, n_steps=30, seed=7, want_split=4)
compare_with_reference(slow2, "11x8, agent 0 moves every 2nd step", n_envs=24, n_steps=30, seed=8)
compare_with_reference(slow3, "7x6, 3 agents, agent 0 every 3rd step, no channel",
                       n_envs=96, n_steps=30, seed=9, want_split=3)
# Walls in place of wrapping: with the default view and eating square, with
# 3 agents, with apples and other agents hidden, and the third experiment's
# game itself (10x10, an apple on every cell, nothing in the view).
walls = F.ForageCommsEnv(height=7, width=9, apple_prob=0.6, max_steps=30, wrap=False)
walls3 = F.ForageCommsEnv(height=5, width=6, apple_prob=0.8, view_radius=2, max_steps=30,
                          num_agents=3, vocab=5, wrap=False)
walls_blind = F.ForageCommsEnv(height=4, width=5, apple_prob=1.0, view_radius=1, eat_radius=0,
                               max_steps=30, wrap=False, see_apples=False, see_other=False)
blind = F.ForageCommsEnv(height=10, width=10, apple_prob=1.0, view_radius=0, eat_radius=0,
                         max_steps=50, wrap=False, see_apples=False, see_other=False)
compare_with_reference(walls, "9x7 with walls", n_envs=24, n_steps=30, seed=13)
compare_with_reference(walls3, "6x5 with walls, 3 agents", n_envs=96, n_steps=30, seed=14,
                       want_split=3)
compare_with_reference(walls_blind, "5x4 with walls, nothing visible, 1x1 eating",
                       n_envs=64, n_steps=30, seed=15)
compare_with_reference(blind, "experiment 3's game", n_envs=24, n_steps=50, seed=16, want_split=1)

# --- reset ---------------------------------------------------------------
obs, st = jax.tree.map(np.asarray, jax.vmap(env.reset)(
    jax.random.split(jax.random.PRNGKey(0), 4000)))
check(obs.shape == (4000, 2, 7, 7, 7), "observation is a 7x7 view per agent", str(obs.shape))
check(st.apples.shape == (4000, 40, 40), "grid is 40x40")
dens = st.apples.mean()
check(abs(dens - 0.2) < 0.002, "apple density is 20% at reset", f"{dens:.4f}")
per_ep = st.apples.mean((1, 2))
check(per_ep.std() < 0.012, "with a fixed apple rate, episodes differ only by chance",
      f"std of the per-episode density {per_ep.std():.4f} (0.0100 for independent cells)")
per_cell = st.apples.mean(0)
check(per_cell.min() > 0.15 and per_cell.max() < 0.25, "every cell gets apples at the same rate",
      f"per-cell rate {per_cell.min():.3f}-{per_cell.max():.3f}")
check(st.pos.min() == 0 and st.pos[..., 0].max() == W - 1 and st.pos[..., 1].max() == H - 1,
      "spawns cover the whole grid")
quart = np.stack([np.bincount(st.pos[:, i, d] * 4 // (W, H)[d], minlength=4) / 4000
                  for i in (0, 1) for d in (0, 1)])
check(np.all(np.abs(quart - 0.25) < 0.03), "spawns are uniform in x and y for both agents",
      f"quarter shares {quart.min():.3f}-{quart.max():.3f}")
corr = np.corrcoef(st.pos[:, 0, 0], st.pos[:, 1, 0])[0, 1]
check(abs(corr) < 0.05, "the two spawns are independent", f"corr(x0, x1)={corr:.3f}")
check(np.all(st.t == 0) and np.all(st.msg == F.NO_MSG) and np.all(obs[..., MSG] == F.NO_MSG),
      "an episode starts at t=0 with no message (-1) for either agent")
check(np.all(obs[..., ch(env, "can_move")] == 1) and np.all(obs[..., ch(env, "speed")] == 1),
      "without a slow agent, can_move and speed are 1 for both agents")
_, st_s = jax.tree.map(np.asarray, jax.vmap(small.reset)(
    jax.random.split(jax.random.PRNGKey(3), 2000)))
check(st_s.apples.shape == (2000, 8, 11) and st_s.pos.min() == 0
      and st_s.pos[..., 0].max() == 10 and st_s.pos[..., 1].max() == 7,
      "on an 11x8 grid spawns use the whole grid and stay inside it",
      f"x up to {st_s.pos[..., 0].max()}, y up to {st_s.pos[..., 1].max()}")

# --- moves and wrapping --------------------------------------------------
s = state(env, [[0, 0], [W - 1, H - 1]], [])
for m, want0, want1 in [(F.STAY, (0, 0), (W - 1, H - 1)), (F.NORTH, (0, H - 1), (W - 1, H - 2)),
                        (F.WEST, (W - 1, 0), (W - 2, H - 1)), (F.SOUTH, (0, 1), (W - 1, 0)),
                        (F.EAST, (1, 0), (0, H - 1))]:
  _, s2, _, _, _ = env.step_env(s, act(env, m, 0, m, 0))
  got = [tuple(int(v) for v in s2.pos[i]) for i in (0, 1)]
  check(got == [want0, want1], f"move {m} from two corners (wraps at the edges)", str(got))
_, s2, _, _, _ = env.step_env(s, act(env, F.EAST, 15, F.STAY, 9))
check(tuple(int(v) for v in s2.pos[0]) == (1, 0) and tuple(int(v) for v in s2.pos[1]) == (W - 1, H - 1),
      "an agent can move and send a message in one step")

# --- eating and rewards --------------------------------------------------
for mode in ("mixed", "common", "zero-sum"):
  payoff_env = F.ForageCommsEnv(height=5, width=5, eat_radius=0, payoff_mode=mode)
  payoff_state = state(payoff_env, [(0, 0), (2, 2)], [(0, 0)])
  _, _, payoff, _, info = jax.jit(payoff_env.step_env)(payoff_state, still(payoff_env))
  expected = {"mixed": [1, 0], "common": [1, 1], "zero-sum": [1, -1]}[mode]
  check(np.allclose(payoff, expected) and np.allclose(info["raw_rewards"], [1, 0]),
        f"{mode} payoff transforms individual apple rewards")

for mode in ("common", "zero-sum"):
  try:
    F.ForageCommsEnv(num_agents=3, payoff_mode=mode)
    check(False, f"{mode} rejects more than two agents")
  except ValueError:
    check(True, f"{mode} rejects more than two agents")
full = np.ones((H, W), bool)
_, s2, r, _, info = env.step_env(state(env, [[10, 10], [30, 30]], full), still(env))
check(np.allclose(r, [9, 9]) and int(s2.apples.sum()) == H * W - 18,
      "an agent eats the 3x3 square around itself", f"rewards {np.asarray(r)}")
gone = np.argwhere(~np.asarray(s2.apples))
want = sorted((y, x) for c in (10, 30) for y in (c - 1, c, c + 1) for x in (c - 1, c, c + 1))
check(sorted(map(tuple, gone)) == want, "only those 18 cells are emptied")
_, s2, r, _, _ = env.step_env(state(env, [[0, 0], [20, 20]], full), still(env))
corner = {(y % H, x % W) for y in (-1, 0, 1) for x in (-1, 0, 1)}
gone = {tuple(c) for c in np.argwhere(~np.asarray(s2.apples))}
check(np.allclose(r, [9, 9]) and corner <= gone, "eating wraps round the edges",
      f"corner cells emptied: {sorted(corner)}")
_, s2, r, _, info = env.step_env(state(env, [[5, 5], [5, 5]], full), still(env))
check(np.allclose(r, [4.5, 4.5]) and int(s2.apples.sum()) == H * W - 9 and int(info["shared"]) == 9,
      "two agents on one cell split all 9 apples", f"rewards {np.asarray(r)}")
_, s2, r, _, info = env.step_env(state(env, [[5, 5], [7, 5]], full), still(env))
check(np.allclose(r, [7.5, 7.5]) and int(s2.apples.sum()) == H * W - 15 and int(info["shared"]) == 3,
      "overlapping squares: shared apples pay half each and are removed once",
      f"rewards {np.asarray(r)}")
_, s2, r, _, _ = env.step_env(state(env, [[5, 5], [20, 20]], [(5, 4), (6, 6)]), still(env))
check(np.allclose(r, [2, 0]), "rewards are individual", f"rewards {np.asarray(r)}")
_, s2, r, _, _ = env.step_env(state(env, [[5, 5], [20, 20]], [(7, 5), (4, 5)]),
                              act(env, F.EAST, 0, F.STAY, 0))
check(np.allclose(r, [1, 0]) and bool(s2.apples[5, 4]),
      "agents move first and then eat", f"rewards {np.asarray(r)}")
_, s2, r, _, _ = env.step_env(state(env, [[5, 5], [20, 20]], [(7, 5), (5, 7), (7, 7)]), still(env))
check(np.allclose(r, [0, 0]) and int(s2.apples.sum()) == 3, "apples 2 cells away are not eaten")
env2 = F.ForageCommsEnv(reward=2.5)
_, _, r, _, _ = env2.step_env(state(env2, [[5, 5], [7, 5]], full), still(env2))
check(np.allclose(r, [2.5 * 7.5] * 2), "the reward argument scales every payment")

# --- view ----------------------------------------------------------------
s = state(env, [[0, 0], [20, 20]], [(W - 1, H - 1), (3, 0), (4, 0), (0, 3), (0, H - 3), (W - 4, 0)])
v = np.asarray(env.get_obs(s))[0, ..., APPLE]
want = np.zeros((7, 7), np.float32)
want[2, 2] = want[3, 6] = want[6, 3] = want[0, 3] = 1    # (4,0) and (W-4,0) are out of view
check(np.array_equal(v, want), "the view is 7x7, centred, north up, and wraps", f"{int(v.sum())} apples seen")

# --- own position, and the other agent only inside the view --------------
rng = np.random.default_rng(0)
apples = rng.random((H, W)) < 0.2
s = state(env, [[13, 27], [14, 27]], apples)
o = np.asarray(env.get_obs(s))
check(np.allclose(o[0, ..., ch(env, "pos_x")], 13 / W) and np.allclose(o[0, ..., ch(env, "pos_y")], 27 / H)
      and np.allclose(o[1, ..., ch(env, "pos_x")], 14 / W), "each agent sees its own x/width and y/height")
o = np.asarray(env.get_obs(state(env, [[0, 0], [W - 1, 1]], [])))
want = np.zeros((7, 7), np.float32)
want[4, 2] = 1
back = np.zeros((7, 7), np.float32)
back[2, 4] = 1
check(np.array_equal(o[0, ..., OTHER], want) and np.array_equal(o[1, ..., OTHER], back),
      "the other agent's cell is marked in the view, across the edge too")
o = np.asarray(env.get_obs(state(env, [[9, 9], [9, 9]], [])))
centre = np.zeros((7, 7), np.float32)
centre[3, 3] = 1
check(np.array_equal(o[0, ..., OTHER], centre) and np.array_equal(o[1, ..., OTHER], centre),
      "two agents on one cell see each other in the centre cell")
o = np.asarray(env.get_obs(state(env, [[0, 0], [3, H - 3]], [])))
check(o[0, 0, 6, OTHER] == 1 and o[0, ..., OTHER].sum() == 1,
      "an agent 3 cells away diagonally is shown in the corner of the view")
o = np.asarray(env.get_obs(state(env, [[0, 0], [4, 0]], [])))
check(not o[..., OTHER].any(), "an agent 4 cells away is not shown")
far1 = np.asarray(env.get_obs(state(env, [[13, 27], [2, 9]], apples)))
far2 = np.asarray(env.get_obs(state(env, [[13, 27], [30, 30]], apples)))
check(np.array_equal(far1[0], far2[0]),
      "outside the view, the other agent's position changes nothing in the observation")
hidden = F.ForageCommsEnv(see_other=False)
near = np.asarray(hidden.get_obs(state(hidden, [[13, 27], [14, 27]], apples)))
far = np.asarray(hidden.get_obs(state(hidden, [[13, 27], [2, 9]], apples)))
check(np.array_equal(near[0], far[0]) and not near[..., OTHER].any(),
      "see_other=False: the observation never depends on where the other agent is")

# --- communication -------------------------------------------------------
_, s0 = env.reset(jax.random.PRNGKey(5))
o1, s1, _, _, info = env.step_env(s0, act(env, F.STAY, 7, F.NORTH, 0))
o1 = np.asarray(o1)
check(np.all(o1[1, ..., MSG] == 7) and np.all(o1[0, ..., MSG] == 0)
      and list(np.asarray(s1.msg)) == [7, 0] and list(np.asarray(info["sent"])) == [7, 0],
      "a message reaches the other agent in the next observation, and not the agent that sent it")
o2, s2, _, _, _ = env.step_env(s1, act(env, F.STAY, 3, F.STAY, 15))
o2 = np.asarray(o2)
check(np.all(o2[1, ..., MSG] == 3) and np.all(o2[0, ..., MSG] == 15),
      "a message lasts one step and the channel works both ways")
seen = [float(np.asarray(env.step_env(s0, act(env, F.STAY, m, F.STAY, 0))[0])[1, 0, 0, MSG])
        for m in range(16)]
check(seen == list(range(16)), "each of the 16 messages arrives as itself")
mute = F.ForageCommsEnv(comm_enabled=False)
o, s, _, _, info = mute.step_env(s0, act(mute, F.STAY, 7, F.STAY, 3))
check(np.all(np.asarray(o)[..., MSG] == F.NO_MSG) and np.all(np.asarray(s.msg) == F.NO_MSG)
      and np.all(np.asarray(info["sent"]) == F.NO_MSG),
      "comm_enabled=False: both agents keep receiving -1 (no message)")
same = [np.array_equal(np.asarray(env.step_env(s0, act(env, F.EAST, b, F.SOUTH, c))[k]),
                       np.asarray(env.step_env(s0, act(env, F.EAST, 0, F.SOUTH, 0))[k]))
        for b, c in [(1, 0), (0, 9), (15, 15)] for k in (2, 3)]
p = [np.array_equal(np.asarray(env.step_env(s0, act(env, F.EAST, 15, F.SOUTH, 6))[1].pos),
                    np.asarray(env.step_env(s0, act(env, F.EAST, 0, F.SOUTH, 0))[1].pos))]
check(all(same + p), "sending a message changes neither rewards nor positions")

# --- episode length and reset --------------------------------------------
_, _, (a, st, rew, done, info, obs) = rollout(env, 7, 64, 50)
check(not done[:49].any() and done[49].all() and np.all(info["episode_length"][49] == 50),
      "an episode lasts exactly 50 steps")
_, st0, (a, st, rew, done, info, obs) = rollout(env, 8, 256, 120, auto_reset=True)
check(done[49].all() and done[99].all() and done.sum() == 2 * 256,
      "step() ends an episode every 50 steps")
check(np.all(st.t[49] == 0) and np.all(st.msg[49] == F.NO_MSG) and np.all(obs[49][..., MSG] == F.NO_MSG),
      "after the last step, step() returns a fresh episode with no message")
left, fresh = info["apples_left"][49].mean(), st.apples[49].sum((1, 2)).mean()
check(abs(fresh / (H * W) - 0.2) < 0.01 and left < fresh, "the fresh episode has a new 20% apple grid",
      f"apples left {left:.0f}, after reset {fresh:.0f}")
check(not np.array_equal(st.pos[48], st.pos[49]) and not np.array_equal(st.apples[49, 0], st.apples[49, 1]),
      "the fresh episode has new spawns, and each env gets its own grid")
grown = (st.apples[:-1] < st.apples[1:]).any((2, 3))
only_at_reset = not np.delete(grown, [48, 98], axis=0).any()
check(only_at_reset, "with step(), apples appear only at a reset")
check(np.all(st.t[50] == 1) and not done[50].any(), "the next episode then runs normally")

# --- the second experiment's settings: 20x20, 5x5 view, 1x1 eating, 300 steps
e2 = F.ForageCommsEnv(height=20, width=20, view_radius=2, eat_radius=0, max_steps=300)
full2 = np.ones((20, 20), bool)
o, s = jax.tree.map(np.asarray, jax.vmap(e2.reset)(jax.random.split(jax.random.PRNGKey(0), 2000)))
check(o.shape == (2000, 2, 5, 5, 7) and s.apples.shape == (2000, 20, 20)
      and s.pos.max() == 19 and abs(s.apples.mean() - 0.2) < 0.005,
      "experiment 2: 20x20 grid, 5x5 view, 20% apples", f"obs {o.shape[2:]}, density {s.apples.mean():.3f}")
_, s2, r, _, _ = e2.step_env(state(e2, [[5, 5], [10, 10]], full2), still(e2))
check(np.allclose(r, [1, 1]) and int(s2.apples.sum()) == 398 and not bool(s2.apples[5, 5]),
      "experiment 2: an agent eats only the apple on its own cell", f"rewards {np.asarray(r)}")
_, s3, r, _, _ = e2.step_env(s2, act(e2, F.STAY, 0, F.EAST, 0))
check(np.allclose(r, [0, 1]) and int(s3.apples.sum()) == 397,
      "experiment 2: standing on an emptied cell pays nothing; a new cell pays 1")
_, s2, r, _, info = e2.step_env(state(e2, [[5, 5], [5, 5]], full2), still(e2))
check(np.allclose(r, [0.5, 0.5]) and int(s2.apples.sum()) == 399 and int(info["shared"]) == 1,
      "experiment 2: two agents on one cell split its apple", f"rewards {np.asarray(r)}")
_, s2, r, _, info = e2.step_env(state(e2, [[5, 5], [6, 5]], full2), still(e2))
check(np.allclose(r, [1, 1]) and int(info["shared"]) == 0,
      "experiment 2: neighbouring agents share nothing")
v = np.asarray(e2.get_obs(state(e2, [[0, 0], [10, 10]], [(18, 18), (2, 2), (3, 0), (0, 17)])))[0, ..., APPLE]
want = np.zeros((5, 5), np.float32)
want[0, 0] = want[4, 4] = 1                              # (3,0) and (0,17) are out of view
check(np.array_equal(v, want), "experiment 2: the view is 5x5 and wraps", f"{int(v.sum())} apples seen")
_, _, (_, _, rew2, done2, info2, _) = rollout(e2, 9, 256, 300)
check(not done2[:299].any() and done2[299].all(), "experiment 2: an episode lasts exactly 300 steps")
print("INFO experiment 2, random actions: mean return per agent",
      np.round(rew2.sum(0).mean(0), 2), "of 80 apples; left at the end",
      np.round(info2["apples_left"][299].mean(), 1), flush=True)

# --- three and four agents -----------------------------------------------
e3 = F.ForageCommsEnv(num_agents=3)
check(e3.channels == ("apple", "other_1", "other_2", "pos_x", "pos_y", "can_move", "speed",
                      "msg_1", "msg_2") and e3.num_plain == 7 and e3.obs_shape == (7, 7, 9),
      "3 agents: nine observation channels, in order")
o, s = jax.tree.map(np.asarray, jax.vmap(e3.reset)(jax.random.split(jax.random.PRNGKey(1), 3000)))
corr = [abs(np.corrcoef(s.pos[:, i, 0], s.pos[:, j, 0])[0, 1]) for i, j in [(0, 1), (0, 2), (1, 2)]]
check(o.shape == (3000, 3, 7, 7, 9) and s.pos.shape == (3000, 3, 2) and max(corr) < 0.06,
      "3 agents: three independent spawns and one observation each", f"largest |corr| {max(corr):.3f}")
# The agents stand at x = 10, 11 and 13 in one row, and agent i sends i + 1.
s = state(e3, [[10, 10], [11, 10], [13, 10]], [])
o, s2, _, _, _ = e3.step_env(s, act(e3, F.STAY, 1, F.STAY, 2, F.STAY, 3))
o = np.asarray(o)
col = lambda a, name: int(np.argmax(o[a, 3, :, ch(e3, name)]))   # column of the mark in the centre row
marks = [[col(a, "other_1") - 3, col(a, "other_2") - 3] for a in range(3)]
check(marks == [[1, 3], [2, -1], [-3, -2]] and all(o[a, ..., ch(e3, n)].sum() == 1
                                                   for a in range(3) for n in ("other_1", "other_2")),
      "3 agents: other_1 marks the next agent and other_2 the one after, counting round",
      f"offsets in x seen by agents 0, 1, 2: {marks}")
got = [[float(o[a, 0, 0, ch(e3, "msg_1")]), float(o[a, 0, 0, ch(e3, "msg_2")])] for a in range(3)]
check(got == [[2, 3], [3, 1], [1, 2]],
      "3 agents: msg_1 is the next agent's message and msg_2 that of the one after",
      f"received by agents 0, 1, 2: {got}")
full3 = np.ones((H, W), bool)
_, s2, r, _, info = e3.step_env(state(e3, [[5, 5], [5, 5], [5, 5]], full3), still(e3))
check(np.allclose(r, [3, 3, 3]) and int(s2.apples.sum()) == H * W - 9 and int(info["shared"]) == 9,
      "3 agents on one cell get a third of each of the 9 apples", f"rewards {np.asarray(r)}")
_, s2, r, _, info = e3.step_env(state(e3, [[5, 5], [5, 5], [7, 5]], full3), still(e3))
check(np.allclose(r, [3 + 3 / 3, 3 + 3 / 3, 6 + 3 / 3]) and int(s2.apples.sum()) == H * W - 15
      and int(info["shared"]) == 9,
      "3 agents: an apple pays 1/k to each of the k agents whose squares hold it",
      f"rewards {np.asarray(r)}")
_, s2, r, _, info = e3.step_env(state(e3, [[5, 5], [20, 20], [30, 30]], full3), still(e3))
check(np.allclose(r, [9, 9, 9]) and int(info["shared"]) == 0, "3 agents apart share nothing")
e4 = F.ForageCommsEnv(num_agents=4, vocab=4)
o, s = jax.tree.map(np.asarray, jax.vmap(e4.reset)(jax.random.split(jax.random.PRNGKey(2), 100)))
check(o.shape == (100, 4, 7, 7, 11) and e4.num_plain == 8 and e4.num_actions == 20,
      "4 agents: eleven observation channels", str(o.shape))
_, s2, r, _, _ = e4.step_env(state(e4, [[5, 5]] * 4, full3), still(e4))
check(np.allclose(r, [2.25] * 4), "4 agents on one cell get a quarter of each apple", f"rewards {np.asarray(r)}")
o, _, _, _, _ = e4.step_env(state(e4, [[5, 5]] * 4, []), act(e4, F.STAY, 0, F.STAY, 1, F.STAY, 2, F.STAY, 3))
got = [[float(np.asarray(o)[a, 0, 0, ch(e4, f"msg_{j}")]) for j in (1, 2, 3)] for a in range(4)]
check(got == [[1, 2, 3], [2, 3, 0], [3, 0, 1], [0, 1, 2]],
      "4 agents: every agent receives the other three messages, in order round from itself", str(got))

# --- a slow agent --------------------------------------------------------
sl = F.ForageCommsEnv(slow_every=2)
CAN, SPEED = ch(sl, "can_move"), ch(sl, "speed")
s = state(sl, [[10, 10], [10, 20]], [])
xs, can = [], [np.asarray(sl.get_obs(s))[:, 0, 0, CAN].tolist()]
for _ in range(5):
  o, s, _, _, _ = sl.step_env(s, act(sl, F.EAST, 0, F.EAST, 0))
  xs.append([int(s.pos[0, 0]), int(s.pos[1, 0])])
  can.append(np.asarray(o)[:, 0, 0, CAN].tolist())
check(xs == [[11, 11], [11, 12], [12, 13], [12, 14], [13, 15]],
      "slow_every=2: agent 0 moves on steps 1, 3, 5 only; agent 1 on every step", f"x after each step {xs}")
check(can == [[1, 1], [0, 1], [1, 1], [0, 1], [1, 1], [0, 1]],
      "slow_every=2: can_move tells each agent whether its next move will count", str(can))
o = np.asarray(o)
check(np.all(o[0, ..., SPEED] == 0.5) and np.all(o[1, ..., SPEED] == 1),
      "slow_every=2: speed is 0.5 for agent 0 and 1 for agent 1")
o, s2, r, _, info = sl.step_env(state(sl, [[10, 10], [30, 30]], [(11, 10), (12, 10)], t=1),
                                act(sl, F.EAST, 9, F.STAY, 0))
check(tuple(int(v) for v in s2.pos[0]) == (10, 10) and np.allclose(r, [1, 0])
      and float(np.asarray(o)[1, 0, 0, MSG]) == 9,
      "slow_every=2: on a step it can't move, agent 0 stays, still eats and still sends",
      f"position {tuple(int(v) for v in s2.pos[0])}, rewards {np.asarray(r)}")
sl3 = F.ForageCommsEnv(slow_every=3, num_agents=3)
s = state(sl3, [[10, 10], [10, 20], [10, 30]], [])
xs = []
for _ in range(7):
  _, s, _, _, _ = sl3.step_env(s, act(sl3, F.EAST, 0, F.EAST, 0, F.EAST, 0))
  xs.append(int(s.pos[0, 0]))
check(xs == [11, 11, 11, 12, 12, 12, 13] and int(s.pos[1, 0]) == 17 and int(s.pos[2, 0]) == 17,
      "slow_every=3, 3 agents: agent 0 moves on steps 1, 4, 7; the other two on every step",
      f"agent 0's x after each step {xs}")
_, _, (_, st, _, done, _, obs) = rollout(sl, 10, 64, 120, auto_reset=True)
check(np.all(obs[49][:, :, 0, 0, CAN] == 1) and np.all(obs[50][:, 0, 0, 0, CAN] == 0)
      and np.all(obs[50][:, 1, 0, 0, CAN] == 1),
      "slow_every=2: a fresh episode starts with a step on which agent 0 can move")

# --- an apple rate that changes from episode to episode ------------------
var = F.ForageCommsEnv(apple_spread=0.15)
_, s = jax.tree.map(np.asarray, jax.vmap(var.reset)(jax.random.split(jax.random.PRNGKey(4), 4000)))
d = s.apples.mean((1, 2))                                # each episode's apple density
check(abs(d.mean() - 0.2) < 0.005 and abs(d.std() - 0.3 / np.sqrt(12)) < 0.005,
      "apple_spread=0.15: the per-episode density has the mean and spread of uniform(0.05, 0.35)",
      f"mean {d.mean():.4f}, std {d.std():.4f} (uniform: 0.2000, {0.3 / np.sqrt(12):.4f})")
check(0.01 < d.min() < 0.07 and 0.33 < d.max() < 0.39, "apple_spread=0.15: densities run from about 5% to about 35%",
      f"{d.min():.3f} to {d.max():.3f}")
quart = np.histogram(d, [-1, 0.125, 0.2, 0.275, 2])[0] / len(d)
check(np.all(np.abs(quart - 0.25) < 0.03), "apple_spread=0.15: the four quarters of that range are equally likely",
      str(np.round(quart, 3)))
_, _, (_, st, _, done, _, _) = rollout(var, 11, 512, 51, auto_reset=True)
d2 = st.apples[49].mean((1, 2))
check(abs(d2.mean() - 0.2) < 0.015 and d2.std() > 0.07,
      "apple_spread=0.15: step() draws a new rate for every fresh episode",
      f"after the reset: mean {d2.mean():.3f}, std {d2.std():.3f}")
for kw in (dict(apple_prob=0.2, apple_spread=0.3), dict(apple_prob=0.9, apple_spread=0.2),
           dict(apple_spread=-0.1), dict(num_agents=1), dict(slow_every=0)):
  try:
    F.ForageCommsEnv(**kw)
    ok = False
  except ValueError:
    ok = True
  check(ok, f"settings that make no sense are refused: {kw}")

# --- walls and hidden apples ------------------------------------------------
wl = F.ForageCommsEnv(height=4, width=5, max_steps=30, wrap=False)       # 3x3 eating, 7x7 view
every = np.ones((4, 5), bool)
ok = True
for x in range(5):
  for y in range(4):
    for m in range(F.NUM_MOVES):
      _, st, _, _, _ = wl.step_env(state(wl, [(x, y), (2, 2)], []), act(wl, m, 0, F.STAY, 0))
      nx, ny = x + DELTA[m][0], y + DELTA[m][1]
      want = (nx, ny) if 0 <= nx < 5 and 0 <= ny < 4 else (x, y)
      ok &= tuple(int(v) for v in st.pos[0]) == want
check(ok, "walls: from every cell, a move into a wall leaves the agent in place and any other move is carried out")
_, st, rew, _, _ = wl.step_env(state(wl, [(0, 0), (4, 3)], every), still(wl))
left = np.asarray(st.apples)
check(np.allclose(rew, [4, 4]) and not left[:2, :2].any() and not left[2:, 3:].any() and left.sum() == 12,
      "walls: an agent in a corner eats the 4 cells of its square that are on the grid, none across the edge",
      f"rewards {np.asarray(rew)}, {int(left.sum())} of 20 apples left")
o = np.asarray(wl.get_obs(state(wl, [(0, 0), (4, 3)], every)))
want = np.zeros((7, 7), np.float32)
want[3:, 3:] = 1                                   # rows y = 0..3 and columns x = 0..3 of the grid
check(np.array_equal(o[0, :, :, APPLE], want),
      "walls: the view of an agent in a corner shows the grid's cells and nothing off the grid",
      f"{int(o[0, :, :, APPLE].sum())} cells with an apple, 49 in the view")
torus = F.ForageCommsEnv(height=4, width=5, max_steps=30)
o_t = np.asarray(torus.get_obs(state(torus, [(0, 0), (4, 3)], every)))
check(o[..., OTHER].sum() == 0 and o_t[0, 2, 2, OTHER] == 1 and o_t[..., OTHER].sum() >= 2,
      "walls: an agent in the opposite corner is out of view; on the torus it is one cell away")
o = np.asarray(wl.get_obs(state(wl, [(1, 1), (3, 2)], every)))
check(o[0, 4, 5, OTHER] == 1 and o[0, :, :, OTHER].sum() == 1 and o[1, 2, 1, OTHER] == 1
      and o[1, :, :, OTHER].sum() == 1,
      "walls: an agent on the grid shows up at its offset in the other's view, once")
hid = F.ForageCommsEnv(see_apples=False)
obs0, st0, (_, st, rew, _, _, obs) = rollout(hid, 17, 64, 50)
check(obs0[..., APPLE].sum() == 0 and obs[..., APPLE].sum() == 0 and st0.apples.sum() > 0
      and rew.sum() > 0 and obs[..., OTHER].sum() > 0,
      "see_apples=False: the apple channel is empty, and apples are still there to be eaten",
      f"{rew.sum(0).mean():.1f} apples eaten per episode by random agents")

# --- the third experiment's game ---------------------------------------------
# 10x10 with walls, an apple on every cell, 50 steps. An agent is given its
# own position and the other's message, eats the apple under it, and sees
# neither apples nor the other agent.
check(blind.obs_shape == (1, 1, 7) and blind.num_actions == 80, "experiment 3: a 1x1 view of 7 channels, 80 actions")
obs0, st0, (a, st, rew, done, info, obs) = rollout(blind, 18, 256, 50)
check(st0.apples.all() and st0.apples.shape == (256, 10, 10), "experiment 3: every one of the 100 cells starts with an apple")
check(obs0[..., :2].sum() == 0 and obs[..., :2].sum() == 0,
      "experiment 3: the apple and other-agent channels are always empty")
xy = np.concatenate([st0.pos[None], st.pos])       # (51, 256, 2, 2) positions before and after each step
seen = np.concatenate([obs0[None], obs])[:, :, :, 0, 0, :]
check(np.abs(seen[..., ch(blind, "pos_x")] - xy[..., 0] / 10).max() < 1e-6
      and np.abs(seen[..., ch(blind, "pos_y")] - xy[..., 1] / 10).max() < 1e-6
      and np.all(seen[..., ch(blind, "can_move")] == 1) and np.all(seen[..., ch(blind, "speed")] == 1),
      "experiment 3: an agent is given its own position; can_move and speed are always 1")
sent = a % blind.vocab                              # (50, 256, 2)
check(np.all(seen[0, ..., MSG] == F.NO_MSG) and np.array_equal(seen[1:, :, 0, MSG], sent[:, :, 1])
      and np.array_equal(seen[1:, :, 1, MSG], sent[:, :, 0]),
      "experiment 3: the only other input is the message the other agent sent on the step before")
check(rew.max() <= 1 and np.all(rew.sum(0) <= 50) and np.all(info["pos"] == st.pos),
      "experiment 3: an agent eats at most one apple per step, so at most 50 per episode",
      f"random agents: {np.round(rew.sum(0).mean(0), 2)} apples per agent")
check(np.allclose(rew.sum((0, 2)), 100 - st.apples[-1].sum((1, 2))), "experiment 3: apples eaten + apples left = 100")
_, st1, rew1, _, _ = blind.step_env(state(blind, [(3, 3), (7, 2)], np.ones((10, 10), bool)), still(blind))
check(np.allclose(rew1, [1, 1]) and int(st1.apples.sum()) == 98,
      "experiment 3: the apple on the spawn cell is eaten only by an agent that stands on it after a move (here: by staying)")


def circuit(w=10, h=10):
  """A closed route over every cell of the grid, as a list of (x, y): east
  and west along the rows through columns 1 .. w - 1, back north along
  column 0."""
  cells = []
  for y in range(h):
    cells += [(x, y) for x in (range(1, w) if y % 2 == 0 else range(w - 1, 0, -1))]
  return cells + [(0, y) for y in range(h - 1, -1, -1)]


route = circuit()
index = {c: k for k, c in enumerate(route)}
move_to = {d: m for m, d in DELTA.items()}
table = np.zeros((2, 10, 10), np.int32)             # [0]: the move forward along the route, [1]: back
for k, (x, y) in enumerate(route):
  for way, (nx, ny) in enumerate((route[(k + 1) % 100], route[k - 1])):
    table[way, y, x] = move_to[(nx - x, ny - y)]
check(len(set(route)) == 100 and all(abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1
                                      for a, b in zip(route, route[1:] + route[:1])),
      "experiment 3: the scripted route passes every cell once and returns to its start")


def play_routes(e, pos0, back):
  """Every agent follows the route from its cell in pos0 (n, 2, 2), forward,
  or backward where back (n, 2) is True. Returns each agent's apples (n, 2)."""
  n = len(pos0)
  tab = jnp.asarray(table)
  back = jnp.asarray(back).astype(jnp.int32)

  def f(st, _):
    move = tab[back, st.pos[..., 1], st.pos[..., 0]]
    _, st, rew, _, _ = jax.vmap(e.step_env)(st, move * e.vocab)
    return st, rew
  st0 = F.State(pos=jnp.asarray(pos0, jnp.int32), apples=jnp.ones((n, 10, 10), bool),
                msg=jnp.full((n, 2), F.NO_MSG, jnp.int32), t=jnp.zeros((n,), jnp.int32))
  return np.asarray(jax.jit(lambda s: jax.lax.scan(f, s, None, e.max_steps)[1])(st0).sum(0))


# All 100 x 100 pairs of spawn cells, each as likely as any other at reset.
pairs = np.array([[route[i], route[j]] for i in range(100) for j in range(100)], np.int32)
ahead = np.array([(j - i) % 100 for i in range(100) for j in range(100)])   # agent 1's lead along the route
ret = play_routes(blind, pairs, np.zeros((10000, 2), bool))
total = ret.sum(1)
check(abs(total.mean() - 75) < 1e-4 and total.min() == 50 and total.max() == 100
      and np.sum(total == 100) == 100 and abs(ret[:, 0].mean() - 37.5) < 1e-4,
      "experiment 3, both agents follow the same route the same way round, knowing nothing of each other: "
      "75 of the 100 apples on average over all spawn pairs",
      f"{total.mean():.2f} on average, {total.min():.0f} to {total.max():.0f}, all 100 from "
      f"{np.sum(total == 100)} of 10,000 pairs; {ret[:, 0].mean():.2f} per agent")
# The same route with the direction chosen from both spawn cells, which no
# agent can know without a message: towards each other when they start
# within a quarter of the route, the same way round otherwise.
back = np.zeros((10000, 2), bool)
back[(ahead >= 1) & (ahead <= 25), 1] = True        # agent 1 is just ahead: it comes back
back[(ahead >= 75) | (ahead == 0), 0] = True        # agent 0 is just ahead (or level): it comes back
ret = play_routes(blind, pairs, back)
total = ret.sum(1)
check(abs(total.mean() - 87.99) < 1e-4 and total.min() == 76,
      "experiment 3, same route with directions chosen from both spawn cells: 88 of the 100 apples on average",
      f"{total.mean():.2f} on average, {total.min():.0f} to {total.max():.0f}; {ret.mean():.2f} per agent")

# --- scripted policies: what returns to expect ---------------------------
def mean_return(e, actions, n=4000, seed=11):
  _, _, (_, _, rew, _, _, _) = rollout(e, seed, n, 50, actions=actions)
  return rew.sum(0).mean(0)

ret = mean_return(env, still(env))
check(np.all(np.abs(ret - 1.8) < 0.1), "standing still returns about 9 x 0.2 = 1.8", str(np.round(ret, 2)))
ret = mean_return(env, act(env, F.EAST, 0, F.STAY, 0))
check(abs(ret[0] - 24) < 0.5, "walking east returns about 24 (the whole 40 x 3 band, then nothing)",
      str(np.round(ret, 2)))
ret = mean_return(sl, act(sl, F.EAST, 0, F.STAY, 0))
check(abs(ret[0] - 16.2) < 0.5,
      "slow_every=2: walking east, the slow agent returns about 0.2 x (9 + 3 x 24) = 16.2",
      str(np.round(ret, 2)))
_, _, (_, _, rew, _, _, _) = rollout(env, 12, 4000, 50)
print("INFO random actions: mean return per agent", np.round(rew.sum(0).mean(0), 2), flush=True)

print("\nALL PASSED" if not failed else f"\nFAILED: {failed}")
sys.exit(1 if failed else 0)
