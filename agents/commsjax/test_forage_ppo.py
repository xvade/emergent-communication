"""Checks for the foraging trainer (run inside a Slurm job; CPU is enough):
  python -m commsjax.test_forage_ppo
Prints PASS/FAIL per check; exit status 1 if anything failed.

For each of the four setups (feed-forward or LSTM, shared or separate
networks), on a tiny two-agent game:
* Replay: with the parameters unchanged, the update's forward pass over a
  rollout's batch gives back the values and log-probabilities the rollout
  stored. This fails if the batch is laid out wrongly, or if the LSTM state
  or the episode-start flags don't line up between rollout and update.
* For the LSTM, the same replay with the episode-start flags moved one step
  no longer matches, so the replay check does depend on them.
* A few updates of training and the evaluation run and give finite numbers.
The same on four more games: 3 agents, 4 agents with a slow one, an apple
rate that changes from episode to episode, and a small version of the third
experiment's game (walls, an apple on every cell, nothing in the view), on
which the evaluation's counts of visited and shared cells must account for
every apple.
Then the network's handling of messages, the two ways the evaluation changes
the messages, the evaluation's random-action return on the default game
(about 11.5 per agent, as test_forage_env.py measures), a 3x3 map, which any
first step empties, and `--no-comm`.
"""
import sys
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from commsjax import forage_ppo as P

failed = []


def check(cond, name, detail=""):
  print(("PASS" if cond else "FAIL"), name, detail, flush=True)
  if not cond:
    failed.append(name)


def numpy(tree):
  return jax.tree.map(np.asarray, tree)


def finite(tree):
  return all(np.isfinite(v).all() for v in tree.values())


# Episodes of 7 steps and rollouts of 24: every rollout crosses several
# episode ends, at different steps in different envs (episodes are staggered).
TINY = dict(P.DEFAULTS, num_envs=16, num_steps=24, num_minibatches=4,
            height=6, width=6, view_radius=2, eat_radius=0, max_steps=7,
            eval_episodes=3, hidden=32, vocab=4)
key = jax.random.PRNGKey(0)


def replay_checks(t, name, lstm):
  gv, gl, starts, state = [float(x) for x in jax.jit(t.replay_gap)(key)]
  check(gv < 1e-4 and gl < 1e-4, f"{name}: the update reproduces the rollout's values and log-probs",
        f"largest gap: value {gv:.1e}, log-prob {gl:.1e}")
  check(starts > 0, f"{name}: the replayed rollout contains episode starts", f"{int(starts)}")
  if lstm:
    check(state > 0, f"{name}: the replayed rollout starts from a non-zero LSTM state",
          f"largest entry {state:.3f}")
    gv2, gl2, _, _ = [float(x) for x in jax.jit(partial(t.replay_gap, shift_reset=True))(key)]
    check(gv2 > 100 * max(gv, 1e-7), f"{name}: moving the episode-start flags one step breaks the match",
          f"value gap {gv2:.1e}")


def run(cfg, name, updates=3):
  """Replay checks, `updates` updates and an evaluation. Returns the train
  namespace, parameters, metrics and evaluation."""
  cfg = dict(cfg, total_steps=updates * cfg["num_envs"] * cfg["num_steps"])
  t = P.make_train(cfg)
  n = cfg["num_agents"]
  replay_checks(t, name, cfg["lstm"])
  params, metrics = jax.jit(t.train)(key)
  metrics = numpy(metrics)
  check(finite(metrics) and metrics["update"][-1] == updates and metrics["ret"].shape == (updates, n)
        and metrics["msg_ent"].shape == (updates, n),
        f"{name}: {updates} updates run, every metric is finite, one return per agent")
  check(metrics["episodes"][-1] > 0 and np.all(metrics["ret"][-1] > 0),
        f"{name}: whole episodes end in every update and are counted",
        f"{int(metrics['episodes'][-1])} episodes, returns {np.round(metrics['ret'][-1], 2)}")
  ev = numpy(jax.jit(t.evaluate)(params, key, 0, 0.0))
  check(finite(ev) and ev["ret"].shape == (n,) and ev["msg_hist"].shape == (n, cfg["vocab"])
        and np.allclose(ev["msg_hist"].sum(-1), 1, atol=1e-4) and 0 < ev["frac"] < 1,
        f"{name}: evaluation runs", f"return {np.round(ev['ret'], 2)}, share eaten {ev['frac']:.2f}")
  return t, params, metrics, ev


def accounted(ev, name, cells, tol):
  # Every apple is either eaten or left: returns + apples left = apples placed.
  placed = ev["ret"].sum() + ev["left"]
  check(abs(placed - 0.2 * cells) < tol, f"{name}: evaluation accounts for every apple",
        f"eaten + left = {placed:.2f} of {0.2 * cells:.1f} placed on average")


for lstm in (False, True):
  for sep in (False, True):
    name = f"{'LSTM' if lstm else 'feed-forward'}, {'separate' if sep else 'shared'}"
    t, params, metrics, ev = run(dict(TINY, lstm=lstm, separate=sep), name)
    check(6.5 < metrics["clear_step"][-1] <= 7 and metrics["left"][-1] > 1,
          f"{name}: a map that is not emptied logs the episode length as the last-apple step",
          f"{metrics['clear_step'][-1]:.2f} of 7, {metrics['left'][-1]:.1f} apples left")
    accounted(ev, name, 36, 1.2)
    if not lstm and not sep:
      # 5x5 view: 25 cells x 32 channels from the convolutions, 4 scalars, 4 numbers for the message.
      k = [params["params"][n]["kernel"].shape for n in ("Conv_0", "Dense_0")]
      check(k == [(3, 3, 2, 16), (800 + 4 + 4, 128)],
            "2 agents, 4 messages: 2 planes into the convolutions, 800 + 4 + 4 numbers into the dense layer", str(k))

# --- three agents; four with a slow one; a changing apple rate --------------
t, params, metrics, ev = run(dict(TINY, num_agents=3, separate=True), "3 agents, separate networks")
accounted(ev, "3 agents", 36, 1.2)
k = [params["params"][n]["kernel"].shape for n in ("Conv_0", "Dense_0")]
check(k == [(3, 3, 3, 3, 16), (3, 800 + 4 + 2 * 4, 128)],
      "3 agents, 4 messages, 3 networks: each takes 3 planes and 800 + 4 + 8 numbers", str(k))

BIG = dict(TINY, num_envs=128)
t, params, metrics, ev = run(dict(BIG, num_agents=4, slow_every=2, vocab=3, lstm=True, eval_episodes=12),
                             "4 agents, agent 0 slow, LSTM")
accounted(ev, "4 agents, agent 0 slow", 36, 0.8)
rand = numpy(jax.jit(t.evaluate)(params, key, 0, 1.0))
check(rand["ret"][0] < 0.85 * rand["ret"][1:].mean(),
      "4 agents, agent 0 slow: moving at random, the slow agent eats less than the others",
      f"returns {np.round(rand['ret'], 2)}")
check(np.all(np.abs(rand["msg_hist"] - 1 / 3) < 0.03) and np.all(rand["msg_ent"] > 0.99 * np.log2(3)),
      "4 agents, 3 messages: random actions send each message a third of the time",
      f"entropy {np.round(rand['msg_ent'], 3)} of {np.log2(3):.3f} bits")

t, params, metrics, ev = run(dict(BIG, apple_spread=0.15), "apple rate 5% to 35%")
check(t.env.apple_spread == 0.15, "--apple-spread reaches the env")
accounted(ev, "apple rate 5% to 35%", 36, 1.0)

# --- the third experiment's game: walls, every cell an apple, nothing visible ---
BLIND = dict(BIG, height=4, width=5, apple_prob=1.0, view_radius=0, eat_radius=0, max_steps=12,
             no_wrap=True, hide_apples=True, hide_other=True, pos_onehot=True, lstm=True,
             eval_episodes=12)
t, params, metrics, ev = run(BLIND, "walls, nothing visible, LSTM")
check(not t.env.wrap and not t.env.see_apples and not t.env.see_other,
      "--no-wrap, --hide-apples and --hide-other reach the env")
p0 = params["params"]
check("Conv_0" not in p0 and p0["Dense_0"]["kernel"].shape == (4 + 5 + 4 + 4, 128),
      "nothing visible: no convolutions; the dense layer takes 4 scalars, 5 + 4 numbers for the position and 4 for the message",
      str(sorted(p0)) + " " + str(p0["Dense_0"]["kernel"].shape))
for name, e in (("as trained", ev), ("random actions", numpy(jax.jit(t.evaluate)(params, key, 0, 1.0)))):
  eaten = e["visited"].sum() - e["overlap"]
  check(abs(eaten - (20 - e["left"])) < 1e-3 and abs(eaten - e["ret"].sum()) < 1e-3
        and np.all(e["visited"] <= 12) and 0 <= e["overlap"] <= e["visited"].min(),
        f"walls, nothing visible, {name}: cells visited by either agent = apples eaten = 20 - apples left",
        f"visited {np.round(e['visited'], 2)}, both {e['overlap']:.2f}, eaten {e['ret'].sum():.2f}, left {e['left']:.2f}")
t2 = P.make_train(dict(BLIND, pos_onehot=False, total_steps=128 * 24))
k = jax.jit(t2.train)(key)[0]["params"]["Dense_0"]["kernel"].shape
check(k == (4 + 4, 128), "without --pos-onehot the position goes in as the two scalars only", str(k))

# The one-hot position: every cell of the three experiments' grids, with the
# x / width and y / height the env computes, lands on its own column and row.
for w, h in ((10, 10), (20, 20), (40, 40), (5, 4), (7, 3)):
  e = P.ForageCommsEnv(height=h, width=w, view_radius=0)
  cells = np.array([(x, y) for y in range(h) for x in range(w)], np.int32)
  st = jax.vmap(lambda c: e.reset(key)[1]._replace(pos=jnp.stack([c, c])))(jnp.asarray(cells))
  vec = jax.vmap(e.get_obs)(st)[:, 0, 0, 0, 2:]            # pos_x, pos_y, ... of agent 0
  hot = np.asarray(P.pos_onehot(vec, w, h))
  check(hot.shape == (w * h, w + h) and np.all(hot.sum(1) == 2)
        and np.array_equal(hot[:, :w].argmax(1), cells[:, 0])
        and np.array_equal(hot[:, w:].argmax(1), cells[:, 1]),
        f"one-hot position on a {w}x{h} grid: every cell maps to its own column and row")

# --- messages in the network ------------------------------------------------
# Five observations that differ only in the message: none, 0, 1, 2, 3.
net = P.ActorCritic(num_actions=20, vocab=4)
vec = np.zeros((5, P.NUM_SCALARS + 1), np.float32)
vec[:, -1] = [-1, 0, 1, 2, 3]
args = ((jnp.zeros((5, 1)), jnp.zeros((5, 1))),
        dict(view=jnp.zeros((5, 5, 5, 2)), vec=jnp.asarray(vec)), jnp.zeros((5,), bool))
_, logits, v = numpy(net.apply(net.init(key, *args), *args))
gaps = np.abs(v[:, None] - v[None, :])[np.triu_indices(5, 1)]
check(gaps.min() > 1e-5, "the network tells no message and each of the 4 messages apart",
      f"smallest gap between two of the five values {gaps.min():.1e}")

# --- what the network is given, and the evaluation's two changes to it --------
t = P.make_train(dict(TINY, num_agents=3))
shape = (5, 3) + t.env.obs_shape                         # 5 envs, 3 agents
raw = np.random.default_rng(0).random(shape).astype(np.float32)
raw[..., 3:] = raw[..., :1, :1, 3:]                      # planes after the first 3 hold one value each
raw[..., 7:] = np.arange(5 * 3 * 2).reshape(5, 3, 1, 1, 2) % 4   # a message per env, agent and sender
obs = numpy(t.pack(jnp.asarray(raw)))
check(obs["view"].shape == (5, 3, 5, 5, 3) and np.array_equal(obs["view"], raw[..., :3])
      and obs["vec"].shape == (5, 3, 4 + 2) and np.array_equal(obs["vec"], raw[:, :, 2, 4, 3:]),
      "3 agents: the network gets the apple and other-agent planes, and one value of each other plane")
jobs = {k: jnp.asarray(v) for k, v in obs.items()}
same, swapped, removed = (numpy(t.ablate(jobs, mode)) for mode in (0, 1, 2))
check(all(np.array_equal(same[k], obs[k]) for k in obs), "evaluation as trained: observations are untouched")
check(np.array_equal(swapped["view"], obs["view"]) and np.array_equal(swapped["vec"][..., :4], obs["vec"][..., :4])
      and np.array_equal(swapped["vec"][..., 4:], np.roll(obs["vec"][..., 4:], 1, axis=0))
      and not np.array_equal(swapped["vec"], obs["vec"]),
      "comm_swapped: every env gets the messages of the env before it; nothing else changes")
check(np.array_equal(removed["view"], obs["view"]) and np.array_equal(removed["vec"][..., :4], obs["vec"][..., :4])
      and np.all(removed["vec"][..., 4:] == -1),
      "comm_removed: every message becomes -1 (none); nothing else changes")

# --- evaluation on the default game with random actions ---------------------
cfg = dict(P.DEFAULTS, num_envs=256, eval_episodes=4, total_steps=256 * 128)
t = P.make_train(cfg)
params, _ = jax.jit(t.train)(key)
ev = numpy(jax.jit(t.evaluate)(params, key, 0, 1.0))
check(np.all(np.abs(ev["ret"] - 11.5) < 0.4), "default game: random actions return about 11.5 per agent",
      str(np.round(ev["ret"], 2)))
check(np.all(np.abs(ev["msg_hist"] - 1 / 16) < 0.005) and np.all(ev["msg_ent"] > 3.99),
      "default game: random actions send each of the 16 messages equally often",
      f"entropy {np.round(ev['msg_ent'], 3)} of 4 bits")
check(abs(ev["ret"].sum() + ev["left"] - 320) < 3, "default game: evaluation accounts for every apple",
      f"eaten + left = {ev['ret'].sum() + ev['left']:.1f} of 320 placed on average")
check(abs(ev["frac"] - ev["ret"].sum() / 320) < 0.003, "default game: the share eaten is the returns over the apples placed",
      f"{ev['frac']:.4f} against {ev['ret'].sum() / 320:.4f}")
check(ev["clear_step"] == 50, "default game: the map is never emptied, so the last-apple step is 50",
      str(ev["clear_step"]))

# A 3x3 map: the 3x3 eating square covers all of it, so step 1 empties it.
cfg = dict(TINY, height=3, width=3, view_radius=1, eat_radius=1, max_steps=5,
           lstm=True, total_steps=3 * 16 * 24)
t = P.make_train(cfg)
params, metrics = jax.jit(t.train)(key)
metrics = numpy(metrics)
ev = numpy(jax.jit(t.evaluate)(params, key, 0, 0.0))
check(np.all(metrics["clear_step"] == 1) and np.all(metrics["left"] == 0)
      and ev["clear_step"] == 1 and ev["left"] == 0,
      "3x3 map: the last apple is eaten on step 1, in training and in evaluation",
      f"training {metrics['clear_step'][-1]}, evaluation {ev['clear_step']}")
check(abs(ev["ret"].sum() - 1.8) < 0.4, "3x3 map: the two returns add up to the apples placed",
      f"{ev['ret'].sum():.2f} of 1.8 on average")

# --no-comm: nothing is sent, so changing the received messages changes nothing.
t = P.make_train(dict(TINY, no_comm=True, lstm=True, total_steps=3 * 16 * 24))
params, metrics = jax.jit(t.train)(key)
metrics = numpy(metrics)
ev_j = jax.jit(t.evaluate)
on, swap, off = (numpy(ev_j(params, key, mode, 0.0)) for mode in (0, 1, 2))
check(np.all(metrics["msg_ent"] == 0) and np.all(on["msg_hist"] == 0) and np.all(on["msg_ent"] == 0),
      "--no-comm: no message is ever sent, in training or in evaluation")
check(all(np.array_equal(on["ret"], x["ret"]) and on["clear_step"] == x["clear_step"] for x in (swap, off)),
      "--no-comm: swapping or removing the received messages changes nothing",
      f"return {np.round(on['ret'], 2)}")

# With the channel, the two changes must alter the episodes. A new policy head
# is almost blind to its input (its weights start at 0.01 of the usual
# size), so the head is scaled up first: enough for the actions to depend on
# the messages, not so much that every agent always sends the same message,
# which would make a swap change nothing.
t = P.make_train(dict(BIG, total_steps=128 * 24))
params, _ = jax.jit(t.train)(key)
head = params["params"]["Dense_1"]
check(head["kernel"].shape == (128, t.env.num_actions), "Dense_1 is the policy head", str(head["kernel"].shape))
params = {"params": {**params["params"], "Dense_1": dict(head, kernel=head["kernel"] * 20.0)}}
ev_j = jax.jit(t.evaluate)
on, swap, off = (numpy(ev_j(params, key, mode, 0.0)) for mode in (0, 1, 2))
differ = lambda x, y: not (np.array_equal(x["ret"], y["ret"]) and np.array_equal(x["msg_hist"], y["msg_hist"]))
check(on["msg_ent"].min() > 0.5, "with the channel and a scaled-up policy head: the agents send different messages",
      f"entropy {np.round(on['msg_ent'], 2)} of 2 bits")
check(differ(on, swap), "with the channel and a scaled-up policy head: swapping the messages changes what the agents do",
      f"return {np.round(on['ret'], 3)}, swapped {np.round(swap['ret'], 3)}")
check(differ(on, off) and differ(swap, off),
      "with the channel and a scaled-up policy head: removing the messages changes what the agents do",
      f"return {np.round(on['ret'], 3)}, removed {np.round(off['ret'], 3)}")

# Episodes longer than a rollout: nothing to report until a whole one ends.
cfg = dict(TINY, max_steps=40, total_steps=4 * 16 * 24)
metrics = numpy(jax.jit(P.make_train(cfg).train)(key)[1])
check(metrics["episodes"][0] == 0 and np.isnan(metrics["ret"][0]).all() and np.isnan(metrics["clear_step"][0])
      and np.isnan(metrics["frac"][0])
      and metrics["episodes"][-1] > 0 and np.isfinite(metrics["ret"][-1]).all()
      and np.isfinite(metrics["msg_ent"]).all() and np.isfinite(metrics["loss"]).all(),
      "40-step episodes, 24-step rollouts: episode measures are nan until a whole episode ends",
      f"whole episodes per update: {metrics['episodes'].astype(int).tolist()}")

print("\nALL PASSED" if not failed else f"\nFAILED: {failed}")
sys.exit(1 if failed else 0)
