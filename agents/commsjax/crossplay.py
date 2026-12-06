"""Cross-play: every trained sender with every trained receiver.

It tests whether a receiver that misreads the sender does worse than one
with no channel. Pairs trained separately often pick opposite "conventions"
(which bit value means "apple"), and such a receiver reads the bit the wrong
way round. (Background and results: agents/docs/experiment_plan.md,
experiment E2.)

  python -m commsjax.crossplay RUN_DIR [RUN_DIR ...] --out DIR     # GPU job
  python -m commsjax.crossplay --analyze DIR                       # numpy only

RUN_DIR is a `ppo.py --out` directory with communication (params.pkl,
summary.json). No training happens here.

Entries. Each trained seed gives one (sender network, receiver network) entry:
* shared network: the same network is the sender and the receiver;
* separate, fixed roles: agent 0's network sends, agent 1's receives;
* separate, random roles: two entries per seed, one per room assignment
  ("a0" = agent 0 sends, "a1" = agent 1 sends).

Every sender is played with every receiver in the fixed-roles env (sender in
the apple room). Each pair plays the same `--episodes` starting states, one
episode per state, with sampled actions as in training. Four scripted senders
are also played against every receiver: talk only when the apple is there,
talk only when it isn't, never talk, always talk.

Saved per pair in crossplay.npz (rows = senders, columns = receivers):
  J            success rate (receiver's mean return per episode)
  length       mean episode length
  timeout      fraction of episodes that hit the step cap
  upper_apple / upper_noapple   P(receiver enters the upper pad | apple state)
  msg_apple / msg_noapple       P(round's message = 1 | apple state), where the
               round's message is the bit in the observation on which the
               receiver took the step that entered a pad
  talk_apple / talk_noapple     sender's COMMUNICATE actions per step | apple state
Scripted rows are stored as scripted_<field>, in the order of SCRIPTED.

`--analyze` gives every network a convention label and compares pairings:
* a sender is "apple" if it talks more when the apple is there, "noapple" if
  it talks more when it isn't (measured with its own receiver);
* a receiver is "apple" if it succeeds with the scripted talk_on_apple sender
  only, "noapple" if it succeeds with talk_on_noapple only;
* pairings from different seeds are split into same and opposite conventions.
Delta = J - J0, where J0 = max(p, 1 - p) is the best return without a channel
and p is the apple probability. Written to crossplay_summary.json.
"""
import argparse
import json
import os
import pickle

import numpy as np

SCRIPTED = ("talk_on_apple", "talk_on_noapple", "never", "always")
FIELDS = ("J", "length", "timeout", "upper_apple", "upper_noapple",
          "msg_apple", "msg_noapple", "talk_apple", "talk_noapple")


def load_entries(dirs):
  """Load every trained seed in `dirs` as (sender, receiver) entries.

  Returns names, meta, sender params and receiver params. The two parameter
  trees have a leading axis of length N (one row per entry). Runs trained
  without communication are skipped.
  """
  names, meta, S, R = [], [], [], []
  for d in dirs:
    with open(os.path.join(d, "summary.json")) as f:
      cfg = json.load(f)["config"]
    if cfg.get("no_comm"):
      continue
    with open(os.path.join(d, "params.pkl"), "rb") as f:
      params = pickle.load(f)
    run = os.path.basename(os.path.normpath(d))
    sep, fixed = cfg["separate"], cfg.get("fixed_roles", cfg["separate"])
    setup = f"{'separate' if sep else 'shared'}-{'fixed' if fixed else 'random'}"
    n = next(iter(_leaves(params))).shape[0]
    for i in range(n):                       # i = seed index within the run
      # Each variant: (name suffix, pick the sender's leaf, pick the receiver's leaf).
      if not sep:
        variants = [("", lambda x: x[i], lambda x: x[i])]
      elif fixed:
        variants = [("", lambda x: x[i, 0], lambda x: x[i, 1])]
      else:
        variants = [("/a0", lambda x: x[i, 0], lambda x: x[i, 1]),
                    ("/a1", lambda x: x[i, 1], lambda x: x[i, 0])]
      for tag, fs, fr in variants:
        names.append(f"{run}:{i}{tag}")
        meta.append(dict(run=run, index=i, setup=setup, seed_id=f"{run}:{i}"))
        S.append(_map(fs, params))
        R.append(_map(fr, params))
  stack = lambda trees: _map_n(lambda *xs: np.stack(xs), trees)
  return names, meta, stack(S), stack(R)


# Parameters are nested dicts of arrays. These helpers walk them with numpy
# only, so `--analyze` and `load_entries` work without JAX.
def _leaves(t):
  """Yield every array in a nested dict."""
  for v in t.values():
    if isinstance(v, dict):
      yield from _leaves(v)
    else:
      yield v


def _map(f, t):
  """Apply f to every array in a nested dict."""
  return {k: _map(f, v) if isinstance(v, dict) else f(np.asarray(v)) for k, v in t.items()}


def _map_n(f, trees):
  """Apply f across matching arrays of several nested dicts (e.g. to stack them)."""
  t0 = trees[0]
  return {k: _map_n(f, [t[k] for t in trees]) if isinstance(t0[k], dict)
          else f(*[t[k] for t in trees]) for k in t0}


def make_play(exists_prob, episodes, seed, balanced=False, per_episode=False):
  """Build the scoring function shared by cross-play, voi.py and diagnose.py.

  Returns (play, policy_act, scripted_act):
    play(sender_act, receiver_params, key) -> the FIELDS for one pairing,
        over `episodes` starting states fixed by `seed`;
        with per_episode=True it returns a dict of per-episode arrays instead
        (success, length, entered, upper, apple, dir0 = starting orientations);
        with shown=ARRAY (one bool per episode) the sender is shown an apple
        exactly in the episodes where ARRAY is true, whatever the real apple
        state. That scripts a sender that lies: it acts as it would if the
        apple were (or were not) there. The receiver and the rewards use the
        real state;
    policy_act(params) -> a sender_act that samples from a trained network;
    scripted_act(kind) -> a sender_act for SCRIPTED[kind].
  The env has fixed roles: agent 0 is the sender, in the apple room.

  balanced=True makes exactly round(episodes * exists_prob) of the starting
  states have the apple, so the best score without a channel is exactly
  max(p, 1 - p) on these states. With False the apple is drawn at random per
  state, and that score is off by sampling noise (about 0.008 at 4,096
  states), which shifts every Delta and VoI measured on them.
  """
  import jax
  import jax.numpy as jnp
  import distrax
  from commsjax import toy_env as T
  from commsjax.ppo import ActorCritic

  E = episodes
  env = T.ToyCommsEnv(exists_prob=exists_prob, fixed_roles=True)
  net = ActorCritic(env.num_actions)
  apple_ch, comm_ch = T.CHANNELS.index("apple"), T.CHANNELS.index("comm_bit")
  reset_keys = jax.random.split(jax.random.PRNGKey(seed), E)

  def logits(p, obs):
    return net.apply(p, obs)[0].logits

  def scripted_action(kind, obs):            # obs (E, 11, 11, C) of the sender
    sees = obs[..., apple_ch].sum((1, 2)) > 0
    talk = jnp.stack([sees, ~sees, jnp.zeros_like(sees), jnp.ones_like(sees)])[kind]
    return jnp.where(talk, T.COMM, T.NOOP)

  def play(sender_act, rp, key, shown=None):
    """Play E episodes of one sender with one receiver; return the FIELDS.

    sender_act: function (sender obs, key) -> actions. rp: receiver params.
    The env restarts after each episode, so only each env's first episode is
    counted (`over` marks envs whose first episode has ended).
    """
    obs, st = jax.vmap(env.reset)(reset_keys)
    if balanced:   # positions and orientations don't depend on the apple
      st = st._replace(apple=jnp.arange(E) < round(E * exists_prob))
      obs = jax.vmap(env.get_obs)(st)
    dir0 = st.dir
    z = jnp.zeros((E,))
    init = (obs, st, key, jnp.zeros((E,), bool), z, z, z, z, z)

    def f(c, _):
      obs, st, key, over, succ, length, upper, msg, talk = c
      key, ks, kr = jax.random.split(key, 3)
      s_obs = obs[:, 0]
      if shown is not None:                   # what the sender sees: its view of a state with apple = shown
        s_obs = jax.vmap(env.get_obs)(st._replace(apple=shown))[:, 0]
      a_s = sender_act(s_obs, ks)
      a_r = distrax.Categorical(logits=logits(rp, obs[:, 1])).sample(seed=kr)
      nobs, nst, _, done, info = jax.vmap(env.step_env)(st, jnp.stack([a_s, a_r], 1))
      talk = talk + ((a_s == T.COMM) & ~over)
      new = done & ~over                      # first episode only
      entered = new & info["pad_entered"]
      succ = jnp.where(new, info["success"], succ)
      length = jnp.where(new, info["episode_length"], length)
      # Upper pad is correct exactly when the apple exists, so the receiver
      # chose "upper" when success and apple agree.
      upper = jnp.where(entered, info["success"] == info["apple"], upper)
      # The bit the receiver saw on the step that entered the pad.
      msg = jnp.where(entered, obs[:, 1, 0, 0, comm_ch], msg)
      return (nobs, nst, key, over | done, succ, length, upper, msg, talk), None

    (_, st, _, over, succ, length, upper, msg, talk), _ = jax.lax.scan(f, init, None, env.max_steps)
    ap = st.apple.astype(jnp.float32)   # step_env never resets, so this is the starting apple state
    timeout = (length >= env.max_steps) & (succ == 0) & (upper == 0)
    if per_episode:
      return dict(success=succ, length=length, timeout=timeout, upper=upper, msg=msg,
                  talk=talk, apple=st.apple, dir0=dir0)
    cond = lambda x, w: (x * w).sum() / jnp.maximum(w.sum(), 1)   # mean of x where w = 1
    # Talk rate = COMMUNICATE actions / steps, pooled over episodes in that apple state.
    return jnp.stack([succ.mean(), length.mean(), timeout.mean(),
                      cond(upper, ap), cond(upper, 1 - ap),
                      cond(msg, ap), cond(msg, 1 - ap),
                      (talk * ap).sum() / jnp.maximum((length * ap).sum(), 1),
                      (talk * (1 - ap)).sum() / jnp.maximum((length * (1 - ap)).sum(), 1)])

  policy_act = lambda sp: (lambda o, k: distrax.Categorical(logits=logits(sp, o)).sample(seed=k))
  scripted_act = lambda kind: (lambda o, k: scripted_action(kind, o))
  return play, policy_act, scripted_act


def run(a):
  """Play all pairings on the GPU and save crossplay.npz and entries.json."""
  import jax
  import jax.numpy as jnp

  names, meta, S, R = load_entries(a.dirs)
  N, E = len(names), a.episodes
  print(f"{N} entries, {E} episodes per pair, devices: {jax.devices()}", flush=True)
  play, policy_act, scripted_act = make_play(a.exists_prob, E, a.seed)

  # A "row" is one sender against all N receivers.
  def learned_row(sp, key):
    return jax.vmap(lambda rp, k: play(policy_act(sp), rp, k))(R, jax.random.split(key, N))

  def scripted_row(kind, key):
    return jax.vmap(lambda rp, k: play(scripted_act(kind), rp, k))(R, jax.random.split(key, N))

  # Senders run one after another (lax.map) to bound memory; receivers in parallel (vmap).
  keys = jax.random.split(jax.random.PRNGKey(a.seed + 1), N + len(SCRIPTED))
  out = np.asarray(jax.lax.map(lambda x: learned_row(*x), (S, keys[:N])))       # (N, N, F)
  scr = np.asarray(jax.lax.map(lambda x: scripted_row(*x),
                               (jnp.arange(len(SCRIPTED)), keys[N:])))           # (4, N, F)
  os.makedirs(a.out, exist_ok=True)
  arrays = {f: out[..., i] for i, f in enumerate(FIELDS)}
  arrays.update({f"scripted_{f}": scr[..., i] for i, f in enumerate(FIELDS)})
  np.savez(os.path.join(a.out, "crossplay.npz"), **arrays)
  with open(os.path.join(a.out, "entries.json"), "w") as f:
    json.dump(dict(names=names, meta=meta, exists_prob=a.exists_prob,
                   episodes=E, scripted=SCRIPTED), f, indent=1)
  print("saved to", a.out, flush=True)


def analyze(d, thr=0.9):
  """Label conventions, print the comparison and write crossplay_summary.json.

  thr: a seed counts as "learned" if its own pair scores above it; a receiver
  "succeeds" with a scripted sender above it.
  """
  z = np.load(os.path.join(d, "crossplay.npz"))
  with open(os.path.join(d, "entries.json")) as f:
    e = json.load(f)
  names, meta, p = e["names"], e["meta"], e["exists_prob"]
  J, N, J0 = z["J"], len(names), max(p, 1 - p)
  diag = np.diag(J)                          # each sender with its own receiver
  learned = diag > thr
  # Sender convention: in which apple state it talks more, in its own pair.
  # (The bit on the receiver's last step is a poor label: it left 80 of 156
  # senders unlabelled on the first sweep.)
  gap = np.diag(z["talk_apple"]) - np.diag(z["talk_noapple"])
  s_conv = np.where(gap > 0.2, "apple", np.where(gap < -0.2, "noapple", "unclear"))
  # Receiver convention: which scripted sender it succeeds with.
  sj = z["scripted_J"]                       # (4, N)
  r_conv = np.where((sj[0] > thr) & (sj[1] < thr), "apple",
                    np.where((sj[1] > thr) & (sj[0] < thr), "noapple", "unclear"))
  seed = np.array([m["seed_id"] for m in meta])
  other = seed[:, None] != seed[None, :]     # exclude a seed paired with itself
  # (sender, receiver) masks over the N x N matrix:
  ok = learned[:, None] & learned[None, :] & other      # both learned, different seeds
  known = (s_conv[:, None] != "unclear") & (r_conv[None, :] != "unclear")
  same = s_conv[:, None] == r_conv[None, :]             # conventions match

  def line(label, mask):
    v = J[mask]
    if not len(v):
      return print(f"{label}: no pairs")
    q = np.percentile(v, [5, 50, 95])
    print(f"{label}: {len(v)} pairs, J mean {v.mean():.3f} "
          f"(5/50/95%: {q[0]:.3f}/{q[1]:.3f}/{q[2]:.3f}), Delta mean {v.mean() - J0:+.3f}, "
          f"share with J < {J0:.2f}: {(v < J0 - 0.05).mean():.2f}")

  print(f"entries: {N}; own pair J > {thr}: {int(learned.sum())}; J0 = {J0:.2f}; "
        f"episodes per pair: {e['episodes']}")
  print("smallest |talk gap| among learned senders:", np.round(np.sort(np.abs(gap[learned]))[:5], 3))
  print("sender conventions (learned):", dict(zip(*np.unique(s_conv[learned], return_counts=True))))
  print("receiver conventions (learned):", dict(zip(*np.unique(r_conv[learned], return_counts=True))))
  agree = (s_conv == r_conv)[learned & (s_conv != "unclear") & (r_conv != "unclear")]
  print(f"own pair: sender and receiver labels agree in {int(agree.sum())}/{len(agree)}")
  line("own pairs (learned)", np.eye(N, dtype=bool) & learned[:, None])
  line("cross pairs, same convention", ok & known & same)
  line("cross pairs, opposite convention", ok & known & ~same)
  line("cross pairs, a label unclear", ok & ~known)
  for k, name in enumerate(e["scripted"]):
    v = sj[k][learned]
    print(f"scripted sender {name}: J mean {v.mean():.3f} over learned receivers")
  print("\nentries whose own pair is below threshold:")
  for i in np.flatnonzero(~learned):
    print(f"  {names[i]}: J {diag[i]:.3f}, talk apple/noapple "
          f"{z['talk_apple'][i, i]:.2f}/{z['talk_noapple'][i, i]:.2f}, "
          f"best scripted J {sj[:2, i].max():.3f}, "
          f"its sender with learned receivers of matching convention: "
          f"{_mean(J[i][learned & (r_conv == s_conv[i])]):.3f}")
  res = dict(n=N, learned=int(learned.sum()), J0=J0,
             same=_stats(J[ok & known & same]), opposite=_stats(J[ok & known & ~same]),
             s_conv=s_conv.tolist(), r_conv=r_conv.tolist(), own_J=diag.tolist(),
             talk_gap=gap.tolist())
  with open(os.path.join(d, "crossplay_summary.json"), "w") as f:
    json.dump(res, f, indent=1)


def _mean(v):
  return float(np.mean(v)) if len(v) else float("nan")


def _stats(v):
  return dict(n=int(len(v)), mean=_mean(v),
              q05=float(np.percentile(v, 5)) if len(v) else None,
              q95=float(np.percentile(v, 95)) if len(v) else None)


def main():
  p = argparse.ArgumentParser()
  p.add_argument("dirs", nargs="*")
  p.add_argument("--out")
  p.add_argument("--analyze")
  p.add_argument("--episodes", type=int, default=512)
  p.add_argument("--exists-prob", type=float, default=0.5)
  p.add_argument("--seed", type=int, default=0)
  a = p.parse_args()
  if a.analyze:
    return analyze(a.analyze)
  run(a)
  analyze(a.out)


if __name__ == "__main__":
  main()
