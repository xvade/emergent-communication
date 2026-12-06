"""Summarise forage_ppo.py runs (numpy only; reads summary.json and metrics.npz):
  python -m commsjax.forage_aggregate RUN_DIR [RUN_DIR ...]

For each run: the learning curve averaged over seeds, the last 10 updates,
and the evaluation as trained, with the received messages changed, and with
random actions. Runs that differ only in `no_comm` are then compared:
with the channel minus without it, with a 95% bootstrap interval over seeds,
once drawing each run's seeds separately and once seed by seed (seed i of
two runs that started from the same --seed is evaluated on the same episodes).

Returns are apples per episode per agent. `clear_step` is the step at which
the last apple is eaten (the episode length if apples were left). `eaten` is
the share of an episode's apples that were eaten. Newer runs also have
`visited`, the number of different cells an agent stood on in an episode, and
`overlap`, the number of cells two or more agents stood on.

How the messages are changed depends on the age of the run. Runs made with
integer messages have them swapped between envs (`comm_swapped` in
forage_ppo.py). The first runs, with one-bit messages, had the received bit
set to 0 instead; their files lack the newer settings and measures, and are
read as 2 agents, one bit, nobody slow and a fixed apple rate.
"""
import json
import os
import sys

import numpy as np

# Settings two runs must share to be compared, and what a run made before a
# setting existed is taken to have used.
GAME = dict(height=None, width=None, apple_prob=None, view_radius=None, eat_radius=None,
            max_steps=None, hide_other=None, lstm=None, hidden=None, separate=None,
            total_steps=None, num_agents=2, vocab=2, slow_every=1, apple_spread=0.0,
            no_wrap=False, hide_apples=False, pos_onehot=False)


def load(run):
  with open(os.path.join(run, "summary.json")) as f:
    s = json.load(f)
  m = dict(np.load(os.path.join(run, "metrics.npz")))
  old = "ret0" in m                           # a run with one-bit messages
  if old:
    m["ret"] = np.stack([m["ret0"], m["ret1"]], -1)
  cfg = {**{k: v for k, v in GAME.items() if v is not None}, **s["config"]}
  ev = s["eval"]
  col = lambda k: np.array([e[k] for e in ev], float) if k in ev[0] else None
  changed = "comm_zeroed" if old else "comm_swapped"
  return dict(run=run, cfg=cfg, seeds=s["seeds"], train_s=s["train_s"], old=old,
              first_seed=ev[0].get("seed"),
              steps_per_s=s["steps_per_s"], peak=s.get("peak_gpu_gib"), m=m,
              ret=col("ret"), ret_chg=col(f"ret_{changed}"), ret_none=col("ret_comm_removed"),
              ret_rand=col("ret_random"),
              clear=col("clear_step"), clear_chg=col(f"clear_step_{changed}"),
              clear_none=col("clear_step_comm_removed"), clear_rand=col("clear_step_random"),
              frac=col("frac"), frac_rand=col("frac_random"),
              visited=col("visited"), overlap=col("overlap"),
              overlap_chg=col(f"overlap_{changed}"), overlap_none=col("overlap_comm_removed"),
              visited_rand=col("visited_random"), overlap_rand=col("overlap_random"),
              shared=col("shared"), msg_ent=col("msg_ent"), bit=col("bit"))


def label(cfg):
  net = "LSTM" if cfg["lstm"] else "feed-forward"
  v, e = 2 * cfg["view_radius"] + 1, 2 * cfg["eat_radius"] + 1
  seen = [w for w, hidden in (("apples", cfg["hide_apples"]), ("other agents", cfg["hide_other"]))
          if not hidden]
  view = f"view {v}x{v}" + ("" if len(seen) == 2 else f" of {seen[0]} only") if seen else "sees nothing"
  out = (f"{net}, {cfg['num_agents']} agents, {cfg['width']}x{cfg['height']}"
         f"{' with walls' if cfg['no_wrap'] else ''}, {view}, "
         f"eats {e}x{e}, {cfg['max_steps']} steps")
  if cfg["apple_prob"] == 1 and cfg["apple_spread"] == 0:
    out += ", an apple on every cell"
  if cfg["slow_every"] > 1:
    out += f", agent 0 moves every {cfg['slow_every']} steps"
  if cfg["apple_spread"] > 0:
    lo, hi = cfg["apple_prob"] - cfg["apple_spread"], cfg["apple_prob"] + cfg["apple_spread"]
    out += f", apple rate {100 * lo:.0f}% to {100 * hi:.0f}%"
  return out


def channel(cfg):
  if cfg["no_comm"]:
    return "no channel"
  return "one-bit messages" if cfg["vocab"] == 2 else f"messages 0..{cfg['vocab'] - 1}"


def mean(x):
  """Mean ignoring nan; nan if there is nothing else (no whole episode yet)."""
  return np.nan if np.isnan(x).all() else np.nanmean(x)


def spread(x, d=1):
  return f"{np.mean(x):.{d}f} [{np.min(x):.{d}f}, {np.max(x):.{d}f}]"


def agents(x, d=2):
  """Per-agent means over seeds, x (seeds, agents)."""
  return " / ".join(f"{v:.{d}f}" for v in np.mean(x, 0))


def boot_diff(a, b, paired=False, n=10000, seed=0):
  """mean(a) - mean(b) and a 95% bootstrap interval, resampling seeds.
  Unpaired: each run's seeds are drawn separately. Paired: seed i of one run
  is set against seed i of the other, and the differences are drawn."""
  rng = np.random.default_rng(seed)
  if paired:
    d = rng.choice(a - b, (n, len(a))).mean(1)
  else:
    d = rng.choice(a, (n, len(a))).mean(1) - rng.choice(b, (n, len(b))).mean(1)
  lo, hi = np.percentile(d, [2.5, 97.5])
  return np.mean(a) - np.mean(b), lo, hi


def report(r):
  m, cfg = r["m"], r["cfg"]
  ret = m["ret"].mean(-1)                                # (seeds, updates)
  n_upd = ret.shape[1]
  print(f"\n== {label(cfg)}, {channel(cfg)}\n   {r['run']}")
  print(f"   {r['seeds']} seeds x {n_upd * cfg['num_envs'] * cfg['num_steps']:.3g} steps, "
        f"trained in {r['train_s'] / 60:.1f} min at {r['steps_per_s']:,.0f} env steps/s"
        + (f", {r['peak']:.1f} GiB of GPU memory" if r["peak"] else ""))
  print("   learning curve, mean over seeds:")
  for u in np.unique(np.linspace(0, n_upd - 1, 11).astype(int)):
    steps = float(m["env_steps"][0, u])
    said = (f"sends 1: {m['bit0'][:, u].mean():.2f}" if r["old"]
            else f"message entropy {m['msg_ent'][:, u].mean():.2f} bits")
    print(f"     {steps:9.3g} steps: return {mean(ret[:, u]):6.2f}   "
          f"clear_step {mean(m['clear_step'][:, u]):6.1f}   {said}")
  print("   mean [min, max] over seeds (return is the mean over agents):")
  print(f"     last 10 updates: return {spread(np.nanmean(ret[:, -10:], 1), 2)}   "
        f"clear_step {spread(np.nanmean(m['clear_step'][:, -10:], 1))}")

  def line(name, ret, clear, frac=None):
    if ret is None:
      return
    eaten = "" if frac is None else f"   eaten {spread(100 * frac)}%"
    print(f"     evaluation, {name:<17} return {spread(ret.mean(1), 2)}   "
          f"clear_step {spread(clear)}{eaten}")
  how = "bit set to 0" if r["old"] else "messages swapped"
  line("as trained:", r["ret"], r["clear"], r["frac"])
  line(how + ":", r["ret_chg"], r["clear_chg"])
  line("messages removed:", r["ret_none"], r["clear_none"])
  line("random actions:", r["ret_rand"], r["clear_rand"], r["frac_rand"])
  print(f"     return per agent, as trained: {agents(r['ret'])}   random actions: {agents(r['ret_rand'])}")
  d_ret, d_clear = (r["ret_chg"] - r["ret"]).mean(1), r["clear_chg"] - r["clear"]
  print(f"     {how} minus as trained, per seed: return {spread(d_ret, 2)}   "
        f"clear_step {spread(d_clear)} (longer in {int((d_clear > 0).sum())} of {len(d_clear)} seeds)")
  said = (f"share of steps sending 1: {spread(r['bit'].mean(1), 2)}" if r["old"] else
          f"message entropy per agent: {agents(r['msg_ent'])} of {np.log2(cfg['vocab']):.2f} bits")
  print(f"     shared apples per episode {spread(r['shared'], 2)}   {said}")
  if r["visited"] is not None:
    print(f"     different cells an agent stood on, as trained: {agents(r['visited'])}   "
          f"random actions: {agents(r['visited_rand'])}")
    print(f"     cells two or more agents stood on: {spread(r['overlap'], 2)}   {how}: "
          f"{spread(r['overlap_chg'], 2)}   messages removed: {spread(r['overlap_none'], 2)}   "
          f"random actions: {spread(r['overlap_rand'], 2)}")


def compare(a, b):
  """Run a (with the channel) against run b (without)."""
  print(f"   {label(a['cfg'])}, {channel(a['cfg'])}")
  rows = [("return", a["ret"].mean(1), b["ret"].mean(1), 2)]
  # The last-apple step says nothing where no run ever empties the map.
  if min(a["clear"].min(), b["clear"].min()) < a["cfg"]["max_steps"]:
    rows.append(("clear_step", a["clear"], b["clear"], 1))
  if a["cfg"]["slow_every"] > 1:
    rows[1:1] = [("return, agent 0 (slow)", a["ret"][:, 0], b["ret"][:, 0], 2),
                 ("return, the others", a["ret"][:, 1:].mean(1), b["ret"][:, 1:].mean(1), 2)]
  if a["frac"] is not None and b["frac"] is not None:
    rows.append(("apples eaten, %", 100 * a["frac"], 100 * b["frac"], 2))
  if a["visited"] is not None and b["visited"] is not None:
    rows += [("different cells an agent stood on", a["visited"].mean(1), b["visited"].mean(1), 2),
             ("cells two or more agents stood on", a["overlap"], b["overlap"], 2)]
  # Seed i of both runs was evaluated on the same episodes if the runs
  # started from the same --seed, so the two can also be compared seed by seed.
  pairs = (len(a["ret"]) == len(b["ret"]) and a["first_seed"] is not None
           and a["first_seed"] == b["first_seed"])
  for name, x, y, d in rows:
    diff, lo, hi = boot_diff(x, y)
    out = (f"     {name}: {np.mean(x):.{d}f} with, {np.mean(y):.{d}f} without, "
           f"difference {diff:+.{d}f} ({lo:+.{d}f} to {hi:+.{d}f})")
    if pairs:
      _, lo, hi = boot_diff(x, y, paired=True)
      out += f"; seed by seed ({lo:+.{d}f} to {hi:+.{d}f}), higher in {int(np.sum(x > y))} of {len(x)}"
    print(out)


def main():
  runs = [load(p.rstrip("/")) for p in sys.argv[1:]]
  for r in runs:
    report(r)
  print("\n== with the channel minus without it (95% bootstrap interval over seeds)")
  found = False
  for a in runs:
    for b in runs:
      same = all(a["cfg"][k] == b["cfg"][k] for k in GAME)
      if same and not a["cfg"]["no_comm"] and b["cfg"]["no_comm"]:
        found = True
        compare(a, b)
  if not found:
    print("   no pair of runs differs only in no_comm")


if __name__ == "__main__":
  main()
