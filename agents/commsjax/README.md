# commsjax: JAX version of the `communication/toy` substrate, plus IPPO

**New here? Read `agents/docs/experiment_plan.md` first.** It explains the
project's question and the game in plain words, lists every experiment with
its status and one-line result, and says what comes next. This README is the
lab notebook behind it: full tables, figures, limits and the commands to
reproduce each result, in the order the work was done.

Terms used throughout (the plan's "Terms" table has the full list):

| Term | Meaning |
|---|---|
| Sender, receiver | The player that can see the apple, and the player that must pick a pad. The sender can set one bit ("talk") that the receiver sees. |
| p | Probability that the apple exists in an episode (`--exists-prob`). |
| J | Success rate: share of episodes in which the receiver picks the correct pad. |
| J₀ | Baseline: the best success rate without the channel, max(p, 1 − p). |
| Δ | Gain from listening: J − J₀. Negative means the receiver would do better by ignoring the sender. |
| VoI | Value of the signal: the gain the best available receiver gets from a sender. |
| L | Loss: VoI − Δ, what a sender's own receiver leaves unused or gives away. |
| Convention | Which bit value a pair uses for "apple". |
| b | Bonus: extra reward for the sender whenever the receiver picks the upper pad (`--sender-bias`). |
| x, y | Share of episodes that end on the upper pad with the apple (x) and without it (y). y is the lie rate when the sender causes it. |
| Seed, pair | One sender and one receiver trained together from one random start. |
| Frozen | A network that gets no further training. |
| E1–E7, P1–P8, T6 | Experiment tags from the plan, and result labels from `agents/docs/theory.md`. |

| File | What it is |
|---|---|
| `toy_env.py` | JAX reimplementation of the toy (fork commit `390e2b9`). Symbolic 11×11×7 egocentric view (walls, apple, pads, other player, off-map, comm bit) instead of RGB. |
| `test_toy_env.py` | Environment checks: no information leak, rooms can't see each other, rewards, comm timing, time limit, scripted solvability. |
| `compare_lua.py` | Runs the same probes on the real Lua toy (Melting Pot container). |
| `aggregate.py` | Pools seeds across runs: learned rate, J, Δ against the no-comm baseline, conventions, dips. |
| `crossplay.py` | Plays every trained sender with every trained receiver; labels conventions. |
| `flip.py` | Trains mismatched sender/receiver pairs to measure recovery after a convention flip. |
| `voi.py` | Is a low gain the sender's fault or the receiver's? Splits Δ into VoI and L: trains new receivers against frozen senders and scores each sender with its own, the new and the best cross-play receiver. With `--checkpoints` it does this at every saved point of a training run. |
| `timing.py` | Times when the sender starts to signal and when the pair starts to succeed, from the per-update training metrics. |
| `diagnose.py` | Breaks a stalled flip receiver's success down by apple state and starting orientation. |
| `cycle.py` | With a bonus above 1 a pair cycles between trust and exploitation. Labels each saved point of such a run with its phase and shows where the loss L comes from in each. Reads `voi.py --checkpoints` outputs; numpy and matplotlib only. |
| `bias.py` | How Δ depends on the sender's bonus b: Δ, upper-pad rates and the lowest Δ during training, per bonus value. numpy and matplotlib only. |
| `credibility.py`, `credibility_grid.py` | Numerical checks of the theory notes: the running estimate of Δ, the threshold rule and flip detection, in a gridless version of the game and on recorded episodes of trained pairs. |
| `forage_env.py` | A second game, not a Melting Pot port: two or more agents collect apples on a 40×40 torus and send each other an integer (0–15 by default) every step. One agent can be made slow, the apple rate can change from episode to episode, the grid can have walls in place of wrapping edges, and the apples and the other agents can be hidden. Its header comment gives the rules. `forage_ppo.py` trains on it; `ppo.py` and the analysis scripts are for the toy only. |
| `test_forage_env.py` | Checks for the foraging game: every step of random episodes against a loop-based numpy version of the rules (2, 3 and 4 agents, a slow agent, one-bit messages, walls), plus spawns, wrapping, walls, shared apples, message timing and order, the slow agent's steps, the apple-rate distribution and episode length. It also plays two scripted routes on experiment 3's game from every pair of spawn cells, which gives that experiment's returns a scale. |
| `forage_ppo.py` | IPPO for the foraging game, feed-forward or, with `--lstm`, with an LSTM before the heads. Shared network (default) or `--separate`; `--no-comm` trains without the channel; the grid, view, eating square, episode length, number of agents (`--num-agents`), number of messages (`--vocab`), slow agent (`--slow-every`), apple-rate spread (`--apple-spread`), walls (`--no-wrap`) and what the agents see (`--hide-apples`, `--hide-other`) are flags. Reports each agent's apples per episode as trained, with the received messages swapped between episodes, with them removed, and with random actions, and how many cells each agent visited and how many both visited. |
| `test_forage_ppo.py` | Checks for that trainer: the update's forward pass reproduces the values and log-probabilities stored during the rollout, for both networks, shared and separate, with 3 and 4 agents, and on a game with nothing in the view; the network tells the messages apart; the evaluation's message swap and removal do what they say; the counts of visited cells account for every apple. |
| `forage_aggregate.py` | Summarises `forage_ppo.py` runs and compares runs with and without the channel. Reads the first, one-bit runs too. numpy only. |

For two-agent foraging, `--payoff-mode mixed` (the default) pays each agent its
individual apple share `(x, y)`. `--payoff-mode common` pays `(x+y, x+y)` and
`--payoff-mode zero-sum` pays `(x-y, y-x)` at each step. These latter modes
require two agents. Training and evaluation returns are payoffs; evaluation
results also include `raw_ret`, the individual apple shares before conversion.
Collection fractions continue to count apples, independent of payoff mode.
| `ppo.py` | IPPO, fully jitted, seeds in parallel with vmap. Shared network (default) or `--separate` (one network per agent); random rooms (default) or `--fixed-roles`; `--no-comm` trains the no-communication baseline. Reports success, sender message rates by apple state, and success with the comm bit zeroed at evaluation ("ablation drop"). |

Run from the repo root (each launcher is a Slurm job):

```bash
sbatch agents/experiments/commsjax/test.sbatch            # env checks, CPU, ~2 min
sbatch agents/experiments/commsjax/test_forage.sbatch     # foraging env and trainer checks, CPU, ~15 min
sbatch agents/experiments/commsjax/forage_exp1.sbatch     # foraging, feed-forward, 40x40 game (settings in the file's header)
sbatch agents/experiments/commsjax/forage_exp2.sbatch     # foraging, LSTM, 20x20 game with 300-step episodes
sbatch agents/experiments/commsjax/forage_exp3.sbatch     # foraging, LSTM, 10x10 with walls, agents that see only their position and the messages
bash agents/experiments/commsjax/forage_suite.sh          # both of those on 5 games, with and without the channel: 20 GPU jobs
sbatch agents/experiments/commsjax/compare_lua.sbatch     # vs. Lua toy, CPU, ~4 min
sbatch agents/experiments/commsjax/train.sbatch --seeds 8 [--separate] [--fixed-roles] [--no-comm]
sbatch agents/experiments/commsjax/sweep.sbatch           # 2x2 sweep + baselines, ~5.5 GPU-hours
```

Training writes `agents/experiments/commsjax/results/<jobid>/` (`summary.json`,
`metrics.npz`, `params.pkl`). The log is in `agents/experiments/commsjax/logs/`.
The env is the SocialJax one built by `agents/experiments/socialjax/setup.sbatch`.
The launchers default to the copy at `/gscratch/amath/slszeto/envs/socialjax`,
which members of the `amath` group can read. Otherwise build your own with
`setup.sbatch` (see its header for staging the wheels) and point the launchers
at it with `SJ_ENV=/path/to/env sbatch ...`.

## JAX vs. Lua (measured 2026-11-13)

Re-run 2026-11-18 against the refactored fork (`db80057`, where the one-bit
game is `toy_binary.py`): same Lua numbers on all five probes (job 43364024).
The JAX port still uses the old action order (NOOP = 0, COMMUNICATE = 7);
`toy_binary.py` puts COMMUNICATE at 0 and NOOP at 1.

| Probe | Lua toy | JAX toy |
|---|---|---|
| Room assignment / starting orientation | random / random | random / random |
| Comm bit appears | same step, both players | same step, both players |
| Episode cap, nobody moving | 100 steps | 100 steps |
| Scripted memoryless pair, bit used | 1.000 success, 2.55 steps | 1.000, 2.50 steps |
| Scripted pair, bit ignored | 0.487 | 0.500 |

The observation format differs: symbolic grid here, RGB in Lua. Policies
trained here therefore don't run in the Lua toy without an adapter.

## Training results: 2x2 sweep (2026-11-16, job 43299285)

Each setup with communication has 32 seeds at 2e7 steps. Each no-communication
baseline has 8 seeds at 5e6 steps. J is the mean success rate (mean return per
episode) of the final parameters. Δ = J(comm) − J(no-comm) for the same setup.
Intervals are 95% (Wilson for counts, bootstrap for Δ).

| Networks | Roles | Seeds at ≈1.0 at the end | J with comm, mean [min, max] | J without comm | Δ (95% CI) |
|---|---|---|---|---|---|
| shared | random | 31/32 (0.84–0.99) | 0.981 [0.560, 1.000] | 0.500 | 0.481 (0.451–0.499) |
| shared | fixed | 31/32 (0.84–0.99) | 0.985 [0.566, 1.000] | 0.500 | 0.486 (0.458–0.500) |
| separate | random | 30/32 (0.80–0.98) | 0.978 [0.736, 1.000] | 0.500 | 0.478 (0.454–0.495) |
| separate | fixed | 32/32 (0.89–1.00) | 1.000 [1.000, 1.000] | 0.500 | 0.500 (0.499–0.500) |

A seed counts as "at ≈1.0 at the end" if its final evaluation and its mean
training success over the last 10 updates both exceed 0.9.

* **The four setups don't differ measurably in final success.** The
  intervals overlap. They do differ in how fast they learn (below).
* **Every no-communication seed scores 0.50** (range 0.498–0.502 over 32
  seeds). Δ is therefore the success rate with communication minus 0.5.
* **No seed babbled for the whole 2e7 steps.** 126 of 128 seeds reached at
  least 0.98 training success at some point, and the other two reached 0.74.
  In the first runs (4 seeds per setup, jobs 43244543 and 43244544) one of 8
  seeds did stay at 0.50 throughout (peak 0.51). Babbling at this budget is
  probably the slow tail of learning times: the slowest shared-network seeds
  here first reached 0.99 at 1.7e7–2e7 steps. The four seeds below 1.0 at the
  end failed in two other ways:
  * *Late collapse (2 seeds, both shared-network).* The pair reached 1.00,
    then fell back to 0.50 in the last updates while the sender kept
    signalling correctly: the receiver stopped following the bit. One fell
    2 updates before the end (`shared-random-comm-s0` index 4), the other
    within the last 30 (`shared-fixed-comm-s100` index 0). Training ended
    before either could recover, so I can't say whether they would have.
  * *Half-learned (2 seeds, both separate/random).* Success sits at 0.74 from
    about 8e6 steps on. A likely reading is that the pair communicates in one
    room assignment and guesses in the other (0.5·1 + 0.5·0.5 = 0.75). I
    haven't checked this with a per-assignment evaluation.
* **Most dips are short, but a few are long.** After first reaching 0.99, a
  seed that ends at ≈1.0 falls below 0.95 on a median of 0–1 later updates
  (maximum 38 of about 230). Counting all seeds, three stayed below 0.6 for 10 or more updates in a row; two of
  them recovered before the end. A final-parameter snapshot can therefore
  land in a collapse, so keep a checkpoint from a stable stretch if the
  policies are reused.
* **"Talk when the apple is absent" is the more common convention**: 93 of
  the 124 seeds that ended at ≈1.0, against 31 for "talk when the apple is
  there". I don't know why. A guess: the lower pad is one step further, and
  the idle receiver drifts to the nearer upper pad, so silence comes to mean
  "upper".
* **Separate networks with fixed roles learn fastest.** Steps to first reach
  0.99 training success, over all 32 seeds:

  | Setup | Median | Slowest | Never reached 0.99 |
  |---|---|---|---|
  | separate, fixed | 4.6e6 | 7.5e6 | 0 |
  | shared, random | 8.7e6 | 1.7e7 | 3 |
  | shared, fixed | 8.8e6 | 2.0e7 | 1 |
  | separate, random | 1.3e7 | 1.8e7 | 5 |

  Seven of the nine seeds that never reached 0.99 peaked at 0.98–0.99. The
  other two are the half-learned seeds.

Reproduce: `sbatch agents/experiments/commsjax/sweep.sbatch`, then
`python -m commsjax.aggregate agents/experiments/commsjax/results/sweep-<id>/*`.
8 seeds per job fit on a 48 GB L40S and 16 run out of memory (9–15 untested).
One GPU does about 150,000 env steps/s in total, so the sweep took 5.4 GPU-hours.

## Cross-play and convention flips (plan E2, 2026-11-24)

**Cross-play (job 43518970).** Every trained sender from the sweep played with
every trained receiver, 512 episodes per pairing, no training. Seeds with
separate networks and random roles count twice, once per room assignment, so
there are 160 entries and the pairings aren't all independent. Each sender is
labelled by the apple state in which it talks more, and each receiver by which
of two scripted senders it succeeds with. The two labels agree for all 156
entries whose own pair scores above 0.9 (35 "talk when the apple is there",
121 "talk when it isn't").

| Pairing | Pairings | Mean success (5%–95%) | Δ |
|---|---|---|---|
| Sender with its own receiver | 156 | 0.996 (0.973–1.000) | +0.496 |
| Different seeds, same convention | 15,664 | 0.968 (0.768–1.000) | +0.468 |
| Different seeds, opposite conventions | 8,456 | 0.062 (0.000–0.264) | −0.438 |

* **Δ can be negative.** Every opposite-convention pairing scored below the
  no-communication baseline of 0.5. A receiver that misreads the sender does
  worse than one with no channel.
* **Conventions mostly transfer across seeds and training setups.** Mean
  same-convention success is between 0.92 and 0.99 for every combination of
  sender setup and receiver setup. About 11% of same-convention pairings
  score below 0.9. The weakest combinations are receivers trained with
  separate networks and fixed roles reading senders from the other three
  setups (0.92–0.94).
* **The two collapsed seeds have an informative sender and a receiver that
  ignores it.** Their own pairs score about 0.5, but their senders score 0.996
  and 1.000 with other receivers of the matching convention. In the plan's
  terms that is VoI near 0.5 and L near 0.5.
* **The two seeds stuck at 0.74 work in one room assignment only.** The other
  assignment scores 0.48–0.49, which confirms the 0.75 explanation above.

**Recovery after a flip (jobs 43519179 and 43627884).** A trained receiver
paired with a trained sender of the opposite convention is the state just
after the sender flips its convention. Eight such pairs (separate networks,
fixed roles, four per sender convention) were trained for 1e7 more steps.
n = 8. The second job repeated the first with the same pairs and keys, added
the last row of the table, and saved the trained networks; its other three
rows reproduced the first job's numbers exactly.

| Mode | Success at the start | Reached 0.99 | Steps to 0.99 (range) |
|---|---|---|---|
| Sender frozen, trained receiver | 0.00 | 6/8 | 1.4e6–3.3e6 |
| Sender frozen, new receiver | 0.49 | 8/8 | 0.8e6–1.2e6 |
| Both keep learning | 0.00 | 6/8 | 1.2e6–9.2e6 |
| Sender frozen, receiver trained without a channel | 0.50 | 8/8 | 0.9e6–1.8e6 |

* **Misreading the bit explains most of the slow relearning.** Compared pair
  by pair against the same frozen sender:
  * mismatched receivers took 1.5–3.1 times as long as no-channel receivers
    in the 6 pairs that recovered, and 2 never recovered;
  * no-channel receivers took 0.9–1.7 times as long as new receivers, and
    were slower in 6 of 8 pairs. The gap is largest for the four senders
    that talk when the apple is absent (1.1e6–1.8e6 against 1.0e6–1.2e6).

  So a converged network without a reading of the bit relearns somewhat more
  slowly than a new one, and a misreading network much more slowly. The
  ranges overlap: the slowest no-channel receiver (1.8e6) is slower than two
  mismatched ones. The control isn't a perfect match either: those receivers
  trained for 5e6 steps, not 2e7, they start from 0.5 success, not 0, and
  they never saw the bit set during training.
* **Two of eight trained receivers never fully recovered.** They stayed at
  0.875 for the rest of the run. The same two pairs stalled in both mismatch
  modes, but those modes share starting parameters and random keys, so that
  isn't independent evidence. None of the 8 no-channel receivers stalled.
  The larger experiment below shows what the stall is and that chance, not
  the pair, decides it.
* **When both kept learning, the receiver usually adapted.** Of the 6 pairs
  that recovered, the receiver changed its reading in 5 and the sender
  changed its convention in 1. The other 2 never resolved.
* **How this differs from a flip during training:** the runs start from the
  mismatched pair with fresh optimizer state, not from a swap partway through
  one run.

**Larger flip experiment with two controls (2026-11-29, jobs 43632928 and
43632929).** All 14 mismatched pairs with distinct senders and distinct
receivers (7 per sender convention), each trained twice with different random
keys: 28 runs per row, sender frozen, 1e7 steps. Two kinds of control receiver were
trained for 2e7 steps first (16 of each kind, all at 0.50 success):
"no channel" never saw the bit, and "random talk" saw a sender that set the
bit at random half the time, so it learned that the bit means nothing.

| Receiver at the start | Reached 0.99 | Steps to 0.99: median (range) | Ended with a failing case |
|---|---|---|---|
| Trained, misreads the sender | 26/28 | 3.0e6 (1.1e6–8.7e6) | 2 |
| New | 28/28 | 1.05e6 (0.8e6–1.7e6) | 0 |
| Trained without a channel | 24/28 | 1.15e6 (0.8e6–9.6e6) | 4 |
| Trained with random talk | 27/28 | 1.3e6 (0.85e6–3.9e6) | 2 |

* **A misreading receiver takes two to three times as long as a receiver
  that has no reading of the bit.** Median ratio of steps, run by run
  against the same frozen sender, at two thresholds:

  | Misreading receiver against | To 0.9: median (range) | Slower in | To 0.99: median (range) | Slower in |
  |---|---|---|---|---|
  | New | 3.0 (1.7–9.0) | 28/28 | 2.7 (1.4–8.3) | 28/28 |
  | No channel | 2.7 (1.6–7.4) | 28/28 | 2.0 (0.35–6.3) | 23/28 |
  | Random talk | 2.2 (1.5–6.0) | 28/28 | 2.1 (0.8–5.3) | 26/28 |

  A run that never reached the threshold counts as slower; the ratios use
  only runs where both sides reached it. The compared runs share the sender
  but not the random keys. The 0.9 threshold is the cleaner measure of
  relearning: 4 of the 5 runs where a no-channel receiver was "slower" to
  0.99 are no-channel runs that passed 0.9 within 0.9e6 steps and then
  stayed at 0.974 (see the failing combinations below).
* **Having trained before costs little by comparison.** To 0.9, no-channel
  receivers took a median of 1.05 times the steps of new receivers (slower
  in 14 runs, faster in 6, equal in 8) and random-talk receivers 1.26 times
  (slower in 25 of 28). Random-talk receivers were slower than no-channel
  ones in 21 of 28 runs (median ratio 1.17), so having learned to ignore the
  bit costs a little, and far less than misreading it.
* **Receivers learn somewhat more slowly from senders that talk when the
  apple is absent.** Median steps to 0.9 with talk-when-apple senders and
  with the inverse senders: misreading 1.6e6 and 2.2e6, new 0.59e6 and
  0.72e6, no-channel 0.69e6 and 0.72e6, random-talk 0.72e6 and 0.95e6. This
  rests on 7 senders per convention.
* **The stall is a failure in one of the eight combinations of apple state
  and the receiver's starting orientation.** `diagnose.py` replayed every
  run that ended below 0.99 for 8,192 episodes (jobs 43631406, 43632930,
  43635238–43635240). Two forms appear, neither with timeouts:
  * the receiver always picks the wrong pad in one combination and scores
    1.000 in the other seven (overall 0.875). Both stalled pairs of the
    8-pair experiment, 1 misreading run and 1 random-talk run here;
  * the receiver picks the wrong pad in 18–27% of episodes in one
    combination (overall 0.97). 1 misreading run, 4 no-channel runs and
    1 random-talk run here, all with senders that talk when the apple is
    absent.

  In all 8 such runs of this experiment the failing combination is one where
  the sender talks; in the 2 stalled pairs of the 8-pair experiment it was
  one where the sender stays silent. Two more random-talk runs dipped in
  their last 10 updates but replayed at 0.998 and 1.000.
* **Chance decides which misreading run stalls at 0.875.** The pair that
  stalled here (`s300:0 → s100:2`) recovered in its other replicate, and the
  two pairs that stalled in the 8-pair experiment recovered in both
  replicates here. The rate here is 1 of 28; "2 of 8" in the 8-pair
  experiment was one draw of keys.
* **The partial failures (0.97) are not spread by chance, and this design
  can't say whether the sender or the control receiver causes them.**
  * All 6 occur with 4 of the 7 senders that talk when the apple is absent.
    Sender `s0:3` accounts for 3, and 7 of its 8 runs ended below 0.999
    (the exception is one new receiver at 1.000).
  * The 4 no-channel failures all use control receivers from the first
    no-channel run (receivers 0, 1, 3 and 5). The same four receivers
    reached 1.000 with talk-when-apple senders.
  * Two of the four senders involved (`s0:3` and `s300:1`) talk in about 97%
    of the steps of their talk state, not 100%. A sender that sometimes
    stays silent could cause part of these errors. The other two talk in
    99.9–100%.
  * Five runs ended at exactly 0.974 in training, which points to a fixed
    sub-case within one combination, not to random errors.
* **Receivers with earlier training sometimes keep a failing combination;
  new ones didn't.** 2 of 28 misreading runs, 4 of 28 no-channel runs and
  2 of 28 random-talk runs, against 0 of 28 new receivers. These counts
  don't separate the three trained kinds from each other.
* **Limits.** The two replicates of a pair differ in random keys and, for the
  controls, in which control receiver they got, so a control receiver is
  never tested twice with the same sender. Why one combination fails is
  still unexplained; the 0.974 sub-case and the two senders at 97% are the
  leads.

Reproduce (run directories come first; the list flags would swallow them
otherwise):

```bash
R=agents/experiments/commsjax/results
sbatch agents/experiments/commsjax/crossplay.sbatch $R/sweep-<id>/*-comm-*
# control receivers: 2 jobs of 8 seeds each, per kind
sbatch agents/experiments/commsjax/train.sbatch --separate --fixed-roles --no-comm --seeds 8 --seed <s> --total-steps 2e7
sbatch agents/experiments/commsjax/train.sbatch --separate --fixed-roles --freeze-sender --random-sender 0.5 --seeds 8 --seed <s> --total-steps 2e7
sbatch --time=02:00:00 agents/experiments/commsjax/flip.sbatch $R/sweep-<id>/separate-fixed-comm-* \
  --crossplay $R/crossplay-<id> --pairs 0 --replicates 2 \
  --nocomm $R/<nocomm ids> --randtalk $R/<randtalk ids>
sbatch agents/experiments/commsjax/diagnose.sbatch $R/flip-<id> --mode mismatch-frozen --below 0.99
```

## VoI and L for the sweep's senders (plan E1, steps 1–3, 2026-11-29)

Jobs 43624205 (training) and 43631407 (scoring). Definitions:
Δ = J(sender with its own receiver) − J₀, VoI = J(sender with the best
receiver) − J₀, and L = VoI − Δ, with J₀ = 0.5. VoI is a lower bound: the
score of the best of four receivers playing with the frozen sender. The four
are the sender's own receiver, two new receivers trained against it for 5e6
steps, and the other seed's receiver that scored highest with it in
cross-play.

Scoring uses two sets of 4,096 starting states, each with exactly 2,048 apple
states. The best receiver is chosen on the first set and all values below
come from the second, so choosing the best of four doesn't inflate VoI. The
standard error of a score is at most 0.008.

| Senders | n | Own receiver J | Best receiver J | Δ | VoI | L |
|---|---|---|---|---|---|---|
| Separate networks, fixed roles (control) | 32 | 1.000 | 1.000 | 0.500 | 0.500 | 0.000 |
| Collapsed late: `shared-fixed-comm-s100:0` | 1 | 0.500 | 1.000 | 0.000 | 0.500 | 0.500 |
| Collapsed late: `shared-random-comm-s0:4` | 1 | 0.500 | 1.000 | 0.000 | 0.500 | 0.500 |
| Stuck at 0.74, room assignment that works | 2 | 0.973, 0.972 | 1.000 | 0.473, 0.472 | 0.500 | 0.027, 0.028 |
| Stuck at 0.74, room assignment that fails | 2 | 0.501, 0.500 | 0.532, 0.543 | 0.001, 0.000 | 0.032, 0.043 | 0.031, 0.042 |

* **A low Δ had two different causes.** The collapsed seeds' senders are fully
  informative (VoI 0.5) and their own receivers ignore them (L = 0.5). The
  stuck seeds' failing senders carry little information that these receivers
  found (VoI 0.03–0.04): they talk in 16% and 6% of steps when the apple is
  there, and in 25% and 11% when it isn't.
* **The control behaves as expected.** All 32 senders have L = 0.000, and all
  64 new receivers learned to read them (J at least 0.999).
* **The frozen senders stayed frozen.** The script checks after each batch
  that the sender's parameters are unchanged.
* **The failing senders' VoI of 0.03–0.04 is a lower bound, and the true
  value may be higher.** Their talk rates differ between apple states, and a
  receiver can add up several steps of a weak signal, by waiting or by letting
  its position drift. The new receivers trained for 5e6 steps didn't learn to
  do that. (An earlier version of this section called half the talk-rate gap
  an upper bound for receivers without memory. That was wrong: senders with a
  gap near 0.5 have VoI of 0.5.)
* **Limits.**
  * One extra new receiver trained against `shared-random-comm-s0:4`'s sender
    ended at 0.885, while five others reached 1.0. It was a fill-up run that
    the script discarded, so its curve wasn't saved (the script now reports
    such runs). It may have been learning late, or it may be the
    one-case-in-eight failure found in the flip experiment above. Unconfirmed.
  * This section covers the final networks. The next section follows VoI,
    L and Δ during training.
* **Effect of the scoring fix.** The first scoring used one set of states of
  which 50.98% had the apple, so scores of pairs that hadn't learned came out
  near 0.51 and Δ near 0.01. It also chose and scored the best receiver on
  the same states. With the fix, the collapsed seeds' Δ moved from ±0.010 to
  0.000 and the failing senders' VoI from 0.042 and 0.049 to 0.032 and 0.043.
  No conclusion changed.

Reproduce:

```bash
R=agents/experiments/commsjax/results
sbatch agents/experiments/commsjax/voi.sbatch --crossplay $R/crossplay-<id> $R/sweep-<id>/*-comm-*
# rescore saved receivers without retraining:
sbatch agents/experiments/commsjax/voi.sbatch --receivers $R/voi-<id> --crossplay $R/crossplay-<id> $R/sweep-<id>/*-comm-*
```

## VoI and L during training (plan E1, step 4, 2026-11-29)

Jobs 43627880 and 43627882 trained 16 new pairs (separate networks, fixed
roles) for 1e7 steps and saved 19 checkpoints each, one every 524,288 steps.
Jobs 43627881 and 43627883 then treated every checkpoint as a frozen sender
and trained a new receiver against it for 4e6 steps. Jobs 43632794 and
43632795 scored the results with the two-set method described above. VoI is
the best of three receivers: the pair's receiver at that checkpoint, the new
receiver, and the pair's receiver from the end of training. Δ uses the
receiver at that checkpoint.

![VoI, Δ and L against training steps](figures/voi_during_training.png)

| Training steps | Mean Δ | Mean VoI | Mean L | Pairs with L > 0.1 |
|---|---|---|---|---|
| up to 1.57e6 | 0.000 | 0.001 | 0.001 | 0/16 |
| 2.10e6 | 0.001 | 0.021 | 0.020 | 2/16 |
| 2.62e6 | 0.025 | 0.098 | 0.073 | 5/16 |
| 3.15e6 | 0.138 | 0.258 | 0.120 | 9/16 |
| 3.67e6 | 0.308 | 0.377 | 0.069 | 5/16 |
| 4.19e6 | 0.381 | 0.419 | 0.039 | 2/16 |
| 6.82e6–8.91e6 | 0.496–0.500 | 0.500 | under 0.005 | 0/16 |

* **The sender starts to signal about 4e5 steps before the pair starts to
  succeed.** `metrics.npz` records the sender's talk rates and the pair's
  success every 65,536 steps. In all 16 pairs the gap in talk rates between
  apple states reached 0.25 before success reached 0.75. The lead is
  2.6e5–4.6e5 steps, median 3.9e5 (`timing.py`).
* **The talk-rate gap is a usable marker of an informative sender.** At the
  304 checkpoints, a gap of 0.25 or more always came with VoI of at least
  0.41:

  | Gap in talk rates | Checkpoints | Mean VoI | Lowest VoI | Mean Δ |
  |---|---|---|---|---|
  | under 0.05 | 82 | 0.003 | −0.012 | 0.000 |
  | 0.05–0.25 | 18 | 0.133 | 0.039 | 0.007 |
  | 0.25–0.50 | 4 | 0.435 | 0.413 | 0.162 |
  | 0.50–0.90 | 44 | 0.493 | 0.445 | 0.435 |
  | over 0.90 | 156 | 0.500 | 0.499 | 0.488 |

  The gap is a proxy, not VoI and not a bound on it.
* **During learning the sender is ahead, but not by a full stage.** Every
  pair has a checkpoint with L between 0.16 and 0.33 while it learns. No
  pair has VoI near 0.5 while Δ is still near 0 during learning, so the
  plan's criterion for E1 is not met at this checkpoint spacing. The 18
  checkpoints with a gap of 0.05–0.25 come closest in spirit: mean VoI 0.133
  with mean Δ 0.007.
* **Before learning starts, VoI is zero too.** Up to 1.57e6 steps the mean
  VoI is 0.001. The channel carries nothing yet, so the low Δ early in
  training is a sender-side fact, not a reading failure.
* **Three pairs lost success after learning because the receiver changed,
  not the sender.** VoI stayed at 0.5 while Δ fell. The sender's talk rates
  were the same before and after each drop, and a new receiver read every
  one of these senders at 1.000.
  * Seed 1000, index 5: Δ fell from 0.50 to 0.02 at 5.8e6 steps and was back
    at 0.50 by 7.9e6. The pair's final receiver scores 1.000 with the sender
    from 5.8e6, so the sender's code didn't move.
  * Seed 1100, index 2: Δ fell from 0.50 to 0.13 at 9.4e6 steps and hadn't
    recovered when the run ended. The sender talks only when the apple is
    there at every checkpoint from 8.4e6 on.
  * Seed 1100, index 7: Δ was 0.45 at the last checkpoint, with unchanged
    talk rates.
* **Limits.**
  * VoI at a checkpoint comes from 4e6 more steps of receiver training. It
    measures what the frozen sender's signal is worth, not what a receiver
    could have known at that moment.
  * One new receiver per checkpoint. Where the pair's final receiver scored
    above 0.9 with a checkpoint's sender, the new receiver did too in 188 of
    189 cases, so undertrained new receivers aren't driving the result. Early
    senders may still have a higher VoI than one new receiver found.
  * The timing uses thresholds of 0.25 (gap) and 0.75 (success), each held
    for 3 updates. Other thresholds would shift the lead somewhat; untested.
  * 16 pairs, one training setup. The sweep showed no collapse among 32
    separate/fixed pairs at its final evaluation, so the three drops here may
    be short-lived events that a final evaluation misses.

Reproduce:

```bash
R=agents/experiments/commsjax/results
sbatch agents/experiments/commsjax/train.sbatch --separate --fixed-roles --seeds 8 --seed 1000 --total-steps 1e7 --checkpoints 19
sbatch --time=02:00:00 agents/experiments/commsjax/voi.sbatch --checkpoints $R/<train job id> --replicates 1 --total-steps 4e6
python -m commsjax.voi --combine $R/voi-<id1> $R/voi-<id2> --out $R/voi-checkpoints
python -m commsjax.timing $R/<train id1> $R/<train id2> --voi $R/voi-<id1> $R/voi-<id2>
```

**Ablation drop vs. Δ.** Zeroing the bit at evaluation on a pair trained with
communication ("ablation drop") isn't the reliance gain Δ = J(π_R) − J(π_R0),
which needs a baseline trained without the channel (`--no-comm`). In this game
the two agree (ablation drop 0.478–0.500 across setups), because the baseline
can't beat 0.5 either way.

Feed-forward policies are enough here, because the toy is solvable without
memory.

The Lua comparison covers five probes. The scripted pair only walks along the
pad column, so turning, strafing, wall blocking and some pad/apple
combinations haven't been compared against Lua directly. The JAX unit tests
cover them against my reading of the Lua code. Replaying recorded Lua
trajectories through the JAX env would close that gap.

## Sender bonus: Δ steps down between b = 0.5 and b = 1.5 (plan E3 pilot, 2026-11-30)

**Result: all 32 pairs with a bonus below 1 end at Δ = 0.27–0.30, and none of
the 32 pairs with a bonus above 1 ends above 0.15 (their final Δ runs from
−0.18 to +0.12). The theory's P2 predicts 0.3 and 0. Pairs trained from
scratch with a bonus above 1 had not settled at Δ = 0 by 2e7 steps: Δ cycles
between about +0.26 and −0.40.**

Setup: `--exists-prob 0.3`, so J₀ = 0.7 (always choose the lower pad).
`--sender-bias b` pays the sender b extra whenever the receiver enters the
upper pad, right or wrong. Separate networks, fixed roles, 8 seeds per row.
Two arms: both networks untrained at the start (2e7 steps, jobs
43655651–43655654), and both started from the bonus-0 pairs of the first arm
with the bonus then switched on (`--init`, 1e7 more steps, jobs
43655655–43655658). P2's prediction for the one-shot binary game: Δ = p = 0.3
for b < 1 (an equilibrium without communication, Δ = 0, also exists) and
Δ = 0 for b > 1.

Final values are means over the last 50 updates of training. x and y are the
shares of episodes that end on the upper pad with and without the apple.

| Start | b | Pairs with Δ > 0.15 | Mean Δ | x | y | Lowest Δ during training (median) |
|---|---|---|---|---|---|---|
| Untrained | 0 | 8/8 | 0.297 | 0.99 | 0.00 | — |
| Untrained | 0.5 | 8/8 | 0.299 | 1.00 | 0.00 | — |
| Untrained | 1.5 | 0/8 | −0.010 | 0.56 | 0.25 | −0.27 |
| Untrained | 2 | 0/8 | −0.041 | 0.48 | 0.25 | −0.33 |
| Honest pair | 0 | 8/8 | 0.294 | 0.98 | 0.00 | 0.26 |
| Honest pair | 0.5 | 8/8 | 0.300 | 1.00 | 0.00 | 0.28 |
| Honest pair | 1.5 | 0/8 | −0.021 | 0.22 | 0.13 | −0.40 |
| Honest pair | 2 | 0/8 | 0.002 | 0.15 | 0.06 | −0.40 |

![Δ over training for each start and bonus](figures/bias_pilot.png)

* **Below 1 the bonus changes nothing.** All 16 untrained pairs reached
  Δ = 0.27–0.30, and all 16 honest pairs kept it. Timeouts are under 0.1% in
  these rows, and Δ = p·x − (1 − p)·y holds to within 0.0001 (within 0.025
  in the rows above 1, which have up to 12% timeouts in one seed).
* **Above 1 an honest pair is exploited first, then the receiver stops
  relying.** With the bonus switched on, Δ fell below −0.3 within
  0.7e6–1.7e6 steps in 14 of 16 pairs (3.3e6 and 6.2e6 in the other two).
  At the lowest point, in 14 of 16 pairs the receiver ends 98–100% of
  episodes on the upper pad in both apple states (Δ = −0.40), and the sender
  sends its "apple" signal in 99–100% of steps in both states. That holds
  for the pair whose "apple" signal is silence, too: its sender went silent
  in both states. The other two runs bottomed at −0.47 and −0.46. Both
  start from the same pair (the one with x = 0.915 at bonus 0); its receiver
  timed out in 25% of episodes at that point and went to the upper pad in
  the rest. Δ came back above −0.05 after 3.3e6–7.7e6 steps in 15 of 16
  pairs.
* **A negative Δ is a misled receiver, by P1.** VoI ≥ 0, so
  L = VoI − Δ ≥ −Δ: L is at least 0.40 at the lowest point. There the
  sender's signal no longer depends on the apple, so VoI is 0 for a receiver
  that reads one step, and all of the loss is the receiver's reliance. VoI
  through the cycle is measured in the next section.
* **After the switch-on, 7 of 16 pairs reached P2's equilibrium; from
  scratch, 0 of 16 did by 2e7 steps.** The 7 ended always choosing the lower
  pad (x and y under 0.01). Every pair trained from scratch still had x
  between 0.35 and 0.83 at the end. I don't know why the two arms differ.
* **Above 1, pairs trained from scratch had not settled by 2e7 steps.** Communication
  emerges at about the same time as without a bonus (near 1e7 steps), and
  from then on Δ cycles: the smoothed curve ranges from −0.40 to +0.26, is
  below −0.05 for 24–29% of the second half of training and above +0.05 for
  23–30%. Averaged over the second half, Δ is 0.001 (b = 1.5) and −0.018
  (b = 2). So the time average matches P2, and no single moment does.
* **The cycling sender earns more than the equilibrium payoff.** Its mean
  reward over the second half is 1.11 (b = 1.5) and 1.21 (b = 2) from
  scratch, against 0.7 in the equilibrium without commitment and 1.6 and 1.9
  with commitment (P2, item 3). After a start from an honest pair it is 0.92
  and 0.90. An honest pair pays the sender 1 + p·b, which is 1.45 and 1.6.
  So in every row above 1 the sender ends with less than the honesty it
  abandoned. T6 in the theory addresses that gap.
* **Negative Δ appears only above 1**, apart from the first updates of an
  untrained pair, whose random pad choices score below 0.7.

Limits:

* A pilot: 8 seeds per row and four bonus values. Nothing between 0.5 and
  1.5, so the step is located only to that interval.
* At p = 0.3 communication takes 0.7e7–1.7e7 steps to emerge from scratch,
  about ten times as long as at p = 0.5. The slowest bonus-0 seed learned at
  1.7e7 of 2e7 steps, so a shorter run would have confused "no communication
  yet" with "no reliance".
* Δ here comes from training episodes with sampled actions and J₀ = 0.7
  exactly. VoI with trained receivers is measured only for the two
  from-scratch rows above 1 (next section).
* Only b = 0.5 tests "below 1" with a bonus switched on. The honest-pair arm
  starts with fresh optimizer state.
* The final values of the cycling rows are a 50-update snapshot of a moving
  quantity; the second-half averages above are the steadier numbers.
* This checks P2 only. T6 (a receiver that drops a sender whose measured
  credibility falls below a threshold) needs a receiver that applies the rule
  across many episodes, which isn't built.

Reproduce:

```bash
T=agents/experiments/commsjax/train.sbatch; R=$(pwd)/agents/experiments/commsjax/results
C="--separate --fixed-roles --exists-prob 0.3"
sbatch --time=01:15:00 $T $C --seeds 8 --total-steps 2e7 --sender-bias <b>
sbatch --time=01:15:00 $T $C --total-steps 1e7 --seed 500 --sender-bias <b> --init $R/<bonus-0 job id>
python -m commsjax.bias --out $R/bias-pilot $R/<job ids>
```

## VoI through the cycle: the sender's bit is worth nothing while Δ is negative, and worth 0.27 before the receiver relies again (2026-12-01)

**Result: with a bonus above 1, most pairs repeat four phases, usually in
this order. (A) The receiver relies and gains. (B) The sender lies in most
no-apple episodes, the receiver still follows, and Δ is negative; no
receiver could gain anything from the bit in this phase (VoI = 0.000–0.002).
(C) The receiver ignores the bit, which is still worth nothing. (D) The
sender turns honest while the receiver still ignores it: VoI is 0.27 and Δ
is 0. Then the receiver relies again. L therefore has two different sources
in one run: a receiver that follows a worthless bit (B) and a receiver that
ignores a valuable one (D).**

Setup: the two from-scratch runs above 1 were repeated with 61 checkpoints
(jobs 43666723 for b = 2 and 43666724 for b = 1.5; p = 0.3, 8 pairs, 2e7
steps). `voi.py` analysed the 31 checkpoints from 1e7 steps on, 0.33e6 steps
apart: 248 senders per bonus (jobs 43668186 and 43668187). Candidates for the
best receiver: one new receiver trained for 5e6 steps against the frozen
sender, the pair's own receiver, the pair's receiver at the end of training,
and the 8 receivers of the bonus-0 pilot run. Every score uses 4096 episodes.
`cycle.py` then puts every checkpoint in a phase:

| Phase | Rule | b = 1.5: n | Δ | VoI | L | b = 2: n | Δ | VoI | L |
|---|---|---|---|---|---|---|---|---|---|
| A relied on | Δ > 0.05 | 71 | +0.163 | 0.223 | 0.060 | 55 | +0.174 | 0.232 | 0.058 |
| B exploited | Δ < −0.05 | 58 | −0.190 | 0.002 | 0.192 | 69 | −0.214 | 0.000 | 0.214 |
| C ignored, no value | \|Δ\| ≤ 0.05, VoI < 0.05 | 89 | −0.004 | 0.006 | 0.009 | 76 | −0.004 | 0.005 | 0.009 |
| D ignored, valuable | \|Δ\| ≤ 0.05, VoI > 0.2 | 18 | +0.008 | 0.273 | 0.265 | 32 | +0.008 | 0.275 | 0.267 |
| E in between | \|Δ\| ≤ 0.05, other VoI | 12 | +0.003 | 0.124 | 0.121 | 16 | +0.006 | 0.130 | 0.124 |

![Δ and VoI over training for the 8 pairs at b = 2](figures/voi_cycle_b2.png)

(The same figure for b = 1.5 is `figures/voi_cycle_b1p5.png`.)

* **VoI is mostly near 0 or above 0.2, so its mean describes few
  checkpoints.** It is below 0.02 in 136 and 137 of the 248 checkpoints,
  above 0.2 in 64 and 70, and between 0.05 and 0.2 in 38 and 33. The
  means are 0.092 (b = 1.5) and 0.097 (b = 2); mean Δ is +0.002 and −0.021.
* **In phase B the receiver follows a bit that no receiver should follow.**
  VoI was below 0.02 in 56 of 58 checkpoints (b = 1.5) and in 69 of 69
  (b = 2), so L equals −Δ there. A second measure that needs no training
  agrees: take the bit a receiver saw when it entered a pad, and compute what
  the best rule "bit value → pad" would earn. For the best of the 11
  candidates that gain is above 0.05 in 1 of the 127 phase-B checkpoints.
  The sender has not gone silent or constant. Measured on the bit its own
  receiver saw when it entered a pad, the sender shows its "apple" bit in a
  median 72% and 69% of no-apple episodes. With the measured rates in both
  apple states, the lower pad is the better choice after either bit value in
  58 of 58 and 66 of 69 checkpoints. (With a sender that always shows the
  "apple" bit when the apple exists, that happens above a lie rate of
  p/(1 − p) = 43%; P2, item 3.) The own receiver still ended on the upper
  pad in 57% and 52% of no-apple episodes.
* **In phase D the sender is honest again and the receiver doesn't use
  it.** The own receiver ends on the upper pad in 3% and 5% of apple
  episodes, while the best candidate receiver for the same sender gains
  0.27 of the possible 0.30.
* **The order A → B → C → D → A accounts for 73% and 82% of the phase
  changes** (67 of 92 and 84 of 103, with the in-between checkpoints of
  phase E left out of each pair's sequence). Counts for b = 1.5 and b = 2:
  A → B 15 and 21, B → C 22 and 23, C → D 15 and 20, D → A 15 and 20.
  The most frequent other changes are C → A (10 and 3), A → C (8 and 5) and
  C → B (6 and 5). Checkpoints are 0.33e6 steps apart, so some of these may
  be a phase that passed between two checkpoints. Most pairs complete about
  three cycles in 1e7 steps.
* **Honesty returns while it earns the sender nothing.** In phases C and D
  the receiver chooses the lower pad almost whatever the bit says, so the
  sender's reward barely depends on what it sends. The runs don't show why
  its bit becomes informative again. Once it is, the receiver gains by
  relying, and the cycle restarts.
* **In phase A the sender already lies a little.** The receiver ends on the
  upper pad in 10% and 9% of no-apple episodes, and Δ (0.16, 0.17) is below
  VoI (0.22, 0.23), which is below the honest 0.30.
* **The link to P2:** the time average of Δ matches P2's equilibrium value
  of 0, but the pairs are not in that equilibrium. In P2's equilibrium the
  signal is worthless at all times; here it is worth more than 0.2 in a
  quarter of the checkpoints.
* **Receivers trained with honest senders are rarely the best candidate.**
  Among checkpoints with VoI above 0.05, the best receiver was the new one
  in 68 and 69, the pair's final receiver in 20 and 21, its own in 11 and
  11, and one of the 8 honest receivers in 3 and 2. Even in phases A and D
  with a sender that talks when the apple exists (the convention 7 of the 8
  honest receivers read), the best honest receiver gains 0.06–0.20 on
  average, against 0.20–0.27 for the new receiver.

Limits:

* VoI is a lower bound with a single new receiver per sender. In phase C the
  bit-based measure above exceeds 0.05 in 5 of 89 checkpoints at b = 1.5
  (4 from pair 3) and in 15 of 76 at b = 2 (13 from pair 7, most after 1.6e7
  steps). In those checkpoints the new receiver ended at 0.70, so the bit
  may have had value that the training missed, and "ignored, no value" is
  unsure for them. The control (job 43666728) showed only that new receivers
  learn against fully honest senders at p = 0.3: 16 of 16 reached 0.98 and
  L was 0.000 for all 8 senders.
* Two pairs don't follow the cycle. Pair 3 at b = 1.5 is in phase A in 23 of
  its 31 checkpoints (mean Δ +0.087). Pair 7 at b = 2 stays near Δ = 0 from
  1.6e7 steps on.
* The thresholds 0.05 and 0.2 are my choice. One run of 8 pairs per bonus,
  and only the second half of training.
* L ≥ −Δ holds by construction, because `voi.py` sets a negative VoI to 0
  (ignoring the bit always earns J₀).

Reproduce:

```bash
T=agents/experiments/commsjax/train.sbatch; V=agents/experiments/commsjax/voi.sbatch
R=$(pwd)/agents/experiments/commsjax/results
sbatch --time=01:15:00 $T --separate --fixed-roles --exists-prob 0.3 --seeds 8 \
       --total-steps 2e7 --checkpoints 61 --sender-bias <b>
sbatch --time=05:00:00 --mem=48G $V --checkpoints $R/<training job id> --min-steps 1e7 \
       --replicates 1 --extra-receivers $R/<bonus-0 job id>      # about 2.5 h on an L40S
python -m commsjax.cycle --out $R/cycle $R/voi-<job id>           # light; no GPU
```

## Foraging game: the channel makes no measurable difference in either experiment (2026-12-05)

A second game, separate from the toy and from experiments E1–E7. Two agents
collect apples on a torus and send each other one bit per step
(`forage_env.py` has the rules). Rewards are individual: an agent is paid for
the apples it eats itself.

**Note added 2026-12-06.** These four runs used the first version of the
code, in which a message was one bit. The code now sends integers (next
section), and three things differ from what is described here:

* The launchers pass `--vocab 16` and run on `gpu-rtx6k`. The nearest
  setting to these runs is `--vocab 2`, which has not been rerun.
* The network takes the messages in after the convolutions. In the one-bit
  code they were planes of the view.
* The evaluation swaps the received messages between episodes. In the
  one-bit code it set the received bit to 0.

One result below also needs a correction. The intervals in this section
draw each run's seeds separately. Compared seed by seed, which the next
section does, experiment 1's return is lower with the channel in 7 of the 8
seeds: −0.12 (−0.17 to −0.05). So "all three intervals include 0" holds only
for the intervals as computed here.

The one-bit code was never committed. A copy is in
`agents/experiments/commsjax/results/forage-bit-code-snapshot/`, which git
ignores and which the scrubbed filesystem deletes after about 21 days
without use.

| | Experiment 1 (`forage_exp1.sbatch`) | Experiment 2 (`forage_exp2.sbatch`) |
|---|---|---|
| Network | feed-forward | LSTM (128 units) |
| Grid | 40×40 | 20×20 |
| View | 7×7 | 5×5 |
| Eating square | 3×3 | the agent's own cell |
| Episode length | 50 steps | 300 steps |
| Apples per episode | 320 on average | 80 on average |

Both use 20% apples, a visible other agent, one shared network and
`forage_ppo.py`'s defaults. Five settings differ between them, so a
difference between the two can't be put down to any one of them.

Each experiment was run with the channel and with `--no-comm`, 8 seeds at
2e7 steps each (jobs 43877670–43877673). The numbers are from the evaluation
after training, 2048 episodes per seed: mean over seeds [lowest, highest
seed]. Return is apples per episode per agent. `clear_step` is the step at
which the last apple is eaten.

| | With the channel | Without it | Difference (95% bootstrap interval over the 8 seeds) |
|---|---|---|---|
| Experiment 1, return | 46.78 [46.39, 47.09] | 46.90 [46.62, 47.09] | −0.12 (−0.29 to +0.06) |
| Experiment 2, return | 40.00 [39.86, 40.10] | 40.01 [39.87, 40.10] | 0.00 (−0.08 to +0.08) |
| Experiment 2, `clear_step` | 163.1 [157.0, 170.7] | 161.5 [157.1, 164.3] | +1.5 (−1.4 to +4.6) |

Random actions return 11.5 in experiment 1. In experiment 2 they return 17.9
and never empty the map.

* **Agents trained with the channel do no better than agents trained
  without it.** All three intervals include 0. Any effect of the channel is
  below about 0.3 apples (under 1%) in experiment 1 and below about 5 steps
  (3%) in experiment 2. With 8 seeds a bootstrap interval tends to come out
  too narrow.
* **Experiment 1's agents don't react to the bit.** Setting the received
  bit to 0 at evaluation changes the return by −0.12 to +0.11 per seed.
  Random play, which is the same in every seed, varies as much from one
  evaluation to the next (11.43 to 11.60).
* **In experiment 2 the bit has no consistent effect.** Setting it to 0
  changes `clear_step` by −3.8 to +4.7 steps per seed, under 3%, slower in
  5 seeds and faster in 2. There is no measure here of how much
  `clear_step` varies between two evaluations of one policy, so these
  changes can't be told from noise.
* Each agent sends 1 on about half of its steps. Whether the bit carries
  any information about what the sender sees was not measured.
* **In experiment 2 the return is fixed by the game.** The agents empty the
  map at about step 162 of 300, so the two returns add up to the 80 apples
  and each agent gets 40. `clear_step` is the measure there. Averaged over
  seeds it fell from 195 at 2e6 steps to 164 at 1.2e7 and 161 at 2e7.
  About 0.1 apples per episode are still left at step 300, with and without
  the channel. So at most one episode in ten ends before the map is empty,
  and those count as 300.
* **Experiment 1 had nearly stopped improving**: 46.2 at 1e7 steps, 46.6 at
  1.8e7 and 46.7 at 2e7 (training returns, with the channel).
* An earlier test of experiment 2 with 400-step episodes and 3e6 steps
  (job 43876574) emptied the map more slowly with the bit set to 0 in 7 of 8
  seeds. The full runs don't show that: 5 of 8 seeds, by at most 4.7 steps.

What these runs don't cover:

* One setting of everything else: one shared network for both agents, one
  set of PPO hyperparameters, rewards multiplied by 0.1 for the learner
  (not compared with 1.0).
* The feed-forward network was not run on experiment 2's game, nor the LSTM
  on experiment 1's, so nothing here says what the LSTM adds.
* The feed-forward agents can't tell how much of the episode is left.

Speed on one L40S, 8 seeds together: 391,000 env steps/s for experiment 1
(6.8 minutes of training, 15.9 GiB of GPU memory) and 245,000–252,000 for
experiment 2 (about 11 minutes, 3.0 GiB).

Reproduce. With today's code the first four commands run the nearest
setting, not these runs (see the note at the top of this section):

```bash
S=agents/experiments/commsjax
sbatch $S/forage_exp1.sbatch --vocab 2; sbatch $S/forage_exp1.sbatch --vocab 2 --no-comm
sbatch $S/forage_exp2.sbatch --vocab 2; sbatch $S/forage_exp2.sbatch --vocab 2 --no-comm
R=$S/results     # name the four runs: forage-exp* also matches test runs
python -m commsjax.forage_aggregate $R/forage-exp1-43877670 $R/forage-exp1-43877672 \
    $R/forage-exp2-43877671 $R/forage-exp2-43877673          # numpy only
```

## Foraging with messages 0–15, 3 and 4 agents, a slow agent and a varying apple rate: the agents ignore the messages in all of them (2026-12-06)

The foraging game of the previous section with one change throughout and
three options. Throughout: each agent now sends an integer from 0 to 15 every
step instead of a bit (`--vocab 16`). Each option was run on its own, as a
single change from the two-agent game. The flags can be combined, but no
combination was run.

| Game | Flag | What changes |
|---|---|---|
| 2 agents | none | The previous section's two experiments with messages 0–15. |
| 3 agents, 4 agents | `--num-agents 3`, `--num-agents 4` | Each agent receives the last message of every other agent, always in the same order, which is also the order of the other agents' marks in its view. An apple inside the eating squares of k agents pays each of them 1/k. |
| Slow agent | `--slow-every 2` | Agent 0 moves only on every second step. It eats and sends on every step. Each agent is told its own speed and whether it can move this step, not the other's. |
| Varying apple rate | `--apple-spread 0.15` | Each episode draws its apple rate uniformly between 5% and 35%. The mean is 20% as before. The agents are not told the rate. |

Each game was run as experiment 1 and as experiment 2 (the table in the
previous section), with the channel and with `--no-comm`: 20 runs of 8 seeds
at 2e7 steps (jobs 43884218–43884237, submitted by `forage_suite.sh`). The
numbers are from the evaluation after training, 2048 episodes per seed: mean
over seeds [lowest, highest seed]. The difference is with the channel minus
without it. Its interval is a 95% bootstrap over the 8 seeds, taken seed by
seed, because seed i of both runs is evaluated from the same random numbers.

Experiment 1 (feed-forward, 40×40, 50 steps). Return is apples per episode
per agent:

| Game | With the channel | Without it | Difference | Seeds higher with the channel |
|---|---|---|---|---|
| 2 agents | 46.58 [46.48, 46.85] | 46.76 [46.65, 46.94] | −0.17 (−0.24 to −0.10) | 0 of 8 |
| 3 agents | 44.90 [44.76, 45.02] | 44.89 [44.72, 44.99] | +0.01 (−0.04 to +0.06) | 5 of 8 |
| 4 agents | 42.80 [42.65, 42.91] | 42.79 [42.61, 42.87] | +0.01 (−0.05 to +0.07) | 5 of 8 |
| Slow agent | 35.89 [35.79, 35.95] | 35.86 [35.73, 36.09] | +0.03 (−0.04 to +0.09) | 6 of 8 |
| Varying apple rate | 45.19 [45.00, 45.73] | 45.19 [44.96, 45.57] | 0.00 (−0.10 to +0.09) | 4 of 8 |

Experiment 2 (LSTM, 20×20, 300 steps). `clear_step` is the step at which the
last apple is eaten, so lower is better:

| Game | With the channel | Without it | Difference | Seeds slower with the channel |
|---|---|---|---|---|
| 2 agents | 163.3 [159.1, 167.9] | 162.3 [156.1, 169.5] | +1.0 (−3.5 to +5.2) | 5 of 8 |
| 3 agents | 113.3 [108.0, 117.3] | 112.3 [110.1, 114.8] | +0.9 (−1.4 to +3.4) | 4 of 8 |
| 4 agents | 84.0 [80.8, 86.8] | 84.0 [81.4, 86.2] | 0.0 (−2.0 to +2.2) | 3 of 8 |
| Slow agent | 205.1 [199.0, 208.6] | 203.8 [196.1, 208.7] | +1.3 (−1.7 to +4.8) | 4 of 8 |
| Varying apple rate | 173.0 [167.4, 180.9] | 172.2 [165.3, 180.0] | +0.8 (−1.9 to +3.9) | 4 of 8 |

How the agents trained with the channel react when the messages they receive
are changed at evaluation. "Swapped": each agent gets the messages sent in
another episode, so what it hears has nothing to do with its own episode.
"Removed": it gets "no message" on every step, which in training happened
only on the first step of an episode. Change from the evaluation as trained,
mean over seeds [lowest, highest seed]:

| Game | Exp. 1 return, swapped | Exp. 1 return, removed | Exp. 2 `clear_step`, swapped | Exp. 2 `clear_step`, removed |
|---|---|---|---|---|
| 2 agents | −0.02 [−0.05, +0.02] | −0.01 [−0.04, +0.02] | −0.5 [−3.2, +1.6] | +1.6 [−0.3, +3.5] |
| 3 agents | −0.03 [−0.06, 0.00] | −0.01 [−0.04, +0.03] | −0.3 [−2.1, +1.7] | +1.4 [+0.3, +3.7] |
| 4 agents | +0.01 [−0.05, +0.05] | +0.02 [−0.06, +0.07] | 0.0 [−1.8, +1.4] | +1.3 [−1.9, +4.4] |
| Slow agent | +0.01 [−0.04, +0.04] | 0.00 [−0.03, +0.03] | +0.5 [−1.7, +1.4] | +1.5 [−0.2, +4.2] |
| Varying apple rate | −0.02 [−0.07, +0.01] | −0.01 [−0.04, +0.03] | +0.5 [−2.0, +2.5] | +3.2 [+1.0, +5.0] |

* **The channel does not help in any of the ten pairs.** Nine of the ten
  intervals include 0. A gain from the channel, if there is one, is below
  about 0.1 apples per agent (0.2%) in experiment 1 and below about 3.5
  steps (1% to 2.5%) in experiment 2. With 8 seeds a bootstrap interval
  tends to come out too narrow.
* **In the two-agent game of experiment 1 the agents with the channel
  collect 0.17 fewer apples (0.4%), in all 8 seeds.** The one-bit runs of
  the previous section show the same when compared seed by seed: −0.12
  (−0.17 to −0.05), lower in 7 of 8 seeds. The other four games of
  experiment 1 don't show it (0.00 to +0.03). The cause was not looked for.
* **The agents ignore what the messages say.** Swapping the messages changes
  the return in experiment 1 by at most 0.07 in any seed of any game. In
  experiment 2 it changes `clear_step` by −3.2 to +2.5 steps per seed, and
  by −0.5 to +0.5 on average over seeds; the agents get slower in 21 of the
  40 seeds.
* **Experiment 2's agents do react to getting no message at all.**
  `clear_step` goes up by 1.3 to 3.2 steps on average (about 1% to 2%), in
  35 of the 40 seeds. The swap is the yardstick for evaluation noise that
  the previous section lacked: on average it moves `clear_step` by at most
  0.5 steps, and it slows 21 of the 40 seeds. Single seeds overlap (swap
  −3.2 to +2.5, removal −1.9 to +5.0), so the reaction shows in the average
  and the count, not in any one seed. The agents react to an input they met
  only on the first step of an episode. They don't use the messages.
  Experiment 1's agents show no such reaction (−0.01 to +0.02).
* **Every agent sends all 16 messages about equally often**: 3.98 to 3.99 of
  4 bits. No agent of any seed sends a message on less than 3.6% or more
  than 10.9% of its steps. Whether a message depends on what its sender sees
  was not measured.
* The new runs without the channel agree with the one-bit code's: 46.76
  against 46.90 apples in experiment 1, 162.3 against 161.5 steps in
  experiment 2. So the change of network (below) moved the results by little
  or nothing.

What the changes did to the game, with and without the channel alike:

* **More agents.** In experiment 1 each agent collects less (46.6, 44.9,
  42.8 apples with 2, 3, 4 agents) while together they eat more of the
  apples (29%, 42%, 53%). In experiment 2 the map is empty after 163, 113,
  84 steps. That is 327, 340 and 336 steps summed over the agents, so the
  time falls almost in proportion to the number of agents.
* **Shared apples stay rare**, so the 1/k rule hardly matters: 0.1, 0.3, 0.5
  apples per episode in experiment 1 (of about 320) and 0.8, 1.0, 1.4 in
  experiment 2 (of about 80) with 2, 3, 4 agents.
* **Slow agent.** In experiment 1 the slow agent collects 24.6 apples and
  the other 47.2, against 46.6 each when both are fast. In experiment 2 the
  slow agent gets 25.6 of the 80 apples and the other 54.3, and the map is
  empty at step 205 instead of 163.
* **Varying apple rate.** The return in experiment 1 is 45.2 instead of
  46.6, and the map in experiment 2 is empty at step 173 instead of 163. The
  seeds differ more than in the other games (experiment 2's return runs from
  39.5 to 40.6) because each seed's evaluation draws its own apple rates.
  Both runs of a pair draw the same ones, which is why the difference is
  taken seed by seed.
* In experiment 2 the return is still fixed by the game: the agents empty
  the map, so each gets 80 apples divided by the number of agents on average
  (40.0, 26.7, 20.0). Under 0.15 apples per episode are left at step 300 in
  every run.
* Experiment 1 had nearly stopped improving (2 agents: 46.3 at 1e7 steps,
  46.5 at 2e7; slow agent: 35.4, 35.9). `clear_step` in experiment 2 was
  still falling slowly (4 agents: 87 at 1e7 steps, 83 to 86 at 2e7; slow
  agent: 215, then 205 to 208). These are training figures, the lower of
  each pair with the channel.

What changed in the code since the one-bit runs:

* An action is a move and a message together: 5 × 16 = 80 actions from one
  softmax.
* The network puts the view (apples and the other agents' marks) through the
  two convolutions. The agent's position, its speed, whether it can move and
  the received messages (one-hot, all zeros for "no message") join after
  them. With everything as planes of the view, as in the one-bit code, 4
  agents did not fit in the 24 GB of an RTX 6000.

What these runs don't cover:

* **No run shows that another agent's information could help in these
  games.** Nothing here gave an agent the others' views directly, which
  would give the best a channel could do. Without it these results can't
  tell "there is nothing worth saying" from "independent PPO did not learn
  to say it".
* Messages 0–15 only. One bit (`--vocab 2`) was not rerun with the new
  network.
* One change at a time: 3 agents of which one is slow, for example, was not
  run.
* One slow speed (half), with the slow agent always agent 0 of a shared
  network. One range of apple rates, drawn per episode. Training runs at
  different fixed rates (`--apple-prob`) were not made.
* The limits of the previous section still hold: one set of PPO
  hyperparameters, one shared network, rewards multiplied by 0.1.

Speed on one Quadro RTX 6000 (24 GB), 8 seeds together. The times are for
training; a job takes 1 to 2 minutes more. These don't compare with the L40S
figures of the previous section, which is a faster card and ran the one-bit
code.

| | Experiment 1 | Experiment 2 |
|---|---|---|
| 2 agents | 116,000–118,000 env steps/s, 23 min, 15.9 GiB | 101,000–113,000 env steps/s, 24–26 min, 2.5 GiB |
| 3 agents | 73,000–74,000, 36–37 min, 18.2 GiB | 71,000–79,000, 34–38 min, 4.1 GiB |
| 4 agents | 53,000–55,000, 49–50 min, 13.2–16.5 GiB | 59,000–63,000, 42–46 min, 5.9 GiB |

With 4 agents experiment 1 runs out of memory on this card unless JAX takes
the GPU's memory in one block at the start. The launchers set that
(`XLA_PYTHON_CLIENT_PREALLOCATE`, `XLA_PYTHON_CLIENT_MEM_FRACTION`).

Reproduce:

```bash
S=agents/experiments/commsjax
bash $S/forage_suite.sh          # 20 GPU jobs, 5 at a time, about 2.5 hours in all
R=$S/results     # name the 20 runs: forage-exp* also matches test runs
python -m commsjax.forage_aggregate \
    $R/forage-exp1-438842{18,19,22,23,26,27,30,31,34,35} \
    $R/forage-exp2-438842{20,21,24,25,28,29,32,33,36,37}     # numpy only
```

## Foraging experiment 3: agents that see nothing use the channel, and collect 81 of 100 apples against 74 without it (2026-12-06)

A third foraging experiment, built so that only a message can tell an agent
where the other one is.

| | Experiment 3 (`forage_exp3.sbatch`) |
|---|---|
| Grid | 10×10 with walls: a move into the edge leaves the agent where it is |
| Apples | one on every cell, 100 per episode |
| Agents | 2, both at full speed, one shared network |
| Eating | the apple on the agent's own cell |
| What an agent is given | its own position and the message (0–15) the other sent on the step before |
| Episode length | 50 steps |
| Network | LSTM (128 units), no convolutions because there is nothing to see |
| Training | 8 seeds at 2e8 steps, ten times experiments 1 and 2 |

An agent eats at most one apple per step, so at most 50 of the 100. Both get
50 only if neither ever steps on a cell the other has emptied, and neither
can see which cells those are.

Four things here were my choice, not part of the request:

* The position goes into the network twice: as x / 10 and y / 10, and as one
  number per column and one per row (`--pos-onehot`).
* An agent is not told whether it ate. It can't notice that it has walked
  into cells the other has emptied.
* The existing rule for the first cell stays: nothing is eaten at reset, so
  the apple under the spawn cell is eaten only by an agent that stays on it
  for a step or comes back to it.
* Rewards are individual, as in experiments 1 and 2.

Results with the channel and with `--no-comm` (jobs 43895785 and 43895787),
from the evaluation after training, 2048 episodes per seed: mean over seeds
[lowest, highest seed]. The interval is a 95% bootstrap over the 8 seeds,
taken seed by seed.

| | With the channel | Without it | Difference | Seeds higher with the channel |
|---|---|---|---|---|
| Apples per agent | 40.70 [38.94, 42.89] | 36.92 [36.39, 37.17] | +3.78 (+2.94 to +4.64) | 8 of 8 |
| Apples eaten by both, of 100 | 81.4 [77.9, 85.8] | 73.8 [72.8, 74.3] | +7.6 (+5.9 to +9.3) | 8 of 8 |
| Different cells an agent stands on, of 50 | 49.12 | 49.38 | −0.26 (−0.50 to −0.05) | 2 of 8 |
| Cells both agents stand on | 16.8 [12.2, 20.0] | 24.9 [24.4, 25.9] | −8.1 (−9.9 to −6.4) | 0 of 8 |

Where these numbers lie between the worst and the best. The two scripted
rows come from `test_forage_env.py`, which plays them from all 10,000 pairs
of spawn cells:

| | Apples eaten by both, of 100 |
|---|---|
| Random actions | 33.2 |
| Trained with the channel, "no message" on every step at evaluation | 66.1 |
| Trained with the channel, messages swapped between episodes at evaluation | 73.0 |
| Trained without the channel | 73.8 |
| Scripted: both follow one fixed route round the grid, knowing nothing of each other | 75.0 |
| Trained with the channel | 81.4 |
| Scripted: the same route, each agent's direction chosen from both spawn cells | 88.0 |
| Bound: 50 steps, one apple per agent and step | 100 |

* **The channel helps: 7.6 more apples per episode, in all 8 seeds.** This
  is the first foraging experiment in which it does.
* **The gain is entirely from the agents keeping out of each other's way.**
  Both kinds of agents walk nearly perfect routes of their own: 49.1 and
  49.4 different cells in 50 steps. What differs is how many cells both
  stand on, 16.8 with the channel and 24.9 without. The numbers add up:
  2 × 49.12 − 16.8 = 81.4 and 2 × 49.38 − 24.9 = 73.8.
* **The agents rely on what the messages say.** With the messages swapped
  between episodes, the return falls by 4.2 apples per agent (2.4 to 6.2,
  every seed) to 36.50, and the cells both stand on rise to 25.0, the level
  of the agents trained without a channel.
* **Without messages they do worse than agents that never had a channel**:
  33.07 apples per agent, with 31.8 cells stood on by both.
* **Agents without the channel end where the fixed-route script does** (73.8
  against 75.0) and had nearly stopped improving: 36.67 apples per agent at
  1e8 steps, 36.97 at 2e8.
* **Agents with the channel were still improving when training ended**:
  38.4 at 1e8 steps, 39.0 at 1.4e8, 40.7 at 2e8. So 81.4 is where the runs
  stopped, not where this setup levels off.
* **At 2e7 steps, the budget of experiments 1 and 2, the channel made almost
  no difference.** A first pair of runs of that length (jobs 43895607 and
  43895608) gave 36.11 apples per agent with the channel and 35.88 without:
  +0.23 (−0.04 to +0.48). Swapping the messages cost 0.6 and 1.2 apples in
  two seeds and under 0.25 in the other six. In the long runs the two curves
  part after that: 37.2 against 36.4 at 4e7 steps.
* **The seeds differ in how far they got**: 77.9 to 85.8 apples. The seed
  that reached 85.8 is one of the two that showed the first reliance on
  messages at 2e7.
* **All 16 messages stay in use**: 3.93 of 4 bits on average, 3.80 in the
  seed that got furthest. What a message says about its sender was not
  measured.

What these runs don't cover:

* **Whether experiments 1 and 2 stopped too early.** Their agents ignored the
  messages after 2e7 steps. After 2e7 steps the agents here had barely begun
  to use them. So the two earlier sections show that the channel was not
  used within 2e7 steps. They don't show that it would stay unused.
* What the messages mean. Nothing here relates a message to its sender's
  position, route or step.
* Where the agents with the channel level off, and whether they reach the
  88 of the informed script.
* How much could be gained at all. No run gave an agent the other's
  position directly. The 88 is one hand-made strategy on one route. The
  100 is a bound: the test shows that it is reached from some pairs of spawn
  cells, and whether it can be reached from all of them was not checked.
* Whether 75 is the most that agents without a channel can get. It is what
  one fixed route gives, and the trained agents come close to it.
* One setting of everything else: 16 messages, one shared network,
  individual rewards, the position as scalars and one-hot together, one set
  of PPO hyperparameters, 8 seeds.

Runs proposed next, in the order of what each would settle (none has been
run):

| Run | What it changes | What it would tell |
|---|---|---|
| Other agent's position given | Each agent is told where the other is on every step | How much there is to gain from knowing, with no need to learn to talk. Needs a small change: the other's position as an input. A 19×19 view of the other agent would do the same through the convolutions (`--view-radius 9` without `--hide-other`), but `forage_exp3.sbatch` sets `--hide-other` and a flag given to it can't take that back, so this needs its own launcher. |
| Train longer | `--total-steps 5e8` or more, with the channel | Where the agents with the channel level off, and whether they reach the 88 of the informed script. |
| Experiment 2 at 2e8 steps | `forage_exp2.sbatch --total-steps 2e8`, with and without the channel | Whether the agents of the earlier experiments would also come to use the channel with ten times the training. Their "no difference" was measured at 2e7 steps, where experiment 3 showed almost none either. |
| Separate networks | `--separate`, with and without the channel | Whether fixed roles can replace talking. Two different networks can agree that one takes the north and the other the south. One shared network can't. |
| Team reward | Each agent is paid the mean of both agents' apples | Whether agents talk more, or sooner, when helping the other pays. Today a sender gains only by not being followed. Needs a new flag. |
| Number of messages | `--vocab 2`, `4`, `100` | How much the channel must carry. 100 messages can name a cell in one step; 2 can say little more than "this half". |
| Told whether it ate | The agent's own last reward as an input | Whether feedback from the grid replaces messages. An agent that feels an empty cell knows it is in the other's territory. Needs a small change. |
| Talk only at the start | The channel goes silent after the first k steps (k = 1, 2, 5) | Whether the agents exchange where they start, which two messages of 16 can do, or keep each other posted through the episode. Needs a new flag. |
| What the messages say | No training: play the trained agents and relate each message to its sender's cell and step | What the agents have agreed on. Needs a short script. |
| More slack | `--max-steps 75` or `100` | Whether the channel still pays when the agents have more steps than they need. |

Speed, 8 seeds together: 831,000 to 835,000 env steps/s on an L40S (32
minutes of training for 2e8 steps, 1.2 GiB of GPU memory); 337,000 to
366,000 on a Quadro RTX 6000 (measured over 2e7 steps).

Reproduce:

```bash
S=agents/experiments/commsjax
sbatch $S/forage_exp3.sbatch; sbatch $S/forage_exp3.sbatch --no-comm     # 35 min each on an L40S
sbatch -p gpu-rtx6k --time=00:30:00 $S/forage_exp3.sbatch --total-steps 2e7              # the short pair
sbatch -p gpu-rtx6k --time=00:30:00 $S/forage_exp3.sbatch --total-steps 2e7 --no-comm
R=$S/results
python -m commsjax.forage_aggregate $R/forage-exp3-43895785 $R/forage-exp3-43895787      # the long pair
python -m commsjax.forage_aggregate $R/forage-exp3-43895607 $R/forage-exp3-43895608      # the short pair
```

## Foraging experiment 3: told where the other is, the agents collect 92 of 100, so the learned channel is worth 42% of what the position is worth (2026-12-07)

Experiment 3 shows that the channel helps: 81.4 apples of 100 against 73.8
without it. It does not say how much there was to win. The references were a
scripted blind route (75), a scripted route with both spawn cells known (88)
and the arithmetic bound (100), all hand-made. This run measures the ceiling
instead, by giving each agent what the messages might carry.

Why it matters: the gain from the channel means little without knowing how
much a channel could add. The answer here is that the agents' own messages get
42% of the way from no channel to full knowledge of the other's position. That
ceiling is the scale against which VoI and L on this game, when they are
measured, should be read.

`--show-other-pos` adds every other agent's position to the scalars. It is
not given through the view: experiment 3 runs `--view-radius 0` with both
`--hide` flags, so the network has no convolutions, and `--view-radius 9`
without `--hide-other` would switch them back on and change the architecture
as well as the information. The split between scalars and messages in
`obs["vec"]` now comes from the env rather than a module constant, since the
flag moves it. With the flag off, `channel_names` and the observation are
unchanged.

The oracle runs with `--no-comm`. With the position given, the channel is not
what is being measured, and leaving it on would let the agents learn to talk
on top of knowing.

Three runs, 8 seeds at 2e8 steps each, from the evaluation after training,
2048 episodes per seed: mean over seeds [lowest, highest seed].

| | No channel (43932691) | Channel (43932692) | Position given (43932693) |
|---|---|---|---|
| Apples eaten by both, of 100 | 73.9 [73.4, 74.5] | 81.7 [77.7, 85.7] | **92.3 [88.0, 95.2]** |
| Apples per agent | 36.97 [36.70, 37.23] | 40.86 [38.87, 42.82] | 46.15 [44.03, 47.61] |
| Different cells an agent stood on, of 50 | 49.39 | 49.17 | 48.78 |
| Cells both agents stood on | 24.83 [24.57, 25.18] | 16.63 [13.70, 19.48] | 5.27 [2.66, 7.99] |
| Message entropy per agent, of 4 bits | — | 3.92 | 0.00 |

* **The first two runs reproduce the 2026-12-06 pair.** 81.7 against 81.4 and
  73.9 against 73.8, a difference of +7.8 (+6.2 to +9.4) against +7.6 (+5.9 to
  +9.3), higher in 8 of 8 seeds both times. The numbers below rest on that.
* **Knowing where the other is, is worth 18.4 apples; the learned channel
  recovers 7.8 of them, or 42%.** That is the share of the available gain the
  agents' own messages carry.
* **The ceiling is above the informed script, not at it.** The script gets 88,
  these agents 92.3. So 88 was one hand-made strategy, not the most that
  knowing the position is worth, and measuring the channel against it would
  have put the share at 55% instead of 42%.
* **The gain is the same mechanism throughout: staying out of each other's
  way.** All three walk nearly perfect routes of their own (49.4, 49.2, 48.8
  different cells in 50 steps). What separates them is the cells both stand
  on: 24.8, 16.6 and 5.3. The arithmetic closes to 0.01 in each column,
  2 x 48.78 - 5.27 = 92.29 for the oracle.
* **The oracle does not use a channel.** Its message entropy is 0.00 bits and
  swapping or removing the messages changes its return by 0.00, so the 92.3
  is from the position alone.
* **The oracle gives up a little of its own route to avoid the other.** It
  stands on 48.78 different cells against the baseline's 49.39, the lowest of
  the three, while sharing the fewest.

What this run does not cover:

* **It is a ceiling, not the value of information.** VoI asks what the best
  reply to a *frozen* partner earns. This asks what a pair earns when neither
  has to learn to talk. It bounds how much the messages could be worth; it
  does not split the 7.8 into what the messages carry (VoI) and what the
  agent's own partner fails to use (L = VoI − Δ). That needs new partners
  trained against frozen agents, as `payoff_response.py` does.
* Whether 92.3 is where the oracle levels off. Its return was still rising at
  2e8 steps (46.0 at 1.4e8, 46.2 at 1.8e8, 46.1 at 2e8), as the channel runs
  were.
* The position is given as x / width and y / height and, with `--pos-onehot`,
  as one number per column and row, the same as an agent's own. A coarser
  signal might be worth less.
* One setting of everything else: 16 messages, one shared network, individual
  rewards, one set of PPO hyperparameters, 8 seeds, one seed set.

Checks before the runs (`test_forage_oracle.sbatch`): `test_forage_env` and
`test_forage_ppo` pass unchanged with the flag off, on CPU, against the same
tests on the base commit; the channel list and `num_scalars` are unchanged
with the flag off; and with it on, each agent's two extra scalars decode to
the *other* agent's true position. `test_forage_ppo` fails 8 checks when run
on a GPU, by 1e-4 to 8e-4 on values and log-probs; the base commit fails the
same 8, so it is the platform, not the flag. Run the tests on CPU, as
`test_forage.sbatch` does.

Speed: 35 minutes per run, 8 seeds at 2e8 steps on an L40S, the three runs
together on three GPUs.

Reproduce. `forage_exp3.sbatch` sets `--account=amath` and an `SJ_ENV` under
`/gscratch/amath`; the flags before the file name override the first and the
two exports the second.

```bash
export SJ_ENV=/path/to/your/jax/env       # jax 0.4.35, flax, optax, distrax
export CUDA_ROOT=$SJ_ENV/lib/python3.11/site-packages/nvidia/cuda_nvcc
S=agents/experiments/commsjax
sbatch -A gpu-l40s-kohlab -p gpu-l40s $S/forage_exp3.sbatch --no-comm   # 43932691
sbatch -A gpu-l40s-kohlab -p gpu-l40s $S/forage_exp3.sbatch             # 43932692
sbatch -A gpu-l40s-kohlab -p gpu-l40s $S/forage_oracle.sbatch           # 43932693
R=$S/results
python -m commsjax.forage_aggregate $R/forage-exp3-43932691 $R/forage-exp3-43932692
python -m commsjax.forage_aggregate $R/forage-oracle-43932693
sbatch $S/test_forage_oracle.sbatch                                     # the checks above
```

`CUDA_ROOT` is needed because jax 0.4.35 crashes probing the `nvidia-cuda-nvcc`
wheel, a namespace package whose `__file__` is None; the variable is read
first and returns early. `forage_oracle.sbatch` and `test_forage_oracle.sbatch`
set it from `SJ_ENV` themselves.
