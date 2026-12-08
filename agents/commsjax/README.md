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
| `lierate.py` | Does a receiver from an honest pair follow a sender that lies in a fixed share of episodes? Scripted, no training. |
| `match.py` | Can a receiver's stop-listening rule keep a lying sender in check? A sender with a bonus plays long matches against a receiver that no longer learns and stops listening when its measured gain falls below a threshold. Scripted lie rates, a learning sender, and the summary tables. Checks in `test_match.py`. |
| `trust.py` | Can a receiver learn when to stop listening? The senders lie at a fixed rate per match and do not learn; the receiver learns, episode by episode, whether to listen. Compared with the hand-written rule at threshold 0 and with the best possible stopping policy. Experiment E3c in the plan. Checks: `--test`. |
| `joint.py` | Sender and receiver both learn. The receiver counts (message, apple state) pairs over a match, a small model turns the counts into an estimate of the sender's strategy, Bayes' rule gives the receiver's belief, and a learned choice decides each episode whether to listen. The sender learns with a bonus at the same time. Experiments E3d and E3e in the plan; for E3e the choice can see only the credibility (`--choice-inputs`) or be replaced by a stop-listening rule (`--threshold`). Checks: `--test`. |
| `figures.py` | Draws the figures for a paper in `figures/` from saved outputs (`threshold_*`, `flip_*`, `commitment_*`, `relearning_after_flip`), each as PNG and PDF. Each figure makes one point and has no title or note; the header of the script lists what each caption needs to say. numpy and matplotlib only. |
| `lua_screenshot.py` | Saves pictures of the original Lua game (whole map and each player's view) to `figures/lua/`. Runs in the Melting Pot container. |
| `bias.py` | How Δ depends on the sender's bonus b: Δ, upper-pad rates and the lowest Δ during training, per bonus value. numpy and matplotlib only. |
| `credibility.py`, `credibility_grid.py` | Numerical checks of the theory notes: the running estimate of Δ, the threshold rule and flip detection, in a gridless version of the game and on recorded episodes of trained pairs. |
| `ppo.py` | IPPO, fully jitted, seeds in parallel with vmap. Shared network (default) or `--separate` (one network per agent); random rooms (default) or `--fixed-roles`; `--no-comm` trains the no-communication baseline. Reports success, sender message rates by apple state, and success with the comm bit zeroed at evaluation ("ablation drop"). |

Run from the repo root (each launcher is a Slurm job):

```bash
sbatch agents/experiments/commsjax/test.sbatch            # env checks, CPU, ~2 min
sbatch agents/experiments/commsjax/compare_lua.sbatch     # vs. Lua toy, CPU, ~4 min
sbatch agents/experiments/commsjax/train.sbatch --seeds 8 [--separate] [--fixed-roles] [--no-comm]
sbatch agents/experiments/commsjax/sweep.sbatch           # 2x2 sweep + baselines, ~5.5 GPU-hours
```

**Every command that was run, with its job number, is listed in
`agents/experiments/commsjax/COMMANDS.md`.** Each results section below ends
with a "Reproduce" block: the shortest set of commands that gives that
result again. Pictures of the game come from
`sbatch agents/experiments/commsjax/lua_screenshot.sbatch`.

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

![Success rate of a receiver retrained against a sender with the opposite code](figures/relearning_after_flip.png)

The figure shows the relearning runs described under this heading (job 43632928).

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
python -m commsjax.flip --analyze $R/flip-<id1> $R/flip-<id2>   # medians, ratios, runs below 0.999; no GPU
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

* **Follow-up, 2026-12-04 (jobs 43821176 and 43821251):** four more new
  receivers were trained for each of the 20 unsure checkpoints named in the
  point below. All 80 ended at a success rate of 0.70, the same as ignoring
  the bit. The highest VoI among the 20 is now 0.054, and it comes from the
  pair's own or final receiver. So no receiver trained for 5e6 steps gets
  value from these senders. The bit-based measure still says a receiver
  with the right timing could; in 17 of the 20 the sender is almost silent
  (it talks in 0% of steps with the apple and 3–6% without), so that
  receiver would have to wait and treat a long silence as "apple".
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
# Follow-up: 4 more new receivers for the checkpoints cycle.py lists as unsure
# (cycle.json, key c_unsure_senders):
sbatch --time=01:30:00 --mem=48G $V --checkpoints $R/<training job id> --replicates 4 --seed 1 \
       --extra-receivers $R/<bonus-0 job id> --senders <names from cycle.json>
```

**Longer runs (a teammate's, 2026-12-05).** 8 pairs at each of bonus 1.5 and 2
trained for 1e8 steps on another cluster. In the last 2e7 steps, every pair's
success rate (averaged over windows of 1e6 steps) was at times above and at times
below 0.70, so the cycle does not die out. Three pairs swung little: pair 3 at
both bonuses (0.54–0.76 and 0.59–0.75) and pair 5 at bonus 2 (0.65–0.73).

```bash
python3 agents/experiments/commsjax/training_stability/training_stability.py
```

The scores are in the CSV next to that script. The training command for those
runs is not in the repository.

## Receivers from honest pairs pick the pad the bit names, also against senders trained with a bonus (2026-12-04, job 43821164)

**Result: receivers trained with honest senders pick the upper pad
whenever the bit they see says "apple". That holds against an honest sender
scripted to lie, and also against the 496 saved copies of senders trained
with a bonus above 1, where the share of upper-pad choices differs from the
share of "apple" bits by 0.001–0.007 on average. The threshold experiment
(plan E3b) can start from a frozen honest receiver. What stays untested is a
sender that learns while this receiver is its partner.**

Two checks. The first one cannot fail and only confirms the starting point:
the receiver can't see the apple, so an honest sender shown a false apple
produces an ordinary apple episode, and the table below is a mix of its
first and its last-but-one row. The second check is the informative one.

Setup: the 8 pairs of the bonus-0 run at p = 0.3 (job 43655651). The sender
network is unchanged; in a share y of the no-apple episodes it is shown an
apple, so it acts as it does when the apple is there. Every sender plays
every receiver on 8,192 starting states with exactly 30% apple episodes. No
training. If the receiver follows the signal, the upper-pad share without
the apple is y and the success rate is 0.3 + 0.7·(1 − y).

| Lie rate y | Expected success | Own pairs (8): upper pad without apple | Success | Other pairs of the same convention (42): upper pad without apple | Success |
|---|---|---|---|---|---|
| 0 | 1.000 | 0.000 | 1.000 | 0.003 | 0.998 |
| 0.1 | 0.930 | 0.100 | 0.930 | 0.102 | 0.928 |
| 0.2 | 0.860 | 0.200 | 0.860 | 0.202 | 0.858 |
| 0.3 | 0.790 | 0.300 | 0.790 | 0.302 | 0.789 |
| 0.43 | 0.699 | 0.430 | 0.699 | 0.432 | 0.698 |
| 0.5 | 0.650 | 0.500 | 0.650 | 0.501 | 0.649 |
| 0.7 | 0.510 | 0.700 | 0.510 | 0.701 | 0.510 |
| 1 | 0.300 | 1.000 | 0.300 | 1.000 | 0.300 |
| Sender never shown the apple | 0.700 | 0.000 | 0.700 | 0.003 | 0.699 |

* **Own pairs match the expected values to three decimals** in all 8 pairs
  at every lie rate, with no timeouts.
* **Receivers paired with another pair's sender do almost as well.** 42 of
  the 56 cross pairings read each other at y = 0 (success at least 0.95);
  the other 14 involve pair 3, which uses the opposite convention. Among the
  42, the upper-pad share is at most 0.047 away from y.
* **"Ignoring" can be done by hiding the apple from the sender.** The
  receiver then picks the lower pad in all episodes (own pairs) and earns
  the baseline 0.700.
* **Second check: the same receivers against senders trained with a bonus**
  (the cycle analysis above already scored the 8 honest receivers against
  all 496 checkpoints, so this needed no new job; `cycle.py` prints it in
  its "details" block). For each pairing, compare the share of episodes
  that end on the upper pad with the share in which the receiver saw its
  "apple" bit when it entered a pad. The two shares differ by 0.001 and
  0.002 on average in apple episodes (b = 1.5 and b = 2) and by 0.004 and
  0.007 in no-apple episodes; timeouts are at most 0.2%. So these receivers
  follow learned signals too.
* **Why they gained less than new receivers in the cycle analysis:** they
  follow the bit, so they inherit the sender's lies. Take the phases where
  the signal is valuable (A and D) and senders that use bit 1 for "apple".
  The best honest receiver gained 0.06–0.20 there, against 0.20–0.27 for
  the new receiver, and the honest receivers saw the "apple" bit in 17–39%
  of no-apple episodes.
* **For E3b, hiding the apple from the sender works only while the sender is
  scripted.** A learning sender chooses its own signal without the apple. To
  make the receiver ignore it, E3b must show the receiver the signal of a
  frozen copy of the honest sender in a no-apple episode.

Limit: this covers the starting point of E3b only. Once the sender in E3b
learns, its signal may drift away from the honest pattern, and a frozen
receiver may then stop following it for reasons the threshold rule doesn't
see. E3b should record the upper-pad share against the sender's signal to
catch that.

Reproduce:

```bash
R=$(pwd)/agents/experiments/commsjax/results
sbatch agents/experiments/commsjax/lierate.sbatch --out $R/lierate $R/<bonus-0 job id>   # about 7 min
python -m commsjax.cycle --out $R/cycle $R/voi-<job id>      # second check: the "details" block
```

## A receiver's stop-listening rule holds a lying sender to the threshold (plan E3b, 2026-12-06)

![Sender's lie rate against the receiver's threshold](figures/threshold_lie_rate.png)

The same plot for the receiver's gain and the sender's reward: `figures/threshold_gain.png`, `figures/threshold_reward.png`. One dot per pair and training seed, in matches without a drop; the line is the theory's value for matches of 2,000 episodes.

**Question.** In the sections above, a sender with a bonus above 1 and a
learning receiver cycle between trust and exploitation. Here the receiver does
not learn. It is a network from a pair trained without a bonus (run 43655651,
p = 0.3; it picks the pad the bit names), plus a fixed rule: keep a running
measurement of the gain from listening, and stop listening for the rest of the
match once the measurement plus its error margin falls below a threshold κ.
Does a sender that learns against this rule lie only as much as the rule
allows? The theory (`agents/docs/theory.md`, "T6") says yes.

**Setup.** Bonus b = 2, p = 0.3, J₀ = 0.7. A match is about 2,000 episodes
between one sender and one receiver. The error margin after n listened
episodes is √(log(π²n²/(3·0.05))/(2n)), which is 0.070 at n = 2,000. A
receiver that has stopped listening is shown the bit that a copy of the honest
sender produces without an apple, and then picks the lower pad. The sender
starts as its pair's honest sender, is trained by PPO for 1e8 steps, and is
shown four extra numbers that describe the rule's state. `match.py`'s header
has the details. All numbers below are for 8 pairs.

**Checks of the environment** (job 43896995). An honest sender was never
dropped. A sender that always lies was dropped after a median of 27–36
episodes, and the receiver then picked the lower pad in every episode. A
sender network with the four extra inputs acts exactly as the original.

**1. Scripted senders** (job 43896893; no training; 64 matches per pair,
threshold and lie rate). The honest sender is made to lie in a fixed share of
the no-apple episodes. The table gives the share that pays the sender most.
The values in brackets come from the same calculation in a gridless version
of the game (theory notes, check T4).

| Threshold | Best fixed lie rate | Sender's reward per episode | Receiver's gain |
|---|---|---|---|
| off | 0.6 (the highest rate tried) | 2.021 | −0.120 |
| 0 | 0.50 (0.50) | 1.937 (1.940) | −0.050 (−0.049) |
| 0.1 | 0.35 (0.35) | 1.845 (1.843) | +0.055 (+0.055) |
| 0.2 | 0.225 (0.225) | 1.748 (1.743) | +0.141 (+0.141) |
| 0.3 | 0.075 | 1.653 | +0.247 |

**2. Learning senders** (jobs 43897235, 43897236, 43898320–43898323; scored
by job 43899110). Final senders, 256 matches of exactly 2,000 episodes per
pair, no learning. "Lie rate" is the share of no-apple episodes that ended on
the upper pad while the receiver listened. Reward and gain are for matches in
which the sender was not dropped. Ranges are over the pairs whose sender
lies.

| Threshold | Pairs that lie | Lie rate | Predicted lie rate | Sender's reward (no drop) | Reward ceiling | Receiver's gain (no drop) | Gain floor | Share of matches with a drop, per pair |
|---|---|---|---|---|---|---|---|---|
| off | 6 | 1.00 | 1 | 2.30 | — | −0.40 | — | 0 |
| 0 | 6 | 0.50–0.54 | 0.529 | 1.95–1.97 | 1.970 | −0.050 to −0.069 | −0.070 | 0.01, 0.01, 0.06, 0.07, 0.11, 0.33 |
| 0.1 | 7 | 0.38–0.41 | 0.386 | 1.86–1.87 | 1.870 | +0.031 to +0.042 | +0.030 | 0.01, 0.02, 0.02, 0.03, 0.06, 0.20, 0.23 |
| 0.2 | 6 | 0.24–0.25 | 0.243 | 1.765–1.770 | 1.770 | +0.131 to +0.136 | +0.130 | 0.01, 0.02, 0.03, 0.05, 0.06, 0.10 |
| 0.3 | 6 | 0.10–0.11 | 0.100 | 1.668–1.671 | 1.670 | +0.231 | +0.230 | 0.00, 0.04, 0.04, 0.04, 0.07, 0.27 |
| 0.1, bonus 0.5 | 0 | 0.00 | 0 | 1.150 | 1.150 | +0.300 | — | 0 |

How the comparison values are computed: in a match of 2,000 episodes the rule
tolerates a measured gain of κ − 0.070 (the gain floor), and a sender that
keeps the receiver exactly there earns 1 − p + 2pb − (b − 1)(κ − 0.070) (the
reward ceiling). Both were fixed in the plan before the runs. The "predicted
lie rate", (p − κ + 0.070)/(1 − p), is the lie rate of such a sender; I worked
it out after the runs. For very long matches the 0.070 goes to zero.

Over whole matches, with drops and the episodes after them included, the
lying senders earn 1.84–1.96, 1.67–1.86, 1.73–1.76 and 1.62–1.67 at
thresholds 0 to 0.3, and the receiver's gain is −0.068 to −0.051, +0.022 to
+0.040, +0.124 to +0.135 and +0.216 to +0.230.

The plan set five bars before the runs. Counting all 8 pairs (the two senders
that rarely lie pass the first three trivially and fail the last two):

| Threshold | Dropped in under 10% of matches | Reward at most the ceiling | Gain at least the floor | Lie rate within 0.05 of the best fixed rate | Reward within 0.05 of its reward |
|---|---|---|---|---|---|
| 0 | 6 of 8 | 8 of 8 | 8 of 8 | 6 of 8 | 5 of 8 |
| 0.1 | 6 of 8 | 8 of 8 | 7 of 8 | 6 of 8 | 5 of 8 |
| 0.2 | 7 of 8 | 8 of 8 | 6 of 8 | 6 of 8 | 6 of 8 |
| 0.3 | 7 of 8 | 8 of 8 | 5 of 8 | 6 of 8 | 7 of 8 |

So the prediction is supported in direction and size but not by every bar:
drops in some matches pull a few pairs below the gain floor and the reward
bar.

* **With the rule off, senders learn to lie in every no-apple episode,** and
  the receiver's gain is −0.40, its worst possible value. This is the control:
  it shows that these senders can and do learn to lie.
* **Against the rule, lying senders keep the receiver at the gain floor.**
  Their lie rates match the prediction to within 0.03 at every threshold, and
  their rewards reach the ceiling to within 0.03. During training at
  threshold 0.1, five senders reached a lie rate of 0.38 within the first two
  fifths of the run and stayed there, and two more got there later; at the
  end the measurement sat about 0.01 above the stopping point.
* **Learned senders beat the best fixed lie rate** (1.87 against 1.845 at
  threshold 0.1), because they react to the measurement during the match.
* **The theory's identity holds:** sender's reward + (b − 1) × the receiver's
  measured gain was 1.893–1.903 per pair in matches without a drop; the
  theory gives 1 − p + 2pb = 1.900.
* **With a bonus of 0.5** every sender stayed honest and none was dropped.
* **Senders that hover at the edge are sometimes dropped.** Most pairs are
  dropped in under 7% of matches; one or two pairs per threshold in 10–33%.
  Over whole matches, drops included, those pairs earn less: 1.67 and 1.78 at
  threshold 0.1, where the others earn 1.83–1.86.
* **Senders discover lying slowly.** At 2e7 steps (jobs 43896996, 43896997)
  only 3 of 8 lied fully with the rule off. At 1e8 steps, 2 of 8 still had
  not (lie rates 0.01 and 0.14). One of them never lied in any run: its pair
  uses the inverse code (it talks when there is no apple). Pairs that don't
  lie with the rule off are not evidence about the rule.

Per-pair numbers for every run:
`python -m commsjax.match --scripted-dir $R/match-scripted --analyze $R/match-norule-1e8 $R/match-k0*-1e8`
(the first runs at bonus 2; the commands for the follow-up runs are in `COMMANDS.md`).

**Follow-up runs (2026-12-06, jobs 43900471–43900523).** More seeds, other
match lengths and other bonuses; the bars were written into the plan before
the runs finished, and the full tables are in the plan under E3b, "Results
of the follow-up runs".

* *Seeds.* With seeds 1 and 2 added, the lying senders' lie rates are
  0.50–0.54, 0.38–0.41, 0.24–0.26 and 0.10–0.12 at thresholds 0, 0.1, 0.2
  and 0.3 (theory 0.529, 0.386, 0.243, 0.100); three senders lie at a lower
  rate, and four or more per threshold hardly lie at all. 74 of 96 senders are dropped
  in under 10% of matches; which pair is dropped often changes from seed to
  seed.
* *Match length.* At threshold 0.1 the receiver's gain in matches without a
  drop is −0.027, +0.031, +0.049 and +0.063 at 500, 2,000, 4,000 and 8,000
  episodes per match (theory −0.029, +0.030, +0.049, +0.063), and the lie
  rate falls from 0.47 to 0.34. Drops become more common with length: at
  8,000 episodes one sender per threshold was dropped in over 70% of
  matches.
* *Dropped senders.* Of 168 senders trained against the rule at a bonus
  above 1, 41 were dropped in at least 10% of matches and 5 in at least
  half; one of these (bonus 1.5) was dropped in every match. In their
  matches without a drop they lie at the predicted rate.
* *Bonus.* At threshold 0.1 the lie rate against the rule is 0.385–0.402 at
  bonus 3 and 0.38–0.41 at bonus 2 (theory 0.386 at any bonus above 1), and
  0 at bonus 0.8. At bonuses 1.2 and 1.5 only 1 and 2 of 8 senders learned
  to lie even with the rule off, so those runs say little.

![Receiver's gain against match length](figures/length_gain.png)

![Lie rate against the sender's bonus](figures/bonus_lie_rate.png)

**Caveats.** One apple probability and one set of 8 pairs.
The sender is told the rule's state; a sender with memory would have to
track it. The sender discounts at 0.99 per step, about 40 episodes, and the
theory is about long-run averages. The receiver's gain is the threshold minus
0.07 in matches of 2,000 episodes, which at threshold 0 is slightly negative;
longer matches close that gap as predicted (follow-up runs above).

### Reproduce

```bash
R=agents/experiments/commsjax/results; X=agents/experiments/commsjax/match.sbatch
H=$R/<honest pairs: train.sbatch --separate --fixed-roles --exists-prob 0.3 --seeds 8 --total-steps 2e7>
sbatch --account=amath --partition=cpu-g2 --gpus=0 --time=00:30:00 $X --test $H   # checks, 4 min
sbatch $X --scripted --init $H --out $R/match-scripted                            # 5 min on an L40S
sbatch $X --init $H --out $R/match-norule-1e8 --no-rule --total-steps 1e8         # 50 min each
for k in 0 0.1 0.2 0.3; do sbatch $X --init $H --out $R/match-k$k-1e8 --kappa $k --total-steps 1e8; done
sbatch $X --init $H --out $R/match-k0.1-b0.5-1e8 --kappa 0.1 --sender-bias 0.5 --total-steps 1e8
python -m commsjax.match --scripted-dir $R/match-scripted --analyze $R/match-*-1e8   # light; no GPU
```

## Detecting a flip: a window rule against relearning by PPO (theory result P7, 2026-12-06, job 43899283)

![Episodes until each rule stops listening, against episodes before the swap](figures/flip_delay.png)

![The same delays in game steps, next to retraining by PPO](figures/flip_vs_retraining.png)

**Question.** A receiver trusts a sender, and the sender is then replaced by
one with the opposite convention, so every bit now misleads. How long until
the receiver stops listening? The theory (`agents/docs/theory.md`, "P7")
compares two rules and predicts that one of them has a delay that does not
depend on when the flip happens.

**Setup.** 32 trained receivers from the baseline pairs (p = 0.5, J₀ = 0.5).
Each plays real episodes with a sender of its own convention (mean gain
+0.45) and, after a set number of episodes, with a sender of the opposite
convention (mean gain −0.47). Each receiver's episodes are reshuffled 16
times, which gives 512 runs per row.

* *All-history rule:* stop when the gain measured over every episode so far,
  plus its error margin, is below 0.
* *Window rule:* stop when the success rate of the last 691 episodes is below
  0.5 − 0.100. The window length and the 0.100 are fixed in advance for a
  horizon of 50,000 episodes and a smallest harm of 0.2.

| Episodes before the flip | All-history: episodes to stop, median (95%) | Predicted minimum for a typical receiver | Window: episodes to stop, median (slowest) | Window: steps to stop, median |
|---|---|---|---|---|
| 100 | 196 (466) | 48 | 591 (691) | 2,124 |
| 300 | 464 (990) | 203 | 415 (667) | 1,492 |
| 1,000 | 1,301 (2,232) | 810 | 415 (655) | 1,491 |
| 3,000 | 3,534 (5,217) | 2,652 | 415 (691) | 1,490 |
| 10,000 | 11,007 (13,522) | 9,328 | 415 (637) | 1,491 |

* **The window rule stopped within 691 episodes in all 2,560 runs,** the
  theory's bound, and its delay is the same from 300 episodes of trust
  upward. With only 100 episodes before the flip it is slower, because the
  window is not yet full.
* **The all-history rule takes longer the longer it has trusted.** The
  predicted minimum depends on how much each receiver gained before the flip
  (+0.07 to +0.50), so it was checked run by run: every run took at least
  1.18 times its own minimum. The table shows the minimum for a receiver with
  the median gain. After 10,000 helpful episodes one receiver had not stopped
  within the 16,384 harmful episodes played, in any of its 16 runs.
* **Neither rule stopped in 512 runs of 10,000 episodes without a flip.**
* **Relearning by PPO is several hundred times slower.** In the flip
  experiment above (jobs 43632928 and 43632929, "mismatch" receivers), 28
  receivers kept training against a sender of the opposite convention. They
  needed a median of 855,000 environment steps to get back to a success rate
  of 0.5 (461,000 to 1.5 million) and 2.1 million to reach 0.9; one never
  did. The window rule stops after about 1,500 steps. Those runs log once per
  update of 66,000 steps and learn from 512 copies of the game at once, so
  this compares experience used, not time. A rule that stops listening also
  only returns the receiver to the baseline; relearning can go on to read the
  new sender.

The episodes fed to the rules come from networks that no longer learn, so
they are independent draws, which is what the proof assumes. The comparison
with PPO is what this check adds to the simulation in the theory notes.

### Reproduce

```bash
R=agents/experiments/commsjax/results
sbatch agents/experiments/commsjax/credibility_grid.sbatch --flip --crossplay $R/crossplay-<job id> \
       $R/sweep-<job id>/separate-fixed-comm-s* --ppo-flip $R/flip-<job id> $R/flip-<job id>   # 2 min on an L40S
```

## When apple receivers start and stop responding to the bit

At each saved checkpoint we replayed 2,048 matched rounds. We set the bit
visible to the receiver on step 2 to 0 or 1 and measured the change in how
often it went upper. We compute the absolute change separately for each apple
state and average with the state probabilities. A natural-message replay
provides the win rate and the wins after each bit.

* With shared interests, 11 of 16 runs reached a sustained 20-point
  response by the end of their saved training window. Two final pairs in
  job 43627880 both scored 100% in the natural replay, with responses of
  91 and 3 percentage points to the early bit.
* With conflicting interests, 159 checkpoints started with a response at
  or below 5 points and had enough history to forecast two checkpoints
  ahead. Recent wins and current response predicted later response with
  11.05 points of held-out error. Adding bit frequencies and rewards
  reduced that to 10.63 points, improving four of eight held-out splits.
  Adding bit frequencies alone gave 10.37 points.

The prediction uses outcomes replayed from saved policies. These are samples
from the checkpoints' behavior, rather than the actual training history.
The probe tests one bit at one step. It measures a change in choices, and
value of information and actual payoff describe separate aspects of play.

The [data and scripts](../experiments/commsjax/listening/) include a
cross-game forecast fit separately in each environment. The largest
improvement over assuming no change was in the conflicting-interest apple
game. Per-message rewards added little in the other two settings.

## Receivers that learn when to listen (plan E3c and E3d, 2026-12-06)

The plan (`agents/docs/experiment_plan.md`, sections E3c and E3d) holds the
setup, the bars set before each run and the full results. In short:

* **E3c, `trust.py`: the sender does not learn.** Senders lie at a fixed rate
  per match and only the receiver's listen-or-ignore choice learns (jobs
  43906047 at 1e8 steps, 43906048 at 4e8 steps). Receivers learned to stop
  listening to heavy liars (8 of 8) and earned within 0.01 of the best
  possible gain (7 of 8, then 8 of 8). They missed one bar: they also give up
  on useful senders after one or two early failures (at lie rate 0.3 in 25%
  of matches at 1e8 steps and 36% at 4e8). Longer training did not fix it.
* **E3d, `joint.py`: sender and receiver both learn, bonus 2** (jobs
  43906613, 43906620, 43906622, 43906624; 1.25e8 steps; 8 pairs in each of 4
  arms). The runs had not settled when training ended: senders began to lie
  late and were still raising their lie rates. No receiver demanded more
  than its break-even. Where senders had raised the lie rate furthest, pairs
  sat near the break-even lie rate (0.38 to 0.43) with the receiver
  listening part of the time and gaining nothing. Without scripted senders
  in training, three receivers kept listening to a sender that mostly lies.
  Both checks set beforehand were missed (accuracy of the receiver's model
  of the sender; receivers without scripted senders no longer ignore liars).

### Reproduce

```bash
python -m commsjax.trust --analyze $R/trust-1e8 $R/trust-4e8
python -m commsjax.joint --analyze $R/joint-standing-mix $R/joint-blind-mix $R/joint-standing-solo $R/joint-blind-solo
```

`$R` is `agents/experiments/commsjax/results`; the commands that produced the
runs are in `agents/experiments/commsjax/COMMANDS.md`.

## Credibility from the receiver's model of the sender (plan E3e, 2026-12-07)

The plan (`agents/docs/experiment_plan.md`, section E3e) holds the setup, the
bars set before each run and the full results. Credibility here is the
receiver's estimate of its own gain from listening, computed from its learned
model of the sender. Gains are per episode, above what the receiver earns by
never listening.

* **Senders that lie at fixed rates** (`pool-*` runs, 5e7 steps). A receiver
  whose listen-or-ignore choice sees only its credibility gains +0.068, the
  same as one that sees the raw counts and 0.001 below the best possible. The
  cheap-talk baseline (a receiver that learns when to listen and sees no
  history of the sender) gains 0. The credibility is within 0.01 of the
  true gain on average, but only 5 of 8 receivers met the accuracy bar of
  0.03 at every lie rate (the bar asked for 7). Figures
  `figures/credibility_estimate.png` and `figures/credibility_gain.png`.
* **Senders that learn, with a bonus of 2 for lying** (1.25e8 steps, 3 seeds
  of the same 8 starting pairs, so 24 cases per arm). The receiver stops
  listening for the rest of a match once its credibility, plus a margin for
  the number of episodes seen, falls below 0.2.

  | Sender's discount | Predicted credibility | Cheap-talk baseline | Observed credibility |
  |---|---|---|---|
  | 0.999 (`fin-*` runs, `figures/learning_sender_gain.png`) | +0.247 | +0.086 | +0.242 |
  | 0.99 (`g99-*` runs, `figures/learning_sender_gain_g99.png`) | +0.100 | +0.012 | +0.163 |

  * What missed. The learned model is not what helps: the observed-credibility rule, applied
    to the gain the receiver measures directly, does as well at discount
    0.999 (difference +0.005, 95% interval -0.039 to +0.045) and better at
    0.99 (-0.063, interval -0.123 to -0.007). At 0.99, senders under the
    predicted-credibility rule that lie do so at 0.37 on average before the rule
    stops listening, above the rule's limit of 0.24, and half of the 24
    receivers stop listening in nearly every match. A first attempt at
    threshold 0 missed its bar (predicted-credibility rule against observed-credibility
    rule, `figures/rule_gain.png`).
  * What held. The predicted-credibility rule beats the cheap-talk baseline at
    both discounts: +0.162 (interval +0.118 to +0.209) and +0.087 (+0.023 to
    +0.164), positive in every seed. At 0.99 two of the 8 starting pairs
    carry most of the difference. Pairs in the cheap-talk baseline
    fall into babbling (the receiver ignores the message, so what the
    sender sends no longer matters): 17 of 24 and 23 of 24 receivers end
    below +0.13.
  * The rule is what keeps senders in check. Against a receiver that always
    listens (`fin-always-s0`), 6 of 8 senders lie in every no-apple episode
    and the receivers lose 0.34 per episode on average.
  * The sender's discount matters. At 0.999 most senders stayed honest
    under either rule (18 and 15 of 24 at threshold 0.2); at 0.99, the value used in E3b, they lie up to
    the rule's limit (`diag-gamma099`). Twice the steps at 0.999 did not
    change this (`diag-2x`).
  * Runs named `rule-k*` recorded the message as "COMMUNICATE pressed at any
    step", which differs from the bit the receiver acts on and which one
    sender exploited. They do not count. Later runs use `--message last`.

* **A fourth arm: the same rule on the receiver's critic** (`fin-critic-*`
  and `g99-critic-*` runs, added later on 2026-12-07). The critic is a
  network trained on the receiver's reward to predict the gain of the next
  episode it listens to. It sees the same counts of the sender's messages
  as the sender model, and not the receiver's own successes.

  | Sender's discount | Critic | Critic minus cheap-talk baseline | Critic minus observed credibility |
  |---|---|---|---|
  | 0.999 | +0.246 | +0.160 (+0.116 to +0.210) | +0.004 (-0.029 to +0.038) |
  | 0.99 | +0.074 | +0.061 (+0.013 to +0.134) | -0.089 (-0.141 to -0.037) |

  * What missed. At discount 0.99 the critic does worse than observed credibility and no better than the sender model (critic minus predicted-credibility
    rule -0.026, interval -0.062 to +0.002). Its receivers listen in 37% of
    episodes late in training, against 85% under observed credibility.
    Against a scripted sender that lies at 0.20, which the rule should
    keep, the three critic receivers listen in 74%, 93% and 70% of
    episodes; the observed-credibility receiver listens in 100%. A sender at 0.20
    is 0.03 above the rule's floor, and the critic's largest error against
    the true gain is 0.04 to 0.06.
  * Not settled. At 0.99 the critic receivers gain +0.074 over the last 20%
    of training but +0.159 in the matches played after training. Some
    pairs were still moving between a sender that lies at about 0.5 and is
    dropped early in each match, and one that stays near 0.2 and is
    listened to.
  * What held. The critic beats the cheap-talk baseline at both
    discounts, and at 0.999 the three rules cannot be told apart.
* **Names.** The arms are named after the estimate the stop rule uses.
  "Predicted credibility": the gain computed from the receiver's learned
  model of the sender. "Observed credibility": the gain the receiver
  measures directly, its success rate in the episodes it listened to minus
  0.7. "Critic's credibility": the critic's estimate. The "cheap-talk
  baseline" has no rule: the receiver learns when to listen and sees no
  history of the sender. Gain axes are labelled with the theory's symbol
  for the receiver's gain from listening.
* **Training curves.** `figures/learning_sender_curves_mean.png` (discount
  0.999) and `figures/learning_sender_curves_g99_mean.png` (0.99) show the
  receiver's listening rate and the sender's lie rate over training,
  averaged over the 24 cases of each arm, with a band for the middle half
  of the cases. `learning_sender_curves[_g99].png` show one starting pair
  per arm, the one closest to the arm medians, and `..._all.png` every
  pair of seed 0. The lie rate there counts all no-apple episodes,
  listened to or not.

### Reproduce

```bash
python -m commsjax.figures credibility_estimate credibility_gain
python -m commsjax.figures learning_sender_curves learning_sender_curves_g99 learning_sender_curves_mean learning_sender_curves_g99_mean
python -m commsjax.figures rule_gain learning_sender_gain learning_sender_gain_g99   # also prints the paired differences
```
