# Experiment plan: Learned Credibility Without Commitment

Last updated 2026-12-06. This file says what the project is testing, what has
been run, what was found, and what comes next. Full tables, figures and the
commands to reproduce each result are in `agents/commsjax/README.md`. The
proofs behind the predictions are in `agents/docs/theory.md`; each experiment
below names the section of that file it tests. Papers are cited by author and
year and listed under "References" at the end.

## The question

One player (the sender) knows something the other (the receiver) needs, and
can send it a message that costs nothing and binds the sender to nothing.
When should the receiver act on the message? The project measures how much
the receiver gains by listening, and studies how that gain can be learned
and tracked when the sender may profit from lying.

## The game

A small gridworld with two rooms and two players.

* **The sender** is in a room where an apple is present in some episodes.
* **The receiver** is in the other room and can't see the apple. It ends the
  episode by stepping on one of two pads. The upper pad is correct when the
  apple is present, the lower pad when it is absent. A correct pad pays both
  players 1.
* **The channel** is a single bit that the sender can switch on at any step
  and the receiver sees.
* Both players are neural networks trained with PPO, a standard
  reinforcement-learning method. Each has its own network, the sender is
  always the same player, and no player has memory across steps, unless
  stated otherwise.

## Terms

Each term has a plain name, used in the text below, and a symbol, used in
tables and in the theory notes.

| Plain name | Symbol | Meaning |
|---|---|---|
| Apple probability | p | The share of episodes in which the apple is present. 0.5 in the first experiments, 0.3 in the later ones. |
| Success rate | J | The share of episodes in which the receiver picks the correct pad. |
| Baseline | J₀ | The best success rate a receiver can get without the channel: always pick the likelier pad. 0.5 at p = 0.5 and 0.7 at p = 0.3. |
| Gain from listening | Δ | Success rate minus baseline, for one sender and one receiver. The proposal calls it the reliance gain. Negative means the receiver would do better by ignoring the sender. |
| Value of the signal | VoI | The gain the best possible receiver would get from this sender. We can't find the best receiver exactly, so we report the best of several candidates (a lower bound). It is never below 0, because a receiver can always ignore the bit. |
| Loss | L | Value of the signal minus gain from listening: what this receiver leaves unused or gives away. |
| Convention | — | Which bit value a pair uses for "apple". Pairs trained separately often pick opposite conventions. |
| Bonus | b | Extra reward paid to the sender, and only the sender, whenever the receiver picks the upper pad, right or wrong. It gives the sender a reason to lie. |
| Lie rate | y | The share of no-apple episodes in which the sender signals "apple". When the receiver follows the signal, this equals the share of no-apple episodes that end on the upper pad, which is how the training runs record y. The matching share for apple episodes is x. |
| Honest sender or pair | — | One trained with no bonus, whose signal matches the apple. |
| Frozen | — | A network that is no longer trained. |
| Threshold | κ | In the threshold experiment: the lowest measured gain from listening at which the receiver keeps listening. |
| Pair, seed | — | One sender and one receiver trained together from one random starting point. |
| Step | — | One move by both players. An episode lasts at most 100 steps; training runs last 1e7–1e8 steps. |
| Checkpoint | — | A copy of both networks saved partway through training. |
| Role assignment | — | Which of the two players is the sender. Fixed in most runs; drawn at random each episode in some early setups. |

## Status

| Tag | Experiment | State | Result in one line |
|---|---|---|---|
| — | Baseline training, aligned interests | Done | 124 of 128 pairs learned to communicate; gain from listening 0.48–0.50 of a possible 0.5 in every setup. |
| E1 | Is a low gain the sender's fault or the receiver's? | Done | Both occur: some failed pairs have a worthless signal, others have a good signal that the receiver ignores. |
| E2 | Can listening be worse than not listening? | Done | Yes. A receiver paired with a sender of the opposite convention scores 0.062, far below the baseline of 0.5, and relearns 2–3 times more slowly than a receiver that never had a channel. |
| E3 | Give the sender a reason to lie | Pilot done; full sweep not run | With a bonus below 1 nothing changes. Above 1 the receiver's average gain falls to 0, as the theory predicts, but through a repeating cycle of trust and exploitation, not a stable state. |
| E3b | Can a receiver's threshold rule keep a lying sender in check? | Done for one bonus and four thresholds | Mostly yes. With the rule off, senders learn to lie in every no-apple episode. Against the rule they lie only as much as it tolerates (about 0.52, 0.39, 0.24, 0.10 at thresholds 0, 0.1, 0.2, 0.3). But one or two senders per threshold are still dropped in over 10% of matches, which misses the bar set beforehand. |
| E4 | Partially honest messages with more than two states | Not started; optional | — |
| E5 | Track the gain from listening during play | Not started; the estimator itself is proven and checked | — |
| E6 | Compare receivers with and without that estimate | Not started | — |
| E7 | What would a sender gain by committing to a strategy? | Formula derived; comparison figure not made | A cycling sender earns 1.11–1.21 per episode; commitment would pay 1.6–1.9. |
| — | Theory | 8 results proven, 1 sketched; 3 checks in simulation; 6 results tested in the gridworld | See "Theory" below. |

## What we have learned so far

1. **With aligned interests, 124 of 128 pairs learned to communicate**
   (p = 0.5). The mean gain from listening is 0.48–0.50 in every training
   setup. E1 examines the four failures.
2. **A low gain has two different causes, and the loss separates them**
   (E1). The sender's signal may be worth nothing, or the signal may be good
   while the receiver doesn't use it.
3. **Listening can hurt** (E2). A receiver that reads the bit the wrong way
   round scores 0.062, a gain of −0.438. It also takes 2–3 times as long to
   relearn as a receiver that never had a channel.
4. **A sender paid to lie doesn't settle into silence. The pair cycles**
   (E3). The receiver trusts, the sender starts to lie, the receiver stops
   listening, the sender drifts back to honesty, and the receiver trusts
   again. The receiver's gain averages 0 over time, which is the theory's
   prediction, but it averages −0.2 in the worst phase and reaches −0.40 in
   single pairs.
5. **The loss arises in opposite ways within one run** (E3). In one phase
   the receiver follows a signal that is worth nothing. In another it
   ignores a signal worth 0.27 of a possible 0.30.
6. **The sender loses by lying.** A cycling sender earns 1.11–1.21 per
   episode, and a sender that starts lying to a trusting receiver ends at
   about 0.9. Staying honest would have paid 1.45–1.6.

7. **A receiver's stop-listening rule does what a promise by the sender
   would do** (E3b). The receiver measures its gain from listening and stops
   for good when the measurement falls below a threshold. Senders trained
   against this rule keep the receiver just above the threshold: they lie
   as much as the rule tolerates and no more. Over whole matches they earn
   1.62–1.96 per episode, where a cycling sender earned 1.11–1.21, and the
   receiver's gain stays within 0.09 of the threshold, never near the −0.40
   it suffers with the rule off. The result misses one bar set beforehand:
   one or two senders per threshold are dropped in over 10% of matches.
8. **A rule that looks only at recent episodes detects a change of sender
   after the same delay whenever the change happens** (gridworld test of
   theory result P7): a median of 415 episodes, about 1,500 steps. A rule
   that averages all past episodes takes longer the longer it has trusted,
   and a receiver that relearns by PPO needs about 855,000 steps to stop
   being harmed.

## Assumptions the work has gone ahead under

Nobody outside this workstream has confirmed these. Each one is a choice a
teammate may want to revisit.

1. **Only the JAX version of the game is used.** It was checked against the
   original Lua game on five probes. Results are not reproduced in the Lua
   game.
2. **The sender's incentive to lie is a flat bonus** for the upper pad. The
   alternative is the circular-bias form of Noukhovitch et al. (2021).
3. **The gain from listening uses the receiver's reward only,** as in the
   proposal.
4. **The apple probability is 0.3 once the sender has a bonus.** At 0.5 a
   receiver fooled into always picking the upper pad still scores 0.5, the
   same as the baseline, so the gain could never go negative. At 0.3 the
   baseline is 0.7 and a fooled receiver scores 0.3, a gain of −0.4.
5. **The baseline at p = 0.3 is the exact value 0.7,** not a trained
   receiver. No receiver has been trained without the channel at p = 0.3.

## Next steps, in order

Settled on 2026-12-04, before the list:

* **A frozen honest receiver is a sound starting point for the threshold
  experiment.** Receivers from honest pairs pick the upper pad whenever the
  bit says "apple", against a scripted liar and against senders trained with
  a bonus (the two shares differ by under 0.01 on average). E3b has since
  trained senders against such a receiver.
* **The 20 unsure checkpoints in the cycle analysis.** Four more new
  receivers per checkpoint all ended at the baseline, so no trained receiver
  gets value from those senders. A receiver that waits and reads a long
  silence might; that is untested.
* **The cycle does not die out with longer training** (a teammate's runs,
  2026-12-05). 8 pairs at each of bonus 1.5 and 2 trained for 1e8 steps,
  ten times our runs. In the last 2e7 steps every pair's success rate was
  at times above and at times below the baseline of 0.70; 13 of 16 swung by
  more than 0.3. Three pairs stayed within 0.54–0.76. Data and script:
  `agents/experiments/commsjax/training_stability/`. The training command
  for those runs is not in the repository.

* **The threshold experiment is built and run** (E3b, 2026-12-06). Its
  result is finding 7 above; its limits are listed in the E3b section.

1. **Close the gaps in the threshold experiment** (E3b): more pairs per
   threshold; longer matches, where the sender's lie rate should fall to
   the long-match prediction; a sender that is not told the rule's state
   and has to remember it (see "Memory" under E3b).
2. **Run the full bonus sweep** (E3): bonus values between 0.5 and 1.5, 16
   pairs each, and runs longer than 2e7 steps.
3. **Make the commitment comparison figure** (E7; mostly already computed).
   It can now include the senders of E3b.
4. **The online-tracking experiments** (E5, E6): the largest build.

## Experiments

### Baseline training with aligned interests (done)

* **Question:** do pairs learn to use the channel at all?
* **What was run:** four training setups (one shared network or two separate
  ones; sender chosen at random each episode or fixed), 32 seeds each, at
  p = 0.5. Also 32 seeds with the channel removed, as the baseline.
* **Result:** the mean gain from listening is 0.48–0.50 in every setup.
  Pairs that learned: 31, 31, 30 and 32 of 32. The setup with separate
  networks and a fixed sender learned fastest and had no failures, so all
  later experiments use it.

### E1. Is a low gain the sender's fault or the receiver's? (done)

* **Question:** when the gain from listening is low, is the signal worthless
  (low value), or does the receiver fail to use it (high loss)?
* **Theory:** `agents/docs/theory.md`, "P1. Decomposition" (gain = value −
  loss) and "P4. Information and value".
* **Method:** freeze each sender, train new receivers against it, and also
  try receivers from other pairs. The best score gives the value of the
  signal. Every score uses a fresh set of starting states with exactly the
  right share of apple episodes.
* **Results:**
  * All 32 pairs that learned normally: value 0.500, loss 0.000.
  * Two pairs that had learned and later collapsed: value 0.500, loss about
    0.5. The sender is still informative and its own receiver ignores it.
  * Two pairs stuck at a success rate of 0.74: value under 0.05 in the role
    assignment that fails. The sender is close to uninformative.
* **During training** (16 pairs, 19 checkpoints each): the sender becomes
  partly informative before the receiver succeeds. Its talk rates in the two
  apple states separate 2.6e5–4.6e5 steps before the success rate rises
  (median 3.9e5), and the loss peaks at 0.16–0.33 per pair.
* **What did not hold:** the plan expected moments during learning where the
  signal already has its full value while the gain is still 0. At this
  spacing of checkpoints there are none: the signal gains value gradually,
  a little ahead of the receiver.
* **Later in training:** three pairs lost success while their senders kept
  talking as before, so a full-value signal with no gain does occur, but
  after learning and not during it.

### E2. Can listening be worse than not listening? (done)

* **Question:** does a receiver that misreads the sender do worse than one
  that ignores it?
* **Theory:** `agents/docs/theory.md`, "P1. Decomposition" (how negative the
  gain can be), "P4. Information and value" (a misread signal carries full
  information) and "P7. Detecting a flip" (how fast a rule notices, tested
  on these pairs; see "Theory" below).
* **Method:** play every trained sender with every trained receiver, with no
  further training. Then take pairs of opposite conventions (the situation
  right after a sender flips its convention) and train the receiver until it
  recovers.
* **Results:**
  * Pairs of opposite conventions score 0.062 on average, a gain of −0.438.
  * Recovery (28 runs per kind of receiver, same frozen senders). Median
    steps to a success rate of 0.99: misreading receiver 3.0e6; untrained
    receiver 1.05e6; receiver trained without a channel 1.15e6; receiver
    trained with a sender that talks at random 1.3e6.
  * Run by run, the misreading receiver took a median of 2.7 times as long
    to reach 0.9 as the no-channel receiver and 2.2 times as long as the
    random-talk receiver, and was slower in all 28 runs against each. So
    misreading, and not merely having been trained before, causes the
    slowdown.
* **Open:** some recovering receivers stall at 0.875. They always pick the
  wrong pad in one of the eight combinations of apple state and the
  direction they start out facing. We don't know why that one combination
  fails. The full stall happened in 1 of 28 misreading runs. Trained
  receivers of all three kinds sometimes ended with a failing combination
  (2, 4 and 2 of 28 runs); untrained receivers never did.

### E3. Give the sender a reason to lie (pilot done; full sweep not run)

* **Question:** at what bonus does the receiver stop listening?
* **Prediction** (`agents/docs/theory.md`, "P2. Equilibrium benchmark", proven for a one-shot version of the game
  without the grid): below a bonus of 1 the sender can stay honest, and the
  gain from listening is then p = 0.3 (an outcome with no communication and
  a gain of 0 is also stable). Above 1 no honest outcome is stable and the
  gain is 0.
* **Pilot** (p = 0.3; bonus 0, 0.5, 1.5 and 2; 8 pairs each; once starting
  from untrained networks and once from honest pairs):
  * Bonus below 1: all 32 pairs end with a gain of 0.27–0.30.
  * Bonus above 1: none of the 32 pairs ends above 0.15.
  * An honest pair that is given a bonus above 1 is exploited first: the
    gain falls to −0.40 within about 1e6–2e6 steps, and then the receiver
    stops listening. 7 of these 16 pairs ended in the predicted state
    (always the lower pad).
  * Pairs trained from untrained networks with a bonus above 1 never
    settled within 2e7 steps. Their gain swings between about +0.26 and
    −0.40.
* **Inside the swings** (8 pairs each at bonus 1.5 and 2, value of the
  signal measured at 31 checkpoints per pair). Most pairs repeat four
  phases, usually in this order:

  | Phase | Gain from listening | Value of the signal | Loss |
  |---|---|---|---|
  | The receiver listens and gains | about +0.17 | about 0.23 | 0.06 |
  | The sender signals "apple" in about 70% of no-apple episodes; the receiver still picks the upper pad in 52–57% of them | about −0.2 | 0 | about 0.2 |
  | The receiver ignores a worthless signal | 0 | 0 | 0 |
  | The sender is honest again; the receiver still ignores it | 0 | 0.27 | 0.27 |

  The time average of the gain matches the prediction of 0. The pairs are
  not in the predicted state, though: the signal is worth more than 0.2 at
  about a quarter of the checkpoints.
* **Open:**
  * Why the sender turns honest again while it is being ignored.
  * Why 7 of 16 pairs settled after starting from an honest pair and 0 of
    16 did from untrained networks.
  * At 20 checkpoints in the "ignores a worthless signal" phase (mostly two
    pairs), a second measure says the signal may have some value. Five
    trained receivers per checkpoint found none. A receiver that waits for a
    long silence might; that is untested.
* **Still to run:** bonus values between 0.5 and 1.5 (the plan lists 0,
  0.25, 0.5, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0 with 16 pairs each; values
  near 1 will be noisy because lying gains only b − 1), and runs longer than
  2e7 steps, because at p = 0.3 communication appears only after 0.7e7–1.7e7
  steps. About 6 GPU-hours.

### E3b. Can a receiver's threshold rule keep a lying sender in check? (done for bonus 2; see limits)

* **Question:** suppose the receiver keeps a running measurement of its gain
  from listening and stops listening for good once that measurement falls
  below a threshold. Does a learning sender with a bonus above 1 then lie
  only as much as the threshold allows?
* **Theory:** `agents/docs/theory.md`, "T6. A credibility threshold replaces
  commitment"; the measurement and its margin are from "P5. Anytime-valid
  credibility".
* **Prediction:** yes. In long matches the sender's best lie rate is
  (p − κ)/(1 − p) for threshold κ, the receiver's gain settles at κ, and the
  sender earns 1 − p + 2pb − (b − 1)κ per episode. In a match of T episodes
  the rule still tolerates a measured gain of κ − w, where w is its error
  margin after T episodes (0.070 at T = 2,000). The plan therefore fixed,
  before the runs, a "gain floor" of κ − w and a "reward ceiling" of the
  long-match reward plus (b − 1)·w, and took the best fixed lie rate of a
  scripted sender as the value to compare with.
* **Set before the runs. The prediction is supported if,** for the final
  senders: the sender is dropped in under 10% of matches; its lie rate and
  its reward are within 0.05 of the best scripted values; no sender earns
  more than the reward ceiling; and the receiver's gain is no lower than
  the gain floor.
* **Would count against it:** senders that keep being dropped and never
  learn to stay above the threshold. A sender that stays fully honest at
  threshold 0, although the rule-off control shows it can learn to lie,
  would say the training method is too cautious, not that the prediction is
  wrong.
* **Why it matters:** in E3, with no such rule, pairs cycle, the receiver's
  gain falls as low as −0.40, and the sender earns 1.1–1.2, below the 1.6
  that honesty pays. The prediction says a rule on the receiver's side
  removes both losses without any commitment by the sender.
* **Setting:** p = 0.3, bonus 2, thresholds 0, 0.1, 0.2 and 0.3, 8 pairs.
* **A match** is a series of about 2,000 episodes between one sender and one
  receiver.
  * The receiver is a network from a pair trained without a bonus, which is
    no longer trained, plus the rule. The rule is ordinary code.
  * The rule: after n episodes of listening, the measured gain is the
    success rate of those episodes minus 0.7. Its margin of error is
    √(log(π²n²/(3·0.05)) / (2n)), which holds at every n at once with 95%
    confidence. The receiver listens while measured gain plus margin is at
    least the threshold. From the first episode where it is lower, the
    receiver ignores the sender for the rest of the match.
  * "Ignoring" is done by showing the receiver the signal that a copy of the
    honest sender gives in a no-apple episode. The receiver then picks the
    lower pad in every episode (checked).
* **The sender** starts as the same pair's honest sender and is trained with
  PPO for 1e8 steps. It is shown four extra numbers: how far the measurement
  is above the threshold; roughly how many more lies the rule would
  tolerate (the first number times n, on a scale the network can resolve);
  how many episodes the receiver has listened to; and whether it has been
  dropped. The network's weights for these inputs start at zero, so the
  sender starts out behaving exactly as the honest sender did.
* **No end-of-match effects:** the sender doesn't see how much of the match
  remains, match lengths vary between 1,000 and 3,000 episodes, matches in
  the parallel copies of the game start at different times, and the
  sender's estimate of future reward is never cut off at the end of an
  episode or a match.

**Results** (2026-12-06; full tables in the README, "A receiver's
stop-listening rule holds a lying sender to the threshold").

1. *Scripted senders reproduce the theory's table.* The honest sender was
   made to lie in a fixed share of no-apple episodes. The share that pays it
   most, its reward and the receiver's gain match the gridless calculation
   in `agents/docs/theory.md` (check T4):

   | Threshold | Best fixed lie rate (gridless) | Sender's reward (gridless) | Receiver's gain (gridless) |
   |---|---|---|---|
   | 0 | 0.50 (0.50) | 1.937 (1.940) | −0.050 (−0.049) |
   | 0.1 | 0.35 (0.35) | 1.845 (1.843) | +0.055 (+0.055) |
   | 0.2 | 0.225 (0.225) | 1.748 (1.743) | +0.141 (+0.141) |
   | 0.3 | 0.075 | 1.653 | +0.247 |

2. *With the rule off, senders learn to lie all the time.* 6 of 8 senders
   ended lying in every no-apple episode, earning 2.30 while the receiver's
   gain was −0.40. The other 2 had barely started to lie after 1e8 steps
   (lie rates 0.01 and 0.14). Senders discover lying slowly: at 2e7 steps
   only 3 of 8 had.
3. *Against the rule, the senders that lie keep the receiver just above the
   point where it would stop listening.* Final senders, 256 matches of
   2,000 episodes each, no learning. Ranges are over the pairs whose sender
   lies (6 or 7 of 8). "Whole match" includes matches with a drop and the
   episodes after it; "no drop" is the matches in which the sender was
   never dropped.

   | Threshold | Lie rate while listened to | Sender's reward: whole match | no drop | Reward ceiling | Receiver's gain: whole match | no drop | Gain floor |
   |---|---|---|---|---|---|---|---|
   | off | 1.00 | 2.30 | 2.30 | — | −0.40 | −0.40 | — |
   | 0 | 0.50–0.54 | 1.84–1.96 | 1.95–1.97 | 1.970 | −0.068 to −0.051 | −0.069 to −0.050 | −0.070 |
   | 0.1 | 0.38–0.41 | 1.67–1.86 | 1.86–1.87 | 1.870 | +0.022 to +0.040 | +0.031 to +0.042 | +0.030 |
   | 0.2 | 0.24–0.25 | 1.73–1.76 | 1.765–1.770 | 1.770 | +0.124 to +0.135 | +0.131 to +0.136 | +0.130 |
   | 0.3 | 0.10–0.11 | 1.62–1.67 | 1.668–1.671 | 1.670 | +0.216 to +0.230 | +0.231 | +0.230 |

   Worked out after the runs: a sender that holds the receiver exactly at
   the gain floor lies at rate (p − κ + w)/(1 − p), which is 0.529, 0.386,
   0.243 and 0.100 for the four thresholds. The learned lie rates are
   within 0.03 of these values. In matches without a drop the learned
   senders earn slightly more than the best fixed lie rate, because they
   adjust to the measurement as the match goes on.

   Against the bars set before the runs, counting all 8 pairs (the two
   senders that rarely lie pass the first three bars trivially and fail
   the last two):

   | Threshold | Dropped in under 10% of matches | Reward at most the ceiling | Gain at least the floor | Lie rate within 0.05 of the best fixed rate | Reward within 0.05 of its reward |
   |---|---|---|---|---|---|
   | 0 | 6 of 8 | 8 of 8 | 8 of 8 | 6 of 8 | 5 of 8 |
   | 0.1 | 6 of 8 | 8 of 8 | 7 of 8 | 6 of 8 | 5 of 8 |
   | 0.2 | 7 of 8 | 8 of 8 | 6 of 8 | 6 of 8 | 6 of 8 |
   | 0.3 | 7 of 8 | 8 of 8 | 5 of 8 | 6 of 8 | 7 of 8 |

   (The ceiling and floor are counted with a tolerance of 0.005.) So the
   prediction is supported in direction and size, but not by every bar: no
   sender exceeds the ceiling and the lying senders sit at the predicted
   lie rate, while drops in some matches pull a few pairs' whole-match
   reward and gain below the bars.
4. *The theory's identity holds.* In matches without a drop, the sender's
   reward plus (b − 1) times the receiver's measured gain was 1.893–1.903
   for every lying pair at every threshold; the theory's value is 1.900.
5. *Control with a bonus of 0.5:* all 8 senders stayed fully honest and
   none was ever dropped.

**Limits of the result.**

* **Senders are still dropped in some matches.** Most pairs are dropped in
  under 7% of matches, but one or two pairs per threshold are dropped in
  10–33%. The bar was under 10% for every pair. A sender that hovers at the
  edge of the rule's tolerance sometimes falls over it; after a drop it
  earns 0.7 per episode and the receiver's gain is 0, so whole-match
  numbers fall below the no-drop ones.
* **Two of the 8 senders learned to lie in only some runs,** so they say
  little. One of them never lied in any run: it belongs to the pair whose
  code is inverted (it talks when there is no apple).
* **The receiver's gain is the threshold minus 0.07, not the threshold.**
  This is the finite-match effect the theory predicts, and at threshold 0
  it means a small negative gain (−0.05 to −0.07). Longer matches should
  close the gap; not run.
* **The sender is told the rule's state.** A sender without memory could
  not know it otherwise.
* **The sender looks about 40 episodes ahead** (discount 0.99 per step); the
  theory is stated for undiscounted long-run averages.
* **One bonus value, one training run per pair and threshold.**
* **Not covered:** whether the sender and the rule together form a stable
  outcome for both sides; a receiver that chooses its own threshold; a
  receiver that learns the rule (E5 and E6). The margin of error assumes
  that episodes are independent, which a sender that reacts to the
  measurement violates; the proof covers that case and these runs agree
  with it.

**Memory.** In this build, memory is supplied by hand: the rule keeps the
count, and the sender is shown the rule's state. A network with memory
(an LSTM) could replace either: a sender that works out from its own
history how much lying is still safe, and a receiver that learns when to
stop listening. Jaques et al. (2019) and Ndousse et al. (2021) describe
such networks for gridworld agents (appendices: one convolution, dense
layers, an LSTM of 128 cells; PPO on trajectory pieces of 16 steps with
stored hidden states). Both keep memory within an episode; ours would
have to persist across the episodes of a match.

* **Code:** `commsjax/match.py` (environment, scripted senders, training,
  tables), checks in `commsjax/test_match.py`, launcher
  `experiments/commsjax/match.sbatch`.
* **Cost so far:** about 6 GPU-hours.

### E4. Partially honest messages with more than two states (not started; optional)

* **Question:** with a moderate incentive to lie, do senders send coarser
  but still useful messages, as the theory of costless messages (Crawford
  and Sobel, 1982) predicts?
* **Theory:** not covered by `agents/docs/theory.md`, whose game has two
  states; its section "P2. Equilibrium benchmark" notes that an intermediate
  gain needs this richer game.
* **Method:** first reproduce the published result of Noukhovitch et al. (2021)
  in a small game without a grid, to check our training against it. Then
  extend the gridworld to several apple types and pads with a longer
  message, sweep the sender's incentive, and measure how much information
  the message carries alongside the gain from listening.
* **Cost:** about 10 GPU-hours and 1 week, mostly the new environment.
* **Can be skipped** if the paper stays with the two-state game.

### E5. Track the gain from listening during play (not started)

* **Question:** does a running measurement of the gain from listening turn
  negative before the receiver's behaviour changes?
* **Already in hand:** the running measurement and its margin of error are
  proven (`agents/docs/theory.md`, "P5. Anytime-valid credibility"; "C5′.
  Unknown baseline" covers a receiver that doesn't know the apple
  probability) and were checked in simulation and on recorded
  episodes of trained gridworld pairs (see "Theory"). What is missing is a
  receiver that plays many episodes in a row against the same sender.
* **Method:**
  1. Build a game of many consecutive episodes at p = 0.3 in which the
     receiver's reward reveals the apple state after each episode. (E3b
     needs a similar environment, so build them together.)
  2. Draw the sender for each match from a pool and swap it for another
     partway through some matches. The pool needs honest senders of both
     conventions and lying senders. **A sender trained with a bonus above 1
     is not a stable liar:** a saved copy is a snapshot of one phase of the
     cycle found in E3. Use scripted lie rates on top of honest senders, or
     pick saved copies by phase.
  3. Keep two running numbers per match, neither of which the receiver
     sees:
     * the *measured gain*: the receiver's success rate so far in the
       match, minus the baseline. It needs no knowledge of what the bit
       means, and it describes the receiver as it currently behaves.
     * the *measured value of the signal*: count how often each bit value
       went with each apple state, and compute the success rate of a
       receiver that picks the best pad for each bit value, minus the
       baseline. Use the bit from the receiver's second step of the
       episode, because the bit is reset to 0 at the start of every
       episode. The difference between the two numbers is the loss,
       measured during play.
  4. Train a receiver with memory on this game and compare the episode
     where its measured gain turns negative with the episode where it stops
     following the bit.
* **Supports the claim if:** after a swap to a lying sender, the measured
  gain turns negative at or before the episode where the receiver's
  behaviour changes.
* **Cost:** about 15 GPU-hours and 2 weeks.

### E6. Compare receivers with and without the measurement (not started)

* **Question:** does a receiver that is given the running measurement do
  better?
* **Theory:** `agents/docs/theory.md`, "P3. Misreading bound" (a receiver
  that acts on a model of the sender), "P7. Detecting a flip" and "P8.
  Drifting sender".
* **Receivers:** (1) trained without a channel; (2) trained with the channel
  and memory, from E5; (3) a hand-written receiver that counts how often
  each bit value went with each apple state and picks the best pad for
  those counts; (4) trained with the measurement and its margin as two extra
  inputs, once without memory and once with.
* **Method:** play all of them against the same senders: honest, lying, and
  swapped during the match.
* **Cost:** about 15 GPU-hours and 1 week after E5.

### E7. What would a sender gain by committing to a strategy? (partly done)

* **Question:** how far is a learned sender, which can't commit, from a
  sender that could announce its strategy and be held to it?
* **Done:** the best committed strategy is derived in `agents/docs/theory.md`, "P2. Equilibrium benchmark" (item 3): always
  signal "apple" when the apple is present, and in a share p/(1 − p) = 3/7
  of the other episodes. It pays the sender 1 − p + 2pb per episode: 1.6 at
  bonus 1.5 and 1.9 at bonus 2. The E3 pilot measured 1.11 and 1.21 for
  cycling senders, and 1.45 and 1.6 is what honesty would have paid.
  E3b's senders, held by a threshold of 0 at bonus 2, earned 1.95–1.97 in
  matches where they were not dropped.
* **To do:** a figure of both players' rewards against the bonus, with and
  without commitment, once the full sweep of E3 exists. Optionally add the
  learned-commitment method of "Lin et al." as a further comparison. (The
  project proposal cites it as [3]; the proposal is not in this repository,
  so check there which paper is meant.)
* **Cost:** under 1 GPU-hour; about 2 days of work.

## Theory

`agents/docs/theory.md` holds the statements and proofs. In plain words:

| Label | What it says | Status | Checked by |
|---|---|---|---|
| P1 | The gain from listening equals the value of the signal minus the loss. | Proven | E1 |
| P2 | In a one-shot version of the game, the gain is p below a bonus of 1 and 0 above it. | Proven | E3 pilot |
| P3 | The loss is bounded by how wrong the receiver's picture of the sender is. | Proven | Not tested: it is about a receiver that acts on an explicit model of the sender, and no such receiver exists yet (E6) |
| P4 | The information in a message limits its value but doesn't tell whether listening helps or hurts. | Proven | One E1 sender |
| P5 | A running measurement of the gain with a margin of error that holds at every moment, and a rule for when to stop listening. | Proven | Simulation; gridworld episodes of trained pairs; used live in E3b |
| C5′ | The same when the baseline is not known in advance. | Proven for the gridless game | Not tested |
| T6 | A receiver's threshold rule holds the sender to what commitment would pay it. | Proven as the sender's best reply | Simulation; gridworld with a learning sender (E3b) |
| P7 | Measuring over a recent window detects a flip after a delay that doesn't depend on when the flip happens. | Proven | Simulation; gridworld episodes of trained pairs |
| P8 | A receiver that restarts its learning can follow a slowly changing sender. | Sketched | Not tested: it needs a receiver that restarts its learning (E6) |

Results of the checks:

* **Margin of error (P5):** in simulation it missed the true gain in at most
  0.01% of runs (the guarantee is 5%). A sender with a gain of −0.4 was
  dropped after a median of 34 rounds.
* **On recorded gridworld episodes (P5):** 32 pairings of the same
  convention were never dropped and were certified as helpful after 21
  episodes. All 32 pairings of opposite conventions were dropped, after a
  median of 21 episodes and at most 741.
* **Threshold rule (T6):** the tables in E3b, in simulation and in the
  gridworld with a learning sender.
* **Flip detection (P7), simulation:** for a flip after 1,000 rounds, a rule
  that uses all past rounds needed a median of 916 more rounds, and a rule
  that uses the last 691 rounds needed 362.
* **Flip detection (P7), gridworld** (2026-12-06): 32 trained receivers
  played a sender with their own convention (gain +0.45) and then one with
  the opposite convention (gain −0.47).

  | Episodes before the flip | All past episodes: episodes to stop (median) | Predicted minimum for a typical receiver | Last 691 episodes: episodes to stop (median) |
  |---|---|---|---|
  | 100 | 196 | 48 | 591 |
  | 300 | 464 | 203 | 415 |
  | 1,000 | 1,301 | 810 | 415 |
  | 3,000 | 3,534 | 2,652 | 415 |
  | 10,000 | 11,007 | 9,328 | 415 |

  The window rule never needed more than 691 episodes in 2,560 runs, the
  theory's bound, and its delay did not depend on when the flip happened.
  The all-history rule's delay was above the minimum predicted for its
  own receiver in every run (at least 1.18 times it). Neither rule stopped
  in 512 runs without a flip. For comparison, the 28
  receivers of E2 that relearned by PPO after such a flip needed a median
  of 855,000 steps to get back to the baseline of 0.5 (461,000 to 1.5
  million; known to the nearest 66,000). The window rule's median is about
  1,500 steps. The episodes fed to the rules come from networks that no
  longer learn, so they are independent draws, as the proof assumes; the
  comparison with PPO is what the gridworld adds.

Which results have a gridworld test: P1 (E1), P2 (E3), P4 (one sender of
E1), P5, T6 (E3b) and P7. Not tested in the gridworld: P3, C5′ and P8, for
the reasons in the table.

## Where things are

Every command that was run, with its job number, is in
`experiments/commsjax/COMMANDS.md`.

Paths are relative to `agents/`. Launchers are Slurm scripts in
`experiments/commsjax/`. Outputs go to `experiments/commsjax/results/`, which
git ignores: they exist only on klone under
`/gscratch/amath/slszeto/emergent-communication/`. The README section named
in the last column lists the job numbers and the commands.

| Purpose | Script | Launcher | README section |
|---|---|---|---|
| The game | `commsjax/toy_env.py`, tests in `commsjax/test_toy_env.py` | `test.sbatch` | top |
| Training (all experiments) | `commsjax/ppo.py` | `train.sbatch`, `sweep.sbatch` | "Training results" |
| Summary over seeds | `commsjax/aggregate.py` | none (runs in seconds) | "Training results" |
| E2: every sender with every receiver | `commsjax/crossplay.py` | `crossplay.sbatch` | "Cross-play and convention flips" |
| E2: recovery after a flip | `commsjax/flip.py`, `commsjax/diagnose.py` | `flip.sbatch`, `diagnose.sbatch` | "Cross-play and convention flips" |
| E1: value of the signal and loss | `commsjax/voi.py`, `commsjax/timing.py` | `voi.sbatch` | "VoI and L for the sweep's senders", "VoI and L during training" |
| E3: gain against the bonus | `commsjax/bias.py` | none | "Sender bonus" |
| E3: phases of the cycle | `commsjax/cycle.py` | none | "VoI through the cycle" |
| E3b: does an honest receiver follow a scripted liar? | `commsjax/lierate.py` | `lierate.sbatch` | "Receivers from honest pairs pick the pad the bit names" |
| E3b: a lying sender against the stop-listening rule | `commsjax/match.py`, checks in `commsjax/test_match.py` | `match.sbatch` | "A receiver's stop-listening rule holds a lying sender to the threshold" |
| Flip detection in the gridworld (theory result P7) | `commsjax/credibility_grid.py --flip` | `credibility_grid.sbatch` | "Detecting a flip: a window rule against relearning by PPO" |
| Pictures of the game | `commsjax/lua_screenshot.py` | `lua_screenshot.sbatch` | images in `commsjax/figures/lua/` |
| Theory checks | `commsjax/credibility.py`, `commsjax/credibility_grid.py` | `credibility.sbatch`, `credibility_grid.sbatch` | `docs/theory.md`, "Reproducing the checks" |

The 128 pairs of the baseline training are in `results/sweep-43299285/`.
Rerunning that sweep takes 5.4 GPU-hours.

## References

The same list, with notes on which were checked, is in
`agents/docs/theory.md` under "References".

* Crawford and Sobel (1982). Strategic information transmission. The theory
  of costless messages (E4).
* Kamenica and Gentzkow (2011). Bayesian persuasion. The sender's best
  committed strategy (E7).
* Best and Quigley (2024). Persuasion for the long run. Commitment replaced
  by repeated play (E3b).
* Noukhovitch et al. (2021). Emergent communication under competition. The
  circular-bias form of a sender's incentive to lie (E4).
* Lowe et al. (2019). On the pitfalls of measuring emergent communication.
  Why information measures don't show whether a receiver listens (E1).
* Jaques et al. (2019). Social influence as intrinsic motivation for
  multi-agent deep reinforcement learning. arXiv:1810.08647. Gridworld
  agents with an LSTM and a communication channel (E3b, "Memory").
* Ndousse et al. (2021). Emergent social learning via multi-agent
  reinforcement learning. arXiv:2010.00581. PPO with an LSTM in gridworlds
  (E3b, "Memory").
