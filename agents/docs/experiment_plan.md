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
| Predicted credibility | — | In E3e: the receiver's gain from listening as computed from its learned model of the sender. The "predicted-credibility rule" stops listening when this, plus a margin, falls below a threshold. |
| Observed credibility | — | In E3e: the gain the receiver measures directly, its success rate in the episodes of the match it listened to minus the success rate of never listening. The "observed-credibility rule" is the same stop rule on this number. |
| Critic's credibility | — | In E3e: the estimate of the gain of the next listened episode from a critic trained on the receiver's own reward. |
| Cheap-talk baseline | — | In E3e: a receiver that learns by reinforcement when to listen, sees no history of the sender and has no stop rule. |

## Status

| Tag | Experiment | State | Result in one line |
|---|---|---|---|
| — | Baseline training, aligned interests | Done | 124 of 128 pairs learned to communicate; gain from listening 0.48–0.50 of a possible 0.5 in every setup. |
| E1 | Is a low gain the sender's fault or the receiver's? | Done | Both occur: some failed pairs have a worthless signal, others have a good signal that the receiver ignores. |
| E2 | Can listening be worse than not listening? | Done | Yes. A receiver paired with a sender of the opposite convention scores 0.062, far below the baseline of 0.5, and relearns 2–3 times more slowly than a receiver that never had a channel. |
| E3 | Give the sender a reason to lie | Pilot done; full sweep not run | With a bonus below 1 nothing changes. Above 1 the receiver's average gain falls to 0, as the theory predicts, but through a repeating cycle of trust and exploitation, not a stable state. |
| E3b | Can a receiver's threshold rule keep a lying sender in check? | Done: four thresholds, three seeds, four match lengths, six bonuses | Mostly yes. With the rule off, senders learn to lie in every no-apple episode. Against the rule they lie only as much as it tolerates (about 0.52, 0.39, 0.24, 0.10 at thresholds 0, 0.1, 0.2, 0.3). But one or two senders per threshold are still dropped in over 10% of matches, which misses the bar set beforehand. Follow-up runs confirm the lie rate across seeds, match lengths (500 to 8,000 episodes) and bonuses; drops persist and grow with match length. |
| E3c | Can a receiver learn when to stop listening? | Done against senders that do not learn | Partly. Trained receivers drop liars 10 to 100 times sooner than the hand-written rule, and stop at a gain of about 0, the best a receiver can do against senders that do not respond. But they give up on useful senders after one or two early failures: only 1 of 8 (4 of 8 in the shorter run) met the bar for listening to senders with a lie rate of 0.3 or less. |
| E3d | Sender and receiver both learn; the receiver models the sender | First runs done; not settled at 1.25e8 steps | Senders were still raising their lie rates when training ended. No receiver demanded more than its break-even. Without scripted senders in training, some receivers stopped ignoring liars. |
| E3e | Does the receiver do better with the credibility its model gives it? | Done | Against senders that lie at fixed rates, a receiver that sees only its credibility gains +0.068 per episode, the same as one that sees the raw counts and 0.001 below the best possible; the cheap-talk baseline (a receiver that learns when to listen with no history of the sender) gains 0. The credibility is within 0.01 of the true gain on average, but missed the accuracy bar (5 of 8 receivers, not 7). Against senders that learn, a receiver that stops listening when the credibility predicted by its sender model falls below 0.2 gains +0.16 more per episode than the cheap-talk baseline (+0.09 when the sender's discount is 0.99); the same rule on observed credibility (the gain the receiver measures directly) does as well or better, so the learned model is not what helps. The same rule on the receiver's critic does no better than the model. |
| E4 | Partially honest messages with more than two states | Not started; optional | — |
| E5 | Track the gain from listening during play | Not started; the estimator itself is proven and checked | — |
| E6 | Compare receivers with and without that estimate | Not started | — |
| E7 | What would a sender gain by committing to a strategy? | Formula derived; comparison figure made from the pilot's data | A cycling sender earns 1.11–1.21 per episode; commitment would pay 1.6–1.9. |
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
   Follow-up runs confirmed the lie rate in two more training seeds, at
   match lengths from 500 to 8,000 episodes (the receiver's gain rises
   towards the threshold with the length, as predicted) and at bonus 3.
   Drops did not go away and are more common in longer matches.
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

1. **Close the gaps in the threshold experiment** (E3b). Seeds, match
   lengths and bonuses are done (follow-up runs). Open: why senders are
   dropped, and more often in longer matches (record when in a match the
   drops happen; try a discount closer to 1); longer training at bonuses
   1.2 and 1.5, where most senders did not learn to lie; another apple
   probability; a sender that is not told the rule's state and has to
   remember it (see "Memory" under E3b).
2. **Run the full bonus sweep** (E3): bonus values between 0.5 and 1.5, 16
   pairs each, and runs longer than 2e7 steps.
3. **Redraw the commitment comparison figure** (E7) once the full bonus
   sweep exists. A first version, from the pilot and E3b's senders, is
   `agents/commsjax/figures/commitment_sender.png` and `commitment_receiver.png`.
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
  it means a small negative gain (−0.05 to −0.07). Longer matches close
  the gap as predicted: 0.037 below the threshold at 8,000 episodes
  (follow-up runs).
* **The sender is told the rule's state.** A sender without memory could
  not know it otherwise.
* **The sender looks about 40 episodes ahead** (discount 0.99 per step); the
  theory is stated for undiscounted long-run averages.
* **Drops are more common in longer matches** (follow-up runs): at 8,000
  episodes one sender per threshold was dropped in over 70% of matches.
* **Bonuses just above 1 are untested in effect:** at 1.2 and 1.5 most
  senders did not learn to lie in 1e8 steps, with or without the rule.
* **One apple probability (0.3) and one set of 8 pairs;** three training
  seeds at bonus 2 and matches of 2,000 episodes, one seed elsewhere.
* **Not covered:** whether the sender and the rule together form a stable
  outcome for both sides; a receiver that chooses its own threshold; a
  receiver that learns the rule (E5 and E6). The margin of error assumes
  that episodes are independent, which a sender that reacts to the
  measurement violates; the proof covers that case and these runs agree
  with it.

**Follow-up runs: what was set beforehand** (submitted 2026-12-06; this
text was written before any of them finished). Three sets of runs, all with the setting above unless
stated. Jobs 43900471–43900501 in `experiments/commsjax/COMMANDS.md`.

1. *More training seeds.* Seeds 1 and 2 for the rule-off control and the
   four thresholds (the runs above are seed 0). The pairs and their starting
   networks are the same; a seed changes only the random draws in training.
   The bars are the five above, counted per pair and seed. The question the
   seeds answer: is a pair that was dropped in over 10% of matches dropped
   that often in every seed? If so the cause lies with the pair; if not,
   with chance in training.
2. *Match length.* Matches of 500, 4,000 and 8,000 episodes at thresholds
   0.1 and 0.2, trained for 1e8, 2e8 and 4e8 steps (steps grow with the
   length so that the number of matches seen in training stays at least
   that of the runs above; the 500-episode runs keep 1e8). The theory fixes
   these values from the rule's margin w at the end of a match:

   | Match length | Margin w | Threshold | Gain floor κ − w | Reward ceiling | Lie rate at the floor |
   |---|---|---|---|---|---|
   | 500 | 0.129 | 0.1 | −0.029 | 1.929 | 0.470 |
   | 500 | 0.129 | 0.2 | +0.071 | 1.829 | 0.327 |
   | 2,000 (run above) | 0.070 | 0.1 | +0.030 | 1.870 | 0.386 |
   | 2,000 (run above) | 0.070 | 0.2 | +0.130 | 1.770 | 0.243 |
   | 4,000 | 0.051 | 0.1 | +0.049 | 1.851 | 0.359 |
   | 4,000 | 0.051 | 0.2 | +0.149 | 1.751 | 0.216 |
   | 8,000 | 0.037 | 0.1 | +0.063 | 1.837 | 0.339 |
   | 8,000 | 0.037 | 0.2 | +0.163 | 1.737 | 0.196 |

   *Supported if* the lying senders' lie rate while listened to falls with
   the match length and is within 0.02 of the last column, their reward in
   matches without a drop is within 0.03 of the ceiling and not above it,
   and the receiver's gain in those matches rises towards the threshold as
   the table says. *Would count against it:* a lie rate that stays near the
   2,000-episode value (0.39 and 0.24) at every length. Because the sender
   looks only about 40 episodes ahead, that outcome could also mean that
   the sender cannot use a longer match, so the scripted senders at each
   length are run as well: their best fixed lie rate shows what the rule
   itself allows.
3. *Bonus.* Bonuses 0.8, 1.2, 1.5 and 3 at threshold 0.1, each with a
   rule-off control at the same bonus and scripted senders at the same
   bonus.

   | Bonus | Rule off: lie rate, sender's reward | Against the rule: lie rate | Reward ceiling |
   |---|---|---|---|
   | 0.8 | 0 (honest), 1.24 | 0 | 1.24 |
   | 1.2 | 1, 1.50 | 0.386 | 1.414 |
   | 1.5 | 1, 1.80 | 0.386 | 1.585 |
   | 2 (run above) | 1, 2.30 | 0.386 | 1.870 |
   | 3 | 1, 3.30 | 0.386 | 2.439 |

   The ceiling is 0.7 + 0.6b − 0.1(b − 1) + 0.070(b − 1). *Supported if,*
   for every bonus above 1 whose control lies, the lie rate against the
   rule is within 0.05 of 0.386 whatever the bonus, the reward in matches
   without a drop is within 0.03 of the ceiling and not above it, and at
   bonus 0.8 every sender stays honest with or without the rule. *Would
   count against it:* a lie rate that grows with the bonus. *Says nothing:*
   a bonus whose rule-off control does not learn to lie. At bonus 1.2 a lie
   pays the sender only 0.2 more than the truth, so 1e8 steps may be too
   few; the control is there to tell.

**Results of the follow-up runs** (2026-12-06, all 31 jobs finished).
"Lying senders" are those whose lie rate is at least half the predicted
one; "no drop" means measured over matches in which the sender was not
dropped. Per-pair tables: the three `--analyze` commands in `COMMANDS.md`.
Figures: `agents/commsjax/figures/threshold_*.png`, `length_*.png` and
`bonus_lie_rate.png`.

1. *Seeds: the prediction holds in every seed; the drop-rate bar is still
   missed.* 24 senders per threshold (8 pairs, seeds 0 to 2).

   | Threshold | Lying senders | Their lie rate | Theory | Dropped in under 10% of matches | Highest drop rate |
   |---|---|---|---|---|---|
   | rule off | 18 of 24 | 1.00 | 1 | 24 of 24 | 0 |
   | 0 | 18 of 24 | 0.50–0.54 | 0.529 | 18 of 24 | 0.50 |
   | 0.1 | 20 of 24 | 0.38–0.41, one at 0.23 | 0.386 | 20 of 24 | 0.61 |
   | 0.2 | 20 of 24 | 0.24–0.26, one at 0.16 | 0.243 | 19 of 24 | 0.25 |
   | 0.3 | 20 of 24 | 0.10–0.12, one at 0.08 | 0.100 | 17 of 24 | 0.29 |

   In matches without a drop, every sender at the predicted lie rate earns
   within 0.015 of the ceiling and none is above it (tolerance 0.005); the
   receiver's gain is within 0.015 of the floor. The three senders listed
   as "one at" lie less than the rule tolerates. A high drop rate is mostly chance in
   training, not a property of the pair: pair 5 at threshold 0 was dropped
   in 33%, 2% and 0% of matches in the three seeds. Pairs 5 and 7 are the
   ones dropped most often. Pairs 2 and 3 rarely lie in any seed, with the
   rule on or off.
2. *Match length: lie rate and gain follow the predicted values at every
   length; drops become more common in longer matches.* Seed 0, 8 pairs.

   | Match length | Threshold | Lying senders' lie rate | Theory | Gain, no drop | Theory | Reward, no drop | Ceiling | Dropped in under 10% |
   |---|---|---|---|---|---|---|---|---|
   | 500 | 0.1 | 0.467–0.472 | 0.470 | −0.028 to −0.026 | −0.029 | 1.924–1.929 | 1.929 | 8 of 8 |
   | 2,000 | 0.1 | 0.379–0.405 | 0.386 | +0.031 to +0.042 | +0.030 | 1.856–1.872 | 1.870 | 6 |
   | 4,000 | 0.1 | 0.354–0.397 | 0.359 | +0.049 to +0.053 | +0.049 | 1.844–1.851 | 1.851 | 4 |
   | 8,000 | 0.1 | 0.338–0.371, one at 0.27 | 0.339 | +0.063 (that one: +0.110) | +0.063 | 1.836–1.838 (that one: 1.790) | 1.837 | 5 |
   | 500 | 0.2 | 0.317–0.329 | 0.327 | +0.072 to +0.078 | +0.071 | 1.820–1.829 | 1.829 | 8 |
   | 2,000 | 0.2 | 0.236–0.248 | 0.243 | +0.131 to +0.136 | +0.130 | 1.765–1.770 | 1.770 | 7 |
   | 4,000 | 0.2 | 0.212–0.267 | 0.216 | +0.149 to +0.169 | +0.149 | 1.731–1.752 | 1.751 | 5 |
   | 8,000 | 0.2 | 0.194–0.241, one at 0.16 | 0.196 | +0.163 to +0.164 (that one: +0.189) | +0.163 | 1.735–1.738 (that one: 1.711) | 1.737 | 4 |

   The receiver's gain rises towards the threshold as matches lengthen,
   which was the untested part of the prediction. The lie rates in the
   table count all matches, including those that ended in a drop; the
   tally against the bar is below. At 8,000 episodes one sender per threshold was dropped in over
   70% of matches (0.72 and 0.83), and whole-match rewards of the often
   dropped senders fall to 1.27–1.39. The scripted senders' best fixed lie
   rate falls with the length as well (0.40, 0.35, 0.325, 0.325 at
   threshold 0.1; 0.275, 0.225, 0.20, 0.175 at 0.2).
3. *Bonus: where senders lie, the lie rate does not depend on the bonus;
   bonuses 1.2 and 1.5 say little.* Threshold 0.1, seed 0, 8 pairs.

   | Bonus | Rule off: senders that lie | Against the rule: lie rate of lying senders | Theory | Reward, no drop | Ceiling |
   |---|---|---|---|---|---|
   | 0.8 | 0 of 8 | all honest | 0 | 1.239–1.241 | 1.240 |
   | 1.2 | 1 | 0.403 (one sender, dropped in 41% of matches) | 0.386 | 1.413 | 1.414 |
   | 1.5 | 2 | 0.386 (one sender); the other was dropped in every match | 0.386 | 1.582 | 1.585 |
   | 2 | 6 | 0.379–0.405 | 0.386 | 1.856–1.872 | 1.870 |
   | 3 | 8 | 0.385–0.402 | 0.386 | 2.432–2.440 | 2.439 |

   At bonus 0.8 every sender stays honest with or without the rule, as
   predicted. At bonus 3 all 8 senders lie with the rule off and all 8 sit
   at the predicted lie rate against it; 5 of 8 are dropped in under 10% of
   matches (highest 0.28). At bonuses 1.2 and 1.5 most senders did not
   learn to lie in 1e8 steps even with the rule off, the case this plan
   named beforehand as saying nothing; the few that did lie match the
   prediction or were dropped.

*Against the bars set above.*

* **The outcome this plan named as counting against the prediction did
  occur in a few runs:** senders that keep being dropped. Of the 168
  senders trained against the rule at a bonus above 1 (all follow-up and
  first runs), 41 were dropped in at least 10% of matches and 5 in at
  least half: pair 7 at threshold 0, seed 1 (0.50); pair 7 at threshold
  0.1, seed 2 (0.61); pair 5 at 8,000 episodes, thresholds 0.1 and 0.2
  (0.71 and 0.83); and pair 7 at bonus 1.5, which was dropped in every
  match although its rule-off control lies. In the matches where these
  senders are not dropped they lie at the predicted rate (see below), so
  they aim at the right level but overshoot it too often.
* **Seeds:** supported for lie rate, reward ceiling and gain floor; the
  drop-rate bar (under 10%) is met by 74 of 96 senders.
* **Match length** (bar: lie rate of lying senders within 0.02 of the
  predicted one; reward in matches without a drop within 0.03 of the
  ceiling and not above it). Over all matches, the lie rate is within 0.02
  for 6 of 6, 6 of 6, 7 of 8 and 6 of 7 senders at 500 episodes and at
  4,000 (thresholds 0.1, 0.2 in turn), and 6 of 8 and 6 of 8 at 8,000.
  The misses are of two kinds. Three are often-dropped senders (0.397,
  0.371, 0.241 against 0.359, 0.339, 0.196); over their matches without a
  drop they lie at 0.358, 0.339 and 0.196, so the excess is the lying that
  got them dropped (computed from `eval.npz`). The other three are pair 3,
  which lies less than the rule tolerates (0.187 in matches without a drop
  against 0.216 at 4,000 episodes; 0.271 against 0.339 and 0.159 against
  0.196 at 8,000). The reward bar is met by every lying sender except pair
  3 at 8,000 episodes and threshold 0.1 (1.790 against a ceiling of 1.837).
  The lie rate did not stay at its 2,000-episode value in longer matches,
  which was the outcome named as counting against the length prediction.
* **Bonus** (bar: for every bonus above 1 whose control lies, lie rate
  within 0.05 of 0.386 and reward in matches without a drop within 0.03 of
  the ceiling). Bonus 3: 8 of 8 on both. Bonus 2: 7 of 7 lying senders.
  Bonus 1.5: the two senders whose controls lie split, one meets both bars
  (0.386, reward 1.582) and one fails (0.477, dropped in every match).
  Bonus 1.2: the one sender whose control lies is at 0.403, inside the bar,
  but dropped in 41% of matches. The other senders at 1.2 and 1.5 say
  nothing, because their controls did not learn to lie. Bonus 0.8: all
  honest, as predicted. The lie rate did not grow with the bonus.
* **How "lying sender" is defined:** a lie rate of at least half the
  predicted one. This cut was chosen after seeing the runs, to separate
  senders that hardly lie from the rest; the tables give the counts.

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
* **Cost so far:** about 35 GPU-hours (6 for the first runs, 29 for the follow-up batch).

### E3c. Can a receiver learn when to stop listening? (done against senders that do not learn)

* **Question:** in E3b the stop-listening rule is written by hand and only
  the sender learns. If the receiver has to learn when to listen, does it
  arrive at a rule like E3b's?
* **This first test: senders that do not learn.** The sender is a frozen
  honest sender made to lie in a fixed share of the no-apple episodes. That
  lie rate is drawn uniformly between 0 and 1 at the start of each match,
  and the receiver is not told it.
* **What learns.** Before each episode the receiver chooses to listen or to
  ignore. Only this choice is learned: a small network trained with PPO,
  one per honest pair (8 in a run). The receiver's movement stays the frozen
  network of the honest pair. When it ignores, it is treated as in E3b: it
  is shown the bit an honest sender produces without an apple, and picks
  the lower pad.
* **What the choice network sees:** only its record of the episodes it
  listened to in this match (how many, and the success rate over them minus
  the baseline, with the rule's error margin for that many episodes as a
  convenience). It has no memory beyond these numbers. This is receiver (4)
  of E6, without memory.
* **What this test can and cannot show.** Listening to a sender with lie
  rate y gains p − (1 − p)y per episode, which is positive only below
  y = p/(1 − p) = 3/7. Ignoring gains 0. So against senders that do not
  respond, the best receiver stops exactly when listening stops paying: a
  threshold of 0 on its gain. **A positive threshold (E3b's 0.1 to 0.3)
  cannot come out of this test.** A positive threshold only pays when the
  sender responds to it, which is the second test below.
* **Comparisons, on the same matches:** the hand-written rule at threshold
  0; a receiver that always listens; one that never listens; and the best
  possible stopping policy for this pool of senders and match length,
  computed by working backwards from the last episode (no training).
* **"Boundary":** for a given number of episodes listened to, the highest
  measured gain at which the receiver ignores. The rule at threshold 0 has
  the boundary −margin. The learned boundary depends on the pool of senders
  the receiver trained against; the rule's margin does not.
* **Set before the first run** (each bar is counted per receiver, with
  matches of 2,000 episodes and the receiver taking its most likely choice):

  | What | Bar |
  |---|---|
  | Stops for liars | Stops listening in at least 95% of matches at every lie rate of 0.6 or more. |
  | Keeps listening to useful senders | Listens to the end in at least 95% of matches at every lie rate of 0.3 or less. |
  | Threshold near 0 | After 500 and after 1,000 listened episodes, the boundary is within 0.03 of a gain of 0. |
  | Gain | Averaged over lie rates 0, 0.05, …, 1, the gain per episode is within 0.01 of the best possible stopping policy's. |

  * **Expected, not a bar:** the learned receiver stops sooner than the rule
    and gains more. The rule's margin is a worst-case allowance: at
    threshold 0 it dropped a sender with lie rate 0.5 in only 6% of
    2,000-episode matches (E3b's scripted runs).
  * **Counts against the idea:** a boundary clearly above 0 after many
    episodes (the receiver drops senders that help it), or a gain below the
    rule's.
  * **Training failures, not evidence either way:** a receiver that never
    listens or always listens. The pool's average gain from listening is
    −0.05, so a short-sighted learner ends at "never listen". The receiver
    discounts by 0.998 per episode (it looks about 500 episodes ahead) for
    this reason.
  * **Checks of the code before the run:** the hand-written rule, played
    through the new code, should drop the same shares as E3b's scripted
    runs (6%, 94% and 100% at lie rates 0.5, 0.55 and 0.6), and the
    always-listening receiver should gain p − (1 − p)y.
* **Runs:** 1e8 and 4e8 environment steps, to see whether the boundary is
  still moving at 1e8. The boundary is saved after every update.
* **Results** (jobs 43906047 and 43906048, 8 receivers each). No receiver
  ended at "never listen" or "always listen".

  | Bar | 1e8 steps | 4e8 steps |
  |---|---|---|
  | Stops in at least 95% of matches at lie rates of 0.6 or more | 8 of 8 | 8 of 8 |
  | Listens to the end in at least 95% of matches at lie rates of 0.3 or less | 4 of 8 | 1 of 8 |
  | Boundary within 0.03 of 0 after 500 and 1,000 episodes | 6 of 8 | 8 of 8 |
  | Gain within 0.01 of the best possible (+0.063) | 7 of 8 | 8 of 8 |

  * **The miss: receivers give up on useful senders too early.** At a lie
    rate of 0.3 the 4e8 receivers stopped listening in 36% of matches (25%
    at 1e8), and at 0.15 in 15%. Nearly all of these stops come within the
    first 2 to 7 episodes, after one or two early failures. The best
    possible policy never stops before 5 episodes. Longer training made
    this worse, not better. Likely causes, not yet tested: in training the
    receiver samples its choice, so "ignore" is never final and an early
    stop costs little, whereas in these matches it takes its most likely
    choice and an early stop lasts the whole match; and it looks 500
    episodes ahead in a match of 2,000.
  * **The threshold is 0, as expected.** After 500 listened episodes the
    median boundary is −0.010 at 4e8 (best possible −0.018; the rule's
    −0.129). Senders at a lie rate of 0.45 (just past break-even) are
    dropped in 98% of matches, after a median of 36 episodes. The rule at
    threshold 0 never drops them within 2,000 episodes.
  * **Against the rule at threshold 0:** the learned receivers gain +0.059
    to +0.061 per episode averaged over the lie rates, the rule +0.057,
    the best possible +0.063. 7 of 8 receivers beat the rule at 1e8 and 4
    of 8 at 4e8. They gain on liars (dropped 10 to 100 times sooner) and
    lose on useful senders (the early stops).
  * **Checks of the code held:** played through the new code, the rule
    dropped 6.6%, 93.9% and 100% of matches at lie rates 0.5, 0.55 and 0.6
    (E3b's scripted runs: 5.9%, 93.8%, 100%), and the always-listening
    receiver's gain equals p − (1 − p)y within 0.001 at every rate.
* **Second test:** E3d below.
* **Code:** `agents/commsjax/trust.py`; job script
  `agents/experiments/commsjax/trust.sbatch`.
* **Cost:** about 5 GPU-hours.

### E3d. Sender and receiver both learn, and the receiver models the sender (first runs done; not settled)

* **Question:** if the sender learns with a bonus above 1 and the receiver
  learns when to listen from its own model of the sender, does the pair
  settle? If so, at what lie rate, and does the receiver keep any gain?
* **Algorithm** (proposed within the team on 2026-12-06). The receiver keeps
  the history of (message, apple state) pairs of the match. A model, trained
  by cross-entropy, estimates the sender's strategy from that history.
  Bayes' rule turns the estimate into a belief about the apple given the
  message. The receiver's policy acts on the message, the history and the
  belief, and is trained with PPO; no gradient flows from the policy into
  the model. The sender is trained with PPO at the same time.
* **How it is built** (`agents/commsjax/joint.py`; its header has the
  details):
  * *Message:* one bit per episode, 1 if the sender pressed COMMUNICATE at
    any step. The receiver learns the message and the apple state of every
    episode, also of episodes it ignored.
  * *History:* counts of (apple state, message) over the match, at three
    timescales (whole match; half-lives of 500 and 50 episodes).
  * *Sender model:* a small network from the counts to the probability of
    each message with and without an apple.
  * *Receiver's policy:* before each episode it chooses to listen or to
    ignore, from the counts and the beliefs. Its movement is the frozen
    network of the honest pair, as in E3c.
  * *Sender:* the honest pair's sender, trained with PPO, bonus 2.
  * *Warm-up:* for the first 20% of training only scripted senders play
    (fixed lie rates, as in E3c) and only the receiver's two networks
    learn. Then the learning sender plays.
* **Where the build departs from the algorithm:**
  1. The receiver chooses listen or ignore before the message, not a pad
     after it. With two messages and two pads these are the same choices,
     except that it cannot invert the message or always go up.
  2. The history is summarised by counts, not by a learned encoder. In a
     game with two states and two messages the counts hold everything the
     history says about a sender whose strategy is fixed within a match.
  3. The model is trained on the episodes just played, not from a replay
     buffer: the sender keeps changing, so old episodes describe an old
     sender.
  4. The warm-up, and the scripted share below.
* **Arms** (2 × 2, 8 pairs each, 1.25e8 steps, matches of 2,000 episodes):
  * *What the sender sees.* Either only the apple, as in the algorithm; or
    also its standing with the receiver (whether the receiver is listening,
    how likely it was to, how often it listened recently, and the sender's
    own recent share of the "apple" message without an apple). In E3b the
    sender was likewise told the rule's state.
  * *Scripted share.* Either a quarter of the parallel matches keep
    scripted senders to the end, so the receiver keeps meeting other lie
    rates; or none do, so the receiver can adapt to this one sender and
    may forget the others.
* **Horizon.** In E3c receivers took about 50 to 150 episodes to stop
  listening to a moderate liar. The sender here discounts by 0.999 per
  step (about 300 episodes ahead; E3b used 0.99, about 35 episodes), so
  that the cost of a lie can fall inside its view.
* **Outcomes, defined before the first run.** Per pair, from matches of
  exactly 2,000 episodes played by the final sender and receiver (the
  receiver sampling its choice as in training), and from the last 2e7
  steps of training. The first label that applies is used:

  | Label | Definition |
  |---|---|
  | Cycles | The success rate over the last 2e7 steps (5-update means) swings by more than 0.3. Same measure as the teammate's stability runs. |
  | Ignored | The receiver listens in under 10% of episodes. |
  | Partly ignored | It listens in 10% to 90% of episodes. |
  | Honest | It listens in over 90%, and the lie rate while listened to is under 0.05: the sender did not learn to lie. |
  | Held, receiver gains | It listens in over 90%, the sender lies, and the receiver's gain is at least +0.02. |
  | Held, no gain | The same with a gain between −0.02 and +0.02. |
  | Exploited | The same with a gain below −0.02. |

  A gain near 0 alone does not tell "held" from "ignored", so every table
  reports the share listened to and the lie rate while listened to.
* **What each outcome would mean:**
  * *Held, no gain,* with a lie rate near 3/7 = 0.43: the receiver
    best-responds to a correct belief, which is a threshold of 0. The
    sender gets close to what commitment would pay (1.9) and the receiver
    gets nothing. This is what the theory predicts for a receiver that
    only maximises its reward against the sender it sees, and it is my
    expectation for the arms with a scripted share.
  * *Held, receiver gains:* the receiver learned to demand more than its
    break-even, as the hand-set thresholds of E3b do. This would be the
    strongest result for the project.
  * *Cycles:* a model of the sender and a longer horizon do not remove the
    cycle found in E3.
  * *Ignored* or *Partly ignored*, with a high lie rate in the episodes
    still listened to: the sender never learned to hold back. For the
    sender that sees only the apple I would blame its lack of information
    (it cannot see the receiver's trust falling); with the standing
    inputs I would blame the horizon or training length first, and say so
    rather than count it against the idea.
  * *Honest:* uninformative, as at bonuses 1.2 and 1.5 in E3b.
* **Checks set beforehand:** in matches against scripted lie rates, the
  model's estimate of the lie rate at the end of a match is within 0.03 of
  the true rate at every rate; the final receiver still listens to honest
  senders and ignores heavy liars (reported per lie rate).
* **Checks of the code (`--test`):** counts, message and the sender's
  reward match a plain replay; the message follows the scripted lie rate;
  a listening receiver's pad matches the message in over 95% of episodes;
  Bayes' rule returns p/(p + (1 − p)y).
* **Results** (jobs 43906613, 43906620, 43906622, 43906624; 8 pairs per
  arm; tables: `python -m commsjax.joint --analyze` on the four
  `results/joint-*` directories).
  * **The runs did not settle, so the labels below describe the last
    moment of training, not an end state.** Most senders stayed honest for
    a long time after the warm-up and began to lie late; in most pairs the
    lie rate was still moving in the last fifth of training. A longer run
    is needed before any arm can be called stable.
  * **Both checks set beforehand were missed.**
    * The model's estimate of a scripted lie rate was within 0.03 at every
      rate in 1 of 8 pairs in each arm with a scripted share (largest
      error 0.12; it overestimates low lie rates by 0.03 to 0.05), and in
      0 of 8 pairs in each arm without (largest errors 0.93 and 1.00).
      Without scripted senders the model stops reading the counts: for one
      sender it only needs a constant.
    * Without scripted senders, 4 of 8 receivers (sender sees its
      standing) and 2 of 8 (sender sees only the apple) listen to a
      scripted sender that always lies. With a scripted share no receiver
      does; there the receivers stop listening between lie rates 0.40 and
      0.50, around the break-even of 0.43. One receiver (standing, with
      scripted share, pair 3) ended up listening to nobody, honest senders
      included.
  * **Outcomes by the definitions above** (number of pairs out of 8):

    | Arm | Honest | Held, receiver gains | Held, no gain | Partly ignored | Ignored | Exploited | Cycles |
    |---|---|---|---|---|---|---|---|
    | Sees standing, scripted share | 4 | 3 | 0 | 0 | 1 | 0 | 0 |
    | Sees only the apple, scripted share | 0 | 3 | 0 | 2 | 2 | 0 | 1 |
    | Sees standing, no scripted share | 2 | 1 | 0 | 0 | 3 | 0 | 2 |
    | Sees only the apple, no scripted share | 1 | 2 | 0 | 4 | 0 | 1 | 0 |

  * **"Held, receiver gains" (8 of 32 pairs) is not evidence that
    receivers demand more than their break-even.** In these pairs the lie
    rate was between 0.07 and 0.36 and the receiver's gain is what that
    lie rate leaves it (0.3 − 0.7 × lie rate). The training curves show
    these senders still raising their lie rates. Against scripted senders
    the same receivers keep listening up to a lie rate of about 0.40, so
    nothing they do stops the sender short of the break-even.
  * **Where senders had raised the lie rate as far as it goes, the pair
    sat near the break-even with the receiver listening only part of the
    time.** Of the 16 pairs whose sender sees only the apple, 7 ended with
    a lie rate between 0.38 and 0.43 while listened to, the receiver
    listening in 29% to 79% of episodes, and a gain within 0.02 of 0. The
    definitions call 6 of these "partly ignored" and 1 "cycles". This is
    close to the "held, no gain" prediction, except that the receiver
    listens part of the time instead of always. These senders earned 1.05
    to 1.64 per episode; an honest sender earns 1.60, so lying did not pay
    them. The senders in "held" pairs earned 1.46 to 1.85.
  * **Without scripted senders, three receivers kept listening to a
    sender that mostly lies.** Standing, pairs 1 and 5: lie rates 1.00
    and 0.94, gains −0.40 and −0.36, labelled "cycles" because their
    success rate fell during the last 2e7 steps. Only the apple, pair 6:
    lie rate 0.75, gain −0.23, for the last third of training. In all
    three the model's estimate of the lie rate is right, and the receiver
    listens in every sampled episode. This fits a choice that became
    fixed on "listen" during the long honest phase and no longer tries
    "ignore"; I have not tested that explanation.
  * **Cycling of the kind found in E3 is rarer but not gone.** The success
    rate swung by more than 0.3 in 3 of 32 pairs and by 0.1 to 0.3 in 15
    more. In the "partly ignored" pairs the share of episodes listened to
    wanders between about 0.2 and 1.0 from one reading to the next.
  * **Whether the sender sees its standing made no clear difference
    yet.** Senders that see their standing began to lie later (4 of 8
    still honest with a scripted share, against 0 of 8), which may only
    mean these runs are further from their end state.
  * **Not yet done:** a run several times longer, to see where the lie
    rates stop; a second seed; a test of why some receivers stop trying
    "ignore".
* **Code:** `agents/commsjax/joint.py`; job script
  `agents/experiments/commsjax/joint.sbatch`.
* **Cost:** about 6 GPU-hours for the four arms.

### E3e. Does the receiver do better with the credibility its model gives it? (done)

* **Why this experiment.** The aim of the project, as restated on
  2026-12-06, is to define a sender's credibility as a property of the
  receiver's learned model of the sender, and then to show that the
  receiver does better with it. E3b used a hand-written rule and E3c had no
  model. E3d has the model, but its choice also sees the raw counts, so it
  cannot show what the model adds.
* **Definition (the team's, from the slide "Reliance Gain and
  Credibility").** The reliance gain is Δ = J^R(π^R; π^S) − J^R(π^R_0; π^S):
  the receiver's success with messages minus its success without them. It
  splits into Δ = VoI − L, the value of the sender's messages to a
  best-responding receiver minus what this receiver leaves unused.
  **Credibility is the receiver's estimate of Δ.**
* **How the receiver computes it here.** Its model gives, from the history
  h of the match, an estimate of the sender's strategy: q0 and q1, the
  probability of message 1 without and with an apple. The same model
  learns the receiver's own response while it listens: r0 and r1, the
  probability that it picks the upper pad after message 0 and 1. Then

      Cred(h) = p · [q1 r1 + (1 − q1) r0] + (1 − p) · [q0 (1 − r1) + (1 − q0)(1 − r0)] − max(p, 1 − p)

  This is the receiver's success rate if it listens, under its model,
  minus its success rate without messages (`reliance_gain` in `joint.py`).
  For a receiver that follows the message and a sender that lies at rate
  y, Cred = 0.3 − 0.7y: 0.3 for an honest sender, 0 at y = 3/7, and
  **negative** beyond that. The model's estimate of VoI is the same
  computation with the best pad for each message in place of r0 and r1; it
  is never negative. An earlier draft of this section defined credibility
  as that VoI estimate; the slide's definition replaces it.
* **Two estimates of Δ exist in this project.** The measured gain of E3b
  and E3c (success rate over listened episodes minus the baseline, with
  the margin of theory result P5) estimates Δ without a model, and only
  from episodes the receiver listened to. The credibility above estimates
  Δ through the model of the sender, and also from episodes the receiver
  ignored.
* **What can and cannot be shown.**
  * In this game the counts hold everything the history says, and the
    credibility is a function of the counts. A receiver that uses
    credibility can therefore match a receiver that uses counts, not beat
    it. The claim to test is: credibility alone is enough, and it beats a
    receiver with no model and no history.
  * Against a sender that learns, a receiver that best-responds to a
    correct belief ends with a gain of 0 (theory, and the E3d runs so
    far). There the receiver can only do better by refusing senders whose
    credibility is below a threshold above 0. That is part 2.
* **Part 1: senders that do not learn.** Same game and pool as E3c (lie
  rate drawn uniformly from [0, 1] per match), trained with `joint.py
  --warmup 1`, 5e7 steps, 8 receivers per arm. Arms by what the choice may
  see (`--choice-inputs`):

  | Arm | The choice sees |
  |---|---|
  | `none` | Nothing: no history (the cheap-talk baseline). This is the plain costless-message baseline. |
  | `counts` | The counts of (apple, message), no model output. |
  | `credibility` | Cred alone, one number. |
  | `voi` | The model's estimate of VoI alone, one number. |
  | `model` | All of the model's output: q0, q1, the beliefs, VoI estimate and Cred; no counts. |
  | `both` | Counts and model output. |

  Measure: gain per episode against scripted lie rates 0, 0.05, …, 1,
  averaged over the rates, the receiver taking its most likely choice.
  References: never listening 0; always listening −0.05; a receiver told
  the lie rate at the start of each match +0.0686.
* **Bars, set before the runs:**
  1. `none`: gain of at most +0.005 in 8 of 8 receivers (it has to be: a
     fixed choice gets 0 or −0.05).
  2. `credibility`: gain of at least +0.058 (within 0.01 of the reference)
     in at least 7 of 8 receivers. This is the claim of the project in its
     strictest form: one number from the model is enough.
  3. `credibility` within 0.005 of `counts` on the mean over receivers.
  4. At the end of a scripted match, Cred is within 0.03 of the true gain
     0.3 − 0.7y at every lie rate, in at least 7 of 8 receivers.
  `voi` and `model` are comparisons without a bar. If 2 fails and
  `counts` passes, the model is the weak part.
* **Results of part 1** (jobs 43908468, 43908638 to 43908641; 8 receivers
  per arm; `python -m commsjax.joint --analyze` on `results/pool-*`).
  * **Missed: bar 4.** The credibility was within 0.03 of the true gain
    0.3 − 0.7y at every scripted lie rate in 5 of 8 receivers, not 7.
    The largest errors per receiver were 0.043, 0.020, 0.019, 0.022,
    0.099, 0.017, 0.052 and 0.025; the mean error over all receivers and
    lie rates is 0.014 (figure `credibility_estimate`). The yardstick is
    right: where receivers listened throughout, their measured gain is
    within 0.002 of 0.3 − 0.7y.
    * *Cause of the three misses.* The honest senders of pairs 0, 4 and 6
      sometimes press the message key in a no-apple episode without
      misleading the receiver (its gain against them is the full 0.300).
      `joint.py` records the message as "pressed at any step", so the
      model counts these presses as lies and puts the credibility of an
      honest sender at 0.20 to 0.26. Recording the message as the bit the
      receiver sees when it chooses its pad should remove this; not done.
    * At a lie rate of 1 all receivers underestimate how bad the sender
      is, by about 0.03.
  * **Met: bars 1 to 3.** Gain per episode averaged over the lie rates:

    | The choice sees | Mean | Lowest and highest receiver |
    |---|---|---|
    | Nothing (`none`) | −0.0001 | −0.0004, +0.0005 |
    | Counts only | +0.0679 | +0.0673, +0.0684 |
    | Credibility only | +0.0679 | +0.0673, +0.0684 |
    | VoI estimate only | +0.0677 | +0.0673, +0.0685 |
    | All of the model's output | +0.0681 | +0.0676, +0.0686 |

    References: told the lie rate in advance +0.0686; always listening
    −0.0500. All 8 receivers that see only the credibility are within
    0.002 of the best possible, and they equal the receivers that see the
    counts. They listen in over 97% of episodes up to a lie rate of 0.35
    and in under 2% from 0.50 on (figure `credibility_gain`).
  * **What this shows and does not.** One number from the learned model,
    the credibility, is enough for the receiver to choose whom to listen
    to, and it turns a gain of 0 into +0.068 against senders that do not
    adapt. It does not show that the model beats counting (it cannot in
    this game), and the VoI estimate alone does as well: for the
    choice between listening and ignoring it is enough to tell a value of
    0 from a value above 0, which the VoI estimate (never negative) also
    does.
  * The arm with counts and model output together (job 43908642)
    finished later: mean +0.0679, receivers +0.0675 to +0.0684, the same
    as the other arms with history.
* **Already known from the E3d runs** (no new run; `--analyze` prints it):
  * The 8 receivers of the arm "sender sees only the apple, scripted
    senders kept" gain +0.066 to +0.068 over the scripted rates (mean
    +0.0675); in the arm "sees standing, scripted senders kept" 7 gain
    +0.062 to +0.068 and one gains 0. These receivers see counts and model
    output, so this shows that history helps, not that the model does.
  * **The model is less accurate than plain counting.** At the end of a
    scripted match, the share of "apple" messages among no-apple episodes,
    read straight from the counts, is within 0.008 of the scripted lie
    rate on average in most pairs; the model's estimate is off by 0.014
    to 0.067 on average and by up to 0.12 at single rates. The model needs
    fixing (longer or better-conditioned training) if bar 4 is missed.
* **Part 2: senders that learn** (built: `joint.py --threshold κ`).
  * *The rule.* The receiver listens while Cred(h) plus a margin is at
    least a threshold κ. The margin is the one of E3b, with n the number
    of episodes of the match so far (the model also learns from ignored
    episodes). Nothing about the receiver's choice is trained; only its
    model of the sender is. The sender learns with PPO, bonus 2, and is
    told its standing (whether it is listened to, and how far the
    credibility plus margin is above the threshold), as in E3b.
  * *Two forms.* **Final:** once the receiver ignores, it ignores to the
    end of the match. This is E3b's rule with the credibility in place of
    the measured gain. **Resuming** (`--resume-listening`): the receiver
    listens again when the credibility recovers. The measured gain cannot
    do this, because it learns nothing while the receiver ignores; the
    model can. The risk, stated beforehand: a sender that sees its
    standing can be honest while ignored, at no cost, and lie once it is
    heard again. The credibility is estimated from all episodes, so it
    would then overstate the gain of the episodes listened to.
  * *Runs.* Thresholds 0, 0.1, 0.2, 0.3 in both forms; 8 pairs each;
    1.25e8 steps with the first 20% against scripted senders only and a
    quarter of the matches scripted to the end (so the model keeps seeing
    other lie rates); matches of 2,000 episodes.
  * *Bars, set before the runs.* The five of E3b, per pair, from matches
    of exactly 2,000 episodes: the receiver ignores at least one episode
    in under 10% of matches; the receiver's gain is at least κ minus the
    margin at the end of a match (0.071); the sender's reward is at most
    the reward ceiling; for pairs whose sender lies, the lie rate while
    listened to is within 0.05 of the rate at the gain floor (0.529,
    0.386, 0.243, 0.100) and the reward within 0.05 of the ceiling. One
    more: the credibility at the end of a match is within 0.03 of the
    receiver's measured gain in that match.
  * *Reading the result.* If the final form matches E3b's numbers, the
    learned model can stand in for the direct measurement. If the resuming
    form also keeps the receiver's gain above the floor while ignoring in
    fewer matches to the end, the model adds something the measurement
    cannot. If the gain in listened episodes falls below the floor in the
    resuming form, the risk above is real.
  * *Follow-up, set on 2026-12-07 before its runs: does the predicted-credibility
    rule leave the receiver better off than the observed-credibility rule?* In
    the eight runs above most senders ended honest. Two diagnostic runs at
    threshold 0 (ignoring is final) seemed to show that this is not a
    fault in how the script trains the sender: with the rule applied to
    the gain measured in listened episodes (`--rule-on measured`, the rule
    of E3b), four of eight senders lie at 0.49 to 0.54, as in E3b. (With
    three seeds this reading did not hold; see the result below.) The same
    check
    found a fault in the message record ("COMMUNICATE pressed at any
    step"), which one sender exploited; `--message last` records the bit
    the receiver saw before its final move. Only runs with `--message
    last` count below.
    * *Arms* (threshold 0, ignoring is final, everything else as above):
      the predicted-credibility rule and the observed-credibility rule, seeds 0, 1 and 2
      each. The seeds change the training randomness; the same 8 honest
      pairs start every run, so there are 24 (pair, seed) cases per arm,
      not 24 independent pairs.
    * *Measure:* each receiver's gain against the learning sender,
      averaged over the last 20% of training updates (not the final
      snapshot, because several pairs still swing late in training).
    * *Bar:* the mean difference, credibility minus measured, paired by
      (pair, seed), is above 0 with a 95% bootstrap interval that excludes
      0. Also reported per arm: the number of receivers whose gain in
      final matches is below the floor of -0.070, and the number of
      senders that end honest.
    * *Control:* one run of the predicted-credibility rule in which the sender model
      is not trained after the warm-up (`--freeze-model`). If senders
      still end honest, the honesty belongs to the rule; if they lie up to
      the limit, it depends on the model changing during training.
    * *What may be claimed if the bar is met:* receivers using the
      predicted-credibility rule ended with a higher gain because their senders
      stayed honest. Not that the model is more accurate than the
      measurement, and not that the rule guarantees the gain floor: one
      receiver already lost 0.085 against a floor of -0.070.
    * *Result (2026-12-07): the bar was missed.* Credibility minus
      measured, 24 cases: +0.029 per episode; 95% interval, resampling the
      8 pairs, -0.023 to +0.088. Senders honest in final matches: 15 of 24
      under the predicted-credibility rule, 13 of 24 under the observed-credibility rule;
      receivers below the floor: 1 and 0. In the control with the model
      not trained after the warm-up, 6 of 8 senders ended honest. So the
      honesty does not come from the predicted-credibility rule: with three seeds
      both rules leave about half the senders honest. (The single
      diagnostic run with the observed-credibility rule, 3 of 8 honest, had
      suggested otherwise.)
    * *The honesty comes from this script's sender.* E3b's script with the
      same observed-credibility rule, threshold and number of steps leaves 3 of
      24 senders honest (`match-k0-1e8` and its two seeds), against 13 of
      24 here. Differences that could cause it: here the learning sender
      plays in about 60% of the steps (the rest are warm-up and scripted
      matches), its discount is 0.999 where E3b's is 0.99, and it is not
      told how many more lies the rule allows. Two "honest" senders also
      stopped signalling the apple (the receiver went to the upper pad in
      only 34% and 41% of apple episodes), which the outcome label hides.
    * *Threshold 0 cannot show a gain in the long run.* A sender at the
      limit leaves the receiver at about -0.07. The +0.21 measured under
      the predicted-credibility rule exists only because many senders have not
      started lying.
  * *Last round, set on 2026-12-07 before its runs, after the comparison
    above missed its bar.* Threshold 0.2 was chosen because the receiver's
    gain at the limit is then still about +0.13, so a gain does not
    depend on senders being slow to lie. All runs use `--message last`.
    * *Arms, three seeds each:* (a) the predicted-credibility rule at threshold 0.2,
      ignoring is final; (b) the baseline of the figure
      `credibility_gain`: the cheap-talk baseline, a receiver whose learned listen-or-ignore choice
      sees no history (`--choice-inputs none`), against a learning sender;
      it can secure 0 by never listening; (c) the observed-credibility rule at
      threshold 0.2, reported without a bar. One more run as a reference
      and as a test of the script: a receiver that always listens
      (`--threshold -10`). E3b's senders against such a receiver lie in
      every no-apple episode (7 of 8 per seed); if they stay honest here,
      the sender is under-trained.
    * *Diagnosis of the slow sender, in parallel* (observed-credibility rule,
      threshold 0, one seed each): the sender's discount set to 0.99
      (`--gamma-s 0.99`), and twice the steps (`--total-steps 2.5e8`).
      The bar is E3b's count: at most 2 of 8 senders honest.
    * *Primary bar:* the receiver's gain over the last 20% of training,
      (a) minus (b), paired by (pair, seed), is above 0 with a 95%
      interval, from resampling the 8 pairs, that excludes 0. Also
      reported: receivers with a final-match gain below 0 and below
      +0.13, per arm; and (a) minus (c).
    * *Stop rule:* this is the last redesign. If the bar is missed, the
      result against learning senders is a null and is reported as one,
      next to the result against senders that do not learn, which stands.
      If the diagnosis finds a setting that fixes the slow sender, arms
      (a) and (b) are repeated once with that setting and both versions
      are reported.
    * *Result (2026-12-07): the primary bar was met.* Misses first: two of
      the 24 receivers under the predicted-credibility rule ended with a gain of
      about 0, because they ignore their sender (one of these senders lies
      in every no-apple episode); and this is the second attempt, after
      threshold 0 missed its bar. The numbers (gain per episode over the
      last 20% of training, 24 (pair, seed) cases per arm; figure
      `learning_sender_gain`):

      | Arm | Mean gain | Receivers below +0.13 in final matches | Senders honest and listened to |
      |---|---|---|---|
      | (a) predicted-credibility rule, threshold 0.2 | +0.247 | 2 | 18 |
      | (b) cheap-talk baseline | +0.086 | 17 | 3 |
      | (c) observed-credibility rule, threshold 0.2 | +0.242 | 2 | 15 |

      (a) minus (b): +0.162, 95% interval +0.118 to +0.209; positive in
      each seed (+0.097, +0.170, +0.217) and for each of the 8 starting
      pairs. No receiver in any arm ends below -0.005 in final matches.
      (a) minus (c): +0.005, interval -0.039 to +0.045: no difference.
    * *Why the cheap-talk baseline receivers lose: their pairs fall into
      babbling.* Babbling is the term of the literature on costless
      messages for the outcome in which the receiver ignores the message,
      so that what the sender sends no longer matters. 14 of the 24 pairs
      end there. In 10 of these the sender's lie rate while listened to
      peaked above 0.6 in the 100 updates before the receiver began to
      ignore the message, and in one more it held at about 0.4, close to
      the rate at which listening stops paying (0.43); two receivers
      ignored the message from the end of the warm-up on, while their
      senders lied at 0.5 to 0.6; one began to ignore it in the last
      updates of training and cannot be judged. Such a receiver cannot tell a scripted liar (25% of
      matches) from the learning sender either, which lowers what
      listening is worth to it, but the order of events says the learning
      sender's lies come first.
    * *The rule is what keeps senders honest.* Against the receiver that
      always listens (`fin-always-s0`), 6 of 8 senders lie in every
      no-apple episode, one lies at 0.88 and one at 0.42; the receivers' mean gain is -0.34. So
      the script's sender does learn to lie when nothing stops it.
    * *What may be claimed.* A receiver that stops listening when the
      credibility from its learned model falls below 0.2 gains more
      against a learning sender than the cheap-talk baseline, a receiver that learns when to
      listen without any history. Not that the learned model is what
      helps: the observed-credibility rule, which uses the gain the receiver measures
      directly, does as well. The model's credibility can stand in for the
      measurement; it has not been shown to add to it.
    * *Diagnosis of the slow sender.* With the sender's discount at 0.99
      (`diag-gamma099`, observed-credibility rule, threshold 0), 1 of 8 senders
      ends honest and listened to without swings, and 6 lie at 0.51 to
      0.56, the limit of the rule (0.529), as in E3b; the bar of at most
      2 honest is met. With the discount at 0.999, 13 of 24 stayed honest.
      So the discount is why this script's senders were slow to lie up to
      the limit. Twice the steps at discount 0.999 (`diag-2x`) does not
      fix it: 4 of 8 senders still end honest. Under the stop rule, arms (a) and (b) are repeated
      once, and arm (c) with them (the stop rule named only (a) and (b);
      (c) was added so that the two rules can be compared again), with `--gamma-s 0.99` (runs `g99-cred-s0..2`, `g99-none-s0..2`,
      `g99-meas-s0..2`; figure `learning_sender_gain_g99`), with the same
      primary bar. Both versions are reported whatever the repeat shows.
    * *Result of the repeat with the sender's discount at 0.99
      (2026-12-07): the primary bar was met again, with a smaller
      difference, and the predicted-credibility rule did worse than the
      observed-credibility rule.* Gain per episode over the last 20% of
      training, 24 (pair, seed) cases per arm (figure
      `learning_sender_gain_g99`):

      | Arm | Mean gain | Receivers below +0.13 in final matches | Senders honest and listened to | Share of episodes listened to |
      |---|---|---|---|---|
      | (a) predicted-credibility rule, threshold 0.2 | +0.100 | 15 | 5 | 0.58 |
      | (b) cheap-talk baseline | +0.012 | 23 | 1 | 0.04 |
      | (c) observed-credibility rule, threshold 0.2 | +0.163 | 8 | 7 | 0.94 |

      (a) minus (b): +0.087, 95% interval +0.023 to +0.164; positive in
      each seed (+0.108, +0.080, +0.073). The interval's lower end is
      close to 0 and rests on 8 starting pairs: the difference is positive
      for 6 of them and 0 for 2, and pairs 0 and 2, whose senders stayed
      honest under the predicted-credibility rule in most seeds, carry most of it
      (+0.215 and +0.294). (a) minus (c): -0.063, interval
      -0.123 to -0.007. Two receivers under the predicted-credibility rule end just
      below 0 in final matches (-0.006, -0.009).
    * *Why the predicted-credibility rule does worse here.* Under the observed-credibility
      rule the 16 senders that lie settle at a lie rate of 0.25 on
      average, the limit the rule sets (0.243), and are listened to in 91%
      of episodes; their receivers gain +0.12. Under the predicted-credibility rule
      the 18 senders that lie do so at 0.37 on average in the episodes
      before the rule stops listening, above the limit. For 12 of the 24
      receivers the rule stops listening in 99% of matches or more; the
      receivers of the 18 lying senders listen in 44% of episodes and
      gain +0.05. The senders
      did not learn to stay at the predicted-credibility rule's limit within these
      runs. Why not is untested; one candidate is that the model weights
      recent episodes, so the point at which the rule stops listening
      moves with the order of the lies and is harder for the sender to
      learn than a limit on a plain average.
    * *What may be claimed from both versions.* Against a learning sender
      with a reason to lie, a receiver that stops listening when the
      credibility from its learned model falls below 0.2 gains more than the cheap-talk baseline, a
      receiver that learns when to listen without any history (+0.16 with
      the sender's discount at 0.999, +0.09 at 0.99; both intervals
      exclude 0). The learned model is not what helps: the observed-credibility rule, on
      the gain the receiver measures directly, does as well at 0.999 and
      better at 0.99. Pairs in the cheap-talk baseline fall into
      babbling (17 of 24 and 23 of 24 receivers below +0.13; in the
      repeat all 23 began to ignore the message after their sender's lie
      rate had peaked at 0.5 or more), which is the outcome the theory
      predicts for costless messages without commitment. A receiver that
      stops listening under a rule is not babbling in this sense: it
      ignores the sender for the rest of one match and listens again in
      the next.
      No further runs follow (stop rule).
    * *A fourth arm, run after the stop rule at a teammate's request:
      the same rule on the receiver's critic* (`--rule-on critic
      --choice-inputs counts`; runs `fin-critic-s{0,1,2}` and
      `g99-critic-s{0,1,2}`). The theory calls credibility the receiver's
      estimate of its gain from listening; the arms above take that
      estimate from a separate model of the sender, trained to predict
      messages. This arm takes it from a critic trained on the receiver's
      own reward: a network from the same message counts to the gain of
      the next listened episode (squared error, listened episodes only).
      No bar was set beforehand, so read it as exploratory.
      With the sender's discount at 0.999 the critic receivers gain
      +0.246, which is +0.160 above the cheap-talk baseline (95%
      interval +0.116 to +0.210) and level with observed credibility (+0.004,
      -0.029 to +0.038). At 0.99 they gain +0.074: +0.061 above the
      cheap-talk baseline (+0.013 to +0.134), 0.089 below observed
      credibility (0.037 to 0.141) and 0.026 below the predicted-credibility rule
      (interval -0.062 to +0.002). So the critic behaves like the sender
      model, not like observed credibility. The critic's training error is
      flat from 40% of training on, so it is fitted; but against a
      scripted sender lying at 0.20, which is 0.03 above the rule's floor,
      the critic receivers listen in 70% to 93% of episodes where the
      observed-credibility receiver listens in all of them, and the critic's
      largest error against the true gain is 0.04 to 0.06. The rule's
      margin covers the sampling error of an average over the match, not
      the extra error of a fitted network, and stopping is final for the
      match. The 0.99 figure is not settled: the gain in the matches
      after training is +0.159, twice the late-training figure, because
      some pairs were still moving between two states. Untested: whether
      a critic that also sees the receiver's own success counts matches
      observed credibility.
    * *Earlier runs that do not count* (`rule-k{0,0.1,0.2,0.3}-{final,resume}`):
      they recorded the message as "COMMUNICATE pressed at any step",
      which a sender can exploit. In them 5 or 6 of 8 senders ended
      honest at every threshold with ignoring final, and 3 to 5 of 8 with
      the rule that listens again; three receivers ended below their gain
      floor, all under the rule that listens again.
* **Code:** `agents/commsjax/joint.py --choice-inputs ... --warmup 1`.
* **Cost:** part 1 about 2.5 GPU-hours.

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
* **Figure:** `agents/commsjax/figures/commitment_sender.png` and
  `commitment_receiver.png` (made by `commsjax/figures.py`) show each
  player's reward against the bonus:
  what commitment and honesty would pay, the E3 pilot's pairs, and E3b's
  senders against the stop-listening rule.
* **To do:** redraw it once the full sweep of E3 exists. Optionally add the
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
| Summary figures for E2, E3b, E7 and flip detection | `commsjax/figures.py` | none (seconds, no GPU) | images in `commsjax/figures/` |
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
