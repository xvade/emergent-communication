# Experiment plan: Learned Credibility Without Commitment

Written 2026-11-24. This plans the seven experiments that test the proposal's
claims, using the JAX toy in `agents/commsjax/`. Costs are estimates from the
measured training speed (about 150,000 env steps/s on one L40S, 8 seeds per
job). None of this work has started. Bracketed numbers such as [4] refer to
the reference list in the project proposal.

## What we have

* The JAX one-bit toy, checked against the Lua `toy_binary` game on five probes.
* IPPO training with shared or separate networks, random or fixed roles, and a
  no-communication baseline (`--no-comm`).
* 128 trained sender/receiver pairs (job 43299285) and 32 baseline seeds. Only
  the final parameters were saved, not checkpoints during training. They are
  in `agents/experiments/commsjax/results/sweep-43299285/` on klone under
  `/gscratch/amath/slszeto/emergent-communication/`. Git ignores that folder,
  so teammates need read access to it or a 5.4 GPU-hour rerun of
  `sweep.sbatch`.
* Measured so far: Δ is 0.48–0.50 in every setup with fully aligned interests.

## Definitions used throughout

* **J**: the receiver's mean return per episode.
* **p**: the probability that the apple exists (`exists_prob`).
* **J₀**: J for a receiver trained without the channel. Its best value is
  max(p, 1 − p): 0.50 at p = 0.5 and 0.70 at p = 0.3.
* **A sender's signal**: how often it takes COMMUNICATE per step in each
  apple state. (An earlier draft used the bit on the receiver's last step.
  In E2 that left 80 of 156 senders without a label. My guess at the cause,
  untested: a memoryless receiver can act on the first bit it sees, move,
  and never need the bit again.)
* **Δ = J(a given sender and receiver) − J₀**: the reliance gain. Usually the
  pair was trained together; E2 also reports it for pairs from different
  seeds.
* **VoI = J(best receiver against that sender, frozen) − J₀**: what the
  sender's messages are worth to a receiver that knows the sender's strategy.
* **L = VoI − Δ ≥ 0**: the loss from misreading the sender.

All experiments use separate networks with fixed roles unless stated. The
sender and receiver get different rewards once interests diverge, so a shared
network no longer makes sense, and this setup also learned fastest.

## Decisions needed before starting

1. **Is the JAX toy the source of truth?** If results must also hold in the Lua
   game, every environment change below has to be made twice, and the
   trajectory-replay check should come first. The plan assumes JAX only.
2. **How the sender's bias enters.** The plan assumes a bonus `b` to the sender
   whenever the receiver picks the upper pad. The alternative is the
   circular-bias form from Noukhovitch et al. [4].
3. **Whose return Δ uses once interests diverge.** The plan assumes the
   receiver's return only, as in the proposal.
4. **The apple probability for Phases 2 and 3.** The plan assumes p = 0.3, not
   the toy's 0.5. At p = 0.5 three experiments can't show their effect:
   * A sender who always signals "upper" leaves a trusting receiver at 0.5,
     which equals J₀. Misalignment can push Δ to 0 but never below it (E3),
     and the online estimate can reach zero but not cross it (E5).
   * The best committed scheme is full honesty below `b` = 1 and no
     information above it, the same as without commitment (E7).

   At p = 0.3, J₀ is 0.7, a fooled receiver drops to 0.3 (Δ = −0.4), and for
   `b` > 1 the best committed sender mixes: it always signals "upper" when
   the apple exists and with probability 3/7 when it doesn't. These are my
   hand calculations and E7 step 1 checks them. Δ is at most 0.3 in this
   setting. `exists_prob` is already an environment option, and `--no-comm`
   baselines need rerunning at p = 0.3 (about 0.5 GPU-hours).

## Phase 1: analyses on the pairs we already have

### E1. Split Δ into VoI and L

* **Question:** when Δ is low, is the sender uninformative (low VoI) or is the
  receiver misreading it (high L)?
* **Method:**
  1. Add `--freeze-sender PARAMS` to `ppo.py`: load a trained network, use it
     without updates for the player in the apple room, and train a fresh
     receiver for the pad room. For a shared-network run the same network is
     loaded as the frozen sender; the receiver is always a new network.
  2. Run it for:
     * the 32 separate/fixed senders. These pairs all ended at 1.000, so L
       should be about 0. They are the control.
     * the two shared-network seeds that collapsed late
       (`shared-random-comm-s0` index 4, `shared-fixed-comm-s100` index 0).
       These should show high VoI and high L.
     * the two separate/random seeds stuck at 0.74
       (`separate-random-comm-s100` index 4, `-s300` index 2), once per room
       assignment. If one assignment has VoI near 0.5 and the other near 0,
       that confirms the 0.75 explanation.
  3. Compute VoI a second way, without training: play each sender with
     every trained receiver of the matching convention (`crossplay.py`) and
     take the best score. Both values are lower bounds on VoI. E2 already
     did this for the two collapsed seeds: their senders score 0.996 and
     1.000 with matching receivers, so VoI is about 0.5 and L about 0.5.
  4. Add `--save-checkpoints N` and retrain 16 pairs, saving 10 checkpoints
     each. Repeat steps 2–3 at every checkpoint.
* **Output:** a figure of VoI, L and Δ against training steps, and a table for
  the four failed seeds.
* **Supports the claim if:** some checkpoints have VoI near 0.5 while Δ is
  still near 0, i.e. the sender is informative before the receiver has learned
  to read it.
* **Cost:** about 3 GPU-hours. About 2 days of work.

### E2. Show that Δ can be negative (done 2026-11-24)

**Result:** opposite-convention pairings score 0.062 on average, so Δ = −0.438.
After a flip, receivers that recovered took 1.4e6–3.3e6 steps against
0.8e6–1.2e6 for a new receiver, and 2 of 8 stayed at 0.875. Details are in
`agents/commsjax/README.md`. The flip runs started from mismatched trained
pairs with fresh optimizer state, not from a swap partway through one run.
Open follow-ups: why 2 of 8 receivers stall at 0.875, and a converged
no-communication receiver as a control for retraining speed. The method as
planned:


* **Question:** does a receiver that misreads the sender do worse than one that
  ignores it?
* **Method:**
  1. Add `commsjax/crossplay.py`: evaluate every sender from the sweep with
     every receiver. No training.
  2. Group the pairs by whether the two seeds learned the same convention.
  3. Second version: retrain with the sender's convention flipped halfway
     (swap the sender's parameters for a sender of the opposite convention) and
     record how many steps the receiver needs to recover.
* **Output:** a matrix of J for all sender/receiver pairs, and a recovery curve.
* **Supports the claim if:** pairs with opposite conventions score well below
  0.5, which makes Δ negative.
* **Cost:** under 1 GPU-hour for the matrix, about 1 GPU-hour for the flip.
  About 1 day of work.

## Phase 2: diverging interests

### E3. Misalignment dial

* **Question:** at what bias does the receiver stop relying on the sender?
* **Method:**
  1. Add `--sender-bias b`: the sender's reward gains `b` when the receiver
     enters the upper pad. The receiver's reward is unchanged.
  2. Sweep `b` over 0, 0.25, 0.5, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0 with 16
     seeds each at 2e7 steps, at p = 0.3.
  3. For each `b`, report Δ, VoI and L as in E1, plus how often the sender
     sets the bit in each apple state.
* **Prediction:** in this two-state game the sender earns 1 for a truthful
  message and `b` for a successful lie, so truth-telling should hold below
  `b` = 1 and reliance should collapse above it. This is my calculation, not a
  result. At equilibrium Δ falls to 0, not below. Negative Δ should appear
  during training, while the receiver still trusts a sender that has started
  to lie, so record Δ over training and not only at the end.
* **Output:** Δ, VoI and L against `b`, and Δ over training for `b` > 1.
* **Cost:** about 6 GPU-hours of training plus about 1.5 for the VoI runs on
  160 senders. About 2 days of work.

### E4. Partial credibility

* **Question:** under moderate bias, do senders send coarser but still useful
  messages, as cheap-talk theory [1] predicts?
* **Method:**
  1. Replicate the circular-bias game from Noukhovitch et al. [4] as a
     standalone JAX game with no grid. This checks our training against a
     published result.
  2. Extend the toy to `K` apple types and `K` pads with a message of
     `log2(K)` bits or more, and a bias that favours the neighbouring pad.
  3. Sweep the bias and measure the mutual information between apple type and
     message, alongside Δ.
* **Output:** information transmitted against bias, compared with the
  published curve.
* **Cost:** about 10 GPU-hours. About 1 week of work, mostly the environment.
* **Can be skipped** if the paper's scope stays with the two-state game.

## Phase 3: credibility as a learned quantity

### E5. Estimate credibility online

* **Question:** does the receiver's running estimate of Δ change before its
  behaviour does?
* **Method:**
  1. Add a round-based game, `commsjax/rounds_env.py`: one sender and one
     receiver play 50 rounds of the toy at p = 0.3, with a reward after each
     round. The receiver's reward reveals the apple state after every round.
  2. The senders are frozen networks from E3, drawn per match from a pool
     that covers several values of `b` and both conventions. The receiver
     doesn't see which sender it has. In some matches the sender is swapped
     for another from the pool partway through. Co-training the sender is a
     later variant.
  3. Add `commsjax/credibility.py`, which keeps two running estimates per
     match:
     * **Δ̂**, the estimate the proposal calls credibility: the receiver's
       own success rate so far in the match, minus J₀. Its confidence comes
       from a Beta posterior over that success rate. It needs no knowledge
       of what the bit means, and it describes the receiver's current
       policy.
     * **VoÎ**: from a table of counts of the bit in the receiver's second
       observation of the round against the revealed state (the first
       observation always has bit 0, because the bit resets with the round),
       the success rate of the best response to that table, minus J₀. The
       difference VoÎ − Δ̂ estimates L online.
  4. Train a recurrent receiver (GRU) on the round-based game without these
     estimates as inputs. Compare the round where Δ̂ crosses zero with the
     round where the receiver stops following the bit.
* **Output:** Δ̂, VoÎ and reliance against round number around a sender swap.
* **Supports the claim if:** after a swap to a deceptive sender, Δ̂ goes
  negative at or before the round where the receiver's reliance changes,
  across swap times and sender types.
* **Cost:** about 15 GPU-hours. About 2 weeks of work: a new environment, a
  recurrent policy, and the estimators.

### E6. Compare receivers

* **Question:** does a receiver given the credibility estimate do better?
* **Receivers:**
  1. PPO without communication (rerun at p = 0.3).
  2. PPO with communication, recurrent, from E5.
  3. Bayesian receiver, `commsjax/bayes_receiver.py`: keeps the same count
     table as VoÎ and best-responds to it each round. No training. It differs
     from receiver 4 in that it acts on the table directly, while receiver 4
     learns what to do with a summary of its own outcomes.
  4. PPO with Δ̂ and its confidence as two extra inputs, in two forms:
     * feed-forward. It has no memory, so any gain over a feed-forward PPO
       receiver comes from the estimate.
     * recurrent. A GRU can compute the estimate itself, so the question here
       is whether the input speeds up learning, not whether it raises the
       final return.
* **Method:** evaluate all receivers against the same senders: a fixed honest
  sender, fixed biased senders from E3, and senders swapped mid-match.
* **Output:** a table of J per receiver and sender type, with 16+ seeds, and
  learning curves for the two forms of receiver 4 against receiver 2.
* **Cost:** about 15 GPU-hours. About 1 week after E5.

### E7. What commitment would have bought

* **Question:** how far is the learned, uncommitted sender from the best
  committed one?
* **Method:**
  1. For the E3 game at p = 0.3, compute the sender's optimal committed
     signalling scheme from Bayesian persuasion [5]. It is a small linear
     program, and it checks the hand calculation in decision 4.
  2. Compare the learned sender's scheme and both players' returns with it at
     each `b`.
  3. Add the signalling-gradient method of Lin et al. [3] as a learned
     baseline, if time allows.
* **Expected:** under commitment the receiver's return stays at J₀ for
  `b` > 1, so the gain from commitment goes to the sender. The figure should
  show both players' returns.
* **Output:** returns under commitment and without it, against `b`.
* **Cost:** under 1 GPU-hour without step 3. About 3 days of work.

## Order and dependencies

| Order | Experiment | Needs | New code |
|---|---|---|---|
| 1 | E2 cross-play | sweep parameters | `crossplay.py` |
| 2 | E1 VoI and L | sweep parameters | `--freeze-sender`, `--save-checkpoints` |
| 3 | E3 misalignment | E1 tooling | `--sender-bias` |
| 4 | E7 commitment | E3 | a linear program |
| 5 | E5 online credibility | E3 | `rounds_env.py`, GRU policy, `credibility.py` |
| 6 | E6 receiver comparison | E5 | `bayes_receiver.py` |
| – | E4 partial credibility | E3; independent of E5–E7 | new game |

E2 comes first because it needs no training and tells us at once whether Δ
goes negative. E1 to E3 and E7 together are about 12 GPU-hours and two weeks,
and they give the paper its first three figures. E5 and E6 carry the
proposal's main claim and are the largest build.

## Risks

* **The two-state game may be too sharp.** If reliance switches off abruptly at
  `b` = 1, E5 has little to predict. E4's multi-state game is the fallback.
* **p = 0.3 is untested.** The baseline policy "always go to the lower pad"
  is easy to learn, and escaping it to use the bit may be harder than at
  p = 0.5. Check that aligned pairs (`b` = 0) still learn before the E3 sweep.
* **Final-parameter snapshots can land in a collapse.** Three of 128 seeds
  stayed below 0.6 for 10 or more updates. Use last-10-update means and saved
  checkpoints, not a single final evaluation.
* **PPO senders may not reach the predicted equilibrium.** Independent learners
  can stall in babbling. Report learned behaviour next to the prediction and
  don't assume they match.
* **Memory.** 8 seeds per job fit on a 48 GB L40S and 16 do not. A recurrent
  policy and 50-round matches will change this, so measure before sweeping.
* **Lua parity.** The JAX port uses a different action order from
  `toy_binary.py`, and the new round-based game would have no Lua counterpart.
