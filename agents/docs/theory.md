# Theory notes: Learned Credibility Without Commitment

Statements and proof outlines for the paper's theory section. Each result
lists its status and the experiment that checks it. Written 2026-11-29.

## Summary

| # | Result | Proof | Checked by |
|---|---|---|---|
| P1 | Δ = VoI − L, and L is the receiver's best-response gap | Proven | E1 (README) |
| P2 | In the binary game the receiver's equilibrium Δ is a step in the bias b | Proven | E3 pilot: the time average of Δ matches, but pairs above b = 1 cycle and are not in the equilibrium |
| P3 | L is bounded by how wrongly the receiver models the sender | Proven; novelty unchecked | — |
| P4 | Mutual information bounds VoI and Δ but not their sign | Proven; novelty unchecked | E1's failing senders |
| P5 | An anytime-valid credibility estimate, and a rule with guarantees | Proven | T1, T2 |
| C5′ | P5 with an unknown baseline | Proven for the binary game | Not run |
| T6 | A credibility threshold holds the sender to its commitment payoff | Proven as a best reply | T4 |
| P7 | A sliding window detects a flip with a delay independent of its timing | Proven | T3 |
| P8 | A restarting no-regret receiver tracks a slowly drifting sender | Sketched; citations to verify | Not run |

Open: whether the pair in T6 is an equilibrium, T6 under discounting, and
C5′ for games where the state is not revealed.

## Setting and notation

**General game.** A state θ is drawn from a prior μ. The sender sees θ and
sends a message m according to its strategy σ. The receiver sees m and picks
an action a according to ρ. The receiver's payoff is u(a, θ), with range R
(largest minus smallest value). J(σ, ρ) is the receiver's expected payoff.

* Π is the class of receiver strategies under consideration. Π₀ ⊆ Π is the
  subset that ignores the message.
* J₀ = max over Π₀ of J(σ, ρ). It doesn't depend on σ.
* Δ(σ, ρ) = J(σ, ρ) − J₀ (reliance gain).
* VoI(σ) = max over ρ′ in Π of J(σ, ρ′) − J₀.
* L(σ, ρ) = VoI(σ) − Δ(σ, ρ).

**Binary game.** θ = 1 (apple) with probability p < ½. The receiver picks U
or D and earns 1 for the correct pad (U iff θ = 1), so J₀ = 1 − p. The sender
earns the same reward plus a bonus b ≥ 0 whenever the receiver picks U.
A recommendation scheme (x, y) recommends U with probability x when θ = 1 and
y when θ = 0. A receiver that follows it has Δ = p·x − (1 − p)·y.

**Repeated binary game.** The binary game is played every round. In each
round the receiver either relies (follows the recommendation) or ignores
(plays D). After n relied rounds:

* estimate: Δ̂ₙ = mean payoff of the relied rounds − J₀;
* radius: wₙ = √(log(π²n²/(3δ)) / (2n)).

Credibility is the pair (Δ̂ₙ, wₙ).

**Relation to the gridworld toy.** The binary game keeps the toy's information
structure (only the sender sees the apple) and drops movement, orientation and
the time limit. The toy's channel is one bit per step; a receiver with memory
could pool it over steps. The bonus b is the toy's `sender_bias` option (E3).

---

## P1. Decomposition

**Statement.** For any game and any ρ in Π:

1. L(σ, ρ) = max over ρ′ in Π of J(σ, ρ′) − J(σ, ρ) ≥ 0.
2. VoI(σ) ≥ 0.
3. J_min − J₀ ≤ Δ ≤ VoI ≤ J_full − J₀, where J_min and J_full are the
   expected payoffs of always taking the worst and the best action.
4. In any Nash equilibrium, L = 0 and Δ = VoI ≥ 0.

**Proof outline.** (1) J₀ cancels in VoI − Δ, and ρ is one of the candidates
in the max. (2) Π contains Π₀. (3) u(a, θ) lies between the worst and best
payoff in each state. (4) The receiver best-responds, so L = 0; then use (2).

**Conditions.** L ≥ 0 needs the actual receiver to be in Π. VoI ≥ 0 needs J₀
to be the optimum over Π₀, not an imperfectly trained baseline. The result
doesn't use the one-shot structure, so it holds for the full gridworld.

**In the toy.** Δ lies in [−0.5, 0.5] at p = 0.5 and in [−0.7, 0.3] at
p = 0.3. E2 measured −0.438 for opposite conventions at p = 0.5. In E3
(b > 1, p = 0.3) L arises in two ways within one run: the receiver follows a
signal with VoI = 0 (L = −Δ ≈ 0.2), and the receiver ignores a signal with
VoI = 0.27 (L ≈ 0.27).

## P2. Equilibrium benchmark

**Statement.** In the binary game with b ≠ 1:

1. b < 1, no commitment: an honest equilibrium exists with Δ = p.
2. b > 1, no commitment: every Nash equilibrium has Δ = 0.
3. b > 1, commitment: the sender's best scheme is (1, p/(1 − p)). The
   receiver gets Δ = 0. The sender gets 1 − p + 2pb, against 1 − p without
   commitment.
4. b < 1, commitment: full honesty is optimal, with Δ = p.

**Proof outline.**

* (1) For b < 1 the sender prefers U when θ = 1 and D when θ = 0, which are
  the receiver's correct actions.
* (2) Let r(m) be the probability of U after m. For b > 1 the sender's payoff
  rises strictly with r(m) in both states, so every message sent has the same
  r̄ = max r(m). The receiver's return is then r̄·p + (1 − r̄)(1 − p) ≤ J₀.
  P1(4) gives the reverse inequality.
* (3, 4) Restrict to recommendations (x, y). The sender maximizes
  (1 − p) + p(1 + b)x + (1 − p)(b − 1)y subject to obedience:
  p·x ≥ (1 − p)·y and (1 − p)(1 − y) ≥ p(1 − x). For b > 1 the solution is
  x = 1, y = p/(1 − p); for b < 1 it is x = 1, y = 0. Kamenica and Gentzkow's
  concavification gives the same answer.

**Consequences.** The receiver's equilibrium Δ is p below b = 1 and 0 above,
with or without commitment. Commitment is worth 2pb to the sender and nothing
to the receiver. Δ < 0 and L > 0 never occur in equilibrium, so they measure
learning that hasn't converged. An intermediate Δ in a one-shot equilibrium
needs a richer game (Crawford and Sobel); see T6 for the repeated game.

**Assumptions.** The sender's payoff is the shared reward plus b. Item 3
assumes an indifferent receiver follows the recommendation.

## P3. Misreading bound

**Statement.** Let states, messages and actions be finite, and let Π be all
receiver strategies. Suppose the receiver best-responds to a believed sender
σ̂ that gives positive probability to every message σ can send. Let q_m and
q̂_m be the posteriors over states after m under σ and σ̂. Then

    L ≤ 2R · E_m[TV(q_m, q̂_m)] ≤ R · √(2 · E_θ[KL(σ(·|θ) ‖ σ̂(·|θ))]),

and also L ≤ R. KL is in nats.

**Proof outline.**

1. L = E_m[g(m)], where g(m) is the payoff lost after m, measured under q_m.
2. Add and subtract the expected payoffs under q̂_m. The middle term is ≤ 0
   because the receiver's action is optimal under q̂_m. Each outer term is at
   most R·TV(q_m, q̂_m). So g(m) ≤ 2R·TV(q_m, q̂_m).
3. Pinsker's inequality, then Jensen's inequality for the square root.
4. Chain rule for KL on the joint law of (θ, m): both joints share the prior,
   so E_m[KL(q_m ‖ q̂_m)] ≤ E_θ[KL(σ(·|θ) ‖ σ̂(·|θ))].

**Tightness.** The constant 2 is attained when q̂_m sits just across the
decision threshold from q_m. For opposite conventions the KL form is infinite
and L ≤ R is the binding bound. The KL form is informative for small errors.

**Scope.** It covers receivers that act on a model of the sender (E6's
Bayesian receiver). For PPO it is an interpretation, not a guarantee. I
derived it and found no source; it needs a citation check.

**Corollaries not yet proven.** A learning rate of 1/√n when the receiver
estimates σ̂ from n labelled rounds; and a relearning time of about
log(1/ε)/KL for a Bayesian receiver with prior weight ε on the true
convention.

## P4. Information and value

**Statement.** In the binary game with p ≤ ½ and unrestricted receivers, let
h be binary entropy in bits and φ(I) = p − h⁻¹(h(p) − I), with h⁻¹ the
inverse of h on [0, ½].

1. VoI = p − Pe, where Pe is the Bayes error of guessing θ from m.
2. p − ½h(p) + ½·I(θ; m) ≤ VoI ≤ φ(I(θ; m)).
3. VoI > 0 implies I(θ; m) > 0. At p = ½, VoI ≥ I(θ; m)/2. At p < ½, the
   largest I(θ; m) with VoI = 0 is h(p) − 2p, attained by the commitment
   scheme of P2(3).
4. Δ ≤ φ(min{I(θ; m), I(m; a)}).
5. A pair with opposite conventions has I(θ; m) = I(m; a) = h(p) and
   Δ = −(1 − p).

**Proof outline.**

* (2) Pointwise, min(q, 1 − q) ≤ ½h(q) by concavity of h (Hellman–Raviv for
  two states). By Jensen, H(θ | m) ≤ h(Pe) (Fano for two states). Substitute
  H(θ | m) = h(p) − I(θ; m).
* (3) VoI = 0 iff every posterior is at most ½. Minimizing E[h(q_m)] over
  such posteriors with mean p puts weight 2p on ½ and the rest on 0.
* (4) The action is a guess of θ, so J ≤ 1 − Pe(θ from a) and Δ ≤ φ(I(θ; a)).
  Data processing on θ → m → a and monotonicity of φ finish it.

**Consequences.** Mutual information is unchanged by relabeling messages, and
Δ changes sign, so information measures can't detect misreading. At p = 0.3 a
sender can transmit 0.28 of 0.88 bits with no value to the receiver. At
p = 0.5 any information has value.

**Check.** One of E1's failing senders talks in 16% of steps with the apple
and 25% without. For a one-step reading, I(θ; m) ≈ 0.009 bits, the sandwich
gives 0.0045 ≤ VoI ≤ 0.056, the exact one-step VoI is 0.045, and E1 measured
0.032 (0.042 before the scores were recomputed on balanced starting states).

**Scope.** Items 1–3 need a binary state and 0–1 payoff. "Listening" here is
I(m; a), a correlation; Lowe et al. measure causal influence.

## P5. Anytime-valid credibility

**Statement.** Let the relied rounds give independent payoffs in [0, 1] with
mean J₀ + Δ, with J₀ known.

1. With probability at least 1 − δ, |Δ̂ₙ − Δ| ≤ wₙ for every n ≥ 1 at once.

For the rule "rely until Δ̂ₙ + wₙ < 0, then ignore forever", on that event:

2. If Δ ≥ 0, the receiver never stops.
3. If Δ < 0, it stops within N ≤ (16/Δ²)·log(8/Δ²) + (4/Δ²)·log(π²/(3δ)) + 1
   relied rounds.
4. Whenever Δ̂ₙ − wₙ > 0, the sender is helpful: Δ > 0.

**Proof outline.** (1) Hoeffding's inequality at level δₙ = 6δ/(π²n²) and a
union bound over n; the δₙ sum to δ. (2) Δ̂ₙ + wₙ ≥ Δ ≥ 0. (3)
Δ̂ₙ + wₙ ≤ Δ + 2wₙ, which is negative once wₙ < |Δ|/2; solve for n using
"x ≥ 2a·log a implies x ≥ a·log x". (4) Δ ≥ Δ̂ₙ − wₙ.

**Remarks.** The order log(1/δ)/Δ² is the standard lower bound for telling
two means apart (to cite). Howard et al. (2021) give a tighter radius.

**Check: T1** (job 43631069; p = 0.5; 10,000 runs × 20,000 rounds per Δ).

* The radius missed the true Δ in at most 0.01% of runs (guarantee: 5%).
* A radius valid at one fixed n, checked every round, missed in up to 17% of
  runs. A rule built on it dropped a neutral sender in 8.7% of runs.
* Harmful senders were always dropped before the exact bound:

| Δ | Median rounds to drop | Slowest run | Exact bound | Closed-form N |
|---|---|---|---|---|
| −0.4 | 34 | 94 | 183 | 497 |
| −0.2 | 168 | 541 | 889 | 2,539 |
| −0.1 | 827 | 2,424 | 4,172 | 12,371 |
| −0.05 | 3,916 | 12,018 | 19,124 | 58,353 |

**Check: T2** (job 43631077; trained gridworld pairs, 4,096 real episodes
per pairing). 32 same-convention pairings (mean J 0.996): none dropped, all
certified helpful after 21 episodes. 32 opposite-convention pairings (mean J
0.033): all dropped, median 21 episodes, slowest 741 against a bound of 2,718.
This is a sanity check, since episodes of fixed policies are independent.

## C5′. Unknown baseline

**Statement.** In the binary game, if the receiver doesn't know p, let p̂ₙ be
the fraction of relied rounds with θ = 1 and Ĵ₀ = max(p̂ₙ, 1 − p̂ₙ). Then
with probability at least 1 − δ, the estimate (mean payoff − Ĵ₀) is within
2·w′ₙ of Δ at every n, where w′ₙ is the radius at confidence δ/2. P5(2–4)
hold with wₙ replaced by 2·w′ₙ.

**Proof outline.** The action and the reward reveal θ. J₀ = max(p, 1 − p)
changes by at most as much as p. Apply P5(1) to the payoffs and to the
states, each at confidence δ/2.

**Scope.** No rounds are spent ignoring. In games where the state isn't
revealed, the receiver needs some ignored rounds; not done.

## T6. A credibility threshold replaces commitment

**Setting.** The repeated binary game with b > 1 and long-run average
payoffs. The receiver knows J₀, relies until Δ̂ₙ + wₙ < κ, and then plays D
forever. The sender may use any strategy, including one that depends on the
whole history and knows the rule. Let V(κ) = 1 − p + 2pb − (b − 1)κ.

**Statement.** For 0 ≤ κ ≤ p:

1. Every sender strategy earns at most V(κ), with probability 1.
2. The scheme (1, y*(κ)) with y*(κ) = (p − κ)/(1 − p) earns V(κ) with
   probability at least 1 − δ. An adaptive variant earns V(κ) − (b − 1)ε with
   probability 1, for any ε > 0.
3. On paths where the receiver never stops, sender's average +
   (b − 1)·Δ̂ₙ ≤ 1 − p + 2pb in the limit.

**Proof outline.**

* Let A₁, B₀ and A₀ be the fractions of the first n relied rounds with
  (apple, U), (no apple, D) and (no apple, U). Then Δ̂ₙ = A₁ + B₀ − (1 − p)
  and the sender's average is A₁ + B₀ + b(A₁ + A₀).
* The apple's frequency tends to p whatever the sender does. Eliminating A₀
  and B₀: sender's average = (1 − p) + 2b·A₁ − (b − 1)·Δ̂ₙ + o(1), and
  A₁ ≤ p + o(1). This is (3).
* (1) If the receiver never stops, Δ̂ₙ ≥ κ − wₙ → κ. If it stops, the sender
  earns 1 − p < V(κ) from then on.
* (2) The scheme has Δ = κ, so by P5 the receiver never stops with
  probability at least 1 − δ, and x = 1 gives A₁ → p.
* Adaptive variant: be honest when Δ̂ₙ < κ, otherwise play the scheme with
  Δ = κ + ε. One round moves the estimate by at most 1/n < wₙ and honest
  rounds pay 1, so it is never dropped. Every round's conditional mean payoff
  is at least J₀ + κ + ε, so by the Azuma–Hoeffding inequality the estimate
  eventually stays above κ and honest rounds are finitely many.

**Consequences.**

* At κ = 0 the sender obtains its commitment payoff 1 − p + 2pb without
  commitment (compare Best and Quigley).
* The receiver's Δ equals κ against an optimal sender. So any Δ in [0, p] is
  supported in the repeated game, though P2 allows only 0 or p in one shot.
* The sender's long-run payoff depends only on the final estimate, not on
  when it deviates. Building trust and then exploiting it buys nothing in the
  long run under this rule. The receiver can still suffer a long bad stretch
  (P7).
* A receiver free to choose κ would pick κ = p.

**Not established.** That the pair is an equilibrium; that dropping a sender
with Δ between 0 and κ is a credible threat; discounted payoffs.

**Check: T4** (job 43631070; p = 0.3, b = 2, so V(κ) = 1.9 − κ).

Best fixed y on a grid:

| κ | Rounds T | Best y | y*(κ) | Sender's payoff | V(κ) | Receiver's Δ |
|---|---|---|---|---|---|---|
| 0 | 2,000 | 0.500 | 0.429 | 1.940 | 1.900 | −0.049 |
| 0 | 20,000 | 0.450 | 0.429 | 1.914 | 1.900 | −0.015 |
| 0 | 200,000 | 0.429 | 0.429 | 1.900 | 1.900 | 0.000 |
| 0.1 | 2,000 | 0.350 | 0.286 | 1.843 | 1.800 | +0.055 |
| 0.1 | 200,000 | 0.286 | 0.286 | 1.800 | 1.800 | +0.100 |
| 0.2 | 2,000 | 0.225 | 0.143 | 1.743 | 1.700 | +0.141 |
| 0.2 | 200,000 | 0.150 | 0.143 | 1.705 | 1.700 | +0.195 |

* The best y converges to y*(κ) and the payoff to V(κ) as T grows.
* Over a finite horizon the sender earns more than V(κ), because the rule
  tolerates estimates down to κ − w_T. Payoffs stay below
  V(κ) + (b − 1)·w_T (1.970 at T = 2,000). That benchmark is approximate: a
  bound up to a term of order b/√T, sketched but not written out.
* The adaptive sender was never dropped in 9,000 runs, and its payoff matched
  V(κ) − (b − 1)ε to within 0.001.
* A sender that learns y by trial and error (5 seeds, T = 20,000) reached
  0.444, 0.303 and 0.165 for κ = 0, 0.1 and 0.2 when its exploration noise
  shrank: just above y*, as the finite horizon predicts. With noise kept at
  0.3 it stayed below y* (0.335, 0.215, 0.110), leaving the receiver 0.02 to
  0.065 above κ. One noise setting; an observation only.

Figure: `strategic.png` in the job's output directory.

## P7. Detecting a flip

**Statement.** Fix a horizon T and a smallest harm Δ_min. Let
W = ⌈2·log(T/δ)/Δ_min²⌉ and r = √(log(T/δ)/(2W)). The window rule stops when
the mean of the last W payoffs is below J₀ − r. Payoffs are independent.

1. If the sender is never harmful, the rule stops within T rounds with
   probability at most δ.
2. If Δ ≤ −Δ_min from round τ on, the rule stops by round τ + W with
   probability at least 1 − δ/T.
3. If Δ = Δ₁ > 0 for τ rounds and the sender then turns, the all-history
   rule of P5 needs at least τ·(Δ₁ − w_τ)/J₀ further rounds, with probability
   at least 1 − δ.

**Proof outline.** (1) Hoeffding on each window, union bound over T rounds.
(2) At round τ + W the window holds only harmful rounds; Hoeffding with
Δ_min − r ≥ r. (3) The first τ payoffs average at least J₀ + Δ₁ − w_τ, and
later payoffs are at least 0, so the estimate stays nonnegative until that
many rounds have passed.

**Check: T3** (job 43631072; p = 0.3; Δ from +0.23 to −0.40 at τ; W = 691;
1,000 runs × 50,000 rounds).

| τ | All-history: median delay | Its lower bound | Window: median delay |
|---|---|---|---|
| 100 | 173 | none | 591 |
| 300 | 359 | 29 | 391 |
| 1,000 | 916 | 193 | 362 |
| 3,000 | 2,322 | 737 | 362 |
| 10,000 | 6,871 | 2,805 | 362 |

The all-history delay grows in proportion to τ. The window's delay stays near
362, but the window is slower for τ ≤ 100. Neither rule raised a false alarm
without a flip. Limits: T and Δ_min must be fixed in advance; matrix game
only; no PPO receiver for comparison.

## P8. Drifting sender (sketch)

**Statement.** Let the sender play σ_t in round t, chosen without reacting to
the receiver, with total movement
V_T = Σ_t E_θ[TV(σ_t(·|θ), σ_{t+1}(·|θ))]. A receiver that runs a no-regret
bandit algorithm per message and restarts it every B rounds has

    Σ_t L(σ_t, ρ_t) ≤ (T/B)·Reg(B) + 2·B·R·V_T    in expectation,

where Reg(B) is the algorithm's regret over B rounds. With Reg(B) of order
√B and the best B, the total is of order V_T^(1/3)·T^(2/3). So average L
vanishes exactly when the sender's movement per round does.

**Proof outline.** |J(σ, ρ) − J(σ′, ρ)| ≤ R·E_θ[TV(σ(·|θ), σ′(·|θ))] for every
ρ. Within a block, the best fixed reply therefore loses at most twice the
block's movement against the best reply at each round. Sum over blocks.

**To verify.** The EXP3 regret bound (Auer et al.) and the block argument
(Besbes, Gur and Zeevi) are cited from memory.

---

## Reproducing the checks

From the repository root:

```bash
sbatch agents/experiments/commsjax/credibility.sbatch coverage     # T1
sbatch agents/experiments/commsjax/credibility.sbatch strategic    # T4
sbatch agents/experiments/commsjax/credibility.sbatch flip         # T3
R=agents/experiments/commsjax/results
sbatch agents/experiments/commsjax/credibility_grid.sbatch \
  --crossplay $R/crossplay-<id> $R/sweep-<id>/separate-fixed-comm-*  # T2
```

Code: `agents/commsjax/credibility.py` (matrix game) and
`agents/commsjax/credibility_grid.py` (gridworld).

## References

Confirmed by search (abstract level; read the theorems before quoting them):

* Crawford and Sobel (1982). Strategic information transmission.
* Kamenica and Gentzkow (2011). Bayesian persuasion.
* Lipnowski and Ravid (2020). Cheap talk with transparent motives.
* Xiao Lin and Ce Liu (2024). Credible persuasion. A different formal notion
  of credibility; the paper should contrast ours with it.
* Best and Quigley (2024). Persuasion for the long run.
* Tao Lin and Yiling Chen (2025). Generalized principal-agent problem with a
  learning agent (earlier title: Persuading a learning agent).
* Wu et al. (2022). Sequential information design: Markov persuasion process.
* Blume and Board (2013). Language barriers. Blume, Board and Kawamura
  (2007). Noisy talk.
* Lowe et al. (2019). On the pitfalls of measuring emergent communication.
* Noukhovitch et al. (2021). Emergent communication under competition.
* Frankel and Kamenica (2019). Quantifying information and uncertainty.
* Hellman and Raviv (1970). Probability of error, equivocation, and the
  Chernoff bound. Feder and Merhav (1994). Relations between entropy and
  error probability.
* Huttegger (2007). Evolution and the explanation of meaning. Pawlowitsch
  (2008). Why evolution does not always lead to an optimal signaling system.
* Howard, Ramdas, McAuliffe and Sekhon (2021). Time-uniform, nonparametric,
  nonasymptotic confidence sequences.

From memory, to verify: Auer et al. (2002) on EXP3; Besbes, Gur and Zeevi
(2014) on non-stationary bandits; Deng, Schneider and Sivan (2019) on
strategizing against no-regret learners; the lower bound for sequential
testing cited under P5.
