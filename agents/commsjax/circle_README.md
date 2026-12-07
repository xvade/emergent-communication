# Circle cheap talk

Run from the repository root, using Python 3 and only the standard library:

```sh
PYTHONPATH=agents python3 -m commsjax.circle --payoff-mode common --steps 10000 --seed 0 --out circle-results.json
PYTHONPATH=agents python3 -m unittest commsjax.test_circle
```

Regimes are `common`, `mixed`, and `zero-sum`. Each episode draws a uniform target
`s` from 0–7. The sender observes `s` and sends one bit; the receiver observes
only the bit and chooses an action 0–7. Circular distance is the shorter arc.
With `q = 1 - distance(a,s)/4` and `c = 1 - distance(a,(s+2)%8)/4`,
returns (sender, receiver) are `(q,q)`, `(q+2c,q)`, and `(-q,q)`, respectively.

The trainer uses independent tabular softmax policies and simultaneous exact
expected policy gradients, with no sampling, baseline, or PPO. Random logits
break symmetry; `--seed`, `--learning-rate`, and `--report-every` control the
run. JSON includes the policies, expected returns, and exact unilateral
best-response values and improvement gaps against the other player's current
policy. A gap near zero indicates little incentive for that player to deviate;
learning need not converge, particularly in the zero-sum game.

The no-message benchmark maximizes receiver payoff over a constant action. The
optimal-encoding benchmark enumerates all 256 deterministic state-to-bit
mappings and chooses the receiver's best action for each message. It is an
upper bound on receiver payoff with one bit, not necessarily an equilibrium
when incentives differ. The reported best responses instead hold the learned
opponent's stochastic policy fixed, and allow arbitrary deterministic choices
per state or message.

At each checkpoint, reliance gain is the learned receiver return minus the
no-message baseline; value of information is the receiver best-response return
against the fixed learned sender minus that baseline; interpretation loss is the
difference between that best-response return and the learned receiver return.
Thus reliance gain = value of information - interpretation loss. The first can
be negative; the other two are nonnegative up to floating-point rounding.

## Sampled PPO comparison

Run from the repository root with the JAX and Optax dependencies used by the
other commsjax PPO trainers:

```sh
for mode in common mixed zero-sum; do
  JAX_PLATFORMS=cpu PYTHONPATH=agents python3 -m commsjax.circle_ppo \
    --payoff-mode "$mode" --seed 1000 --seeds 8 --updates 1000 \
    --batch-size 1024 --report-every 25 --out "results/circle/$mode/summary.json"
done
```

Both policies learn throughout each run. At each checkpoint, the evaluator
computes the best response to the sender's saved policy. Listening measures
the total variation distance between the receiver's action distributions
under the two bits. A value of 1 means the distributions have disjoint support.

### Final checkpoint

The following are means across eight seeds after 1,024,000 interactions per seed.
The no-message receiver value is 0.5000 in all three settings.

| Payoff setting | Listening | Receiver return | Best response to the same sender | Interpretation loss |
|---|---:|---:|---:|---:|
| Common | 0.9952 | 0.7474 | 0.7492 | 0.0018 |
| Mixed | 0.9892 | 0.6758 | 0.7485 | 0.0726 |
| Zero-sum | 0.0567 | 0.5000 | 0.5080 | 0.0081 |

In the apple recovery example, swapping receivers at a checkpoint showed
that useful advice was already available before the original receiver resumed
responding to the bit. Circle provides a second example of the distinction
between responding to a signal and how much of its value the receiver captures.
Common and mixed circle receivers reacted almost equally strongly to the bit,
and their senders offered nearly the same best-response value. The exact
benchmark locates the payoff gap in how the mixed receiver used the signal.
This conclusion concerns the specified circle game and its final checkpoints.
