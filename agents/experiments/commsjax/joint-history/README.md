# Receiver history during joint communication learning

We trained independent sender and receiver policies together from random
initialization in the existing circle and apple games. The comparison held
receiver architecture fixed and either supplied its interaction history
or zeroed the history features. Neither agent was frozen. There were
no partner switches, extra target labels, or explicit listening rules.

## Circle

The receiver saw the current bit and counts of (message, action, scalar
reward) over the preceding 16 rounds. Each condition used eight paired
seeds and 1,228,800 rounds per seed. These are means over the last 102,400
rounds. Receiver payoff without a message is 0.500.

| Payoffs | Reward without / with history | Best response without / with history | Message response without / with history |
| --- | ---: | ---: | ---: |
| Common | 0.749 / 0.749 | 0.749 / 0.749 | 1.000 / 1.000 |
| Mixed | 0.656 / 0.661 | 0.749 / 0.749 | 1.000 / 1.000 |
| Zero-sum | 0.499 / 0.502 | 0.551 / 0.535 | 0.129 / 0.509 |

Best response is computed exactly against the current sender. Message
response is the total variation distance between receiver action
distributions under the two possible bits at the same receiver history.
In zero-sum, history training increased response to the bit while payoff
stayed near 0.500. When we erased history at evaluation, the same policies
still had a message response of 0.479. Erasing history changed late mean
reward by less than 0.001 in every payoff setting. Common and mixed senders
rarely lost useful signaling after it appeared. Their largest drops in
best-response value were below 0.003, limiting what these runs tell us
about adaptation after a large loss of message value.

![Circle reward and message response over joint training](circle-joint.png)

## Apple gridworld

The receiver saw its normal visual input plus four completed-round records
in the history condition. Each record contains the fraction of steps with
an observed broadcast, the receiver's last action, its terminal reward, and
the round length. Four paired seeds ran for 8,388,608 environment steps
per condition, with 32 saved training checkpoints. The apple prior was 0.3,
so always choosing the no-apple pad wins 70% of rounds.

| Payoffs | Wins without history | Wins with history | Wins with receiver history erased at evaluation |
| --- | ---: | ---: | ---: |
| Common | 94.9% | 100.0% | 100.0% |
| Mixed | 71.6% | 54.8% | 54.2% |
| Zero-sum | 70.2% | 70.1% | 70.2% |

With mixed payoffs, masking the message at evaluation raised the
history-trained receivers from 54.8% to 68.7%. Erasing their history
instead gave 54.2%. This shows harmful message-dependent behavior at the
final checkpoints in these runs. The common-payoff receivers kept winning
when history was erased. The comparison shows no consistent receiver
benefit from supplying history across both games.

## Reproduction

Run from the repository root with JAX and Optax. Apple additionally uses
Flax and Distrax through the usual commsjax environment.

```bash
export PYTHONPATH=agents
for mode in common mixed zero-sum; do
  JAX_PLATFORMS=cpu python -m commsjax.circle_joint \
    --mode "$mode" --updates 1200 --seeds 8 --out results/circle-joint
done

for mode in common mixed zero-sum; do
  for history in 0 1; do
    history_flag=()
    if [[ "$history" == 1 ]]; then history_flag=(--receiver-history); fi
    python -m commsjax.apple_joint_ppo --separate --fixed-roles \
      --exists-prob .3 --payoff-mode "$mode" --seeds 4 --seed 1000 \
      --num-envs 128 --num-steps 64 --total-steps 8388608 \
      --checkpoints 32 --eval-steps 1024 --out "results/apple-joint/$mode-$history" \
      "${history_flag[@]}"
  done
done
```

The circle JSON has one row per update, with receiver reward, sender-aware
best-response value, message response, sender reward, and receiver reward
and response after erasing history. The apple JSON records settings and
per-seed final results. Its NPZ records PPO metrics at each update.
Policy checkpoints can be regenerated with the commands above. To
regenerate the circle figure from the recorded data, run
`python agents/experiments/commsjax/joint-history/plot_circle.py`.
