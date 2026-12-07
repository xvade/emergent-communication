# Communication across payoff settings

Eight PPO seeds per setting, with both players learning together in every run.
The tables and plots in this directory record the completed sweep.

| Game | Common payoff | Mixed incentives | Zero-sum | Interactions per seed |
|---|---|---|---|---:|
| Apple | `(q, q)` | `(q + 2u, q)` | `(-q, q)` | 20,971,520 |
| Circle | `(q, q)` | `(q + 2c, q)` | `(-q, q)` | 1,024,000 |
| Foraging | `(x+y, x+y)` | `(x, y)` | `(x-y, y-x)` | 8,388,608 |

In apple, `q` indicates a correct pad and `u` indicates the upper pad. In
circle, `q` and `c` measure proximity to the receiver's and sender's
respective targets, two positions apart. In foraging, `x` and `y` are the
players' apple shares. The foraging sweep used a 10×10 no-wrap map with local
visibility of apples and the other player and a one-bit channel.

[Listening curves](listening.png) measure how changing the received bit changes
the action distribution. Final means for common, mixed, and zero-sum were
1.00, 0.87, and 0.11 in apple and 1.00, 0.99, and 0.06 in circle. Foraging
player means ranged from 0.012 to 0.016 across settings.

[Value and receiver loss](value.png) shows the apple and circle analyses.
In circle, common and mixed senders both supported an exact best-response
payoff of about 0.749. The trained receivers earned 0.747 and 0.676,
respectively. Both receivers responded strongly to the bit. This comparison
shows why the bit response and the payoff recovered by the receiver are
measured separately. Apple reports the best tested receiver against a saved
sender using held-out evaluation. Its estimates are candidate-based.

The foraging files `response-pilot.json` and `response-baseline-check.json`
document a benchmark check on two seeds per setting. At the final checkpoint,
masking incoming bits on trained policies yielded higher payoff than the
freshly trained masked policies by 0.12, 1.03, and 2.11 per episode on average
for common, mixed, and zero-sum. Both policies in that comparison lacked
incoming bits. This check exposed an optimization gap in the pilot baseline.
The pilot estimates are retained to reproduce that diagnostic separately from
the value and receiver loss figure.

The first 20.97-million-step foraging batch reached its Slurm time limit.
This comparison uses the matched 8.39-million-step batch in all three settings.

## Reproduce the plots from saved data

From this directory, use Python with NumPy and Matplotlib:

```sh
python plot_listening.py --results data --out /tmp/payoff-listening.png
python plot_value.py --results data --out /tmp/payoff-value.png
```

## Reproduce training and evaluation

Run the commands from the appropriate repository checkout with the usual
commsjax dependencies installed. Set `OUT` to an absolute output directory
shared by both checkouts, then set `PYTHONPATH=agents`. Use the branch containing
this file for apple and circle. Use `results/forage-payoff-metrics` for
foraging, which builds on `harvest-env`. The original apple and foraging runs
used GPU JAX. Circle used CPU JAX.

### Apple and circle

```sh
export PYTHONPATH=agents
for mode in common mixed zero-sum; do
  run="$OUT/apple/$mode"
  python -m commsjax.ppo --separate --fixed-roles --exists-prob .3 \
    --payoff-mode "$mode" --seeds 8 --seed 1000 --total-steps 20971520 \
    --checkpoints 32 --out "$run"
  python -m commsjax.apple_payoff_listening --run "$run"
  python -m commsjax.voi --checkpoints "$run" --replicates 0 --episodes 1000 \
    --no-plot --out "$run/voi-candidates"
  python -m commsjax.voi --checkpoints "$run" --min-steps 20971520 \
    --replicates 1 --total-steps 2097152 --episodes 1000 --no-plot \
    --out "$run/voi-final-response"
  JAX_PLATFORMS=cpu python -m commsjax.circle_ppo --payoff-mode "$mode" \
    --seeds 8 --seed 1000 --updates 1000 --batch-size 1024 --report-every 25 \
    --out "$OUT/circle/$mode/summary.json"
done
```

The exact-gradient controls in `data/circle/*/exact-control.json` use
`commsjax.circle.train(mode, 1000, 1.0, seed, 25)` for seeds 1000 through 1007.

### Foraging

```sh
export PYTHONPATH=agents
for mode in common mixed zero-sum; do
  run="$OUT/forage/$mode"
  python -m commsjax.forage_ppo --separate --lstm --height 10 --width 10 \
    --no-wrap --vocab 2 --num-envs 512 --num-steps 64 --payoff-mode "$mode" \
    --seeds 8 --seed 1000 --total-steps 8388608 --checkpoints 33 --out "$run"
  for receiver in 0 1; do
    python -m commsjax.forage_payoff_listening --run "$run" --receiver "$receiver" \
      --out "$run/listening-player-$receiver.json"
  done
  python -m commsjax.payoff_response --run "$run" --num-envs 128 \
    --out "$run/response-pilot.json"
  python -m commsjax.payoff_response --run "$run" --num-envs 128 --ablation-only \
    --out "$run/response-baseline-check.json"
done
```
