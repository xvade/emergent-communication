#!/bin/bash
# Checks for --show-other-pos, before any long run.
#   sbatch agents/experiments/commsjax/test_forage_oracle.sbatch
# 1. The existing foraging tests still pass, so the flag off changes nothing.
# 2. The channel layout is what the network assumes, with the flag on and off.
# 3. The oracle observation really carries the other agent's position.
# 4. A short run of both the oracle and the exp3 baseline trains and scores.
#SBATCH --job-name=forage-oracle-test
#SBATCH --account=ckpt-kohlab
#SBATCH --partition=ckpt-all
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:40:00
#SBATCH --output=agents/experiments/commsjax/logs/forage-oracle-test-%j.log
set -uo pipefail
SJ_ENV=${SJ_ENV:-/gscratch/scrubbed/yfzhang3/envs/commsjax}
PY="$SJ_ENV/bin/python"
export PYTHONPATH=$(pwd)/agents
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
# jax 0.4.35 crashes probing the nvcc wheel (a namespace package, so
# __file__ is None); CUDA_ROOT is checked first and returns early.
export CUDA_ROOT=${CUDA_ROOT:-$SJ_ENV/lib/python3.11/site-packages/nvidia/cuda_nvcc}
export XLA_PYTHON_CLIENT_PREALLOCATE=false
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date)"
nvidia-smi --query-gpu=name --format=csv,noheader

echo "=== 1. existing foraging tests (flag off must be unchanged) ==="
"$PY" -u -m commsjax.test_forage_env
rc_env=$?
"$PY" -u -m commsjax.test_forage_ppo
rc_ppo=$?

echo "=== 2-3. layout and content of the oracle observation ==="
"$PY" -u - <<'PY'
import jax, jax.numpy as jnp, numpy as np
from commsjax.forage_env import ForageCommsEnv, channel_names

base = dict(height=10, width=10, apple_prob=1.0, view_radius=0, eat_radius=0,
            max_steps=50, see_apples=False, see_other=False, wrap=False,
            vocab=16, num_agents=2)

off = ForageCommsEnv(**base)
on = ForageCommsEnv(**base, show_other_pos=True)

# The flag off must leave the old layout exactly as it was.
assert off.channels == channel_names(2), off.channels
assert off.num_scalars == 4, off.num_scalars
assert off.num_spatial == 2 and off.num_plain == 6, (off.num_spatial, off.num_plain)
print("flag off: channels unchanged", off.channels)

assert on.num_scalars == 6, on.num_scalars
assert on.channels[on.num_spatial:on.num_plain] == (
    "pos_x", "pos_y", "can_move", "speed", "other_1_x", "other_1_y")
assert on.channels[on.num_plain] == "msg_1"
print("flag on : channels", on.channels)

# The extra scalars must be the OTHER agent's position, each agent's own view.
obs, state = on.reset(jax.random.key(0))
vec = np.asarray(obs[:, 0, 0, on.num_spatial:])      # (agents, scalars + msgs)
pos = np.asarray(state.pos)
for a in (0, 1):
    own = (vec[a, 0] * on.width, vec[a, 1] * on.height)
    other = (vec[a, 4] * on.width, vec[a, 5] * on.height)
    print(f"  agent {a}: own={np.round(own,3)} other={np.round(other,3)} "
          f"| true own={pos[a]} true other={pos[1-a]}")
    assert np.allclose(own, pos[a]), (own, pos[a])
    assert np.allclose(other, pos[1 - a]), (other, pos[1 - a])

# With the flag off the same slots are the message, not a position.
obs_off, _ = off.reset(jax.random.key(0))
assert obs_off.shape[-1] == len(off.channels)
print("observation shapes:", obs_off.shape, "->", obs.shape)
print("LAYOUT OK")
PY
rc_layout=$?

echo "=== 4. short training runs (2 seeds, 2e6 steps each) ==="
R="$(pwd)/agents/experiments/commsjax/results"
for tag in oracle baseline; do
  extra="--show-other-pos --no-comm"
  [ "$tag" = baseline ] && extra="--no-comm"
  echo "--- $tag ($extra) ---"
  "$PY" -u -m commsjax.forage_ppo --lstm \
    --height 10 --width 10 --no-wrap --apple-prob 1.0 --max-steps 50 \
    --view-radius 0 --eat-radius 0 --hide-apples --hide-other --pos-onehot \
    $extra --vocab 16 --total-steps 2e6 --seeds 2 \
    --out "$R/smoke-forage-$tag-$SLURM_JOB_ID" 2>&1 \
    | grep -v "slow_operation_alarm\|Trying algorithm\|^$" | tail -20
done

echo "=== summary ==="
echo "test_forage_env=$rc_env test_forage_ppo=$rc_ppo layout=$rc_layout"
echo "end=$(date)"
