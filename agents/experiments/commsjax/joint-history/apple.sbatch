#!/bin/bash
set -euo pipefail
unset LD_LIBRARY_PATH
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda PYTHONPATH=agents
python="${PYTHON_BIN:-python}"
modes=(common mixed zero-sum)
mode="${modes[SLURM_ARRAY_TASK_ID / 2]}"
history=()
if (( SLURM_ARRAY_TASK_ID % 2 )); then history=(--receiver-history); fi
"$python" -u -m commsjax.apple_joint_ppo --separate --fixed-roles --exists-prob .3 \
  --payoff-mode "$mode" --seeds 4 --seed 1000 --num-envs 128 --num-steps 64 \
  --total-steps 8388608 --checkpoints 32 --eval-steps 1024 \
  --out "apple/$mode-$(( SLURM_ARRAY_TASK_ID % 2 ))" "${history[@]}"
"$python" -u -m commsjax.apple_history_probe "apple/$mode-$(( SLURM_ARRAY_TASK_ID % 2 ))"
