#!/bin/bash
# Foraging experiment 3, with the other agent's position given outright.
# Experiment 3 asks whether two agents that see nothing learn to divide a
# grid by talking. It answers yes: 81.4 apples of 100, against 73.8 without
# a channel. What it cannot say is how much there was to win. 75 is what one
# scripted fixed route gets, 88 what a scripted route with both spawn cells
# known gets, and 100 is the arithmetic bound; all three are hand-made.
# This run measures the ceiling instead: each agent is told where the other
# is on every step, so it needs no channel and nothing has to be learned
# about talking. The gap between it and the no-comm baseline is how much
# knowing the other's position is worth, and experiment 3's gain over that
# baseline is the share of it the learned channel recovers.
#
# Everything matches forage_exp3.sbatch except the position input, so the
# network is the same: --view-radius 0 with both --hide flags leaves the
# convolutions out, and --show-other-pos adds the other's position to the
# scalars rather than to the view. Giving it through the view instead
# (--view-radius 9 without --hide-other) would turn the convolutions back
# on and change the architecture as well as the information.
#
# From repo root (one GPU):
#   mkdir -p agents/experiments/commsjax/logs    # Slurm doesn't create it
#   sbatch agents/experiments/commsjax/forage_oracle.sbatch [forage_ppo.py flags]
# The run to compare against is forage_exp3.sbatch --no-comm. Add --no-comm
# here too: with the position given, the channel is not what is being
# measured, and leaving it in lets the agents learn to talk on top.
# Results: agents/experiments/commsjax/results/forage-oracle-<jobid>/
# 8 seeds x 2e8 steps, about 35 minutes on an L40S, as experiment 3.
#SBATCH --job-name=forage-oracle
#SBATCH --account=gpu-l40s-kohlab
#SBATCH --partition=gpu-l40s
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=agents/experiments/commsjax/logs/forage-oracle-%j.log
set -uo pipefail
SJ_ENV=${SJ_ENV:-/gscratch/scrubbed/yfzhang3/envs/commsjax}
export PYTHONPATH=$(pwd)/agents
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
# jax 0.4.35 crashes probing the nvcc wheel (a namespace package, so
# __file__ is None); CUDA_ROOT is checked first and returns early.
export CUDA_ROOT=${CUDA_ROOT:-$SJ_ENV/lib/python3.11/site-packages/nvidia/cuda_nvcc}
export XLA_PYTHON_CLIENT_PREALLOCATE=false
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"$SJ_ENV/bin/python" -u -m commsjax.forage_ppo --lstm \
  --height 10 --width 10 --no-wrap --apple-prob 1.0 --max-steps 50 \
  --view-radius 0 --eat-radius 0 --hide-apples --hide-other --pos-onehot \
  --show-other-pos --no-comm \
  --vocab 16 --total-steps 2e8 --seeds 8 \
  --out "$(pwd)/agents/experiments/commsjax/results/forage-oracle-$SLURM_JOB_ID" "$@" 2>&1 \
  | grep -v "slow_operation_alarm\|Trying algorithm\|^$"
echo "exit=${PIPESTATUS[0]} end=$(date)"
