#!/bin/bash
# Foraging experiment 2: LSTM IPPO on a smaller, longer game.
#   20x20 torus, 5x5 view, an agent eats only the apple on its own cell,
#   300-step episodes, 20% apples, other agent visible, a message from 0 to
#   15 each way every step.
# The agents empty this map before the episode ends, so the two returns add
# up to the number of apples. The measure is clear_step, the step at which
# the last apple is eaten.
# Five things differ from experiment 1 (network, grid, view, eating square,
# episode length), so a difference in results can't be put down to one of
# them. Each is a flag: drop --lstm for the feed-forward network on this game.
# From repo root (one GPU):
#   mkdir -p agents/experiments/commsjax/logs    # Slurm doesn't create it
#   sbatch agents/experiments/commsjax/forage_exp2.sbatch [forage_ppo.py flags]
# Flags given here override the ones below: --no-comm for the baseline
# without a channel, --vocab 2 for one-bit messages, --num-agents 3,
# --slow-every 2 (agent 0 moves every 2nd step), --apple-spread 0.15 (each
# episode's apple rate drawn from 5% to 35%), --separate for one network per
# agent, --seed 100 for another set of seeds.
# sbatch options go before the file name: -p gpu-l40s for an L40S,
# --time=... for the slower variants. forage_suite.sh submits them all.
# Results: agents/experiments/commsjax/results/forage-exp2-<jobid>/
# As written (8 seeds x 2e7 steps) the job takes 25 to 27 minutes on an RTX
# 6000; 35 to 39 with 3 agents and 44 to 46 with 4 (2026-12-06: 101,000 to
# 113,000 env steps/s with 2 agents, 71,000 to 79,000 with 3, 59,000 to
# 63,000 with 4). The one-bit version took 11 minutes on an L40S.
#SBATCH --job-name=forage-exp2
#SBATCH --account=amath
#SBATCH --partition=gpu-rtx6k
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:50:00
#SBATCH --output=agents/experiments/commsjax/logs/forage-exp2-%j.log
set -uo pipefail
SJ_ENV=${SJ_ENV:-/gscratch/amath/slszeto/envs/socialjax}
export PYTHONPATH=$(pwd)/agents
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
# Take 95% of the GPU in one block at the start. Growing the pool on demand
# (JAX's default 75% limit, in pieces) ran out of memory with 4 agents on a
# 24 GB RTX 6000 although the run needs 13 GiB. The peak reported is still
# what the run used.
export XLA_PYTHON_CLIENT_PREALLOCATE=${XLA_PYTHON_CLIENT_PREALLOCATE:-true}
export XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.95}
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"$SJ_ENV/bin/python" -u -m commsjax.forage_ppo --lstm \
  --height 20 --width 20 --view-radius 2 --eat-radius 0 --max-steps 300 \
  --vocab 16 --total-steps 2e7 --seeds 8 \
  --out "$(pwd)/agents/experiments/commsjax/results/forage-exp2-$SLURM_JOB_ID" "$@" 2>&1 \
  | grep -v "slow_operation_alarm\|Trying algorithm\|^$"
echo "exit=${PIPESTATUS[0]} end=$(date)"
