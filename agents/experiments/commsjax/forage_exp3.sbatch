#!/bin/bash
# Foraging experiment 3: two agents that see nothing must share out a grid.
#   10x10 grid with walls (no wrapping), an apple on every cell, 50-step
#   episodes, 2 agents at full speed, LSTM. An agent eats the apple on its
#   own cell. It is given its own position and the message (0 to 15) the
#   other agent sent on the step before, and nothing else: no apples, no
#   other agent, no reward.
# An agent eats at most one apple per step, so at most 50 of the 100. Both
# get 50 only if they never stand on a cell the other has emptied, and
# neither can see which cells those are. test_forage_env.py gives the scale:
# two agents that follow one fixed route and know nothing of each other
# collect 75 apples between them; choosing directions from both spawn cells
# makes that 88.
# From repo root (one GPU):
#   mkdir -p agents/experiments/commsjax/logs    # Slurm doesn't create it
#   sbatch agents/experiments/commsjax/forage_exp3.sbatch [forage_ppo.py flags]
# Flags given here override the ones below: --no-comm for the baseline
# without a channel, --vocab 2 / 4 / 100 for other numbers of messages,
# --separate for one network per agent, --seed 100 for another set of seeds,
# --total-steps for a longer or shorter run.
# sbatch options go before the file name: -p gpu-rtx6k for an RTX 6000 when
# the two L40S are taken.
# Results: agents/experiments/commsjax/results/forage-exp3-<jobid>/
# As written (8 seeds x 2e8 steps) the job takes 35 minutes on an L40S
# (2026-12-06: 831,000 env steps/s, 1.2 GiB of GPU memory). An RTX 6000 ran
# the same code at 337,000 to 366,000 env steps/s, which makes about 80
# minutes. 2e8 steps is ten times experiments 1 and 2: at 2e7 the agents had
# only begun to use the channel.
#SBATCH --job-name=forage-exp3
#SBATCH --account=amath
#SBATCH --partition=gpu-l40s
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=agents/experiments/commsjax/logs/forage-exp3-%j.log
set -uo pipefail
SJ_ENV=${SJ_ENV:-/gscratch/amath/slszeto/envs/socialjax}
export PYTHONPATH=$(pwd)/agents
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# --view-radius 0 with both --hide flags: the view is one empty cell and the
# network has no convolutions. --pos-onehot: the position also goes in as
# one number per column and one per row.
"$SJ_ENV/bin/python" -u -m commsjax.forage_ppo --lstm \
  --height 10 --width 10 --no-wrap --apple-prob 1.0 --max-steps 50 \
  --view-radius 0 --eat-radius 0 --hide-apples --hide-other --pos-onehot \
  --vocab 16 --total-steps 2e8 --seeds 8 \
  --out "$(pwd)/agents/experiments/commsjax/results/forage-exp3-$SLURM_JOB_ID" "$@" 2>&1 \
  | grep -v "slow_operation_alarm\|Trying algorithm\|^$"
echo "exit=${PIPESTATUS[0]} end=$(date)"
