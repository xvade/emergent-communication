#!/bin/bash
# Cross-play: play every trained sender with every trained receiver. No training.
# Shows what happens when a receiver reads the bit the wrong way round (experiment
# E2 in agents/docs/experiment_plan.md). About 10 min for the 32-seed sweep.
# Output: agents/experiments/commsjax/results/crossplay-<job id>/. From repo root:
#   sbatch agents/experiments/commsjax/crossplay.sbatch RUN_DIR [RUN_DIR ...]
# e.g. sbatch agents/experiments/commsjax/crossplay.sbatch agents/experiments/commsjax/results/sweep-<id>/*-comm-*
#SBATCH --job-name=cjax-xplay
#SBATCH --account=amath
#SBATCH --partition=gpu-l40s
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=agents/experiments/commsjax/logs/crossplay-%j.log
set -uo pipefail
SJ_ENV=${SJ_ENV:-/gscratch/amath/slszeto/envs/socialjax}
export PYTHONPATH=$(pwd)/agents
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export XLA_PYTHON_CLIENT_PREALLOCATE=false
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date)"
"$SJ_ENV/bin/python" -u -m commsjax.crossplay "$@" \
  --out "$(pwd)/agents/experiments/commsjax/results/crossplay-$SLURM_JOB_ID" 2>&1 \
  | grep -v "slow_operation_alarm\|Trying algorithm\|^$"
rc=${PIPESTATUS[0]}; echo "exit=$rc end=$(date)"; exit $rc   # fail the job if Python failed
