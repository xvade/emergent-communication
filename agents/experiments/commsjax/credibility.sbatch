#!/bin/bash
# Numerical checks of the credibility results in the repeated binary game
# (numpy on one CPU core; no gridworld, no GPU). See agents/commsjax/credibility.py.
# COMMAND is coverage, strategic or flip. From repo root:
#   sbatch agents/experiments/commsjax/credibility.sbatch COMMAND [flags]
# Output: agents/experiments/commsjax/results/credibility-<job id>/. About 10-20 min each.
#SBATCH --job-name=cjax-cred
#SBATCH --account=amath
#SBATCH --partition=cpu-g2
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=agents/experiments/commsjax/logs/credibility-%j.log
set -uo pipefail
SJ_ENV=${SJ_ENV:-/gscratch/amath/slszeto/envs/socialjax}
export PYTHONPATH=$(pwd)/agents
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date)"
"$SJ_ENV/bin/python" -u -m commsjax.credibility "$@" \
  --out "$(pwd)/agents/experiments/commsjax/results/credibility-$SLURM_JOB_ID"
echo "exit=$? end=$(date)"
