#!/bin/bash
# Recovery after a convention flip: keep training trained receivers against
# senders of the opposite convention (senders that use the other bit value for
# "apple"). Experiment E2 in agents/docs/experiment_plan.md.
# XPLAY_DIR is a crossplay.sbatch output.
# Output: agents/experiments/commsjax/results/flip-<job id>/. From repo root:
#   sbatch agents/experiments/commsjax/flip.sbatch --crossplay XPLAY_DIR RUN_DIR [RUN_DIR ...]
# RUN_DIRs: separate-fixed runs with communication. About 35 min for 8 pairs x 3 modes x 1e7 steps.
#SBATCH --job-name=cjax-flip
#SBATCH --account=amath
#SBATCH --partition=gpu-l40s
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=agents/experiments/commsjax/logs/flip-%j.log
set -uo pipefail
SJ_ENV=${SJ_ENV:-/gscratch/amath/slszeto/envs/socialjax}
export PYTHONPATH=$(pwd)/agents
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export XLA_PYTHON_CLIENT_PREALLOCATE=false
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date)"
"$SJ_ENV/bin/python" -u -m commsjax.flip "$@" \
  --out "$(pwd)/agents/experiments/commsjax/results/flip-$SLURM_JOB_ID" 2>&1 \
  | grep -v "slow_operation_alarm\|Trying algorithm\|^$"
rc=${PIPESTATUS[0]}; echo "exit=$rc end=$(date)"; exit $rc   # fail the job if Python failed
