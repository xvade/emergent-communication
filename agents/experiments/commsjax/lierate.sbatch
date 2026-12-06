#!/bin/bash
# Does a receiver trained with an honest sender follow a sender that lies part
# of the time? Scripted lie rates, no training. About 10 minutes on one GPU. From repo root:
#   sbatch agents/experiments/commsjax/lierate.sbatch --out OUT_DIR RUN_DIR
#SBATCH --job-name=cjax-lie
#SBATCH --account=amath
#SBATCH --partition=gpu-l40s
#SBATCH --gpus=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=agents/experiments/commsjax/logs/lierate-%j.log
set -uo pipefail
SJ_ENV=${SJ_ENV:-/gscratch/amath/slszeto/envs/socialjax}
export PYTHONPATH=$(pwd)/agents
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export XLA_PYTHON_CLIENT_PREALLOCATE=false
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date)"
"$SJ_ENV/bin/python" -u -m commsjax.lierate "$@" 2>&1 | grep -v "slow_operation_alarm\|Trying algorithm\|^$"
rc=${PIPESTATUS[0]}; echo "exit=$rc end=$(date)"; exit $rc   # fail the job if Python failed
