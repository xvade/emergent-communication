#!/bin/bash
# A receiver learns when to stop listening to senders that lie at a fixed
# rate. Experiment E3c in agents/docs/experiment_plan.md; details at the top
# of agents/commsjax/trust.py.
# RUN_DIR is a run of honest pairs (ppo.py --separate --fixed-roles, no bonus).
# From repo root:
#   sbatch agents/experiments/commsjax/trust.sbatch --test --init RUN_DIR                    # checks
#   sbatch agents/experiments/commsjax/trust.sbatch --init RUN_DIR --out OUT_DIR             # train and score
# GPU jobs use the sewoong allocation by default.
#SBATCH --job-name=cjax-trust
#SBATCH --account=sewoong
#SBATCH --partition=gpu-l40s
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=agents/experiments/commsjax/logs/trust-%j.log
set -uo pipefail
SJ_ENV=${SJ_ENV:-/gscratch/amath/slszeto/envs/socialjax}
export PYTHONPATH=$(pwd)/agents
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export XLA_PYTHON_CLIENT_PREALLOCATE=false
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date)"
"$SJ_ENV/bin/python" -u -m commsjax.trust "$@" 2>&1 | grep -v "slow_operation_alarm\|Trying algorithm\|^$"
rc=${PIPESTATUS[0]}; echo "exit=$rc end=$(date)"; exit $rc   # fail the job if Python failed
