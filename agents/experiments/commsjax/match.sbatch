#!/bin/bash
# A sender with a reason to lie against a receiver that stops listening when
# its measured gain falls below a threshold. Experiment E3b in
# agents/docs/experiment_plan.md; details at the top of agents/commsjax/match.py.
# RUN_DIR is a run of honest pairs (ppo.py --separate --fixed-roles, no bonus).
# From repo root:
#   sbatch agents/experiments/commsjax/match.sbatch --scripted --init RUN_DIR --out OUT_DIR   # scripted lie rates
#   sbatch agents/experiments/commsjax/match.sbatch --init RUN_DIR --out OUT_DIR --kappa 0.1  # learning sender
#   sbatch agents/experiments/commsjax/match.sbatch --init RUN_DIR --out OUT_DIR --no-rule    # control: rule off
# The checks run on a CPU node:
#   sbatch --account=amath --partition=cpu-g2 --gpus=0 --time=00:30:00 agents/experiments/commsjax/match.sbatch --test RUN_DIR
# GPU jobs use the sewoong allocation by default; the CPU checks need --account=amath:
#SBATCH --job-name=cjax-match
#SBATCH --account=sewoong
#SBATCH --partition=gpu-l40s
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=agents/experiments/commsjax/logs/match-%j.log
set -uo pipefail
SJ_ENV=${SJ_ENV:-/gscratch/amath/slszeto/envs/socialjax}
export PYTHONPATH=$(pwd)/agents
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export XLA_PYTHON_CLIENT_PREALLOCATE=false
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date)"
MOD=commsjax.match
if [ "${1:-}" = "--test" ]; then
  shift; MOD=commsjax.test_match
  export JAX_PLATFORMS=cpu
  export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=${SLURM_CPUS_PER_TASK:-1}"
fi
"$SJ_ENV/bin/python" -u -m $MOD "$@" 2>&1 | grep -v "slow_operation_alarm\|Trying algorithm\|^$"
rc=${PIPESTATUS[0]}; echo "exit=$rc end=$(date)"; exit $rc   # fail the job if Python failed
