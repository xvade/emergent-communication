#!/bin/bash
# Is a low gain from listening the sender's fault or the receiver's? Trains new
# receivers against trained senders that get no further training, then scores
# each sender with its own receiver, the new ones and the best receiver from
# another pair. Experiment E1 in agents/docs/experiment_plan.md; terms are
# defined at the top of agents/commsjax/voi.py.
# XPLAY_DIR is a crossplay.sbatch output; RUN_DIRs are the runs it covered.
# Output: agents/experiments/commsjax/results/voi-<job id>/. From repo root:
#   sbatch agents/experiments/commsjax/voi.sbatch --crossplay XPLAY_DIR RUN_DIR [RUN_DIR ...]
# About 45 min for 38 senders x 2 new receivers x 5e6 steps on one L40S.
# For VoI during training, pass a checkpointed run instead (about 70 min for
# 8 pairs x 19 checkpoints x 1 new receiver x 4e6 steps):
#   sbatch --time=02:00:00 agents/experiments/commsjax/voi.sbatch --checkpoints RUN_DIR --replicates 1 --total-steps 4e6
# If amath's gpu-l40s CPUs are taken, add --account=sewoong to the sbatch command.
#SBATCH --job-name=cjax-voi
#SBATCH --account=amath
#SBATCH --partition=gpu-l40s
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=agents/experiments/commsjax/logs/voi-%j.log
set -uo pipefail
SJ_ENV=${SJ_ENV:-/gscratch/amath/slszeto/envs/socialjax}
export PYTHONPATH=$(pwd)/agents
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export XLA_PYTHON_CLIENT_PREALLOCATE=false
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date)"
"$SJ_ENV/bin/python" -u -m commsjax.voi "$@" \
  --out "$(pwd)/agents/experiments/commsjax/results/voi-$SLURM_JOB_ID" 2>&1 \
  | grep -v "slow_operation_alarm\|Trying algorithm\|^$"
rc=${PIPESTATUS[0]}; echo "exit=$rc end=$(date)"; exit $rc   # fail the job if Python failed
