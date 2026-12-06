#!/bin/bash
# The credibility rule on trained gridworld pairs: plays pairings with the same
# and with opposite conventions and feeds the per-episode outcomes to the rule.
# No training. See agents/commsjax/credibility_grid.py. From repo root:
#   sbatch agents/experiments/commsjax/credibility_grid.sbatch --crossplay XPLAY_DIR RUN_DIR [RUN_DIR ...]
# RUN_DIRs: separate-fixed runs with communication. About 5 min.
# Second mode, detection delay after the sender is swapped for one with the
# opposite convention (FLIP_DIRs are flip.sbatch outputs, for the comparison with PPO):
#   sbatch agents/experiments/commsjax/credibility_grid.sbatch --flip --crossplay XPLAY_DIR RUN_DIR [RUN_DIR ...] --ppo-flip FLIP_DIR [FLIP_DIR ...]
# Output: agents/experiments/commsjax/results/credgrid-<job id>/.
#SBATCH --job-name=cjax-credgrid
#SBATCH --account=amath
#SBATCH --partition=gpu-l40s
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=agents/experiments/commsjax/logs/credgrid-%j.log
set -uo pipefail
SJ_ENV=${SJ_ENV:-/gscratch/amath/slszeto/envs/socialjax}
export PYTHONPATH=$(pwd)/agents
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export XLA_PYTHON_CLIENT_PREALLOCATE=false
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date)"
"$SJ_ENV/bin/python" -u -m commsjax.credibility_grid "$@" \
  --out "$(pwd)/agents/experiments/commsjax/results/credgrid-$SLURM_JOB_ID" 2>&1 \
  | grep -v "slow_operation_alarm\|Trying algorithm\|^$"
echo "exit=${PIPESTATUS[0]} end=$(date)"
