#!/bin/bash
#SBATCH --job-name=forage-listening
#SBATCH --account=stf
#SBATCH --partition=gpu-h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
set -euo pipefail
unset LD_LIBRARY_PATH
SJ_ENV=${SJ_ENV:-/gscratch/amath/slszeto/envs/socialjax}
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH="$PWD/agents"
experiment=agents/experiments/commsjax/forage_listening
python="$SJ_ENV/bin/python"
"$python" -u "$experiment/smoke.py"
exec "$python" -u -m commsjax.forage_ppo --lstm --height 10 --width 10 --no-wrap \
  --apple-prob 1.0 --max-steps 50 --view-radius 0 --eat-radius 0 \
  --hide-apples --hide-other --pos-onehot --vocab 16 --total-steps 2e8 \
  --seeds 8 --seed 1000 --checkpoints 41 \
  --out "agents/experiments/commsjax/results/forage-listening-$SLURM_JOB_ID"
