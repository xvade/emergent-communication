#!/bin/bash
# Save pictures of the Lua version of the communication game (Melting Pot container, CPU).
# Output: agents/commsjax/figures/lua/. From repo root:
#   sbatch agents/experiments/commsjax/lua_screenshot.sbatch
#SBATCH --job-name=cjax-shot
#SBATCH --account=amath
#SBATCH --partition=cpu-g2
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=agents/experiments/commsjax/logs/lua-screenshot-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source agents/bin/_common.sh
mp_python agents/commsjax/lua_screenshot.py "$@"
