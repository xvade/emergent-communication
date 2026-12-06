#!/bin/bash
# Submits the foraging runs with integer messages (0..15): five games, each
# as experiment 1 and as experiment 2, each with the channel and with
# --no-comm. 20 jobs of 8 seeds x 2e7 steps.
#   base         2 agents, as written in forage_exp1.sbatch / forage_exp2.sbatch
#   3 agents     --num-agents 3
#   4 agents     --num-agents 4
#   slow agent   --slow-every 2       agent 0 moves on every 2nd step
#   apple rate   --apple-spread 0.15  each episode's rate drawn from 5% to 35%
# Each of the last four changes one thing from the base game.
# Run from repo root on a login node (it only calls sbatch):
#   bash agents/experiments/commsjax/forage_suite.sh
# PART is the GPU partition (default gpu-rtx6k). At most LANES (default 5)
# jobs run at once: the jobs share LANES job names, and --dependency=singleton
# makes each wait for the earlier jobs of its name.
# The time limits leave room. On an RTX 6000 the jobs took 24 to 27 minutes
# with 2 agents, 35 to 39 with 3 and 44 to 51 with 4 (2026-12-06).
set -euo pipefail
S=agents/experiments/commsjax
PART=${PART:-gpu-rtx6k}
LANES=${LANES:-5}
mkdir -p $S/logs
i=0
submit() {            # submit <time limit> <experiment> [forage_ppo.py flags]
  local limit=$1 e=$2 id
  shift 2
  id=$(sbatch --parsable -p "$PART" --time="$limit" --job-name="forage-lane$((i % LANES))" \
       --dependency=singleton "$S/forage_exp$e.sbatch" "$@")
  echo "$id exp$e $*"
  i=$((i + 1))
}
pair() {              # pair <limit for exp 1> <limit for exp 2> [flags]: with and without the channel
  local l1=$1 l2=$2
  shift 2
  submit "$l1" 1 "$@"
  submit "$l1" 1 "$@" --no-comm
  submit "$l2" 2 "$@"
  submit "$l2" 2 "$@" --no-comm
}
pair 00:50:00 00:50:00
pair 01:10:00 01:10:00 --num-agents 3
pair 01:30:00 01:30:00 --num-agents 4
pair 00:50:00 00:50:00 --slow-every 2
pair 00:50:00 00:50:00 --apple-spread 0.15
