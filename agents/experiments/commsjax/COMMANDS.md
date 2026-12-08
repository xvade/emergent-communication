# Every command run for this project

This is the full record of the jobs behind the results in `agents/commsjax/README.md`,
in the order they were submitted, taken from Slurm's own log
(`sacct -u $USER -X -o JobID,JobName,State,Elapsed,Partition,Account,SubmitLine`).
Test runs, failed runs and reruns are included. The README's "Reproduce" blocks give
the short version: the commands needed to get each result again.

All commands were run from the repository root on klone. Abbreviations:

* `$X` = `agents/experiments/commsjax` (the launchers)
* `$R` = `agents/experiments/commsjax/results` (outputs; git ignores this folder)
* A training job writes to `$R/<job id>/`; the other launchers write to
  `$R/<kind>-<job id>/`, for example `$R/voi-43668186/`.
* Lists of the baseline run directories are shortened with `*`.
* "Account" is the Slurm allocation: `amath`, or `sewoong` when `amath`'s GPUs were busy.

## Setting up the Python environment and the Lua container

| Job | State | Time | Partition, account | Command | Note |
|---|---|---|---|---|---|
| 43207164 | Failed | 00:05:31 | cpu-g2, amath | `sbatch agents/experiments/socialjax/setup.sbatch` | failed while building the environment; rerun as 43243803 |
| 43243803 | Completed | 00:11:41 | cpu-g2, amath | `sbatch agents/experiments/socialjax/setup.sbatch` |  |
| 43243804 | Completed | 00:12:02 | gpu-l40s, amath | `sbatch --dependency=afterok:43243803 agents/experiments/socialjax/speed.sbatch` |  |
| 43244226 | Completed | 00:02:43 | gpu-l40s, amath | `sbatch agents/experiments/socialjax/train_check.sbatch` |  |
| 43244241 | Completed | 00:17:14 | gpu-l40s, amath | `sbatch agents/experiments/socialjax/train_check.sbatch` |  |
| 43244244 | Completed | 00:04:18 | cpu-g2, amath | `sbatch -A amath -p cpu-g2 --output=agents/apptainer/build-%j.log agents/apptainer/build.sbatch` |  |

## Environment tests and comparison with the Lua game

| Job | State | Time | Partition, account | Command | Note |
|---|---|---|---|---|---|
| 43244303 | Completed | 00:04:29 | cpu-g2, amath | `sbatch $X/test.sbatch` |  |
| 43244547 | Completed | 00:04:06 | cpu-g2, amath | `sbatch $X/compare_lua.sbatch` |  |
| 43298992 | Completed | 00:00:46 | cpu-g2, amath | `sbatch $X/test.sbatch` |  |
| 43364024 | Completed | 00:01:13 | cpu-g2, amath | `sbatch $X/compare_lua.sbatch` |  |
| 43655204 | Completed | 00:01:52 | cpu-g2, amath | `sbatch $X/test.sbatch` |  |
| 43822253 | Completed | 00:01:40 | cpu-g2, amath | `sbatch $X/lua_screenshot.sbatch` |  |

## Baseline training with aligned interests (README: "Training results")

| Job | State | Time | Partition, account | Command | Note |
|---|---|---|---|---|---|
| 43244543 | Completed | 00:19:34 | gpu-l40s, amath | `sbatch $X/train.sbatch --seeds 4` |  |
| 43244544 | Completed | 00:20:11 | gpu-l40s, amath | `sbatch $X/train.sbatch --separate --seeds 4` |  |
| 43298993 | Completed | 00:08:30 | gpu-l40s, amath | `sbatch $X/scale.sbatch` | the launcher scale.sbatch was removed later and is not in the repository |
| 43299285 | Completed (array of 20 tasks) | 00:06:11 | gpu-l40s, amath | `sbatch $X/sweep.sbatch` |  |

## E2: every sender with every receiver, and recovery after a flip (README: "Cross-play and convention flips")

| Job | State | Time | Partition, account | Command | Note |
|---|---|---|---|---|---|
| 43518805 | Completed | 00:09:02 | gpu-l40s, amath | `sbatch $X/crossplay.sbatch $R/sweep-43299285/separate-fixed-comm-s* $R/sweep-43299285/*-comm-*` |  |
| 43518969 | Cancelled | 00:00:04 | gpu-l40s, amath | `sbatch $X/crossplay.sbatch $R/sweep-43299285/separate-fixed-comm-s* $R/sweep-43299285/*-comm-*` | cancelled by me; resubmitted as 43518970 |
| 43518970 | Completed | 00:08:14 | gpu-l40s, amath | `sbatch $X/crossplay.sbatch $R/sweep-43299285/separate-fixed-comm-s* $R/sweep-43299285/*-comm-*` |  |
| 43519179 | Completed | 00:28:05 | gpu-l40s, amath | `sbatch $X/flip.sbatch --crossplay $R/crossplay-43518970 $R/sweep-43299285/separate-fixed-comm-s*` |  |
| 43519605 | Completed | 00:01:50 | gpu-l40s, amath | `sbatch --time=00:15:00 $X/train.sbatch --seeds 2 --total-steps 4e5` |  |
| 43604084 | Cancelled | 00:00:00 | gpu-l40s, amath | `sbatch --time=00:15:00 $X/flip.sbatch --pairs 2 --total-steps 2e5 --crossplay $R/crossplay-43518970 $R/sweep-43299285/separate-fixed-comm-s*` | cancelled by me; rerun on another partition |
| 43605726 | Completed | 00:02:21 | gpu-rtx6k, amath | `sbatch --partition=gpu-rtx6k --time=00:15:00 $X/flip.sbatch --pairs 2 --total-steps 2e5 --crossplay $R/crossplay-43518970 $R/sweep-43299285/separate-fixed-comm-s*` |  |
| 43624207 | Completed | 00:00:46 | gpu-l40s, sewoong | `sbatch --account=sewoong --time=00:15:00 $X/crossplay.sbatch $R/sweep-43299285/separate-fixed-comm-s0 $R/sweep-43299285/shared-random-comm-s0` |  |
| 43627775 | Completed | 00:03:26 | gpu-l40s, amath | `sbatch --time=00:20:00 $X/flip.sbatch --pairs 2 --total-steps 2e5 --nocomm $R/sweep-43299285/separate-fixed-nocomm-s0 --crossplay $R/crossplay-43518970 $R/sweep-43299285/separate-fixed-comm-s*` |  |
| 43627884 | Completed | 00:37:30 | gpu-l40s, amath | `sbatch $X/flip.sbatch --nocomm $R/sweep-43299285/separate-fixed-nocomm-s0 --crossplay $R/crossplay-43518970 $R/sweep-43299285/separate-fixed-comm-s*` |  |
| 43631355 | Completed | 00:19:56 | gpu-l40s, amath | `sbatch --time=00:40:00 $X/train.sbatch --separate --fixed-roles --no-comm --seeds 8 --seed 2000 --total-steps 2e7` |  |
| 43631356 | Completed | 00:01:33 | gpu-l40s, amath | `sbatch --time=00:40:00 $X/train.sbatch --separate --fixed-roles --freeze-sender --random-sender 0.5 --seeds 8 --seed 2000 --total-steps 2e7` | crashed on a code error (fixed); rerun as 43631405 |
| 43631357 | Completed | 00:18:20 | gpu-l40s, amath | `sbatch --time=00:40:00 $X/train.sbatch --separate --fixed-roles --no-comm --seeds 8 --seed 2100 --total-steps 2e7` |  |
| 43631358 | Completed | 00:18:37 | gpu-l40s, amath | `sbatch --time=00:40:00 $X/train.sbatch --separate --fixed-roles --freeze-sender --random-sender 0.5 --seeds 8 --seed 2100 --total-steps 2e7` |  |
| 43631405 | Completed | 00:18:23 | gpu-l40s, amath | `sbatch --time=00:40:00 $X/train.sbatch --separate --fixed-roles --freeze-sender --random-sender 0.5 --seeds 8 --seed 2000 --total-steps 2e7` |  |
| 43631406 | Completed | 00:00:15 | gpu-l40s, amath | `sbatch $X/diagnose.sbatch $R/flip-43627884` |  |
| 43631429 | Completed | 00:01:51 | gpu-l40s, amath | `sbatch --time=00:20:00 $X/flip.sbatch --pairs 2 --replicates 2 --total-steps 2e5 --nocomm $R/sweep-43299285/separate-fixed-nocomm-s0 --crossplay $R/crossplay-43518970 $R/sweep-43299285/separate-fixed-comm-s*` |  |
| 43632791 | Completed | 00:00:10 | gpu-l40s, amath | `sbatch --time=02:00:00 $X/flip.sbatch --pairs 0 --replicates 2 --crossplay $R/crossplay-43518970 --nocomm $R/43631355 $R/43631357 --randtalk $R/43631358 $R/43631405 --modes mismatch-frozen fresh-frozen $R/sweep-43299285/separate-fixed-comm-s*` | wrong argument order, nothing ran; rerun as 43632928 |
| 43632792 | Completed | 00:00:05 | gpu-l40s, amath | `sbatch --time=02:00:00 $X/flip.sbatch --pairs 0 --replicates 2 --crossplay $R/crossplay-43518970 --nocomm $R/43631355 $R/43631357 --randtalk $R/43631358 $R/43631405 --modes nocomm-frozen randtalk-frozen $R/sweep-43299285/separate-fixed-comm-s*` | wrong argument order, nothing ran; rerun as 43632929 |
| 43632793 | Completed | 00:00:35 | gpu-l40s, amath | `sbatch --dependency=afterok:43632791 $X/diagnose.sbatch $R/flip-43632791` | no input because 43632791 failed |
| 43632928 | Completed | 01:11:29 | gpu-l40s, amath | `sbatch --time=02:00:00 $X/flip.sbatch $R/sweep-43299285/separate-fixed-comm-s* --pairs 0 --replicates 2 --crossplay $R/crossplay-43518970 --nocomm $R/43631355 $R/43631357 --randtalk $R/43631358 $R/43631405 --modes mismatch-frozen fresh-frozen` |  |
| 43632929 | Completed | 01:11:29 | gpu-l40s, amath | `sbatch --time=02:00:00 $X/flip.sbatch $R/sweep-43299285/separate-fixed-comm-s* --pairs 0 --replicates 2 --crossplay $R/crossplay-43518970 --nocomm $R/43631355 $R/43631357 --randtalk $R/43631358 $R/43631405 --modes nocomm-frozen randtalk-frozen` |  |
| 43632930 | Completed | 00:02:58 | gpu-l40s, amath | `sbatch --dependency=afterok:43632928 $X/diagnose.sbatch $R/flip-43632928` |  |
| 43635238 | Completed | 00:01:38 | gpu-l40s, amath | `sbatch $X/diagnose.sbatch $R/flip-43632929 --mode nocomm-frozen --below 0.99` |  |
| 43635239 | Completed | 00:01:38 | gpu-l40s, amath | `sbatch $X/diagnose.sbatch $R/flip-43632929 --mode randtalk-frozen --below 0.99` |  |
| 43635240 | Completed | 00:00:17 | gpu-l40s, amath | `sbatch $X/diagnose.sbatch $R/flip-43632928 --mode mismatch-frozen --below 0.99` |  |

## E1: value of the signal and loss (README: "VoI and L ...")

| Job | State | Time | Partition, account | Command | Note |
|---|---|---|---|---|---|
| 43624107 | Completed | 00:02:35 | gpu-rtx6k, amath | `sbatch --partition=gpu-rtx6k --time=00:15:00 $X/train.sbatch --separate --fixed-roles --seeds 8 --total-steps 1e6` | crashed: out of GPU memory; Slurm shows COMPLETED because the launcher hid the exit code at the time |
| 43624161 | Completed | 00:02:34 | gpu-l40s, sewoong | `sbatch --account=sewoong --time=00:20:00 $X/voi.sbatch --limit 2 --total-steps 2e5 --episodes 512 --crossplay $R/crossplay-43518970 $R/sweep-43299285/separate-fixed-comm-s* $R/sweep-43299285/*-comm-*` |  |
| 43624205 | Completed | 00:46:16 | gpu-l40s, sewoong | `sbatch --account=sewoong $X/voi.sbatch --crossplay $R/crossplay-43518970 $R/sweep-43299285/separate-fixed-comm-s* $R/sweep-43299285/*-comm-*` |  |
| 43627774 | Completed | 00:01:59 | gpu-l40s, amath | `sbatch --time=00:15:00 $X/train.sbatch --separate --fixed-roles --seeds 2 --total-steps 4e5 --checkpoints 3` |  |
| 43627776 | Completed | 00:02:00 | gpu-l40s, amath | `sbatch --time=00:20:00 --dependency=afterok:43627774 $X/voi.sbatch --checkpoints $R/43627774 --replicates 1 --total-steps 2e5 --episodes 512` |  |
| 43627880 | Completed | 00:11:01 | gpu-l40s, amath | `sbatch --time=00:30:00 $X/train.sbatch --separate --fixed-roles --seeds 8 --seed 1000 --total-steps 1e7 --checkpoints 19` |  |
| 43627881 | Completed | 01:09:55 | gpu-l40s, amath | `sbatch --time=02:00:00 --dependency=afterok:43627880 $X/voi.sbatch --checkpoints $R/43627880 --replicates 1 --total-steps 4e6` |  |
| 43627882 | Completed | 00:10:25 | gpu-l40s, amath | `sbatch --time=00:30:00 $X/train.sbatch --separate --fixed-roles --seeds 8 --seed 1100 --total-steps 1e7 --checkpoints 19` |  |
| 43627883 | Completed | 01:09:31 | gpu-l40s, amath | `sbatch --time=02:00:00 --dependency=afterok:43627882 $X/voi.sbatch --checkpoints $R/43627882 --replicates 1 --total-steps 4e6` |  |
| 43631407 | Completed | 00:01:13 | gpu-l40s, amath | `sbatch --time=00:30:00 $X/voi.sbatch --receivers $R/voi-43624205 --crossplay $R/crossplay-43518970 $R/sweep-43299285/separate-fixed-comm-s* $R/sweep-43299285/*-comm-*` |  |
| 43632794 | Completed | 00:03:56 | gpu-l40s, amath | `sbatch --time=00:30:00 $X/voi.sbatch --checkpoints $R/43627880 --receivers $R/voi-43627881` |  |
| 43632795 | Completed | 00:03:54 | gpu-l40s, amath | `sbatch --time=00:30:00 $X/voi.sbatch --checkpoints $R/43627882 --receivers $R/voi-43627883` |  |

## Theory checks (docs/theory.md)

| Job | State | Time | Partition, account | Command | Note |
|---|---|---|---|---|---|
| 43631046 | Completed | 00:00:10 | cpu-g2, amath | `sbatch --time=00:20:00 $X/credibility.sbatch coverage --runs 500 --rounds 2000` |  |
| 43631047 | Completed | 00:02:11 | cpu-g2, amath | `sbatch --time=00:30:00 $X/credibility.sbatch strategic --runs 200` |  |
| 43631048 | Completed | 00:00:10 | cpu-g2, amath | `sbatch --time=00:20:00 $X/credibility.sbatch flip --runs 250 --rounds 20000` |  |
| 43631069 | Completed | 00:00:55 | cpu-g2, amath | `sbatch $X/credibility.sbatch coverage` |  |
| 43631070 | Completed | 00:05:46 | cpu-g2, amath | `sbatch $X/credibility.sbatch strategic` |  |
| 43631072 | Completed | 00:00:15 | cpu-g2, amath | `sbatch $X/credibility.sbatch flip` |  |
| 43631077 | Completed | 00:01:41 | gpu-l40s, amath | `sbatch $X/credibility_grid.sbatch --crossplay $R/crossplay-43518970 $R/sweep-43299285/separate-fixed-comm-s*` |  |

## E3: sender bonus pilot (README: "Sender bonus")

| Job | State | Time | Partition, account | Command | Note |
|---|---|---|---|---|---|
| 43655207 | Cancelled | 00:00:00 | gpu-l40s, amath | `sbatch --time=00:10:00 $X/train.sbatch --separate --fixed-roles --seeds 2 --total-steps 3e5 --exists-prob 0.3 --sender-bias 1.5` | cancelled by me (partition full); rerun as 43655404 |
| 43655404 | Completed | 00:03:12 | gpu-a40, sewoong | `sbatch --account=sewoong --partition=gpu-a40 --time=00:10:00 $X/train.sbatch --separate --fixed-roles --seeds 2 --total-steps 3e5 --exists-prob 0.3 --sender-bias 1.5` |  |
| 43655405 | Completed | 00:01:30 | gpu-a40, sewoong | `sbatch --account=sewoong --partition=gpu-a40 --time=00:10:00 --dependency=afterok:43655404 $X/train.sbatch --separate --fixed-roles --total-steps 3e5 --exists-prob 0.3 --sender-bias 2 --init $R/43655404` |  |
| 43655651 | Completed | 00:28:59 | gpu-a40, sewoong | `sbatch --account=sewoong --partition=gpu-a40 --time=01:15:00 $X/train.sbatch --separate --fixed-roles --exists-prob 0.3 --seeds 8 --total-steps 2e7 --sender-bias 0` |  |
| 43655652 | Completed | 00:28:55 | gpu-a40, sewoong | `sbatch --account=sewoong --partition=gpu-a40 --time=01:15:00 $X/train.sbatch --separate --fixed-roles --exists-prob 0.3 --seeds 8 --total-steps 2e7 --sender-bias 0.5` |  |
| 43655653 | Completed | 00:28:35 | gpu-a40, sewoong | `sbatch --account=sewoong --partition=gpu-a40 --time=01:15:00 $X/train.sbatch --separate --fixed-roles --exists-prob 0.3 --seeds 8 --total-steps 2e7 --sender-bias 1.5` |  |
| 43655654 | Completed | 00:28:26 | gpu-a40, sewoong | `sbatch --account=sewoong --partition=gpu-a40 --time=01:15:00 $X/train.sbatch --separate --fixed-roles --exists-prob 0.3 --seeds 8 --total-steps 2e7 --sender-bias 2` |  |
| 43655655 | Completed | 00:15:01 | gpu-a40, sewoong | `sbatch --account=sewoong --partition=gpu-a40 --time=01:15:00 --dependency=afterok:43655651 $X/train.sbatch --separate --fixed-roles --exists-prob 0.3 --total-steps 1e7 --seed 500 --sender-bias 0 --init $R/43655651` |  |
| 43655656 | Completed | 00:14:49 | gpu-a40, sewoong | `sbatch --account=sewoong --partition=gpu-a40 --time=01:15:00 --dependency=afterok:43655651 $X/train.sbatch --separate --fixed-roles --exists-prob 0.3 --total-steps 1e7 --seed 500 --sender-bias 0.5 --init $R/43655651` |  |
| 43655657 | Completed | 00:14:46 | gpu-a40, sewoong | `sbatch --account=sewoong --partition=gpu-a40 --time=01:15:00 --dependency=afterok:43655651 $X/train.sbatch --separate --fixed-roles --exists-prob 0.3 --total-steps 1e7 --seed 500 --sender-bias 1.5 --init $R/43655651` |  |
| 43655658 | Completed | 00:16:03 | gpu-a40, sewoong | `sbatch --account=sewoong --partition=gpu-a40 --time=01:15:00 --dependency=afterok:43655651 $X/train.sbatch --separate --fixed-roles --exists-prob 0.3 --total-steps 1e7 --seed 500 --sender-bias 2 --init $R/43655651` |  |

## E3: value of the signal through the cycle (README: "VoI through the cycle")

| Job | State | Time | Partition, account | Command | Note |
|---|---|---|---|---|---|
| 43666722 | Completed | 00:05:25 | gpu-a40, sewoong | `sbatch --account=sewoong --partition=gpu-a40 --time=00:20:00 $X/voi.sbatch --checkpoints $R/43627880 --min-steps 9e6 --limit 8 --total-steps 3e5 --extra-receivers $R/sweep-43299285/separate-fixed-comm-s0` |  |
| 43666723 | Completed | 00:28:26 | gpu-a40, sewoong | `sbatch --account=sewoong --partition=gpu-a40 --time=01:15:00 --mem=48G $X/train.sbatch --separate --fixed-roles --exists-prob 0.3 --seeds 8 --total-steps 2e7 --sender-bias 2 --checkpoints 61` |  |
| 43666724 | Completed | 00:28:06 | gpu-a40, sewoong | `sbatch --account=sewoong --partition=gpu-a40 --time=01:15:00 --mem=48G $X/train.sbatch --separate --fixed-roles --exists-prob 0.3 --seeds 8 --total-steps 2e7 --sender-bias 1.5 --checkpoints 61` |  |
| 43666725 | Completed | 00:28:57 | gpu-a40, sewoong | `sbatch --account=sewoong --partition=gpu-a40 --time=01:15:00 $X/train.sbatch --separate --fixed-roles --exists-prob 0.3 --seeds 8 --total-steps 2e7 --seed 300 --sender-bias 0 --checkpoints 5` |  |
| 43666728 | Completed | 00:15:38 | gpu-a40, sewoong | `sbatch --account=sewoong --partition=gpu-a40 --time=00:45:00 --dependency=afterok:43666725:43666722 $X/voi.sbatch --checkpoints $R/43666725 --min-steps 1.9e7 --extra-receivers $R/43655651` |  |
| 43668186 | Completed | 02:29:41 | gpu-l40s, sewoong | `sbatch --account=sewoong --partition=gpu-l40s --time=05:00:00 --mem=48G $X/voi.sbatch --checkpoints $R/43666723 --min-steps 1e7 --replicates 1 --extra-receivers $R/43655651` |  |
| 43668187 | Completed | 02:30:37 | gpu-l40s, sewoong | `sbatch --account=sewoong --partition=gpu-l40s --time=05:00:00 --mem=48G $X/voi.sbatch --checkpoints $R/43666724 --min-steps 1e7 --replicates 1 --extra-receivers $R/43655651` |  |
| 43821176 | Failed | 00:39:37 | gpu-l40s, sewoong | `sbatch --account=sewoong --partition=gpu-l40s --time=01:30:00 --mem=48G $X/voi.sbatch --checkpoints $R/43666723 --replicates 4 --seed 1 --extra-receivers $R/43655651 --senders 43666723:0@1.18e+07 43666723:5@1.25e+07 43666723:7@1.11e+07 43666723:7@1.44e+07 43666723:7@1.61e+07 43666723:7@1.64e+07 43666723:7@1.67e+07 43666723:7@1.7e+07 43666723:7@1.77e+07 43666723:7@1.8e+07 43666723:7@1.84e+07 43666723:7@1.87e+07 43666723:7@1.9e+07 43666723:7@1.93e+07 43666723:7@1.97e+07` | results saved, then crashed drawing the final plot (fixed) |
| 43821251 | Failed | 00:16:54 | gpu-l40s, sewoong | `sbatch --account=sewoong --partition=gpu-l40s --time=00:45:00 --mem=48G $X/voi.sbatch --checkpoints $R/43666724 --replicates 4 --seed 1 --extra-receivers $R/43655651 --senders 43666724:1@1.51e+07 43666724:3@1.15e+07 43666724:3@1.38e+07 43666724:3@1.61e+07 43666724:3@1.9e+07` | results saved, then crashed drawing the final plot (fixed) |
| 43821276 | Failed | 00:15:38 | gpu-l40s, sewoong | `sbatch --account=sewoong --partition=gpu-l40s --time=00:45:00 --mem=48G $X/voi.sbatch --checkpoints $R/43666724 --replicates 4 --seed 1 --extra-receivers $R/43655651 --senders 43666724:1@1.51e+07 43666724:3@1.15e+07 43666724:3@1.38e+07 43666724:3@1.61e+07 43666724:3@1.9e+07` | accidental duplicate of 43821251, created by a Slurm submission timeout |

## E3b: does an honest receiver follow a scripted liar? (README: "Receivers from honest pairs ...")

| Job | State | Time | Partition, account | Command | Note |
|---|---|---|---|---|---|
| 43821164 | Completed | 00:07:04 | gpu-l40s, sewoong | `sbatch --account=sewoong --partition=gpu-l40s $X/lierate.sbatch --out $R/lierate $R/43655651` |  |

## E3b: a lying sender against the receiver's stop-listening rule (README: "A receiver's stop-listening rule ...")

`$H` = `$R/43655651`, the pairs trained without a bonus at apple probability 0.3.

| Job | State | Time | Partition, account | Command | Note |
|---|---|---|---|---|---|
| 43896892 | Failed | 00:01:53 | cpu-g2, amath | `sbatch --partition=cpu-g2 --gpus=0 --time=00:30:00 $X/match.sbatch --test $H` | the test's matches were too short (50 episodes) for the rule to be sure about a sender that always lies; lengthened to 200 and rerun as 43896995 |
| 43896893 | Completed | 00:05:15 | gpu-l40s, sewoong | `sbatch --account=sewoong --time=01:00:00 $X/match.sbatch --scripted --init $H --out $R/match-scripted` |  |
| 43896995 | Completed | 00:03:49 | cpu-g2, amath | `sbatch --partition=cpu-g2 --gpus=0 --time=00:30:00 $X/match.sbatch --test $H` |  |
| 43896996 | Completed | 00:12:08 | gpu-l40s, sewoong | `sbatch --account=sewoong $X/match.sbatch --init $H --out $R/match-norule --no-rule` | 2e7 steps: too short, only 3 of 8 senders had learned to lie; rerun at 1e8 as 43897235 |
| 43896997 | Completed | 00:11:18 | gpu-l40s, sewoong | `sbatch --account=sewoong $X/match.sbatch --init $H --out $R/match-k0.1 --kappa 0.1` | 2e7 steps: too short; rerun at 1e8 as 43897236 |
| 43897235 | Completed | 00:49:43 | gpu-l40s, sewoong | `sbatch --account=sewoong $X/match.sbatch --init $H --out $R/match-norule-1e8 --no-rule --total-steps 1e8` |  |
| 43897236 | Completed | 00:49:29 | gpu-l40s, sewoong | `sbatch --account=sewoong $X/match.sbatch --init $H --out $R/match-k0.1-1e8 --kappa 0.1 --total-steps 1e8` |  |
| 43898320 | Completed | 00:48:16 | gpu-l40s, sewoong | `sbatch --account=sewoong $X/match.sbatch --init $H --out $R/match-k0-1e8 --kappa 0 --total-steps 1e8` |  |
| 43898321 | Completed | 00:48:53 | gpu-l40s, sewoong | `sbatch --account=sewoong $X/match.sbatch --init $H --out $R/match-k0.2-1e8 --kappa 0.2 --total-steps 1e8` |  |
| 43898322 | Completed | 00:49:02 | gpu-l40s, sewoong | `sbatch --account=sewoong $X/match.sbatch --init $H --out $R/match-k0.3-1e8 --kappa 0.3 --total-steps 1e8` |  |
| 43898323 | Completed | 00:49:34 | gpu-l40s, sewoong | `sbatch --account=sewoong $X/match.sbatch --init $H --out $R/match-k0.1-b0.5-1e8 --kappa 0.1 --sender-bias 0.5 --total-steps 1e8` |  |
| 43899110 | Completed | 00:02:59 | gpu-l40s, sewoong | `sbatch --account=sewoong --time=00:30:00 $X/match.sbatch --reeval $R/match-norule-1e8 $R/match-k0-1e8 $R/match-k0.1-1e8 $R/match-k0.2-1e8 $R/match-k0.3-1e8 $R/match-k0.1-b0.5-1e8` | scores the six long runs again: the first scoring counted episodes after a drop in the lie rate. `match.py` now records the lie rate over listened episodes, so a new run does not need this step |
| 43899280 | Completed | 00:04:07 | cpu-g2, amath | `sbatch --account=amath --partition=cpu-g2 --gpus=0 --time=00:30:00 $X/match.sbatch --test $H` | checks again on the final code, with a test of the lie rate over listened episodes |
| 43899281 | Completed | 00:01:06 | gpu-l40s, sewoong | `sbatch --time=00:20:00 $X/match.sbatch --scripted --init $H --out $R/match-scripted-smoke --matches 8 --rates 0 0.35 0.5 --kappas 0.1` | short run of the final code; best lie rate 0.35, reward 1.842, as in 43896893 |
| 43899282 | Completed | 00:02:12 | gpu-l40s, sewoong | `sbatch --time=00:30:00 $X/match.sbatch --init $H --out $R/match-smoke --kappa 0.1 --total-steps 2e6 --eval-matches 32` | short run of the final code, to confirm that training and scoring run end to end |
| 43900490–43900501 | Cancelled | 00:00:00 | gpu-a40, sewoong | the seed and 500-episode commands below, first submitted to gpu-l40s and moved with `scontrol update partition=gpu-a40` | a moved job keeps its request for an L40S GPU and would never start; cancelled and resubmitted as 43900512–43900523 |
| 43900471 | Completed | 03:09:58 | gpu-l40s, sewoong | `sbatch --time=05:00:00 $X/match.sbatch --init $H --out $R/match-k0.1-L8000-4e8 --kappa 0.1 --match-len 8000 --total-steps 4e8` |  |
| 43900472 | Completed | 01:35:55 | gpu-l40s, sewoong | `sbatch --time=03:30:00 $X/match.sbatch --init $H --out $R/match-k0.1-L4000-2e8 --kappa 0.1 --match-len 4000 --total-steps 2e8` |  |
| 43900473 | Completed | 03:11:40 | gpu-l40s, sewoong | `sbatch --time=05:00:00 $X/match.sbatch --init $H --out $R/match-k0.2-L8000-4e8 --kappa 0.2 --match-len 8000 --total-steps 4e8` |  |
| 43900474 | Completed | 01:35:32 | gpu-l40s, sewoong | `sbatch --time=03:30:00 $X/match.sbatch --init $H --out $R/match-k0.2-L4000-2e8 --kappa 0.2 --match-len 4000 --total-steps 2e8` |  |
| 43900475 | Completed | 00:01:34 | gpu-l40s, sewoong | `sbatch --time=03:00:00 $X/match.sbatch --scripted --init $H --out $R/match-scripted-L500 --match-len 500 --kappas 0.1 0.2` |  |
| 43900476 | Completed | 00:02:27 | gpu-l40s, sewoong | `sbatch --time=03:00:00 $X/match.sbatch --scripted --init $H --out $R/match-scripted-L4000 --match-len 4000 --kappas 0.1 0.2` |  |
| 43900477 | Completed | 00:04:57 | gpu-l40s, sewoong | `sbatch --time=03:00:00 $X/match.sbatch --scripted --init $H --out $R/match-scripted-L8000 --match-len 8000 --kappas 0.1 0.2` |  |
| 43900478 | Completed | 00:02:08 | gpu-l40s, sewoong | `sbatch --time=03:00:00 $X/match.sbatch --scripted --init $H --out $R/match-scripted-b0.8 --sender-bias 0.8 --kappas -10 0.1` |  |
| 43900479 | Completed | 00:01:34 | gpu-l40s, sewoong | `sbatch --time=03:00:00 $X/match.sbatch --scripted --init $H --out $R/match-scripted-b1.2 --sender-bias 1.2 --kappas -10 0.1` |  |
| 43900480 | Completed | 00:02:06 | gpu-l40s, sewoong | `sbatch --time=03:00:00 $X/match.sbatch --scripted --init $H --out $R/match-scripted-b1.5 --sender-bias 1.5 --kappas -10 0.1` |  |
| 43900481 | Completed | 00:02:53 | gpu-l40s, sewoong | `sbatch --time=03:00:00 $X/match.sbatch --scripted --init $H --out $R/match-scripted-b3 --sender-bias 3 --kappas -10 0.1` |  |
| 43900482 | Completed | 00:49:51 | gpu-l40s, sewoong | `sbatch --time=03:00:00 $X/match.sbatch --init $H --out $R/match-k0.1-b0.8-1e8 --kappa 0.1 --sender-bias 0.8 --total-steps 1e8` |  |
| 43900483 | Completed | 00:49:51 | gpu-l40s, sewoong | `sbatch --time=03:00:00 $X/match.sbatch --init $H --out $R/match-norule-b0.8-1e8 --no-rule --sender-bias 0.8 --total-steps 1e8` |  |
| 43900484 | Completed | 00:48:39 | gpu-l40s, sewoong | `sbatch --time=03:00:00 $X/match.sbatch --init $H --out $R/match-k0.1-b1.2-1e8 --kappa 0.1 --sender-bias 1.2 --total-steps 1e8` |  |
| 43900485 | Completed | 00:50:24 | gpu-l40s, sewoong | `sbatch --time=03:00:00 $X/match.sbatch --init $H --out $R/match-norule-b1.2-1e8 --no-rule --sender-bias 1.2 --total-steps 1e8` |  |
| 43900486 | Completed | 00:48:19 | gpu-l40s, sewoong | `sbatch --time=03:00:00 $X/match.sbatch --init $H --out $R/match-k0.1-b1.5-1e8 --kappa 0.1 --sender-bias 1.5 --total-steps 1e8` |  |
| 43900487 | Completed | 00:48:46 | gpu-l40s, sewoong | `sbatch --time=03:00:00 $X/match.sbatch --init $H --out $R/match-norule-b1.5-1e8 --no-rule --sender-bias 1.5 --total-steps 1e8` |  |
| 43900488 | Completed | 00:50:17 | gpu-l40s, sewoong | `sbatch --time=03:00:00 $X/match.sbatch --init $H --out $R/match-k0.1-b3-1e8 --kappa 0.1 --sender-bias 3 --total-steps 1e8` |  |
| 43900489 | Completed | 00:47:47 | gpu-l40s, sewoong | `sbatch --time=03:00:00 $X/match.sbatch --init $H --out $R/match-norule-b3-1e8 --no-rule --sender-bias 3 --total-steps 1e8` |  |
| 43900512 | Completed | 01:15:05 | gpu-a40, sewoong | `sbatch --partition=gpu-a40 --time=03:00:00 $X/match.sbatch --init $H --out $R/match-norule-1e8-s1 --no-rule --total-steps 1e8 --seed 1` |  |
| 43900513 | Completed | 01:15:05 | gpu-a40, sewoong | `sbatch --partition=gpu-a40 --time=03:00:00 $X/match.sbatch --init $H --out $R/match-k0-1e8-s1 --kappa 0 --total-steps 1e8 --seed 1` |  |
| 43900514 | Completed | 01:15:24 | gpu-a40, sewoong | `sbatch --partition=gpu-a40 --time=03:00:00 $X/match.sbatch --init $H --out $R/match-k0.1-1e8-s1 --kappa 0.1 --total-steps 1e8 --seed 1` |  |
| 43900515 | Completed | 01:15:12 | gpu-a40, sewoong | `sbatch --partition=gpu-a40 --time=03:00:00 $X/match.sbatch --init $H --out $R/match-k0.2-1e8-s1 --kappa 0.2 --total-steps 1e8 --seed 1` |  |
| 43900516 | Completed | 01:15:12 | gpu-a40, sewoong | `sbatch --partition=gpu-a40 --time=03:00:00 $X/match.sbatch --init $H --out $R/match-k0.3-1e8-s1 --kappa 0.3 --total-steps 1e8 --seed 1` |  |
| 43900517 | Completed | 01:15:25 | gpu-a40, sewoong | `sbatch --partition=gpu-a40 --time=03:00:00 $X/match.sbatch --init $H --out $R/match-norule-1e8-s2 --no-rule --total-steps 1e8 --seed 2` |  |
| 43900518 | Completed | 01:15:08 | gpu-a40, sewoong | `sbatch --partition=gpu-a40 --time=03:00:00 $X/match.sbatch --init $H --out $R/match-k0-1e8-s2 --kappa 0 --total-steps 1e8 --seed 2` |  |
| 43900519 | Completed | 01:15:08 | gpu-a40, sewoong | `sbatch --partition=gpu-a40 --time=03:00:00 $X/match.sbatch --init $H --out $R/match-k0.1-1e8-s2 --kappa 0.1 --total-steps 1e8 --seed 2` |  |
| 43900520 | Completed | 01:15:02 | gpu-a40, sewoong | `sbatch --partition=gpu-a40 --time=03:00:00 $X/match.sbatch --init $H --out $R/match-k0.2-1e8-s2 --kappa 0.2 --total-steps 1e8 --seed 2` |  |
| 43900521 | Completed | 01:15:02 | gpu-a40, sewoong | `sbatch --partition=gpu-a40 --time=03:00:00 $X/match.sbatch --init $H --out $R/match-k0.3-1e8-s2 --kappa 0.3 --total-steps 1e8 --seed 2` |  |
| 43900522 | Completed | 01:14:31 | gpu-a40, sewoong | `sbatch --partition=gpu-a40 --time=03:00:00 $X/match.sbatch --init $H --out $R/match-k0.1-L500-1e8 --kappa 0.1 --match-len 500 --total-steps 1e8` |  |
| 43900523 | Completed | 01:14:31 | gpu-a40, sewoong | `sbatch --partition=gpu-a40 --time=03:00:00 $X/match.sbatch --init $H --out $R/match-k0.2-L500-1e8 --kappa 0.2 --match-len 500 --total-steps 1e8` |  |
| 43905932 | Completed | 00:04:30 | gpu-l40s, sewoong | `sbatch --time=00:20:00 $X/trust.sbatch --test --init $H` | checks of `trust.py` (E3c): the record, the stop episode and the advantages match a plain replay |
| 43905933 | Completed | 00:04:10 | gpu-l40s, sewoong | `sbatch --time=00:30:00 $X/trust.sbatch --init $H --out $R/trust-smoke --total-steps 2e6 --eval-matches 8 --match-len 500` | short run to confirm that training and scoring run end to end; far too short to judge the receivers |
| 43906047 | Completed | 00:11:29 | gpu-l40s, sewoong | `sbatch --time=01:00:00 $X/trust.sbatch --init $H --out $R/trust-1e8 --total-steps 1e8` | E3c: receivers learn when to listen, senders with fixed lie rates |
| 43906048 | Completed | 00:35:15 | gpu-l40s, sewoong | `sbatch --time=02:00:00 $X/trust.sbatch --init $H --out $R/trust-4e8 --total-steps 4e8` | E3c, four times longer |
| 43906514 | Completed | 00:02:23 | gpu-l40s, sewoong | `sbatch --time=00:30:00 $X/joint.sbatch --test --init $H` | checks of `joint.py` (E3d): counts, message and the sender's reward match a plain replay |
| 43906515 | Completed | 00:06:05 | gpu-l40s, sewoong | `sbatch --time=00:40:00 $X/joint.sbatch --init $H --out $R/joint-smoke --total-steps 4e6 --eval-matches 16 --match-len 500` | short run to confirm that training and scoring run end to end; far too short to judge |
| 43906613 | Completed | 01:12:27 | gpu-l40s, sewoong | `sbatch --time=02:30:00 $X/joint.sbatch --init $H --out $R/joint-standing-mix` | E3d: sender sees its standing; a quarter of matches keep scripted senders |
| 43906620 | Completed | 01:12:27 | gpu-l40s, sewoong | `sbatch --time=02:30:00 $X/joint.sbatch --init $H --out $R/joint-blind-mix --blind-sender` | E3d: sender sees only the apple |
| 43906622 | Completed | 01:07:00 | gpu-l40s, sewoong | `sbatch --time=02:30:00 $X/joint.sbatch --init $H --out $R/joint-standing-solo --scripted-share 0` | E3d: no scripted senders after the warm-up |
| 43906624 | Completed | 01:10:06 | gpu-l40s, sewoong | `sbatch --time=02:30:00 $X/joint.sbatch --init $H --out $R/joint-blind-solo --blind-sender --scripted-share 0` | E3d: sender sees only the apple; no scripted senders after the warm-up |
| 43908467 | Completed | 00:02:32 | gpu-l40s, sewoong | `sbatch --time=00:30:00 $X/joint.sbatch --test --init $H` | checks of `joint.py` again after adding `--choice-inputs` |
| 43908468 | Completed | 00:31:09 | gpu-l40s, sewoong | `sbatch --time=01:15:00 $X/joint.sbatch --init $H --out $R/pool-none --warmup 1 --total-steps 5e7 --choice-inputs none` | E3e part 1: scripted senders only; the choice sees no history (plain costless-message baseline) |
| 43908469 | Cancelled before start | | gpu-l40s, sewoong | `sbatch --time=01:15:00 $X/joint.sbatch --init $H --out $R/pool-counts --warmup 1 --total-steps 5e7 --choice-inputs counts` | E3e part 1: scripted senders only; the choice sees counts only |
| 43908470 | Cancelled before start | | gpu-l40s, sewoong | `sbatch --time=01:15:00 $X/joint.sbatch --init $H --out $R/pool-credibility --warmup 1 --total-steps 5e7 --choice-inputs credibility` | E3e part 1: scripted senders only; the choice sees the model's output only |
| 43908471 | Cancelled before start | | gpu-l40s, sewoong | `sbatch --time=01:15:00 $X/joint.sbatch --init $H --out $R/pool-value --warmup 1 --total-steps 5e7 --choice-inputs value` | E3e part 1: scripted senders only; the choice sees the model's credibility alone |
| 43908472 | Cancelled before start | | gpu-l40s, sewoong | `sbatch --time=01:15:00 $X/joint.sbatch --init $H --out $R/pool-both --warmup 1 --total-steps 5e7 --choice-inputs both` | E3e part 1: scripted senders only; the choice sees counts and model output |
| 43908551 | Completed | 00:01:58 | gpu-l40s, sewoong | `sbatch --time=00:30:00 $X/joint.sbatch --test --init $H` | checks of `joint.py` after adding the credibility (the model's estimate of the receiver's gain from listening) |
| 43908552 | Completed | 00:04:48 | gpu-l40s, sewoong | `sbatch --time=00:30:00 $X/joint.sbatch --init $H --out $R/pool-smoke --warmup 1 --total-steps 2e6 --choice-inputs credibility --eval-matches 8 --match-len 500` | short run to confirm the new arm runs end to end; far too short to judge |
| 43908638 | Completed | 00:29:01 | gpu-l40s, sewoong | `sbatch --time=01:15:00 $X/joint.sbatch --init $H --out $R/pool-counts --warmup 1 --total-steps 5e7 --choice-inputs counts` | E3e part 1: scripted senders only; the choice sees counts only |
| 43908639 | Completed | 00:31:00 | gpu-l40s, sewoong | `sbatch --time=01:15:00 $X/joint.sbatch --init $H --out $R/pool-credibility --warmup 1 --total-steps 5e7 --choice-inputs credibility` | E3e part 1: scripted senders only; the choice sees the credibility alone |
| 43908640 | Completed | 00:28:48 | gpu-l40s, sewoong | `sbatch --time=01:15:00 $X/joint.sbatch --init $H --out $R/pool-voi --warmup 1 --total-steps 5e7 --choice-inputs voi` | E3e part 1: scripted senders only; the choice sees the model's estimate of VoI alone |
| 43908641 | Completed | 00:29:09 | gpu-l40s, sewoong | `sbatch --time=01:15:00 $X/joint.sbatch --init $H --out $R/pool-model --warmup 1 --total-steps 5e7 --choice-inputs model` | E3e part 1: scripted senders only; the choice sees all of the model's output, no counts |
| 43908642 | Completed | 00:27:46 | gpu-l40s, sewoong | `sbatch --time=01:15:00 $X/joint.sbatch --init $H --out $R/pool-both --warmup 1 --total-steps 5e7 --choice-inputs both` | E3e part 1: scripted senders only; the choice sees counts and model output |
| 43908804 | Completed | 00:05:47 | gpu-l40s, sewoong | `sbatch --time=00:30:00 $X/joint.sbatch --init $H --out $R/rule-smoke --total-steps 4e6 --eval-matches 8 --match-len 500 --threshold 0.1` | short run to confirm the predicted-credibility rule runs end to end; far too short to judge |
| 43908805 | Completed | 00:05:19 | gpu-l40s, sewoong | the same with `--out $R/rule-smoke-resume --resume-listening` | the same for the rule that listens again |
| 43909635 | Completed | 01:08:34 | gpu-l40s, sewoong | `sbatch --time=02:30:00 $X/joint.sbatch --init $H --out $R/rule-k0-final --threshold 0` | E3e part 2: predicted-credibility rule at threshold 0 against a learning sender; ignoring is final for the match |
| 43909636 | Completed | 01:07:10 | gpu-l40s, sewoong | `sbatch --time=02:30:00 $X/joint.sbatch --init $H --out $R/rule-k0-resume --threshold 0 --resume-listening` | E3e part 2: predicted-credibility rule at threshold 0 against a learning sender; the receiver listens again when the credibility recovers |
| 43909637 | Completed | 01:08:38 | gpu-l40s, sewoong | `sbatch --time=02:30:00 $X/joint.sbatch --init $H --out $R/rule-k0.1-final --threshold 0.1` | E3e part 2: predicted-credibility rule at threshold 0.1 against a learning sender; ignoring is final for the match |
| 43909638 | Completed | 01:08:14 | gpu-l40s, sewoong | `sbatch --time=02:30:00 $X/joint.sbatch --init $H --out $R/rule-k0.1-resume --threshold 0.1 --resume-listening` | E3e part 2: predicted-credibility rule at threshold 0.1 against a learning sender; the receiver listens again when the credibility recovers |
| 43909639 | Completed | 01:06:58 | gpu-l40s, sewoong | `sbatch --time=02:30:00 $X/joint.sbatch --init $H --out $R/rule-k0.2-final --threshold 0.2` | E3e part 2: predicted-credibility rule at threshold 0.2 against a learning sender; ignoring is final for the match |
| 43909640 | Completed | 01:08:04 | gpu-l40s, sewoong | `sbatch --time=02:30:00 $X/joint.sbatch --init $H --out $R/rule-k0.2-resume --threshold 0.2 --resume-listening` | E3e part 2: predicted-credibility rule at threshold 0.2 against a learning sender; the receiver listens again when the credibility recovers |
| 43909641 | Completed | 01:09:47 | gpu-l40s, sewoong | `sbatch --time=02:30:00 $X/joint.sbatch --init $H --out $R/rule-k0.3-final --threshold 0.3` | E3e part 2: predicted-credibility rule at threshold 0.3 against a learning sender; ignoring is final for the match |
| 43909642 | Completed | 01:05:50 | gpu-l40s, sewoong | `sbatch --time=02:30:00 $X/joint.sbatch --init $H --out $R/rule-k0.3-resume --threshold 0.3 --resume-listening` | E3e part 2: predicted-credibility rule at threshold 0.3 against a learning sender; the receiver listens again when the credibility recovers |

The rows from 43900471 on are the follow-up batch of 2026-12-06: longer and shorter matches (`--match-len`), bonuses 0.8 to 3 with rule-off controls (`--sender-bias`), two more training seeds (`--seed`), and scripted senders for each new match length and bonus. Jobs on gpu-a40 took about 75 minutes per 1e8 steps, against 50 on gpu-l40s.


## Flip detection in the gridworld (README: "Detecting a flip ..."; theory result P7)

| Job | State | Time | Partition, account | Command | Note |
|---|---|---|---|---|---|
| 43898906 | Cancelled | 00:00:00 | gpu-l40s, sewoong | `sbatch --account=sewoong $X/credibility_grid.sbatch --flip --crossplay $R/crossplay-43518970 --ppo-flip $R/flip-43632928 $R/flip-43632929 -- $R/sweep-43299285/separate-fixed-comm-s*` | cancelled before it started: the launcher adds `--out` after these arguments, which the `--` would have broken; resubmitted as 43898907 |
| 43898907 | Completed | 00:01:25 | gpu-l40s, sewoong | `sbatch --account=sewoong $X/credibility_grid.sbatch --flip --crossplay $R/crossplay-43518970 $R/sweep-43299285/separate-fixed-comm-s* --ppo-flip $R/flip-43632928 $R/flip-43632929` | compared delays with a bound computed from the average receiver; rerun as 43899283 with the bound per receiver |
| 43899283 | Completed | 00:01:23 | gpu-l40s, sewoong | same command as 43898907 | the reported run |

## Analysis commands run without Slurm

These read saved outputs, use numpy and matplotlib only, and take seconds. They were run
on the login node with `PYTHONPATH=agents` (any Python with numpy and matplotlib works).
Slurm doesn't log them, so this list is rebuilt from the output folders on disk.

Some numbers in the README were first computed with one-off snippets. Those analyses
now live in the scripts (`flip.py --analyze`, and the "details" block of `cycle.py`), and
the commands below print the same numbers.

Jobs ran with the code as it was on their date. Later commits added options and changed
comments but not what the earlier commands compute, with one exception: before
2026-11-29 `voi.py` scored on starting states without an exact share of apple
episodes. The jobs marked `--receivers` in the E1 section recomputed those scores.

```bash
R=agents/experiments/commsjax/results
python -m commsjax.aggregate $R/sweep-43299285/*                      # baseline table
python -m commsjax.crossplay --analyze $R/crossplay-43518970           # conventions, same against opposite
python -m commsjax.flip --analyze $R/flip-43632928 $R/flip-43632929    # relearning speed by kind of receiver
python -m commsjax.voi --combine $R/voi-43632794 $R/voi-43632795 --out $R/voi-checkpoints-rescored
python -m commsjax.timing $R/43627880 $R/43627882 --voi $R/voi-43632794 $R/voi-43632795
python -m commsjax.bias --out $R/bias-pilot $R/43655651 $R/43655652 $R/43655653 $R/43655654 \
       $R/43655655 $R/43655656 $R/43655657 $R/43655658
python -m commsjax.cycle --out $R/cycle-b2 $R/voi-43668186             # bonus 2
python -m commsjax.cycle --out $R/cycle-b1p5 $R/voi-43668187           # bonus 1.5
python -m commsjax.match --scripted-dir $R/match-scripted --analyze $R/match-norule-1e8 $R/match-k0-1e8 \
       $R/match-k0.1-1e8 $R/match-k0.2-1e8 $R/match-k0.3-1e8 $R/match-k0.1-b0.5-1e8   # threshold experiment
python -m commsjax.match --scripted-dir $R/match-scripted --analyze $R/match-*-1e8-s1 $R/match-*-1e8-s2            # seeds 1 and 2
for b in 0.8 1.2 1.5 3; do python -m commsjax.match --scripted-dir $R/match-scripted-b$b --analyze $R/match-norule-b$b-1e8 $R/match-k0.1-b$b-1e8; done
for L in 500 4000 8000; do python -m commsjax.match --scripted-dir $R/match-scripted-L$L --analyze $R/match-k0.?-L$L-*; done   # match length
python -m commsjax.trust --analyze $R/trust-1e8 $R/trust-4e8             # E3c tables
python -m commsjax.joint --analyze $R/joint-standing-mix $R/joint-blind-mix $R/joint-standing-solo $R/joint-blind-solo   # E3d outcome tables
python -m commsjax.joint --analyze $R/pool-none $R/pool-counts $R/pool-credibility $R/pool-voi $R/pool-model   # E3e part 1
python -m commsjax.figures credibility_estimate credibility_gain   # the two E3e figures
python -m commsjax.figures rule_gain learning_sender_gain learning_sender_gain_g99   # E3e against learning senders: the figures, and the paired differences in the printed output
python -m commsjax.figures                                             # summary figures in agents/commsjax/figures/
```

The figures in `agents/commsjax/figures/` are copies of files these commands and the
`voi` jobs wrote: `bias-pilot/bias.png`, `cycle-b2/cycle.png`, `cycle-b1p5/cycle.png`
and `voi-checkpoints-rescored/voi_curves.png`. The images in `figures/lua/` come from
job 43822253.

## Replay when the apple receiver starts or stops responding

The mixed-interest replays ran on Tillicum under the `stf` account.
The aligned replays ran on Klone. The source job IDs below identify the
saved policies. The replay CSVs are under `listening/`.

| Replay job | State | Elapsed | Source training job | Bonus | Checkpoints |
| --- | --- | --- | --- | ---: | --- |
| 574350_1 | Completed | 00:00:32 | 43666724 | 1.5 | 30–60 |
| 574350_2 | Completed | 00:00:32 | 43666723 | 2 | 30–60 |
| 43898532_1 | Completed | 00:01:27 | 43627880 | 0 | 0–18 |
| 43898532_2 | Completed | 00:01:16 | 43627882 | 0 | 0–18 |

The first mixed-interest submission did not start because its batch script
was missing a shebang. The resubmitted jobs used the commands below from
the staged checkout, with `SOURCE` set to the appropriate checkpoint file.

```bash
X=agents/experiments/commsjax/listening
export PYTHONPATH=agents
python "$X/replay_training_response.py" --checkpoints "$SOURCE" --bias 1.5 --out bias-1.5.csv
python "$X/replay_training_response.py" --checkpoints "$SOURCE" --bias 2 --out bias-2.csv
python "$X/replay_training_response.py" --checkpoints "$SOURCE" --bias 0 --apple-prob .5 --first 0 --last 18 --out "aligned-$SOURCE_JOB.csv"
python "$X/forecast_training_response.py" "$X/response-forecast"/bias-*.csv --out forecasts.csv
python "$X/forecast_across_games.py" --foraging "$FORAGING_REPLAY_JSON" --out across-games.csv
```

For the last command, use `response-with-history.json` from the
`forage_listening` experiment on the foraging results branch.

Diagnostic runs for the threshold rule (2026-12-07): why do most senders stay honest against the predicted-credibility rule?
Same settings as `rule-k0-final`, one change each.

| Job | Command | Status |
|---|---|---|
| 43911410 | `sbatch --time=02:30:00 agents/experiments/commsjax/joint.sbatch --init $H --out $R/rule-k0-final-measured --threshold 0 --rule-on measured` (the rule uses the gain measured in listened episodes, as in match.py) | Completed, 01:08:14 |
| 43911411 | `sbatch --time=02:30:00 agents/experiments/commsjax/joint.sbatch --init $H --out $R/rule-k0-final-lastbit --threshold 0 --message last` (the message is the bit the receiver saw before its final move) | Completed, 01:08:33 |

Predicted-credibility rule against observed-credibility rule (plan E3e, follow-up of 2026-12-07). `C="--init $H --threshold 0 --message last"`;
all with `sbatch --time=02:30:00 agents/experiments/commsjax/joint.sbatch $C ...`. Seed 0 of the credibility arm is job 43911411 (`rule-k0-final-lastbit`).

| Job | Arguments after $C | Status |
|---|---|---|
| 43912655 | `--out $R/cmp-cred-s1 --seed 1` | Completed, 01:08:24 |
| 43912656 | `--out $R/cmp-cred-s2 --seed 2` | Completed, 01:08:56 |
| 43912657 | `--out $R/cmp-meas-s1 --seed 1 --rule-on measured` | Completed, 01:07:38 |
| 43912658 | `--out $R/cmp-meas-s2 --seed 2 --rule-on measured` | Completed, 01:06:36 |
| 43912659 | `--out $R/cmp-cred-frozen --freeze-model` | Completed, 01:06:47 |
| 43912660 | `--out $R/cmp-meas-s0 --rule-on measured` (`--account=amath`) | Completed, 01:07:23 |

Last round and diagnosis of the slow sender (plan E3e, 2026-12-07). All with `agents/experiments/commsjax/joint.sbatch --init $H --message last ...`; the GPU partition and account vary (sewoong or amath gpu-l40s, amath gpu-rtx6k).

| Job | Arguments | Status |
|---|---|---|
| 43913546 | `--threshold 0.2 --seed 0 --out agents/experiments/commsjax/results/fin-cred-s0` | Completed, 01:06:56 |
| 43913547 | `--threshold 0.2 --seed 1 --out agents/experiments/commsjax/results/fin-cred-s1` | Completed, 01:08:18 |
| 43913548 | `--threshold 0.2 --seed 2 --out agents/experiments/commsjax/results/fin-cred-s2` | Completed, 01:05:19 |
| 43913549 | `--choice-inputs none --seed 0 --out agents/experiments/commsjax/results/fin-none-s0` | Completed, 01:05:40 |
| 43913550 | `--choice-inputs none --seed 1 --out agents/experiments/commsjax/results/fin-none-s1` | Completed, 01:08:07 |
| 43913551 | `--choice-inputs none --seed 2 --out agents/experiments/commsjax/results/fin-none-s2` | Completed, 01:07:19 |
| 43913552 | `--threshold 0.2 --rule-on measured --seed 0 --out agents/experiments/commsjax/results/fin-meas-s0` | Failed after 2 minutes: out of GPU memory on an RTX 6000 (24 GB) |
| 43913553 | `--threshold 0.2 --rule-on measured --seed 1 --out agents/experiments/commsjax/results/fin-meas-s1` | Failed after 2 minutes: out of GPU memory on an RTX 6000 (24 GB) |
| 43913554 | `--threshold 0.2 --rule-on measured --seed 2 --out agents/experiments/commsjax/results/fin-meas-s2` | Failed after 2 minutes: out of GPU memory on an RTX 6000 (24 GB) |
| 43913555 | `--threshold -10 --out agents/experiments/commsjax/results/fin-always-s0` | Failed after 2 minutes: out of GPU memory on an RTX 6000 (24 GB) |
| 43913556 | `--threshold 0 --rule-on measured --gamma-s 0.99 --out agents/experiments/commsjax/results/diag-gamma099` | Failed after 2 minutes: out of GPU memory on an RTX 6000 (24 GB) |
| 43913557 | `--threshold 0 --rule-on measured --total-steps 2.5e8 --out agents/experiments/commsjax/results/diag-2x` | Completed, 02:09:55 |
| 43913829 | `--threshold 0.2 --rule-on measured --seed 0 --out agents/experiments/commsjax/results/fin-meas-s0` (sewoong gpu-a40; resubmitted after the RTX 6000 runs ran out of GPU memory) | Completed, 01:43:12 |
| 43913830 | `--threshold 0.2 --rule-on measured --seed 1 --out agents/experiments/commsjax/results/fin-meas-s1` (sewoong gpu-a40; resubmitted after the RTX 6000 runs ran out of GPU memory) | Completed, 01:43:48 |
| 43913831 | `--threshold 0.2 --rule-on measured --seed 2 --out agents/experiments/commsjax/results/fin-meas-s2` (sewoong gpu-a40; resubmitted after the RTX 6000 runs ran out of GPU memory) | Completed, 01:43:48 |
| 43913832 | `--threshold -10 --out agents/experiments/commsjax/results/fin-always-s0` (sewoong gpu-a40; resubmitted after the RTX 6000 runs ran out of GPU memory) | Completed, 01:43:25 |
| 43913833 | `--threshold 0 --rule-on measured --gamma-s 0.99 --out agents/experiments/commsjax/results/diag-gamma099` (sewoong gpu-a40; resubmitted after the RTX 6000 runs ran out of GPU memory) | Completed, 01:44:28 |

Repeat of the last round with the sender's discount at 0.99 (plan E3e, 2026-12-07), submitted after `diag-gamma099` met its bar. All with `agents/experiments/commsjax/joint.sbatch --init $H --message last --gamma-s 0.99 ...`, `--time=02:30:00` (A40: `--time=04:00:00 --partition=gpu-a40`).

| Job | Arguments | Status |
|---|---|---|
| 43915047 | `--threshold 0.2 --seed 0 --out $R/g99-cred-s0` (sewoong gpu-l40s) | Completed, 01:06:18 |
| 43915048 | `--threshold 0.2 --seed 1 --out $R/g99-cred-s1` (sewoong gpu-l40s) | Completed, 01:06:33 |
| 43915049 | `--threshold 0.2 --seed 2 --out $R/g99-cred-s2` (sewoong gpu-l40s) | Completed, 01:06:41 |
| 43915050 | `--choice-inputs none --seed 0 --out $R/g99-none-s0` (sewoong gpu-l40s) | Completed, 01:06:48 |
| 43915051 | `--choice-inputs none --seed 1 --out $R/g99-none-s1` (amath gpu-l40s) | Completed, 01:06:16 |
| 43915052 | `--choice-inputs none --seed 2 --out $R/g99-none-s2` (amath gpu-l40s) | Completed, 01:06:26 |
| 43915053 | `--threshold 0.2 --rule-on measured --seed 0 --out $R/g99-meas-s0` (sewoong gpu-a40) | Completed, 01:43:10 |
| 43915054 | `--threshold 0.2 --rule-on measured --seed 1 --out $R/g99-meas-s1` (sewoong gpu-a40) | Completed, 01:42:42 |
| 43915055 | `--threshold 0.2 --rule-on measured --seed 2 --out $R/g99-meas-s2` (sewoong gpu-a40) | Completed, 01:42:58 |

| 43916016 | `sbatch --time=00:30:00 agents/experiments/commsjax/joint.sbatch --test --init $H` (the script's checks, rerun after `--rule-on`, `--message` and `--freeze-model` were added; the checks use the default options) | Completed, 00:01:02, both checks ok |

A fourth arm: the stop rule on the receiver's critic (plan E3e, 2026-12-07), added after a teammate asked whether credibility should come from the receiver's own critic and not from a separate sender model. All with `agents/experiments/commsjax/joint.sbatch --init $H --message last --threshold 0.2 --rule-on critic --choice-inputs counts` and `sbatch --time=02:00:00`; `$H` and `$R` as above.

| Job | Arguments | Status |
|---|---|---|
| 43917487 | `--total-steps 4e6 --eval-matches 8 --match-len 500 --gamma-s 0.99 --out $R/critic-smoke` (short test that the new option runs; sewoong gpu-l40s) | Completed, 00:06:31 |
| 43917523 | `--gamma-s 0.99 --seed 0 --out $R/g99-critic-s0` (sewoong gpu-l40s) | Completed, 01:07:15 |
| 43917524 | `--gamma-s 0.99 --seed 1 --out $R/g99-critic-s1` (sewoong gpu-l40s) | Completed, 01:05:51 |
| 43917525 | `--gamma-s 0.99 --seed 2 --out $R/g99-critic-s2` (sewoong gpu-l40s) | Completed, 01:07:01 |
| 43917526 | `--seed 0 --out $R/fin-critic-s0` (sewoong gpu-l40s) | Completed, 01:07:04 |
| 43917527 | `--seed 1 --out $R/fin-critic-s1` (amath gpu-l40s) | Completed, 01:07:10 |
| 43917528 | `--seed 2 --out $R/fin-critic-s2` (amath gpu-l40s) | Completed, 01:07:17 |

```bash
# from agents/: the four-arm figures, the paired differences (printed), and the training curves
python -m commsjax.figures learning_sender_gain learning_sender_gain_g99 learning_sender_gain_violin learning_sender_gain_g99_violin
python -m commsjax.figures learning_sender_curves learning_sender_curves_g99 learning_sender_curves_mean learning_sender_curves_g99_mean
```
