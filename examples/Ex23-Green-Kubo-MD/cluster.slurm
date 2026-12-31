#!/bin/bash
# All runs of Example 23 on a cluster with Slurm, 16 cores for each: sbatch cluster.slurm [small|paper]
# Adapt these lines and the environment. A run that reaches the time limit goes on when you send it again.
# Run "./run.sh test" once before, so that the runs do not all build the plugin.
#SBATCH --job-name=green-kubo
#SBATCH --array=0-14
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --cpus-per-task=1
#SBATCH --time=24:00:00
set -euo pipefail

layouts=(aligned none staggered)
cd "$SLURM_SUBMIT_DIR"
CORES=$SLURM_NTASKS ./run.sh "${1:-small}" "${layouts[$((SLURM_ARRAY_TASK_ID%3))]}" $((SLURM_ARRAY_TASK_ID/3 + 1))
