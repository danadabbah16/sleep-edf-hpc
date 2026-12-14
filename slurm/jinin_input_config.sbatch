#!/bin/bash
#SBATCH --job-name=jinin-input-config
#SBATCH --output=results/jinin/input_config/%x_%A_%a.out
#SBATCH --array=0-4
#SBATCH --time=01:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
VENV=${VENV:-$HOME/venvs/hypnoscale}
source "$VENV/bin/activate"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

# one task per config and seed with configs A to E repeated for each seed
# the student limit is 8 submitted jobs so tasks 5-9 and 10-14 go in later runs
CONFIG_NAMES=(A B C D E)
CONFIG_CHANNELS=("Fpz-Cz" "Fpz-Cz Pz-Oz" "Fpz-Cz Pz-Oz EOG" "Fpz-Cz" "Fpz-Cz Pz-Oz EOG")
CONFIG_CONTEXTS=(1 1 1 3 3)
SEEDS=(42 43 44)

CONFIG_INDEX=$((SLURM_ARRAY_TASK_ID % ${#CONFIG_NAMES[@]}))
SEED_INDEX=$((SLURM_ARRAY_TASK_ID / ${#CONFIG_NAMES[@]}))
CONFIG=${CONFIG_NAMES[$CONFIG_INDEX]}
SEED=${SEEDS[$SEED_INDEX]}

echo "Job $SLURM_JOB_ID task $SLURM_ARRAY_TASK_ID on $(hostname) with $SLURM_CPUS_PER_TASK CPU(s)"
echo "Commit: $(git rev-parse HEAD)"
# the channels have no quotes so each one becomes its own argument
python -m src.train_input_config \
    --channels ${CONFIG_CHANNELS[$CONFIG_INDEX]} \
    --context "${CONFIG_CONTEXTS[$CONFIG_INDEX]}" \
    --seed "$SEED" \
    --threads "$SLURM_CPUS_PER_TASK" \
    --run-name "${CONFIG}_seed${SEED}"
