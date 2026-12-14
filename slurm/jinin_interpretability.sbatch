#!/bin/bash
#SBATCH --job-name=jinin-interpretability
#SBATCH --output=results/jinin/interpretability/%x_%j.out
#SBATCH --time=00:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
VENV=${VENV:-$HOME/venvs/hypnoscale}
source "$VENV/bin/activate"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MPLBACKEND=Agg
RUNS=${RUNS:-A_seed42}

echo "Job $SLURM_JOB_ID on $(hostname) with $SLURM_CPUS_PER_TASK CPU(s)"
echo "Commit: $(git rev-parse HEAD)"
for RUN in $RUNS; do
    python -m src.interpretability --run "$RUN"
done
