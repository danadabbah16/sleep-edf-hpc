#!/bin/bash
#SBATCH --job-name=jinin-sleep-eval
#SBATCH --output=results/jinin/eval/%x_%j.out
#SBATCH --time=00:10:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
VENV=${VENV:-$HOME/venvs/hypnoscale}
source "$VENV/bin/activate"
export PYTHONUNBUFFERED=1
export MPLBACKEND=Agg

echo "Job $SLURM_JOB_ID on $(hostname) with $SLURM_CPUS_PER_TASK CPU(s)"
echo "Commit: $(git rev-parse HEAD)"
python -m src.sleep_eval
