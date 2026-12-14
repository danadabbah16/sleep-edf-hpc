#!/bin/bash
#SBATCH --job-name=jinin-preprocess-multichannel
#SBATCH --output=results/jinin/inputs/%x_%j.out
#SBATCH --time=00:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
VENV=${VENV:-$HOME/venvs/hypnoscale}
source "$VENV/bin/activate"
export PYTHONUNBUFFERED=1

echo "Job $SLURM_JOB_ID on $(hostname) with $SLURM_CPUS_PER_TASK CPU(s)"
echo "Commit: $(git rev-parse HEAD)"
python -m src.eeg_inputs
