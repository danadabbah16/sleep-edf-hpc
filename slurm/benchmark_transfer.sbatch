#!/bin/bash
#SBATCH --job-name=transfer-benchmark
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=results/logs/%x_%j.out
#SBATCH --error=results/logs/%x_%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

module purge
module load pytorch/2.8.0
mkdir -p results/logs

srun --ntasks=1 --cpus-per-task=2 apptainer exec --nv "$PYTORCH_GPU_SIF" bash -lc '
  cd "$SLURM_SUBMIT_DIR"
  python -m src.benchmark_transfer --data data/processed --repeats 5
'
