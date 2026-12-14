#!/bin/bash
#SBATCH --job-name=sleep-ddp-gpu
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --nodelist=haskell
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=results/logs/%x_%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

module purge
module load pytorch/2.8.0

DATA_DIR=${DATA_DIR:-data/processed}
EPOCHS=${EPOCHS:-10}
BATCH_SIZE=${BATCH_SIZE:-64}
LR=${LR:-0.001}
SEED=${SEED:-42}
RUN=${RUN:-ddp_gpu_${SLURM_JOB_ID}}
SCALE_LR=${SCALE_LR:-0}
RESULTS=${RESULTS:-results/results.csv}
BASELINE_TRAIN_TIME=${BASELINE_TRAIN_TIME:-}
GPUS=${GPUS:-1}

if (( GPUS < 1 || GPUS > 2 )); then
    echo "GPUS must be 1 or 2 on haskell" >&2
    exit 2
fi

if (( GPUS == 1 )); then
    BASELINE_TRAIN_TIME=
elif [[ -z "$BASELINE_TRAIN_TIME" ]]; then
    echo "BASELINE_TRAIN_TIME is required for a multi-GPU run" >&2
    exit 2
fi

export PYTHONUNBUFFERED=1
export NCCL_P2P_DISABLE=1
export DDP_ALLOCATED_CPUS_PER_NODE=2
export DDP_MEMORY_PER_NODE_GB=24
export DDP_GPUS_PER_NODE="$GPUS"

ARGS=(--data "$DATA_DIR" --epochs "$EPOCHS" --batch-size "$BATCH_SIZE"
      --lr "$LR" --threads 1 --seed "$SEED" --run-name "$RUN"
      --results "$RESULTS"
      --device cuda --backend nccl)
if [[ -n "$BASELINE_TRAIN_TIME" ]]; then
    ARGS+=(--baseline-train-time "$BASELINE_TRAIN_TIME")
fi
if [[ "$SCALE_LR" == "1" ]]; then
    ARGS+=(--scale-lr)
fi

echo "DDP GPU job $SLURM_JOB_ID on $SLURM_NODELIST: $GPUS GPU(s), global batch=$BATCH_SIZE"
srun torch-exec torchrun --standalone --nproc_per_node="$GPUS" \
    -m src.train_ddp "${ARGS[@]}"
