# Distributed training and scaling

Owner: Nikita (Distributed Lead). Code: `src/train_ddp.py`, `slurm/ddp_*.sbatch`.

This note describes the PyTorch DistributedDataParallel (DDP) implementation,
how to run the scaling experiments, and how to use their measured results to
plan a larger EuroHPC allocation. The DDP entry point is separate from
`src/train.py`; single-process runs are unchanged.

## Summary

- DDP supports CPU with Gloo and CUDA with NCCL.
- CPU templates cover 1, 2 and 4 workers on one node, and 2 or 4 workers across
  two nodes.
- The default is strong scaling: `--batch-size 64` is the global batch, divided
  evenly among workers.
- The script records elapsed training time, speedup, parallel efficiency,
  throughput, validation/test metrics, communication estimates, and requested
  CPU, memory, and GPU resources.
- The SciTech cluster was checked from its `rust` login host on 2026-11-24.
  CPU/Gloo scaling, two-node launches, and a one-GPU CUDA run have since been
  measured. Multi-GPU NCCL validation remains pending: a two-GPU run was
  blocked by the cluster's `QOSMaxGRESPerUser` limit.

## Cluster environment

The following inventory comes from `hostname`, `sinfo -o "%P %G %N"`, and
`module avail pytorch` on the cluster login shell:

| Node | Partitions | CPUs | Memory (MB) | GPUs |
|---|---|---:|---:|---|
| `fortran` | `cpu`, `gpu`, `interactive` | 512 | 756000 | 2 x `rtx6000bb` |
| `haskell` | `cpu`, `gpu`, `interactive` | 512 | 406528 | 2 x `rtx6000ada` |
| `julia` | `cpu`, `gpu`, `interactive` | 512 | 515002 | 1 x `rtx6000bb` |

The CPU partition reports all three nodes, 1536 CPUs total, `MaxNodes=UNLIMITED`,
and `MaxTime=7-00:00:00`. These are partition settings; account or QoS policy
may still constrain an individual user's job.

The `pytorch/2.8.0` module provides a CUDA 12.8 Apptainer container, sets
`PYTORCH_GPU_SIF`, and documents the `torch-exec` wrapper. It is intended for
GPU nodes. Its instructions specifically require `NCCL_P2P_DISABLE=1` for
multi-GPU DDP on `haskell`. The module list also included
`PyTorch/2.1.2-foss-2023a`; its CPU/GPU support has not been checked.

## Terms used in this note

| Term | Meaning |
|---|---|
| Worker / rank | One training process. Each process has a rank from 0 to `world_size - 1`. |
| World size | Total number of DDP training processes, possibly across multiple nodes. |
| DDP | PyTorch DistributedDataParallel; synchronizes model gradients between workers during training. |
| Gloo | PyTorch distributed backend used here for CPU training. |
| NCCL | NVIDIA's collective-communication backend used here for CUDA training. |
| Strong scaling | Keep the total dataset and global batch fixed while increasing workers. |
| Speedup | One-worker training time divided by the parallel training time. |
| Efficiency | Speedup divided by the number of workers. Ideal efficiency is 1.0 (100%). |
| Communication fraction | Estimated synchronization time divided by the measured backward-pass time in a short benchmark. |
| EuroHPC | European high-performance computing resources; a larger target allocation than the project cluster. |

## Implementation

`src/train_ddp.py` reads rank and world-size values from the process environment
provided by Slurm. For multi-node runs it uses the first hostname in
`SLURM_JOB_NODELIST` as the rendezvous address, unless `MASTER_ADDR` is already
set. `MASTER_PORT` defaults to 29500.
The two-node CPU template places one rank per node for two workers and two
ranks per node for four workers.

Training data is sharded using `DistributedSampler`; `set_epoch` reshuffles the
shards for each epoch. Each worker loads its own copy of each dataset split into
memory, so request sufficient memory per task. The current dataset implementation
loads the full split rather than streaming batches from disk.

The global batch size must be divisible by the number of workers. With the
default global batch of 64, each rank gets a local batch of 64, 32, or 16 for
1, 2, or 4 workers respectively. The default learning rate stays at 0.001.
`--scale-lr` is an optional weak-scaling variant that multiplies the learning
rate by the worker count; do not mix it with the default strong-scaling results.

Each rank uses seed `seed + rank`. Rank 0 evaluates the model, saves the best
checkpoint, and writes the result row. The CSV row includes the worker and node
counts, time, speedup, efficiency, throughput, accuracy, macro F1,
communication estimate, CPUs per task, allocated CPUs per node, memory per
node, and GPUs per node.

## Measuring communication

Before training, the script warms up and compares ten backward passes with DDP
gradient synchronization disabled (`no_sync`) against ten normal DDP backward
passes. It records the slowest rank's average time for each group. Their
difference is stored as `comm_time_s`; the difference divided by the normal
backward-pass time is stored as `comm_fraction`.

This is a short estimate, not a profiler breakdown of all communication over
the full training run. It is most useful for comparing worker counts under the
same hardware and batch settings. A negative timing difference is clipped to
zero because the measurement is susceptible to noise; a zero value should be
reported as below the resolution of this estimate, not proof of no communication.

## How to reproduce

Connect to the team's SciTech Slurm cluster and open the project checkout there.
The `rust` host shown above is the login host observed in this session. The
repository does not record the external SSH hostname, account name, VPN
requirement, or SSH-key setup; get those from the course/team cluster
instructions or administrator. The local branch must also be made available
in the cluster checkout before submitting jobs.

The CPU Slurm templates load `PyTorch/2.1.2-foss-2023a`; Gloo availability was
verified on the cluster. DDP evaluation uses NumPy metrics, so the GPU
container does not need scikit-learn. The `pytorch/2.8.0` module is for GPU
nodes and should not be used as the CPU environment. The verified node
inventory and partition settings are listed above. Check resources and module
details before submitting:

```bash
sinfo -N -o "%N %P %c %m %G %t"
scontrol show partition cpu
module show pytorch/2.8.0
```

After confirming the CPU node count, memory request, Python environment, and
two-node allocation policy, run from the project root:

```bash
export DATA_DIR=data/processed
export EPOCHS=10
export BATCH_SIZE=64
export LR=0.001
export SEED=42
export BASELINE_TRAIN_TIME=495.24

for w in 1 2 4; do
  WORKERS=$w RUN="ddp_cpu_w${w}_r1" sbatch slurm/ddp_cpu.sbatch
done

WORKERS=2 RUN=ddp_cpu_2node_w2_r1 sbatch slurm/ddp_cpu_2node.sbatch
WORKERS=4 RUN=ddp_cpu_2node_w4_r1 sbatch slurm/ddp_cpu_2node.sbatch
```

Submit at least two or three repetitions per configuration to estimate timing
variation. Confirm that the runs use the canonical 153-recording Dataset A and
the same train/validation/test splits as the 1-worker reference. The CPU
templates request 32 GB per node for up to four workers on one node and 16 GB
per node for two-node runs. Every rank loads its own dataset copy; check
`MaxRSS` after the smoke/full-size runs and adjust the request if needed.

The GPU template uses `haskell`, loads the cluster's `pytorch/2.8.0` module,
and supports one- or two-GPU runs with `torchrun` (`GPUS=1` or `GPUS=2`). It
reserves one GPU by default; pass `--gres=gpu:2` to `sbatch` for a two-GPU run.
The module sets `PYTORCH_GPU_SIF` and provides `torch-exec`; the script also
sets the documented `NCCL_P2P_DISABLE=1` workaround.

Start with a two-GPU, one-epoch smoke test. Use a disposable results file; its
speedup is not a comparison result:

```bash
GPUS=2 RUN=ddp_gpu_smoke_2g EPOCHS=1 \
  RESULTS=results/ddp_gpu_smoke.csv BASELINE_TRAIN_TIME=495.24 \
  sbatch --parsable --gres=gpu:2 slurm/ddp_gpu.sbatch
```

After confirming both ranks use CUDA/NCCL and the job completes, run the
10-epoch one-GPU baseline (its speedup is recorded as 1.0), then use that
row's `train_time_s` for the two-GPU run:

```bash
unset BASELINE_TRAIN_TIME
GPUS=1 RUN=ddp_gpu_1g_r1 RESULTS=results/ddp_gpu.csv \
  sbatch --parsable --gres=gpu:1 slurm/ddp_gpu.sbatch

BASELINE_TRAIN_TIME=$(python -c 'import csv; rows=csv.DictReader(open("results/ddp_gpu.csv")); print(next(r["train_time_s"] for r in rows if r["run"]=="ddp_gpu_1g_r1"))')
GPUS=2 RUN=ddp_gpu_2g_r1 RESULTS=results/ddp_gpu.csv \
  BASELINE_TRAIN_TIME="$BASELINE_TRAIN_TIME" \
  sbatch --parsable --gres=gpu:2 slurm/ddp_gpu.sbatch
```

Repeat both full runs if time permits. The smoke-test run is not part of the
full-run comparison.

Plot available DDP CSV rows with:

```bash
python scripts/plot_ddp.py --input results/ddp_cpu.csv \
  --comm-input results/ddp_comm_check.csv --output results/plots/cpu
python scripts/plot_ddp.py --input results/ddp_gpu.csv --output results/plots/gpu
```

## Measured CPU results

All full runs used Dataset A, the same seed-42 split, 10 epochs, global batch
64, and one CPU thread per rank. Speedup and efficiency use the five-run
single-worker CPU median (495.24 s total, or 49.52 s per epoch) as the
reference. Because run times varied
substantially, the table reports medians and observed min–max ranges, not just
best-case values. Accuracy and macro F1 were stable across repeats at each
worker count.

| Nodes | Workers | Requested resources | Train time, median (range), n (s) | Speedup | Efficiency | Throughput (samples/s) | Test accuracy | Test macro F1 | Communication estimate |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| 1 | 1 | 1 rank × 1 thread; allocation 4 CPUs/node, 32 GB/node | 495.24 (492.80–904.15), 5 | 1.000 | 1.000 | 2692.0 | 0.7217 | 0.6871 | Reference |
| 1 | 2 | 2 ranks × 1 thread; allocation 4 CPUs/node, 32 GB/node | 558.47 (554.59–558.58), 3 | 0.887 | 0.443 | 2387.2 | 0.7093 | 0.6723 | Separate 1-epoch check: 6.245 ms, 22.96% |
| 1 | 4 | 4 ranks × 1 thread; allocation 4 CPUs/node, 32 GB/node | 453.84 (452.82–454.17), 3 | 1.091 | 0.273 | 2937.6 | 0.7261 | 0.6820 | Separate 1-epoch check: 10.325 ms, 46.80% |
| 2 | 2 | 1 rank/node × 1 thread; allocation 2 CPUs/node, 16 GB/node | 317.68 (312.21–555.57), 3 | 1.559 | 0.780 | 4196.7 | 0.7093 | 0.6723 | Median 1.055 ms, 7.17% |
| 2 | 4 | 2 ranks/node × 1 thread; allocation 2 CPUs/node, 16 GB/node | 414.38 (406.10–644.82), 4 | 1.195 | 0.299 | 3217.5 | 0.7261 | 0.6820 | Median 7.364 ms, 35.74% |

The two-node four-worker set contains four successful runs. The current
`results/ddp_cpu.csv` has unique `run` labels, so each measurement can be
identified individually. The two-node timing ranges, including the 555.57 s
two-worker and 644.82 s four-worker runs, must remain visible in any final
analysis. For presentation captions, state that CPU speedup and efficiency use
the 495.24 s five-run one-worker CPU median. GPU speedup uses the separate
41.93 s one-GPU reference; no multi-GPU speedup is measured.

The initial one-node scaling rows have zero communication values from an
earlier, too-short benchmark and are not used here. The one-node communication
figures above come from later warmed checks. Two-node communication figures use
the updated repeated synchronized/unsynchronized backward-pass estimate; they
are estimates, not a full-run profiler breakdown.

Measured per-process peak RSS was approximately 3.0–3.3 GB. The tested
two-node jobs requested 16 GB per node, with two CPU slots allocated per node;
the one-node jobs requested 32 GB and four CPU slots per node.

A separate one-GPU CUDA run on `haskell` completed 10 epochs in 41.93 s,
throughput 31,798.9 samples/s, with test accuracy 0.7266 and macro F1 0.6865.
Its `backend none` is expected for a single rank and does not verify NCCL. The
CSV row's speedup and efficiency (11.8123) are invalid because the shell passed
the CPU reference time (495.24 s); use 41.93 s as the one-GPU baseline. The
GPU template now clears inherited baselines for `GPUS=1`, and the plotter
normalizes a single-GPU reference to 1.0. A two-GPU NCCL run remains blocked by
`QOSMaxGRESPerUser`, so no GPU scaling result is claimed.

## Results and conclusions

On one node, two CPU workers were slower than the single-worker reference
(0.89× speedup), while four workers gave only a modest 1.09× speedup at 27%
efficiency. Across two nodes, the median two-worker result was 1.56× the
single-worker reference, but the four-worker result was 1.20× at 30%
efficiency. The two-node communication estimate also rose from about 7% at two
workers to 36% at four.

These are not yet reliable scaling laws: the two-node two-worker runs ranged
from 312 to 556 s, and the four-worker runs from 406 to 645 s. The large
difference between one-node and two-node two-worker medians is especially
sensitive to placement and contention. Keep all repeats and report medians
with ranges; do not claim that adding nodes alone caused the observed speedup.
Test metrics remained stable within each worker configuration.

## EuroHPC scale-up plan

The project model and dataset are relatively small, while every worker currently
loads its own complete copy of the dataset. Scaling may therefore be limited by
data memory and communication latency, especially for CPU Gloo. A larger
allocation should be justified by observed efficiency rather than extrapolated
from the ideal speedup line.

A EuroHPC pilot is useful for testing the workload on a different multi-node
system and interconnect, and for obtaining a supported two-GPU allocation for
the NCCL experiment that SciTech QoS prevented. It can establish whether these
results are reproducible beyond the two-node teaching-cluster setup and whether
the approach remains useful for a larger dataset. The current measurements do
not predict a speedup on LUMI and do not justify a production-scale request.

Use the measured scaling results to bound a pilot allocation:

```text
speedup(workers) = single_worker_time / measured_time(workers)
efficiency(workers) = speedup(workers) / workers
estimated_core_hours = target_runtime_seconds * allocated_cores / 3600
estimated_nodes = ceil(target_workers / usable_workers_per_node)
```

### Recommended pilot request

Target the CPU partition of **LUMI-C** for the repeatability pilot. LUMI-C is
the justified first choice because this workload has been validated with CPU
Gloo and does not yet have a demonstrated GPU/NCCL benefit. This
recommendation is for the same 10-epoch Dataset A workload: two nodes, four
CPU ranks (one thread/rank), and 16 GB allocated per node. The
two-node four-worker median training time was 414 s and the slowest observed
Slurm elapsed time was about 12.2 minutes. A 30-minute wall-time limit per
run therefore gives more than twice the observed maximum. Three repeats each
at two and four workers would reserve at most 6 node-hours (six 30-minute
two-node jobs), or 12 CPU-core-hours based on the four allocated CPU slots per
job in the tested template. Using the separate measured medians for the
two-worker and four-worker configurations, expected use is about 1.22
node-hours and 2.44 CPU-core-hours, excluding queue wait and data staging.

This is a pilot estimate for the measured dataset and epoch count, not a
production request for a larger dataset. The 2-node/two-worker median is
promising, but its range is wide; four-worker efficiency is only about 30%.
Do not extrapolate to more nodes yet. First investigate timing variability,
data loading, and communication costs, and confirm the target dataset size,
LUMI-C node memory, CPU model, and interconnect. For NCCL validation, propose
a follow-up on two LUMI-G GPU nodes with one GPU and one DDP rank per node,
subject to the system's GPU allocation unit and queue policy. If a GPU
allocation unit maps to more than one GPU, request only the minimum unit
needed for the initial two-rank test.

Request project support from the EuroHPC helpdesk for Slurm launch, CPU/GPU
placement, the interconnect, module compatibility, and NCCL diagnostics. The
pilot also needs access to the project dataset and a suitable software
environment so that repeated runs use the same split and package versions.
Use PyTorch DDP with Gloo on LUMI-C and a CUDA-compatible PyTorch/NCCL
environment on LUMI-G. Base CPU dependencies on `env/requirements-cpu.txt`;
confirm and record the exact supported LUMI module or container versions
before the run, and stage the processed Dataset A and seed-42 split.

The optional GPU pilot is separate from the CPU estimate above: allow one
two-node, 30-minute smoke test and three 30-minute full-run repeats. This is
up to 4 aggregate GPU-node-hours (two nodes × 0.5 hours × four jobs); confirm
the actual chargeable allocation unit with LUMI support before requesting it.

### Staged scale-up

1. **Validation:** use 1 node for the 1/2/4-worker comparison and short smoke
   tests before long runs.
2. **Inter-node check:** use 2 nodes at 2 and 4 workers to measure network
   synchronization overhead and confirm multi-node launch works.
3. **Scale-up decision:** do not request additional nodes until the current
   timing variability is understood and 2-node efficiency is reproducible. If
   efficiency falls sharply, investigate data loading and communication first.
4. **Production estimate:** after a target workload and hardware are known,
   calculate node count and core/GPU hours from measured throughput and
   efficiency. Include a stated allowance for queueing, setup, and repeats.

Before making a numerical EuroHPC request, record available CPUs/GPUs per node,
the interconnect, permitted node counts, memory limits, and the actual target
workload. The pilot estimate above is grounded in completed SciTech CPU runs;
the interconnect, effective per-user limits, and GPU/NCCL performance remain
unverified.

## References

- PyTorch documentation, [DistributedDataParallel](https://pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html).
- PyTorch documentation, [DistributedSampler](https://pytorch.org/docs/stable/data.html#torch.utils.data.distributed.DistributedSampler).
