# Distributed training: results and scale-up plan

**Owner:** Nikita, Distributed Lead  
**Project:** Sleep-EDF sleep-stage classification with PyTorch DistributedDataParallel (DDP)

## Summary

The project implements CPU/Gloo DDP and CUDA/NCCL DDP, with Slurm templates for
single-node and two-node CPU runs and GPU runs. The CPU experiments cover 1, 2,
and 4 workers, including 2- and 4-worker jobs across two nodes. They use strong
scaling: a fixed global batch of 64, 10 epochs, seed 42, and one CPU thread per
rank. Each rank loads its own copy of the dataset into memory.

The main finding is that scaling is configuration- and run-dependent. Four
workers on one node improved median time modestly; two workers across two nodes
had the best median efficiency, but with substantial timing variation. The
four-worker two-node results did not scale consistently. Report medians and
ranges, not a single best run or an idealized scaling projection.

## Implementation and measurement

`src/train_ddp.py` initializes ranks from the Slurm environment, shards
training data with `DistributedSampler`, and synchronizes gradients with
PyTorch DDP. CPU runs use Gloo; GPU runs use NCCL. Rank 0 evaluates the model,
saves the best checkpoint, and writes the result row.

The CSV records runtime, speedup, efficiency, throughput, accuracy, macro F1,
per-class F1, communication estimates, and requested resources. Communication
time is estimated with warmed synchronized and `no_sync` backward-pass
benchmarks. It is an estimate, not a profiler breakdown of communication over
the full training run.

## CPU scaling results

All rows use Dataset A, the same seed-42 split, 10 epochs, global batch 64, and
one CPU thread per rank. Speedup uses the five-run, one-worker median of
495.24 seconds (49.52 seconds per epoch). Accuracy and macro F1 are test
metrics.

| Nodes | Workers | Train time, median (range), n (s) | Speedup | Efficiency | Throughput (samples/s) | Test accuracy | Test macro F1 | Communication estimate |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 1 | 495.24 (492.80-904.15), 5 | 1.000 | 1.000 | 2692.0 | 0.7217 | 0.6871 | Reference |
| 1 | 2 | 558.47 (554.59-558.58), 3 | 0.887 | 0.443 | 2387.2 | 0.7093 | 0.6723 | Separate 1-epoch check: 6.245 ms, 22.96% |
| 1 | 4 | 453.84 (452.82-454.17), 3 | 1.091 | 0.273 | 2937.6 | 0.7261 | 0.6820 | Separate 1-epoch check: 10.325 ms, 46.80% |
| 2 | 2 | 317.68 (312.21-555.57), 3 | 1.559 | 0.780 | 4196.7 | 0.7093 | 0.6723 | Median 1.055 ms, 7.17% |
| 2 | 4 | 414.38 (406.10-644.82), 4 | 1.195 | 0.299 | 3217.5 | 0.7261 | 0.6820 | Median 7.364 ms, 35.74% |

The observed timing ranges are wide, particularly for the two-node runs. The
two-node four-worker set contains four successful runs. The current
`results/ddp_cpu.csv` has unique run labels, so each measurement can be
identified individually.

On one node, two workers were slower than the single-worker reference, while
four workers gave a modest median improvement. Across two nodes, two workers
gave a promising median speedup, but the timing range makes that result
provisional. Four workers across two nodes had lower median speedup and about
30% efficiency. These measurements do not establish a general scaling law;
contention, placement, data loading, and communication may all affect runtime.

## GPU result and limitation

A 10-epoch, one-GPU run on `haskell` completed in 41.93 seconds at 31,798.9
samples/second, with test accuracy 0.7266 and macro F1 0.6865. A single rank
reports backend `none`, which is expected and does not validate NCCL.

The CSV speedup and efficiency for that run are invalid: the job inherited the
495.24-second CPU reference. For GPU scaling, the one-GPU run is the GPU
reference and should be treated as speedup 1.0. A two-GPU NCCL run was blocked
by the cluster's `QOSMaxGRESPerUser` limit. No multi-GPU scaling result is
claimed.

## EuroHPC scale-up plan

Target the CPU partition of **LUMI-C** for a limited repeatability pilot, not
a production-scale allocation. LUMI-C is the justified first choice because
the completed scaling work establishes CPU/Gloo behavior but not GPU/NCCL
benefit. Request two nodes, four CPU ranks total (one thread per rank), and
16 GB per node for the same
10-epoch Dataset A workload. The measured two-node, four-worker median was
about 414 seconds; the slowest observed Slurm elapsed time was about 12.2
minutes. A 30-minute wall-time limit per run provides more than twice that
observed maximum.

Three repeats at each of two and four workers would be six two-node jobs. At
30 minutes each, reserve up to 6 node-hours (12 CPU-core-hours using the
tested four allocated CPU slots per job). Using the separate measured medians
for the two-worker and four-worker configurations, expected use is about 1.22
node-hours and 2.44 CPU-core-hours, excluding queue wait and data staging.

Do not extrapolate beyond two nodes yet. Before a larger request, repeat the
scaling runs to understand timing variability, measure data-loading and
communication costs, and confirm the target workload, node memory, CPU/GPU
type, interconnect, and allocation limits. The present estimate is for this
dataset and epoch count only.

A EuroHPC pilot is useful for testing the workload on a different multi-node
system and interconnect, and for obtaining a supported two-GPU allocation for
the NCCL experiment that SciTech QoS prevented. It can establish whether these
results are reproducible beyond the two-node teaching-cluster setup and whether
the approach remains useful for a larger dataset. The current measurements do
not predict a speedup on LUMI and do not justify a production-scale request.

For GPU validation, request two LUMI-G GPU nodes with one GPU and one DDP rank
per node, using the minimum allocation unit that permits a two-rank NCCL test.
Allow one 30-minute smoke test and three 30-minute full-run repeats, up to 4
aggregate GPU-node-hours (two nodes × 0.5 hours × four jobs). This is separate
from the CPU estimate above; confirm LUMI's chargeable allocation unit before
requesting it.

Request EuroHPC helpdesk support for Slurm launch configuration, placement,
interconnect setup, NCCL diagnostics, and compatible software modules. Use
PyTorch DDP with Gloo on LUMI-C and CUDA-compatible PyTorch/NCCL on LUMI-G.
Base CPU dependencies on `env/requirements-cpu.txt`, record the exact LUMI
module or container versions after confirming availability, and stage the
processed Dataset A with its seed-42 split.

## Reproduction and deliverable locations

Code and Slurm templates:

- `src/train_ddp.py`
- `slurm/ddp_cpu.sbatch`
- `slurm/ddp_cpu_2node.sbatch`
- `slurm/ddp_gpu.sbatch`
- `scripts/plot_ddp.py`

The raw experiment CSVs are present under the repository root:

- `results/ddp_cpu.csv`
- `results/ddp_comm_check.csv`
- `results/ddp_gpu.csv`

The generated plots are present alongside them:

- CPU: `results/plots/cpu/ddp_speedup.svg`, `results/plots/cpu/ddp_efficiency.svg`,
  `results/plots/cpu/ddp_throughput.svg`, and
  `results/plots/cpu/ddp_comm_fraction.svg`
- GPU: `results/plots/gpu/ddp_speedup.svg`, `results/plots/gpu/ddp_efficiency.svg`,
  and `results/plots/gpu/ddp_throughput.svg`

Generate plots on the cluster from the project root:

```bash
~/venvs/hpc-preprocess/bin/python scripts/plot_ddp.py \
  --input results/ddp_cpu.csv \
  --comm-input results/ddp_comm_check.csv \
  --output results/plots/cpu

~/venvs/hpc-preprocess/bin/python scripts/plot_ddp.py \
  --input results/ddp_gpu.csv \
  --output results/plots/gpu
```

This report is the consolidated, report-ready summary. Keep the CSVs and plots
listed above with it when sharing the results.
