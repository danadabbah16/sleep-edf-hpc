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
495.24 seconds. Accuracy and macro F1 are test metrics.

| Nodes | Workers | Train time, median (range), n (s) | Speedup | Efficiency | Throughput (samples/s) | Test accuracy | Test macro F1 | Communication estimate |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 1 | 495.24 (492.80-904.15), 5 | 1.000 | 1.000 | 2692.0 | 0.7217 | 0.6871 | Reference |
| 1 | 2 | 558.47 (554.59-558.58), 3 | 0.887 | 0.443 | 2387.2 | 0.7093 | 0.6723 | Separate 1-epoch check: 6.245 ms, 22.96% |
| 1 | 4 | 453.84 (452.82-454.17), 3 | 1.091 | 0.273 | 2937.6 | 0.7261 | 0.6820 | Separate 1-epoch check: 10.325 ms, 46.80% |
| 2 | 2 | 317.68 (312.21-555.57), 3 | 1.559 | 0.780 | 4196.7 | 0.7093 | 0.6723 | Median 1.055 ms, 7.17% |
| 2 | 4 | 414.38 (406.10-644.82), 4 | 1.195 | 0.299 | 3217.5 | 0.7261 | 0.6820 | Median 7.364 ms, 35.74% |

The observed timing ranges are wide, particularly for the two-node runs. The
two-node four-worker set contains four successful runs; two were submitted
under the same run name. Keep both measurements, but give one a unique run
label in the raw CSV before using that CSV as a published artifact.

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
tested four allocated CPU slots per job). Based on the measured median
training time, expected use is approximately 1.4 node-hours (2.8 CPU-core-
hours), excluding queue wait and data staging.

Do not extrapolate beyond two nodes yet. Before a larger request, repeat the
scaling runs to understand timing variability, measure data-loading and
communication costs, and confirm the target workload, node memory, CPU/GPU
type, interconnect, and allocation limits. The present estimate is for this
dataset and epoch count only.

For GPU validation, request a separate LUMI-G follow-up with two GPU-enabled
nodes and one DDP rank per node, using the minimum GPU allocation unit that
allows a two-rank NCCL test. Request EuroHPC helpdesk support for Slurm launch
configuration, placement, module compatibility, interconnect setup, and NCCL
communication diagnostics.

## Reproduction and deliverable locations

Code and Slurm templates:

- `src/train_ddp.py`
- `slurm/ddp_cpu.sbatch`
- `slurm/ddp_cpu_2node.sbatch`
- `slurm/ddp_gpu.sbatch`
- `scripts/plot_ddp.py`

The raw experiment CSVs are on the cluster checkout, not in this Windows
checkout:

- `~/HPC-Project/results/ddp_cpu.csv`
- `~/HPC-Project/results/ddp_comm_check.csv`
- `~/HPC-Project/results/ddp_gpu.csv`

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

This report is the consolidated, report-ready summary and can be shared on its
own. In the current Windows checkout it is stored at
`docs/nikita_distributed_report.md`. The generated plots, if needed, will be
under `~/HPC-Project/results/plots/cpu/` and
`~/HPC-Project/results/plots/gpu/` on the cluster. They are separate files and
must be downloaded or attached from the cluster before sharing.
