# HPC implementation and GPU results

## Experimental methodology and environment

All full-dataset GPU runs used Nini's PyTorch 1D CNN, batch size 64, learning
rate `0.001`, seed `42`, and 10 epochs. The input was one 30-second
`EEG Fpz-Cz` epoch sampled at 100 Hz. Training used inverse-frequency class
weights and the subject-based split described in [`DATA.md`](../DATA.md).
The complete Sleep-EDF sleep-cassette dataset contained 153 matched PSG and
hypnogram pairs (195,469 labelled epochs): 133,319 train, 34,286 validation,
and 27,864 test epochs.

Runs were submitted to SciTech through Slurm and executed in the PyTorch
2.8.0 Apptainer environment (CUDA 12.8 runtime). CPU thread-scaling jobs ran
on `julia`, a dual-socket AMD EPYC 9745 node with 128 cores per socket and
two hardware threads per core (512 logical CPUs reported by `lscpu`). The GPU
was an NVIDIA RTX PRO 6000 Blackwell Server Edition (driver 580.126.09). Each
GPU run used one GPU, one training process, two allocated CPUs, and 16 GiB of
host memory. The FP32 job ran on `julia`; AMP ran on `fortran`. Slurm reported
peak process memory of about 4.0 GiB for FP32 and 4.1 GiB for AMP. The
application reported model-training time; Slurm elapsed time also includes
container and job startup.

## GPU and mixed-precision results

| Configuration | Runs | Training time (s), individual (mean) | Throughput (samples/s), individual (mean) | Mean test accuracy | Mean test macro F1 |
|---|---:|---:|---:|---:|---:|
| RTX PRO 6000 Blackwell, FP32 | 2 | 39.43 / 33.58 (mean 36.51) | 33,811.3 / 39,706.4 (mean 36,758.9) | 0.7197 | 0.6818 |
| RTX PRO 6000 Blackwell, AMP FP16 | 2 | 44.86 / 43.12 (mean 43.99) | 29,718.7 / 30,920.6 (mean 30,319.7) | 0.7234 | 0.6853 |

Compared with FP32, AMP's mean training time was 20.5% longer and its mean
throughput was 17.5% lower. Mean test accuracy was 0.38 percentage points
higher and macro F1 was 0.36 points higher. Both AMP runs produced identical
evaluation metrics; FP32 metrics varied slightly between its two runs. With
only two runs per configuration, treat these quality differences as observed,
not statistically significant.

The batch-size-64 1D CNN did not gain speed from FP16 on this Blackwell GPU.
This result is consistent with the model having limited GPU work per batch
relative to data transfer, kernel launch, and other overheads. A separate
bulk host-to-device copy measurement is reported below; it does not isolate
transfer overhead within the training loop.

## Per-class test F1

| Configuration | W | N1 | N2 | N3 | REM |
|---|---:|---:|---:|---:|---:|
| GPU, FP32 (mean of 2 runs) | 0.8933 | 0.4091 | 0.7343 | 0.7037 | 0.6682 |
| GPU, AMP FP16 (both runs) | 0.8928 | 0.4252 | 0.7408 | 0.7077 | 0.6599 |

N1 remains the weakest class. Its mean F1 was 0.0161 higher with AMP, while
REM F1 was 0.0083 lower. All runs used the same seed and test split.

## CPU thread scaling

Speedup is relative to the full-dataset one-thread CPU run
(576.77 seconds, or 57.68 seconds per epoch); efficiency is speedup divided
by thread count. This is Gabriel's experiment-specific reference, not the
shared `baseline_1cpu` row in `results/results.csv`.

| CPU threads | Training time (s) | Throughput (samples/s) | Speedup | Efficiency | Test accuracy | Macro F1 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 576.77 | 2,311.5 | 1.000x | 100.0% | 0.7174 | 0.6832 |
| 2 | 556.51 | 2,395.6 | 1.036x | 51.8% | 0.7200 | 0.6842 |
| 4 | 344.82 | 3,866.3 | 1.673x | 41.8% | 0.7167 | 0.6815 |
| 8 | 254.11 | 5,246.5 | 2.270x | 28.4% | 0.7160 | 0.6811 |
| 16 | 188.10 | 7,087.6 | 3.066x | 19.2% | 0.7174 | 0.6825 |

CPU scaling is sublinear. Sixteen threads gave the highest CPU throughput,
about 3.07 times the single-thread throughput, while parallel efficiency
dropped to 19.2%. Accuracy and macro F1 were similar across CPU thread counts.
The RTX PRO 6000 Blackwell FP32 runs averaged 36,758.9 samples/s, about 5.19
times the 16-thread CPU throughput.

The refreshed performance plots are
[`CPU throughput`](../plots/cpu_thread_scaling_throughput.svg),
[`CPU speedup`](../plots/cpu_thread_scaling_speedup.svg),
[`CPU efficiency`](../plots/cpu_thread_scaling_efficiency.svg),
[`CPU/GPU throughput`](../plots/cpu_gpu_throughput.svg), and
[`accuracy and macro F1`](../plots/accuracy_macro_f1.svg). Their input table is
[`gabriel_scaling_results.csv`](../../results/gabriel_scaling_results.csv).

## Host-to-device transfer measurement

A separate Slurm job (45415) measured copies of the full training split to
the NVIDIA RTX PRO 6000 Blackwell Server Edition on `fortran`. The payload was
1.491 GiB for 133,319 training epochs. After one warm-up, five CUDA-event
measurements were 57.04, 56.86, 57.04, 56.93, and 56.91 ms. The mean was
56.96 ms, corresponding to 26.18 GiB/s.

This benchmark copies the complete tensors as a bulk transfer. Training
instead transfers mini-batches, so this number is a separate transfer
baseline, not a direct measurement of how much of each training epoch is
spent transferring data.

## Reproducibility and limitations

The GPU Slurm templates are `slurm/gpu_sample.slurm` and
`slurm/gpu_amp.slurm`. Full-dataset runs should use distinct run names and
preserve the actual result rows from the cluster's `results/results.csv`.
The cluster output showed the GPU job wrote to that default path, even when a
different results path was exported at submission.

This is a single-node, single-GPU experiment; it does not measure DDP or
multi-node scaling. Only two FP32 and two AMP runs are available. GPU
monitoring was a point-in-time `nvidia-smi` query in the Slurm scripts.
Host-to-device transfer was benchmarked separately using
`src/benchmark_transfer.py` and `slurm/benchmark_transfer.sbatch`.

The raw EDF files and processed `.npz` files remain outside Git. The earlier
142-recording results are superseded by the full-dataset rows and regenerated
plots.
