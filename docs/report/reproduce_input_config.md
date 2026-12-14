# Reproducing the input-configuration experiment

These steps rebuild every number and figure in the neuro-validation Results subsection: Table `tab:inputcfg` and Figure `fig:neuro`. All jobs run on CPU through Slurm. Run every command on the cluster login node from the repo root.

## What gets compared

| Config | Channels | Context (epochs) | Seeds |
|---|---|---|---|
| A | Fpz-Cz | 1 | 42, 43, 44 |
| B | Fpz-Cz, Pz-Oz | 1 | 42, 43, 44 |
| C | Fpz-Cz, Pz-Oz, EOG horizontal | 1 | 42, 43, 44 |
| D | Fpz-Cz | 3 | 42, 43, 44 |
| E | Fpz-Cz, Pz-Oz, EOG horizontal | 3 | 42, 43, 44 |

Training settings for all 15 runs: 10 epochs, batch size 64, Adam with learning rate 1e-3, cross-entropy with inverse-frequency class weights from the training set, 1 CPU thread. Each run seeds Python, NumPy and PyTorch with its seed (`src/train.py:set_seed`). The data split is the baseline subject split (seed 42): 54 train, 12 validation and 12 test subjects. The test set has 24 nights and 27,768 epochs.

## Commits and jobs used for the reported results

| Step | Slurm job | Commit |
|---|---|---|
| Multi-channel preprocessing | 45416 | `602623b` |
| Training, seed 42 (array tasks 0 to 4) | 45495 | `a7bbd8b` |
| Training, seed 43 (array tasks 5 to 9) | 45502 | `a7bbd8b` |
| Training, seed 44 (array tasks 10 to 14) | 45530 | `a7bbd8b` |
| Evaluation | 45644 | `47ade42` |
| Interpretability (A, C and E, seed 42) | 45645 | `47ade42` |

Every log prints its commit on its second line. Preprocessing ran on `602623b`; the later commits only add the context-window dataset to `src/eeg_inputs.py` and leave the preprocessing code unchanged. The training code is the same in `a7bbd8b` and `47ade42`. The only change in between is in `slurm/jinin_input_config.sbatch`: its default `--array` went from `0-14` to `0-4` and gained a comment. Every training submission passed `--array` on the command line, which overrides the default. All steps can therefore run from `47ade42`.

Jobs 45475, 45485 and 45490 failed at the start because scikit-learn was missing from the environment. Their logs are in `results/jinin/input_config/` and played no part in the results.

## Environment

- Python virtual environment at `~/venvs/hypnoscale` with `env/requirements-cpu.txt` installed. The sbatch scripts read the path from `VENV` and fall back to that default.
- Key versions: `torch==2.15.0`, `numpy==2.4.6`, `mne==1.13.2`, `scipy==1.17.1`, `scikit-learn==1.9.1`, `matplotlib==3.11.2`.
- The cluster environment reported `torch 2.15.0+cu132`, the CUDA build of the same version. All of these jobs ran on CPU only.
- Python 3.11.5.

## Steps

### 0. Baseline data

Follow `docs/DATA.md` to download Sleep-EDF and build `data/processed`. The multi-channel step needs `data/processed/splits.json` and `data/processed/meta.json` from it.

### 1. Check out the commit and create the log folders

```bash
git switch --detach 47ade42
```

```bash
mkdir -p results/jinin/inputs results/jinin/input_config results/jinin/eval results/jinin/interpretability
```

Slurm does not create the folder in `--output`, so a job whose log folder is missing fails without writing a log.

### 2. Multi-channel preprocessing

```bash
sbatch slurm/jinin_preprocess_multichannel.sbatch
```

This reads the raw EDF files from `data/raw/sleep-cassette`. It writes all 153 nights with three channels to `data/processed_multichannel`, checks that every night has the same number of epochs as in the baseline, and copies `splits.json`. The reported run took 366 s and ended with `Saved 153 nights to data/processed_multichannel`.

### 3. Training: 15 runs in three submissions

The student QOS allows at most 8 submitted jobs per user, so submit one seed at a time. Wait until `squeue -u $USER` shows the previous array has finished before submitting the next.

```bash
sbatch --array=0-4 slurm/jinin_input_config.sbatch
```

```bash
sbatch --array=5-9 slurm/jinin_input_config.sbatch
```

```bash
sbatch --array=10-14 slurm/jinin_input_config.sbatch
```

The array index sets the config (index mod 5, so 0 to 4 are A to E) and the seed (index div 5, so 0 to 4 use 42, 5 to 9 use 43, 10 to 14 use 44). For example, task 4 runs:

```bash
python -m src.train_input_config --channels Fpz-Cz Pz-Oz EOG --context 3 --seed 42 --threads 1 --run-name E_seed42
```

Each run writes `results/jinin/input_config/<run>.csv`, the test predictions `predictions_<run>.npz`, and the model `results/model_jinin_<run>.pt`. Model files are git-ignored.

### 4. Evaluation

```bash
sbatch slurm/jinin_sleep_eval.sbatch
```

This reads the 15 run CSVs and prediction files. It writes `summary.csv` (mean and SD over seeds), confusion matrices, per-subject κ, hypnograms and `tradeoff.png` to `results/jinin/eval/`.

### 5. Interpretability

```bash
RUNS="A_seed42 C_seed42 E_seed42" sbatch --mem=16G slurm/jinin_interpretability.sbatch
```

This needs the three model files from step 3. It writes band occlusion, saliency maps, the random-model saliency check and per-stage spectra to `results/jinin/interpretability/`. The job requested 16G instead of the script default of 8G as a precaution; it peaked at 4.3 GiB (`sacct` MaxRSS 4,524,216 KiB) and took 3 min 13 s.

## Slurm resources

| Script | Time limit | CPUs | Memory | Log |
|---|---|---|---|---|
| `jinin_preprocess_multichannel.sbatch` | 30 min | 1 | 4G | `results/jinin/inputs/%x_%j.out` |
| `jinin_input_config.sbatch` (per task) | 90 min | 1 | 16G | `results/jinin/input_config/%x_%A_%a.out` |
| `jinin_sleep_eval.sbatch` | 10 min | 1 | 2G | `results/jinin/eval/%x_%j.out` |
| `jinin_interpretability.sbatch` | 30 min | 1 | 16G (passed on the command line) | `results/jinin/interpretability/%x_%j.out` |

## Expected results

`results/jinin/eval/summary.csv` should give these test κ values (mean ± SD over 3 seeds):

| Config | κ | Macro F1 |
|---|---|---|
| A | 0.631 ± 0.013 | 0.677 |
| B | 0.669 ± 0.010 | 0.711 |
| C | 0.670 ± 0.006 | 0.714 |
| D | 0.649 ± 0.015 | 0.696 |
| E | 0.674 ± 0.008 | 0.723 |

A rerun has not been checked for bit-identical numbers. PyTorch on CPU can differ slightly between runs and machines, so small differences within the seed SD are expected.
