# Problem, motivation and dataset

Owner: Dana (Data Lead). Code: `scripts/download_data.sh`, `src/data/preprocess.py`,
`src/data/make_splits.py`, `src/data/dataset.py`. Commands to rebuild the dataset are in
[`DATA.md`](../DATA.md).

## Problem and motivation

Sleep staging assigns one of five stages (wake, N1, N2, N3 or REM) to every 30-second
epoch of an overnight polysomnography recording. The resulting hypnogram is the basis
for diagnosing sleep disorders such as insomnia, sleep apnoea and narcolepsy. Today a
trained technician produces it by inspecting the signals epoch by epoch, following the
AASM scoring manual [5]. An eight-hour night contains 960 epochs, so manual scoring is
slow, and scorers do not fully agree with each other: agreement between human scorers
under the AASM rules is κ = 0.76 [6].

Automatic sleep staging removes this manual step and makes it possible to analyse
thousands of nights consistently. Our application is a one-dimensional convolutional
neural network, written in PyTorch, that predicts the sleep stage of each epoch
directly from the raw EEG signal.

This is a realistic HPC workload for three reasons:

1. **The input is long and densely sampled.** One epoch is 3,000 samples, and our
   dataset has 195,469 epochs, so a single pass over the training data processes about
   400 million samples.
2. **Preparing the data is itself expensive.** Every recording has to be read, filtered
   and segmented before training can start.
3. **Growth depends on scaling.** Larger datasets, more input channels and larger models
   only become practical if training scales beyond one CPU core.

We therefore use sleep staging as the workload to study how training time and
throughput change with CPU threads, a GPU, mixed precision and distributed training,
while checking that model quality is preserved.

## Dataset

### Source

We use the sleep-cassette study of the Sleep-EDF Database Expanded, version 1.0.0
[1, 2], which is publicly available on PhysioNet [3].

| Property | Value |
|---|---|
| Recordings | 153 whole-night polysomnography recordings |
| Subjects | 78 healthy subjects aged 25 to 101, not taking sleep-related medication |
| Recording length | About 20 hours each, recorded at the subject's home |
| Nights per subject | Two for most subjects; three subjects have one because a night was lost |
| Signals used here | EEG Fpz-Cz, sampled at 100 Hz |
| Other signals in the files | EEG Pz-Oz and horizontal EOG, both at 100 Hz |
| Labels | Scored by hand per 30-second epoch, following the Rechtschaffen and Kales manual [4] |

The second study in the database, sleep-telemetry, was recorded from subjects taking a
sleep drug and is not used.

### Preprocessing pipeline

The pipeline has three steps, all run on the SciTech cluster. The raw data stays
outside the Git repository.

1. **Download.** A script fetches the 306 files (153 signal files and 153 hypnograms)
   and verifies each one against the SHA-256 checksums published by PhysioNet.
2. **Preprocessing.** For every recording we read the Fpz-Cz channel, apply a
   zero-phase band-pass filter, and cut the signal into non-overlapping 30-second
   epochs of 3,000 samples. Each epoch receives the label of the hypnogram annotation
   that covers it. The result is stored once as one compressed NumPy file per
   recording, so training jobs never read the raw EDF files.
3. **Split.** The data is split by subject into training, validation and test sets.

| Choice | What we do | Reason |
|---|---|---|
| Channel | EEG Fpz-Cz, 100 Hz | Common single-channel choice for this dataset; keeps the baseline simple |
| Filter | Band-pass 0.3 to 35 Hz | Removes slow drift and high-frequency noise; keeps slow waves, K-complexes and spindles |
| Labels | Stages 3 and 4 merged into N3 | The AASM standard has a single deep-sleep stage [5] |
| Dropped epochs | Movement time and not scored | They are not sleep stages |
| Wake trimming | Keep 30 minutes of wake before the first and after the last sleep epoch | Recordings last about 20 hours; daytime wake would dominate the dataset |
| Normalisation | z-score per recording | Removes amplitude differences between subjects and nights |
| Split | By subject, 70/15/15, seed 42 | The model is never evaluated on a person it was trained on |

Splitting by epoch would leak information, because epochs from the same person are
highly similar. Splitting by subject keeps both recordings of a person in the same
split. Because the seed is fixed, every team member who runs the pipeline obtains the
same split.

Each recording is normalised with its own mean and standard deviation. This uses no
labels and no information from other subjects, so it does not leak test data into
training.

### Resulting dataset

The pipeline produces 195,469 labelled epochs.

| Stage | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| Wake | 44,721 (33.5%) | 12,911 (37.7%) | 8,309 (29.8%) | 65,941 (33.7%) |
| N1 | 15,241 (11.4%) | 3,219 (9.4%) | 3,062 (11.0%) | 21,522 (11.0%) |
| N2 | 48,305 (36.2%) | 10,858 (31.7%) | 9,969 (35.8%) | 69,132 (35.4%) |
| N3 | 7,716 (5.8%) | 2,575 (7.5%) | 2,748 (9.9%) | 13,039 (6.7%) |
| REM | 17,336 (13.0%) | 4,723 (13.8%) | 3,776 (13.6%) | 25,835 (13.2%) |
| **Epochs** | **133,319** | **34,286** | **27,864** | **195,469** |
| Subjects | 54 | 12 | 12 | 78 |
| Recordings | 105 | 24 | 24 | 153 |

Percentages are the share of each stage within its split. The split is by subject and
not stratified by class, so the shares differ slightly between splits.

The classes are clearly imbalanced. Wake and N2 together make up 69% of the epochs,
while N3 is the rarest stage at 6.7%, followed by N1 at 11.0%. N3 is rare because many
subjects are elderly and have little deep sleep; several recordings contain no N3 at
all. For this reason the training code uses inverse-frequency class weights computed
on the training set, and we report macro F1 and per-class results alongside accuracy.

A small sample dataset (four recordings with 150 randomly chosen epochs each) is
committed to the repository in `data/sample`, so that code can be tested without
downloading the full data. It is used only for functional tests, never for reported
results.

## Results: data pipeline

The full pipeline ran on the SciTech cluster and produced the dataset described above.

| Measure | Result |
|---|---|
| Files downloaded and verified | 306 of 306 passed the SHA-256 check |
| Recordings paired and preprocessed | 153 of 153 |
| Preprocessing time from raw EDF | 164.9 s, single process, one Slurm job (4 CPUs and 8 GB requested, job 33980) |
| Time per recording | About 1.1 s |
| Output | 195,469 epochs of 3,000 samples |

Two properties of this result matter for the rest of the report.

- **Reading and filtering EDF files is too slow to repeat inside every training job.**
  This is why the data is stored once in preprocessed form. The 164.9 s is the
  sequential reference for the storage and parallel-preprocessing experiments in
  [`PERFORMANCE.md`](./PERFORMANCE.md).
- **The class distribution differs from what we assumed in the proposal.** N3, not N1,
  is the rarest stage (6.7% against 11.0%). The test split also contains
  proportionally more N3 (9.9%) than the training split (5.8%). Per-class scores, and
  N3 in particular, should be read with this in mind.

## Reproducibility and limitations

The download is checksummed, the split uses a fixed seed, and the three commands that
rebuild the dataset are documented in [`DATA.md`](../DATA.md). The run above used
Python 3.11, mne 1.13.2, numpy 2.4.6 and torch 2.15.0. An independent review of the
pipeline ([`eeg_review.md`](./eeg_review.md)) confirmed that the labels are aligned
with the signal in all 153 recordings and that no subject appears in more than one
split.

The baseline uses a single EEG channel and a single random split, so results depend on
which 12 subjects fall in the test set. The subjects are healthy, so the class balance
and model quality may not carry over to patients with sleep disorders. The raw EDF
files and processed `.npz` files remain outside Git.

## References

1. Kemp B, Zwinderman AH, Tuk B, Kamphuisen HAC, Oberyé JJL. Analysis of a
   sleep-dependent neuronal feedback loop: the slow-wave microcontinuity of the EEG.
   IEEE Transactions on Biomedical Engineering, 47(9):1185–1194, 2000.
2. Kemp B. Sleep-EDF Database Expanded (version 1.0.0). PhysioNet.
   doi:10.13026/C2X676.
3. Goldberger AL, et al. PhysioBank, PhysioToolkit, and PhysioNet: components of a new
   research resource for complex physiologic signals. Circulation, 101(23):e215–e220,
   2000.
4. Rechtschaffen A, Kales A. A Manual of Standardized Terminology, Techniques and
   Scoring System for Sleep Stages of Human Subjects. U.S. Government Printing Office,
   1968.
5. Iber C, Ancoli-Israel S, Chesson AL, Quan SF. The AASM Manual for the Scoring of
   Sleep and Associated Events: Rules, Terminology and Technical Specifications.
   American Academy of Sleep Medicine, 2007.
6. Danker-Hopfe H, et al. Interrater reliability for sleep scoring according to the
   Rechtschaffen & Kales and the new AASM standard. Journal of Sleep Research,
   18(1):74–84, 2009.
