"""sleep-specific evaluation of the input config runs"""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix

from src.data.preprocess import EPOCH_SEC, STAGE_NAMES
from src.eeg_review import get_subject_id, write_csv

RUN_SEED_SEPARATOR = "_seed"
PREDICTIONS_PREFIX = "predictions_"
STAGE_INDICES = list(range(len(STAGE_NAMES)))
# sleep scientists draw hypnograms with wake on top and deep sleep at the bottom
HYPNOGRAM_ORDER = ["W", "REM", "N1", "N2", "N3"]
SECONDS_PER_HOUR = 3600
SUMMARY_METRICS = [
    "test_accuracy",
    "test_macro_f1",
    "test_kappa",
    "test_f1_W",
    "test_f1_N1",
    "test_f1_N2",
    "test_f1_N3",
    "test_f1_REM",
    "time_per_epoch_s",
    "throughput_samples_s",
    "peak_memory_mb",
]
# the same colours as the other group plots
EXPERT_COLOR = "#2a78d6"
MODEL_COLOR = "#eb6834"
FIGURE_DPI = 150
CONFUSION_FIGURE_SIZE = (5, 4.5)
HYPNOGRAM_FIGURE_SIZE = (10, 4)
SUBJECT_FIGURE_SIZE = (6, 4)
TRADEOFF_FIGURE_SIZE = (10, 4)
TRADEOFF_COSTS = [
    ("time_per_epoch_s", "training time per epoch (s)"),
    ("peak_memory_mb", "peak memory (MB)"),
]
SINGLE_EPOCH_CONTEXT = 1
LABEL_OFFSET_POINTS = (6, 4)
ERROR_CAP_SIZE = 3
DARK_CELL_SHARE = 0.5
DOT_ALPHA = 0.6
MEDIAN_LINE_HALF_WIDTH = 0.25


def get_config_name(run_name: str) -> str:
    """return the config letter from a run name like A_seed42"""
    if RUN_SEED_SEPARATOR not in run_name:
        raise ValueError(f"Run name has no seed: {run_name}")
    return run_name.split(RUN_SEED_SEPARATOR)[0]


def find_runs(input_dir: Path) -> list[str]:
    """return the names of all runs that saved test predictions"""
    run_names = []
    for predictions_path in sorted(input_dir.glob(f"{PREDICTIONS_PREFIX}*.npz")):
        run_names.append(predictions_path.stem[len(PREDICTIONS_PREFIX) :])
    return run_names


def load_predictions(predictions_path: Path) -> dict:
    """return the saved test predictions of one run"""
    try:
        saved = np.load(predictions_path)
        return {
            "true_stages": saved["true_stages"],
            "predicted_stages": saved["predicted_stages"],
            "night_ids": saved["night_ids"],
            "recordings": saved["recordings"],
        }
    except (OSError, KeyError) as error:
        raise RuntimeError(f"Could not read {predictions_path}") from error


def load_run_row(results_path: Path) -> dict:
    """return the results row that one training run wrote"""
    try:
        with open(results_path, newline="") as results_file:
            return next(csv.DictReader(results_file))
    except (OSError, StopIteration) as error:
        raise RuntimeError(f"Could not read {results_path}") from error


def summarize_configs(run_rows: list[dict]) -> list[list]:
    """return one row per config with the mean and standard deviation over seeds"""
    rows_per_config = {}
    for run_row in run_rows:
        config_name = get_config_name(run_row["run"])
        if config_name not in rows_per_config:
            rows_per_config[config_name] = []
        rows_per_config[config_name].append(run_row)

    summary_rows = []
    for config_name in sorted(rows_per_config):
        config_rows = rows_per_config[config_name]
        first_row = config_rows[0]
        summary_row = [
            config_name,
            first_row["channels"],
            first_row["context"],
            len(config_rows),
        ]
        for metric in SUMMARY_METRICS:
            values = []
            for config_row in config_rows:
                values.append(float(config_row[metric]))
            # one seed has no spread so its standard deviation is left at zero
            spread = 0.0
            if len(values) > 1:
                spread = np.std(values, ddof=1)
            summary_row.append(round(float(np.mean(values)), 4))
            summary_row.append(round(float(spread), 4))
        summary_rows.append(summary_row)
    return summary_rows


def summary_header() -> list[str]:
    """return the column names of the summary table"""
    header = ["config", "channels", "context", "n_seeds"]
    for metric in SUMMARY_METRICS:
        header.append(f"{metric}_mean")
        header.append(f"{metric}_std")
    return header


def get_epoch_subjects(predictions: dict) -> np.ndarray:
    """return the subject ID of every test epoch"""
    night_subjects = []
    for recording_name in predictions["recordings"]:
        night_subjects.append(get_subject_id(str(recording_name)))
    return np.array(night_subjects)[predictions["night_ids"]]


def score_per_subject(run_name: str, predictions: dict) -> list[list]:
    """return accuracy and kappa for each test subject with their nights pooled"""
    epoch_subjects = get_epoch_subjects(predictions)
    rows = []
    for subject_id in sorted(set(epoch_subjects)):
        is_subject = epoch_subjects == subject_id
        true_stages = predictions["true_stages"][is_subject]
        predicted_stages = predictions["predicted_stages"][is_subject]
        accuracy = accuracy_score(true_stages, predicted_stages)
        kappa = cohen_kappa_score(true_stages, predicted_stages)
        rows.append(
            [
                run_name,
                get_config_name(run_name),
                subject_id,
                len(true_stages),
                round(accuracy, 4),
                round(kappa, 4),
            ]
        )
    return rows


def score_per_night(predictions: dict) -> dict:
    """return the kappa of every test night"""
    night_kappas = {}
    for night_id, recording_name in enumerate(predictions["recordings"]):
        is_night = predictions["night_ids"] == night_id
        night_kappas[str(recording_name)] = cohen_kappa_score(
            predictions["true_stages"][is_night],
            predictions["predicted_stages"][is_night],
        )
    return night_kappas


def choose_hypnogram_nights(night_kappas: dict) -> tuple[str, str]:
    """return the night with the median kappa and the night with the lowest kappa"""
    nights_by_kappa = sorted(night_kappas, key=night_kappas.get)
    median_night = nights_by_kappa[len(nights_by_kappa) // 2]
    worst_night = nights_by_kappa[0]
    return median_night, worst_night


def normalize_rows(counts: np.ndarray) -> np.ndarray:
    """return each row of a confusion matrix divided by its total"""
    row_totals = counts.sum(axis=1, keepdims=True)
    # a stage with no epochs keeps a row of zeros instead of dividing by zero
    row_totals[row_totals == 0] = 1
    return counts / row_totals


def plot_confusion(counts: np.ndarray, title: str, output_path: Path) -> None:
    """save a row-normalised confusion matrix with the share in each cell"""
    shares = normalize_rows(counts)
    figure, axis = plt.subplots(figsize=CONFUSION_FIGURE_SIZE)
    image = axis.imshow(shares, cmap="Blues", vmin=0, vmax=1)
    for true_index in STAGE_INDICES:
        for predicted_index in STAGE_INDICES:
            share = shares[true_index, predicted_index]
            text_color = "black"
            if share > DARK_CELL_SHARE:
                text_color = "white"
            axis.text(
                predicted_index,
                true_index,
                f"{share:.2f}",
                ha="center",
                va="center",
                color=text_color,
            )
    axis.set_xticks(STAGE_INDICES, STAGE_NAMES)
    axis.set_yticks(STAGE_INDICES, STAGE_NAMES)
    axis.set_xlabel("predicted stage")
    axis.set_ylabel("expert stage")
    axis.set_title(title)
    figure.colorbar(image, ax=axis, label="share of the expert stage")
    figure.tight_layout()
    figure.savefig(output_path, dpi=FIGURE_DPI)
    plt.close(figure)
    print(f"Wrote {output_path}")


def get_hypnogram_rows(stages: np.ndarray) -> np.ndarray:
    """return the hypnogram row of each stage with wake on row 0"""
    row_of_stage = np.zeros(len(STAGE_NAMES), dtype=int)
    for stage_index, stage_name in enumerate(STAGE_NAMES):
        row_of_stage[stage_index] = HYPNOGRAM_ORDER.index(stage_name)
    return row_of_stage[stages]


def plot_hypnogram(
    predictions: dict, recording_name: str, kappa: float, output_path: Path
) -> None:
    """save the expert and model hypnograms of one night one above the other"""
    night_id = list(predictions["recordings"]).index(recording_name)
    is_night = predictions["night_ids"] == night_id
    true_rows = get_hypnogram_rows(predictions["true_stages"][is_night])
    predicted_rows = get_hypnogram_rows(predictions["predicted_stages"][is_night])
    hours = np.arange(len(true_rows)) * EPOCH_SEC / SECONDS_PER_HOUR

    figure, axes = plt.subplots(2, 1, figsize=HYPNOGRAM_FIGURE_SIZE, sharex=True)
    axes[0].step(hours, true_rows, where="post", color=EXPERT_COLOR)
    axes[0].set_ylabel("expert")
    axes[1].step(hours, predicted_rows, where="post", color=MODEL_COLOR)
    axes[1].set_ylabel("model")
    for axis in axes:
        axis.set_yticks(range(len(HYPNOGRAM_ORDER)), HYPNOGRAM_ORDER)
        axis.invert_yaxis()
    # removed movement epochs are not tracked so short gaps do not show on this axis
    axes[1].set_xlabel("hours of saved epochs")
    axes[0].set_title(f"{recording_name} kappa {kappa:.2f}")
    figure.tight_layout()
    figure.savefig(output_path, dpi=FIGURE_DPI)
    plt.close(figure)
    print(f"Wrote {output_path}")


def plot_subject_kappas(subject_rows: list[list], output_path: Path) -> None:
    """save one dot per test subject and config with kappa averaged over seeds"""
    kappas_per_config = {}
    for _, config_name, subject_id, _, _, kappa in subject_rows:
        if config_name not in kappas_per_config:
            kappas_per_config[config_name] = {}
        if subject_id not in kappas_per_config[config_name]:
            kappas_per_config[config_name][subject_id] = []
        kappas_per_config[config_name][subject_id].append(kappa)

    config_names = sorted(kappas_per_config)
    figure, axis = plt.subplots(figsize=SUBJECT_FIGURE_SIZE)
    for config_index, config_name in enumerate(config_names):
        subject_means = []
        for subject_kappas in kappas_per_config[config_name].values():
            subject_means.append(np.mean(subject_kappas))
        axis.scatter(
            [config_index] * len(subject_means),
            subject_means,
            color=EXPERT_COLOR,
            alpha=DOT_ALPHA,
        )
        axis.hlines(
            np.median(subject_means),
            config_index - MEDIAN_LINE_HALF_WIDTH,
            config_index + MEDIAN_LINE_HALF_WIDTH,
            color=MODEL_COLOR,
        )
    axis.set_xticks(range(len(config_names)), config_names)
    axis.set_xlabel("input config")
    axis.set_ylabel("kappa per test subject")
    axis.set_title("dots are subjects and lines are medians")
    figure.tight_layout()
    figure.savefig(output_path, dpi=FIGURE_DPI)
    plt.close(figure)
    print(f"Wrote {output_path}")


def plot_tradeoff(summary_rows: list[list], output_path: Path) -> None:
    """save kappa against training time and against memory with one point per config"""
    header = summary_header()
    context_column = header.index("context")
    kappa_column = header.index("test_kappa_mean")
    figure, axes = plt.subplots(
        1, len(TRADEOFF_COSTS), figsize=TRADEOFF_FIGURE_SIZE, sharey=True
    )
    for axis, (cost_metric, cost_label) in zip(axes, TRADEOFF_COSTS, strict=True):
        cost_column = header.index(f"{cost_metric}_mean")
        drawn_labels = set()
        for summary_row in summary_rows:
            color = EXPERT_COLOR
            legend_label = "single epoch"
            if int(summary_row[context_column]) > SINGLE_EPOCH_CONTEXT:
                color = MODEL_COLOR
                legend_label = "with context"
            # matplotlib skips labels that start with an underscore so each group shows once
            if legend_label in drawn_labels:
                legend_label = f"_{legend_label}"
            else:
                drawn_labels.add(legend_label)
            axis.errorbar(
                summary_row[cost_column],
                summary_row[kappa_column],
                xerr=summary_row[cost_column + 1],
                yerr=summary_row[kappa_column + 1],
                fmt="o",
                color=color,
                capsize=ERROR_CAP_SIZE,
                label=legend_label,
            )
            axis.annotate(
                summary_row[0],
                (summary_row[cost_column], summary_row[kappa_column]),
                xytext=LABEL_OFFSET_POINTS,
                textcoords="offset points",
            )
        axis.set_xlabel(cost_label)
    axes[0].set_ylabel("test kappa")
    axes[0].legend()
    figure.suptitle("kappa against training cost with the mean and std over seeds")
    figure.tight_layout()
    figure.savefig(output_path, dpi=FIGURE_DPI)
    plt.close(figure)
    print(f"Wrote {output_path}")


def write_confusion(config_name: str, counts: np.ndarray, out_dir: Path) -> None:
    """save the confusion counts of one config as a CSV file and a figure"""
    count_rows = []
    for stage_index, stage_name in enumerate(STAGE_NAMES):
        count_rows.append([stage_name] + counts[stage_index].tolist())
    write_csv(
        out_dir / f"confusion_{config_name}.csv",
        ["expert_stage"] + STAGE_NAMES,
        count_rows,
    )
    plot_confusion(
        counts,
        f"config {config_name} test set",
        out_dir / f"confusion_{config_name}.png",
    )


def choose_best_run(summary_rows: list[list], run_names: list[str]) -> str:
    """return the first seed of the config with the highest mean kappa"""
    kappa_column = summary_header().index("test_kappa_mean")
    best_summary_row = summary_rows[0]
    for summary_row in summary_rows:
        if summary_row[kappa_column] > best_summary_row[kappa_column]:
            best_summary_row = summary_row
    best_config = best_summary_row[0]
    for run_name in sorted(run_names):
        if get_config_name(run_name) == best_config:
            return run_name
    raise ValueError(f"No run found for config {best_config}")


def main() -> None:
    """write the summary table per-subject scores confusion matrices and hypnograms"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        default="results/jinin/input_config",
        help="folder with the run CSVs and test predictions",
    )
    parser.add_argument(
        "--out", default="results/jinin/eval", help="folder for tables and figures"
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_names = find_runs(input_dir)
    if len(run_names) == 0:
        raise ValueError(f"No predictions found in {input_dir}")
    print(f"Found {len(run_names)} runs: {run_names}")

    run_rows = []
    for run_name in run_names:
        run_rows.append(load_run_row(input_dir / f"{run_name}.csv"))
    summary_rows = summarize_configs(run_rows)
    write_csv(out_dir / "summary.csv", summary_header(), summary_rows)
    plot_tradeoff(summary_rows, out_dir / "tradeoff.png")

    subject_rows = []
    counts_per_config = {}
    predictions_per_run = {}
    for run_name in run_names:
        predictions_path = input_dir / f"{PREDICTIONS_PREFIX}{run_name}.npz"
        predictions = load_predictions(predictions_path)
        predictions_per_run[run_name] = predictions
        subject_rows.extend(score_per_subject(run_name, predictions))

        config_name = get_config_name(run_name)
        run_counts = confusion_matrix(
            predictions["true_stages"],
            predictions["predicted_stages"],
            labels=STAGE_INDICES,
        )
        # adding the seeds together keeps one lucky or unlucky run from deciding
        if config_name not in counts_per_config:
            counts_per_config[config_name] = np.zeros_like(run_counts)
        counts_per_config[config_name] += run_counts

    subject_header = ["run", "config", "subject", "n_epochs", "accuracy", "kappa"]
    write_csv(out_dir / "per_subject.csv", subject_header, subject_rows)
    plot_subject_kappas(subject_rows, out_dir / "per_subject_kappa.png")

    for config_name in sorted(counts_per_config):
        write_confusion(config_name, counts_per_config[config_name], out_dir)

    best_run = choose_best_run(summary_rows, run_names)
    print(f"Hypnograms from {best_run}, the best config by mean kappa")

    best_predictions = predictions_per_run[best_run]
    night_kappas = score_per_night(best_predictions)
    median_night, worst_night = choose_hypnogram_nights(night_kappas)
    for label, recording_name in [("median", median_night), ("worst", worst_night)]:
        plot_hypnogram(
            best_predictions,
            recording_name,
            night_kappas[recording_name],
            out_dir / f"hypnogram_{label}_{recording_name}.png",
        )


if __name__ == "__main__":
    main()
