"""band occlusion saliency maps and spectral profiles for a trained input config model"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.signal import butter, sosfiltfilt, welch
from scipy.stats import spearmanr
from torch import nn
from torch.utils.data import DataLoader

from src.data.preprocess import EPOCH_LEN, SFREQ, STAGE_NAMES
from src.eeg_inputs import ContextWindowDataset
from src.eeg_review import write_csv
from src.models.cnn import SleepCNN
from src.sleep_eval import (
    DARK_CELL_SHARE,
    EXPERT_COLOR,
    FIGURE_DPI,
    MODEL_COLOR,
    get_config_name,
    load_run_row,
)
from src.train_input_config import (
    EVAL_BATCH_SIZE,
    SHORT_CHANNEL_NAMES,
    compute_metrics,
    predict,
)

# the classic EEG bands that the sleep scoring rules are written in
BANDS_HZ = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 12.0),
    "sigma": (12.0, 16.0),
    "beta": (16.0, 30.0),
}
BANDSTOP_ORDER = 4
CHANNEL_SEPARATOR = "+"
# saliency is smoothed over half a second because single sample gradients are spiky
SALIENCY_SMOOTHING_SAMPLES = SFREQ // 2
# the zoom uses a tenth of a second so single waves stay visible in its saliency
ZOOM_SMOOTHING_SAMPLES = SFREQ // 10
# the zoom shows 5 s because spindles and slow waves are too squashed to see at 30 s
ZOOM_SAMPLES = 5 * SFREQ
# 4 s welch windows give a frequency step of 0.25 Hz
WELCH_SAMPLES = 4 * SFREQ
SPECTRUM_MIN_HZ = 0.5
SPECTRUM_MAX_HZ = 30.0
DECIBELS_PER_POWER_DECADE = 10
STAGE_COLORS = ["#7f7f7f", "#2a78d6", "#2ca02c", "#9467bd", "#eb6834"]
BAND_SHADE_COLOR = "0.93"
# room above the top spectra for the band names
BAND_LABEL_PAD = 16
HEATMAP_FIGURE_SIZE = (6, 4)
SALIENCY_FIGURE_WIDTH = 10
SALIENCY_PAIR_INCHES = 1.8
SIGNAL_ROW_RATIO = 3
SALIENCY_ROW_RATIO = 1
SPECTRA_FIGURE_WIDTH = 11
SPECTRA_ROW_INCHES = 3.2
SIGNAL_COLOR = "black"
SIGNAL_LINE_WIDTH = 0.5
ZOOM_LINE_WIDTH = 0.8
SHADE_ALPHA = 0.15
# keeps the colour scale valid when no band changes any score
SMALLEST_COLOR_RANGE = 1e-6


def get_full_channel_names(channels_text: str) -> list[str]:
    """return the full channel names from a results value like Fpz-Cz+EOG"""
    channels = []
    for short_name in channels_text.split(CHANNEL_SEPARATOR):
        channels.append(SHORT_CHANNEL_NAMES[short_name])
    return channels


def load_model(model_path: Path, n_channels: int) -> nn.Module:
    """return a trained sleep CNN ready for evaluation"""
    model = SleepCNN(n_channels=n_channels)
    try:
        model.load_state_dict(torch.load(model_path))
    except (OSError, RuntimeError) as error:
        raise RuntimeError(f"Could not load model {model_path}") from error
    model.eval()
    return model


def remove_band(night: torch.Tensor, band_hz: tuple[float, float]) -> torch.Tensor:
    """return a copy of one night with one frequency band filtered out"""
    n_epochs, n_channels, epoch_length = night.shape
    # filtering the whole night at once avoids edge artefacts at every 30 s cut
    continuous = night.numpy().transpose(1, 0, 2).reshape(n_channels, -1)
    filter_sections = butter(
        BANDSTOP_ORDER, band_hz, btype="bandstop", fs=SFREQ, output="sos"
    )
    filtered = sosfiltfilt(filter_sections, continuous, axis=-1)
    epochs = filtered.reshape(n_channels, n_epochs, epoch_length).transpose(1, 0, 2)
    return torch.from_numpy(np.ascontiguousarray(epochs, dtype=np.float32))


def compute_f1_drops(baseline_metrics: dict, occluded_metrics: dict) -> np.ndarray:
    """return how much the F1 of each stage fell after the occlusion"""
    return baseline_metrics["per_stage_f1"] - occluded_metrics["per_stage_f1"]


def run_band_occlusion(
    model: nn.Module, test_data: ContextWindowDataset, baseline_metrics: dict
) -> tuple[list[list], np.ndarray]:
    """return one row per band with the F1 drops and the drops as a band by stage grid"""
    loader = DataLoader(test_data, batch_size=EVAL_BATCH_SIZE)
    original_nights = test_data.nights
    rows = []
    drop_grid = np.zeros((len(BANDS_HZ), len(STAGE_NAMES)))
    for band_index, (band_name, band_hz) in enumerate(BANDS_HZ.items()):
        occluded_nights = []
        for night in original_nights:
            occluded_nights.append(remove_band(night, band_hz))
        test_data.nights = occluded_nights
        true_stages, predicted_stages = predict(model, loader)
        occluded_metrics = compute_metrics(true_stages, predicted_stages)

        f1_drops = compute_f1_drops(baseline_metrics, occluded_metrics)
        drop_grid[band_index] = f1_drops
        macro_f1_drop = baseline_metrics["macro_f1"] - occluded_metrics["macro_f1"]
        rows.append(
            [band_name, band_hz[0], band_hz[1], round(macro_f1_drop, 4)]
            + np.round(f1_drops, 4).tolist()
        )
        print(f"Without {band_name}: macro F1 drops by {macro_f1_drop:.3f}")
    test_data.nights = original_nights
    return rows, drop_grid


def format_drop(drop: float) -> str:
    """return an F1 drop with two decimals for a heatmap cell"""
    # adding zero turns a rounded minus zero into a plain zero
    return f"{round(drop, 2) + 0.0:.2f}"


def plot_occlusion_heatmap(
    drop_grid: np.ndarray, title: str, output_path: Path
) -> None:
    """save the F1 drops as a band by stage heatmap with the value in each cell"""
    # a colour scale centred on zero shows gains in blue and drops in red
    largest_change = max(np.abs(drop_grid).max(), SMALLEST_COLOR_RANGE)
    figure, axis = plt.subplots(figsize=HEATMAP_FIGURE_SIZE)
    image = axis.imshow(
        drop_grid, cmap="RdBu_r", vmin=-largest_change, vmax=largest_change
    )
    for band_index in range(len(BANDS_HZ)):
        for stage_index in range(len(STAGE_NAMES)):
            drop = drop_grid[band_index, stage_index]
            text_color = "black"
            if abs(drop) > DARK_CELL_SHARE * largest_change:
                text_color = "white"
            axis.text(
                stage_index,
                band_index,
                format_drop(drop),
                ha="center",
                va="center",
                color=text_color,
            )
    band_labels = []
    for band_name, (low_hz, high_hz) in BANDS_HZ.items():
        band_labels.append(f"{band_name} {low_hz:g}-{high_hz:g} Hz")
    axis.set_xticks(range(len(STAGE_NAMES)), STAGE_NAMES)
    axis.set_yticks(range(len(BANDS_HZ)), band_labels)
    axis.set_xlabel("stage")
    axis.set_ylabel("band removed")
    axis.set_title(title)
    figure.colorbar(image, ax=axis, label="drop in F1")
    figure.tight_layout()
    figure.savefig(output_path, dpi=FIGURE_DPI)
    plt.close(figure)
    print(f"Wrote {output_path}")


def compute_saliency(model: nn.Module, window: torch.Tensor) -> np.ndarray:
    """return the absolute gradient of the predicted stage score for every sample"""
    model.eval()
    window = window.clone().unsqueeze(0).requires_grad_(True)
    scores = model(window)
    predicted_stage = scores.argmax(dim=1).item()
    scores[0, predicted_stage].backward()
    return window.grad[0].abs().numpy()


def smooth(values: np.ndarray, n_samples: int) -> np.ndarray:
    """return a moving average of each row over the given number of samples"""
    kernel = np.ones(n_samples) / n_samples
    smoothed = np.zeros_like(values)
    for row_index in range(len(values)):
        smoothed[row_index] = np.convolve(values[row_index], kernel, mode="same")
    return smoothed


def choose_saliency_examples(
    true_stages: np.ndarray, predicted_stages: np.ndarray, seed: int
) -> dict:
    """return one correctly predicted window per stage picked at random with a fixed seed"""
    # a seeded random pick among correct predictions avoids hand picking pretty examples
    random_generator = np.random.default_rng(seed)
    examples = {}
    for stage_index, stage_name in enumerate(STAGE_NAMES):
        is_correct = (true_stages == stage_index) & (predicted_stages == stage_index)
        correct_indices = np.flatnonzero(is_correct)
        if len(correct_indices) > 0:
            examples[stage_name] = int(random_generator.choice(correct_indices))
    return examples


def find_zoom_window(smoothed_saliency: np.ndarray) -> tuple[int, int, int]:
    """return the channel and the first and last sample of the zoom on the top saliency"""
    window_length = smoothed_saliency.shape[1]
    peak = np.argmax(smoothed_saliency)
    zoom_channel, peak_sample = np.unravel_index(peak, smoothed_saliency.shape)
    zoom_start = peak_sample - ZOOM_SAMPLES // 2
    zoom_start = max(0, min(zoom_start, window_length - ZOOM_SAMPLES))
    return int(zoom_channel), int(zoom_start), int(zoom_start + ZOOM_SAMPLES)


def draw_signal_and_saliency(
    signal_axis: plt.Axes,
    saliency_axis: plt.Axes,
    seconds: np.ndarray,
    signal: np.ndarray,
    saliency: np.ndarray,
    saliency_top: float,
    line_width: float,
) -> None:
    """draw one signal trace with its saliency strip below it on the same time range"""
    signal_axis.plot(seconds, signal, color=SIGNAL_COLOR, linewidth=line_width)
    saliency_axis.fill_between(seconds, saliency, color=MODEL_COLOR)
    saliency_axis.set_ylim(0, saliency_top)
    signal_axis.set_xlim(seconds[0], seconds[-1])
    saliency_axis.set_xlim(seconds[0], seconds[-1])
    # the signal is z-scored so its tick values carry no meaning
    signal_axis.set_yticks([])
    saliency_axis.set_yticks([])
    signal_axis.tick_params(labelbottom=False)
    saliency_axis.tick_params(labelbottom=False)


def plot_saliency(
    window: np.ndarray,
    saliency: np.ndarray,
    channels: list[str],
    title: str,
    output_path: Path,
) -> None:
    """save each channel with a saliency strip below it and a zoom on the top saliency"""
    n_channels, window_length = window.shape
    seconds = np.arange(window_length) / SFREQ
    smoothed_saliency = smooth(saliency, SALIENCY_SMOOTHING_SAMPLES)
    zoom_channel, zoom_start, zoom_end = find_zoom_window(smoothed_saliency)
    # all strips share one scale so the channels can be compared
    saliency_top = smoothed_saliency.max()

    height_ratios = []
    for _ in range(n_channels + 1):
        height_ratios.append(SIGNAL_ROW_RATIO)
        height_ratios.append(SALIENCY_ROW_RATIO)
    figure, axes = plt.subplots(
        len(height_ratios),
        1,
        figsize=(SALIENCY_FIGURE_WIDTH, SALIENCY_PAIR_INCHES * (n_channels + 1)),
        gridspec_kw={"height_ratios": height_ratios},
        layout="constrained",
    )
    for channel_index, channel in enumerate(channels):
        signal_axis = axes[2 * channel_index]
        draw_signal_and_saliency(
            signal_axis,
            axes[2 * channel_index + 1],
            seconds,
            window[channel_index],
            smoothed_saliency[channel_index],
            saliency_top,
            SIGNAL_LINE_WIDTH,
        )
        signal_axis.set_ylabel(channel)
        # the centre epoch is the one being staged when the window has neighbours
        if window_length > EPOCH_LEN:
            centre_start = (window_length - EPOCH_LEN) / 2 / SFREQ
            signal_axis.axvspan(
                centre_start,
                centre_start + EPOCH_LEN / SFREQ,
                color=EXPERT_COLOR,
                alpha=SHADE_ALPHA,
            )
        if channel_index == zoom_channel:
            signal_axis.axvspan(
                seconds[zoom_start],
                seconds[zoom_end - 1],
                color=MODEL_COLOR,
                alpha=SHADE_ALPHA,
            )

    zoom_saliency = smooth(
        saliency[zoom_channel : zoom_channel + 1], ZOOM_SMOOTHING_SAMPLES
    )[0, zoom_start:zoom_end]
    zoom_signal_axis = axes[-2]
    zoom_saliency_axis = axes[-1]
    # lighter smoothing gives taller peaks so the zoom strip gets its own scale
    draw_signal_and_saliency(
        zoom_signal_axis,
        zoom_saliency_axis,
        seconds[zoom_start:zoom_end],
        window[zoom_channel, zoom_start:zoom_end],
        zoom_saliency,
        zoom_saliency.max(),
        ZOOM_LINE_WIDTH,
    )
    zoom_signal_axis.set_ylabel(channels[zoom_channel])
    zoom_signal_axis.set_title(
        f"5 s zoom on {channels[zoom_channel]} with saliency smoothed over "
        f"{ZOOM_SMOOTHING_SAMPLES / SFREQ:g} s"
    )
    last_channel_saliency_axis = axes[2 * n_channels - 1]
    last_channel_saliency_axis.tick_params(labelbottom=True)
    last_channel_saliency_axis.set_xlabel("seconds")
    zoom_saliency_axis.tick_params(labelbottom=True)
    zoom_saliency_axis.set_xlabel("seconds")
    axes[0].set_title(f"{title} with saliency in orange below each trace")
    figure.savefig(output_path, dpi=FIGURE_DPI)
    plt.close(figure)
    print(f"Wrote {output_path}")


def run_saliency(
    model: nn.Module,
    test_data: ContextWindowDataset,
    true_stages: np.ndarray,
    predicted_stages: np.ndarray,
    channels: list[str],
    run_name: str,
    seed: int,
    out_dir: Path,
) -> list[list]:
    """save one saliency figure per stage and return the random model check rows"""
    examples = choose_saliency_examples(true_stages, predicted_stages, seed)

    # a model with random weights should give a different map if the map is meaningful
    torch.manual_seed(seed)
    random_model = SleepCNN(n_channels=len(channels))
    random_model.eval()

    check_rows = []
    for stage_name, window_index in examples.items():
        window, _ = test_data[window_index]
        saliency = compute_saliency(model, window)
        random_saliency = compute_saliency(random_model, window)
        correlation = spearmanr(saliency.ravel(), random_saliency.ravel()).statistic

        night_id = test_data.night_ids[window_index]
        recording_name = test_data.recordings[night_id]
        epoch_id = test_data.epoch_ids[window_index]
        check_rows.append(
            [stage_name, recording_name, epoch_id, round(float(correlation), 4)]
        )
        plot_saliency(
            window.numpy(),
            saliency,
            channels,
            f"{run_name} {stage_name} {recording_name} epoch {epoch_id}",
            out_dir / f"saliency_{run_name}_{stage_name}.png",
        )
    return check_rows


def compute_stage_spectra(
    test_data: ContextWindowDataset, stage_of_window: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """return the frequencies and the mean power per stage and channel of centre epochs"""
    night_ids = np.array(test_data.night_ids)
    epoch_ids = np.array(test_data.epoch_ids)
    n_channels = test_data.nights[0].shape[1]
    n_frequencies = WELCH_SAMPLES // 2 + 1
    power_sums = np.zeros((len(STAGE_NAMES), n_channels, n_frequencies))
    stage_counts = np.zeros(len(STAGE_NAMES))
    frequencies = np.zeros(n_frequencies)
    for night_id, night in enumerate(test_data.nights):
        is_night = night_ids == night_id
        if not is_night.any():
            continue
        centre_epochs = night.numpy()[epoch_ids[is_night]]
        frequencies, power = welch(
            centre_epochs, fs=SFREQ, nperseg=WELCH_SAMPLES, axis=-1
        )
        night_stages = stage_of_window[is_night]
        for stage_index in range(len(STAGE_NAMES)):
            is_stage = night_stages == stage_index
            power_sums[stage_index] += power[is_stage].sum(axis=0)
            stage_counts[stage_index] += is_stage.sum()

    # a stage that never occurs gets no curve instead of a division by zero
    mean_power = np.full_like(power_sums, np.nan)
    for stage_index in range(len(STAGE_NAMES)):
        if stage_counts[stage_index] > 0:
            mean_power[stage_index] = (
                power_sums[stage_index] / stage_counts[stage_index]
            )
    return frequencies, mean_power


def to_decibels(power: np.ndarray) -> np.ndarray:
    """return power on a decibel scale"""
    return DECIBELS_PER_POWER_DECADE * np.log10(power)


def plot_spectra(
    frequencies: np.ndarray,
    power_by_labels: dict,
    channels: list[str],
    title: str,
    output_path: Path,
) -> None:
    """save the mean spectrum of each stage per channel for each kind of label"""
    in_range = (frequencies >= SPECTRUM_MIN_HZ) & (frequencies <= SPECTRUM_MAX_HZ)
    figure, axes = plt.subplots(
        len(channels),
        len(power_by_labels),
        figsize=(SPECTRA_FIGURE_WIDTH, SPECTRA_ROW_INCHES * len(channels)),
        sharey="row",
        squeeze=False,
    )
    for column_index, (labels_name, mean_power) in enumerate(power_by_labels.items()):
        for channel_index, channel in enumerate(channels):
            axis = axes[channel_index, column_index]
            for band_index, (band_name, (low_hz, high_hz)) in enumerate(
                BANDS_HZ.items()
            ):
                if band_index % 2 == 0:
                    axis.axvspan(low_hz, high_hz, color=BAND_SHADE_COLOR)
                if channel_index == 0:
                    axis.text(
                        (low_hz + high_hz) / 2,
                        1.0,
                        band_name,
                        transform=axis.get_xaxis_transform(),
                        ha="center",
                        va="bottom",
                    )
            for stage_index, stage_name in enumerate(STAGE_NAMES):
                stage_power = mean_power[stage_index, channel_index, in_range]
                if np.isnan(stage_power).any():
                    continue
                axis.plot(
                    frequencies[in_range],
                    to_decibels(stage_power),
                    color=STAGE_COLORS[stage_index],
                    label=stage_name,
                )
            axis.set_xlim(SPECTRUM_MIN_HZ, SPECTRUM_MAX_HZ)
            axis.set_title(f"{channel} by {labels_name} stage", pad=BAND_LABEL_PAD)
            axes[channel_index, 0].set_ylabel("power in dB")
        axes[-1, column_index].set_xlabel("frequency in Hz")
    axes[0, 0].legend()
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(output_path, dpi=FIGURE_DPI)
    plt.close(figure)
    print(f"Wrote {output_path}")


def make_spectra_rows(
    frequencies: np.ndarray, power_by_labels: dict, channels: list[str]
) -> tuple[list[str], list[list]]:
    """return the header and one row of decibel values per labels stage and channel"""
    in_range = (frequencies >= SPECTRUM_MIN_HZ) & (frequencies <= SPECTRUM_MAX_HZ)
    header = ["labels", "stage", "channel"]
    for frequency in frequencies[in_range]:
        header.append(f"{frequency:g}_hz")
    rows = []
    for labels_name, mean_power in power_by_labels.items():
        for stage_index, stage_name in enumerate(STAGE_NAMES):
            for channel_index, channel in enumerate(channels):
                stage_power = mean_power[stage_index, channel_index, in_range]
                decibels = np.round(to_decibels(stage_power), 3).tolist()
                rows.append([labels_name, stage_name, channel] + decibels)
    return header, rows


def main() -> None:
    """run band occlusion saliency maps and spectral profiles for one trained run"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="run name like A_seed42")
    parser.add_argument(
        "--data",
        default="data/processed_multichannel",
        help="folder with the multi-channel .npz files and splits.json",
    )
    parser.add_argument(
        "--input-dir",
        default="results/jinin/input_config",
        help="folder with the run CSVs",
    )
    parser.add_argument(
        "--models-dir", default="results", help="folder with the model checkpoints"
    )
    parser.add_argument(
        "--out",
        default="results/jinin/interpretability",
        help="folder for tables and figures",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_row = load_run_row(Path(args.input_dir) / f"{args.run}.csv")
    channels = get_full_channel_names(run_row["channels"])
    context = int(run_row["context"])
    print(f"Run {args.run}: config {get_config_name(args.run)}, channels {channels}")
    print(f"Context {context}")

    model_path = Path(args.models_dir) / f"model_jinin_{args.run}.pt"
    model = load_model(model_path, len(channels))
    test_data = ContextWindowDataset(args.data, "test", channels, context)
    print(f"Loaded {len(test_data)} test windows")

    loader = DataLoader(test_data, batch_size=EVAL_BATCH_SIZE)
    true_stages, predicted_stages = predict(model, loader)
    baseline_metrics = compute_metrics(true_stages, predicted_stages)
    print(f"No occlusion: macro F1 {baseline_metrics['macro_f1']:.3f}")

    occlusion_rows, drop_grid = run_band_occlusion(model, test_data, baseline_metrics)
    occlusion_header = ["band", "low_hz", "high_hz", "macro_f1_drop"]
    for stage_name in STAGE_NAMES:
        occlusion_header.append(f"f1_drop_{stage_name}")
    write_csv(
        out_dir / f"band_occlusion_{args.run}.csv", occlusion_header, occlusion_rows
    )
    plot_occlusion_heatmap(
        drop_grid,
        f"{args.run} drop in test F1 per removed band",
        out_dir / f"band_occlusion_{args.run}.png",
    )

    check_rows = run_saliency(
        model,
        test_data,
        true_stages,
        predicted_stages,
        channels,
        args.run,
        args.seed,
        out_dir,
    )
    check_header = ["stage", "recording", "epoch", "spearman_vs_random_model"]
    write_csv(out_dir / f"saliency_check_{args.run}.csv", check_header, check_rows)

    frequencies, expert_power = compute_stage_spectra(test_data, true_stages)
    _, model_power = compute_stage_spectra(test_data, predicted_stages)
    power_by_labels = {"expert": expert_power, "model": model_power}
    spectra_header, spectra_rows = make_spectra_rows(
        frequencies, power_by_labels, channels
    )
    write_csv(out_dir / f"spectra_{args.run}.csv", spectra_header, spectra_rows)
    plot_spectra(
        frequencies,
        power_by_labels,
        channels,
        f"{args.run} test set mean spectrum per stage",
        out_dir / f"spectra_{args.run}.png",
    )


if __name__ == "__main__":
    main()
