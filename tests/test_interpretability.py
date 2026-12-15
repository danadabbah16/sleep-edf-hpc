"""unit tests for src/interpretability.py on small synthetic data"""

import sys
from types import SimpleNamespace

import numpy as np
import torch
from test_train_input_config import write_fake_dataset

from src import interpretability, train_input_config
from src.data.preprocess import EPOCH_LEN, SFREQ, STAGE_NAMES
from src.interpretability import (
    BANDS_HZ,
    SALIENCY_SMOOTHING_SAMPLES,
    ZOOM_SAMPLES,
    ZOOM_SMOOTHING_SAMPLES,
    choose_saliency_examples,
    compute_f1_drops,
    compute_saliency,
    compute_stage_spectra,
    find_zoom_window,
    format_drop,
    get_full_channel_names,
    remove_band,
    smooth,
)
from src.models.cnn import SleepCNN

N_TEST_EPOCHS = 20
SLOW_WAVE_HZ = 2.0
ALPHA_WAVE_HZ = 10.0
# the filter should remove almost all of the band and keep almost all of the rest
MAX_SHARE_LEFT_IN_BAND = 0.01
MIN_SHARE_KEPT_OUTSIDE_BAND = 0.95


def get_amplitude_at(signal, frequency_hz):
    """return the spectrum amplitude of a signal at one frequency"""
    spectrum = np.abs(np.fft.rfft(signal))
    frequencies = np.fft.rfftfreq(len(signal), d=1 / SFREQ)
    return spectrum[np.argmin(np.abs(frequencies - frequency_hz))]


def make_two_wave_night():
    """return a fake night of one channel with a slow wave plus an alpha wave"""
    seconds = np.arange(N_TEST_EPOCHS * EPOCH_LEN) / SFREQ
    signal = np.sin(2 * np.pi * SLOW_WAVE_HZ * seconds) + np.sin(
        2 * np.pi * ALPHA_WAVE_HZ * seconds
    )
    epochs = signal.reshape(N_TEST_EPOCHS, 1, EPOCH_LEN).astype(np.float32)
    return torch.from_numpy(epochs)


def test_drop_labels_never_show_minus_zero():
    assert format_drop(-0.0005) == "0.00"
    assert format_drop(-0.0334) == "-0.03"
    assert format_drop(0.7189) == "0.72"


def test_zoom_smoothing_keeps_a_single_spike_taller():
    spike = np.zeros((1, ZOOM_SAMPLES))
    spike[0, ZOOM_SAMPLES // 2] = 1.0
    light_peak = smooth(spike, ZOOM_SMOOTHING_SAMPLES).max()
    heavy_peak = smooth(spike, SALIENCY_SMOOTHING_SAMPLES).max()
    assert light_peak == 1 / ZOOM_SMOOTHING_SAMPLES
    assert heavy_peak == 1 / SALIENCY_SMOOTHING_SAMPLES
    assert light_peak > heavy_peak


def test_removing_alpha_keeps_the_slow_wave():
    night = make_two_wave_night()
    filtered = remove_band(night, BANDS_HZ["alpha"])
    original_signal = night.numpy().ravel()
    filtered_signal = filtered.numpy().ravel()
    assert filtered.shape == night.shape
    alpha_left = get_amplitude_at(filtered_signal, ALPHA_WAVE_HZ)
    alpha_before = get_amplitude_at(original_signal, ALPHA_WAVE_HZ)
    slow_left = get_amplitude_at(filtered_signal, SLOW_WAVE_HZ)
    slow_before = get_amplitude_at(original_signal, SLOW_WAVE_HZ)
    assert alpha_left < MAX_SHARE_LEFT_IN_BAND * alpha_before
    assert slow_left > MIN_SHARE_KEPT_OUTSIDE_BAND * slow_before


def test_f1_drop_is_baseline_minus_occluded():
    baseline = {"per_stage_f1": np.array([0.9, 0.4, 0.8, 0.7, 0.6])}
    occluded = {"per_stage_f1": np.array([0.9, 0.3, 0.8, 0.2, 0.7])}
    drops = compute_f1_drops(baseline, occluded)
    assert np.allclose(drops, [0.0, 0.1, 0.0, 0.5, -0.1])


def test_channel_names_come_from_results_value():
    assert get_full_channel_names("Fpz-Cz+EOG") == ["EEG Fpz-Cz", "EOG horizontal"]


def test_saliency_has_one_value_per_input_sample():
    torch.manual_seed(0)
    model = SleepCNN(n_channels=2)
    window = torch.randn(2, 3 * EPOCH_LEN)
    saliency = compute_saliency(model, window)
    assert saliency.shape == (2, 3 * EPOCH_LEN)
    assert saliency.min() >= 0


def test_examples_are_correct_predictions_and_repeatable():
    true_stages = np.array([0, 0, 1, 2, 3, 4, 4, 2])
    predicted_stages = np.array([0, 1, 1, 2, 2, 4, 4, 2])
    examples = choose_saliency_examples(true_stages, predicted_stages, seed=1)
    assert "N3" not in examples
    for stage_name, window_index in examples.items():
        stage_index = STAGE_NAMES.index(stage_name)
        assert true_stages[window_index] == stage_index
        assert predicted_stages[window_index] == stage_index
    assert examples == choose_saliency_examples(true_stages, predicted_stages, seed=1)


def test_zoom_window_is_centred_on_the_peak_and_stays_inside():
    saliency = np.zeros((2, 3 * EPOCH_LEN))
    saliency[1, 4000] = 1.0
    assert find_zoom_window(saliency) == (
        1,
        4000 - ZOOM_SAMPLES // 2,
        4000 + ZOOM_SAMPLES // 2,
    )
    saliency[0, 10] = 2.0
    assert find_zoom_window(saliency) == (0, 0, ZOOM_SAMPLES)


def test_stage_spectra_show_the_slow_wave_in_n3():
    seconds = np.arange(EPOCH_LEN) / SFREQ
    slow_epoch = np.sin(2 * np.pi * SLOW_WAVE_HZ * seconds)
    alpha_epoch = np.sin(2 * np.pi * ALPHA_WAVE_HZ * seconds)
    epochs = np.stack([alpha_epoch, slow_epoch, alpha_epoch, slow_epoch])
    night = torch.from_numpy(epochs[:, np.newaxis, :].astype(np.float32))
    fake_data = SimpleNamespace(
        nights=[night], night_ids=[0, 0, 0, 0], epoch_ids=[0, 1, 2, 3]
    )
    w_and_n3 = np.array([0, 3, 0, 3])
    frequencies, mean_power = compute_stage_spectra(fake_data, w_and_n3)
    slow_bin = np.argmin(np.abs(frequencies - SLOW_WAVE_HZ))
    alpha_bin = np.argmin(np.abs(frequencies - ALPHA_WAVE_HZ))
    n3_index = STAGE_NAMES.index("N3")
    assert mean_power[n3_index, 0, slow_bin] > mean_power[n3_index, 0, alpha_bin]
    assert mean_power[0, 0, alpha_bin] > mean_power[0, 0, slow_bin]
    assert np.isnan(mean_power[STAGE_NAMES.index("REM")]).all()


def test_full_run_writes_occlusion_and_saliency_files(tmp_path, monkeypatch):
    write_fake_dataset(tmp_path)
    results_dir = tmp_path / "input_config"
    models_dir = tmp_path / "models"
    train_command = [
        "train_input_config",
        "--data",
        str(tmp_path),
        "--channels",
        "Fpz-Cz",
        "EOG",
        "--context",
        "3",
        "--epochs",
        "1",
        "--batch-size",
        "4",
        "--run-name",
        "A_seed42",
        "--results-dir",
        str(results_dir),
        "--models-dir",
        str(models_dir),
    ]
    monkeypatch.setattr(sys, "argv", train_command)
    train_input_config.main()

    out_dir = tmp_path / "interpretability"
    command = [
        "interpretability",
        "--run",
        "A_seed42",
        "--data",
        str(tmp_path),
        "--input-dir",
        str(results_dir),
        "--models-dir",
        str(models_dir),
        "--out",
        str(out_dir),
    ]
    monkeypatch.setattr(sys, "argv", command)
    interpretability.main()

    assert (out_dir / "band_occlusion_A_seed42.csv").exists()
    assert (out_dir / "band_occlusion_A_seed42.png").exists()
    assert (out_dir / "saliency_check_A_seed42.csv").exists()
    assert len(list(out_dir.glob("saliency_A_seed42_*.png"))) > 0
    assert (out_dir / "spectra_A_seed42.csv").exists()
    assert (out_dir / "spectra_A_seed42.png").exists()
