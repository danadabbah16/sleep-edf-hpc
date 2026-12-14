"""unit tests for src/train_input_config.py on small synthetic data"""

import csv
import json
import sys

import numpy as np

from src import train_input_config
from src.data.preprocess import EPOCH_LEN, STAGE_NAMES
from src.eeg_inputs import ALL_CHANNELS, EDGE_MARGIN
from src.train_input_config import compute_metrics

N_FAKE_EPOCHS = 12
FAKE_SPLITS = {"train": ["SC4001"], "val": ["SC4011"], "test": ["SC4021"]}


def write_fake_dataset(data_dir):
    """write one random multi-channel night per split and the split file"""
    random_generator = np.random.default_rng(0)
    for recordings in FAKE_SPLITS.values():
        for recording_name in recordings:
            shape = (N_FAKE_EPOCHS, len(ALL_CHANNELS), EPOCH_LEN)
            epochs = random_generator.standard_normal(shape).astype(np.float32)
            stage_labels = np.arange(N_FAKE_EPOCHS) % len(STAGE_NAMES)
            np.savez(data_dir / f"{recording_name}.npz", x=epochs, y=stage_labels)
    (data_dir / "splits.json").write_text(json.dumps(FAKE_SPLITS))


def test_metrics_are_perfect_for_perfect_predictions():
    true_stages = np.array([0, 1, 2, 3, 4, 2])
    metrics = compute_metrics(true_stages, true_stages.copy())
    assert metrics["accuracy"] == 1.0
    assert metrics["macro_f1"] == 1.0
    assert metrics["kappa"] == 1.0
    assert metrics["per_stage_f1"].tolist() == [1.0] * len(STAGE_NAMES)


def test_kappa_is_zero_when_always_guessing_one_stage():
    true_stages = np.array([0, 1, 2, 3, 4, 2])
    always_n2 = np.full(len(true_stages), 2)
    metrics = compute_metrics(true_stages, always_n2)
    assert metrics["kappa"] == 0.0


def test_full_run_saves_results_predictions_and_model(tmp_path, monkeypatch):
    write_fake_dataset(tmp_path)
    results_dir = tmp_path / "results"
    command = [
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
        "tiny",
        "--results-dir",
        str(results_dir),
        "--models-dir",
        str(tmp_path / "models"),
    ]
    monkeypatch.setattr(sys, "argv", command)
    train_input_config.main()

    with open(results_dir / "tiny.csv") as results_file:
        rows = list(csv.DictReader(results_file))
    assert len(rows) == 1
    assert rows[0]["channels"] == "Fpz-Cz+EOG"
    assert rows[0]["input_shape"] == f"2x{3 * EPOCH_LEN}"

    predictions = np.load(results_dir / "predictions_tiny.npz")
    n_test_windows = N_FAKE_EPOCHS - 2 * EDGE_MARGIN
    assert len(predictions["predicted_stages"]) == n_test_windows
    assert predictions["recordings"].tolist() == FAKE_SPLITS["test"]
    assert (tmp_path / "models" / "model_jinin_tiny.pt").exists()
