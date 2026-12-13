"""unit tests for src/eeg_inputs.py on small synthetic data"""

import json

import numpy as np
import pytest

from src import eeg_inputs
from src.data.preprocess import EPOCH_LEN, STAGE_NAMES
from src.eeg_inputs import (
    EDGE_MARGIN,
    ContextWindowDataset,
    check_matches_baseline,
    load_multichannel_recording,
)

N_FAKE_EPOCHS = 4
FAKE_LABELS = np.array([0, 2, 3, 4])
# each fake channel gets its own value to make the order testable
FAKE_CHANNEL_VALUES = {"EEG Fpz-Cz": 1.0, "EEG Pz-Oz": 2.0, "EOG horizontal": 3.0}


def fake_load_recording(psg_path, hypnogram_path, channel):
    """return fake epochs and labels instead of reading an EDF file"""
    if channel not in FAKE_CHANNEL_VALUES:
        raise ValueError(f"no channel {channel}")
    epochs = np.full((N_FAKE_EPOCHS, EPOCH_LEN), FAKE_CHANNEL_VALUES[channel])
    return epochs.astype(np.float32), FAKE_LABELS.copy()


@pytest.fixture
def fake_reader(monkeypatch):
    monkeypatch.setattr(eeg_inputs, "load_recording", fake_load_recording)


def test_stacking_gives_epochs_channels_samples(fake_reader):
    channels = ["EEG Fpz-Cz", "EEG Pz-Oz", "EOG horizontal"]
    epochs, labels = load_multichannel_recording("psg", "hyp", channels)
    assert epochs.shape == (N_FAKE_EPOCHS, 3, EPOCH_LEN)
    assert labels.tolist() == FAKE_LABELS.tolist()


def test_stacking_keeps_channel_order(fake_reader):
    channels = ["EOG horizontal", "EEG Fpz-Cz"]
    epochs, _ = load_multichannel_recording("psg", "hyp", channels)
    assert epochs[0, 0, 0] == 3.0
    assert epochs[0, 1, 0] == 1.0


def test_single_channel_keeps_channel_axis(fake_reader):
    epochs, _ = load_multichannel_recording("psg", "hyp", ["EEG Fpz-Cz"])
    assert epochs.shape == (N_FAKE_EPOCHS, 1, EPOCH_LEN)


def test_mismatched_labels_raise(monkeypatch):
    def load_with_shifted_eog(psg_path, hypnogram_path, channel):
        epochs, labels = fake_load_recording(psg_path, hypnogram_path, channel)
        if channel == "EOG horizontal":
            labels = np.roll(labels, 1)
        return epochs, labels

    monkeypatch.setattr(eeg_inputs, "load_recording", load_with_shifted_eog)
    with pytest.raises(ValueError):
        load_multichannel_recording("psg", "hyp", ["EEG Fpz-Cz", "EOG horizontal"])


def test_missing_channel_names_the_channel(fake_reader):
    with pytest.raises(RuntimeError, match="EMG submental"):
        load_multichannel_recording("psg", "hyp", ["EEG Fpz-Cz", "EMG submental"])


def test_rejects_empty_or_repeated_channels(fake_reader):
    with pytest.raises(ValueError):
        load_multichannel_recording("psg", "hyp", [])
    with pytest.raises(ValueError):
        load_multichannel_recording("psg", "hyp", ["EEG Fpz-Cz", "EEG Fpz-Cz"])


def write_baseline_meta(tmp_path, n_epochs_per_recording):
    """write a small baseline meta.json and return its path"""
    recordings = {}
    for recording_name, n_epochs in n_epochs_per_recording.items():
        recordings[recording_name] = {"n_epochs": n_epochs}
    meta_path = tmp_path / "meta.json"
    meta_path.write_text(json.dumps({"recordings": recordings}))
    return meta_path


def test_check_matches_baseline_accepts_same_counts(tmp_path):
    meta_path = write_baseline_meta(tmp_path, {"SC4001": 10, "SC4002": 12})
    recordings = {"SC4001": {"n_epochs": 10}, "SC4002": {"n_epochs": 12}}
    check_matches_baseline(recordings, meta_path)


def test_check_matches_baseline_rejects_different_counts(tmp_path):
    meta_path = write_baseline_meta(tmp_path, {"SC4001": 10})
    with pytest.raises(ValueError):
        check_matches_baseline({"SC4001": {"n_epochs": 9}}, meta_path)


def test_check_matches_baseline_rejects_missing_night(tmp_path):
    meta_path = write_baseline_meta(tmp_path, {"SC4001": 10, "SC4002": 12})
    with pytest.raises(ValueError):
        check_matches_baseline({"SC4001": {"n_epochs": 10}}, meta_path)


# each fake epoch is filled with its night number times 100 plus its epoch number
NIGHT_VALUE_STEP = 100
FAKE_NIGHT_LENGTHS = {"SC4001": 8, "SC4002": 6}


def write_fake_nights(tmp_path):
    """write small multi-channel nights and a split file and return the folder"""
    for night_id, (recording_name, n_epochs) in enumerate(FAKE_NIGHT_LENGTHS.items()):
        epochs = np.zeros((n_epochs, len(FAKE_CHANNEL_VALUES), EPOCH_LEN), np.float32)
        for epoch_id in range(n_epochs):
            epochs[epoch_id] = night_id * NIGHT_VALUE_STEP + epoch_id
        stage_labels = np.arange(n_epochs) % 5
        np.savez(tmp_path / f"{recording_name}.npz", x=epochs, y=stage_labels)
    splits = {"train": list(FAKE_NIGHT_LENGTHS)}
    (tmp_path / "splits.json").write_text(json.dumps(splits))
    return tmp_path


def test_context_window_shape(tmp_path):
    data_dir = write_fake_nights(tmp_path)
    dataset = ContextWindowDataset(
        data_dir, "train", ["EEG Fpz-Cz", "EOG horizontal"], 3
    )
    window, _ = dataset[0]
    assert window.shape == (2, 3 * EPOCH_LEN)


def test_edges_are_dropped_in_every_night(tmp_path):
    data_dir = write_fake_nights(tmp_path)
    dataset = ContextWindowDataset(data_dir, "train", ["EEG Fpz-Cz"], 1)
    expected_length = 0
    for n_epochs in FAKE_NIGHT_LENGTHS.values():
        expected_length += n_epochs - 2 * EDGE_MARGIN
    assert len(dataset) == expected_length


def test_window_holds_neighbours_in_time_order(tmp_path):
    data_dir = write_fake_nights(tmp_path)
    dataset = ContextWindowDataset(data_dir, "train", ["EEG Fpz-Cz"], 5)
    window, label = dataset[0]
    first_samples = window[0, ::EPOCH_LEN].tolist()
    assert first_samples == [0.0, 1.0, 2.0, 3.0, 4.0]
    assert label == EDGE_MARGIN % 5


def test_windows_never_cross_into_another_night(tmp_path):
    data_dir = write_fake_nights(tmp_path)
    dataset = ContextWindowDataset(data_dir, "train", ["EEG Fpz-Cz"], 5)
    for index in range(len(dataset)):
        window, _ = dataset[index]
        night_numbers = window[0, ::EPOCH_LEN] // NIGHT_VALUE_STEP
        assert night_numbers.min() == night_numbers.max()


def test_all_contexts_share_the_same_targets(tmp_path):
    data_dir = write_fake_nights(tmp_path)
    no_context = ContextWindowDataset(data_dir, "train", ["EEG Fpz-Cz"], 1)
    wide_context = ContextWindowDataset(data_dir, "train", ["EEG Fpz-Cz"], 5)
    assert no_context.y.tolist() == wide_context.y.tolist()


def test_class_weights_come_from_the_targets(tmp_path):
    data_dir = write_fake_nights(tmp_path)
    dataset = ContextWindowDataset(data_dir, "train", ["EEG Fpz-Cz"], 3)
    assert dataset.class_weights().shape == (len(STAGE_NAMES),)


def test_rejects_bad_context_or_channel(tmp_path):
    data_dir = write_fake_nights(tmp_path)
    with pytest.raises(ValueError):
        ContextWindowDataset(data_dir, "train", ["EEG Fpz-Cz"], 2)
    with pytest.raises(ValueError):
        ContextWindowDataset(data_dir, "train", ["EEG Fpz-Cz"], 2 * EDGE_MARGIN + 3)
    with pytest.raises(ValueError):
        ContextWindowDataset(data_dir, "train", ["EMG submental"], 1)
