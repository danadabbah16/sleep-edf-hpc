"""multi-channel EEG/EOG inputs for sleep staging"""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import mne
import numpy as np
import torch

from src.data.dataset import SleepEDFDataset
from src.data.preprocess import (
    BANDPASS,
    EPOCH_SEC,
    SFREQ,
    STAGE_NAMES,
    find_pairs,
    load_recording,
)

# the saved files keep the channels in this order
ALL_CHANNELS = ["EEG Fpz-Cz", "EEG Pz-Oz", "EOG horizontal"]
SPLITS_FILE_NAME = "splits.json"
META_FILE_NAME = "meta.json"
SUBJECT_ID_START = 3
SUBJECT_ID_END = 5
# every config drops the same edge epochs so that they all predict the same targets
EDGE_MARGIN = 2


def load_multichannel_recording(
    psg_path: Path, hypnogram_path: Path, channels: list[str]
) -> tuple[np.ndarray, np.ndarray]:
    """return one night as epochs of shape (n_epochs, n_channels, 3000) and its stage labels"""
    if len(channels) == 0:
        raise ValueError("Give at least one channel")
    if len(set(channels)) != len(channels):
        raise ValueError(f"Channels must not repeat: {channels}")

    channel_epochs = []
    stage_labels = None
    for channel in channels:
        try:
            epochs, channel_labels = load_recording(psg_path, hypnogram_path, channel)
        except Exception as error:
            raise RuntimeError(f"Could not read {channel} from {psg_path}") from error

        # the labels have to match because all the channels share one hypnogram
        if stage_labels is not None and not np.array_equal(
            channel_labels, stage_labels
        ):
            raise ValueError(f"{channel} gives different epochs in {psg_path}")
        stage_labels = channel_labels
        channel_epochs.append(epochs)

    multichannel_epochs = np.stack(channel_epochs, axis=1)
    return multichannel_epochs, stage_labels


def check_matches_baseline(recordings: dict, baseline_meta_path: Path) -> None:
    """raise an error if the epoch count of any night differs from the baseline"""
    try:
        baseline_recordings = json.loads(baseline_meta_path.read_text())["recordings"]
    except (OSError, KeyError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Could not read {baseline_meta_path}") from error

    if sorted(recordings) != sorted(baseline_recordings):
        raise ValueError(f"Recordings differ from {baseline_meta_path}")
    for recording_name in recordings:
        n_epochs = recordings[recording_name]["n_epochs"]
        baseline_n_epochs = baseline_recordings[recording_name]["n_epochs"]
        if n_epochs != baseline_n_epochs:
            raise ValueError(
                f"{recording_name}: {n_epochs} epochs, baseline has {baseline_n_epochs}"
            )


def preprocess_all_nights(raw_dir: Path, out_dir: Path) -> dict:
    """save one multi-channel .npz per night and return a summary per night"""
    recording_pairs = find_pairs(raw_dir)
    if len(recording_pairs) == 0:
        raise ValueError(f"No PSG/hypnogram pairs found in {raw_dir}")
    print(f"Found {len(recording_pairs)} recordings in {raw_dir}")

    recordings = {}
    for recording_name, psg_path, hypnogram_path in recording_pairs:
        epochs, stage_labels = load_multichannel_recording(
            psg_path, hypnogram_path, ALL_CHANNELS
        )
        output_path = out_dir / f"{recording_name}.npz"
        try:
            np.savez_compressed(output_path, x=epochs, y=stage_labels)
        except OSError as error:
            raise RuntimeError(f"Could not write {output_path}") from error

        stage_counts = np.bincount(stage_labels, minlength=len(STAGE_NAMES))
        recordings[recording_name] = {
            "subject": recording_name[SUBJECT_ID_START:SUBJECT_ID_END],
            "n_epochs": len(stage_labels),
            "counts": stage_counts.tolist(),
        }
        print(f"{recording_name}: {epochs.shape} epochs x channels x samples")
    return recordings


class ContextWindowDataset(SleepEDFDataset):
    """epochs joined with their neighbours in time and labelled with the centre stage"""

    def __init__(self, data_dir: Path, split: str, channels: list[str], context: int):
        # the parent init is skipped because it joins all nights and loses their edges
        data_dir = Path(data_dir)
        if context < 1 or context % 2 == 0:
            raise ValueError(f"Context must be an odd number, got {context}")
        half_width = context // 2
        if half_width > EDGE_MARGIN:
            raise ValueError(
                f"Context {context} is too wide for edge margin {EDGE_MARGIN}"
            )

        channel_indices = []
        for channel in channels:
            if channel not in ALL_CHANNELS:
                raise ValueError(f"Unknown channel {channel}, use {ALL_CHANNELS}")
            channel_indices.append(ALL_CHANNELS.index(channel))

        splits_path = data_dir / SPLITS_FILE_NAME
        try:
            recordings = json.loads(splits_path.read_text())[split]
        except (OSError, KeyError, json.JSONDecodeError) as error:
            raise RuntimeError(
                f"Could not read split {split} from {splits_path}"
            ) from error

        self.nights = []
        self.night_ids = []
        self.epoch_ids = []
        target_labels = []
        for night_id, recording_name in enumerate(recordings):
            night_path = data_dir / f"{recording_name}.npz"
            try:
                night = np.load(night_path)
                epochs = night["x"][:, channel_indices, :]
                stage_labels = night["y"]
            except (OSError, KeyError) as error:
                raise RuntimeError(f"Could not read {night_path}") from error
            self.nights.append(torch.from_numpy(epochs))

            for epoch_id in range(EDGE_MARGIN, len(stage_labels) - EDGE_MARGIN):
                self.night_ids.append(night_id)
                self.epoch_ids.append(epoch_id)
                target_labels.append(stage_labels[epoch_id])

        self.half_width = half_width
        self.recordings = recordings
        self.y = torch.tensor(target_labels, dtype=torch.int64)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        """return one window of shape (n_channels, 3000 x context) and its centre stage"""
        night = self.nights[self.night_ids[index]]
        centre = self.epoch_ids[index]
        window = night[centre - self.half_width : centre + self.half_width + 1]
        joined_window = torch.cat(list(window), dim=1)
        return joined_window, self.y[index]


def main() -> None:
    """preprocess all nights with three channels and copy the subject split"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw",
        default="data/raw/sleep-cassette",
        help="folder with the Sleep-EDF EDF files",
    )
    parser.add_argument(
        "--baseline",
        default="data/processed",
        help="baseline folder with splits.json and meta.json",
    )
    parser.add_argument(
        "--out",
        default="data/processed_multichannel",
        help="folder for the multi-channel .npz files",
    )
    args = parser.parse_args()

    baseline_dir = Path(args.baseline)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Command: python -m src.eeg_inputs {' '.join(sys.argv[1:])}")
    print(f"MNE {mne.__version__}, NumPy {np.__version__}")
    print(f"Channels: {ALL_CHANNELS}")

    start_time = time.perf_counter()
    recordings = preprocess_all_nights(Path(args.raw), out_dir)
    preprocess_seconds = time.perf_counter() - start_time

    # every config has to use the same epochs as the baseline to compare them fairly
    check_matches_baseline(recordings, baseline_dir / META_FILE_NAME)
    shutil.copy(baseline_dir / SPLITS_FILE_NAME, out_dir / SPLITS_FILE_NAME)

    meta = {
        "channels": ALL_CHANNELS,
        "sfreq": SFREQ,
        "epoch_sec": EPOCH_SEC,
        "bandpass_hz": BANDPASS,
        "stage_names": STAGE_NAMES,
        "n_recordings": len(recordings),
        "preprocess_seconds": round(preprocess_seconds, 1),
        "recordings": recordings,
    }
    (out_dir / META_FILE_NAME).write_text(json.dumps(meta, indent=2))
    print(f"Saved {len(recordings)} nights to {out_dir} in {preprocess_seconds:.0f} s")
    print(f"Copied {SPLITS_FILE_NAME} from {baseline_dir}")


if __name__ == "__main__":
    main()
