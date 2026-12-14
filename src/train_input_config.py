"""train the sleep CNN on one input config and record its cost and accuracy"""

import argparse
import csv
import os
import resource
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import sklearn
import torch
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
from torch import nn
from torch.utils.data import DataLoader

from src.data.preprocess import STAGE_NAMES
from src.eeg_inputs import ContextWindowDataset
from src.models.cnn import SleepCNN
from src.train import set_seed

SHORT_CHANNEL_NAMES = {
    "Fpz-Cz": "EEG Fpz-Cz",
    "Pz-Oz": "EEG Pz-Oz",
    "EOG": "EOG horizontal",
}
EVAL_BATCH_SIZE = 256
BYTES_PER_MB = 1024 * 1024
BYTES_PER_KB = 1024
STAGE_INDICES = list(range(len(STAGE_NAMES)))


def parse_args() -> argparse.Namespace:
    """read the command line options"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        default="data/processed_multichannel",
        help="folder with the multi-channel .npz files and splits.json",
    )
    parser.add_argument(
        "--channels",
        nargs="+",
        required=True,
        choices=list(SHORT_CHANNEL_NAMES),
        help="channels to use as input",
    )
    parser.add_argument(
        "--context", type=int, default=1, help="epochs per window, 1 3 or 5"
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3, help="learning rate")
    parser.add_argument(
        "--threads",
        type=int,
        default=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")),
        help="CPU threads for PyTorch",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-name", required=True)
    parser.add_argument(
        "--results-dir",
        default="results/jinin/input_config",
        help="folder for the results CSV and test predictions",
    )
    parser.add_argument(
        "--models-dir", default="results", help="folder for the model checkpoint"
    )
    return parser.parse_args()


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
) -> float:
    """train for one pass over the data and return the mean loss"""
    model.train()
    total_loss = 0.0
    n_samples = 0
    for windows, stage_labels in loader:
        optimizer.zero_grad()
        loss = loss_fn(model(windows), stage_labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(stage_labels)
        n_samples += len(stage_labels)
    return total_loss / n_samples


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader) -> tuple[np.ndarray, np.ndarray]:
    """return the true and predicted stages for every window in the loader"""
    model.eval()
    true_batches = []
    predicted_batches = []
    for windows, stage_labels in loader:
        scores = model(windows)
        true_batches.append(stage_labels)
        predicted_batches.append(scores.argmax(dim=1))
    true_stages = torch.cat(true_batches).numpy()
    predicted_stages = torch.cat(predicted_batches).numpy()
    return true_stages, predicted_stages


def compute_metrics(true_stages: np.ndarray, predicted_stages: np.ndarray) -> dict:
    """return accuracy macro F1 kappa and the F1 of each stage"""
    per_stage_f1 = f1_score(
        true_stages,
        predicted_stages,
        average=None,
        labels=STAGE_INDICES,
        zero_division=0,
    )
    macro_f1 = f1_score(
        true_stages,
        predicted_stages,
        average="macro",
        labels=STAGE_INDICES,
        zero_division=0,
    )
    return {
        "accuracy": accuracy_score(true_stages, predicted_stages),
        "macro_f1": macro_f1,
        "kappa": cohen_kappa_score(true_stages, predicted_stages),
        "per_stage_f1": per_stage_f1,
    }


def peak_memory_mb() -> float:
    """return the peak memory this process has used so far in MB"""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # linux reports the peak in kilobytes and macOS in bytes
    if sys.platform != "darwin":
        peak = peak * BYTES_PER_KB
    return peak / BYTES_PER_MB


def write_results_row(results_path: Path, row: dict) -> None:
    """write one run as a CSV file with a header line"""
    try:
        with open(results_path, "w", newline="") as results_file:
            writer = csv.DictWriter(results_file, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)
    except OSError as error:
        raise RuntimeError(f"Could not write {results_path}") from error


def main() -> None:
    """train one input config and save its results row and test predictions"""
    args = parse_args()
    set_seed(args.seed)
    torch.set_num_threads(args.threads)
    channels = []
    for short_name in args.channels:
        channels.append(SHORT_CHANNEL_NAMES[short_name])

    print(f"Command: python -m src.train_input_config {' '.join(sys.argv[1:])}")
    print(f"PyTorch {torch.__version__}, NumPy {np.__version__}")
    print(f"scikit-learn {sklearn.__version__}, threads {args.threads}")
    print(f"Channels {channels}, context {args.context}, seed {args.seed}")

    start_time = time.perf_counter()
    train_data = ContextWindowDataset(args.data, "train", channels, args.context)
    val_data = ContextWindowDataset(args.data, "val", channels, args.context)
    test_data = ContextWindowDataset(args.data, "test", channels, args.context)
    data_load_seconds = time.perf_counter() - start_time
    input_shape = tuple(train_data[0][0].shape)
    print(
        f"Loaded {len(train_data)} train, {len(val_data)} val and "
        f"{len(test_data)} test windows of shape {input_shape} "
        f"in {data_load_seconds:.1f} s"
    )

    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=EVAL_BATCH_SIZE)
    test_loader = DataLoader(test_data, batch_size=EVAL_BATCH_SIZE)

    model = SleepCNN(n_channels=len(channels))
    loss_fn = nn.CrossEntropyLoss(weight=train_data.class_weights())
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    results_dir = Path(args.results_dir)
    models_dir = Path(args.models_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / f"model_jinin_{args.run_name}.pt"

    best_val_macro_f1 = -1.0
    train_seconds = 0.0
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.perf_counter()
        mean_loss = train_one_epoch(model, train_loader, loss_fn, optimizer)
        epoch_seconds = time.perf_counter() - epoch_start
        train_seconds += epoch_seconds

        val_true, val_predicted = predict(model, val_loader)
        val_metrics = compute_metrics(val_true, val_predicted)
        print(
            f"Epoch {epoch} loss {mean_loss:.3f} "
            f"val acc {val_metrics['accuracy']:.3f} "
            f"val macro F1 {val_metrics['macro_f1']:.3f} "
            f"in {epoch_seconds:.1f} s "
            f"({len(train_data) / epoch_seconds:.0f} samples/s)"
        )
        # keep the best model by validation macro F1 like the baseline does
        if val_metrics["macro_f1"] > best_val_macro_f1:
            best_val_macro_f1 = val_metrics["macro_f1"]
            torch.save(model.state_dict(), model_path)

    model.load_state_dict(torch.load(model_path))
    val_true, val_predicted = predict(model, val_loader)
    val_metrics = compute_metrics(val_true, val_predicted)
    true_stages, predicted_stages = predict(model, test_loader)
    test_metrics = compute_metrics(true_stages, predicted_stages)

    predictions_path = results_dir / f"predictions_{args.run_name}.npz"
    np.savez(
        predictions_path,
        true_stages=true_stages,
        predicted_stages=predicted_stages,
        night_ids=np.array(test_data.night_ids),
        epoch_ids=np.array(test_data.epoch_ids),
        recordings=np.array(test_data.recordings),
    )

    row = {
        "run": args.run_name,
        "date": datetime.now().isoformat(timespec="seconds"),
        "device": "cpu",
        "nodes": 1,
        "workers": 1,
        "threads": args.threads,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "epochs": args.epochs,
        "seed": args.seed,
        "data_load_s": round(data_load_seconds, 2),
        "train_time_s": round(train_seconds, 2),
        "time_per_epoch_s": round(train_seconds / args.epochs, 2),
        "throughput_samples_s": round(len(train_data) * args.epochs / train_seconds, 1),
        "val_accuracy": round(val_metrics["accuracy"], 4),
        "val_macro_f1": round(val_metrics["macro_f1"], 4),
        "test_accuracy": round(test_metrics["accuracy"], 4),
        "test_macro_f1": round(test_metrics["macro_f1"], 4),
    }
    for stage_name, stage_f1 in zip(STAGE_NAMES, test_metrics["per_stage_f1"]):
        row[f"test_f1_{stage_name}"] = round(stage_f1, 4)
    row["test_kappa"] = round(test_metrics["kappa"], 4)
    row["channels"] = "+".join(args.channels)
    row["context"] = args.context
    row["input_shape"] = f"{input_shape[0]}x{input_shape[1]}"
    row["peak_memory_mb"] = round(peak_memory_mb(), 1)
    row["slurm_job"] = os.environ.get("SLURM_JOB_ID", "local")

    results_path = results_dir / f"{args.run_name}.csv"
    write_results_row(results_path, row)
    print(
        f"Test acc {test_metrics['accuracy']:.3f} "
        f"macro F1 {test_metrics['macro_f1']:.3f} kappa {test_metrics['kappa']:.3f}"
    )
    print(f"Saved {results_path}, {predictions_path} and {model_path}")


if __name__ == "__main__":
    main()
