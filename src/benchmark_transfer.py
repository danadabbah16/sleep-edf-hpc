"""Measure host-to-CUDA transfer time for the full training split."""
import argparse

import torch

from src.data.dataset import SleepEDFDataset


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/processed")
    parser.add_argument("--repeats", type=int, default=5)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.repeats < 1:
        raise ValueError("--repeats must be at least 1")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; submit this benchmark on a GPU node")

    device = torch.device("cuda")
    train = SleepEDFDataset(args.data, "train")
    byte_count = (
        train.x.numel() * train.x.element_size()
        + train.y.numel() * train.y.element_size()
    )
    print(
        f"GPU: {torch.cuda.get_device_name(device)} | "
        f"training epochs: {len(train)} | payload: {byte_count / 1024**3:.3f} GiB"
    )

    def transfer():
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        x_gpu = train.x.to(device, non_blocking=False)
        y_gpu = train.y.to(device, non_blocking=False)
        end.record()
        end.synchronize()
        elapsed_ms = start.elapsed_time(end)
        del x_gpu, y_gpu
        return elapsed_ms

    transfer()  # Initialize CUDA and warm up the copy path.
    timings_ms = []
    for repeat in range(1, args.repeats + 1):
        elapsed_ms = transfer()
        timings_ms.append(elapsed_ms)
        bandwidth = byte_count / (elapsed_ms / 1000) / 1024**3
        print(
            f"Repeat {repeat}: {elapsed_ms:.2f} ms "
            f"({bandwidth:.2f} GiB/s)"
        )

    mean_ms = sum(timings_ms) / len(timings_ms)
    mean_bandwidth = byte_count / (mean_ms / 1000) / 1024**3
    print(
        f"Mean host-to-device transfer: {mean_ms:.2f} ms "
        f"({mean_bandwidth:.2f} GiB/s)"
    )


if __name__ == "__main__":
    main()
