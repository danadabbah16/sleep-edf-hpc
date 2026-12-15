"""Plot DDP scaling results, keeping device and node configurations separate.

Usage:
    python scripts/plot_ddp.py --input results/ddp_cpu.csv --output results/plots
"""
import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def read_rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def ddp_rows(rows):
    return [r for r in rows if r.get("world_size") or r.get("run", "").startswith("ddp")]


def group_rows(rows):
    """Group rows by device and node count, then retain worker counts as x values."""
    groups = defaultdict(lambda: defaultdict(list))
    for row in ddp_rows(rows):
        device = (row.get("device") or "unknown").lower()
        nodes = int(row.get("nodes") or 1)
        workers = int(row.get("world_size") or row.get("workers") or 1)
        if device == "cuda" and workers == 1:
            row = dict(row)
            row["speedup"] = "1"
            row["efficiency"] = "1"
        groups[(device, nodes)][workers].append(row)
    return dict(groups)


def measurable_communication_rows(rows):
    measured = []
    for row in ddp_rows(rows):
        raw_time = row.get("comm_time_s", "")
        if raw_time is None or raw_time == "":
            continue
        try:
            communication_time = float(raw_time)
        except ValueError as exc:
            raise ValueError(
                f"Invalid comm_time_s value for run {row.get('run')}: {raw_time}"
            ) from exc
        if communication_time > 0:
            measured.append(row)
    return measured


def summarize_metric(rows, field):
    values = []
    for row in rows:
        raw_value = row.get(field, "")
        if raw_value is None or raw_value == "":
            continue
        try:
            values.append(float(raw_value))
        except ValueError as exc:
            raise ValueError(f"Invalid {field} value for run {row.get('run')}: {raw_value}") from exc
    if not values:
        return None

    median = statistics.median(values)
    return median, median - min(values), max(values) - median


def plot_metric(groups, field, ylabel, filename, output, percent=False):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    colors = plt.get_cmap("tab10")
    series_colors = {
        ("cpu", 1): "#2a78d6",
        ("cpu", 2): "#eb6834",
        ("cuda", 1): "#4c78a8",
        ("cuda", 2): "#e45756",
    }
    markers = ("o", "s", "^", "D", "v", "P")
    worker_counts = sorted({workers for series in groups.values() for workers in series})
    plotted = False
    if field == "speedup":
        ax.plot(worker_counts, worker_counts, "--", color="#777777", label="Ideal")
    elif field == "efficiency":
        ax.axhline(1.0, linestyle="--", color="#777777", label="Ideal")

    for series_index, ((device, nodes), by_workers) in enumerate(sorted(groups.items())):
        x_values = []
        medians = []
        lower_errors = []
        upper_errors = []
        for workers, rows in sorted(by_workers.items()):
            summary = summarize_metric(rows, field)
            if summary is None:
                continue
            median, lower, upper = summary
            x_values.append(workers)
            medians.append(median)
            lower_errors.append(lower)
            upper_errors.append(upper)
        if not x_values:
            continue

        label = f"{device.upper()}, {nodes} node" + ("" if nodes == 1 else "s")
        ax.errorbar(
            x_values,
            medians,
            yerr=[lower_errors, upper_errors],
            color=series_colors.get((device, nodes), colors(series_index % 10)),
            marker=markers[series_index % len(markers)],
            linewidth=2,
            markersize=6,
            capsize=4,
            label=label,
        )
        plotted = True

    if not plotted:
        plt.close(fig)
        raise ValueError(f"No values found for DDP metric {field}")

    ax.set_xlabel("DDP workers")
    ax.set_ylabel(ylabel)
    ax.grid(True, color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    if percent:
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output / filename)
    plt.close(fig)
    print(f"Saved {output / filename}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="results/ddp_cpu.csv")
    parser.add_argument("--comm-input",
                        help="Optional separate CSV of communication-only checks")
    parser.add_argument("--output", default="results/plots")
    args = parser.parse_args()

    rows = read_rows(args.input)
    groups = group_rows(rows)
    if not groups:
        raise SystemExit("No DDP rows found. Run distributed jobs before plotting.")

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    plot_metric(groups, "speedup", "Speedup", "ddp_speedup.svg", output)
    plot_metric(groups, "efficiency", "Parallel efficiency", "ddp_efficiency.svg",
                output, percent=True)
    plot_metric(groups, "throughput_samples_s", "Throughput (samples/s)",
                "ddp_throughput.svg", output)

    comm_rows = rows + (read_rows(args.comm_input) if args.comm_input else [])
    comm_groups = group_rows(measurable_communication_rows(comm_rows))
    if comm_groups:
        plot_metric(comm_groups, "comm_fraction", "Estimated communication fraction",
                    "ddp_comm_fraction.svg", output, percent=True)
    else:
        print("No positive communication-time estimates found; skipped communication plot.")


if __name__ == "__main__":
    main()
