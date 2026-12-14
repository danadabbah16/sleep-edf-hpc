"""unit tests for src/sleep_eval.py on small synthetic predictions"""

import sys

import numpy as np
import pytest

from src import sleep_eval
from src.eeg_review import write_csv
from src.sleep_eval import (
    SUMMARY_METRICS,
    choose_hypnogram_nights,
    get_config_name,
    get_hypnogram_rows,
    normalize_rows,
    plot_tradeoff,
    score_per_subject,
    summarize_configs,
    summary_header,
)

FAKE_RECORDINGS = np.array(["SC4011", "SC4012", "SC4021"])


def make_run_row(run_name, kappa):
    """return a fake results row where every metric is the given kappa"""
    run_row = {"run": run_name, "channels": "Fpz-Cz", "context": "1"}
    for metric in SUMMARY_METRICS:
        run_row[metric] = str(kappa)
    return run_row


def make_predictions():
    """return fake predictions for subject 01 with two nights and subject 02"""
    return {
        "true_stages": np.array([0, 1, 2, 3, 2, 4, 0, 2]),
        "predicted_stages": np.array([0, 1, 2, 2, 2, 4, 0, 3]),
        "night_ids": np.array([0, 0, 0, 1, 1, 1, 2, 2]),
        "recordings": FAKE_RECORDINGS,
    }


def test_config_name_comes_from_run_name():
    assert get_config_name("E_seed44") == "E"
    with pytest.raises(ValueError):
        get_config_name("baseline")


def test_summary_gives_mean_and_spread_over_seeds():
    run_rows = [make_run_row("A_seed42", 0.6), make_run_row("A_seed43", 0.8)]
    summary_rows = summarize_configs(run_rows)
    kappa_column = summary_header().index("test_kappa_mean")
    assert len(summary_rows) == 1
    assert summary_rows[0][3] == 2
    assert summary_rows[0][kappa_column] == 0.7
    assert summary_rows[0][kappa_column + 1] == round(np.std([0.6, 0.8], ddof=1), 4)


def test_subject_nights_are_pooled():
    rows = score_per_subject("A_seed42", make_predictions())
    subjects = []
    n_epochs = []
    for row in rows:
        subjects.append(row[2])
        n_epochs.append(row[3])
    assert subjects == ["01", "02"]
    assert n_epochs == [6, 2]


def test_hypnogram_nights_are_median_and_worst():
    night_kappas = {"SC4011": 0.2, "SC4012": 0.5, "SC4021": 0.9}
    assert choose_hypnogram_nights(night_kappas) == ("SC4012", "SC4011")


def test_confusion_rows_sum_to_one_or_stay_empty():
    counts = np.array([[3, 1], [0, 0]])
    shares = normalize_rows(counts)
    assert shares[0].tolist() == [0.75, 0.25]
    assert shares[1].tolist() == [0.0, 0.0]


def test_hypnogram_puts_wake_on_top_and_n3_at_the_bottom():
    rows = get_hypnogram_rows(np.array([0, 4, 1, 2, 3]))
    assert rows.tolist() == [0, 1, 2, 3, 4]


def test_tradeoff_figure_handles_both_context_groups(tmp_path):
    single_epoch_row = make_run_row("A_seed42", 0.6)
    context_row = make_run_row("E_seed42", 0.7)
    context_row["context"] = "3"
    summary_rows = summarize_configs([single_epoch_row, context_row])
    output_path = tmp_path / "tradeoff.png"
    plot_tradeoff(summary_rows, output_path)
    assert output_path.exists()


def test_full_run_writes_tables_and_figures(tmp_path, monkeypatch):
    input_dir = tmp_path / "input_config"
    input_dir.mkdir()
    for run_name, kappa in [("A_seed42", 0.6), ("B_seed42", 0.7)]:
        run_row = make_run_row(run_name, kappa)
        write_csv(
            input_dir / f"{run_name}.csv", list(run_row), [list(run_row.values())]
        )
        predictions = make_predictions()
        np.savez(input_dir / f"predictions_{run_name}.npz", **predictions)

    out_dir = tmp_path / "eval"
    command = ["sleep_eval", "--input-dir", str(input_dir), "--out", str(out_dir)]
    monkeypatch.setattr(sys, "argv", command)
    sleep_eval.main()

    for file_name in [
        "summary.csv",
        "tradeoff.png",
        "per_subject.csv",
        "per_subject_kappa.png",
    ]:
        assert (out_dir / file_name).exists()
    assert (out_dir / "confusion_A.png").exists()
    assert (out_dir / "confusion_B.csv").exists()
    assert len(list(out_dir.glob("hypnogram_*_*.png"))) == 2
