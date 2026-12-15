import matplotlib

matplotlib.use("Agg")

from scripts.plot_ddp import (
    group_rows,
    main,
    measurable_communication_rows,
    summarize_metric,
)


def test_group_rows_separates_device_and_node_count():
    rows = [
        {"run": "ddp_cpu_1n", "device": "cpu", "nodes": "1", "world_size": "2"},
        {"run": "ddp_cpu_2n", "device": "cpu", "nodes": "2", "world_size": "2"},
        {"run": "ddp_gpu_1n", "device": "cuda", "nodes": "1", "world_size": "2"},
    ]

    groups = group_rows(rows)

    assert set(groups) == {("cpu", 1), ("cpu", 2), ("cuda", 1)}
    assert len(groups[("cpu", 1)][2]) == 1


def test_group_rows_treats_single_gpu_run_as_its_own_reference():
    row = {
        "run": "ddp_gpu_1g_r1",
        "device": "cuda",
        "nodes": "1",
        "world_size": "1",
        "speedup": "11.8123",
        "efficiency": "11.8123",
    }

    groups = group_rows([row])

    assert groups[("cuda", 1)][1][0]["speedup"] == "1"
    assert groups[("cuda", 1)][1][0]["efficiency"] == "1"
    assert row["speedup"] == "11.8123"


def test_summarize_metric_returns_median_and_full_range():
    rows = [{"train_time_s": "10"}, {"train_time_s": "12"}, {"train_time_s": "100"}]

    assert summarize_metric(rows, "train_time_s") == (12, 2, 88)


def test_summarize_metric_ignores_blank_values_but_keeps_zero():
    rows = [{"comm_fraction": ""}, {"comm_fraction": "0"}, {"comm_fraction": "0.2"}]

    assert summarize_metric(rows, "comm_fraction") == (0.1, 0.1, 0.1)


def test_measurable_communication_rows_excludes_unresolved_zero_estimates():
    rows = [
        {"run": "ddp_old", "comm_time_s": "0", "comm_fraction": "0"},
        {"run": "ddp_check", "comm_time_s": "0.01", "comm_fraction": "0.2"},
    ]

    assert [row["run"] for row in measurable_communication_rows(rows)] == ["ddp_check"]


def test_main_writes_metric_plots_for_input_rows(tmp_path, monkeypatch):
    input_path = tmp_path / "results.csv"
    input_path.write_text(
        "run,device,nodes,world_size,speedup,efficiency,throughput_samples_s,comm_time_s,comm_fraction\n"
        "ddp_cpu,cpu,2,2,1.5,0.75,1000,0.01,0.2\n",
        encoding="utf-8",
    )
    output_path = tmp_path / "plots"
    monkeypatch.setattr(
        "sys.argv",
        ["plot_ddp.py", "--input", str(input_path), "--output", str(output_path)],
    )

    main()

    assert {
        "ddp_speedup.svg",
        "ddp_efficiency.svg",
        "ddp_throughput.svg",
        "ddp_comm_fraction.svg",
    } == {path.name for path in output_path.glob("*.svg")}
