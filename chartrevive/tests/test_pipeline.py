import json
from pathlib import Path

import pytest

from chartrevive.eval.metrics import evaluate_truth
from chartrevive.eval.synth import SynthConfig, generate_one
from chartrevive.pipeline import PipelineOptions, _axis_from, run_pipeline
from chartrevive.vision.ticks import TickCandidate


def test_category_axis_from_text_ticks():
    ticks = [
        TickCandidate(pixel=100.0, value=None, text="Beijing"),
        TickCandidate(pixel=200.0, value=None, text="Shanghai"),
        TickCandidate(pixel=300.0, value=None, text="Shenzhen"),
    ]
    axis, _ = _axis_from(ticks, None, "auto", [], "x")
    assert axis.calibrated
    assert axis.scale == "category"
    assert axis.categories == ["Beijing", "Shanghai", "Shenzhen"]
    assert axis.pixel_to_value(200.0) == pytest.approx(1.0)

    y_axis, _ = _axis_from(ticks, None, "auto", [], "y")
    assert not y_axis.calibrated


def test_line_pipeline(tmp_path: Path):
    truth = generate_one(
        tmp_path,
        SynthConfig(chart_type="line", n_series=1, n_points=10, seed=3),
    )
    image_path = tmp_path / truth["image"]
    result = run_pipeline(
        image_path,
        PipelineOptions(chart_type="line", x_scale="linear", y_scale="linear"),
    )
    assert result.spec.axes["x"].calibrated
    assert result.spec.axes["y"].calibrated
    assert len(result.spec.series) == 1
    assert 8 <= len(result.spec.series[0].points) <= 30
    metrics = evaluate_truth(truth, result.spec)
    assert metrics["nrmse"] < 0.02


def test_scatter_pipeline(tmp_path: Path):
    truth = generate_one(
        tmp_path,
        SynthConfig(chart_type="scatter", n_series=2, n_points=8, seed=7),
    )
    result = run_pipeline(
        tmp_path / truth["image"],
        PipelineOptions(chart_type="scatter", x_scale="linear", y_scale="linear"),
    )
    assert len(result.spec.series) == 2
    assert sum(len(s.points) for s in result.spec.series) >= 14


def test_bar_pipeline(tmp_path: Path):
    truth = generate_one(
        tmp_path,
        SynthConfig(chart_type="bar", n_series=1, n_points=8, seed=11),
    )
    result = run_pipeline(
        tmp_path / truth["image"],
        PipelineOptions(chart_type="bar", x_scale="linear", y_scale="linear"),
    )
    assert len(result.spec.series) == 1
    assert len(result.spec.series[0].points) >= 6
    metrics = evaluate_truth(truth, result.spec)
    assert metrics["nrmse"] < 0.05


def test_bar_pipeline_extracts_error_bars(tmp_path: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 4), dpi=150)
    ax.bar([0, 1, 2], [3.0, 5.0, 4.0], yerr=[0.5, 0.8, 0.3], capsize=4)
    ax.set_xlabel("Category")
    ax.set_ylabel("Value")
    fig.tight_layout()
    image_path = tmp_path / "errbar.png"
    fig.savefig(image_path)
    plt.close(fig)

    result = run_pipeline(
        image_path,
        PipelineOptions(chart_type="bar", extract_labels=False),
    )
    points = [p for s in result.spec.series for p in s.points]
    assert len(points) >= 3
    errors = [p.y_err for p in points if p.y_err is not None]
    assert len(errors) >= 3
    assert all(0.2 < err < 1.0 for err in errors)


def test_line_pipeline_extracts_error_bars(tmp_path: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4), dpi=150)
    ax.errorbar(
        [1, 2, 3, 4, 5, 6],
        [2.0, 3.2, 2.8, 4.1, 3.7, 4.5],
        yerr=[0.3, 0.5, 0.4, 0.6, 0.3, 0.5],
        marker="o",
        capsize=4,
        linewidth=1.5,
    )
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    fig.tight_layout()
    image_path = tmp_path / "line_errbar.png"
    fig.savefig(image_path)
    plt.close(fig)

    result = run_pipeline(
        image_path,
        PipelineOptions(chart_type="line", extract_labels=False),
    )
    points = [p for s in result.spec.series for p in s.points]
    errors = [p.y_err for p in points if p.y_err is not None]
    assert len(errors) >= 4
    assert all(0.15 < err < 1.0 for err in errors)
