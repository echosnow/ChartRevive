import json
from pathlib import Path

import pytest

from chartrevive.eval.metrics import evaluate_truth
from chartrevive.eval.synth import SynthConfig, generate_one
from chartrevive.pipeline import PipelineOptions, run_pipeline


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
