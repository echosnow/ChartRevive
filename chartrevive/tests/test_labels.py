from pathlib import Path

from chartrevive.eval.synth import SynthConfig, generate_one
from chartrevive.pipeline import PipelineOptions, run_pipeline


def test_axis_labels_and_legend(tmp_path: Path):
    truth = generate_one(
        tmp_path,
        SynthConfig(chart_type="line", n_series=1, n_points=10, seed=2),
    )
    result = run_pipeline(
        tmp_path / truth["image"],
        PipelineOptions(chart_type="line", x_scale="linear", y_scale="linear"),
    )
    assert "Time" in result.spec.axes["x"].label
    assert "Response" in result.spec.axes["y"].label
    assert result.spec.series
    assert result.spec.series[0].name.lower().startswith("series")
