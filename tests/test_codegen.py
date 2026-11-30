from pathlib import Path

import pandas as pd

from chartrevive.codegen.generator import load_style, render_code
from chartrevive.codegen.runner import run_figure_code
from chartrevive.schema import AxisSpec, ChartSpec, DataPoint, Series


def make_spec() -> ChartSpec:
    spec = ChartSpec(chart_type="line")
    spec.axes["x"] = AxisSpec(scale="linear", calibrated=True, a=0.1, b=0.0)
    spec.axes["y"] = AxisSpec(scale="linear", calibrated=True, a=-0.1, b=1.0)
    spec.series = [
        Series(
            name="control",
            color="#0072B2",
            points=[
                DataPoint(x=1, y=0.5, confidence=0.9),
                DataPoint(x=2, y=0.7, confidence=0.9),
                DataPoint(x=3, y=0.6, confidence=0.9),
            ],
        )
    ]
    return spec


def test_render_and_run_code(tmp_path: Path):
    spec = make_spec()
    style = load_style("default")
    code = render_code(spec, style)
    assert "pd.read_csv" in code
    assert "preview.png" in code

    (tmp_path / "figure.py").write_text(code, encoding="utf-8")
    pd.DataFrame(spec.to_rows()).to_csv(tmp_path / "data.csv", index=False)
    result = run_figure_code(tmp_path)
    assert result.ok, result.stderr
    assert result.preview is not None
    assert result.preview.exists()
