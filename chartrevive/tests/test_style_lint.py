from chartrevive.schema import AxisSpec, ChartSpec, DataPoint, Series
from chartrevive.style_lint import lint_spec


def _spec(scale: str = "linear") -> ChartSpec:
    return ChartSpec(
        chart_type="line",
        axes={
            "x": AxisSpec(scale="linear", label="Time (s)"),
            "y": AxisSpec(scale=scale, label="Accuracy (%)"),
        },
        series=[
            Series(
                name="Full",
                color="#0173b2",
                points=[DataPoint(x=1, y=40), DataPoint(x=2, y=60)],
            )
        ],
    )


def test_clean_spec_has_no_errors() -> None:
    issues = lint_spec(_spec())
    assert not [issue for issue in issues if issue["level"] == "error"]


def test_missing_label_and_duplicate_names() -> None:
    spec = _spec()
    spec.axes["y"].label = ""
    spec.series.append(
        Series(
            name="Full",
            points=[DataPoint(x=1, y=50), DataPoint(x=2, y=70)],
        )
    )
    codes = {issue["code"] for issue in lint_spec(spec)}
    assert "missing_label" in codes
    assert "duplicate_series" in codes


def test_log_axis_rejects_nonpositive_values() -> None:
    spec = _spec(scale="log")
    spec.series[0].points[0].y = 0.0
    codes = {issue["code"] for issue in lint_spec(spec)}
    assert "log_nonpositive" in codes
