import json
from pathlib import Path

from chartrevive.export import export_package
from chartrevive.schema import AxisSpec, ChartSpec, DataPoint, Series


def make_spec() -> ChartSpec:
    spec = ChartSpec(chart_type="line")
    spec.axes["x"] = AxisSpec(scale="linear", calibrated=True, a=0.1, b=0.0)
    spec.axes["y"] = AxisSpec(scale="linear", calibrated=True, a=-0.1, b=1.0)
    spec.series = [
        Series(
            name="control",
            color="#0072B2",
            points=[DataPoint(x=float(i), y=0.5 + 0.05 * i) for i in range(1, 6)],
        )
    ]
    return spec


def test_export_package(tmp_path: Path):
    out_dir = tmp_path / "package"
    info = export_package(make_spec(), out_dir, style_name="default", render=True)
    for key in ("data_csv", "data_json", "code", "style", "provenance"):
        assert Path(info[key]).exists()
    assert info["render"]["ok"], info["render"].get("stderr")
    assert Path(info["preview"]).exists()

    provenance = json.loads(Path(info["provenance"]).read_text(encoding="utf-8"))
    assert provenance["tool"] == "ChartRevive"
    assert provenance["point_count"] == 5
