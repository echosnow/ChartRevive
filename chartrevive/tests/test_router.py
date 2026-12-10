from __future__ import annotations

import json
from pathlib import Path

from chartrevive.export import export_package
from chartrevive.router import audit_spec, decide_route
from chartrevive.schema import AxisSpec, ChartSpec, DataPoint, Series


def _spec(structure: dict | None = None, calibrated: bool = True) -> ChartSpec:
    spec = ChartSpec(
        chart_type="line",
        title="demo",
        series=[
            Series(
                name="A",
                color="#1f77b4",
                points=[
                    DataPoint(x=0, y=1, confidence=0.9),
                    DataPoint(x=1, y=2, confidence=0.9),
                ],
            )
        ],
        structure=structure or {"family": "line", "supported": True},
    )
    spec.axes["x"] = AxisSpec(scale="linear", calibrated=calibrated, a=1.0, b=0.0)
    spec.axes["y"] = AxisSpec(scale="linear", calibrated=calibrated, a=1.0, b=0.0)
    return spec


def test_route_auto_for_clean_spec() -> None:
    decision = decide_route(_spec())
    assert decision.route == "auto"
    assert any(check["name"] == "axes" and check["status"] == "pass" for check in decision.checks)


def test_route_manual_when_axes_uncalibrated() -> None:
    decision = decide_route(_spec(calibrated=False))
    assert decision.route == "manual"
    assert any(check["name"] == "axes" and check["status"] == "fail" for check in decision.checks)


def test_route_manual_for_unsupported_structure() -> None:
    spec = _spec({"family": "dual_axis", "supported": False, "reasons": ["two y axes"]})
    decision = decide_route(spec)
    assert decision.route == "manual"
    assert "not safe" in " ".join(decision.reasons)


def test_route_reject_for_heatmap() -> None:
    spec = _spec({"family": "heatmap", "supported": False})
    decision = decide_route(spec)
    assert decision.route == "reject"


def test_route_auto_for_supported_stacked_bar() -> None:
    spec = _spec(
        {
            "family": "stacked_bar",
            "supported": True,
            "reasons": ["stacked bars: dedicated segment extractor enabled"],
        }
    )
    spec.chart_type = "bar"
    assert decide_route(spec).route == "auto"


def test_route_manual_backend_is_accepted() -> None:
    spec = _spec({"family": "manual", "supported": True, "backend": "manual"})
    decision = decide_route(spec)
    assert decision.route == "auto"
    assert any("manual digitisation" in check["detail"] for check in decision.checks)


def test_audit_score_penalises_warnings() -> None:
    clean = audit_spec(_spec())
    noisy = _spec()
    noisy.warnings = ["low confidence"]
    audit = audit_spec(noisy)
    assert audit["verdict"] == "review"
    assert audit["score"] < clean["score"]
    assert audit["point_count"] == 2


def test_export_writes_audit_and_provenance(tmp_path: Path) -> None:
    info = export_package(_spec(), tmp_path / "pkg", render=False)
    audit_path = Path(info["audit"])
    assert audit_path.exists()
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    assert audit["route"] == "auto"
    provenance = json.loads(Path(info["provenance"]).read_text(encoding="utf-8"))
    assert provenance["audit"]["route"] == "auto"
