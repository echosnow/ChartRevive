"""Route a ChartSpec to auto extraction, manual digitisation, or rejection.

The router is the policy layer that turns geometry/structure evidence into an
action.  It intentionally errs towards ``manual``: a false request for human
digitisation is cheap, while silently emitting wrong numbers is expensive.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from chartrevive.schema import ChartSpec

Route = Literal["auto", "manual", "reject"]


@dataclass
class RouteDecision:
    route: Route
    reasons: list[str] = field(default_factory=list)
    checks: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "route": self.route,
            "reasons": list(self.reasons),
            "checks": list(self.checks),
        }


def _check(name: str, status: str, detail: str) -> dict[str, Any]:
    return {"name": name, "status": status, "detail": detail}


def _is_manual(spec: ChartSpec) -> bool:
    return str(spec.structure.get("backend", "")) == "manual"


def decide_route(spec: ChartSpec) -> RouteDecision:
    """Decide what the user should do next for this spec."""
    structure = spec.structure or {}
    family = str(structure.get("family", "unknown"))
    supported = bool(structure.get("supported", True))
    manual = _is_manual(spec)
    checks: list[dict[str, Any]] = []
    reasons: list[str] = []

    if manual:
        checks.append(_check("structure", "pass", "manual digitisation imported"))
    elif family in {"heatmap", "invalid"} or family == "unknown" and not spec.series:
        checks.append(
            _check("structure", "fail", f"unsupported structure family: {family}")
        )
        reasons.append(
            "this figure family is outside the current automatic extractors"
        )
    elif not supported:
        checks.append(
            _check(
                "structure",
                "fail",
                "; ".join(structure.get("reasons", [])) or f"unsupported: {family}",
            )
        )
        reasons.append("automatic extraction is not safe for this structure")
    else:
        checks.append(_check("structure", "pass", f"family={family}"))

    x_axis = spec.axes.get("x")
    y_axis = spec.axes.get("y")
    axes_ok = bool(x_axis and y_axis and x_axis.calibrated and y_axis.calibrated)
    checks.append(
        _check(
            "axes",
            "pass" if axes_ok else "fail",
            "x/y calibrated" if axes_ok else "x/y axis is not fully calibrated",
        )
    )
    if not axes_ok:
        reasons.append("axis calibration is missing; provide manual ticks or digitise")

    n_series = len(spec.series)
    n_points = sum(len(series.points) for series in spec.series)
    if n_series == 0:
        checks.append(_check("series", "fail", "no data series extracted"))
        reasons.append("no data was extracted")
    else:
        checks.append(
            _check("series", "pass", f"{n_series} series / {n_points} points")
        )
        short = [series.name for series in spec.series if len(series.points) < 2]
        if short:
            checks.append(
                _check(
                    "series_length",
                    "warn",
                    f"series with fewer than two points: {', '.join(short)}",
                )
            )

    finite = True
    for series in spec.series:
        for point in series.points:
            if not np.isfinite(point.x) or not np.isfinite(point.y):
                finite = False
                break
        if not finite:
            break
    checks.append(
        _check(
            "numeric",
            "pass" if finite else "fail",
            "all coordinates finite" if finite else "non-finite coordinates found",
        )
    )

    confidences = [
        point.confidence
        for series in spec.series
        for point in series.points
        if np.isfinite(point.confidence)
    ]
    mean_confidence = float(np.mean(confidences)) if confidences else 0.0
    if not confidences:
        checks.append(_check("confidence", "warn", "no per-point confidence available"))
    elif mean_confidence < 0.55:
        checks.append(
            _check(
                "confidence",
                "warn",
                f"mean point confidence {mean_confidence:.2f} < 0.55",
            )
        )
    else:
        checks.append(
            _check("confidence", "pass", f"mean point confidence {mean_confidence:.2f}")
        )

    if spec.warnings:
        checks.append(
            _check("warnings", "warn", f"{len(spec.warnings)} extraction warning(s)")
        )

    failed = any(check["status"] == "fail" for check in checks)
    if failed:
        route: Route = "reject" if family in {"heatmap", "invalid"} else "manual"
    else:
        route = "auto"
    if not reasons:
        reasons.append(
            "ready for review/export"
            if route == "auto"
            else "manual digitisation is the safe path"
        )
    return RouteDecision(route=route, reasons=reasons, checks=checks)


def audit_spec(spec: ChartSpec) -> dict[str, Any]:
    """Human-readable audit report stored next to the exported package."""
    decision = decide_route(spec)
    fails = sum(1 for check in decision.checks if check["status"] == "fail")
    warns = sum(1 for check in decision.checks if check["status"] == "warn")
    score = max(0, 100 - 30 * fails - 8 * warns)
    if decision.route == "reject":
        verdict = "reject"
    elif fails or warns:
        verdict = "review"
    else:
        verdict = "pass"
    return {
        "verdict": verdict,
        "score": score,
        "route": decision.route,
        "reasons": decision.reasons,
        "checks": decision.checks,
        "series_count": len(spec.series),
        "point_count": sum(len(series.points) for series in spec.series),
    }
