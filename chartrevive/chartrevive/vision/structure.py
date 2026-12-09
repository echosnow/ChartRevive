"""Chart-structure screening before numeric extraction.

The P0 goal is not to recognise every chart family.  It is to stop the
extractor from silently treating an unsupported drawing (a stacked bar, a
heat-map tiled rectangle, a multi-panel grid) as a plain bar/line chart and
returning confidently wrong numbers.  The detector is deliberately
conservative: a false "unsupported" is cheap for the user to override, while a
false extraction can poison a paper figure.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from chartrevive.schema import AxisSpec
from chartrevive.vision.plot_area import PlotArea


@dataclass
class StructureReport:
    family: str = "unknown"
    supported: bool = True
    confidence: float = 0.0
    reasons: list[str] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "family": self.family,
            "supported": self.supported,
            "confidence": round(float(self.confidence), 3),
            "reasons": list(self.reasons),
            "metrics": {key: round(float(value), 3) for key, value in self.metrics.items()},
        }


def _colour_mask(roi: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    return (hsv[:, :, 1] > 45) & (hsv[:, :, 2] > 40)


def _stacked_ratio(roi: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    """Fraction of coloured columns containing two or more distinct colour runs.

    A normal bar or grouped bar has one colour per column; a stacked bar has
    two or more touching segments, so this ratio is close to one.
    """
    if not mask.any():
        return 0.0, 0.0
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    # Coarse quantisation tolerates anti-aliased edges while keeping genuinely
    # different fills (e.g. orange / red / yellow) apart.
    code = (
        (hsv[:, :, 0] // 12).astype(np.int16) * 100
        + (hsv[:, :, 1] // 64).astype(np.int16) * 10
        + (hsv[:, :, 2] // 64).astype(np.int16)
    )
    columns = 0
    multi = 0
    for x in range(roi.shape[1]):
        column_ink = int(mask[:, x].sum())
        if column_ink == 0:
            continue
        min_run = max(6, int(0.08 * column_ink))
        runs: list[int] = []
        previous = -1
        length = 0
        for value, ink in zip(code[:, x], mask[:, x]):
            if not ink:
                if previous >= 0 and length >= min_run:
                    runs.append(int(previous))
                previous = -1
                length = 0
                continue
            if int(value) == previous:
                length += 1
            else:
                if previous >= 0 and length >= min_run:
                    runs.append(previous)
                previous = int(value)
                length = 1
        if previous >= 0 and length >= min_run:
            runs.append(previous)
        if runs:
            columns += 1
            if len(set(runs)) >= 2:
                multi += 1
    return (multi / columns if columns else 0.0), float(mask.mean())


def _component_stats(mask: np.ndarray) -> tuple[int, float]:
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    aspects: list[float] = []
    for i in range(1, n):
        _x, _y, w, h, area_px = stats[i]
        if area_px < 40 or w < 2 or h < 2:
            continue
        aspects.append(w / float(h))
    if not aspects:
        return 0, 0.0
    return len(aspects), float(np.median(aspects))


def _looks_like_heatmap(roi: np.ndarray, mask: np.ndarray) -> tuple[bool, dict[str, float]]:
    """Detect a dense rectangular colour grid (heat-map / tiled matrix)."""
    if not mask.any():
        return False, {}
    pixels = roi[mask].reshape(-1, 3)
    quantised = (pixels // 32).astype(np.int16)
    unique, counts = np.unique(quantised, axis=0, return_counts=True)
    substantial = counts >= max(20, int(0.01 * len(pixels)))
    n_colours = int(substantial.sum())
    n_components, median_aspect = _component_stats(mask)
    coverage = float(mask.mean())
    # A heat-map is a grid of many similarly sized colour cells with several
    # distinct fills.  Plain bars have few colours and tall components.
    heatmap = n_colours >= 6 and coverage >= 0.6 and (
        (n_components >= 24 and 0.45 <= median_aspect <= 2.2)
        # A continuous heat-map often merges all cells into one rectangular
        # component, so high colour count + high coverage is enough.
        or n_components <= 5
    )
    return heatmap, {
        "n_colours": float(n_colours),
        "n_components": float(n_components),
        "median_aspect": median_aspect,
        "coverage": coverage,
    }


def analyze_structure(
    image: np.ndarray,
    area: PlotArea,
    requested_type: str = "line",
    x_axis: AxisSpec | None = None,
    y_axis: AxisSpec | None = None,
) -> StructureReport:
    """Screen the plot area and decide whether the requested extractor is valid."""
    roi = area.crop(image)
    if roi.size == 0:
        return StructureReport(
            family="invalid", supported=False, confidence=1.0, reasons=["empty plot area"]
        )

    mask = _colour_mask(roi)
    coverage = float(mask.mean())
    report = StructureReport(
        family=requested_type if requested_type in {"line", "scatter", "bar"} else "unknown",
        confidence=0.4,
        metrics={"coverage": coverage},
    )

    if x_axis is not None and y_axis is not None:
        if not x_axis.calibrated or not y_axis.calibrated:
            report.supported = False
            report.family = "unsupported"
            report.reasons.append("axes could not be calibrated automatically")
            return report

    heatmap, metrics = _looks_like_heatmap(roi, mask)
    report.metrics.update(metrics)
    if heatmap:
        report.family = "heatmap"
        report.supported = False
        report.confidence = 0.85
        report.reasons.append("dense colour grid detected (heat-map style figure)")
        return report

    if requested_type == "bar":
        ratio, coverage = _stacked_ratio(roi, mask)
        report.metrics["stacked_ratio"] = ratio
        if ratio >= 0.75 and coverage >= 0.12:
            report.family = "stacked_bar"
            report.supported = False
            report.confidence = min(0.98, 0.6 + 0.4 * ratio)
            report.reasons.append(
                "stacked bars detected (multiple colour segments per column); "
                "stacked-bar extraction is not enabled yet"
            )
            return report

    if report.family == "unknown":
        report.supported = False
        report.reasons.append(f"unsupported requested chart type: {requested_type}")
    return report
