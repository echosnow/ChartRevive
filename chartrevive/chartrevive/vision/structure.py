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

from chartrevive.calibration import parse_number
from chartrevive.schema import AxisSpec
from chartrevive.vision.plot_area import PlotArea
from chartrevive.vision.ticks import ocr_items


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


def _label_groups(image: np.ndarray, area: PlotArea, side: str) -> int:
    """Count horizontal text-label rows immediately outside one y-axis spine."""
    h, w = image.shape[:2]
    if side == "right":
        x0, x1 = min(w, area.right + 2), min(w, area.right + 70)
    else:
        x0, x1 = max(0, area.left - 70), max(0, area.left - 2)
    crop = image[area.top : area.bottom, x0:x1]
    if crop.size == 0:
        return 0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    n, _labels, stats, _centroids = cv2.connectedComponentsWithStats(binary, 8)
    centres: list[float] = []
    for i in range(1, n):
        _x, y, width, height, area_px = stats[i]
        if 4 <= height <= 30 and 2 <= width <= 50 and area_px >= 8:
            centres.append(area.top + y + height / 2.0)
    centres.sort()
    groups = 0
    previous = -1e9
    for centre in centres:
        if centre - previous > 10:
            groups += 1
        previous = centre
    return groups


def _right_axis_values(image: np.ndarray, area: PlotArea) -> list[float]:
    """Best-effort OCR of numeric labels immediately right of the plot area."""
    h, w = image.shape[:2]
    crop = image[area.top : area.bottom, min(w, area.right + 2) : min(w, area.right + 70)]
    if crop.size == 0:
        return []
    values: list[float] = []
    for item in ocr_items(crop, upscale=1.5):
        value = parse_number(item.text)
        if value is not None:
            values.append(float(value))
    return values


def _same_axis_scale(values: list[float], y_axis: AxisSpec) -> bool:
    """True when right-hand labels fall on the already calibrated left ticks."""
    ticks = [value for _pixel, value in y_axis.ticks]
    if len(ticks) < 2 or not values:
        return False
    span = max(ticks) - min(ticks)
    tolerance = max(1e-9, 0.03 * abs(span))
    return all(any(abs(value - tick) <= tolerance for tick in ticks) for value in values)



def _has_colourbar(image: np.ndarray, area: PlotArea) -> bool:
    """True when the right margin contains a tall colour ramp (colorbar).

    Colorbar tick labels often look like a second y-axis.  Unlike a twin axis
    they do not invalidate the x/y geometry, so they must not trigger the
    dual-axis gate.
    """
    h, w = image.shape[:2]
    # The plot-area detector occasionally includes the colorbar in the axes
    # box, so search a wider band around the right spine instead of only the
    # margin outside it.
    x0 = max(0, area.right - 110)
    x1 = min(w, area.right + 80)
    if x1 <= x0 or area.bottom <= area.top:
        return False
    roi = image[area.top : area.bottom, x0:x1]
    if roi.size == 0:
        return False
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    colored = (hsv[:, :, 1] > 60) & (hsv[:, :, 2] > 40)
    col_fraction = colored.mean(axis=0)
    return int((col_fraction > 0.55).sum()) >= 4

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

    if requested_type in {"line", "scatter"} and y_axis is not None and y_axis.calibrated:
        left_groups = _label_groups(image, area, "left")
        right_groups = _label_groups(image, area, "right")
        report.metrics["left_label_groups"] = float(left_groups)
        report.metrics["right_label_groups"] = float(right_groups)
        if left_groups >= 5 and right_groups >= 5 and not _has_colourbar(image, area):
            right_values = _right_axis_values(image, area)
            # Rotated right-hand labels are not reliably readable by OCR.  If
            # the right labels are readable and lie on the left ticks, the two
            # axes share a scale (e.g. a mirrored twin axis) and extraction is
            # still safe.  Otherwise the right-hand values would be silently
            # mapped through the left calibration, which is worse than asking
            # the user for manual ticks.
            # Without readable numeric labels we cannot tell a rotated title
            # from a real right-hand axis, so stay permissive (the panel crop
            # case includes the neighbour panel's rotated y-title).  At least
            # two parsed values are needed before the gate fires.
            dual_axis = len(right_values) >= 2 and not _same_axis_scale(
                right_values, y_axis
            )
            if dual_axis:
                report.family = "dual_axis"
                report.supported = False
                report.confidence = 0.9
                report.reasons.append(
                    "right-side y-axis labels detected; dual-axis extraction is "
                    "not supported yet. Provide manual y-axis ticks or split the "
                    "figure into one axis per extraction."
                )
                return report

    if report.family == "unknown":
        report.supported = False
        report.reasons.append(f"unsupported requested chart type: {requested_type}")
    return report
