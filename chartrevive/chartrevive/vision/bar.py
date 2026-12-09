"""Bar-chart extraction via colour clustering + rectangle filtering."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np
from sklearn.cluster import KMeans

from chartrevive.schema import AxisSpec, DataPoint, Series
from chartrevive.vision.plot_area import PlotArea
from chartrevive.vision.line import _hex_color, _merge_centers, fit_kmeans


@dataclass
class BarResult:
    series: list[Series] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _upper_error_pixels(roi: np.ndarray, cx: float, top: int) -> int:
    """Length in pixels of a dark, thin vertical error-bar stem above a bar top.

    Only the upper half of a symmetric y-error bar is used; the lower half is
    drawn inside the bar and is hard to separate from the fill colour.
    """
    if top <= 2:
        return 0
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    dark = gray < 110
    h, w = gray.shape[:2]
    x0 = max(0, int(round(cx)) - 2)
    x1 = min(w, int(round(cx)) + 3)
    if x0 >= x1:
        return 0
    column = dark[:top, x0:x1].any(axis=1)
    # Walk upward from the bar top, tolerating one anti-aliased gap.
    run = 0
    gap = 0
    for y in range(top - 1, max(-1, top - 120), -1):
        if column[y]:
            run = top - y
            gap = 0
        else:
            gap += 1
            if gap > 1:
                break
    if run < 4:
        return 0
    cap_y = max(0, top - run)
    cap_row = dark[cap_y, max(0, int(round(cx)) - 7) : min(w, int(round(cx)) + 8)]
    if int(cap_row.sum()) < 5:
        return 0
    return run


def extract_bars(
    image: np.ndarray,
    area: PlotArea,
    x_axis: AxisSpec,
    y_axis: AxisSpec,
    max_series: int = 6,
) -> BarResult:
    roi = area.crop(image)
    if roi.size == 0 or not x_axis.calibrated or not y_axis.calibrated:
        return BarResult(warnings=["invalid plot area or uncalibrated axes"])

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    colored = (
        (hsv[:, :, 1] > 50)
        & (hsv[:, :, 2] > 40)
    )
    if int(colored.sum()) < 120:
        return BarResult(warnings=["no coloured bars found"])

    pixels = roi[colored].reshape(-1, 3).astype(np.float32)
    k = max(2, min(max_series + 1, 6, len(pixels)))
    kmeans = fit_kmeans(pixels, k)
    full_labels = np.full(colored.shape, -1, dtype=int)
    full_labels[colored] = kmeans.labels_
    groups = _merge_centers(kmeans.cluster_centers_, threshold=60.0)

    roi_h, roi_w = roi.shape[:2]
    baseline_px = float(area.bottom)
    baseline_value = y_axis.pixel_to_value(baseline_px)
    series: list[Series] = []

    for group in groups:
        mask = np.isin(full_labels, group)
        if int(mask.sum()) < 100:
            continue
        n, labels, stats, _ = cv2.connectedComponentsWithStats(
            mask.astype(np.uint8), 8
        )
        points: list[DataPoint] = []
        for i in range(1, n):
            x, y, w, h, area_px = stats[i]
            if area_px < 60 or w < 3 or h < 8:
                continue
            # Bars should reach the baseline; skip legend swatches / text.
            if y + h < roi_h - max(8, int(0.04 * roi_h)):
                continue
            if w > 0.6 * roi_w:
                continue
            cx = x + w / 2.0
            top_global = area.top + y
            top_value = y_axis.pixel_to_value(top_global)
            if y_axis.scale == "log":
                # Log bars are clipped at the axis minimum; the top is the value.
                value = top_value
            else:
                value = top_value - baseline_value
            xv = x_axis.pixel_to_value(area.left + cx)
            if not (math.isfinite(xv) and math.isfinite(value)):
                continue
            err_px = _upper_error_pixels(roi, cx, y)
            y_err = None
            if err_px:
                err_top = y_axis.pixel_to_value(top_global - err_px)
                if math.isfinite(err_top):
                    y_err = abs(err_top - top_value)
                    if not math.isfinite(y_err) or y_err <= 0:
                        y_err = None
            rectangularity = area_px / max(1.0, w * h)
            conf = float(np.clip(0.45 + 0.35 * rectangularity + 0.2 * min(1.0, h / 40.0), 0, 1))
            points.append(
                DataPoint(
                    x=xv,
                    y=value,
                    y_err=y_err,
                    pixel=(area.left + cx, top_global),
                    confidence=conf,
                )
            )
        if not points:
            continue
        points.sort(key=lambda p: p.x)
        color = _hex_color(kmeans.cluster_centers_[group[0]])
        series.append(
            Series(
                name=f"series {len(series) + 1}",
                color=color,
                points=points,
            )
        )

    if not series:
        return BarResult(warnings=["no bar rectangles found"])
    return BarResult(series=series)

def extract_stacked_bars(
    image: np.ndarray,
    area: PlotArea,
    x_axis: AxisSpec,
    y_axis: AxisSpec,
    max_series: int = 8,
) -> BarResult:
    """Extract stacked-bar segment values (one series per colour).

    Each coloured component is one segment; its value is the difference between
    the top and bottom of that segment, so the stack order does not matter.
    """
    roi = area.crop(image)
    if roi.size == 0 or not x_axis.calibrated or not y_axis.calibrated:
        return BarResult(warnings=["invalid plot area or uncalibrated axes"])
    if y_axis.scale == "log":
        return BarResult(warnings=["stacked bars on a log axis are not supported"])

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    # Include neutral grey fills (common for "other"/"transition" stacks) but
    # exclude white background, black text and thin grid lines.
    colored = ((saturation > 50) & (value > 40)) | (
        (saturation <= 50) & (value > 60) & (value < 200)
    )
    if int(colored.sum()) < 120:
        return BarResult(warnings=["no coloured stacked bars found"])

    pixels = roi[colored].reshape(-1, 3).astype(np.float32)
    k = max(2, min(max_series + 1, 8, len(pixels)))
    kmeans = fit_kmeans(pixels, k)
    full_labels = np.full(colored.shape, -1, dtype=int)
    full_labels[colored] = kmeans.labels_
    groups = _merge_centers(kmeans.cluster_centers_, threshold=60.0)

    roi_h, roi_w = roi.shape[:2]
    series: list[Series] = []
    for group in groups:
        mask = np.isin(full_labels, group)
        if int(mask.sum()) < 80:
            continue
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
        by_x: dict[int, tuple[float, float, int]] = {}
        for i in range(1, n):
            x, y, w, h, area_px = stats[i]
            if area_px < 35 or w < 3 or h < 2:
                continue
            if w > 0.6 * roi_w:
                continue
            # Segments are solid rectangles; this rejects text/annotation blobs.
            if area_px < 0.55 * w * h:
                continue
            cx = x + w / 2.0
            top_value = y_axis.pixel_to_value(area.top + y)
            bottom_value = y_axis.pixel_to_value(area.top + y + h)
            value = top_value - bottom_value
            if not (math.isfinite(value) and value > 0):
                continue
            key = int(round(cx / max(2.0, 0.01 * roi_w)))
            previous = by_x.get(key)
            if previous is None or area_px > previous[2]:
                by_x[key] = (cx, value, area_px)
        points: list[DataPoint] = []
        for cx, value, _ in by_x.values():
            xv = x_axis.pixel_to_value(area.left + cx)
            if not math.isfinite(xv):
                continue
            points.append(
                DataPoint(
                    x=xv,
                    y=value,
                    pixel=(area.left + cx, area.top + roi_h // 2),
                    confidence=0.55,
                )
            )
        if not points:
            continue
        points.sort(key=lambda p: p.x)
        color = _hex_color(kmeans.cluster_centers_[group[0]])
        series.append(
            Series(
                name=f"series {len(series) + 1}",
                color=color,
                points=points,
            )
        )
    if not series:
        return BarResult(warnings=["no stacked-bar segments found"])
    return BarResult(series=series)
