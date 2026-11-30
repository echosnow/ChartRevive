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
        & (hsv[:, :, 2] < 250)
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
            rectangularity = area_px / max(1.0, w * h)
            conf = float(np.clip(0.45 + 0.35 * rectangularity + 0.2 * min(1.0, h / 40.0), 0, 1))
            points.append(
                DataPoint(
                    x=xv,
                    y=value,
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
