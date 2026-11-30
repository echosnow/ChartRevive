"""Scatter-point extraction via colour clustering + blob analysis."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np
from skimage.feature import blob_log, peak_local_max
from sklearn.cluster import KMeans

from chartrevive.schema import AxisSpec, DataPoint, Series
from chartrevive.vision.plot_area import PlotArea
from chartrevive.vision.line import _hex_color, _merge_centers, fit_kmeans


@dataclass
class ScatterResult:
    series: list[Series] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _split_component(
    component: np.ndarray, min_distance: int = 4
) -> list[tuple[float, float]]:
    """Return one or more centres for a blob component (handles overlaps)."""
    ys, xs = np.where(component)
    if ys.size == 0:
        return []
    if ys.size <= 260:
        return [(float(xs.mean()), float(ys.mean()))]
    dist = cv2.distanceTransform(component.astype(np.uint8), cv2.DIST_L2, 5)
    peaks = peak_local_max(
        dist,
        min_distance=min_distance,
        threshold_abs=max(1.5, float(dist.max()) * 0.45),
        exclude_border=False,
    )
    if len(peaks) == 0:
        return [(float(xs.mean()), float(ys.mean()))]
    return [(float(x), float(y)) for y, x in peaks]


def _blob_fallback(
    image: np.ndarray, area: PlotArea, x_axis: AxisSpec, y_axis: AxisSpec
) -> ScatterResult:
    roi = area.crop(image)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blobs = blob_log(
        255 - gray,
        min_sigma=2,
        max_sigma=8,
        num_sigma=8,
        threshold=0.08,
        overlap=0.5,
    )
    points: list[DataPoint] = []
    for y, x, sigma in blobs:
        gx, gy = area.left + float(x), area.top + float(y)
        xv, yv = x_axis.pixel_to_value(gx), y_axis.pixel_to_value(gy)
        if not (math.isfinite(xv) and math.isfinite(yv)):
            continue
        points.append(
            DataPoint(
                x=xv,
                y=yv,
                pixel=(gx, gy),
                confidence=float(np.clip(0.4 + sigma / 10.0, 0, 1)),
            )
        )
    if not points:
        return ScatterResult(warnings=["no blobs found"])
    return ScatterResult(series=[Series(name="series 1", color="#000000", points=points)])


def extract_scatter(
    image: np.ndarray,
    area: PlotArea,
    x_axis: AxisSpec,
    y_axis: AxisSpec,
    max_series: int = 6,
) -> ScatterResult:
    roi = area.crop(image)
    if roi.size == 0 or not x_axis.calibrated or not y_axis.calibrated:
        return ScatterResult(warnings=["invalid plot area or uncalibrated axes"])

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    colored = (
        (hsv[:, :, 1] > 60)
        & (hsv[:, :, 2] > 40)
        & (hsv[:, :, 2] < 250)
    )
    if int(colored.sum()) < 120:
        return _blob_fallback(image, area, x_axis, y_axis)

    pixels = roi[colored].reshape(-1, 3).astype(np.float32)
    k = max(2, min(max_series + 1, 6, len(pixels)))
    kmeans = fit_kmeans(pixels, k)
    full_labels = np.full(colored.shape, -1, dtype=int)
    full_labels[colored] = kmeans.labels_
    groups = _merge_centers(kmeans.cluster_centers_, threshold=60.0)

    series: list[Series] = []
    for group in groups:
        mask = np.isin(full_labels, group)
        if int(mask.sum()) < 40:
            continue
        n, labels, stats, _ = cv2.connectedComponentsWithStats(
            mask.astype(np.uint8), 8
        )
        centers: list[tuple[float, float, float]] = []
        for i in range(1, n):
            x, y, w, h, area_px = stats[i]
            if area_px < 8 or area_px > 4000:
                continue
            comp = (labels == i).astype(np.uint8)
            for cx, cy in _split_component(comp):
                centers.append((cx, cy, float(area_px)))
        if len(centers) < 2:
            continue
        points: list[DataPoint] = []
        for cx, cy, area_px in centers:
            gx, gy = area.left + cx, area.top + cy
            xv, yv = x_axis.pixel_to_value(gx), y_axis.pixel_to_value(gy)
            if not (math.isfinite(xv) and math.isfinite(yv)):
                continue
            conf = float(np.clip(0.5 + min(0.4, area_px / 200.0), 0, 1))
            points.append(
                DataPoint(x=xv, y=yv, pixel=(gx, gy), confidence=conf)
            )
        if not points:
            continue
        color = _hex_color(kmeans.cluster_centers_[group[0]])
        series.append(
            Series(
                name=f"series {len(series) + 1}",
                color=color,
                points=points,
            )
        )

    if not series:
        return _blob_fallback(image, area, x_axis, y_axis)
    return ScatterResult(series=series)
