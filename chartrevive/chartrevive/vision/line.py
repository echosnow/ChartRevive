"""Line-chart series extraction via colour clustering + column sampling."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field

import cv2
import numpy as np
from skimage.feature import peak_local_max
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning

from chartrevive.schema import AxisSpec, DataPoint, Series
from chartrevive.vision.plot_area import PlotArea


def fit_kmeans(pixels: np.ndarray, k: int) -> KMeans:
    """KMeans without noisy ConvergenceWarnings on duplicate colours."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        return KMeans(n_clusters=k, n_init=5, random_state=0).fit(pixels)


@dataclass
class LineResult:
    series: list[Series] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    overlay: np.ndarray | None = None


def _merge_centers(centers: np.ndarray, threshold: float = 60.0) -> list[list[int]]:
    groups: list[list[int]] = []
    for i, center in enumerate(centers):
        for group in groups:
            if np.linalg.norm(center - centers[group[0]]) < threshold:
                group.append(i)
                break
        else:
            groups.append([i])
    return groups


def _sample_columns(mask: np.ndarray) -> list[tuple[int, float]]:
    """Column-wise median y with simple tracking through multi-segment columns."""
    points: list[tuple[int, float]] = []
    prev_y: float | None = None
    for x in range(mask.shape[1]):
        ys = np.where(mask[:, x])[0]
        if ys.size == 0:
            continue
        # Split into contiguous runs so a crossing line does not average two
        # different branches together.
        splits = np.where(np.diff(ys) > 2)[0] + 1
        runs = np.split(ys, splits)
        if len(runs) == 1 or prev_y is None:
            y = float(np.median(ys))
        else:
            y = float(
                min(
                    (float(np.median(run)) for run in runs),
                    key=lambda v: abs(v - prev_y),
                )
            )
        points.append((x, y))
        prev_y = y
    return points


def _marker_error_pixels(
    roi: np.ndarray, clean: np.ndarray, lx: float, ly: float
) -> int:
    """Upper half of a vertical error bar centred on a marker, in pixels.

    Works for error bars drawn in either the series colour or black.  Only used
    in marker mode: dense column-sampled lines would otherwise misread steep
    segments as error stems.
    """
    h, w = clean.shape[:2]
    x = int(round(lx))
    y = int(round(ly))
    if y < 4 or x < 2 or x >= w - 2:
        return 0
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    mask = clean | (gray < 110)
    x0, x1 = max(0, x - 2), min(w, x + 3)
    if x0 >= x1:
        return 0
    widths = mask[:y, x0:x1].sum(axis=1)
    column = widths > 0
    run = 0
    gap = 0
    for yy in range(y - 8, max(-1, y - 80), -1):
        # A real error stem is thin; shaded confidence bands and filled areas
        # occupy the whole 5-px probe window and must not be mistaken for one.
        if column[yy] and widths[yy] <= 3:
            run = y - yy
            gap = 0
        else:
            gap += 1
            if gap > 1:
                break
    if run < 5:
        return 0
    cap_y = max(0, y - run - 2)
    cap = 0
    for yy in range(cap_y, min(y, cap_y + 5)):
        row = mask[yy, max(0, x - 12) : min(w, x + 13)]
        cap = max(cap, int(row.sum()))
    if not (5 <= cap <= 26):
        return 0
    # The cap must be centred on the stem, not an unrelated long horizontal edge.
    if not mask[cap_y, max(0, x - 3) : min(w, x + 4)].any():
        return 0
    return run


def _detect_markers(mask: np.ndarray) -> list[tuple[float, float]]:
    """Detect marker centres as distance-transform peaks along the line."""
    if mask.size == 0:
        return []
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    peak = float(dist.max())
    if peak < 2.2:
        return []
    threshold = max(2.0, 0.5 * peak)
    peaks = peak_local_max(
        dist,
        min_distance=4,
        threshold_abs=threshold,
        exclude_border=False,
    )
    return [(float(x), float(y)) for y, x in peaks]


def _filter_components(mask: np.ndarray, min_area: int = 40) -> np.ndarray:
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    keep = np.zeros_like(mask, dtype=bool)
    roi_w = mask.shape[1]
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < min_area:
            continue
        # Drop legend swatches: tiny, wide-ish blobs in the corner.
        if w < 0.08 * roi_w and area < 250:
            continue
        keep[labels == i] = True
    return keep


def _hex_color(bgr: np.ndarray) -> str:
    b, g, r = [int(max(0, min(255, round(float(v))))) for v in bgr[:3]]
    return f"#{r:02x}{g:02x}{b:02x}"


def _dark_line_fallback(
    image: np.ndarray, area: PlotArea, x_axis: AxisSpec, y_axis: AxisSpec
) -> LineResult:
    roi = area.crop(image)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # Remove the axes border and keep only components that span the plot.
    border = 3
    binary[:border, :] = 0
    binary[-border:, :] = 0
    binary[:, :border] = 0
    binary[:, -border:] = 0
    mask = _filter_components(binary > 0, min_area=80)
    pts = _sample_columns(mask)
    if len(pts) < 10:
        return LineResult(warnings=["no line pixels found"])
    points: list[DataPoint] = []
    for lx, ly in pts:
        gx, gy = area.left + lx, area.top + ly
        xv = x_axis.pixel_to_value(gx)
        yv = y_axis.pixel_to_value(gy)
        if math.isfinite(xv) and math.isfinite(yv):
            points.append(
                DataPoint(x=xv, y=yv, pixel=(float(gx), float(gy)), confidence=0.5)
            )
    if len(points) > 120:
        idx = np.linspace(0, len(points) - 1, 120).astype(int)
        points = [points[i] for i in idx]
    return LineResult(series=[Series(name="series 1", color="#000000", points=points)])


def extract_lines(
    image: np.ndarray,
    area: PlotArea,
    x_axis: AxisSpec,
    y_axis: AxisSpec,
    max_series: int = 6,
    max_points: int = 120,
) -> LineResult:
    """Extract coloured line series; fall back to a single dark line."""
    roi = area.crop(image)
    if roi.size == 0 or not x_axis.calibrated or not y_axis.calibrated:
        return LineResult(warnings=["invalid plot area or uncalibrated axes"])

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    colored = (
        (hsv[:, :, 1] > 60)
        & (hsv[:, :, 2] > 40)
    )
    if int(colored.sum()) < 120:
        return _dark_line_fallback(image, area, x_axis, y_axis)

    pixels = roi[colored].reshape(-1, 3).astype(np.float32)
    k = max(2, min(max_series + 1, 6, len(pixels)))
    kmeans = fit_kmeans(pixels, k)
    full_labels = np.full(colored.shape, -1, dtype=int)
    full_labels[colored] = kmeans.labels_

    groups = _merge_centers(kmeans.cluster_centers_, threshold=60.0)
    series: list[Series] = []
    for group in groups:
        mask = np.isin(full_labels, group)
        if int(mask.sum()) < 150:
            continue
        clean = _filter_components(mask, min_area=40)
        marker_pts = _detect_markers(clean)
        marker_mode = False
        if len(marker_pts) >= 4:
            marker_pts.sort(key=lambda p: p[0])
            marker_span = marker_pts[-1][0] - marker_pts[0][0]
            if marker_span >= 0.5 * roi.shape[1]:
                pts = marker_pts
                marker_mode = True
        if marker_mode and len(pts) < 5:
            # Too few markers (e.g. one legend swatch + three data markers):
            # fall back to dense column sampling instead of dropping the series.
            marker_mode = False
        if not marker_mode:
            pts = _sample_columns(clean)
        if len(pts) < 5:
            continue
        x_span = pts[-1][0] - pts[0][0]
        if x_span < 0.25 * roi.shape[1]:
            continue
        coverage = len(pts) / max(1, roi.shape[1])
        density = int(clean.sum()) / max(1, roi.shape[0] * roi.shape[1])
        if marker_mode:
            confidence = float(0.8 + 0.15 * min(1.0, len(pts) / 10.0))
        else:
            confidence = float(
                np.clip(0.45 + 0.35 * coverage + 0.2 * min(1.0, density * 20), 0, 1)
            )

        points: list[DataPoint] = []
        errors: list[int] = []
        for lx, ly in pts:
            gx, gy = area.left + lx, area.top + ly
            xv = x_axis.pixel_to_value(gx)
            yv = y_axis.pixel_to_value(gy)
            if not (math.isfinite(xv) and math.isfinite(yv)):
                continue
            err_px = _marker_error_pixels(roi, clean, lx, ly) if marker_mode else 0
            errors.append(err_px)
            y_err = None
            if err_px:
                err_top = y_axis.pixel_to_value(gy - err_px)
                if math.isfinite(err_top):
                    candidate = abs(err_top - yv)
                    if math.isfinite(candidate) and candidate > 0:
                        y_err = candidate
            points.append(
                DataPoint(
                    x=xv,
                    y=yv,
                    y_err=y_err,
                    pixel=(float(gx), float(gy)),
                    confidence=confidence,
                )
            )
        # Only trust error bars when most markers show a stem + cap; isolated
        # grid/text crossings should not produce sparse y_err values.
        if marker_mode and (
            len(points) < 6 or sum(1 for e in errors if e) / len(points) < 0.6
        ):
            for point in points:
                point.y_err = None
        if len(points) < 5:
            continue
        if len(points) > max_points:
            idx = np.linspace(0, len(points) - 1, max_points).astype(int)
            points = [points[i] for i in idx]
        color = _hex_color(kmeans.cluster_centers_[group[0]])
        series.append(
            Series(
                name=f"series {len(series) + 1}",
                color=color,
                points=points,
            )
        )

    if not series:
        return LineResult(warnings=["no coloured line series found"])
    return LineResult(series=series)


def render_line_overlay(image: np.ndarray, result: LineResult) -> np.ndarray:
    out = image.copy()
    colors = [(0, 200, 0), (0, 0, 255), (255, 0, 0), (0, 165, 255), (128, 0, 128)]
    for i, s in enumerate(result.series):
        color = colors[i % len(colors)]
        for p in s.points:
            cv2.circle(out, (int(p.pixel[0]), int(p.pixel[1])), 1, color, -1)
    return out
