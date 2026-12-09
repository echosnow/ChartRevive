"""Locate the plotting rectangle (axes area) inside a chart image."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class PlotArea:
    left: int
    top: int
    right: int
    bottom: int
    x_axis_y: int
    y_axis_x: int
    confidence: float = 0.0

    @property
    def width(self) -> int:
        return max(1, self.right - self.left)

    @property
    def height(self) -> int:
        return max(1, self.bottom - self.top)

    def as_tuple(self) -> tuple[int, int, int, int]:
        return self.left, self.top, self.right, self.bottom

    def crop(self, image: np.ndarray) -> np.ndarray:
        return image[self.top : self.bottom, self.left : self.right]


def to_gray(image: np.ndarray) -> np.ndarray:
    if image is None:
        raise ValueError("image is None")
    if image.ndim == 2:
        return image
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _group_indices(indices: np.ndarray, gap: int = 2) -> list[list[int]]:
    groups: list[list[int]] = []
    for i in indices:
        i = int(i)
        if groups and i - groups[-1][-1] <= gap:
            groups[-1].append(i)
        else:
            groups.append([i])
    return groups


def _morph_line_groups(
    binary: np.ndarray, axis: str, ratio: float = 0.25, min_score: float = 0.15
) -> list[tuple[int, int]]:
    """Find thin long lines; solid bars are removed by the long kernel."""
    h, w = binary.shape[:2]
    if axis == "h":
        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, (max(20, int(w * ratio)), 1)
        )
        lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        scores = np.count_nonzero(lines, axis=1) / max(1, w)
    else:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, (1, max(20, int(h * ratio)))
        )
        lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        scores = np.count_nonzero(lines, axis=0) / max(1, h)
    idx = np.where(scores >= min_score)[0]
    return [(int(g[0]), int(g[-1])) for g in _group_indices(idx)]


def _content_extent(
    image: np.ndarray,
    left: int,
    bottom: int,
    right: int | None,
) -> tuple[int, int, int, int] | None:
    """Bounding box of coloured (or dark) data marks inside the axes region."""
    h, w = image.shape[:2]
    x0 = max(0, left + 2)
    x1 = min(w, right if right is not None else w)
    y0 = 0
    y1 = min(h, bottom)
    if x1 - x0 < 10 or y1 - y0 < 10:
        return None
    sub = image[y0:y1, x0:x1]
    hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
    colored = (
        (hsv[:, :, 1] > 35)
        & (hsv[:, :, 2] > 30)
        & (hsv[:, :, 2] < 252)
    )
    if int(colored.sum()) < 50:
        gray = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY)
        mask = gray < 150
    else:
        mask = colored
    ys, xs = np.where(mask)
    if ys.size == 0:
        return None
    return (
        x0 + int(xs.min()),
        y0 + int(ys.min()),
        x0 + int(xs.max()),
        y0 + int(ys.max()),
    )


def _line_positions(binary: np.ndarray, axis: str, min_ratio: float = 0.5) -> list[int]:
    return [int(round((a + b) / 2)) for a, b in _line_groups(binary, axis, min_ratio)]


def _vertical_extent(binary: np.ndarray, group: tuple[int, int]) -> tuple[int, int] | None:
    """Top/bottom of the ink inside a vertical line group (x-range)."""
    x0, x1 = group
    strip = binary[:, max(0, x0) : max(0, x1) + 1]
    ys = np.where(strip.any(axis=1))[0]
    if ys.size == 0:
        return None
    return int(ys.min()), int(ys.max())


def _hough_lines(gray: np.ndarray) -> tuple[list[int], list[int]]:
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    h, w = gray.shape[:2]
    min_len = int(0.35 * min(h, w))
    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180.0,
        threshold=max(30, min_len // 2),
        minLineLength=min_len,
        maxLineGap=8,
    )
    rows: list[int] = []
    cols: list[int] = []
    if lines is None:
        return rows, cols
    for x1, y1, x2, y2 in lines[:, 0, :]:
        if abs(y2 - y1) <= 2 and abs(x2 - x1) >= min_len:
            rows.append(int(round((y1 + y2) / 2)))
        elif abs(x2 - x1) <= 2 and abs(y2 - y1) >= min_len:
            cols.append(int(round((x1 + x2) / 2)))
    return sorted(set(rows)), sorted(set(cols))


def detect_plot_area(image: np.ndarray) -> PlotArea:
    """Detect the axes rectangle using long dark lines + a bounding-box fallback."""
    gray = to_gray(image)
    h, w = gray.shape[:2]
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    h_groups = _morph_line_groups(binary, "h")
    v_groups = _morph_line_groups(binary, "v")
    if not h_groups or not v_groups:
        h_rows, h_cols = _hough_lines(gray)
        h_groups = sorted(set(h_groups) | {(r, r) for r in h_rows})
        v_groups = sorted(set(v_groups) | {(c, c) for c in h_cols})

    top: int | None = None
    bottom: int | None = None
    left: int | None = None
    right: int | None = None
    if h_groups:
        bottom = max(b for _, b in h_groups)
        if len(h_groups) >= 2 and min(a for a, _ in h_groups) < bottom - 30:
            top = min(a for a, _ in h_groups)
    if v_groups:
        left = min(a for a, _ in v_groups)
        if len(v_groups) >= 2 and max(b for _, b in v_groups) > left + 30:
            right = max(b for _, b in v_groups)

    # The top spine is often hidden; the y-axis line still starts at the top
    # data limit.  Prefer that extent over bar-top edges when it is higher.
    if v_groups:
        left_group = min(v_groups, key=lambda group: group[0])
        extent_v = _vertical_extent(binary, left_group)
        if extent_v is not None:
            spine_top, _ = extent_v
            if top is None or spine_top < top - 5:
                top = spine_top

    # Charts without top/right spines: recover the missing sides from the marks.
    extent = _content_extent(
        image,
        left if left is not None else int(0.05 * w),
        bottom if bottom is not None else int(0.95 * h),
        right,
    )
    if extent is not None:
        _, cy0, cx1, _ = extent
        if top is None or cy0 < top - 10:
            top = cy0
        if right is None or (right < 0.8 * w and cx1 > right + 10):
            right = cx1

    # A right spine may be absent and tall bars may end the vertical-line group
    # early; re-check the full width before accepting a narrow right edge.
    if right is not None and right < 0.85 * w:
        full_extent = _content_extent(
            image,
            left if left is not None else int(0.05 * w),
            bottom if bottom is not None else int(0.95 * h),
            None,
        )
        if full_extent is not None and full_extent[2] > right:
            right = full_extent[2]

    if top is None:
        top = int(0.05 * h)
    if bottom is None:
        bottom = int(0.95 * h)
    if left is None:
        left = int(0.05 * w)
    if right is None:
        right = int(0.95 * w)

    confidence = 0.4
    if h_groups:
        confidence += 0.2
    if v_groups:
        confidence += 0.2
    if top < bottom - 0.3 * h:
        confidence += 0.1
    if right > left + 0.3 * w:
        confidence += 0.1
    confidence = min(1.0, confidence)

    # Sanity clamping
    left = max(0, min(left, w - 20))
    right = max(left + 20, min(right, w))
    top = max(0, min(top, h - 20))
    bottom = max(top + 20, min(bottom, h))
    if top >= bottom or left >= right:
        return PlotArea(0, 0, w, h, h - 1, 0, confidence=0.0)

    return PlotArea(
        left=left,
        top=top,
        right=right,
        bottom=bottom,
        x_axis_y=bottom,
        y_axis_x=left,
        confidence=float(confidence),
    )


def plot_area_overlay(image: np.ndarray, area: PlotArea) -> np.ndarray:
    """Return a copy with the detected area and axes drawn (debug/UI helper)."""
    out = image.copy()
    cv2.rectangle(out, (area.left, area.top), (area.right, area.bottom), (0, 200, 0), 2)
    cv2.line(out, (area.left, area.bottom), (area.right, area.bottom), (0, 0, 255), 1)
    cv2.line(out, (area.left, area.top), (area.left, area.bottom), (255, 0, 0), 1)
    return out
