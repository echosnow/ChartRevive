"""Best-effort multi-panel detection.

PCA-style subplot grids are found from long axis-line components; the boxes
are then expanded to include tick labels and axis titles.  This intentionally
targets the common 1xN / 2x1 journal figure rather than arbitrary layouts.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from chartrevive.vision.plot_area import to_gray


@dataclass
class Panel:
    index: int
    bbox: tuple[int, int, int, int]
    confidence: float = 0.0


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    area_a = (ax1 - ax0) * (ay1 - ay0)
    area_b = (bx1 - bx0) * (by1 - by0)
    return inter / float(area_a + area_b - inter + 1e-9)


def _contains(outer: tuple[int, int, int, int], inner: tuple[int, int, int, int]) -> bool:
    return (
        outer[0] <= inner[0]
        and outer[1] <= inner[1]
        and outer[2] >= inner[2]
        and outer[3] >= inner[3]
    )


def detect_panels(image: np.ndarray, max_panels: int = 8) -> list[Panel]:
    gray = to_gray(image)
    h, w = gray.shape[:2]
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(20, int(w * 0.08)), 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(20, int(h * 0.08))))
    horizontal = cv2.morphologyEx(binary, cv2.MORPH_OPEN, hk)
    vertical = cv2.morphologyEx(binary, cv2.MORPH_OPEN, vk)
    lines = cv2.bitwise_or(horizontal, vertical)
    lines = cv2.dilate(lines, np.ones((3, 3), np.uint8), iterations=1)

    n, _, stats, _ = cv2.connectedComponentsWithStats(lines, 8)
    raw_boxes: list[tuple[int, int, int, int, float]] = []
    for i in range(1, n):
        x, y, ww, hh, area_px = stats[i]
        if ww < 0.12 * w or hh < 0.12 * h:
            continue
        if ww > 0.98 * w and hh > 0.98 * h:
            continue
        # A legend/annotation box is small in at least one dimension.
        if ww * hh < 0.02 * w * h:
            continue
        raw_boxes.append((x, y, x + ww, y + hh, ww * hh))

    boxes: list[tuple[int, int, int, int]] = []
    for box in sorted(raw_boxes, key=lambda item: item[4], reverse=True):
        rect = box[:4]
        if any(_iou(rect, kept) > 0.5 or _contains(kept, rect) or _contains(rect, kept) for kept in boxes):
            continue
        boxes.append(rect)
    boxes = boxes[:max_panels]
    if not boxes:
        return [Panel(index=0, bbox=(0, 0, w, h), confidence=0.0)]

    # Group into rows, then use the gaps between adjacent axes as cell borders.
    boxes.sort(key=lambda rect: (rect[1], rect[0]))
    rows: list[dict] = []
    for rect in boxes:
        cy = (rect[1] + rect[3]) / 2.0
        for row in rows:
            if abs(cy - row["cy"]) < 0.25 * max(1, rect[3] - rect[1]):
                row["boxes"].append(rect)
                row["cy"] = (row["cy"] * (len(row["boxes"]) - 1) + cy) / len(row["boxes"])
                break
        else:
            rows.append({"cy": cy, "boxes": [rect]})
    rows.sort(key=lambda row: row["cy"])

    row_bounds: list[tuple[int, int]] = []
    for i, row in enumerate(rows):
        if len(rows) == 1:
            row_bounds.append((0, h))
            continue
        top = 0 if i == 0 else int(
            (max(b[3] for b in rows[i - 1]["boxes"]) + min(b[1] for b in row["boxes"])) / 2
        )
        bottom = h if i == len(rows) - 1 else int(
            (max(b[3] for b in row["boxes"]) + min(b[1] for b in rows[i + 1]["boxes"])) / 2
        )
        row_bounds.append((top, bottom))

    panels: list[Panel] = []
    for row, (cell_y0, cell_y1) in zip(rows, row_bounds):
        row_boxes = sorted(row["boxes"], key=lambda rect: rect[0])
        x_bounds = [0]
        for prev, curr in zip(row_boxes, row_boxes[1:]):
            x_bounds.append(int((prev[2] + curr[0]) / 2))
        x_bounds.append(w)
        for j, (x0, y0, x1, y1) in enumerate(row_boxes):
            ww, hh = x1 - x0, y1 - y0
            pad_left = int(0.35 * ww)
            pad_bottom = int(0.30 * hh)
            pad_top = int(0.04 * hh)
            pad_right = int(0.06 * ww)
            panels.append(
                Panel(
                    index=len(panels),
                    bbox=(
                        max(x_bounds[j], x0 - pad_left),
                        max(cell_y0, y0 - pad_top),
                        min(x_bounds[j + 1], x1 + pad_right),
                        min(cell_y1, y1 + pad_bottom),
                    ),
                    confidence=0.7,
                )
            )
    return panels
