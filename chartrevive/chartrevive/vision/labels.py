"""Axis-title OCR and legend-text association.

These are deliberately best-effort: labels improve the generated code and the
series names, but the numeric pipeline never depends on them.
"""

from __future__ import annotations

import re

import cv2
import numpy as np

from chartrevive.calibration import parse_number
from chartrevive.schema import Series
from chartrevive.vision.plot_area import PlotArea
from chartrevive.vision.ticks import OcrItem, ocr_items


def _clean(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return text.strip(":：;；,，")


def _clean_fragment(text: str) -> str:
    text = re.sub(r"[^0-9A-Za-z().%/µ°\-\s]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def _merge_text_items(items: list[OcrItem]) -> str:
    """Stitch OCR fragments such as "Res" + "sponse" + "(a.u.)"."""
    fragments = [
        _clean_fragment(item.text)
        for item in sorted(items, key=lambda it: it.bbox[0])
    ]
    fragments = [
        f for f in fragments if f and re.search(r"[0-9A-Za-z]", f)
    ]
    merged = ""
    for fragment in fragments:
        if not merged:
            merged = fragment
            continue
        max_overlap = min(len(merged), len(fragment), 10)
        overlap = 0
        for k in range(max_overlap, 0, -1):
            if merged[-k:].lower() == fragment[:k].lower():
                overlap = k
                break
        if overlap:
            merged = merged + fragment[overlap:]
        else:
            merged = f"{merged} {fragment}"
    return merged.strip()


def _format_label(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return ""
    # "Time s" -> "Time (s)" for common short units.
    match = re.match(r"^(.+?)\s+([A-Za-zµ°%/]{1,4})$", text)
    if match and "(" not in text:
        base, unit = match.group(1), match.group(2)
        if unit.lower() in {"s", "ms", "min", "h", "m", "cm", "mm", "nm", "k", "a.u."}:
            return f"{base} ({unit})"
    return text


def _best_text(items: list[OcrItem], min_width: float = 8) -> str:
    candidates = [
        item
        for item in items
        if len(_clean(item.text)) >= 2
        and not _is_numeric(item.text)
        and (item.bbox[2] - item.bbox[0]) >= min_width
    ]
    if not candidates:
        return ""
    best = max(
        candidates,
        key=lambda item: ((item.bbox[2] - item.bbox[0]) * max(item.score, 0.1)),
    )
    return _clean(best.text)


def _is_numeric(text: str) -> bool:
    return parse_number(text) is not None


def _axis_text(items: list[OcrItem], min_width: float = 8) -> str:
    filtered = [
        item
        for item in items
        if not _is_numeric(item.text)
        and re.search(r"[0-9A-Za-z]", _clean_fragment(item.text))
        and len(_clean(item.text)) >= 1
        and (item.bbox[2] - item.bbox[0]) >= 3
    ]
    merged = _format_label(_merge_text_items(filtered))
    if merged:
        return merged
    return _best_text(items, min_width=min_width)


def extract_axis_labels(image: np.ndarray, area: PlotArea) -> tuple[str, str]:
    """Return (x_label, y_label); empty strings when OCR fails."""
    h, w = image.shape[:2]
    x_label = ""

    # X title sits below the tick labels. Try a narrow band first, then wider.
    for ratio0, ratio1 in ((0.06, 0.20), (0.10, 0.28)):
        y0 = min(h, area.bottom + int(h * ratio0))
        y1 = min(h, area.bottom + int(h * ratio1))
        if y1 - y0 < 12:
            continue
        crop = image[y0:y1, area.left : area.right]
        if crop.size == 0:
            continue
        items = ocr_items(
            crop,
            upscale=1.5,
            box_thresh=0.3,
            unclip_ratio=2.0,
            text_score=0.3,
        )
        text = _axis_text(items)
        if text:
            x_label = text
            break

    y_label = ""
    x1 = max(10, int(area.left * 0.45))
    crop = image[area.top : area.bottom, 0:x1]
    if crop.size:
        for rotation in (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE):
            rotated = cv2.rotate(crop, rotation)
            items = ocr_items(
                rotated,
                upscale=1.5,
                box_thresh=0.3,
                unclip_ratio=2.0,
                text_score=0.3,
            )
            text = _axis_text(items, min_width=12)
            if text:
                y_label = text
                break

    return x_label, y_label


def _hex_to_bgr(color: str | None) -> tuple[int, int, int] | None:
    if not color or not color.startswith("#") or len(color) != 7:
        return None
    try:
        r = int(color[1:3], 16)
        g = int(color[3:5], 16)
        b = int(color[5:7], 16)
    except ValueError:
        return None
    return b, g, r


def associate_legend(
    image: np.ndarray,
    area: PlotArea,
    series: list[Series],
) -> list[Series]:
    """Match legend text to series by finding a coloured swatch + nearby text."""
    if not series:
        return series
    items = [
        item
        for item in ocr_items(
            image,
            upscale=1.0,
            box_thresh=0.3,
            unclip_ratio=2.0,
            text_score=0.3,
        )
        if len(_clean(item.text)) >= 2 and not _is_numeric(item.text)
    ]
    if not items:
        return series

    image_i16 = image.astype(np.int16)
    used_names: set[str] = set()
    for item_series in series:
        color = _hex_to_bgr(item_series.color)
        if color is None:
            continue
        diff = np.abs(image_i16 - np.array(color, dtype=np.int16)).sum(axis=2)
        mask = (diff < 120).astype(np.uint8)
        if int(mask.sum()) < 20:
            continue
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        candidates: list[tuple[float, str]] = []
        for i in range(1, n):
            x, y, w, h, area_px = stats[i]
            # Only compact, rectangular swatches are legend keys.  Long thin
            # components are data lines and must not steal a legend label.
            if area_px < 15 or w < 6 or h < 3 or h > 70 or w > 220:
                continue
            if w > 3.5 * max(1, h) or h > 3.5 * max(1, w):
                continue
            swatch_right = x + w
            swatch_cy = y + h / 2.0
            for text_item in items:
                x0, y0, x1, y1 = text_item.bbox
                if x0 < swatch_right - 8 or x0 > swatch_right + 140:
                    continue
                if abs((y0 + y1) / 2.0 - swatch_cy) > 22:
                    continue
                distance = abs(x0 - swatch_right)
                candidates.append(
                    (float(text_item.score) - distance / 1000.0, _clean(text_item.text))
                )
        candidates.sort(key=lambda pair: pair[0], reverse=True)
        for _score, text in candidates:
            if len(text) < 2 or text in used_names:
                continue
            item_series.name = text
            used_names.add(text)
            break
    return series
