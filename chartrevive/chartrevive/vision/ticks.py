"""Tick-mark detection and tick-label OCR.

The detector intentionally focuses on *major* ticks: it finds short marks just
outside the axis line, then OCRs the label strip once and pairs labels to marks.
When OCR is unavailable or fails, only pixel positions are returned so the UI
can ask the user for values.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from chartrevive.calibration import parse_number
from chartrevive.vision.plot_area import PlotArea, to_gray

# RapidOCR occasionally logs non-GBK characters on Windows; make the streams
# UTF-8 so OCR never dies because of console encoding.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except Exception:
        pass


@dataclass
class TickCandidate:
    pixel: float
    value: float | None
    text: str = ""
    confidence: float = 0.0
    bbox: tuple[int, int, int, int] = (0, 0, 0, 0)


@dataclass
class OcrItem:
    text: str
    score: float
    bbox: tuple[int, int, int, int]


@lru_cache(maxsize=1)
def _engine():
    from rapidocr_onnxruntime import RapidOCR

    return RapidOCR()


@lru_cache(maxsize=1)
def _digit_templates() -> dict[str, list[np.ndarray]]:
    """Render 0-9 in common fonts; used to read log-axis mantissas."""
    fonts = [
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/calibri.ttf",
        "C:/Windows/Fonts/times.ttf",
        str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"),
    ]
    templates: dict[str, list[np.ndarray]] = {str(d): [] for d in range(10)}
    for font_path in fonts:
        if not Path(font_path).exists():
            continue
        for size in (20, 24, 28, 32):
            try:
                font = ImageFont.truetype(font_path, size)
            except Exception:
                continue
            for digit in templates:
                image = Image.new("L", (64, 64), 255)
                ImageDraw.Draw(image).text((6, 6), digit, font=font, fill=0)
                arr = np.array(image)
                ys, xs = np.where(arr < 200)
                if xs.size == 0:
                    continue
                arr = arr[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
                arr = cv2.resize(arr, (28, 28), interpolation=cv2.INTER_AREA)
                templates[digit].append((arr < 127).astype(np.float32))
    return templates


def _classify_char_mask(mask: np.ndarray) -> tuple[int | None, float]:
    if mask is None or mask.size == 0:
        return None, 0.0
    mask = (mask > 0).astype(np.uint8) * 255
    char = cv2.resize(mask, (28, 28), interpolation=cv2.INTER_AREA)
    char = (char > 127).astype(np.float32)
    best_score = 0.0
    best_digit: int | None = None
    for digit, templates in _digit_templates().items():
        for template in templates:
            denom = float(
                np.sqrt((template * template).sum() * (char * char).sum())
            ) + 1e-9
            score = float((template * char).sum() / denom)
            if score > best_score:
                best_score = score
                best_digit = int(digit)
    if best_digit is not None and best_score >= 0.45:
        return best_digit, best_score
    return None, best_score


def _classify_first_digit(label_img: np.ndarray) -> tuple[int | None, float]:
    if label_img is None or label_img.size == 0:
        return None, 0.0
    gray = (
        cv2.cvtColor(label_img, cv2.COLOR_BGR2GRAY)
        if label_img.ndim == 3
        else label_img
    )
    if gray.shape[0] < 5 or gray.shape[1] < 3:
        return None, 0.0
    _, binary = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    comps = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < 8 or h < 5:
            continue
        comps.append((x, y, w, h, i))
    if not comps:
        return None, 0.0
    comps.sort(key=lambda c: c[0])

    for x, y, w, h, i in comps:
        # Skip minus signs / horizontal dashes.
        if w > 2 * h and h < 8:
            continue
        comp = (labels == i).astype(np.uint8)[y : y + h, x : x + w]
        digit, score = _classify_char_mask(comp)
        if digit is not None:
            return digit, score
        return None, score
    return None, 0.0


def _template_read_label(label_img: np.ndarray) -> tuple[float | None, str, float]:
    """Read a small numeric label by digit templates (works for single digits)."""
    if label_img is None or label_img.size == 0:
        return None, "", 0.0
    gray = (
        cv2.cvtColor(label_img, cv2.COLOR_BGR2GRAY)
        if label_img.ndim == 3
        else label_img
    )
    _, binary = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    comps = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < 6 or h < 3:
            continue
        # Vertical tick marks are thin and tall; do not read them as "1".
        if w < 4 and h > 8:
            continue
        comps.append((x, y, w, h, i, area))
    comps.sort(key=lambda c: c[0])

    chars: list[str] = []
    scores: list[float] = []
    for x, y, w, h, i, area in comps:
        if w > 2 * h and h < 8:
            chars.append("-")
            continue
        if w <= 6 and h <= 6 and area < 30:
            chars.append(".")
            continue
        comp = (labels == i).astype(np.uint8)[y : y + h, x : x + w]
        digit, score = _classify_char_mask(comp)
        if digit is not None:
            chars.append(str(digit))
            scores.append(score)
    text = "".join(chars)
    value = parse_number(text)
    return value, text, max(scores) if scores else 0.0


def _looks_like_log_text(text: str) -> bool:
    t = text.replace("×", "x").replace("X", "x").replace("*", "x").replace(" ", "")
    return bool(
        re.search(r"(?:x10|\^\s*[-+]?\d|10\s*[⁻⁰¹²³⁴⁵⁶⁷⁸⁹])", t)
    )


def _log_label_value(label_img: np.ndarray, text: str) -> tuple[float | None, float]:
    """Read ``m x 10^e`` reliably: OCR text for m/e, templates as fallback."""
    normalized = (
        text.replace("×", "x").replace("X", "x").replace("*", "x").replace(" ", "")
    )
    mantissa: float | None = None
    exponent = 0

    # Pure power label: 10^0, 10^-1, 10² ...
    power_match = re.match(r"^10\s*\^?\s*([-+]?\d)", normalized)
    if power_match:
        mantissa = 1.0
        try:
            exponent = int(power_match.group(1))
        except ValueError:
            exponent = 0
    else:
        # Decimal mantissa before the multiplication sign, e.g. 1.6x10^0.
        mantissa_match = re.match(r"^(\d+(?:[.,]\d+)?)", normalized)
        if mantissa_match:
            try:
                mantissa = float(mantissa_match.group(1).replace(",", "."))
            except ValueError:
                mantissa = None
        exp_match = re.search(r"10\s*\^?\s*([-+]?\d)", normalized)
        if exp_match:
            try:
                exponent = int(exp_match.group(1))
            except ValueError:
                exponent = 0

    if mantissa is None:
        digit, score = _classify_first_digit(label_img)
        if digit is None:
            return None, score
        mantissa = float(digit)
    else:
        _, score = _classify_first_digit(label_img)

    value = float(mantissa) * (10.0 ** exponent)
    return value, score


def ocr_items(
    image: np.ndarray,
    upscale: float = 2.0,
    box_thresh: float = 0.1,
    unclip_ratio: float = 2.5,
    text_score: float = 0.1,
) -> list[OcrItem]:
    """Run RapidOCR on a BGR crop and normalize the result.

    Low detection thresholds matter for tick labels: an isolated ``2`` is a
    perfectly valid label but a weak text box, so the defaults here are more
    permissive than RapidOCR's.
    """
    if image is None or image.size == 0:
        return []
    crop = image
    if upscale != 1.0:
        crop = cv2.resize(
            crop, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_CUBIC
        )
    crop = cv2.copyMakeBorder(crop, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    try:
        result, _ = _engine()(
            crop,
            box_thresh=box_thresh,
            unclip_ratio=unclip_ratio,
            text_score=text_score,
        )
    except Exception:
        return []
    items: list[OcrItem] = []
    if not result:
        return items
    for entry in result:
        try:
            box, text, score = entry[0], str(entry[1]), float(entry[2])
        except (IndexError, TypeError, ValueError):
            continue
        if not text:
            continue
        xs = [float(p[0]) for p in box]
        ys = [float(p[1]) for p in box]
        # map back to the original crop coordinate system
        x0 = int(round(min(xs) / upscale - 8 / upscale))
        y0 = int(round(min(ys) / upscale - 8 / upscale))
        x1 = int(round(max(xs) / upscale - 8 / upscale))
        y1 = int(round(max(ys) / upscale - 8 / upscale))
        items.append(OcrItem(text=text.strip(), score=score, bbox=(x0, y0, x1, y1)))
    return items


def _group_indices(indices: np.ndarray, gap: int = 1) -> list[list[int]]:
    groups: list[list[int]] = []
    for i in indices:
        i = int(i)
        if groups and i - groups[-1][-1] <= gap:
            groups[-1].append(i)
        else:
            groups.append([i])
    return groups


def detect_tick_marks(
    image: np.ndarray,
    area: PlotArea,
    axis: str,
    band: int = 14,
    min_dark: int = 2,
    max_width: int = 7,
) -> list[int]:
    """Return pixel positions of major tick marks along one axis."""
    gray = to_gray(image)
    h, w = gray.shape[:2]
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    if axis == "x":
        y0 = min(h, area.bottom + 2)
        y1 = min(h, area.bottom + band)
        if y1 <= y0:
            return []
        strip = binary[y0:y1, area.left : area.right]
        scores = np.count_nonzero(strip, axis=0)
        idx = np.where(scores >= min_dark)[0]
        groups = _group_indices(idx, gap=1)
        positions = [
            area.left + int(round(np.mean(g)))
            for g in groups
            if 1 <= len(g) <= max_width
        ]
        lo, hi = area.left + 4, area.right - 4
    else:
        x0 = max(0, area.left - band)
        x1 = max(0, area.left - 2)
        if x1 <= x0:
            return []
        strip = binary[area.top : area.bottom, x0:x1]
        scores = np.count_nonzero(strip, axis=1)
        idx = np.where(scores >= min_dark)[0]
        groups = _group_indices(idx, gap=1)
        positions = [
            area.top + int(round(np.mean(g)))
            for g in groups
            if 1 <= len(g) <= max_width
        ]
        lo, hi = area.top + 4, area.bottom - 4

    positions = [p for p in positions if lo <= p <= hi]
    # Remove near-duplicates while keeping order.
    dedup: list[int] = []
    for p in sorted(positions):
        if not dedup or p - dedup[-1] > 3:
            dedup.append(p)
    return dedup


def _pair_labels(
    marks: list[float],
    items: list[OcrItem],
    axis: str,
    area: PlotArea,
    tolerance: float = 18.0,
) -> list[TickCandidate]:
    candidates: list[TickCandidate] = []
    used: set[int] = set()
    for mark in marks:
        best_idx = None
        best_dist = tolerance
        for i, item in enumerate(items):
            if i in used:
                continue
            x0, y0, x1, y1 = item.bbox
            if axis == "x":
                center = area.left + (x0 + x1) / 2.0
            else:
                center = area.top + (y0 + y1) / 2.0
            dist = abs(center - mark)
            if dist < best_dist:
                best_dist = dist
                best_idx = i
        if best_idx is None:
            candidates.append(TickCandidate(pixel=float(mark), value=None))
            continue
        item = items[best_idx]
        used.add(best_idx)
        value = parse_number(item.text)
        candidates.append(
            TickCandidate(
                pixel=float(mark),
                value=value,
                text=item.text,
                confidence=item.score,
                bbox=item.bbox,
            )
        )
    return candidates


def _norm_ocr_text(text: str) -> str:
    t = text.strip()
    if t in {"o", "O"}:
        return "0"
    if t in {"l", "I", "|"}:
        return "1"
    return t


def _merge_x_label(
    items: list[OcrItem], center: float
) -> tuple[float | None, str, float]:
    """Reconstruct a decimal x label from OCR fragments such as "2", ".", "5"."""
    near: list[OcrItem] = []
    for item in items:
        bw = item.bbox[2] - item.bbox[0]
        bh = item.bbox[3] - item.bbox[1]
        if bw < 3 and bh > 8:
            continue
        cx = (item.bbox[0] + item.bbox[2]) / 2.0
        if abs(cx - center) <= 42:
            near.append(item)
    near.sort(key=lambda it: it.bbox[0])

    singles: list[tuple[OcrItem, str, float]] = []
    for item in near:
        text = _norm_ocr_text(item.text)
        value = parse_number(text)
        if value is not None:
            singles.append((item, text, value))

    # Prefer a complete multi-character label (e.g. "2.5", "10.0").
    multi = [x for x in singles if len(x[1]) >= 2]
    if multi:
        item, text, value = max(multi, key=lambda x: (x[0].score, len(x[1])))
        if text.endswith("."):
            right = [x for x in near if x.bbox[0] > item.bbox[2] - 2]
            if right:
                text = text + _norm_ocr_text(right[0].text)
        text = re.sub(r"\.{2,}", ".", text)
        value = parse_number(text)
        if value is not None:
            return value, text, item.score

    # Otherwise use the single character closest to the tick centre.
    if singles:
        item, text, value = min(
            singles,
            key=lambda x: abs((x[0].bbox[0] + x[0].bbox[2]) / 2.0 - center),
        )
        return value, text, item.score

    merged = "".join(_norm_ocr_text(it.text) for it in near)
    merged = re.sub(r"\.{2,}", ".", merged)
    value = parse_number(merged)
    return value, merged, max((it.score for it in near), default=0.0)


def auto_ticks(
    image: np.ndarray,
    area: PlotArea,
    axis: str,
    use_ocr: bool = True,
) -> list[TickCandidate]:
    """Detect major ticks and (optionally) attach values from OCR labels."""
    marks = detect_tick_marks(image, area, axis)
    if not marks:
        return []
    if not use_ocr:
        return [TickCandidate(pixel=float(m), value=None) for m in marks]

    gray = to_gray(image)
    h, w = gray.shape[:2]

    if axis == "y":
        # Use OCR label boxes directly as anchors.  On log axes the detected
        # tick marks include minor ticks, which would otherwise steal labels
        # from the major ticks.
        x0 = max(0, area.left - 180)
        x1 = max(0, area.left - 4)
        crop = image[area.top : area.bottom, x0:x1]
        items = ocr_items(crop, upscale=1.5)
        log_like = sum(1 for item in items if _looks_like_log_text(item.text)) >= 2
        candidates: list[TickCandidate] = []
        for item in items:
            confidence = item.score
            normalized = (
                item.text.replace("×", "x")
                .replace("X", "x")
                .replace("*", "x")
                .replace(" ", "")
            )
            if log_like and not (re.match(r"\d", normalized) and "10" in normalized):
                # Fragments such as "3", "(a.t" or ".100" are OCR noise.
                continue
            if log_like:
                b0, b1, b2, b3 = item.bbox
                label_img = crop[
                    max(0, b1 - 3) : max(0, b3 + 3),
                    max(0, b0 - 3) : max(0, b2 + 3),
                ]
                value, digit_score = _log_label_value(label_img, item.text)
                if value is None:
                    value = parse_number(item.text)
                confidence = max(confidence, digit_score)
            else:
                value = parse_number(item.text)
            if value is None:
                continue
            bw = item.bbox[2] - item.bbox[0]
            bh = item.bbox[3] - item.bbox[1]
            # Rotated axis titles are tall and narrow; keep tick labels.
            if bh > 0 and bw / bh < 0.6 and bh > 30:
                continue
            cy = area.top + (item.bbox[1] + item.bbox[3]) / 2.0
            if not (area.top <= cy <= area.bottom):
                continue
            if marks and not any(abs(cy - mark) <= 10 for mark in marks):
                continue
            candidates.append(
                TickCandidate(
                    pixel=float(cy),
                    value=value,
                    text=item.text,
                    confidence=confidence,
                    bbox=item.bbox,
                )
            )
        candidates.sort(key=lambda t: t.pixel)
        deduped: list[TickCandidate] = []
        for candidate in candidates:
            if any(abs(candidate.pixel - existing.pixel) < 8 for existing in deduped):
                continue
            deduped.append(candidate)
        if deduped:
            return deduped

    candidates: list[TickCandidate] = []
    for mark in marks:
        p = int(round(mark))
        if axis == "x":
            y0 = min(h, area.bottom + 10)
            y1 = min(h, area.bottom + 75)
            x0 = max(0, p - 32)
            x1 = min(w, p + 32)
            crop = image[y0:y1, x0:x1]
            center = crop.shape[1] / 2.0 if crop.size else 0.0
        else:
            y0 = max(0, p - 17)
            y1 = min(h, p + 17)
            x0 = max(0, area.left - 100)
            x1 = max(0, area.left - 3)
            crop = image[y0:y1, x0:x1]
            center = crop.shape[0] / 2.0 if crop.size else 0.0

        items = ocr_items(crop, upscale=3.0 if axis == "x" else 2.0)
        if axis == "x":
            value, text, confidence = _merge_x_label(items, center)
            if value is None:
                value, text, confidence = _template_read_label(crop)
            candidates.append(
                TickCandidate(
                    pixel=float(mark),
                    value=value,
                    text=text,
                    confidence=confidence,
                )
            )
            continue

        best: tuple[float, OcrItem, float] | None = None
        for item in items:
            value = parse_number(item.text)
            if value is None:
                continue
            bw = item.bbox[2] - item.bbox[0]
            bh = item.bbox[3] - item.bbox[1]
            # A bare tick mark can be read as "1" or "|"; reject very thin boxes.
            if bw < 3 and bh > 8:
                continue
            if axis == "x":
                pos = (item.bbox[0] + item.bbox[2]) / 2.0
            else:
                pos = (item.bbox[1] + item.bbox[3]) / 2.0
            dist = abs(pos - center)
            if best is None or dist < best[0]:
                best = (dist, item, value)

        candidates.append(
            TickCandidate(
                pixel=float(mark),
                value=best[2] if best else None,
                text=best[1].text if best else "",
                confidence=best[1].score if best else 0.0,
                bbox=best[1].bbox if best else (0, 0, 0, 0),
            )
        )
    return candidates


def tick_positions_with_values(
    ticks: list[TickCandidate],
) -> list[tuple[float, float]]:
    return [(t.pixel, float(t.value)) for t in ticks if t.value is not None]
