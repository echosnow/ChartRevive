"""PDF page rendering and lightweight figure/caption candidates."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import pymupdf as fitz  # PyMuPDF
import numpy as np

_CAPTION_RE = re.compile(r"^\s*(figure|fig\.?|图)\s*\d+", re.IGNORECASE)


@dataclass
class FigureCandidate:
    page: int
    bbox: tuple[float, float, float, float]
    caption: str = ""
    score: float = 0.0


def page_count(pdf_path: str | Path) -> int:
    with fitz.open(str(pdf_path)) as doc:
        return doc.page_count


def _pixmap_to_bgr(pix: fitz.Pixmap) -> np.ndarray:
    image = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
        pix.height, pix.width, pix.n
    )
    if pix.n == 4:
        return cv2.cvtColor(image, cv2.COLOR_RGBA2BGR)
    if pix.n == 3:
        return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)


def render_page(
    pdf_path: str | Path, page: int = 0, dpi: int = 200
) -> np.ndarray:
    with fitz.open(str(pdf_path)) as doc:
        if page < 0 or page >= doc.page_count:
            raise IndexError(f"page {page} out of range (0..{doc.page_count - 1})")
        pix = doc[page].get_pixmap(dpi=dpi, alpha=False)
        return _pixmap_to_bgr(pix)


def render_clip(
    pdf_path: str | Path,
    page: int,
    bbox: tuple[float, float, float, float],
    dpi: int = 300,
) -> np.ndarray:
    with fitz.open(str(pdf_path)) as doc:
        rect = fitz.Rect(*bbox)
        pix = doc[page].get_pixmap(clip=rect, dpi=dpi, alpha=False)
        return _pixmap_to_bgr(pix)


def extract_figures(
    pdf_path: str | Path, max_pages: int | None = 20
) -> list[FigureCandidate]:
    """Find figure regions from caption blocks and nearby graphics.

    This is intentionally a suggestion engine: the UI lets the user adjust the
    box.  It is good enough for standard single-column journal PDFs.
    """
    candidates: list[FigureCandidate] = []
    with fitz.open(str(pdf_path)) as doc:
        pages = range(min(doc.page_count, max_pages) if max_pages else doc.page_count)
        for page_index in pages:
            page = doc[page_index]
            text = page.get_text("dict")
            captions: list[tuple[fitz.Rect, str]] = []
            for block in text.get("blocks", []):
                if block.get("type") != 0:
                    continue
                for line in block.get("lines", []):
                    line_text = "".join(span.get("text", "") for span in line.get("spans", []))
                    if _CAPTION_RE.match(line_text):
                        captions.append((fitz.Rect(line["bbox"]), line_text.strip()))
                        break
            if not captions:
                continue

            graphics: list[fitz.Rect] = []
            for block in page.get_text("dict").get("blocks", []):
                if block.get("type") == 1:
                    graphics.append(fitz.Rect(block["bbox"]))
            for drawing in page.get_drawings():
                rect = drawing.get("rect")
                if rect is not None:
                    graphics.append(fitz.Rect(rect))
            if not graphics:
                graphics = [page.rect]

            for caption_rect, caption_text in captions:
                # Prefer graphics immediately above the caption.
                above = [
                    g
                    for g in graphics
                    if g.y1 <= caption_rect.y0 + 4 and caption_rect.y0 - g.y1 < 240
                ]
                if above:
                    chosen = max(above, key=lambda r: r.get_area())
                    bbox = fitz.Rect(
                        min(chosen.x0, caption_rect.x0),
                        chosen.y0,
                        max(chosen.x1, caption_rect.x1),
                        caption_rect.y1,
                    )
                    score = 0.8
                else:
                    bbox = fitz.Rect(caption_rect)
                    score = 0.3
                candidates.append(
                    FigureCandidate(
                        page=page_index,
                        bbox=(bbox.x0, bbox.y0, bbox.x1, bbox.y1),
                        caption=caption_text,
                        score=score,
                    )
                )
    return candidates
