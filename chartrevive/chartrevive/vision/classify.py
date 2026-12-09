"""Cheap chart-type classifier used when the caller passes ``chart_type="auto"``.

The classifier is intentionally simple and explainable: it looks at the shape
of coloured connected components inside the plot area.  It is *not* a learned
model; it exists so that batch runs and the UI can make a defensible first
guess, while the user can always override it.  When evidence is weak it
returns ``line`` (the most permissive extractor).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from chartrevive.vision.plot_area import PlotArea


@dataclass
class Classification:
    chart_type: str
    confidence: float
    reasons: list[str]

    def to_dict(self) -> dict:
        return {
            "chart_type": self.chart_type,
            "confidence": round(float(self.confidence), 3),
            "reasons": list(self.reasons),
        }


def classify_chart(image: np.ndarray, area: PlotArea) -> Classification:
    roi = area.crop(image)
    if roi.size == 0:
        return Classification("line", 0.0, ["empty plot area"])

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = ((hsv[:, :, 1] > 45) & (hsv[:, :, 2] > 40)).astype(np.uint8)
    if int(mask.sum()) < 50:
        return Classification("line", 0.2, ["almost no coloured pixels; default line"])

    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    height, width = mask.shape[:2]
    components: list[tuple[int, int, int, int, int, float]] = []
    for index in range(1, n):
        x, y, w, h, area_px = stats[index]
        if area_px < 12:
            continue
        components.append((x, y, w, h, area_px, w / float(h) if h else 0.0))
    if not components:
        return Classification("line", 0.2, ["no usable components; default line"])

    tall = [c for c in components if c[4] >= 40 and c[5] <= 0.45 and c[3] >= 0.12 * height]
    compact = [
        c
        for c in components
        if 0.55 <= c[5] <= 1.8 and 12 <= c[4] <= 0.02 * width * height
    ]
    wide = [c for c in components if c[5] >= 2.5 or c[2] >= 0.55 * width]
    coverage = float(mask.mean())

    if len(tall) >= 3 and len(tall) >= 0.25 * len(components):
        return Classification(
            "bar",
            min(0.95, 0.55 + 0.05 * len(tall)),
            [f"{len(tall)} tall components", f"coverage={coverage:.2f}"],
        )
    if len(compact) >= 15 and len(compact) >= 0.5 * len(components):
        return Classification(
            "scatter",
            min(0.9, 0.5 + 0.01 * len(compact)),
            [f"{len(compact)} compact components", f"coverage={coverage:.2f}"],
        )
    if wide:
        return Classification(
            "line",
            min(0.9, 0.5 + 0.04 * len(wide)),
            [f"{len(wide)} wide/elongated components", f"coverage={coverage:.2f}"],
        )
    if len(components) <= 6:
        return Classification("line", 0.45, ["few components; default line"])
    return Classification(
        "scatter",
        0.35,
        ["mixed component shapes; weak evidence, default scatter"],
    )
