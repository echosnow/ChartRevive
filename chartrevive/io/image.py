"""Image loading/saving helpers that work with non-ASCII Windows paths."""

from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np


def load_image(path: str | Path) -> np.ndarray:
    path = Path(path)
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"cannot decode image: {path}")
    return image


def save_image(path: str | Path, image: np.ndarray) -> None:
    path = Path(path)
    suffix = path.suffix or ".png"
    ok, buffer = cv2.imencode(suffix, image)
    if not ok:
        raise ValueError(f"cannot encode image as {suffix}")
    buffer.tofile(str(path))


def crop_box(
    image: np.ndarray, bbox: tuple[int, int, int, int] | None
) -> np.ndarray:
    if bbox is None:
        return image
    x0, y0, x1, y1 = [int(round(v)) for v in bbox]
    h, w = image.shape[:2]
    x0, x1 = max(0, min(x0, w - 1)), max(x0 + 1, min(x1, w))
    y0, y1 = max(0, min(y0, h - 1)), max(y0 + 1, min(y1, h))
    return image[y0:y1, x0:x1].copy()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()
