"""Compare an original chart image with a rendered preview."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from skimage.metrics import structural_similarity

from chartrevive.io.image import load_image


def compare_images(original: np.ndarray, rendered_path: str | Path) -> dict[str, float]:
    rendered = load_image(rendered_path)
    h, w = original.shape[:2]
    rendered = cv2.resize(rendered, (w, h), interpolation=cv2.INTER_AREA)

    gray_a = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(rendered, cv2.COLOR_BGR2GRAY)
    ssim = float(structural_similarity(gray_a, gray_b, data_range=255))

    orb = cv2.ORB_create(nfeatures=800)
    kp_a, des_a = orb.detectAndCompute(gray_a, None)
    kp_b, des_b = orb.detectAndCompute(gray_b, None)
    matches = 0
    if des_a is not None and des_b is not None and len(des_a) > 0 and len(des_b) > 0:
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        raw = matcher.match(des_a, des_b)
        raw = sorted(raw, key=lambda m: m.distance)
        matches = len([m for m in raw if m.distance < 60])

    return {
        "ssim": round(ssim, 6),
        "orb_matches": float(matches),
        "keypoints_original": float(len(kp_a) if kp_a else 0),
        "keypoints_rendered": float(len(kp_b) if kp_b else 0),
    }
