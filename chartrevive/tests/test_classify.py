"""Tests for the explainable chart-type classifier."""

from __future__ import annotations

import cv2
import numpy as np

from chartrevive.vision.classify import classify_chart
from chartrevive.vision.plot_area import PlotArea


def _area(h: int, w: int) -> PlotArea:
    return PlotArea(
        left=10, top=10, right=w - 10, bottom=h - 10, x_axis_y=h - 10, y_axis_x=10
    )


def test_classify_bars() -> None:
    image = np.full((240, 320, 3), 255, np.uint8)
    for x in (50, 110, 170, 230):
        cv2.rectangle(image, (x, 80), (x + 35, 220), (200, 80, 40), -1)
    result = classify_chart(image, _area(*image.shape[:2]))
    assert result.chart_type == "bar", result


def test_classify_scatter() -> None:
    image = np.full((240, 320, 3), 255, np.uint8)
    rng = np.random.default_rng(2)
    for _ in range(40):
        x, y = rng.integers(25, 295), rng.integers(25, 215)
        cv2.circle(image, (int(x), int(y)), 4, (40, 80, 200), -1)
    result = classify_chart(image, _area(*image.shape[:2]))
    assert result.chart_type == "scatter", result


def test_classify_line() -> None:
    image = np.full((240, 320, 3), 255, np.uint8)
    points = np.array([[25, 200], [90, 160], [160, 120], [230, 70], [295, 40]], np.int32)
    cv2.polylines(image, [points], False, (30, 120, 30), 3)
    result = classify_chart(image, _area(*image.shape[:2]))
    assert result.chart_type == "line", result
