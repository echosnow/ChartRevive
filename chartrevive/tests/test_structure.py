"""Tests for the P0 structure gate (stacked bars / heatmaps)."""

from __future__ import annotations

import cv2
import numpy as np

from chartrevive.vision.plot_area import PlotArea
from chartrevive.vision.structure import analyze_structure


def _canvas(h: int = 240, w: int = 320) -> np.ndarray:
    return np.full((h, w, 3), 255, dtype=np.uint8)


def _area(h: int, w: int) -> PlotArea:
    return PlotArea(
        left=10,
        top=10,
        right=w - 10,
        bottom=h - 10,
        x_axis_y=h - 10,
        y_axis_x=10,
    )


def test_stacked_bars_are_blocked() -> None:
    image = _canvas()
    area = _area(*image.shape[:2])
    # Three two-segment bars: every column has a lower and an upper colour.
    for index, x in enumerate((60, 140, 220)):
        cv2.rectangle(image, (x, 150), (x + 50, 220), (60, 60, 220), -1)  # red
        cv2.rectangle(image, (x, 90), (x + 50, 150), (220, 160, 40), -1)  # blue
    report = analyze_structure(image, area, requested_type="bar")
    assert report.supported is False
    assert report.family == "stacked_bar"
    assert report.metrics["stacked_ratio"] >= 0.6


def test_plain_bars_are_supported() -> None:
    image = _canvas()
    area = _area(*image.shape[:2])
    for x in (60, 140, 220):
        cv2.rectangle(image, (x, 120), (x + 50, 220), (60, 60, 220), -1)
    report = analyze_structure(image, area, requested_type="bar")
    assert report.supported is True
    assert report.family == "bar"


def test_heatmap_is_blocked() -> None:
    image = _canvas()
    area = _area(*image.shape[:2])
    rng = np.random.default_rng(0)
    # Dense tiled colour grid (20 x 15 cells), like a heat-map.
    for row in range(15):
        for col in range(20):
            colour = tuple(int(v) for v in rng.integers(30, 240, size=3))
            cv2.rectangle(
                image,
                (12 + col * 14, 12 + row * 14),
                (12 + col * 14 + 13, 12 + row * 14 + 13),
                colour,
                -1,
            )
    report = analyze_structure(image, area, requested_type="scatter")
    assert report.supported is False
    assert report.family == "heatmap"
    assert report.metrics["n_colours"] >= 6


def test_uncalibrated_axes_are_blocked() -> None:
    image = _canvas()
    area = _area(*image.shape[:2])
    cv2.line(image, (10, 220), (310, 220), (0, 0, 0), 2)
    report = analyze_structure(image, area, requested_type="bar")
    # No axis specs supplied: structural screening is still allowed, so a plain
    # empty plot is not blocked by this call.  Passing explicit uncalibrated
    # axes must block.
    from chartrevive.schema import AxisSpec

    report = analyze_structure(
        image,
        area,
        requested_type="bar",
        x_axis=AxisSpec(scale="linear"),
        y_axis=AxisSpec(scale="linear"),
    )
    assert report.supported is False
    assert "calibrated" in " ".join(report.reasons)
