from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from chartrevive.io.image import load_image
from chartrevive.pipeline import PipelineOptions, run_panels
from chartrevive.vision.panels import detect_panels


def test_multi_panel_split_and_extract(tmp_path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(8, 3), dpi=200)
    for ax, offset in zip(axes, [0.0, 0.4]):
        x = np.arange(1, 7)
        y = 1.0 + 0.2 * x + offset
        ax.plot(x, y, marker="o", color="#0072B2")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Response (a.u.)")
    fig.tight_layout()
    image_path = tmp_path / "two_panel.png"
    fig.savefig(image_path, dpi=200, facecolor="white")
    plt.close(fig)

    panels = detect_panels(load_image(image_path))
    assert len(panels) == 2

    results = run_panels(
        image_path,
        PipelineOptions(
            chart_type="line",
            x_scale="linear",
            y_scale="linear",
            extract_labels=False,
        ),
    )
    assert len(results) == 2
    for result in results:
        assert result.spec.axes["x"].calibrated
        assert result.spec.axes["y"].calibrated
        assert len(result.spec.series) == 1


def test_two_by_two_panel_split(tmp_path: Path):
    fig, axes = plt.subplots(2, 2, figsize=(8, 6), dpi=150)
    for index, ax in enumerate(axes.flat):
        x = np.arange(1, 6)
        y = (index + 1) * x + 2
        ax.plot(x, y, marker="o", color="#0072B2")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
    fig.tight_layout()
    image_path = tmp_path / "four_panel.png"
    fig.savefig(image_path, dpi=150, facecolor="white")
    plt.close(fig)

    panels = detect_panels(load_image(image_path))
    assert len(panels) == 4

    results = run_panels(
        image_path,
        PipelineOptions(
            chart_type="line",
            x_scale="linear",
            y_scale="linear",
            extract_labels=False,
        ),
    )
    assert len(results) == 4
    for result in results:
        assert len(result.spec.series) == 1
        assert sum(len(series.points) for series in result.spec.series) >= 5
