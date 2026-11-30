"""Synthetic scientific charts with exact ground truth.

Used both as a smoke test and as the regression benchmark for the extraction
pipeline.  Everything is deterministic given a seed.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from chartrevive.schema import ChartSpec, DataPoint, Series  # noqa: E402

PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#F0E442", "#56B4E9"]
MARKERS = ["o", "s", "^", "D", "v", "P"]


@dataclass
class SynthConfig:
    chart_type: str = "line"
    n_series: int = 2
    n_points: int = 12
    style: str = "default"
    y_scale: str = "linear"
    noise: float = 0.03
    seed: int = 0
    dpi: int = 200
    figsize: tuple[float, float] = (4.0, 3.0)


def _apply_style(ax, style: str) -> None:
    if style == "nature":
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=7, direction="out", length=3)
        ax.xaxis.label.set_size(8)
        ax.yaxis.label.set_size(8)
        ax.grid(False)
    elif style == "seaborn":
        ax.grid(True, color="#dddddd", linewidth=0.6, alpha=0.8)
        ax.set_axisbelow(True)
    else:
        ax.grid(False)


def _make_y(rng: np.random.Generator, x: np.ndarray, log_scale: bool) -> np.ndarray:
    base = float(rng.uniform(1.5, 6.0))
    trend = float(rng.uniform(-0.25, 0.35))
    amp = float(rng.uniform(0.15, 0.8))
    phase = float(rng.uniform(0, 2 * np.pi))
    x_norm = (x - x.min()) / max(x.max() - x.min(), 1e-9)
    if log_scale:
        y = base * np.exp(trend * x_norm * 2.0) * (1.0 + 0.25 * np.sin(2 * np.pi * x_norm + phase))
    else:
        y = base + trend * (x - x.min()) + amp * np.sin(2 * np.pi * x_norm + phase)
    y = y + rng.normal(0, 0.03 * max(abs(float(np.mean(y))), 1e-6), size=y.shape)
    if log_scale:
        y = np.clip(y, 1e-3, None)
    else:
        y = y - float(y.min()) + 0.4
    return y


def generate_one(
    out_dir: str | Path,
    config: SynthConfig,
    index: int = 0,
) -> dict:
    """Generate one chart image plus its ground-truth JSON."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(config.seed + index * 1009)

    fig, ax = plt.subplots(figsize=config.figsize, dpi=config.dpi)
    series_payload: list[dict] = []

    if config.chart_type == "bar":
        x = np.arange(config.n_points, dtype=float)
        width = 0.8 / max(config.n_series, 1)
        for i in range(config.n_series):
            y = _make_y(rng, x, log_scale=False)
            if config.y_scale == "log":
                y = y + 1.0
            offset = (i - (config.n_series - 1) / 2.0) * width
            color = PALETTE[i % len(PALETTE)]
            ax.bar(x + offset, y, width=width, color=color, label=f"series {i + 1}")
            series_payload.append(
                {
                    "name": f"series {i + 1}",
                    "color": color,
                    "points": [{"x": float(xi), "y": float(yi)} for xi, yi in zip(x, y)],
                }
            )
    else:
        x = np.linspace(1.0, 10.0, config.n_points)
        for i in range(config.n_series):
            y = _make_y(rng, x, log_scale=(config.y_scale == "log"))
            color = PALETTE[i % len(PALETTE)]
            marker = MARKERS[i % len(MARKERS)]
            if config.chart_type == "scatter":
                ax.scatter(x, y, s=28, color=color, marker=marker, label=f"series {i + 1}")
            else:
                ax.plot(
                    x,
                    y,
                    color=color,
                    marker=marker,
                    markersize=3.0,
                    linewidth=1.3,
                    label=f"series {i + 1}",
                )
            series_payload.append(
                {
                    "name": f"series {i + 1}",
                    "color": color,
                    "marker": marker,
                    "points": [{"x": float(xi), "y": float(yi)} for xi, yi in zip(x, y)],
                }
            )

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Response (a.u.)")
    if config.y_scale == "log":
        ax.set_yscale("log")
    _apply_style(ax, config.style)
    ax.legend(frameon=False, fontsize=7, loc="best")
    fig.tight_layout()

    image_path = out_dir / f"chart_{index:04d}.png"
    fig.savefig(image_path, dpi=config.dpi, facecolor="white")
    plt.close(fig)

    truth = {
        "id": f"chart_{index:04d}",
        "image": str(image_path.name),
        "chart_type": config.chart_type,
        "x_scale": "linear",
        "y_scale": config.y_scale,
        "style": config.style,
        "series": series_payload,
        "config": {**asdict(config), "figsize": list(config.figsize)},
    }
    truth_path = out_dir / f"chart_{index:04d}.json"
    truth_path.write_text(json.dumps(truth, ensure_ascii=False, indent=2), encoding="utf-8")
    return truth


def generate_batch(
    out_dir: str | Path,
    n: int = 30,
    seed: int = 0,
    chart_types: Iterable[str] = ("line", "scatter", "bar"),
    styles: Iterable[str] = ("default", "seaborn", "nature"),
    scales: Iterable[str] = ("linear", "log"),
) -> list[dict]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    chart_types = list(chart_types)
    styles = list(styles)
    scales = list(scales)
    records: list[dict] = []
    for i in range(n):
        ctype = chart_types[i % len(chart_types)]
        style = styles[(i // len(chart_types)) % len(styles)]
        scale = scales[(i // (len(chart_types) * len(styles))) % len(scales)]
        n_series = 1 + (i % 2)
        cfg = SynthConfig(
            chart_type=ctype,
            n_series=n_series,
            n_points=10 + (i % 4) * 2,
            style=style,
            y_scale=scale,
            seed=seed + i * 17,
        )
        records.append(generate_one(out_dir, cfg, index=i))
    (out_dir / "index.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return records


def truth_to_spec(truth: dict) -> ChartSpec:
    """Convert a truth record into a ChartSpec (without calibration)."""
    spec = ChartSpec(chart_type=truth["chart_type"])
    spec.axes["x"].scale = truth.get("x_scale", "linear")
    spec.axes["y"].scale = truth.get("y_scale", "linear")
    for item in truth["series"]:
        spec.series.append(
            Series(
                name=item["name"],
                color=item.get("color"),
                marker=item.get("marker"),
                points=[
                    DataPoint(x=float(p["x"]), y=float(p["y"]), confidence=1.0)
                    for p in item["points"]
                ],
            )
        )
    return spec
