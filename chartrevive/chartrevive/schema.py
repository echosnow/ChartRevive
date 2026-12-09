"""Typed data model shared by the CLI, notebook and Streamlit UI.

The central contract is :class:`ChartSpec`: everything the pipeline extracts,
the human edits, and the code generator renders goes through this object.
"""

from __future__ import annotations

import json
import math
from enum import Enum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class PointStatus(str, Enum):
    auto = "auto"
    confirmed = "confirmed"
    edited = "edited"


class DataPoint(BaseModel):
    model_config = ConfigDict(use_enum_values=True)

    x: float
    y: float
    x_err: float | None = None
    y_err: float | None = None
    pixel: tuple[float, float] = (0.0, 0.0)
    confidence: float = 0.0
    status: PointStatus = PointStatus.auto
    note: str = ""


class AxisSpec(BaseModel):
    """One axis: tick evidence plus the pixel <-> value calibration.

    ``value = a * pixel + b`` for linear axes and
    ``log10(value) = a * pixel + b`` for log axes.  For image axes, pixel is
    measured from the left/top of the *figure* image, not the plot area.
    """

    label: str = ""
    unit: str = ""
    scale: Literal["linear", "log", "category", "time"] = "linear"
    categories: list[str] = Field(default_factory=list)
    ticks: list[tuple[float, float]] = Field(default_factory=list)
    fit_residual: float | None = None
    a: float = 0.0
    b: float = 0.0
    calibrated: bool = False
    pixel_min: float | None = None
    pixel_max: float | None = None

    def pixel_to_value(self, pixel: float) -> float:
        if not self.calibrated or self.a == 0:
            return float("nan")
        if self.scale == "log":
            return 10.0 ** (self.a * pixel + self.b)
        return self.a * pixel + self.b

    def value_to_pixel(self, value: float) -> float:
        if not self.calibrated or self.a == 0:
            return float("nan")
        if self.scale == "log":
            if value <= 0:
                return float("nan")
            return (math.log10(value) - self.b) / self.a
        return (value - self.b) / self.a


class Series(BaseModel):
    name: str
    color: str | None = None
    marker: str | None = None
    linestyle: str | None = None
    points: list[DataPoint] = Field(default_factory=list)

    @property
    def confidence(self) -> float:
        if not self.points:
            return 0.0
        return sum(p.confidence for p in self.points) / len(self.points)


class SourceInfo(BaseModel):
    kind: Literal["image", "pdf"] = "image"
    path: str = ""
    page: int | None = None
    bbox: tuple[float, float, float, float] | None = None
    sha256: str = ""
    caption: str = ""


class ChartSpec(BaseModel):
    chart_type: Literal["line", "scatter", "bar"] = "line"
    title: str = ""
    axes: dict[str, AxisSpec] = Field(
        default_factory=lambda: {"x": AxisSpec(), "y": AxisSpec()}
    )
    series: list[Series] = Field(default_factory=list)
    legend: dict[str, str] = Field(default_factory=dict)
    source: SourceInfo = Field(default_factory=SourceInfo)
    structure: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    style: dict[str, Any] = Field(default_factory=dict)

    # ------------------------------------------------------------------ io
    def to_json(self, path: str | Path | None = None) -> str:
        text = self.model_dump_json(indent=2)
        if path is not None:
            Path(path).write_text(text, encoding="utf-8")
        return text

    @classmethod
    def from_json(cls, path: str | Path) -> "ChartSpec":
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))

    # -------------------------------------------------------------- exports
    def to_rows(self) -> list[dict[str, Any]]:
        """Long table used for CSV export and ``st.data_editor``."""
        rows: list[dict[str, Any]] = []
        for s in self.series:
            for p in s.points:
                rows.append(
                    {
                        "series": s.name,
                        "x": p.x,
                        "y": p.y,
                        "x_err": p.x_err,
                        "y_err": p.y_err,
                        "confidence": p.confidence,
                        "status": p.status,
                        "pixel_x": p.pixel[0],
                        "pixel_y": p.pixel[1],
                    }
                )
        return rows

    @classmethod
    def from_rows(cls, rows: list[dict[str, Any]], base: "ChartSpec | None" = None) -> "ChartSpec":
        """Rebuild series from the UI's editable long table."""
        spec = base.model_copy(deep=True) if base is not None else cls()
        grouped: dict[str, list[DataPoint]] = {}
        for row in rows:
            name = str(row.get("series") or "series_1")
            try:
                x = float(row["x"])
                y = float(row["y"])
            except (KeyError, TypeError, ValueError):
                continue
            status = row.get("status", "auto")
            if status not in {s.value for s in PointStatus}:
                status = "auto"
            grouped.setdefault(name, []).append(
                DataPoint(
                    x=x,
                    y=y,
                    x_err=_opt_float(row.get("x_err")),
                    y_err=_opt_float(row.get("y_err")),
                    confidence=_opt_float(row.get("confidence")) or 0.0,
                    status=status,  # type: ignore[arg-type]
                    pixel=(
                        _opt_float(row.get("pixel_x")) or 0.0,
                        _opt_float(row.get("pixel_y")) or 0.0,
                    ),
                )
            )
        spec.series = [
            Series(
                name=name,
                color=next((s.color for s in spec.series if s.name == name), None),
                marker=next((s.marker for s in spec.series if s.name == name), None),
                points=sorted(pts, key=lambda p: p.x),
            )
            for name, pts in grouped.items()
        ]
        return spec

    def summary(self) -> str:
        n_points = sum(len(s.points) for s in self.series)
        return (
            f"{self.chart_type}: {len(self.series)} series, {n_points} points; "
            f"x={self.axes['x'].scale}, y={self.axes['y'].scale}"
        )


def _opt_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def spec_from_json_file(path: str | Path) -> ChartSpec:
    return ChartSpec.model_validate_json(Path(path).read_text(encoding="utf-8"))


def dumps(obj: Any) -> str:
    """Small helper for provenance blobs."""
    return json.dumps(obj, ensure_ascii=False, indent=2, default=str)
