"""Human-digitisation backend: import WebPlotDigitizer JSON/CSV (and ChartSpec).

This is the "fill the gap" backend: WebPlotDigitizer is mature at precise manual
digitisation but has no automatic structure screening, provenance package or
Matplotlib code generation.  We keep the human in charge of values and add the
auditable output around them.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from chartrevive.backends.base import BackendResult
from chartrevive.io.image import load_image
from chartrevive.io.pdf import render_page
from chartrevive.schema import AxisSpec, ChartSpec, DataPoint, Series, SourceInfo


class ManualDataError(ValueError):
    """Raised when a manual-digitisation file cannot be interpreted."""


def _finite(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _series_from_points(
    name: str,
    points: list[tuple[float, float]],
    color: str | None = None,
) -> Series | None:
    cleaned: list[DataPoint] = []
    for x, y in points:
        if math.isfinite(x) and math.isfinite(y):
            cleaned.append(
                DataPoint(
                    x=float(x),
                    y=float(y),
                    confidence=1.0,
                    status="confirmed",
                    note="manual import",
                )
            )
    if not cleaned:
        return None
    cleaned.sort(key=lambda p: p.x)
    return Series(name=name or "series 1", color=color, points=cleaned)


def _normalise_wpd_dataset(dataset: Any, index: int) -> Series | None:
    if not isinstance(dataset, dict):
        return None
    name = str(dataset.get("name") or f"series {index + 1}")
    color = dataset.get("color") or dataset.get("colour")
    raw_points = dataset.get("data") or dataset.get("points") or []
    points: list[tuple[float, float]] = []
    for item in raw_points:
        if isinstance(item, dict):
            x = _finite(item.get("x"))
            y = _finite(item.get("y"))
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            x = _finite(item[0])
            y = _finite(item[1])
        else:
            continue
        if x is not None and y is not None:
            points.append((x, y))
    return _series_from_points(name, points, color)


def load_wpd_json(path: str | Path) -> list[Series]:
    """Read a WebPlotDigitizer JSON export.

    WebPlotDigitizer 4.x writes ``datasetColl[*].data[*] = {x, y}``.  Older
    exports and small hand-written files are accepted as a plain list of
    datasets, or a dict with ``datasets``.  A ChartRevive ``ChartSpec`` JSON is
    also accepted, which makes round-tripping possible.
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "series" in raw and "axes" in raw:
        spec = ChartSpec.model_validate(raw)
        if not spec.series:
            raise ManualDataError("ChartSpec JSON contains no series")
        return spec.series

    if isinstance(raw, list):
        datasets = raw
    elif isinstance(raw, dict):
        datasets = (
            raw.get("datasetColl")
            or raw.get("datasets")
            or raw.get("data")
            or []
        )
        # Some hand-written files store one dataset directly.
        if isinstance(datasets, dict):
            datasets = [datasets]
    else:
        raise ManualDataError("unsupported manual JSON structure")

    if not isinstance(datasets, list):
        raise ManualDataError("dataset list is not an array")
    series = [
        s
        for s in (
            _normalise_wpd_dataset(dataset, i) for i, dataset in enumerate(datasets)
        )
        if s is not None
    ]
    if not series:
        raise ManualDataError("no numeric points found in manual JSON")
    return series


def _split_dataset_columns(columns: Iterable[str]) -> dict[str, dict[str, str]]:
    """Group ``Dataset 1 x``/``Dataset 1 y`` style CSV columns by dataset."""
    groups: dict[str, dict[str, str]] = {}
    for column in columns:
        text = str(column).strip()
        low = text.lower()
        suffix = None
        if low.endswith(" x") or low.endswith("_x"):
            suffix = "x"
        elif low.endswith(" y") or low.endswith("_y"):
            suffix = "y"
        if suffix is None:
            continue
        stem = text[:-2].strip().rstrip("_").strip()
        groups.setdefault(stem or "series 1", {})[suffix] = column
    return groups


def load_wpd_csv(path: str | Path) -> list[Series]:
    """Read a WebPlotDigitizer CSV export.

    Supports the common one-dataset ``x,y`` layout and the multi-dataset
    ``Dataset 1 x, Dataset 1 y, ...`` layout.
    """
    try:
        frame = pd.read_csv(path)
    except Exception as exc:  # pragma: no cover - pandas error text varies
        raise ManualDataError(f"cannot read CSV: {exc}") from exc
    if frame.empty:
        raise ManualDataError("CSV contains no rows")

    by_lower = {str(c).strip().lower(): c for c in frame.columns}
    if "x" in by_lower and "y" in by_lower:
        x_col, y_col = by_lower["x"], by_lower["y"]
        points = [
            (x, y)
            for x, y in zip(frame[x_col].tolist(), frame[y_col].tolist())
            if _finite(x) is not None and _finite(y) is not None
        ]
        series = _series_from_points(Path(path).stem, points)
        if series is None:
            raise ManualDataError("CSV contains no finite x/y pairs")
        return [series]

    groups = _split_dataset_columns(frame.columns)
    series = []
    for index, (name, pair) in enumerate(groups.items()):
        if "x" not in pair or "y" not in pair:
            continue
        points = [
            (x, y)
            for x, y in zip(frame[pair["x"]].tolist(), frame[pair["y"]].tolist())
            if _finite(x) is not None and _finite(y) is not None
        ]
        item = _series_from_points(name or f"series {index + 1}", points)
        if item is not None:
            series.append(item)
    if not series:
        raise ManualDataError(
            "CSV must contain x/y columns or '<dataset> x'/'<dataset> y' pairs"
        )
    return series


def load_manual_series(path: str | Path) -> list[Series]:
    suffix = Path(path).suffix.lower()
    if suffix == ".json":
        return load_wpd_json(path)
    if suffix in {".csv", ".tsv", ".txt"}:
        return load_wpd_csv(path)
    raise ManualDataError("manual data must be .json or .csv")


def spec_from_manual(
    path: str | Path,
    chart_type: str = "line",
    title: str = "",
    source_path: str | Path | None = None,
) -> ChartSpec:
    """Build a fully-confirmed ChartSpec from a manual digitisation file.

    The values are already in data coordinates, so the axis calibration is the
    identity mapping.  We still mark axes as calibrated so audit/export treat the
    result as a complete dataset rather than a failed extraction.
    """
    path = Path(path)
    series = load_manual_series(path)
    if chart_type not in {"line", "scatter", "bar"}:
        chart_type = "line"
    spec = ChartSpec(
        chart_type=chart_type,  # type: ignore[arg-type]
        title=title,
        series=series,
    )
    spec.axes["x"] = AxisSpec(scale="linear", calibrated=True, a=1.0, b=0.0, label="x")
    spec.axes["y"] = AxisSpec(scale="linear", calibrated=True, a=1.0, b=0.0, label="y")
    spec.source = SourceInfo(
        kind="image",
        path=str(source_path or path),
        caption=f"manual digitisation imported from {path.name}",
    )
    spec.structure = {
        "family": "manual",
        "supported": True,
        "confidence": 1.0,
        "backend": "manual",
        "format": path.suffix.lower().lstrip("."),
        "source_file": str(path),
    }
    spec.warnings = [
        "manual backend: values are user-provided digitisation, not auto-extracted"
    ]
    return spec


def _load_source_image(source: str, page: int = 0, dpi: int = 300) -> np.ndarray | None:
    path = Path(source)
    if not path.exists():
        return None
    try:
        if path.suffix.lower() == ".pdf":
            return render_page(path, page=page, dpi=dpi)
        return load_image(path)
    except Exception:
        return None


class ManualBackend:
    """Import a manual digitisation file as a backend result."""

    name = "manual"

    def __init__(
        self,
        data_path: str | Path,
        chart_type: str = "line",
        title: str = "",
    ) -> None:
        self.data_path = Path(data_path)
        self.chart_type = chart_type
        self.title = title

    def extract(self, source: str, options=None) -> BackendResult:
        page = getattr(options, "page", 0)
        dpi = getattr(options, "dpi", 300)
        spec = spec_from_manual(
            self.data_path,
            chart_type=self.chart_type,
            title=self.title,
            source_path=source,
        )
        image = _load_source_image(source, page=page, dpi=dpi)
        return BackendResult(
            spec=spec,
            image=image,
            warnings=list(spec.warnings),
            backend=self.name,
            meta={"manual_file": str(self.data_path)},
        )
