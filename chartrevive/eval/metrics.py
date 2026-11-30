"""Evaluation metrics for extracted chart data."""

from __future__ import annotations

import math

import numpy as np

from chartrevive.calibration import axis_r2
from chartrevive.schema import AxisSpec, ChartSpec, DataPoint, Series


def _xy(series: Series) -> tuple[np.ndarray, np.ndarray]:
    pts = sorted(series.points, key=lambda p: p.x)
    return (
        np.array([p.x for p in pts], dtype=float),
        np.array([p.y for p in pts], dtype=float),
    )


def _finite_pair(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    return y_true[mask], y_pred[mask]


def nrmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true, y_pred = _finite_pair(np.asarray(y_true, float), np.asarray(y_pred, float))
    if y_true.size == 0:
        return float("nan")
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    span = float(np.max(y_true) - np.min(y_true))
    return rmse / (span + 1e-12)


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true, y_pred = _finite_pair(np.asarray(y_true, float), np.asarray(y_pred, float))
    if y_true.size == 0:
        return float("nan")
    denom = np.abs(y_true) + np.abs(y_pred)
    ratio = np.where(denom > 0, 2.0 * np.abs(y_true - y_pred) / denom, 0.0)
    return float(np.mean(ratio))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true, y_pred = _finite_pair(np.asarray(y_true, float), np.asarray(y_pred, float))
    if y_true.size == 0:
        return float("nan")
    return float(np.mean(np.abs(y_true - y_pred)))


def interp_series(target_x: np.ndarray, source_x: np.ndarray, source_y: np.ndarray) -> np.ndarray:
    """Interpolate a predicted curve at target x positions (NaN outside)."""
    if source_x.size < 2:
        return np.full_like(target_x, np.nan, dtype=float)
    order = np.argsort(source_x)
    sx, sy = source_x[order], source_y[order]
    out = np.interp(target_x, sx, sy, left=np.nan, right=np.nan)
    return out


def compare_series(
    truth: Series,
    pred: Series,
    chart_type: str = "line",
) -> dict[str, float]:
    tx, ty = _xy(truth)
    px, py = _xy(pred)
    if chart_type == "line" and px.size >= 2:
        predicted = interp_series(tx, px, py)
    elif chart_type == "scatter" and px.size >= 1:
        idx = np.argmin(np.abs(tx[:, None] - px[None, :]), axis=1)
        predicted = py[idx]
    else:
        n = min(ty.size, py.size)
        tx, ty, predicted = tx[:n], ty[:n], py[:n]
    return {
        "nrmse": nrmse(ty, predicted),
        "smape": smape(ty, predicted),
        "mae": mae(ty, predicted),
        "n_truth": float(ty.size),
        "n_pred": float(py.size),
    }


def _norm_name(name: str) -> str:
    return "".join(ch for ch in name.lower() if ch.isalnum())


def _rgb(color: str | None) -> tuple[int, int, int] | None:
    if not color or not color.startswith("#") or len(color) != 7:
        return None
    try:
        return int(color[1:3], 16), int(color[3:5], 16), int(color[5:7], 16)
    except ValueError:
        return None


def _color_distance(a: str | None, b: str | None) -> float:
    ca, cb = _rgb(a), _rgb(b)
    if ca is None or cb is None:
        return float("inf")
    return float(np.linalg.norm(np.array(ca, dtype=float) - np.array(cb, dtype=float)))


def match_series(truth_series: list[Series], pred_series: list[Series]) -> list[tuple[Series, Series]]:
    """Match by colour first (names are often arbitrary), then name, then order."""
    pairs: list[tuple[Series, Series]] = []
    used: set[int] = set()

    # 1) colour match: the most reliable signal when the legend was not parsed
    for truth in truth_series:
        candidates = [
            (i, _color_distance(truth.color, pred.color))
            for i, pred in enumerate(pred_series)
            if i not in used
        ]
        candidates = [c for c in candidates if c[1] < 80]
        if not candidates:
            continue
        i, _ = min(candidates, key=lambda c: c[1])
        pairs.append((truth, pred_series[i]))
        used.add(i)

    # 2) name match for the rest
    unmatched_truth = [t for t in truth_series if all(t is not t2 for t2, _ in pairs)]
    for truth in unmatched_truth:
        key = _norm_name(truth.name)
        for i, pred in enumerate(pred_series):
            if i in used:
                continue
            if _norm_name(pred.name) == key:
                pairs.append((truth, pred))
                used.add(i)
                break

    # 3) order match for anything left
    remaining_truth = [t for t in truth_series if all(t is not t2 for t2, _ in pairs)]
    remaining_pred = [p for i, p in enumerate(pred_series) if i not in used]
    for truth, pred in zip(remaining_truth, remaining_pred):
        pairs.append((truth, pred))
    return pairs


def evaluate_truth(truth: dict, spec: ChartSpec) -> dict[str, float]:
    """Evaluate an extracted ChartSpec against a synthetic truth record."""
    truth_series = []
    for item in truth.get("series", []):
        truth_series.append(
            Series(
                name=item["name"],
                color=item.get("color"),
                points=[
                    DataPoint(x=float(p["x"]), y=float(p["y"]))
                    for p in item["points"]
                ],
            )
        )
    pairs = match_series(truth_series, spec.series)
    chart_type = truth.get("chart_type", spec.chart_type)
    records = [compare_series(t, p, chart_type=chart_type) for t, p in pairs]
    if not records:
        return {"nrmse": float("nan"), "smape": float("nan"), "mae": float("nan")}
    return {
        "nrmse": float(np.nanmean([r["nrmse"] for r in records])),
        "smape": float(np.nanmean([r["smape"] for r in records])),
        "mae": float(np.nanmean([r["mae"] for r in records])),
        "series_matched": float(len(pairs)),
        "series_truth": float(len(truth_series)),
        "series_pred": float(len(spec.series)),
        "x_r2": float(axis_r2(spec.axes["x"]) or float("nan")),
        "y_r2": float(axis_r2(spec.axes["y"]) or float("nan")),
    }


def summarize(records: list[dict[str, float]]) -> dict[str, float]:
    if not records:
        return {}
    out = {}
    for key in records[0]:
        vals = []
        for record in records:
            value = record.get(key)
            if isinstance(value, (int, float)) and math.isfinite(float(value)):
                vals.append(float(value))
        if vals:
            out[key] = float(np.mean(vals))
    return out
