"""Axis calibration: tick parsing, robust pixel->value fitting, scale hints."""

from __future__ import annotations

import math
import re
from typing import Iterable, Sequence

import numpy as np

from .schema import AxisSpec

_SUPERSCRIPT = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")
_MINUS = str.maketrans({"−": "-", "–": "-", "—": "-", "－": "-"})
_MULT = str.maketrans({"×": "*", "·": "*", "⋅": "*", "✕": "*"})


def parse_number(text: str | None) -> float | None:
    """Parse a tick label into a float.

    Handles ``1,000``, ``10^3``, ``10³``, ``1.2×10^3``, ``1.2e3``, ``-0.5``,
    ``50%`` and common unicode minus/multiplication signs.  Returns ``None``
    for labels such as ``(a)`` or ``Figure 3``.
    """
    if text is None:
        return None
    s = str(text).strip().replace("\n", " ")
    if not s:
        return None
    s = s.translate(_MINUS).translate(_MULT)
    s = re.sub(r"\s+", " ", s)

    # Reject prose such as "Figure 3"; scientific notation is still allowed.
    if re.search(r"[A-Za-z]", s) and not re.search(r"[eE][-+]?\d", s):
        return None

    # 1.2*10^3 and 1.2x10^3
    m = re.search(r"([-+]?\d*\.?\d+)\s*\*\s*10\s*\^?\s*([-+]?\d+)", s)
    if m:
        return _finite(float(m.group(1)) * (10.0 ** int(m.group(2))))
    # 10^3 / 10³
    m = re.search(r"(?<!\d)10\s*\^\s*([-+]?\d+)", s)
    if m:
        return _finite(10.0 ** int(m.group(1)))
    m = re.search(r"(?<!\d)10([⁰¹²³⁴⁵⁶⁷⁸⁹]+)", s)
    if m:
        return _finite(10.0 ** int(m.group(1).translate(_SUPERSCRIPT)))

    # OCR frequently drops the caret on log-axis labels: "10-2", "10+1".
    m = re.fullmatch(r"10\s*([-+])\s*(\d+)", s)
    if m:
        return _finite(10.0 ** int(m.group(1) + m.group(2)))
    # Superscript zero is often read as an apostrophe: "10'".
    if re.fullmatch(r"10\s*['’′]", s):
        return 1.0

    # Percent: value is kept as the printed number (axis label carries the unit)
    s = s.replace("%", "")

    # Thousands separators / decimal comma
    if "," in s and "." in s:
        s = s.replace(",", "")
    elif "," in s:
        if re.fullmatch(r"[-+]?\d{1,3}(,\d{3})+", s.strip()):
            s = s.replace(",", "")
        else:
            s = s.replace(",", ".")

    # Spaces inside numbers: 1 000 -> 1000
    s = re.sub(r"(?<=\d)\s+(?=\d)", "", s)

    m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", s)
    if not m:
        return None
    token = m.group(0)
    if token in {"+", "-", ".", "+.", "-."}:
        return None
    return _finite(float(token))


def parse_log_label(text: str | None) -> float | None:
    """Parse a log-axis tick label, tolerating common OCR damage.

    Examples: ``10^-2``, ``10-2`` (dropped caret), ``10¹``, ``10'``
    (superscript zero read as an apostrophe) and ``100`` (OCR of ``10⁰``).
    Only call this when the axis is already known to be logarithmic; ``100``
    is a perfectly valid linear label too.
    """
    if text is None:
        return None
    s = str(text).strip().replace(" ", "").translate(_MINUS).translate(_MULT)
    s = s.replace("×", "x").replace("X", "x").replace("*", "x")
    if not s:
        return None
    if re.fullmatch(r"10['’′]", s):
        return 1.0
    m = re.fullmatch(r"10\s*\^\s*([-+]?\d+)", s)
    if m:
        return _finite(10.0 ** int(m.group(1)))
    m = re.fullmatch(r"10([-+]\d+)", s)
    if m:
        return _finite(10.0 ** int(m.group(1)))
    m = re.fullmatch(r"10([⁰¹²³⁴⁵⁶⁷⁸⁹]+)", s)
    if m:
        return _finite(10.0 ** int(m.group(1).translate(_SUPERSCRIPT)))
    # "100" is OCR of "10⁰": 10 followed by a single exponent digit.
    m = re.fullmatch(r"10([-+]?\d)", s)
    if m:
        return _finite(10.0 ** int(m.group(1)))
    return None


def _finite(value: float) -> float | None:
    return float(value) if math.isfinite(value) else None


def _robust_linear_fit(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Return (a, b, rmse) for y = a*x + b, resistant to OCR outliers."""
    n = len(x)
    if n == 0:
        return 0.0, 0.0, float("inf")
    if n == 1:
        return 0.0, float(y[0]), 0.0
    if n == 2:
        if x[0] == x[1]:
            return 0.0, float(np.mean(y)), 0.0
        a = (y[1] - y[0]) / (x[1] - x[0])
        b = y[0] - a * x[0]
        return float(a), float(b), 0.0

    best_score = -1
    best_a = best_b = 0.0
    y_range = float(np.max(y) - np.min(y))
    tol = max(1e-6, 0.02 * y_range)
    for i in range(n):
        for j in range(i + 1, n):
            if x[i] == x[j]:
                continue
            a = (y[j] - y[i]) / (x[j] - x[i])
            b = y[i] - a * x[i]
            inliers = np.abs(y - (a * x + b)) <= tol
            score = int(inliers.sum())
            if score > best_score:
                best_score = score
                best_a, best_b = float(a), float(b)

    if best_score >= 2:
        a, b = best_a, best_b
        inliers = np.abs(y - (a * x + b)) <= max(tol, 3 * tol)
        if inliers.sum() >= 2:
            a, b = np.polyfit(x[inliers], y[inliers], 1)
    else:
        a, b = np.polyfit(x, y, 1)

    residuals = y - (a * x + b)
    rmse = float(np.sqrt(np.mean(residuals**2)))
    return float(a), float(b), rmse


def fit_axis(
    ticks: Sequence[tuple[float, float]],
    scale: str = "linear",
) -> AxisSpec:
    """Fit an axis from ``(pixel, value)`` pairs."""
    clean: list[tuple[float, float]] = []
    for pixel, value in ticks:
        try:
            p, v = float(pixel), float(value)
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(p) and math.isfinite(v)):
            continue
        if scale == "log" and v <= 0:
            continue
        clean.append((p, v))

    spec = AxisSpec(scale="log" if scale == "log" else "linear", ticks=clean)
    if len(clean) < 2:
        return spec

    x = np.array([p for p, _ in clean], dtype=float)
    y = np.array([v for _, v in clean], dtype=float)
    y_fit = np.log10(y) if scale == "log" else y
    a, b, rmse = _robust_linear_fit(x, y_fit)

    spec.a = a
    spec.b = b
    spec.fit_residual = rmse
    spec.calibrated = True
    spec.pixel_min = float(np.min(x))
    spec.pixel_max = float(np.max(x))
    return spec


def calibrate_two_points(
    p1: tuple[float, float],
    p2: tuple[float, float],
    scale: str = "linear",
) -> AxisSpec:
    """Manual calibration from two (pixel, value) pairs."""
    return fit_axis([p1, p2], scale=scale)


def suggest_scale(ticks: Sequence[tuple[float, float]]) -> str:
    """Suggest linear vs log from tick spacing regularity."""
    values = sorted(v for _, v in ticks if v > 0)
    if len(values) < 3:
        return "linear"
    diffs = np.diff(values)
    log_diffs = np.diff(np.log10(values))

    def cv(arr: np.ndarray) -> float:
        mean = float(np.mean(np.abs(arr)))
        return float(np.std(arr) / (mean + 1e-12))

    linear_cv = cv(diffs)
    log_cv = cv(log_diffs)
    # Only claim log when the log-spacing is clearly more regular.
    if log_cv < 0.5 * linear_cv and values[-1] / values[0] > 20:
        return "log"
    return "linear"


def axis_r2(axis: AxisSpec) -> float | None:
    if len(axis.ticks) < 3 or not axis.calibrated:
        return None
    pixels = np.array([p for p, _ in axis.ticks], dtype=float)
    values = np.array([v for _, v in axis.ticks], dtype=float)
    fitted = np.array([axis.pixel_to_value(p) for p in pixels])
    ss_res = float(np.sum((values - fitted) ** 2))
    ss_tot = float(np.sum((values - np.mean(values)) ** 2))
    if ss_tot <= 0:
        return None
    return 1.0 - ss_res / ss_tot


def ticks_to_pixels(ticks: Iterable[tuple[float, float]]) -> list[float]:
    return [float(p) for p, _ in ticks]
