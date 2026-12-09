"""Execute a Matplotlib chart script and record the data it plots.

This is a *ground-truth* helper for real-figure evaluation: ChartMimic ships
(figure, code) pairs, so the arrays passed to ``plot``/``scatter``/``bar`` are
the values the original authors used.  We execute the code, monkey-patch the
three common artists, and dump the captured arrays as JSON.

Usage:
    python tools/record_chart_code.py path/to/code.py
"""

from __future__ import annotations

import json
import os
import sys
import traceback

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

RECORDS: list[dict] = []


def _to_list(value):
    arr = np.asarray(value)
    if arr.ndim == 0:
        return [float(arr)]
    if arr.ndim == 1:
        return [float(v) for v in arr]
    # 2-D: one record per column (Matplotlib's multi-line convention)
    return [[float(v) for v in col] for col in arr.T]


def _is_numeric_like(value) -> bool:
    try:
        np.asarray(value, dtype=float)
        return True
    except (TypeError, ValueError):
        return False


def _prepare_x(x):
    """Return numeric x positions plus original labels for categorical axes."""
    if _is_numeric_like(x):
        return _to_list(x), None
    labels = [str(v) for v in x]
    return list(range(len(labels))), labels


def _capture(kind: str, ax: Axes, args, kwargs, artist) -> None:
    try:
        if kind == "plot":
            if len(args) == 0:
                x = kwargs.get("x")
                y = kwargs.get("y")
            elif len(args) == 1:
                y = args[0]
                x = np.arange(len(np.asarray(y)))
            else:
                x, y = args[0], args[1]
            xs, x_labels = _prepare_x(x)
            ys = _to_list(y)
            if ys and isinstance(ys[0], list):
                for col in ys:
                    RECORDS.append(
                        _record(kind, ax, xs[: len(col)], col, kwargs, artist, x_labels)
                    )
            else:
                RECORDS.append(_record(kind, ax, xs, ys, kwargs, artist, x_labels))
        elif kind == "scatter":
            x, y = args[0], args[1]
            xs, x_labels = _prepare_x(x)
            RECORDS.append(
                _record(kind, ax, xs, _to_list(y), kwargs, artist, x_labels)
            )
        elif kind == "bar":
            x = args[0] if args else kwargs.get("x")
            height = args[1] if len(args) > 1 else kwargs.get("height")
            xs, x_labels = _prepare_x(x)
            RECORDS.append(
                _record(kind, ax, xs, _to_list(height), kwargs, artist, x_labels)
            )
    except Exception:
        pass


def _record(kind, ax, x, y, kwargs, artist, x_labels=None) -> dict:
    color = kwargs.get("color")
    if color is None and hasattr(artist, "get_color"):
        try:
            color = artist.get_color()
        except Exception:
            color = None
    if isinstance(color, (list, tuple, np.ndarray)):
        color = None
    label = kwargs.get("label")
    return {
        "kind": kind,
        "ax": id(ax),
        "x": x,
        "y": y,
        "color": color,
        "label": label,
        "marker": kwargs.get("marker"),
        "x_labels": x_labels,
    }


_orig_plot = Axes.plot
_orig_scatter = Axes.scatter
_orig_bar = Axes.bar


def _plot(self, *args, **kwargs):
    ret = _orig_plot(self, *args, **kwargs)
    _capture("plot", self, args, kwargs, ret[0] if ret else None)
    return ret


def _scatter(self, *args, **kwargs):
    ret = _orig_scatter(self, *args, **kwargs)
    _capture("scatter", self, args, kwargs, ret)
    return ret


def _bar(self, *args, **kwargs):
    ret = _orig_bar(self, *args, **kwargs)
    _capture("bar", self, args, kwargs, ret[0] if ret else None)
    return ret


Axes.plot = _plot
Axes.scatter = _scatter
Axes.bar = _bar


def main() -> int:
    path = sys.argv[1]
    code = open(path, encoding="utf-8").read()
    error = None
    try:
        exec(compile(code, path, "exec"), {"__name__": "__main__", "__file__": path})
    except Exception:
        error = traceback.format_exc(limit=3)

    fig = plt.gcf()
    axes = list(fig.axes)
    ax_ids = {id(ax) for ax in axes}
    series = [r for r in RECORDS if r["ax"] in ax_ids]

    out = {
        "code": path,
        "error": error,
        "axes_count": len(axes),
        "xscale": axes[0].get_xscale() if len(axes) == 1 else None,
        "yscale": axes[0].get_yscale() if len(axes) == 1 else None,
        "xlabel": axes[0].get_xlabel() if len(axes) == 1 else None,
        "ylabel": axes[0].get_ylabel() if len(axes) == 1 else None,
        "series": series,
    }
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
