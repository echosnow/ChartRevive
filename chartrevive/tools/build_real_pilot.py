"""Build a small real-paper pilot from ChartMimic (figure, code) pairs.

ChartMimic ships the exact Matplotlib code for every figure, so executing that
code gives us *author-side* ground truth.  We record the arrays passed to
plot/scatter/bar and write one truth JSON per figure in the format expected by
``chartrevive.eval.real_eval``.

Usage:
    python tools/build_real_pilot.py --src data/real/chartmimic/direct_600 \
        --out data/real/chartmimic/pilot
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

SELECTED = [
    # line: multi-series, log-x, gridlines, no markers, etc.
    "line_10", "line_19", "line_29", "line_28", "line_16", "line_24",
    # scatter: single/multi series, categorical x, dense points
    "scatter_18", "scatter_14", "scatter_4", "scatter_6", "scatter_17",
    # bar: categorical x, horizontal-ish values, many bars
    "bar_77", "bar_8", "bar_46", "bar_11", "bar_10", "bar_69",
]


def record(code_path: Path) -> dict | None:
    proc = subprocess.run(
        [sys.executable, "tools/record_chart_code.py", str(code_path)],
        capture_output=True,
        text=True,
        timeout=30,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        return None
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    if not lines:
        return None
    try:
        return json.loads(lines[-1])
    except json.JSONDecodeError:
        return None


def build(src: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in SELECTED:
        code_path = src / f"{name}.py"
        image_path = src / f"{name}.png"
        if not code_path.exists() or not image_path.exists():
            print(f"skip {name}: missing source/image")
            continue
        data = record(code_path)
        if data is None:
            print(f"skip {name}: recorder failed")
            continue
        series = []
        for i, item in enumerate(data.get("series") or []):
            xs, ys = item.get("x") or [], item.get("y") or []
            if not xs or len(xs) != len(ys):
                continue
            points = [
                {"x": float(x), "y": float(y)}
                for x, y in zip(xs, ys)
                if x is not None and y is not None
            ]
            if len(points) < 1:
                continue
            color = item.get("color")
            if not (isinstance(color, str) and color.startswith("#") and len(color) == 7):
                color = None
            series.append(
                {
                    "name": item.get("label") or f"series {i + 1}",
                    "color": color,
                    "points": points,
                }
            )
        if not series:
            print(f"skip {name}: no recorded series")
            continue
        if sum(len(s["points"]) for s in series) > 150:
            print(f"skip {name}: too many points")
            continue

        shutil.copyfile(image_path, out / f"{name}.png")
        truth = {
            "chart_type": name.split("_", 1)[0],
            "x_scale": "auto",
            "y_scale": "auto",
            "series": series,
            "source": {
                "code": f"{name}.py",
                "actual_x_scale": data.get("xscale"),
                "actual_y_scale": data.get("yscale"),
                "xlabel": data.get("xlabel"),
                "ylabel": data.get("ylabel"),
                "x_labels": (data.get("series") or [{}])[0].get("x_labels"),
            },
        }
        (out / f"{name}.json").write_text(
            json.dumps(truth, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        rows.append(
            {
                "name": name,
                "chart_type": truth["chart_type"],
                "series": len(series),
                "points": sum(len(s["points"]) for s in series),
                "xscale": data.get("xscale"),
                "yscale": data.get("yscale"),
            }
        )
        print(f"ok {name}: {len(series)} series, {sum(len(s['points']) for s in series)} points")

    (out / "manifest.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n{len(rows)} figures -> {out}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/real/chartmimic/direct_600")
    ap.add_argument("--out", default="data/real/chartmimic/pilot")
    args = ap.parse_args()
    build(Path(args.src), Path(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
