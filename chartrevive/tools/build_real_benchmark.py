"""Build a 100-figure real-chart benchmark from ChartMimic code/image pairs.

The 16-figure pilot is useful for iteration, but a paper-grade claim needs a
larger, fixed evaluation set.  This script records author-side arrays from the
Matplotlib source of 100 figures that are *not* in the pilot and writes the
same truth schema consumed by ``chartrevive.eval.real_eval``.

Usage:
    python tools/build_real_benchmark.py --src data/real/chartmimic/direct_600 \
        --out data/real/chartmimic/bench100 --limit 100
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

PILOT = {
    "line_10", "line_19", "line_29", "line_28", "line_16", "line_24",
    "scatter_18", "scatter_14", "scatter_4", "scatter_6", "scatter_17",
    "bar_77", "bar_8", "bar_46", "bar_11", "bar_10", "bar_69",
}


def record(code_path: Path) -> dict | None:
    try:
        proc = subprocess.run(
            [sys.executable, "tools/record_chart_code.py", str(code_path)],
            capture_output=True,
            text=True,
            timeout=45,
            encoding="utf-8",
            errors="replace",
        )
    except subprocess.TimeoutExpired:
        return None
    if proc.returncode != 0:
        return None
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    if not lines:
        return None
    try:
        return json.loads(lines[-1])
    except json.JSONDecodeError:
        return None


def truth_from(data: dict) -> list[dict] | None:
    series: list[dict] = []
    for index, item in enumerate(data.get("series") or []):
        xs = item.get("x") or []
        ys = item.get("y") or []
        if not xs or len(xs) != len(ys):
            continue
        points = [
            {"x": float(x), "y": float(y)}
            for x, y in zip(xs, ys)
            if x is not None and y is not None
        ]
        if not points:
            continue
        color = item.get("color")
        if not (isinstance(color, str) and color.startswith("#") and len(color) == 7):
            color = None
        series.append(
            {
                "name": item.get("label") or f"series {index + 1}",
                "color": color,
                "points": points,
            }
        )
    return series or None


def choose(src: Path, limit: int) -> list[tuple[str, Path, Path]]:
    candidates: list[tuple[str, Path, Path]] = []
    for code_path in sorted(src.glob("*.py")):
        name = code_path.stem
        if name in PILOT:
            continue
        image_path = src / f"{name}.png"
        if image_path.exists() and name.split("_", 1)[0] in {"line", "scatter", "bar"}:
            candidates.append((name, code_path, image_path))
    # Round-robin across chart types so the benchmark is not dominated by one.
    buckets: dict[str, list[tuple[str, Path, Path]]] = {"line": [], "scatter": [], "bar": []}
    for item in candidates:
        buckets[item[0].split("_", 1)[0]].append(item)
    picked: list[tuple[str, Path, Path]] = []
    while len(picked) < limit and any(buckets.values()):
        for kind in ("line", "scatter", "bar"):
            if buckets[kind] and len(picked) < limit:
                picked.append(buckets[kind].pop(0))
    return picked


def build(src: Path, out: Path, limit: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for name, code_path, image_path in choose(src, limit):
        data = record(code_path)
        if data is None:
            rows.append({"name": name, "status": "recorder_failed"})
            continue
        series = truth_from(data)
        if not series:
            rows.append({"name": name, "status": "no_series"})
            continue
        total_points = sum(len(item["points"]) for item in series)
        if total_points > 500:
            rows.append(
                {"name": name, "status": "too_many_points", "points": total_points}
            )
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
                "status": "ok",
                "chart_type": truth["chart_type"],
                "series": len(series),
                "points": total_points,
            }
        )
        print(f"ok {name}: {len(series)} series, {total_points} points", flush=True)
    (out / "manifest.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    ok = sum(1 for row in rows if row["status"] == "ok")
    print(f"\n{ok} usable / {len(rows)} attempted -> {out}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/real/chartmimic/direct_600")
    ap.add_argument("--out", default="data/real/chartmimic/bench100")
    ap.add_argument("--limit", type=int, default=100)
    args = ap.parse_args()
    build(Path(args.src), Path(args.out), args.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
