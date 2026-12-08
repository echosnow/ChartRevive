"""Real-figure evaluation harness.

Drop legal-to-use paper figures into ``data/real`` and optionally a matching
``<id>.json`` truth file; this script runs the normal pipeline and writes
overlays, specs and a report.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from chartrevive.eval.metrics import evaluate_truth, summarize
from chartrevive.io.image import save_image
from chartrevive.pipeline import PipelineOptions, overlay_result, run_pipeline

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def evaluate_real(
    data_dir: str | Path,
    out_dir: str | Path,
    report_dir: str | Path | None = None,
) -> dict:
    data_dir = Path(data_dir)
    out_dir = Path(out_dir)
    # 逐图产物（overlay/spec）与汇总报告分开存放；不传时保持旧行为。
    report_dir = Path(report_dir) if report_dir is not None else out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(
        p for p in data_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES
    )
    rows: list[dict] = []
    for image_path in images:
        truth_path = data_dir / f"{image_path.stem}.json"
        truth = (
            json.loads(truth_path.read_text(encoding="utf-8"))
            if truth_path.exists()
            else None
        )
        chart_type = (truth or {}).get("chart_type", "line")
        options = PipelineOptions(
            chart_type=chart_type,
            x_scale=(truth or {}).get("x_scale", "auto"),
            y_scale=(truth or {}).get("y_scale", "auto"),
            x_ticks=[tuple(t) for t in (truth or {}).get("x_ticks", [])],
            y_ticks=[tuple(t) for t in (truth or {}).get("y_ticks", [])],
            extract_labels=False,
        )
        result = run_pipeline(image_path, options)

        figure_dir = out_dir / image_path.stem
        figure_dir.mkdir(parents=True, exist_ok=True)
        save_image(figure_dir / "overlay.png", overlay_result(result))
        result.spec.to_json(figure_dir / "spec.json")

        row = {
            "id": image_path.stem,
            "chart_type": chart_type,
            "series_pred": len(result.spec.series),
            "points_pred": sum(len(s.points) for s in result.spec.series),
            "warnings": " | ".join(result.warnings),
        }
        if truth and truth.get("series"):
            row.update(evaluate_truth(truth, result.spec))
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(report_dir / "real_report.csv", index=False, encoding="utf-8")
    summary = summarize(rows)
    summary["n_figures"] = float(len(rows))
    (report_dir / "real_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {
        "summary": summary,
        "report": str(report_dir / "real_report.csv"),
        "n_figures": len(rows),
    }
