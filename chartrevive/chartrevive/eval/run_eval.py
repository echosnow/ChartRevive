"""Batch evaluation on the synthetic benchmark."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from chartrevive.eval.metrics import evaluate_truth, summarize
from chartrevive.eval.synth import generate_batch
from chartrevive.pipeline import PipelineOptions, run_pipeline


def evaluate_batch(
    n: int = 30,
    out_dir: str | Path = "data/generated/synthetic_eval",
    use_ocr: bool = True,
    seed: int = 0,
    report_dir: str | Path | None = None,
) -> dict:
    out_dir = Path(out_dir)
    # 数据集（大，可重生成）与评测报告（小，作为结论证据）分开存放；
    # 不传 report_dir 时保持旧行为，报告与数据集同目录。
    report_dir = Path(report_dir) if report_dir is not None else out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    records = generate_batch(out_dir, n=n, seed=seed)
    rows: list[dict] = []
    for truth in records:
        image_path = out_dir / truth["image"]
        options = PipelineOptions(
            chart_type=truth["chart_type"],
            x_scale=truth["x_scale"],
            y_scale=truth["y_scale"],
            use_ocr=use_ocr,
            extract_labels=False,
        )
        result = run_pipeline(image_path, options)
        metrics = evaluate_truth(truth, result.spec)
        row = {
            "id": truth["id"],
            "chart_type": truth["chart_type"],
            "style": truth.get("style", ""),
            "y_scale": truth.get("y_scale", ""),
            "series_pred": len(result.spec.series),
            "points_pred": sum(len(s.points) for s in result.spec.series),
            "warnings": " | ".join(result.warnings),
            **metrics,
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(report_dir / "eval_report.csv", index=False, encoding="utf-8")
    summary = summarize(rows)
    summary["n_charts"] = float(len(rows))
    summary["success_rate"] = float(
        (df["nrmse"].fillna(9) < 0.05).mean() if "nrmse" in df else 0.0
    )
    (report_dir / "eval_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {"summary": summary, "report": str(report_dir / "eval_report.csv")}
