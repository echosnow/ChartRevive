from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pymupdf

from chartrevive.cli import main


def _image(path: Path) -> Path:
    canvas = np.full((120, 160, 3), 255, dtype=np.uint8)
    cv2.line(canvas, (20, 100), (140, 100), (0, 0, 0), 1)
    cv2.line(canvas, (20, 20), (20, 100), (0, 0, 0), 1)
    ok, encoded = cv2.imencode(".png", canvas)
    assert ok
    path.write_bytes(encoded.tobytes())
    return path


def _manual(path: Path) -> Path:
    path.write_text(
        json.dumps(
            {
                "datasetColl": [
                    {
                        "name": "A",
                        "data": [{"x": 0, "y": 1}, {"x": 1, "y": 2}],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    return path


def test_cli_manual_import_writes_audit(tmp_path: Path) -> None:
    image = _image(tmp_path / "fig.png")
    manual = _manual(tmp_path / "manual.json")
    out = tmp_path / "pkg"
    code = main(
        [
            "extract",
            str(image),
            "--out",
            str(out),
            "--manual-data",
            str(manual),
            "--chart-type",
            "line",
            "--no-render",
        ]
    )
    assert code == 0
    audit = json.loads((out / "audit.json").read_text(encoding="utf-8"))
    assert audit["route"] == "auto"
    spec = json.loads((out / "data.json").read_text(encoding="utf-8"))
    assert spec["structure"]["backend"] == "manual"
    assert len(spec["series"]) == 1


def test_cli_audit_rejects_heatmap(tmp_path: Path) -> None:
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(
        json.dumps(
            {
                "chart_type": "line",
                "series": [],
                "structure": {"family": "heatmap", "supported": False},
            }
        ),
        encoding="utf-8",
    )
    assert main(["audit", str(spec_path)]) == 1


def test_cli_pdf_figures_suggests_and_saves(tmp_path: Path) -> None:
    image = _image(tmp_path / "fig.png")
    pdf = tmp_path / "paper.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=600, height=800)
    page.insert_image(pymupdf.Rect(40, 80, 560, 500), filename=str(image))
    page.insert_text((40, 540), "Figure 1: demo chart", fontsize=14)
    doc.save(pdf)
    doc.close()

    out = tmp_path / "crops"
    assert main(["pdf-figures", str(pdf), "--out", str(out)]) == 0
    assert list(out.glob("figure_*.png"))
