from pathlib import Path

import pymupdf

from chartrevive.eval.synth import SynthConfig, generate_one
from chartrevive.pipeline import PipelineOptions, run_pipeline


def test_pdf_pipeline(tmp_path: Path):
    truth = generate_one(
        tmp_path,
        SynthConfig(chart_type="line", n_series=1, n_points=10, seed=5),
    )
    pdf_path = tmp_path / "chart.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=800, height=600)
    page.insert_image(page.rect, filename=str(tmp_path / truth["image"]))
    doc.save(pdf_path)
    doc.close()

    result = run_pipeline(
        pdf_path,
        PipelineOptions(
            chart_type="line",
            page=0,
            dpi=150,
            x_scale="linear",
            y_scale="linear",
            # Positions are deterministic for the 800x600 page rendered at 150 dpi.
            # Auto OCR is best-effort on scaled PDFs; manual ticks are the
            # documented fallback for PDF figures.
            x_ticks=[(473, 2), (739, 4), (1009, 6), (1275, 8), (1543, 10)],
            y_ticks=[
                (125, 3.0),
                (288, 2.5),
                (449, 2.0),
                (610, 1.5),
                (772, 1.0),
                (933, 0.5),
            ],
        ),
    )
    assert result.spec.source.kind == "pdf"
    assert result.spec.axes["x"].calibrated
    assert result.spec.axes["y"].calibrated
    assert len(result.spec.series) == 1
    assert len(result.spec.series[0].points) >= 10
