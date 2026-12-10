"""Automatic CV/OCR backend, adapted from the existing pipeline."""

from __future__ import annotations

from chartrevive.backends.base import BackendResult


class AutoBackend:
    """Run the classical CV/OCR pipeline.

    The import is lazy so that a manual-only workflow does not pay the OCR
    initialisation cost and so the backend package stays independent of the
    pipeline internals.
    """

    name = "auto"

    def extract(self, source: str, options=None) -> BackendResult:
        from chartrevive.pipeline import PipelineOptions, run_pipeline

        result = run_pipeline(source, options or PipelineOptions())
        return BackendResult(
            spec=result.spec,
            image=result.image,
            warnings=list(result.warnings),
            backend=self.name,
            meta={
                "area": None
                if result.area is None
                else {
                    "left": result.area.left,
                    "top": result.area.top,
                    "right": result.area.right,
                    "bottom": result.area.bottom,
                }
            },
        )
