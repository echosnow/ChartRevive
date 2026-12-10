"""Extraction backends: automatic CV/OCR and human digitisation import."""

from chartrevive.backends.auto import AutoBackend
from chartrevive.backends.base import BackendResult, ExtractionBackend
from chartrevive.backends.manual import (
    ManualBackend,
    ManualDataError,
    load_manual_series,
    load_wpd_csv,
    load_wpd_json,
    spec_from_manual,
)

__all__ = [
    "AutoBackend",
    "BackendResult",
    "ExtractionBackend",
    "ManualBackend",
    "ManualDataError",
    "load_manual_series",
    "load_wpd_csv",
    "load_wpd_json",
    "spec_from_manual",
]
