"""Common extraction-backend contract.

ChartRevive deliberately does **not** try to be the best chart parser.  It is a
reliability layer: an automatic backend, a human-digitisation backend (e.g. a
WebPlotDigitizer export), and a router that decides which one is acceptable.

Every backend returns the same :class:`BackendResult`, so the CLI, UI, audit and
export code do not need to know where the numbers came from.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from chartrevive.schema import ChartSpec


@dataclass
class BackendResult:
    """Uniform result returned by every extraction backend."""

    spec: ChartSpec
    image: np.ndarray | None = None
    warnings: list[str] = field(default_factory=list)
    backend: str = "unknown"
    meta: dict[str, Any] = field(default_factory=dict)


class ExtractionBackend(Protocol):
    """Minimal interface shared by automatic and manual backends."""

    name: str

    def extract(self, source: str, options: Any | None = None) -> BackendResult:
        ...
