"""Execute generated figure code in a subprocess."""

from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass
class CodeResult:
    ok: bool
    returncode: int
    stdout: str = ""
    stderr: str = ""
    preview: Path | None = None


def run_figure_code(
    workdir: str | Path,
    filename: str = "figure.py",
    timeout: int = 60,
) -> CodeResult:
    workdir = Path(workdir).resolve()
    figure = (workdir / filename).resolve()
    if not figure.exists():
        return CodeResult(False, -1, stderr=f"{filename} not found")

    try:
        proc = subprocess.run(
            [sys.executable, str(figure)],
            cwd=str(workdir),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        return CodeResult(
            False,
            -1,
            stdout=str(exc.stdout or ""),
            stderr=f"timeout after {timeout}s",
        )

    preview = workdir / "preview.png"
    return CodeResult(
        ok=proc.returncode == 0 and preview.exists(),
        returncode=proc.returncode,
        stdout=proc.stdout,
        stderr=proc.stderr,
        preview=preview if preview.exists() else None,
    )
