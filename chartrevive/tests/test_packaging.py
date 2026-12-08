"""Packaging contract: pyproject.toml must stay in sync with requirements.txt.

These tests are cheap and catch the classic drift where a dependency is added to
one file only, or a resource directory stops being shipped with the package.
"""

from __future__ import annotations

import importlib
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _pyproject() -> dict:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def _requirements() -> list[str]:
    lines = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip() and not line.strip().startswith("#")]


def test_runtime_dependencies_exist_in_requirements() -> None:
    deps = _pyproject()["project"]["dependencies"]
    have = set(_requirements())
    missing = [d for d in deps if d not in have]
    assert not missing, f"pyproject 声明了但 requirements.txt 缺失: {missing}"


def test_dev_dependency_stays_out_of_runtime() -> None:
    deps = " ".join(_pyproject()["project"]["dependencies"])
    assert "pytest" not in deps, "pytest 应放在 optional-dependencies.dev，不能进运行时依赖"


def test_console_script_target_is_importable() -> None:
    cfg = _pyproject()
    target = cfg["project"]["scripts"]["chartrevive"]
    module_path, func_name = target.split(":")
    module = importlib.import_module(module_path)
    assert callable(getattr(module, func_name))


def test_resource_dirs_are_shipped_as_package_data() -> None:
    data = _pyproject()["tool"]["setuptools"]["package-data"]
    assert "templates/*.j2" in data["chartrevive.codegen"], "代码模板未随包分发"
    assert "styles/*.yaml" in data["chartrevive"], "风格预设未随包分发"


def test_style_dir_resolves_inside_package() -> None:
    from chartrevive.codegen.generator import STYLE_DIR, list_styles

    assert STYLE_DIR.is_dir(), f"风格目录不存在: {STYLE_DIR}"
    assert "default" in list_styles()
