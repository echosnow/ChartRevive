"""Render a Matplotlib script from a ChartSpec + style preset."""

from __future__ import annotations

from pathlib import Path

import yaml
from jinja2 import Environment, FileSystemLoader

from chartrevive.schema import ChartSpec

# 风格与模板都随包分发（见 pyproject.toml 的 package-data），
# 这样 pip 安装后依然能找到资源，而不是依赖仓库根目录的 config/。
STYLE_DIR = Path(__file__).resolve().parents[1] / "styles"
TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"

DEFAULT_PALETTE = [
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#CC79A7",
    "#F0E442",
    "#56B4E9",
]


def list_styles() -> list[str]:
    if not STYLE_DIR.exists():
        return ["default"]
    return sorted(p.stem for p in STYLE_DIR.glob("*.yaml"))


def load_style(name: str = "default") -> dict:
    path = STYLE_DIR / f"{name}.yaml"
    if not path.exists():
        path = STYLE_DIR / "default.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _series_colors(spec: ChartSpec, style: dict) -> dict[str, str]:
    palette = style.get("colors") or DEFAULT_PALETTE
    colors: dict[str, str] = {}
    for i, series in enumerate(spec.series):
        colors[series.name] = series.color or palette[i % len(palette)]
    return colors


def render_code(spec: ChartSpec, style: dict | None = None) -> str:
    style = style or load_style("default")
    env = Environment(
        loader=FileSystemLoader(str(TEMPLATE_DIR)),
        autoescape=False,
        trim_blocks=True,
        lstrip_blocks=True,
    )
    template = env.get_template(f"{spec.chart_type}.py.j2")
    max_points = max((len(s.points) for s in spec.series), default=0)
    context = {
        "style": style,
        "width_in": round(float(style["width_mm"]) / 25.4, 3),
        "height_in": round(float(style["height_mm"]) / 25.4, 3),
        "series_colors": _series_colors(spec, style),
        "x_label": spec.axes["x"].label or "x",
        "y_label": spec.axes["y"].label or "y",
        "x_scale": spec.axes["x"].scale if spec.axes["x"].scale in {"linear", "log"} else "linear",
        "y_scale": spec.axes["y"].scale if spec.axes["y"].scale in {"linear", "log"} else "linear",
        "x_categories": spec.axes["x"].categories,
        "title": spec.title,
        "grid": bool(style.get("grid", False)),
        "legend_frameon": bool(style.get("legend_frameon", False)),
        # Dense extracted curves should not draw a marker at every sample.
        "line_marker": style.get("line_marker") if max_points <= 40 else None,
        # Only emit error-bar calls when at least one point carries an error.
        "has_yerr": any(p.y_err is not None for s in spec.series for p in s.points),
        "has_xerr": any(p.x_err is not None for s in spec.series for p in s.points),
    }
    return template.render(**context)
