"""Lightweight, explainable style/consistency checks for a ChartSpec.

These are *not* journal-specific rules.  They catch the mistakes that most
often make a redrawn figure look unprofessional or misrepresent data: missing
axis labels, duplicate series names, unreadable series counts, and log axes
with non-positive values.  The result is a list of dicts so the CLI, UI and
tests can share it.
"""

from __future__ import annotations

from chartrevive.schema import ChartSpec


def lint_spec(spec: ChartSpec) -> list[dict]:
    issues: list[dict] = []

    def add(level: str, code: str, message: str) -> None:
        issues.append({"level": level, "code": code, "message": message})

    for axis_name in ("x", "y"):
        axis = spec.axes.get(axis_name)
        if axis is None:
            add("error", "missing_axis", f"{axis_name} 轴缺失")
            continue
        if not axis.label:
            add("warning", "missing_label", f"{axis_name} 轴没有标题")
        if axis.scale == "log":
            for series in spec.series:
                for point in series.points:
                    value = point.x if axis_name == "x" else point.y
                    if value is not None and value <= 0:
                        add(
                            "error",
                            "log_nonpositive",
                            f"{axis_name} 轴为对数轴，但 {series.name} 含非正数值 {value}",
                        )
                        break

    names = [series.name for series in spec.series]
    duplicates = {name for name in names if names.count(name) > 1}
    for name in sorted(duplicates):
        add("warning", "duplicate_series", f"系列名重复：{name}")

    if len(spec.series) > 6:
        add(
            "warning",
            "too_many_series",
            f"{len(spec.series)} 个系列超出常见色盲友好调色板（建议 ≤6）",
        )
    for series in spec.series:
        if len(series.points) < 2:
            add("warning", "short_series", f"{series.name} 只有 {len(series.points)} 个点")
        if not series.color:
            add("info", "no_color", f"{series.name} 没有记录颜色，将使用风格预设")
        if any(point.y is None for point in series.points):
            add("error", "missing_value", f"{series.name} 含缺失 y 值")

    if not spec.series:
        add("error", "no_series", "没有任何数据系列")
    return issues
