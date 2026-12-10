"""End-to-end pipeline: source image/PDF -> calibrated ChartSpec."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from chartrevive.calibration import fit_axis, suggest_scale
from chartrevive.io.image import crop_box, load_image, sha256_file
from chartrevive.io.pdf import render_page
from chartrevive.schema import AxisSpec, ChartSpec, SourceInfo
from chartrevive.vision.bar import extract_bars, extract_stacked_bars
from chartrevive.vision.classify import classify_chart
from chartrevive.vision.labels import associate_legend, extract_axis_labels
from chartrevive.vision.line import extract_lines
from chartrevive.vision.plot_area import PlotArea, detect_plot_area
from chartrevive.vision.scatter import extract_scatter
from chartrevive.vision.structure import analyze_structure
from chartrevive.vision.ticks import (
    TickCandidate,
    auto_ticks,
    tick_positions_with_values,
)


@dataclass
class PipelineOptions:
    chart_type: str = "line"  # line | scatter | bar
    page: int = 0
    bbox: tuple[int, int, int, int] | None = None
    x_scale: str = "auto"  # auto | linear | log
    y_scale: str = "auto"
    x_ticks: list[tuple[float, float]] = field(default_factory=list)
    y_ticks: list[tuple[float, float]] = field(default_factory=list)
    x_manual: list[tuple[float, float]] | None = None
    y_manual: list[tuple[float, float]] | None = None
    use_ocr: bool = True
    max_series: int = 6
    dpi: int = 300
    style: str = "default"
    extract_labels: bool = True
    structure_gate: bool = True
    stacked_bars: bool = True
    vlm_arbitration: bool = False


@dataclass
class PipelineResult:
    spec: ChartSpec
    image: np.ndarray
    area: PlotArea | None = None
    x_ticks: list[TickCandidate] = field(default_factory=list)
    y_ticks: list[TickCandidate] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _load_source(
    source: str | Path, options: PipelineOptions
) -> tuple[np.ndarray, SourceInfo, list[str]]:
    source = Path(source)
    warnings: list[str] = []
    if source.suffix.lower() == ".pdf":
        image = render_page(source, page=options.page, dpi=options.dpi)
        source_info = SourceInfo(
            kind="pdf",
            path=str(source),
            page=options.page,
            bbox=options.bbox,
            sha256=sha256_file(source),
        )
    else:
        image = load_image(source)
        source_info = SourceInfo(
            kind="image",
            path=str(source),
            bbox=options.bbox,
            sha256=sha256_file(source),
        )
    if options.bbox is not None:
        x0, y0, x1, y1 = options.bbox
        if x1 - x0 < 30 or y1 - y0 < 30:
            warnings.append("bbox too small; using full image")
        else:
            image = crop_box(image, options.bbox)
    return image, source_info, warnings


def _resolve_scale(requested: str, pairs: list[tuple[float, float]]) -> str:
    if requested in {"linear", "log"}:
        return requested
    return suggest_scale(pairs)


def _category_axis(
    ticks: list[TickCandidate],
    warnings: list[str],
    name: str,
) -> AxisSpec | None:
    """Map labelled ticks to consecutive indices when numeric parsing fails.

    Real categorical axes (e.g. bars labelled Beijing/Shanghai) have text-only
    tick labels.  The plotted x coordinate is still ordered, so index mapping
    is a faithful pixel -> category-position calibration and lets extraction
    proceed instead of silently dropping the whole figure.
    """
    labelled = [
        tick
        for tick in ticks
        if tick.text and tick.text.strip() and np.isfinite(tick.pixel)
    ]
    labelled.sort(key=lambda tick: tick.pixel)
    if len(labelled) < 2:
        return None
    pairs = [(tick.pixel, float(index)) for index, tick in enumerate(labelled)]
    axis = fit_axis(pairs, "linear")
    if not axis.calibrated:
        return None
    axis.scale = "category"
    axis.categories = [tick.text.strip() for tick in labelled]
    warnings.append(
        f"{name} axis: categorical ticks ({len(labelled)} labels), index calibration"
    )
    return axis


def _axis_from(
    ticks: list[TickCandidate],
    manual: list[tuple[float, float]] | None,
    requested_scale: str,
    warnings: list[str],
    name: str,
) -> tuple[AxisSpec, list[TickCandidate]]:
    if manual:
        scale = "log" if requested_scale == "log" else "linear"
        return fit_axis(manual, scale), ticks

    pairs = tick_positions_with_values(ticks)
    if len(pairs) < 2:
        if name == "x":
            category_axis = _category_axis(ticks, warnings, name)
            if category_axis is not None:
                return category_axis, ticks
        warnings.append(f"{name} axis: fewer than two tick values; calibrate manually")
        return AxisSpec(scale="linear"), ticks

    scale = _resolve_scale(requested_scale, pairs)
    # Labels such as "2 × 10^0" are unambiguous evidence of a log axis, even
    # when the numeric span is too narrow for spacing-based scale detection.
    if requested_scale == "auto" and all(value > 0 for _, value in pairs):
        if any(
            tick.text
            and ("×10" in tick.text.replace(" ", "") or "10^" in tick.text.replace(" ", ""))
            for tick in ticks
        ):
            scale = "log"
    axis = fit_axis(pairs, scale)
    if not axis.calibrated:
        warnings.append(f"{name} axis: calibration failed")
    elif axis.fit_residual is not None:
        values = [value for _, value in pairs if np.isfinite(value)]
        if scale == "log" and all(value > 0 for value in values):
            values = [float(np.log10(value)) for value in values]
        span = max(values) - min(values) if values else 0.0
        relative = axis.fit_residual / span if span > 1e-12 else 0.0
        if relative > 0.15:
            warnings.append(
                f"{name} axis: high tick fit residual "
                f"({axis.fit_residual:.3f}, {relative:.0%} of span)"
            )
        elif axis.fit_residual > 0.02:
            warnings.append(f"{name} axis: high tick fit residual ({axis.fit_residual:.3f})")
    return axis, ticks


def _run_on_image(
    image: np.ndarray,
    source_info: SourceInfo,
    options: PipelineOptions,
    initial_warnings: list[str] | None = None,
) -> PipelineResult:
    warnings = list(initial_warnings or [])
    area = detect_plot_area(image)
    if area.confidence < 0.5:
        warnings.append(f"low-confidence plot area (confidence={area.confidence:.2f})")

    x_ticks: list[TickCandidate] = []
    y_ticks: list[TickCandidate] = []
    if options.x_ticks:
        x_ticks = [
            TickCandidate(pixel=float(p), value=float(v)) for p, v in options.x_ticks
        ]
    elif options.use_ocr or options.x_manual is None:
        x_ticks = auto_ticks(image, area, "x", use_ocr=options.use_ocr)

    if options.y_ticks:
        y_ticks = [
            TickCandidate(pixel=float(p), value=float(v)) for p, v in options.y_ticks
        ]
    elif options.use_ocr or options.y_manual is None:
        y_ticks = auto_ticks(image, area, "y", use_ocr=options.use_ocr)

    x_axis, x_ticks = _axis_from(
        x_ticks, options.x_manual, options.x_scale, warnings, "x"
    )
    y_axis, y_ticks = _axis_from(
        y_ticks, options.y_manual, options.y_scale, warnings, "y"
    )

    chart_type = options.chart_type
    classifier = None
    if chart_type == "auto":
        classifier = classify_chart(image, area)
        chart_type = classifier.chart_type
        warnings.append(
            f"auto chart type: {chart_type} (confidence {classifier.confidence:.2f})"
        )
    if chart_type not in {"line", "scatter", "bar"}:
        chart_type = "line"

    spec = ChartSpec(
        chart_type=chart_type,
        source=source_info,
        style={"preset": options.style},
    )
    spec.axes["x"] = x_axis
    spec.axes["y"] = y_axis
    if classifier is not None:
        spec.structure = {"classifier": classifier.to_dict()}

    if options.structure_gate:
        structure = analyze_structure(
            image, area, spec.chart_type, x_axis=x_axis, y_axis=y_axis
        )
        structure_dict = structure.to_dict()
        if "classifier" in spec.structure:
            structure_dict["classifier"] = spec.structure["classifier"]
        if options.vlm_arbitration:
            try:
                from chartrevive.vlm import arbitrate_structure, available

                if available():
                    vlm = arbitrate_structure(image, area, structure_dict)
                    if vlm:
                        structure_dict["vlm"] = vlm
            except Exception as exc:  # VLM is advisory, never fatal
                warnings.append(f"VLM arbitration skipped: {exc}")
        spec.structure = structure_dict
        stacked_supported = (
            structure.family == "stacked_bar"
            and options.stacked_bars
            and spec.chart_type == "bar"
        )
        if stacked_supported:
            # The generic structure detector reports stacked bars as
            # unsupported; the dedicated extractor makes them supported here.
            structure_dict["supported"] = True
            structure_dict["reasons"] = [
                reason
                for reason in structure.reasons
                if "not enabled" not in reason
            ]
            structure_dict["reasons"].append(
                "stacked bars: dedicated segment extractor enabled"
            )
            spec.structure = structure_dict
        if not structure.supported and not stacked_supported:
            warnings.append(
                "structure gate: "
                + ("; ".join(structure.reasons) or "unsupported chart structure")
            )
            spec.warnings = warnings
            return PipelineResult(
                spec=spec,
                image=image,
                area=area,
                x_ticks=x_ticks,
                y_ticks=y_ticks,
                warnings=warnings,
            )

    if not x_axis.calibrated or not y_axis.calibrated:
        warnings.append("axes are not fully calibrated; extraction skipped")
        spec.warnings = warnings
        return PipelineResult(
            spec=spec,
            image=image,
            area=area,
            x_ticks=x_ticks,
            y_ticks=y_ticks,
            warnings=warnings,
        )

    if spec.chart_type == "line":
        extracted = extract_lines(
            image, area, x_axis, y_axis, max_series=options.max_series
        )
    elif spec.chart_type == "scatter":
        extracted = extract_scatter(
            image, area, x_axis, y_axis, max_series=options.max_series
        )
    elif spec.structure.get("family") == "stacked_bar":
        extracted = extract_stacked_bars(
            image, area, x_axis, y_axis, max_series=options.max_series
        )
    else:
        extracted = extract_bars(
            image, area, x_axis, y_axis, max_series=options.max_series
        )

    spec.series = extracted.series
    warnings.extend(getattr(extracted, "warnings", []))
    if not spec.series:
        warnings.append("no data series extracted")

    if options.extract_labels and spec.series:
        try:
            x_label, y_label = extract_axis_labels(image, area)
            if x_label:
                spec.axes["x"].label = x_label
            if y_label:
                spec.axes["y"].label = y_label
            spec.series = associate_legend(image, area, spec.series)
        except Exception as exc:  # labels are a bonus, never fatal
            warnings.append(f"label OCR failed: {exc}")

    spec.warnings = warnings
    return PipelineResult(
        spec=spec,
        image=image,
        area=area,
        x_ticks=x_ticks,
        y_ticks=y_ticks,
        warnings=warnings,
    )


def run_pipeline(
    source: str | Path,
    options: PipelineOptions | None = None,
) -> PipelineResult:
    options = options or PipelineOptions()
    image, source_info, warnings = _load_source(source, options)
    return _run_on_image(image, source_info, options, warnings)


def run_panels(
    source: str | Path,
    options: PipelineOptions | None = None,
    max_panels: int = 8,
) -> list[PipelineResult]:
    """Run the pipeline on each detected subplot of a multi-panel figure."""
    from chartrevive.vision.panels import detect_panels

    options = options or PipelineOptions()
    image, source_info, warnings = _load_source(source, options)
    panels = detect_panels(image, max_panels=max_panels)
    if len(panels) <= 1:
        return [_run_on_image(image, source_info, options, warnings)]

    results: list[PipelineResult] = []
    for panel in panels:
        x0, y0, x1, y1 = panel.bbox
        crop = image[y0:y1, x0:x1]
        panel_source = source_info.model_copy(
            update={"bbox": (float(x0), float(y0), float(x1), float(y1))}
        )
        results.append(
            _run_on_image(
                crop,
                panel_source,
                options,
                warnings,
            )
        )
    return results


def _hex_to_bgr(color: str | None, fallback: tuple[int, int, int]) -> tuple[int, int, int]:
    if not color or not color.startswith("#") or len(color) != 7:
        return fallback
    try:
        r = int(color[1:3], 16)
        g = int(color[3:5], 16)
        b = int(color[5:7], 16)
        return b, g, r
    except ValueError:
        return fallback


def overlay_result(result: PipelineResult) -> np.ndarray:
    """Draw the detected area, axes, ticks and extracted points on the image."""
    out = result.image.copy()
    area = result.area
    if area is not None:
        cv2.rectangle(
            out, (area.left, area.top), (area.right, area.bottom), (0, 200, 0), 1
        )
        cv2.line(
            out, (area.left, area.bottom), (area.right, area.bottom), (0, 0, 255), 1
        )
        cv2.line(
            out, (area.left, area.top), (area.left, area.bottom), (255, 0, 0), 1
        )
        for tick in result.x_ticks:
            x = int(round(tick.pixel))
            cv2.line(out, (x, area.bottom), (x, area.bottom + 6), (0, 0, 255), 1)
        for tick in result.y_ticks:
            y = int(round(tick.pixel))
            cv2.line(out, (area.left - 6, y), (area.left, y), (255, 0, 0), 1)

    palette = [(0, 200, 0), (0, 0, 255), (255, 0, 0), (0, 165, 255), (128, 0, 128)]
    for i, series in enumerate(result.spec.series):
        color = _hex_to_bgr(series.color, palette[i % len(palette)])
        for point in series.points:
            x, y = int(round(point.pixel[0])), int(round(point.pixel[1]))
            cv2.circle(out, (x, y), 2, color, -1)
    return out
