"""Command-line interface for ChartRevive."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .backends.manual import ManualBackend
from .eval.real_eval import evaluate_real
from .eval.run_eval import evaluate_batch
from .eval.synth import generate_batch
from .export import export_package
from .io.image import save_image
from .io.pdf import extract_figures, render_clip
from .pipeline import PipelineOptions, overlay_result, run_panels, run_pipeline
from .router import audit_spec, decide_route
from .schema import ChartSpec
from .style_lint import lint_spec


def _parse_bbox(value: str | None) -> tuple[int, int, int, int] | None:
    if not value:
        return None
    parts = [int(float(p)) for p in value.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("bbox must be x0,y0,x1,y1")
    return parts[0], parts[1], parts[2], parts[3]


def _parse_ticks(value: str | None) -> list[tuple[float, float]]:
    if not value:
        return []
    ticks: list[tuple[float, float]] = []
    for item in value.split(","):
        if not item.strip():
            continue
        pixel, val = item.split(":")
        ticks.append((float(pixel), float(val)))
    return ticks


def _build_options(args: argparse.Namespace) -> PipelineOptions:
    return PipelineOptions(
        chart_type=args.chart_type,
        page=args.page,
        bbox=_parse_bbox(args.bbox),
        x_scale=args.x_scale,
        y_scale=args.y_scale,
        x_ticks=_parse_ticks(args.x_ticks),
        y_ticks=_parse_ticks(args.y_ticks),
        use_ocr=not args.no_ocr,
        style=args.style,
        dpi=args.dpi,
        vlm_arbitration=getattr(args, "vlm", False),
    )


def cmd_extract(args: argparse.Namespace) -> int:
    options = _build_options(args)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.manual_data:
        if args.panels:
            print("--manual-data cannot be combined with --panels")
            return 2
        backend = ManualBackend(
            args.manual_data,
            chart_type="line" if args.chart_type == "auto" else args.chart_type,
        )
        manual = backend.extract(args.input, options)
        spec = manual.spec
        print(spec.summary())
        for warning in manual.warnings:
            print(f"  warning: {warning}")
        decision = decide_route(spec)
        print(f"  route: {decision.route} ({'; '.join(decision.reasons)})")
        package = export_package(
            spec,
            out_dir,
            style_name=args.style,
            render=not args.no_render,
            original_image=manual.image,
        )
        print(json.dumps(package, ensure_ascii=False, indent=2))
        return 0

    if args.panels:
        results = run_panels(args.input, options, max_panels=args.max_panels)
        for i, result in enumerate(results):
            panel_dir = out_dir / f"panel_{i:02d}"
            if args.overlay:
                save_image(panel_dir / "overlay.png", overlay_result(result))
            print(f"[panel {i}] {result.spec.summary()}")
            for warning in result.warnings:
                print(f"  warning: {warning}")
            package = export_package(
                result.spec,
                panel_dir,
                style_name=args.style,
                render=not args.no_render,
                original_image=result.image,
            )
            print(json.dumps(package, ensure_ascii=False, indent=2))
        return 0

    result = run_pipeline(args.input, options)
    print(result.spec.summary())
    decision = decide_route(result.spec)
    print(f"  route: {decision.route} ({'; '.join(decision.reasons)})")
    for warning in result.warnings:
        print(f"  warning: {warning}")

    if args.overlay:
        save_image(out_dir / "overlay.png", overlay_result(result))

    package = export_package(
        result.spec,
        out_dir,
        style_name=args.style,
        render=not args.no_render,
        original_image=result.image,
    )
    print(json.dumps(package, ensure_ascii=False, indent=2))
    return 0


def cmd_synth(args: argparse.Namespace) -> int:
    records = generate_batch(args.out, n=args.n, seed=args.seed)
    print(f"generated {len(records)} synthetic charts in {args.out}")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    result = evaluate_batch(
        n=args.n,
        out_dir=args.out,
        use_ocr=not args.no_ocr,
        report_dir=args.report_dir,
    )
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    print(f"report: {result['report']}")
    return 0


def cmd_real_eval(args: argparse.Namespace) -> int:
    result = evaluate_real(args.dir, args.out, report_dir=args.report_dir)
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    print(f"figures: {result['n_figures']}; report: {result['report']}")
    return 0


def cmd_lint(args: argparse.Namespace) -> int:
    spec = ChartSpec.model_validate_json(Path(args.spec).read_text(encoding="utf-8"))
    issues = lint_spec(spec)
    print(json.dumps(issues, ensure_ascii=False, indent=2))
    return 1 if any(issue["level"] == "error" for issue in issues) else 0


def cmd_pdf_figures(args: argparse.Namespace) -> int:
    """Suggest figure regions in a PDF and optionally save each crop."""
    candidates = extract_figures(args.pdf, max_pages=args.max_pages)
    payload = [
        {
            "index": index,
            "page": candidate.page,
            "bbox": [round(v, 2) for v in candidate.bbox],
            "caption": candidate.caption,
            "score": candidate.score,
        }
        for index, candidate in enumerate(candidates)
    ]
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if not candidates:
        print("no figure candidates found; use --bbox on a page instead", flush=True)
        return 1
    if args.out:
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        saved = []
        for index, candidate in enumerate(candidates):
            image = render_clip(args.pdf, candidate.page, candidate.bbox, dpi=args.dpi)
            path = out_dir / f"figure_{index:02d}_p{candidate.page}.png"
            save_image(path, image)
            saved.append(str(path))
        print(json.dumps({"out_dir": str(out_dir), "figures": saved}, indent=2))
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    spec = ChartSpec.model_validate_json(Path(args.spec).read_text(encoding="utf-8"))
    decision = decide_route(spec)
    audit = audit_spec(spec)
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    return 1 if decision.route == "reject" else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="chartrevive",
        description="Paper figure -> structured data -> reproducible Matplotlib code.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    extract = sub.add_parser("extract", help="extract one image/PDF figure")
    extract.add_argument("input", help="input PNG/JPG/PDF")
    extract.add_argument("--out", required=True, help="output directory")
    extract.add_argument(
        "--chart-type", choices=["auto", "line", "scatter", "bar"], default="line"
    )
    extract.add_argument("--page", type=int, default=0, help="PDF page index (0-based)")
    extract.add_argument("--bbox", default=None, help="crop box x0,y0,x1,y1 in page pixels")
    extract.add_argument("--x-scale", choices=["auto", "linear", "log"], default="auto")
    extract.add_argument("--y-scale", choices=["auto", "linear", "log"], default="auto")
    extract.add_argument("--x-ticks", default=None, help='manual ticks "pixel:value,..."')
    extract.add_argument("--y-ticks", default=None, help='manual ticks "pixel:value,..."')
    extract.add_argument("--style", default="default", help="style preset name")
    extract.add_argument("--dpi", type=int, default=300, help="PDF render DPI")
    extract.add_argument("--no-ocr", action="store_true", help="skip OCR (manual ticks only)")
    extract.add_argument("--no-render", action="store_true", help="do not execute figure.py")
    extract.add_argument("--overlay", action="store_true", help="save overlay.png")
    extract.add_argument(
        "--manual-data",
        default=None,
        help="WebPlotDigitizer JSON/CSV export; import manual values instead of auto-extracting",
    )
    extract.add_argument("--panels", action="store_true", help="split multi-panel figures")
    extract.add_argument("--max-panels", type=int, default=8)
    extract.add_argument(
        "--vlm", action="store_true", help="ask a configured VLM for a second opinion"
    )
    extract.set_defaults(func=cmd_extract)

    synth = sub.add_parser("synth", help="generate synthetic charts with truth")
    synth.add_argument("--n", type=int, default=30)
    synth.add_argument("--out", default="data/generated/synthetic_eval")
    synth.add_argument("--seed", type=int, default=0)
    synth.set_defaults(func=cmd_synth)

    evaluation = sub.add_parser("eval", help="run the synthetic benchmark")
    evaluation.add_argument("--n", type=int, default=30)
    evaluation.add_argument("--out", default="data/generated/synthetic_eval")
    evaluation.add_argument(
        "--report-dir",
        default="results/synthetic_eval",
        help="where eval_report.csv / eval_summary.json go",
    )
    evaluation.add_argument("--no-ocr", action="store_true")
    evaluation.set_defaults(func=cmd_eval)

    real_eval = sub.add_parser("real-eval", help="run pipeline on data/real figures")
    real_eval.add_argument("--dir", default="data/real")
    real_eval.add_argument("--out", default="data/generated/real_eval")
    real_eval.add_argument(
        "--report-dir",
        default="results/real_eval",
        help="where real_report.csv / real_summary.json go",
    )
    real_eval.set_defaults(func=cmd_real_eval)

    lint = sub.add_parser("lint", help="style/consistency lint for a ChartSpec JSON")
    lint.add_argument("spec", help="path to spec.json")
    lint.set_defaults(func=cmd_lint)

    audit = sub.add_parser(
        "audit", help="route/reliability audit for a ChartSpec JSON (auto/manual/reject)"
    )
    audit.add_argument("spec", help="path to spec.json")
    audit.set_defaults(func=cmd_audit)

    pdf_figures = sub.add_parser(
        "pdf-figures", help="suggest figure regions in a PDF from captions/graphics"
    )
    pdf_figures.add_argument("pdf", help="input PDF")
    pdf_figures.add_argument("--out", default=None, help="save each suggested crop here")
    pdf_figures.add_argument("--max-pages", type=int, default=20)
    pdf_figures.add_argument("--dpi", type=int, default=300)
    pdf_figures.set_defaults(func=cmd_pdf_figures)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
