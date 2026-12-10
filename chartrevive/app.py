"""Thin Streamlit UI: input/calibrate -> review -> export.

All business logic lives in ``chartrevive.pipeline`` and ``chartrevive.export``.
This file only manages session state and widgets, so the CLI and notebook stay
fully usable without the UI.
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

from chartrevive.backends.manual import spec_from_manual
from chartrevive.codegen.generator import list_styles
from chartrevive.export import export_package
from chartrevive.io.image import load_image
from chartrevive.io.pdf import page_count, render_page
from chartrevive.pipeline import PipelineOptions, PipelineResult, overlay_result, run_pipeline
from chartrevive.router import audit_spec, decide_route
from chartrevive.schema import ChartSpec

st.set_page_config(page_title="ChartRevive", page_icon="📈", layout="wide")

DEFAULT_DPI = 200


def _to_rgb(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _init_state() -> None:
    defaults = {
        "source_path": None,
        "upload_name": None,
        "is_pdf": False,
        "pdf_pages": 0,
        "page": 0,
        "result": None,
        "export_info": None,
        "chart_type": "auto",
        "style": "default",
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def _load_upload(uploaded) -> None:
    suffix = Path(uploaded.name).suffix.lower()
    tmpdir = Path(tempfile.mkdtemp(prefix="chartrevive_"))
    path = tmpdir / f"input{suffix}"
    path.write_bytes(uploaded.getbuffer())
    st.session_state.source_path = str(path)
    st.session_state.upload_name = uploaded.name
    st.session_state.is_pdf = suffix == ".pdf"
    st.session_state.pdf_pages = page_count(path) if st.session_state.is_pdf else 1
    st.session_state.page = 0
    st.session_state.result = None
    st.session_state.export_info = None


def _preview_image() -> tuple[object, int, int]:
    path = st.session_state.source_path
    if st.session_state.is_pdf:
        image = render_page(path, page=st.session_state.page, dpi=DEFAULT_DPI)
    else:
        image = load_image(path)
    h, w = image.shape[:2]
    return image, w, h


def _parse_ticks(text: str) -> list[tuple[float, float]] | None:
    """Parse ``pixel:value, pixel:value`` manual tick calibration."""
    if not text.strip():
        return None
    pairs: list[tuple[float, float]] = []
    for chunk in text.replace(";", ",").split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if ":" not in chunk:
            raise ValueError(f"刻度格式应为 pixel:value，收到 {chunk!r}")
        pixel, value = chunk.split(":", 1)
        pairs.append((float(pixel.strip()), float(value.strip())))
    if len(pairs) < 2:
        raise ValueError("手动刻度至少需要两组 pixel:value")
    return pairs


def _run_extraction(bbox, x_scale, y_scale, x_manual=None, y_manual=None) -> None:
    options = PipelineOptions(
        chart_type=st.session_state.chart_type,
        page=st.session_state.page,
        bbox=bbox,
        x_scale=x_scale,
        y_scale=y_scale,
        x_manual=x_manual,
        y_manual=y_manual,
        style=st.session_state.style,
        dpi=DEFAULT_DPI,
    )
    with st.spinner("正在检测坐标轴、刻度和数据元素…"):
        result = run_pipeline(st.session_state.source_path, options)
    st.session_state.result = result
    st.session_state.export_info = None


def _download_file(label: str, path: str | None, mime: str) -> None:
    if not path or not Path(path).exists():
        return
    st.download_button(
        label,
        data=Path(path).read_bytes(),
        file_name=Path(path).name,
        mime=mime,
        key=f"dl_{label}_{path}",
    )


def _apply_manual_upload(uploaded, image) -> None:
    """Import a WebPlotDigitizer JSON/CSV as a fully-confirmed ChartSpec."""
    path = Path(tempfile.mkdtemp(prefix="chartrevive_manual_")) / uploaded.name
    path.write_bytes(uploaded.getbuffer())
    chart_type = st.session_state.chart_type
    if chart_type == "auto":
        chart_type = "line"
    spec = spec_from_manual(
        path,
        chart_type=chart_type,
        source_path=st.session_state.source_path,
    )
    st.session_state.result = PipelineResult(
        spec=spec,
        image=image,
        area=None,
        warnings=list(spec.warnings),
    )
    st.session_state.export_info = None


def main() -> None:
    _init_state()
    st.title("📈 ChartRevive")
    st.caption("论文图表 → 可校验数据 → 可编辑 Matplotlib 代码 → 规范图件")

    with st.sidebar:
        st.header("输入")
        uploaded = st.file_uploader("上传图片或 PDF", type=["png", "jpg", "jpeg", "pdf"])
        if uploaded is not None and uploaded.name != st.session_state.upload_name:
            _load_upload(uploaded)
        if st.session_state.source_path:
            st.success(f"已载入：{st.session_state.upload_name}")
            if st.session_state.is_pdf:
                st.session_state.page = st.number_input(
                    "PDF 页码（0 起）",
                    min_value=0,
                    max_value=max(0, st.session_state.pdf_pages - 1),
                    value=int(st.session_state.page),
                )
        st.session_state.chart_type = st.radio(
            "图表类型",
            ["auto", "line", "scatter", "bar"],
            index=["auto", "line", "scatter", "bar"].index(st.session_state.chart_type),
        )
        st.session_state.style = st.selectbox(
            "风格预设", list_styles(), index=list_styles().index(st.session_state.style)
        )

    if not st.session_state.source_path:
        st.info("先在左侧上传一张图表图片或 PDF。")
        return

    image, width, height = _preview_image()
    tab1, tab2, tab3 = st.tabs(["1 输入与标定", "2 复核", "3 导出"])

    with tab1:
        left, right = st.columns([2, 1])
        with left:
            st.image(_to_rgb(image), caption="当前页面/图片", use_container_width=True)
        with right:
            st.subheader("图区与坐标轴")
            x0 = st.number_input("x0", 0, width - 1, 0)
            y0 = st.number_input("y0", 0, height - 1, 0)
            x1 = st.number_input("x1", 1, width, width)
            y1 = st.number_input("y1", 1, height, height)
            x_scale = st.selectbox("x 轴尺度", ["auto", "linear", "log"])
            y_scale = st.selectbox("y 轴尺度", ["auto", "linear", "log"])
            st.caption("手动刻度（可选）：`像素:数值, 像素:数值`，用于自动标定失败时兜底")
            x_manual_text = st.text_area(
                "x 轴手动刻度", placeholder="111:0.01, 331:0.1, 552:1", height=70
            )
            y_manual_text = st.text_area(
                "y 轴手动刻度", placeholder="44:80, 126:70, 207:60, 287:50, 369:40", height=70
            )
            if st.button("运行抽取", type="primary"):
                try:
                    x_manual = _parse_ticks(x_manual_text)
                    y_manual = _parse_ticks(y_manual_text)
                except ValueError as exc:
                    st.error(str(exc))
                else:
                    _run_extraction(
                        (x0, y0, x1, y1), x_scale, y_scale, x_manual, y_manual
                    )

        st.divider()
        st.subheader("人工数字化导入（自动失败时的兜底）")
        st.caption(
            "用 WebPlotDigitizer 人工取点后，导出 JSON/CSV 并在这里导入。"
            "数值视为人工确认的真值，导出包中会标记 backend=manual。"
        )
        manual_upload = st.file_uploader(
            "WebPlotDigitizer JSON / CSV", type=["json", "csv"], key="manual_upload"
        )
        if manual_upload is not None and st.button("载入人工数据", key="load_manual"):
            try:
                _apply_manual_upload(manual_upload, image)
                st.success("人工数据已载入，请到第 2 屏复核、第 3 屏导出。")
            except Exception as exc:
                st.error(f"人工数据导入失败：{exc}")

        result = st.session_state.result
        if result is not None:
            st.subheader("抽取结果")
            if result.warnings:
                for warning in result.warnings:
                    st.warning(warning)
            structure = result.spec.structure if result.spec else {}
            audit = audit_spec(result.spec)
            decision = decide_route(result.spec)
            route = decision.route
            if route == "reject":
                st.error(f"路由建议：拒绝自动/人工导入（{'; '.join(decision.reasons)}）")
            elif route == "manual":
                st.warning(
                    "路由建议：自动结果不可靠，建议用 WebPlotDigitizer 人工数字化后导入。 "
                    f"原因：{'; '.join(decision.reasons)}"
                )
            else:
                st.success(f"路由建议：可直接进入复核/导出；审计分 {audit['score']}/100。")
            with st.expander("可靠性审计（audit.json）", expanded=False):
                st.json(audit)
            if structure:
                family = structure.get("family", "unknown")
                supported = structure.get("supported", True)
                if not supported:
                    st.error(
                        f"结构门控：识别为 {family}，当前抽取器不适用于这类图形。"
                        "请检查原图、改用手动刻度，或导入人工数字化数据。"
                    )
                with st.expander("结构检查与标定详情"):
                    st.json(structure)
                    for axis_name in ("x", "y"):
                        axis = result.spec.axes[axis_name]
                        st.write(
                            f"{axis_name}: scale={axis.scale}, calibrated={axis.calibrated}, "
                            f"residual={axis.fit_residual}"
                        )
            if structure.get("backend") == "manual":
                st.info("人工数字化数据：已跳过自动抽取，数值视为你提供的真值。")
            else:
                st.image(
                    _to_rgb(overlay_result(result)),
                    caption="绿色：绘图区；红/蓝：轴；彩色点：抽取数据",
                    use_container_width=True,
                )

    with tab2:
        result = st.session_state.result
        if result is None or not result.spec.series:
            st.info("先在第 1 屏运行抽取。")
        else:
            st.subheader("覆盖层")
            st.image(_to_rgb(overlay_result(result)), use_container_width=True)
            st.subheader("数据表（可直接编辑）")
            df = pd.DataFrame(result.spec.to_rows())
            edited = st.data_editor(
                df,
                num_rows="dynamic",
                use_container_width=True,
                key="data_editor",
            )
            col_a, col_b = st.columns(2)
            with col_a:
                if st.button("应用表格修改", type="primary"):
                    st.session_state.result.spec = ChartSpec.from_rows(
                        edited.to_dict("records"), base=result.spec
                    )
                    st.success("已更新数据表")
            with col_b:
                st.caption(f"当前：{result.spec.summary()}")

            st.subheader("低置信点复核队列")
            rows = pd.DataFrame(result.spec.to_rows())
            if "confidence" in rows:
                low = rows[rows["confidence"] < 0.55].copy()
                low = low.sort_values("confidence").head(30)
                st.caption(
                    f"置信度 < 0.55 的点：{len(rows[rows['confidence'] < 0.55])} / {len(rows)}；"
                    "建议按 pixel 坐标对照原图逐点核验后再导出。"
                )
                if low.empty:
                    st.success("没有低置信点。")
                else:
                    st.dataframe(low, use_container_width=True, hide_index=True)
                    st.download_button(
                        "下载低置信点 CSV",
                        low.to_csv(index=False).encode("utf-8"),
                        file_name="low_confidence_points.csv",
                        mime="text/csv",
                    )

            st.subheader("坐标轴标定")
            for axis_name in ("x", "y"):
                axis = result.spec.axes[axis_name]
                st.write(
                    f"{axis_name}: scale={axis.scale}, calibrated={axis.calibrated}, "
                    f"a={axis.a:.5f}, b={axis.b:.5f}, residual={axis.fit_residual}"
                )

    with tab3:
        result = st.session_state.result
        if result is None or not result.spec.series:
            st.info("先完成抽取与复核。")
        else:
            st.subheader("导出可复现包")
            style = st.selectbox(
                "导出风格", list_styles(), index=list_styles().index(st.session_state.style), key="export_style"
            )
            if st.button("生成代码并渲染", type="primary"):
                out_dir = Path("artifacts") / f"ui_{int(time.time())}"
                st.session_state.export_info = export_package(
                    result.spec,
                    out_dir,
                    style_name=style,
                    render=True,
                    original_image=result.image,
                )
            info = st.session_state.export_info
            if info:
                if info.get("preview"):
                    st.image(info["preview"], caption="渲染预览", use_container_width=True)
                render = info.get("render", {})
                if render.get("requested"):
                    if render.get("ok"):
                        st.success("代码执行成功")
                    else:
                        st.error("代码执行失败，详见 stderr")
                        st.code(render.get("stderr", ""), language="text")
                compare = info.get("compare") or {}
                if compare:
                    st.metric("SSIM", f"{compare.get('ssim', 0):.3f}")
                    st.metric("ORB matches", int(compare.get("orb_matches", 0)))
                cols = st.columns(6)
                with cols[0]:
                    _download_file("data.csv", info.get("data_csv"), "text/csv")
                with cols[1]:
                    _download_file("data.json", info.get("data_json"), "application/json")
                with cols[2]:
                    _download_file("figure.py", info.get("code"), "text/x-python")
                with cols[3]:
                    _download_file("style.yaml", info.get("style"), "text/yaml")
                with cols[4]:
                    _download_file("provenance.json", info.get("provenance"), "application/json")
                with cols[5]:
                    _download_file("audit.json", info.get("audit"), "application/json")

    with st.expander("使用说明与限制"):
        st.markdown(
            """
- 先在左侧上传图片/PDF，在第 1 屏确认图区并点击“运行抽取”。
- 自动标定失败时：在第 1 屏填 `像素:数值` 手动刻度，或按提示用 WebPlotDigitizer
  人工取点后，通过“人工数字化导入”上传 JSON/CSV。
- 第 1 屏的“可靠性审计”给出 auto/manual/reject 路由与 0–100 分；`reject` 表示
  当前抽取器不适用于该图，建议换人工路径。
- 导出的 `data.csv` 是长表，`figure.py` 只读取该 CSV；数值是**图像估计**，不是作者原始数据。
- 当前支持单面板、单 y 轴、折线/散点/柱状（含堆叠柱/误差棒）；复杂子图、3D 等未支持。
"""
        )


if __name__ == "__main__":
    main()
