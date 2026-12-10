# ChartRevive：论文图表数据复现与规范重绘工具

把论文图片/PDF 中的折线图、散点图、柱状图转换为：

1. **可校验的数据表**（CSV / JSON，带逐点置信度与人工状态）；
2. **可编辑的 Matplotlib 脚本**（`figure.py`，只读取 `data.csv`，不硬编码数值）；
3. **规范图件**（PNG/PDF，内置 default / nature 风格预设）；
4. **可复现包**（数据、代码、风格、来源与编辑日志）。

核心原则：**几何/OCR 负责数值，视觉模型负责语义，人工负责最终确认，数据表驱动代码生成**。不训练检测器，不微调 VLM，优先保证可解释、可修正、可复现。

---

## 1. 当前能力

| 能力 | 状态 |
|---|---|
| 输入 PNG/JPG | ✅ |
| 输入 PDF（按页渲染 + 手动框选图区） | ✅ |
| PDF 图形候选定位 | ✅ `pdf-figures`：按 caption + 图形块给出候选框并导出裁剪（best-effort） |
| 折线图抽取 | ✅ 颜色聚类 + marker 检测（优先输出真实标记点，否则逐列采样），支持多系列 |
| 散点图抽取 | ✅ 颜色聚类 + 连通域/分水岭拆分重叠点 |
| 柱状图抽取（普通/分组/堆叠） | ✅ 颜色聚类 + 矩形过滤；堆叠柱按颜色分段，段值=上底−下底 |
| 轴标题 / 图例文字 OCR | ✅ x/y 轴标题 + 图例系列名（best-effort） |
| 多面板切分（1xN / 2x1 / 规则 2x2） | ✅ CLI `--panels`，按空槽切分并逐面板抽取（best-effort） |
| 坐标轴刻度检测 + RapidOCR | ✅ 线性/对数轴，支持科学计数法与 `m×10^e`；对数轴优先用主刻度过滤 + 标签解析 |
| 轴标定 | ✅ RANSAC/最小二乘；也可手动传入 `--x-ticks/--y-ticks`；UI 支持手动刻度 |
| 图表类型自动识别 | ✅ `--chart-type auto` / UI 默认 auto；颜色连通域启发式 |
| 结构门控（P0） | ✅ 热力图/双轴/轴不可标定 → 拒绝并给出原因；堆叠柱转专用抽取器 |
| 人工修正 | ✅ Streamlit 表格编辑 + 手动刻度；CLI 可导出后修改 |
| 人工数字化后端 | ✅ 导入 WebPlotDigitizer JSON/CSV（`--manual-data`），数值视为人工确认，身份标定 |
| 路由 / 可靠性审计 | ✅ `auto / manual / reject` 三路路由 + `audit.json`（结构、轴、系列、置信度检查与 0–100 分） |
| 代码生成 + 执行 + 渲染比对 | ✅ Jinja2 模板 + 子进程 + SSIM/ORB |
| 风格/一致性 lint（P2） | ✅ `cli.py lint spec.json`，检查缺标签、重复系列名、log 非正值等 |
| 合成数据评测 | ✅ 300 张可生成；30 张基线已跑通 |
| 真实图评测 harness | ✅ `data/real` + `cli.py real-eval`；ChartMimic 自动真值 benchmark |
| 单元/集成测试 | ✅ 见 `tests/`（当前全量结果见第 7 节） |

### P0/P1/P2 状态

| 阶段 | 项目 | 状态 |
|---|---|---|
| P0 | 结构门控（heatmap/双轴/轴不可标定） | ✅ 已完成，真实 pilot/bench 中正确拦截 |
| P0 | 双轴检测 | ✅ 右轴标签可读且与左轴量程不同 → 拒绝；同量程 twin axis 放行 |
| P0 | 对数轴 label 解析 + 主刻度过滤 | ✅ 已修，line_19 类图可出数 |
| P0 | 分类轴（文本 tick → index） | ✅ 已修 |
| P0 | 无 tick mark 时直接 OCR 标签 | ✅ 已修 |
| P0 | 图例名称去重、避免数据线“偷”图例 | ✅ 改进（名称仍 best-effort） |
| P0 | UI 手动刻度 + 结构报告 | ✅ 已接 |
| P0 | 人工数字化后端 + 路由/审计 | ✅ WebPlotDigitizer JSON/CSV 导入；`auto/manual/reject` 路由；导出 `audit.json` |
| P0 | 真实 benchmark（100 级） | ✅ 100 张可评测集已跑（见 5.2） |
| P1 | 图表类型自动识别 | ✅ 初版 |
| P1 | VLM 仲裁接口（可选） | ✅ 接口已接，默认关闭；没有 API key 时不调用 |
| P1 | 多面板 | ✅ 1xN/2x1；规则 2x2 已通过合成测试 |
| P1 | 堆叠柱抽取 | ✅ 初版：按颜色分段，段值=上底−下底；真实 bar_2 NRMSE 0.024 |
| P1 | 误差棒抽取 | ✅ 初版：柱状图黑色误差棒、marker 折线图误差棒自动抽取；其他类型可手工填写 `y_err` 并生成 `errorbar` 代码 |
| P2 | 风格/一致性 lint | ✅ 初版 |
| P2 | 真实 benchmark + 失败分析 | ✅ 100 张已跑，失败分类已记录 |
| P2 | 人工研究 / 主动学习 | ⚠️ 部分：低置信点复核队列 + CSV 导出；无真实用户实验/在线学习闭环 |

### 暂不支持

- 多面板/子图自动切分覆盖 1xN / 2x1 / 规则 2x2；复杂版式、3D 图、雷达图、桑基图、地图未支持；
- 误差棒自动抽取覆盖柱状图与 marker 折线图；scatter 和其他类型需手工填写 `y_err`，饼图/热力图未支持；
- 堆叠柱已支持线性轴；log 轴堆叠柱仍拒绝；
- 无 marker 的折线图仍使用逐列采样（会输出 120 个采样点，而不是原始数据点）；
- 轴标题/图例 OCR 是 best-effort，失败时回退到 `x`/`y` 与 `series N`；
- 对数轴的极端标签（如 `10^-3` 与自定义 formatter）可能需手动刻度兜底。

---

## 2. 快速开始

### 2.1 环境

推荐 Python 3.11（默认 Python 3.14 对部分科学计算/OCR 轮子不友好）。

```powershell
# 方式 A：uv（本项目实际使用）
uv venv .venv --python 3.11
uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt

# 方式 B：conda
conda create -n chartrevive python=3.11 -y
conda activate chartrevive
pip install -r requirements.txt

# 方式 C：作为包安装（推荐用于长期使用，会注册 chartrevive 命令）
pip install -e .
```

`pyproject.toml` 与 `requirements.txt` 的依赖必须一致，`tests/test_packaging.py` 会校验这一点。

### 2.2 CLI

```powershell
# 单张图片（data/generated/ 下是生成出来的样例；也可指向自己的图）
.\.venv\Scripts\python.exe -m chartrevive extract data\generated\synthetic\chart_0000.png `
  --out artifacts\demo_line --chart-type auto --style nature --overlay

# 真实论文图（ChartMimic benchmark 已内置真值）
.\.venv\Scripts\python.exe -m chartrevive real-eval `
  --dir data\real\chartmimic\bench100 --out results\real_bench100 --report-dir results\real_bench100

# 风格/一致性检查
.\.venv\Scripts\python.exe -m chartrevive lint artifacts\demo\data.json

# 路由/可靠性审计（结构、轴标定、系列、置信度；reject 时退出码 1）
.\.venv\Scripts\python.exe -m chartrevive audit artifacts\demo\data.json

# 自动抽取失败时：用 WebPlotDigitizer 人工取点，导出 JSON/CSV 后导入
.\.venv\Scripts\python.exe -m chartrevive extract figure.png --out artifacts\manual_demo `
  --manual-data digitized.json --chart-type line

# PDF（page 从 0 开始）
.\.venv\Scripts\python.exe -m chartrevive extract paper.pdf --out artifacts\pdf_demo `
  --page 3 --chart-type line --bbox 100,150,700,550

# 先让工具按 caption/图形块建议 PDF 图形位置，并导出裁剪图
.\.venv\Scripts\python.exe -m chartrevive pdf-figures paper.pdf --out artifacts\pdf_crops

# 生成合成数据
.\.venv\Scripts\python.exe -m chartrevive synth --n 30 --out data\generated\synthetic_eval

# 跑评测：数据集进 data/generated/，报告（小文件、作为结论证据）进 results/
.\.venv\Scripts\python.exe -m chartrevive eval --n 30 `
  --out data\generated\synthetic_eval --report-dir results\synthetic_p0

# 多面板图（1xN / 2x1 / 规则 2x2）
.\.venv\Scripts\python.exe -m chartrevive extract figure.png --out artifacts\panels `
  --panels --chart-type line --style nature

# 真实论文图评测（把图放到 data/real，可选同名 .json 真值）
.\.venv\Scripts\python.exe -m chartrevive real-eval --dir data\real `
  --out data\generated\real_eval --report-dir results\real_eval
```

手动刻度格式：`像素位置:数值`，多个用逗号分隔：

```powershell
--x-ticks "132:0,769:10" --y-ticks "484:0,30:1.6"
```

### 2.3 薄 Streamlit UI

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

浏览器打开 <http://localhost:8501>。界面只有三屏：

1. **输入与标定**：上传图片/PDF、选页、输入图区 bbox、选图表类型与轴尺度、运行抽取；
2. **复核**：覆盖层预览、可编辑数据表、应用修改；
3. **导出**：选择风格、生成代码并渲染、下载 CSV/JSON/脚本/溯源包。

> UI 只是薄壳，所有业务逻辑在 `chartrevive.pipeline` 与 `chartrevive.export`；CLI 与 Notebook 不依赖 UI。

### 2.4 Notebook

`notebooks/01_demo.ipynb` 演示：生成合成图 → 抽取 → 覆盖层 → 数据表 → 导出可复现包。

---

## 3. 输出包结构

```text
artifacts/<run>/
├── data.csv              # 长表：series,x,y,x_err,y_err,confidence,status,pixel_x,pixel_y
├── data.json             # 完整 ChartSpec（轴、刻度、来源、警告）
├── figure.py             # 可执行 Matplotlib 脚本，只读取 data.csv
├── style.yaml            # 风格预设
├── preview.png / .pdf    # 渲染结果
├── audit.json            # 路由结论（auto/manual/reject）+ 可靠性检查 + 0–100 分
├── provenance.json       # 来源、版本、警告、渲染/比对结果、编辑记录
└── README.md             # 使用说明 + “图像估计”声明
```

`artifacts/demo/` 是目前保留下来的唯一示例（一次真实 `extract` 的产出）；其余运行产物
不入版本库，随时可用 `extract` 重建出新的目录。

`data.csv` 示例：

```csv
series,x,y,x_err,y_err,confidence,status,pixel_x,pixel_y
series 1,1.0,1.4354,,,0.92,auto,158.2,190.5
```

数值是**从图像估计**的，不是作者原始数据；导出的 `README.md` 会自动带此声明。

---

## 4. 架构

```text
PDF/图片
  → FigureExtractor（PyMuPDF 渲染 / 图片载入 / bbox 裁剪）
  → PlotAreaDetector（长线形态学 + 内容包围盒）
  → TickDetector + RapidOCR（刻度 + 数字解析 + 对数标签解析 + 主刻度过滤）
  → Calibrator（linear/log/category，RANSAC）
  → StructureGate（stacked/heatmap/轴不可标定 → 拒绝静默抽取）
  → ChartTypeClassifier（auto 时）
  → SeriesExtractor（line / scatter / bar）
  → ChartSpec（Pydantic）
  → Router（结构/轴/系列/置信度检查 → auto / manual / reject）
  → HumanReview（Streamlit 表格编辑 + 手动刻度）
  → ManualBackend（WebPlotDigitizer JSON/CSV 导入，可选）
  → Export（CSV/JSON + figure.py + style.yaml + audit.json + provenance.json）
  → CodeRunner（子进程执行）
  → Comparator（SSIM + ORB）
```

### 代码结构

```text
chartrevive/                    # 仓库根（= 作业根目录下的 chartrevive/）
├── app.py                      # 薄 Streamlit UI（3 屏：输入/标定、复核、导出）
├── pyproject.toml              # 打包元数据、依赖、console script、pytest 配置
├── requirements.txt            # 与 pyproject 依赖保持一致
├── chartrevive/                # 可安装的包
│   ├── cli.py                  # CLI：extract / synth / eval / real-eval / lint / audit
│   ├── __main__.py             # 支持 python -m chartrevive
│   ├── schema.py               # ChartSpec/AxisSpec/Series/DataPoint/Provenance
│   ├── calibration.py          # 数字解析、RANSAC 标定、linear/log/category
│   ├── pipeline.py             # 唯一业务入口 run_pipeline
│   ├── router.py               # auto/manual/reject 路由 + 可靠性审计
│   ├── export.py               # 导出可复现包
│   ├── style_lint.py           # 风格/一致性 lint
│   ├── vlm.py                  # 可选 VLM 仲裁（OpenAI-compatible HTTP）
│   ├── styles/                 # default.yaml / nature.yaml（随包分发）
│   ├── backends/               # BackendResult + AutoBackend + ManualBackend
│   │   ├── base.py             # 统一后端接口
│   │   ├── auto.py             # 自动 CV/OCR 后端（包装 run_pipeline）
│   │   └── manual.py           # WebPlotDigitizer JSON/CSV 导入
│   ├── io/                     # 图片/PDF 输入
│   ├── vision/                 # 绘图区、刻度 OCR、轴标题/图例、多面板、折线/散点/柱状抽取
│   │   ├── structure.py        # 结构门控
│   │   └── classify.py         # 图表类型自动识别
│   ├── codegen/                # Jinja2 模板（随包分发）、执行、SSIM/ORB 比对
│   └── eval/                   # 合成数据、指标、批量评测、真实图 harness
├── tests/                      # 单元/集成测试（含打包契约校验）
├── notebooks/                  # 演示 notebook
├── tools/                      # ChartMimic 真值录制 + benchmark 构建脚本
├── data/
│   ├── real/                   # 输入：真实论文图（大文件不入库）
│   └── generated/              # 生成物：合成数据集、逐图评测产物（忽略）
├── results/                    # 评测报告 csv/json（小文件，入库作为结论证据）
└── artifacts/                  # 渲染产物（忽略；demo/ 为随仓库示例）
```

---

## 5. 评测结果

### 5.1 合成图基线（干净图，性能上界）

评测脚本：`python -m chartrevive eval --n 30 --out data/generated/synthetic_eval --report-dir results/synthetic_p0`。  
覆盖：折线/散点/柱状 × default/seaborn/nature × 线性/对数；每类 1—2 个系列。

| 指标 | 结果 |
|---|---|
| 平均 NRMSE | **0.00589** |
| 平均 sMAPE | **0.00507** |
| 成功率（NRMSE < 0.05） | **30/30 = 100%** |
| x 轴标定平均 R² | **0.99999** |
| y 轴标定平均 R² | **0.99780** |
| 平均每系列输出点数 | ~20（marker 模式） |

逐图报告：`results/synthetic_p0/eval_report.csv`（随仓库提交，与可重生成的数据集分离）。  
说明：这是“干净合成图 + 已知图表类型/轴尺度”的上界；真实论文图会受低分辨率、压缩、密集文字、多面板影响，需人工复核。折线图现在优先输出真实 marker 点；无 marker 时仍回退到逐列采样（最多 120 点）。

### 5.2 真实论文图 benchmark（ChartMimic，作者代码作为真值）

数据来源：ChartMimic（ICLR 2025）direct_600 子集，取折线/散点/柱状真实 arXiv 图；  
用作者 Matplotlib 代码执行时 monkeypatch `Axes.plot/scatter/bar` 记录真值，见 `tools/record_chart_code.py`、`tools/build_real_benchmark.py`。  
评测脚本：`python -m chartrevive real-eval --dir data/real/chartmimic/bench100full --out results/real_bench100full --report-dir results/real_bench100full`。

| 指标 | 结果 |
|---|---|
| 尝试记录图数 | 135 |
| 可用于评测图数 | **100**（从 135 次尝试中筛出 103 张可用，取 100 张） |
| 抽取出数据系列 | **76/100**（24 张被结构门控/标定失败拦截，没有硬猜） |
| 有指标图数 | **74/100** |
| NRMSE 中位数 | **0.474** |
| NRMSE < 5% | **10/100** |
| NRMSE < 10% | **14/100** |
| 折线/散点/柱状中位 NRMSE | 0.282 / 0.481 / 0.704 |

> 均值会被个别量级极大或轴标定错误的图（如 bar_29）拉爆，跨图比较请看中位数。

逐图报告与覆盖图：`results/real_bench100full/real_report.csv`、`data/real/chartmimic/bench100full`。  
失败分类详见 `results/real_bench100full/failure_classification.md`：
1. **无数据可抽**（热力图/双轴/坐标轴无法标定/多面板误判）：被结构门控拦截，24 张；
2. **轴标定错误**（OCR tick 缺/错、旋转标签、双轴）：双轴已能被门控拦截（如 line_34/line_48，代价是损失少量本来可用的图）；其余中位误差仍偏高；
3. **系列/图例未对齐**：多系列图的颜色、图例名、marker 数量不一致；
4. **点级几何**：重叠散点、极窄柱、误差棒被当成数据。

说明：这些数字用于失败模式诊断，不应外推为总体精度；真实图自动抽取仍是“辅助 + 人工复核”定位。

---

## 6. 关键设计决策

1. **不训练大模型**：经典 CV + OCR + 规则在精度、可解释性、可调试性上更适合课程项目；VLM 留作 V2 可插拔辅助。
2. **数据表是唯一真值源**：`figure.py` 只读取 `data.csv`，禁止在代码中硬编码另一套数值；这样“代码可执行”不等于“数据正确”的漏洞被堵住。
3. **每个阶段可人工覆盖**：自动轴检测失败时可用 `--x-ticks/--y-ticks`；UI 可编辑表格；导出保留 `confidence` 与 `status`。
4. **对数轴专用处理**：刻度标签可能是 `m×10^e`，OCR 文本不可靠；用字体模板识别尾数（mantissa），再用文本推断指数，避免把 `6×10^0` 读成 600。
5. **柱状图对数轴**：log 轴柱体从轴底部截断，值取柱顶，不做 baseline 相减。

---

## 7. 测试

```powershell
.\.venv\Scripts\python.exe -m pytest -q
# 76 passed
```

覆盖：

- `test_calibration.py`：数字解析、线性/对数拟合、尺度建议、log 标签解析；
- `test_pipeline.py`：折线/散点/柱状端到端抽取（含 OCR、marker 点、结构门控、柱状/折线误差棒）；
- `test_labels.py`：轴标题与图例文字 OCR；
- `test_panels.py`：1x2 与规则 2x2 多面板切分、逐面板抽取；
- `test_codegen.py`：模板生成、子进程执行、预览图、误差棒脚本；
- `test_export.py`：完整可复现包与 provenance；
- `test_pdf.py`：PDF 渲染 + 手动刻度路径；
- `test_real_eval.py`：真实图评测 harness；
- `test_structure.py`：堆叠柱/普通柱/热力图/轴不可标定；
- `test_classify.py`：图表类型自动识别；
- `test_style_lint.py`：风格/一致性 lint；
- `test_metrics.py`：NRMSE 退化情形（单点系列返回 NaN 而非 1e12）；
- `test_manual_backend.py`：WebPlotDigitizer JSON/CSV 解析、人工 spec 身份标定、往返；
- `test_router.py`：auto/manual/reject 路由、审计分、导出 audit.json；
- `test_cli_manual.py`：CLI 人工数据导入与 audit 退出码。

---

## 8. P0–P2 交付与下一步

已交付：

1. **P0 结构门控**：热力图/双轴/轴不可标定 → 明确拒绝并给原因（`vision/structure.py`）；堆叠柱转专用抽取器；
2. **P0 轴修复**：对数标签解析 + 主刻度过滤、分类轴 index 映射、无 tick mark 时 OCR 标签；
3. **P0 人工兜底**：UI 手动刻度输入 + 结构报告；CLI `--x-ticks/--y-ticks`；
4. **P1 图表类型 auto + VLM 仲裁接口**：`vision/classify.py`、`vlm.py`（默认关闭）；
5. **P1 堆叠柱抽取**：`vision/bar.py::extract_stacked_bars`，按颜色分段、段值=上底−下底；
6. **P2 风格 lint**：`style_lint.py` + `cli.py lint`；
7. **P2 低置信复核队列**：UI 按 `confidence < 0.55` 排序展示并导出 CSV，优先人工核验；
8. **P2 真实 benchmark**：ChartMimic 100 张可评测图 + 失败分类 + 覆盖图；
9. **人工数字化后端 + 路由/审计**：`backends/manual.py` 导入 WebPlotDigitizer JSON/CSV；`router.py` 输出 `auto/manual/reject`；导出包新增 `audit.json`；UI 可直接上传人工数据并显示路由建议；
10. **PDF 图形候选**：`cli.py pdf-figures` 用 caption + 图形块建议图区并导出裁剪，减少手动框选；
11. **README 指标与测试更新**：合成 30 张 0.00589；真实 100 张中位 0.474（含堆叠柱支持与双轴门控）。

尚未完成 / 明确边界：

1. **误差棒**：柱状图与 marker 折线图已自动抽取；scatter 仍需手工填 `y_err`；
2. **真实图自动精度**：100 张中位 NRMSE 0.474，距离“无人复核直接可用”还有明显差距；
3. **人工研究 / 主动学习**：已做低置信队列，但未做真实用户实验与在线学习闭环；
4. **100 张可用集**：已完成（`bench100full`）；`bench135` 有 103 张可用，可继续扩充。

下一步优先级：

1. 轴标定可靠性（旋转标签、双轴、OCR tick 缺失）——当前最大误差来源；
2. 系列/图例对齐与 marker 数量一致性；
3. 误差棒专用抽取器：柱状图与 marker 折线图已支持，继续补 scatter；堆叠柱继续提升（图例/颜色合并）；
4. 真实用户人工复核研究，量化“节省时间”而不是只报 NRMSE。

---

## 9. 已知限制

- 自动轴检测对单面板、2D、标准坐标轴最稳；多面板覆盖 1xN/2x1 和规则 2x2，复杂版式仍需人工框选。
- `--panels` 对所有面板使用同一 `--chart-type`；混合图型面板需逐面板运行。
- PDF 高 DPI 渲染后轴标签会放大，自动 OCR 是 best-effort；PDF 场景建议用 `--x-ticks/--y-ticks` 手动提供刻度（`tests/test_pdf.py` 即走此路径）。
- 对数轴的自动标定是 best-effort；极端 formatter 或旋转标签建议手动刻度。
- 柱状图支持普通/分组/线性轴堆叠柱和黑色误差棒；marker 折线图支持误差棒；log 轴堆叠柱、scatter 自动误差棒仍未支持。
- 轴标题/图例 OCR 是 best-effort，失败时生成脚本回退到 `x`/`y` 标签。
- 人工数字化导入假定 WebPlotDigitizer 导出的 x/y 已经是数据坐标（WPD 的常规 CSV/JSON 导出）；不解析 WPD 的像素坐标与轴标定元数据。
- `pdf-figures` 是 caption + 图形块的启发式建议，不保证覆盖所有期刊版式；最终图区仍建议人工确认。
- 真实图成功率和精度仍不足：benchmark 中位 NRMSE 0.474，多数图需要人工修正轴/系列后才能用于论文。
- 抽取的是图像估计值，不能替代作者原始数据；正式使用需人工复核并保留出处。

---

## 10. 相关文档

- 文献综述：`../docs/文献综述_论文图表数据自动复现与规范重绘工具.md`
- 参考文献库：`../docs/references.bib`
- 开发计划（已批准）：见课程项目文档
