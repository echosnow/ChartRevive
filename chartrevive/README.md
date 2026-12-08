# ChartRevive：论文图表数据复现与规范重绘工具

把论文图片/PDF 中的折线图、散点图、柱状图转换为：

1. **可校验的数据表**（CSV / JSON，带逐点置信度与人工状态）；
2. **可编辑的 Matplotlib 脚本**（`figure.py`，只读取 `data.csv`，不硬编码数值）；
3. **规范图件**（PNG/PDF，内置 default / nature 风格预设）；
4. **可复现包**（数据、代码、风格、来源与编辑日志）。

核心原则：**几何/OCR 负责数值，视觉模型负责语义，人工负责最终确认，数据表驱动代码生成**。不训练检测器，不微调 VLM，优先保证可解释、可修正、可复现。

---

## 1. 当前能力（MVP）

| 能力 | 状态 |
|---|---|
| 输入 PNG/JPG | ✅ |
| 输入 PDF（按页渲染 + 手动框选图区） | ✅ |
| 折线图抽取 | ✅ 颜色聚类 + marker 检测（优先输出真实标记点，否则逐列采样），支持多系列 |
| 散点图抽取 | ✅ 颜色聚类 + 连通域/分水岭拆分重叠点 |
| 柱状图抽取（普通/分组） | ✅ 颜色聚类 + 矩形过滤 |
| 轴标题 / 图例文字 OCR | ✅ x/y 轴标题 + 图例系列名（best-effort） |
| 多面板切分（1xN / 2x1） | ✅ CLI `--panels`，按空槽切分并逐面板抽取（best-effort） |
| 坐标轴刻度检测 + RapidOCR | ✅ 线性/对数轴，支持科学计数法与 `m×10^e` |
| 轴标定 | ✅ RANSAC/最小二乘；也可手动传入 `--x-ticks/--y-ticks` |
| 人工修正 | ✅ Streamlit 表格编辑；CLI 可导出后修改 |
| 代码生成 + 执行 + 渲染比对 | ✅ Jinja2 模板 + 子进程 + SSIM/ORB |
| 合成数据评测 | ✅ 300 张可生成；30 张基线已跑通 |
| 真实图评测 harness | ✅ `data/real` + `cli.py real-eval` |
| 单元/集成测试 | ✅ 23 个测试通过（含 PDF、标签、marker、多面板、真实图 harness） |

### 暂不支持（V2）

- 多面板/子图自动切分、3D 图、雷达图、桑基图、地图；
- 误差棒、堆叠柱、饼图/热力图自动抽取；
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
  --out artifacts\demo_line --chart-type line --style nature --overlay

# PDF（page 从 0 开始）
.\.venv\Scripts\python.exe -m chartrevive extract paper.pdf --out artifacts\pdf_demo `
  --page 3 --chart-type line --bbox 100,150,700,550

# 生成合成数据
.\.venv\Scripts\python.exe -m chartrevive synth --n 30 --out data\generated\synthetic_eval

# 跑评测：数据集进 data/generated/，报告（小文件、作为结论证据）进 results/
.\.venv\Scripts\python.exe -m chartrevive eval --n 30 `
  --out data\generated\synthetic_eval --report-dir results\synthetic_eval

# 多面板图（1xN / 2x1）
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
├── provenance.json       # 来源、版本、警告、渲染/比对结果、编辑记录
└── README.md             # 使用说明 + “图像估计”声明
```

`artifacts/demo/` 是目前保留下来的唯一示例（一次真实 `extract` 的产出）；其余历史运行放在
`artifacts/_archive/`。整个 `artifacts/` 不入版本库，随时可重建。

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
  → TickDetector + RapidOCR（刻度 + 数字解析 + 对数标签模板 OCR）
  → Calibrator（linear/log，RANSAC）
  → SeriesExtractor（line / scatter / bar）
  → ChartSpec（Pydantic）
  → HumanReview（Streamlit 表格编辑）
  → Export（CSV/JSON + figure.py + style.yaml + provenance.json）
  → CodeRunner（子进程执行）
  → Comparator（SSIM + ORB）
```

### 代码结构

```text
chartrevive/                    # 仓库根（= 作业根目录下的 chartrevive/）
├── app.py                      # 薄 Streamlit UI（3 屏）
├── pyproject.toml              # 打包元数据、依赖、console script、pytest 配置
├── requirements.txt            # 与 pyproject 依赖保持一致
├── chartrevive/                # 可安装的包
│   ├── cli.py                  # CLI：extract / synth / eval / real-eval
│   ├── __main__.py             # 支持 python -m chartrevive
│   ├── schema.py               # ChartSpec/AxisSpec/Series/DataPoint/Provenance
│   ├── calibration.py          # 数字解析、RANSAC 标定、log 轴
│   ├── pipeline.py             # 唯一业务入口 run_pipeline
│   ├── export.py               # 导出可复现包
│   ├── styles/                 # default.yaml / nature.yaml（随包分发）
│   ├── io/                     # 图片/PDF 输入
│   ├── vision/                 # 绘图区、刻度 OCR、轴标题/图例、多面板、折线/散点/柱状抽取
│   ├── codegen/                # Jinja2 模板（随包分发）、执行、SSIM/ORB 比对
│   └── eval/                   # 合成数据、指标、批量评测、真实图 harness
├── tests/                      # 28 个测试（含打包契约校验）
├── notebooks/                  # 演示 notebook
├── data/
│   ├── real/                   # 输入：真实论文图（入库仅 README）
│   └── generated/              # 生成物：合成数据集、逐图评测产物（忽略）
├── results/                    # 评测报告 csv/json（小文件，入库作为结论证据）
└── artifacts/                  # 渲染产物（忽略；demo/ 为随仓库示例）
```

---

## 5. 评测结果（30 张合成图基线）

评测脚本：`python -m chartrevive eval --n 30 --out data/generated/synthetic_eval --report-dir results/synthetic_eval`。  
覆盖：折线/散点/柱状 × default/seaborn/nature × 线性/对数；每类 1—2 个系列。

| 指标 | 结果 |
|---|---|
| 平均 NRMSE | **0.0062** |
| 平均 sMAPE | **0.0054** |
| 成功率（NRMSE < 0.05） | **30/30 = 100%** |
| x 轴标定平均 R² | **0.99999** |
| y 轴标定平均 R² | **0.9637** |
| 平均每系列输出点数 | ~20（marker 模式） |

逐图报告：`results/synthetic_eval/eval_report.csv`（随仓库提交，与可重生成的数据集分离）。  
说明：这是“干净合成图 + 已知图表类型/轴尺度”的上界；真实论文图会受低分辨率、压缩、密集文字、多面板影响，需人工复核。折线图现在优先输出真实 marker 点；无 marker 时仍回退到逐列采样（最多 120 点）。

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
```

覆盖：

- `test_calibration.py`：数字解析、线性/对数拟合、尺度建议；
- `test_pipeline.py`：折线/散点/柱状端到端抽取（含 OCR、marker 点）；
- `test_labels.py`：轴标题与图例文字 OCR；
- `test_panels.py`：1x2 多面板切分与逐面板抽取；
- `test_codegen.py`：模板生成、子进程执行、预览图；
- `test_export.py`：完整可复现包与 provenance；
- `test_pdf.py`：PDF 渲染 + 手动刻度路径；
- `test_real_eval.py`：真实图评测 harness。

---

## 8. 已完成的 V2 项与下一步

已完成：

1. **轴标题与图例文本 OCR**：生成代码自动带真实 label / 系列名；
2. **图例文字关联**：用色块 + 邻近文本匹配系列名；
3. **标记点检测**：折线图优先输出真实 marker 点，而不是 120 个采样点；
4. **真实图评测 harness**：`data/real` + `cli.py real-eval`，可选同名真值 JSON。

5. **无 marker 折线图**：用曲线拐点/抽样策略减少输出点数。

下一步：

1. **2x2 / 复杂多面板**、误差棒、堆叠柱、饼图/热力图；
2. **点击式轴标定 UI**：减少手动输入像素；
3. **VLM 辅助**：仅在结构假设/复杂版式时调用，数值仍由几何方法给出；
4. **真实论文图评测集**：30—50 张 arXiv/PubMed 图 + WebPlotDigitizer silver truth；
5. **面板级图表类型自动识别**：当前 `--panels` 对所有面板使用同一 `--chart-type`。

---

## 9. 已知限制

- 自动轴检测对单面板、2D、标准坐标轴最稳；多面板只覆盖 1xN / 2x1 且有足够空槽的情况，2x2 与复杂版式仍需人工框选。
- `--panels` 对所有面板使用同一 `--chart-type`；混合图型面板需逐面板运行。
- PDF 高 DPI 渲染后轴标签会放大，自动 OCR 是 best-effort；PDF 场景建议用 `--x-ticks/--y-ticks` 手动提供刻度（`tests/test_pdf.py` 即走此路径）。
- 对数轴的自动标定是 best-effort；极端 formatter 或旋转标签建议手动刻度。
- 柱状图只支持普通/分组柱，堆叠柱未实现。
- 轴标题/图例 OCR 是 best-effort，失败时生成脚本回退到 `x`/`y` 标签。
- 抽取的是图像估计值，不能替代作者原始数据；正式使用需人工复核并保留出处。

---

## 10. 相关文档

- 文献综述：`../docs/文献综述_论文图表数据自动复现与规范重绘工具.md`
- 参考文献库：`../docs/references.bib`
- 开发计划（已批准）：见课程项目文档
