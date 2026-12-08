# 真实论文图评测集（V2）

本目录用于放**合法获得**的真实论文图，供 `chartrevive.eval.real_eval` 批量评测。

## 目录约定

```text
data/real/
├── README.md
├── <figure_id>.png          # 图件（PNG/JPG 均可）
└── <figure_id>.json         # 可选：真值/元数据
```

## 真值 JSON（可选）

没有真值 JSON 时，脚本只跑抽取并输出覆盖层与警告，不做数值评分。  
有真值 JSON 时，可计算逐点误差：

```json
{
  "chart_type": "line",
  "x_scale": "linear",
  "y_scale": "linear",
  "series": [
    {
      "name": "control",
      "points": [
        {"x": 1.0, "y": 0.42},
        {"x": 2.0, "y": 0.51}
      ]
    }
  ]
}
```

## 获取建议

- 优先选择 arXiv/PubMed Central 的 **CC-BY** 图，或你已合法下载的论文图；
- 不要提交版权不明的原图到公开仓库；
- 用 WebPlotDigitizer 人工数字化 3—5 个点作为 silver truth 即可，不必逐点全标；
- 记录来源：DOI/arXiv ID、图号、页码。

## 运行

```powershell
.\.venv\Scripts\python.exe cli.py real-eval --dir data\real --out data\real_eval
```

脚本会为每张图输出 `overlay.png`、`spec.json`，并汇总 `real_report.csv`。  
没有同名真值 JSON 时只跑抽取与覆盖层；有真值时计算 NRMSE/sMAPE 等指标。
