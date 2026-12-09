# 100 图真实 benchmark 失败分类

数据：`data/real/chartmimic/bench100full`（ChartMimic direct_600，作者代码真值）。
报告：`real_report.csv`；总览：`real_summary.json`。

- 总图数 100，抽出 series 76，有 NRMSE 74，中位 NRMSE 0.474。
- 零 series 24 张；另有 2 张有 series 但真值为常数/单点，NRMSE 记 NaN。
- 按图型：bar 36 图 / 13 零 series / 23 指标 / 中位 0.704；line 47 / 11 / 34 / 0.282；scatter 17 / 0 / 17 / 0.481。

## 1. 完全无数据（24 张，被结构门控或标定失败拦截）

`bar_13, bar_19, bar_25, bar_28, bar_30, bar_33, bar_42, bar_43, bar_45, bar_5, bar_50, bar_52, bar_62, line_13, line_20, line_21, line_23, line_26, line_32, line_34, line_39, line_45, line_48, line_5, line_56, line_6`

其中 `line_20` 是 2×2 多面板 + 置信带，当前多面板规则未覆盖；`line_34`/`line_48` 是双轴，右轴量程与左轴不同，被门控拒绝；其余多为热力图、坐标轴 OCR 失败或图例/结构无法判定。

## 2. 轴标定错误（有数据但 NRMSE 高）

- 双轴：`line_34`、`line_48` 被拒绝（安全换精度）；同量程 twin axis 的 `line_60`/`line_62` 可正常出数（0.014/0.008）。
- 旋转/稀疏 tick、y 轴 OCR 缺刻度：仍是折线类主要残差来源。
- 分类轴只做 index 映射，文字语义未参与校验。

## 3. 系列/图例未对齐

- 多系列图中颜色聚类可能过分裂/欠分裂，`series_matched` 下降。
- 图例名称 OCR 为 best-effort，重名已去重，但未必与原图一致。

## 4. 点级几何

- 极窄柱被 `h >= 8` 过滤，导致柱数偏少。
- 堆叠柱已支持线性轴；log 轴堆叠柱仍拒绝。
- 重叠散点、误差棒、置信带可能被当成数据点。
- 无 marker 折线仍按列采样，输出的是采样点而非原始数据点。

## 5. 结论

这些数字用于失败模式诊断，不应外推为总体精度。真实论文图自动抽取当前定位是“辅助 + 人工复核”：结构门控负责明确拒识，UI 低置信队列负责把人工注意力集中到最可能错的点上。
