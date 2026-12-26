# 复算发布主表

在 `PowerAgent-Release` 根目录执行。只需 SciPy 和[主表 CSV](../results_summary/main_table_v51_vs_v21_s42.csv)，无需模型调用或原始日志。

```bash
python -m pip install scipy
python analysis/compute_tables.py
```

先输出 v2.1，再输出 v5.1。两版各用 14 个共用对照和一个主方法。每版总榜 15 法，自主榜保留 BaseT1，去掉两个 Oracle 后为 13 法。按各基准 FoM 从高到低排名，并列取最优名次，再对 9 个名次取均值。

| 版本 | 自主榜列 | 总榜列 | 主方法平均名次（自主 / 总榜） | 平均 Gain |
|---|---|---|---|---|
| v2.1 | `rank_auto13_v21` | `rank_all15_v21` | 1.44 / 1.67 | +257.8% |
| v5.1 | `rank_auto13_v51` | `rank_all15_v51` | 2.89 / 3.67 | +190.8% |

每域 16 行。共用基线在两版中分别排名。Oracle 的自主榜列和另一版主方法的名次留空。较早发布的 CSV 只有 `rank_*_in_own_ver`，其中共用基线按 v5.1 排名。脚本直接读取 `fom` 和 `baseline_ref`，可复算两种格式。默认只打印结果。运行 `python analysis/compute_tables.py --write-ranks` 可把名次更新为上表四列，保留前八列原始数据。

- 逐域 `Gain % = 100 × (FoM − BaseT1) / |BaseT1|`。CSV 的 FoM 和参照值保留至多六位小数。逐域报告取原始记录计算的 Gain，复算时末位可能有舍入差异。
- Friedman 检验按基准对 13 法的 FoM 取平均秩并校正并列，另报 Nemenyi 临界差（α = 0.05）。展示名次和检验用秩分开计算。
- 每版用九对 Gain 做双侧 Wilcoxon 检验，剔除零差值后算精确 p 值。每版各对 12 个自主基线做 Holm 校正，分别有 10 和 2 个显著胜出。另列 Cliff’s δ 和胜 / 平 / 负。
- 两版直接比较和 v2.1 对两项 Oracle 的比较单独报告原始 p 值。v2.1 对 v5.1 为 8 胜 1 平 0 负，W = 0，p = 0.0078125。
