# 统计复核脚本说明

运行 `compute_tables.py` 即可基于仓库内 `results_summary/main_table_v51_vs_v21_s42.csv`（无需下载大包、无需 API Key）一键复核：

- 全 9 域 × 15 方法（以 `v2.1` 替换 `v5.1`）平均排名与平均 `Gain %`；
- 自主 13 法 Friedman 全局秩检验（$\chi^2, p$）；
- `v2.1` 对全部 12 个自主基线的双侧 Wilcoxon 检验、Holm-Bonferroni 校正与 Win/Tie/Loss。

```bash
pip install scipy
python analysis/compute_tables.py
```
