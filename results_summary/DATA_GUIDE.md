# PowerAgent 发布数据包与复核方法

复算发布主表时，在 `PowerAgent-Release` 根目录执行 `python analysis/compute_tables.py`。脚本读取[主表 CSV](main_table_v51_vs_v21_s42.csv)，先列 v2.1，再列 v5.1。原始包用于逐次核对，包内静态报告保留发布时的口径。两版排名和检验见[统计汇总](computed_tables_20261226.md)。

## 下载与解压

[GitHub Release v2.1-data](https://github.com/oceanusXXD/PowerAgent-Release/releases/tag/v2.1-data) · [下载 poweragent_results_compact_20261226.tar.gz](https://github.com/oceanusXXD/PowerAgent-Release/releases/download/v2.1-data/poweragent_results_compact_20261226.tar.gz)

附件共 145,536,758 字节（138.79 MiB），外层含 6,959 个文件。以下命令把文件解压到新建的空目录中。

```bash
mkdir poweragent_results_compact_20261226
tar -xzf poweragent_results_compact_20261226.tar.gz -C poweragent_results_compact_20261226
```

发布时记录的 SHA256 为 `b54416d46ee390a195f9791fe78526ae3869ad6304306fe44c77f62113664e60`。

## 如何定位结果

压缩包没有同名顶层目录。以下路径以刚才新建的目录为起点。主表使用 9 个基准。D2-B 未计入排名。

| 结果 | 相对目录 | 对应记录 |
|---|---|---|
| **v2.1 主方法** | `PowerAgent_results/colab_v21_ab/main/` | 9 次 seed=42，另有 D1-A、D3-B、D4-A、D4-B 各 2 次补充种子，共 17 次 |
| v5.1 与共用 LLM 基线 | `PowerAgent_results/colab_30dbe8e879f7_s42/main/` | 8 个方法 × 9 个基准，共 72 次 seed=42 |
| CPU 主表 | `cpu_suite_10benchmarks/main/` | 7 个方法 × 9 个基准 × 5 个种子，共 315 次 |
| CPU 附表 D-1、D-2 | `cpu_suite_10benchmarks/defensive_d1/`、`defensive_d2/` | 125 次和 100 次 |

主表每行可用 `domain_id / method / seed_编号 / run_summary.json` 定位。LLM 取种子 42 的最高可行 FoM。CPU 取 42–46 各次最高可行 FoM 的均值，未得到可行解的种子只计入可行率分母。D5-A 的 BaseT1 有 3/5 个可行种子，TuRBO 有 2/5 个。每个基准共 14 个共用对照和两个主方法，合计 144 行。名次列见[字段说明](../analysis/README.md)。

以下批次位于 `PowerAgent_results/`，共同前缀为 `colab_30dbe8e879f7_`。

- v5.1 三种子结果包含主表 seed=42，另用 `formal`、`3seed`、`3seed_r2` 和 `v6_r4_3seed` 等补跑记录。逐基准的实际种子见统计汇总第 1b 节。
- [消融表](ablation_p0_v51.csv)的 100 次运行分布在 `s42`、`mega_r2`、`mega_r3` 和 `v6_r4_terra` 批次的 `ablation/` 下。100 项 FoM 均与运行汇总一致，99 项可用逐步日志复核。D5-A 的 `wo_resume` 取自 150 步运行汇总（FoM 27.87236，84 步可行）。同目录逐步日志仅有 72 步，且轨迹与汇总不符。第 72 步时，日志中的最佳可行 FoM 为 18.97976，汇总曲线为 25.24090。
- [跨模型表](cross_model_table4a.csv)复用 `s42` 的 terra 结果，并使用 `v6_models_resp` 和 `v6_r4_models`。DeepSeek 的 D5-A 采用 `v6_r4_models/dsf_resp` 下的复跑值 28.69021（+169.3%，93/150 可行）。`v6_models_resp/dsf_resp` 保留首次结果 28.69881（+169.4%，96/150 可行）。

## 日志覆盖范围

CPU 统计使用 `cpu_suite_10benchmarks/` 下的 540 份 `run_summary.json`。每份汇总的最佳值曲线长度与评估次数一致，曲线末值与最终成绩一致。该目录还有 205 份 `evaluations.jsonl`。其中 25 份来自其他方法，没有对应的 CPU 汇总。其余 180 份按目录与汇总配对，160 份可以逐步复算出完整曲线。短日志仅作存档。

| CPU 结果 | 运行汇总 | 完整且曲线一致 | 日志步数不足 | 无逐步日志 |
|---|---:|---:|---:|---:|
| 主表（150 步） | 315 | 70 | 8 | 237 |
| 附表 D-1（150 步） | 125 | 60 | 12 | 53 |
| 附表 D-2（300 步） | 100 | 30 | 0 | 70 |

主表的 8 份短日志来自 D2-A 的 BaseT1 和 Oracle StdBO。附表 D-1 的 12 份短日志来自 D5-A。上述两处均以完整运行汇总为准。

- `PowerAgent_results/` 有 737 份 `run_summary.json`，包括试跑、失败、重复记录和部分 CPU 对照。主表只取其中 81 份 LLM 记录，均可核对逐步日志。
- [v2.1 的 17 次运行](v21_17runs_summary.csv)共 2,550 次评估，2,065 次可行。[运行清单](v21_manifest.json)的 `protocol.tier` 表示请求档位 `fast`，880 次调用实际均返回 `default`。17 份 `gp_time_s` 为零，GP 计时缺失。
- `bo_decision_log.jsonl` 记录内层决策，`outer_decisions.jsonl` 记录外层决策。不同方法保留的日志不同。
- 发布包外层未见 `llm_audit.jsonl`。14 个内嵌历史快照中，6 个共含 117 个同名条目，94 个非空。另有 4 个空文件或空压缩流。复算主表无需展开内嵌快照，也无需把历史副本再次计入统计。
