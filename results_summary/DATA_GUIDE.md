# 完整原始实验数据说明（GitHub Release 数据包）

由于原始逐评估日志与 GP 决策日志总体积较大，已剔除不含关键指标的 `llm_audit.jsonl`（其中含加密推理 base64 块）并经 `gzip -9` 压缩为单个 `.tar.gz`，直接挂载在 GitHub Release，便于下载复核与二次分析。

## 文件信息

- **文件名**：`poweragent_results_compact_20261226.tar.gz`
- **压缩包体积**：`138.79 MB`（含 `6,959` 个文件）
- **SHA256**：`b54416d46ee390a195f9791fe78526ae3869ad6304306fe44c77f62113664e60`
- **Release 页面**：https://github.com/oceanusXXD/PowerAgent-Release/releases/tag/v2.1-data
- **直接下载**：https://github.com/oceanusXXD/PowerAgent-Release/releases/download/v2.1-data/poweragent_results_compact_20261226.tar.gz

## 解压后目录结构

```text
poweragent_results_compact_20261226/
├── PowerAgent_results/
│   ├── colab_30dbe8e879f7_s42/          # v5.1 表 1 主实验 72/72 LLM 正式结果
│   ├── colab_30dbe8e879f7_3seed/        # v5.1 主方法 3-seed（及 *_r2 / *_v6_* 续跑批次）
│   ├── colab_30dbe8e879f7_formal/       # v5.1 表 2 / B-1 / B-2 消融（100/100）
│   ├── colab_30dbe8e879f7_v6_models_resp/ # 表 4A 统一 /v1/responses + fast 跨底座结果
│   ├── colab_v6_r7_fix/                 # R7 补跑：C-2 交叉矩阵 + D-4 温度/改写 + D1-A 紧度
│   ├── colab_v21_ab/                    # v2.1 完整 17 次实测（9/9 s42 + 4 域 3-seed）
│   └── ...                              # 其他历史快照与中断备份（完整保留未删）
├── cpu_suite_10benchmarks/              # 540/540 CPU 基线、附表 D-1 与 D-2 双倍预算原始结果
├── reports/                             # computed_tables_20261226.md 与库存清单 CSV
└── REPORT_TECHNICAL_APPENDIX.md         # 完整技术版附录账本
```

*(已剔除重复的 `_overnight_gh_20261226` 备份目录、`llm_audit.jsonl` 以及全部本机 `runtime/` 缓存、密钥和私有中继脚本。)*

## 校验与解压

```bash
# Linux / macOS / Git Bash
echo "b54416d46ee390a195f9791fe78526ae3869ad6304306fe44c77f62113664e60  poweragent_results_compact_20261226.tar.gz" | sha256sum -c -
tar -xzf poweragent_results_compact_20261226.tar.gz
```

每次正式运行目录下通常包含：
- `run_summary.json`：最终 FoM、可行评估数、拓扑数量、失败统计 `F1–F4` 与耗时；
- `evaluations.jsonl`：全部 150 步逐次仿真的参数、得分与可行性；
- `bo_decision_log.jsonl`：内层 `PLMABO` 每步采集函数选择与（`v2.1`）`hybrid_direct` 标记；
- `outer_decisions.jsonl`：外层 `D1/D2/D3` 决策轨迹。
