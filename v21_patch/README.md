# PowerAgent-v2.1 (`PLMABO-v2.1`) 独立补丁

本目录在不修改冻结版 `code/`（`v5.1`）源码的前提下，通过运行时猴子补丁注入 6 项通用改进：

1. **自动对数空间变换**：当参数满足 `lower > 0` 且 `upper / lower >= 15` 时，自动在 log 空间拟合 GP、LHS 采样与去重。
2. **GP ARD 多起点优化**：`n_restarts_optimizer >= 2` 降低核超参陷入局部极值的风险。
3. **自适应可行率锐化 + 紧凑信任域 / 坐标轴探测**：积累至少 10 条观测后，当最近至多 15 步的可行率 `< 0.55` 时将可行概率项平方，配合 `(0.03, 0.09, 0.20)` 信任域、单维轴向步与边界探测。
4. **GP 门控 `Hybrid-A2` 直接提案（0 额外 LLM 调用）**：在现有合并后的 `A1+A2` 调用里附带可选 `direct_params`，没有约束 GP 时直接采纳。有约束 GP 但尚无可行解时，与备选点比较可行概率或约束余量。已有可行解时，近期可行率低、预测可行概率至少 0.45、或靠近边界且预测可行概率至少 0.25，满足任一条件即可采纳。
5. **跨拓扑共享参数热启动**：新拓扑初始 5 点中最多 2 点从历史更优拓扑的共享参数映射而来。
6. **智能预算分配**：早期 `T1` 停滞止损、按维度缩放 `n_brief`（上限 42）、亚军 20 步冲刺与精调 25 步停滞退出。

## 离线检查

以下命令从 `PowerAgent-Release` 根目录运行，`code/` 和 `v21_patch/` 在同一级。使用已安装项目依赖的 Python 环境。离线检查使用模拟模型，无需 API Key。

```bash
python -m pip install -r code/requirements.txt
python v21_patch/test_v2_patch.py
```

成功时最后一行是 `ALL_V21_UNIT_TESTS_PASS`。要复算已发布成绩，运行 `python analysis/compute_tables.py`，见[统计说明](../analysis/README.md)。

## 实际运行一个 D4-A 任务

这一步会调用模型。先安装 MuJoCo（`python -m pip install mujoco`），按 [环境变量模板](../code/.env.example) 在 `code/.env` 中填写 `POWERAGENT_BASE_URL` 和 `POWERAGENT_API_KEY`，请求档位设为 `POWERAGENT_SERVICE_TIER=fast`。已设置的 `OPENAI_BASE_URL` 和 `OPENAI_API_KEY` 优先。启动器使用 `gpt-6.1-terra`、`xhigh`、温度 0、`llm_interval=3` 和合并 A1/A2。接口需支持该模型。

`suite_root` 取当前仓库根目录 `.`，启动器从 `./code` 加载实验套件。输出写到独立的 `./out_v21/main/D4-A_robogrammar_steps/poweragent_plmabo_v21/seed_42/`。以下两种写法任选一种。

**Bash**

```bash
python v21_patch/v21_job_one.py '{"domain_id":"D4-A_robogrammar_steps","suite_root":".","output_root":"./out_v21","seed":42,"budget":150}'
```

**Windows PowerShell 5.1**

```powershell
python --% v21_patch/v21_job_one.py {\"domain_id\":\"D4-A_robogrammar_steps\",\"suite_root\":\".\",\"output_root\":\"./out_v21\",\"seed\":42,\"budget\":150}
```

## 与发布记录的关系

[发布的 17 次运行](../results_summary/v21_17runs_summary.csv)覆盖 9 个基准的 seed=42，另在 D1-A、D3-B、D4-A、D4-B 补跑种子 43 和 44。880 次调用请求 `fast`，返回 `default`。每次的 `gp_time_s` 都为 0，视为缺失，无法据此估计 GP 成本。

17 次实验在 Google Colab 的两个 Python 环境中完成。下表摘自各次 `run_summary.json` 的 `provenance` 字段。`code/requirements_colab.txt` 是通用安装清单，其 NumPy 范围与这两套历史环境均有差异。

| 基准 | 运行次数 | Python | NumPy | SciPy | scikit-learn |
|---|---:|---|---|---|---|
| D3-A、D3-B | 4 | 3.10.22 | 1.23.5 | 1.10.1 | 1.0.2 |
| 其余 7 个基准 | 13 | 3.11.18 | 2.4.6 | 1.17.1 | 1.9.1 |

v2.1 原始记录的源码标识为 `682420cfff79`，提示词版本为 `v5`，GP 标记为 `feasibility-penalized-v1`。发布仓库的 `code/` 使用 v5.1，提示词版本为 `v5.1`，GP 标记为 `diagnostic-margin-cbo-v5.1`。上面的单任务示例在当前代码上加载补丁。核查历史成绩时以[发布包中的逐评估记录](../results_summary/DATA_GUIDE.md)为准。
