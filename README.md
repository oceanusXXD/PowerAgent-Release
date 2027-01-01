# PowerAgent + PLMABO v2.1

PowerAgent 在不同结构之间分配 150 次评估，PLMABO 在每个结构内搜索参数。这个版本只有一个实验入口 `run.py`。内层搜索见 `poweragent/optimizer.py`，结构间的预算分配见 `poweragent/allocation.py`。

## 从实验记录复算

从 [Release](https://github.com/oceanusXXD/PowerAgent-Release/releases/tag/v2.1-data) 下载源码和 `PowerAgent-v2.1-data.zip`。把数据包解压到 `summarize.py` 所在目录，使 `data/summary.csv` 和 `data/runs/` 位于同一层。Python 3.10 及以上即可离线复算，无需安装依赖或配置密钥。

```bash
python summarize.py
```

脚本按评估顺序重建最佳可行得分曲线，核对 17 次运行的得分、可行次数、增幅和决策记录。9 个基准均使用种子 42，其中 4 个还运行了种子 43 和 44。总计 2,550 次评估，2,065 次可行。

| 基准 | 种子 42 最佳可行得分 | 相对 BaseT1 | 可行次数 | 其余种子 |
|---|---:|---:|---:|---|
| D1-A 运算放大器 | 0.304976 | +1367.68% | 96 | 43、44 |
| D1-B 低压差稳压器 | 56.166925 | +20.10% | 98 | |
| D2-A 透明导体性质预测 | −0.059474 | +1.72% | 150 | |
| D3-A CIFAR-10 分类 | 89.643456 | +44.84% | 137 | |
| D3-B 结直肠病理图像分类 | 95.662338 | +9.62% | 147 | 43、44 |
| D4-A 机器人爬台阶 | 1.276268 | +209.77% | 142 | 43、44 |
| D4-B 机器人跨沟壑 | 0.473705 | +483.17% | 139 | 43、44 |
| D5-A 电池快充 | 28.687882 | +169.30% | 106 | |
| D5-B 电池比能量 | 284.375000 | +13.75% | 138 | |

种子 42 的九项等权平均提升为 **257.77%**。每项按 `100 × (最佳可行得分 − BaseT1) / |BaseT1|` 计算。D1-A 的基准值仅为 0.02078，对平均值影响很大。D4-B 在种子 43 和 44 下分别为 +921.46% 和 −20.15%，单次结果不能代表种子间的波动。

### 查看已发布的模型决策

每次运行的 `model_decisions.jsonl` 按调用顺序列出模型决策。比如 `data/runs/D4-A/seed_42/` 中有 52 条记录，`source` 和 `line` 指向该目录下的原日志及行号。17 次运行共 797 次联合采集与选点、49 次结构潜力估计、34 次结构提案或停止决策。

这些记录保留了程序从模型回复中读取的字段。原实验没有随包保存完整请求及回复原文，无法用这些决策逐字回放模型。复算已发布成绩只需上面的 `summarize.py`。

## 运行新实验

下面以 D4-A 为例。设置环境变量 `POWERAGENT_API_KEY` 和 `POWERAGENT_BASE_URL`。接口需支持实验所用的模型和 Responses 请求。首次运行会产生模型调用费用。

```bash
python -m pip install -r requirements.txt mujoco
python run.py D4-A --seed 42
```

默认模型为 `gpt-6.1-terra`，推理强度 `xhigh`、温度 0、请求档位 `fast`。更换模型可设置 `POWERAGENT_MODEL`。内层每 3 步合并调用一次 A1/A2，初始设计 5 点，候选池基数 256，短名单 6 点。仿真或数据依赖按所选任务准备。

| 任务 | 需要的环境或输入 |
|---|---|
| D1-A / D1-B | 将 `ngspice` 加入 PATH。发布实验使用通用器件模型 |
| D2-A | 安装 `pandas lightgbm psutil`，把 NOMAD 2018 竞赛目录放在 `MLEBENCH_DATA_DIR` 下 |
| D3-A / D3-B | 安装 `jahs-bench`，让 `POWERAGENT_JAHS_DIR` 指向含 `assembled_surrogates` 的目录 |
| D4-A / D4-B | 安装 `mujoco` |
| D5-A / D5-B | 安装 `pybamm casadi` |

### 缓存与离线回放

`cache/D4-A/seed_42/responses.jsonl` 逐条保存请求、回复正文、解析结果、用量和实际服务档位。`outputs/D4-A/seed_42/llm_audit.jsonl` 按本次调用顺序标明是否命中缓存。`run_summary.json` 的 `cache_hits` 统计本地复用次数，`cached_tokens` 是服务端报告的输入缓存量。

```bash
python run.py D4-A --seed 42 --replay --output outputs_replay
```

回放时保持模型、接口主机、任务、种子、预算和仿真环境一致。程序重新执行仿真，只有请求内容与参数一致才会复用回复。`--replay` 无需密钥，遇到未命中会停止。去掉 `--replay` 后，仅缺失的请求会访问模型。保留原 `--cache`，换一个空的 `--output` 目录即可接着使用已有回复。缓存包含完整提示词，默认仅保存在本地。

每次历史运行的 `run_summary.json` 保留了当时的 `provenance` 和 `llm_runtime`。本次整理将优化逻辑直接合入源码，实验数据沿用原始测量值。不同仿真环境或模型回复可能改变搜索轨迹。
