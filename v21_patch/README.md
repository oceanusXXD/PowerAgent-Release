# PowerAgent-v2.1 (`PLMABO-v2.1`) 独立补丁

本目录在不修改冻结版 `code/`（`v5.1`）源码的前提下，通过运行时猴子补丁注入 6 项通用改进：

1. **自动对数空间变换**：当参数满足 `lower > 0` 且 `upper / lower >= 15` 时，自动在 log 空间拟合 GP、LHS 采样与去重。
2. **GP ARD 多起点优化**：`n_restarts_optimizer >= 2` 降低核超参陷入局部极值的风险。
3. **自适应可行率锐化 + 紧凑信任域 / 坐标轴探测**：当近 15 步可行率 `< 0.55` 时将可行概率项平方，配合 `(0.03, 0.09, 0.20)` 信任域、单维轴向步与边界探测。
4. **GP 门控 `Hybrid-A2` 直接提案（0 额外 LLM 调用）**：在现有合并后的 `A1+A2` 调用里附带可选 `direct_params`，仅在满足可行概率阈值时采纳。
5. **跨拓扑共享参数热启动**：新拓扑初始 5 点中最多 2 点从历史更优拓扑的共享参数映射而来。
6. **智能预算分配**：早期 `T1` 停滞止损、按维度缩放 `n_brief`（上限 42）、亚军 20 步冲刺与精调 25 步停滞退出。

## 快速运行

```bash
# 1) 运行离线单元测试（无需 API key）
python test_v2_patch.py

# 2) 单任务运行（需配置 OPENAI_BASE_URL / OPENAI_API_KEY）
python v21_job_one.py '{"domain_id":"D4-A_robogrammar_steps","suite_root":".","output_root":"./out_v21","seed":42,"budget":150}'
```
