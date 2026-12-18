# 共享记忆快照（2026-12-11）

本文件把共享记忆（MCP `shared-memory`）中与**当前主线**相关的条目落盘，便于离线阅读与随代码备份。
条目按主题归并，原文保留在共享记忆里；这里只摘录结论、路径与命令。**不是**逐字复制。

---

## 一、当前状态（截至 2026-12-11）

- 阶段一（闭环缺陷 A–D）已完成：`paper_strict` 与 `engineering` 双协议、oracle 累计/边际归因、几何协议 `gt_geometry_v1`、CLI 退出码契约。回归 223 passed。
- 局部复原模块：A–J 组配置、镜头边界、共享工具预算、跨窗协调、自动切镜、自适应分段、窄带修复均已实现。
- 12-06 REDS temporal v2 冻结对照（62 test 例，CPU 代理 + offline + linear）：C→E 初始调度 373→91（−75.6%），工具 306→306，画质/接缝 0 差异；E→F 有限配对 +0.479 dB、接缝 +0.0029，Identifier 373→921。
- 12-09 MOAVD-REDS 系列实验另有产物（`experiments/local-restoration-moavd-reds*`）。
- **结论边界**：上述数字是受控代理结果，不能外推真实模型质量、在线请求量或 Token 成本。

## 二、局部复原模块的关键设计（不可静默改动）

| 项 | 语义 |
|---|---|
| `planning_scope` | `global`（全片一次计划）/ `local`（逐窗诊断+规划）/ `state_change`（复用直到内容变化） |
| core/halo | 工具读 core+halo；诊断、评分、复检、回退比较**只读 core** |
| 镜头 | `shot_boundaries` 半开区间；core 不跨镜；halo 在切镜处截断；不从像素推断切镜 |
| 预算 | `max_tool_calls` 全片共享，真实调用前扣减；失败计入；缓存/无候选/空计划不计；耗尽 → `budget_exhausted`、pending、incomplete、不写失败缓存 |
| state_change | 只记录 Router 校验过的计划；干净窗清参考、零 Router；`None`=调度、`[]`=干净 |
| severity 口径 | `severity_direction: up`（默认，只升触发）/ `both`（绝对差）；`level_delta` 有符号 + `level_direction` |
| Router 证据 | `state_change.router_context: true` 才把 `plan_state` 传入初始 schedule，且只在该次调用内有效 |
| 成本口径 | `summary.cost.router_schedule_calls` / `router_reschedule_calls`；benchmark 的 `tool_calls` **不含失败调用** |

## 三、当前默认配置（2026-12 变更）

- Router 默认 **online**：`configs/benchmark_standard*.yaml` 的 `system.router: deepseek_custom`；需要确定性对照时显式 `offline`，两者结果不可合并。
- 后端注册表 `configs/llm_backends.yaml`：`myds`（deepseek 中转，默认）、`gpt`（OpenAI）、`gpt_relay`（ai98pro 中转）、`deepseek`/`glm`/`zhipu`/`minimax`。
- 选择方式：pipeline 顶层 `selected_llm_backend`，或 `scripts/run/run_baseline.py --llm <alias>`。
- 消融 runner 仍强制 `offline`（A–J 公平对照）。

## 四、连通性与实测

| 端点 | 结果 |
|---|---|
| `api.daapsaak.top/v1`（myds） | models 200；`deepseek-v4.1-flash` 路由请求 7.3s，plan 正确 |
| `ai98pro.xyz/v1`（gpt_relay） | models 200（13 个模型）；`gpt-6-sol` 请求 8.3s，plan 正确 |
| 旧配置错误 | `gpt_relay.base_url` 曾指向 daapsaak（401 INVALID_API_KEY）→ 已改回 ai98pro |

注意：`src/llm/custom_api.py` 对非 200 重试 5 次、指数退避，host/key 配错时表现为长时间无输出（看似卡住）。

## 五、测试环境的两处外部损坏（2026-12-11 已修）

1. `scripts/` 重组为 `data/eval/gpu/maintenance/run/train` 子目录 → 42 个文件中的脚本引用已重定向；13 个历史蓝图脚本名无对应文件（未改）。
2. identifier 数据集 v1 → v2：`experiments/identifier-*/epoch-*/training.json` 记录的 v1 路径已不存在。修复为"记录路径失效时回退到 test manifest 同级的 train/val"，并把旧路径写入 protocol 的 `manifest_fallbacks`；显式 `train_manifest:` 仍优先。

## 六、复现命令（当前有效路径）

```bash
PY=/data1/rrj/conda_envs/agentic_video/bin/python
ENV="PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2"

# 局部模块 + 闭环契约 + 标准套件
env $ENV $PY -B -m pytest -q -p no:cacheprovider \
  tests/test_local_restoration.py tests/test_closed_loop_protocol.py \
  tests/test_closed_loop_policy.py tests/test_standard_benchmark.py

# 后端注册表
env $ENV $PY -B -m pytest -q -p no:cacheprovider tests/test_llm_backends.py

# 消融（CPU 代理）
$PY -B scripts/data/prepare_geometry_dataset.py --help
$PY -B scripts/run/run_local_restoration_ablation.py --help

# 冻结对照复跑（输出目录须不存在）
env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  $PY -B -u experiments/local-restoration-reds-temporal-v2-20261206/run.py \
  --suite ablation --jobs 6 --output experiments/reds-temporal-v2-ablation-rerun
```

## 七、备份位置

- 代码+配置：`/data0/rrj/backups/agentic-video/agentic-video-code-20261211.tar.gz`
- 实验记录：`/data0/rrj/backups/agentic-video/experiments-manifests/*.tar.gz`
- 未备份（非代码）：`experiments/*/work` 帧产物、`data/benchmark`、`external/`、checkpoints。

## 八、待办（按交接顺序）

1. 真实成本日志：后端 HTTP 尝试数、有 usage 的响应数、Token；多窗/多片去重。
2. 多等级 CPU 消融：val 校准分档后冻结 test；四组固定窗规划对照（C / 任务集触发 / 任务集+严重度旧 prompt / 同触发+结构化 prompt）。
3. 同预算配对新入口 + 真实模型验收（作者授权后）。
4. 报告需单列：单任务触发但顺序未变、触发带宽与实际调用差。

---

*生成时间：2026-12-11。与 `handoff:local-restoration-router-context-done-20261211` 同步。*
