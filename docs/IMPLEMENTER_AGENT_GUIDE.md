# 后续实现 Agent 指导与验收框架

日期：2026-10-28。角色分工：本轮负责框架、接口约束和验收指导；接手 Agent 负责具体代码、测试与真实运行。本文不表示这些新增任务已实现，也不自动启动子 Agent、训练或下载。

## 1. 接手基线与工作清单

执行前先展示本次准备处理的任务块，按用户指示推进。用户对本指南的委托不等于授权所有远期实验、付费 API、模型下载或新训练。

- [ ] A：核对共享记忆、冻结版本、其他 Agent 的修改和活跃任务。
- [ ] B：实现独立的 GPU 等待与非训练实验启动器，CPU 测试通过。
- [ ] C：实现离线证据审计入口和对应测试。
- [ ] D：创建新快照，等待整卡空闲，完成真实模型闭环测试并归档。
- [ ] E：修复实际失败并复验，通过后再扩展同协议对照实验。
- [ ] F：输出完成/未完成清单、命令和共享交接。

当前明确事实：

| 项目 | 已有基线 | 接手时处理 |
|---|---|---|
| P0 | `experiments/reproduction/p0-20261028-final`，11 组合、11 独立 test 源，full SHA256 | 保留；变化后另建快照 |
| 模型选择 | Identifier e011 按 validation CE；Assessor e007 按 validation MAE，bf16 推理 | 不随最新 epoch 自动切换 |
| P1 代码 | 候选路由、FPS、配置覆盖/重载、错误报告、重规划、分母已修复 | 复用，按实际失败局部修正 |
| CPU 回归 | 223 passed / 21 第三方弃用警告 | 历史证据，新代码须重新验证 |
| 真实 P1 | 尚未完成；此前 8 卡有计算进程 | 重新查询，不沿用旧 PID 或占用判断 |
| 复现边界 | 本地 REDS/FineVD/InternLM3/offline-router 代理协议 | 不宣称论文严格复现、质量提升或 GPT-4o/RAG 效果 |

先读取共享记忆 `handoff:agentic-video-p0-p1-20261028` 与本指南对应交接。旧 `docs/NONTRAINING_AGENT_HANDOFF.md` 是 10 月 17 日历史，发生冲突时以更新的实际代码、报告和共享交接为准。不得停止、重配或接管其他 Agent 的训练/watch 进程。

## 2. 复用的系统结构

```text
prepare_reproduction.py -> manifest / config / protocol / snapshot
                                     |
                  [待实现] 独立 GPU 等待启动器
                                     |
run_experiments.py -> 每案例 run_baseline.py -> Identifier / Router / Assessor / tools
                                     |
                     results.jsonl / summary / case reports
                                     |
                 reproduction.acceptance（已有基础验收）
                                     |
                   [待实现] 离线深度审计 -> 验收报告
```

| 文件 | 职责与修改边界 |
|---|---|
| `src/baseline/reproduction.py` | freeze/verify/基础 acceptance；保持兼容，新增字段需版本化 |
| `scripts/data/prepare_reproduction.py` | 复用确定性案例选择和 test 源隔离；不要按推理结果挑案例 |
| `scripts/run/run_experiments.py` | 唯一批量执行入口；保留 `--snapshot`，`--device` 只控制 metrics |
| `src/baseline/experiments.py` | 子进程、逐案例报告、聚合；已拒绝覆盖输出目录 |
| `src/baseline/orchestrator/loop.py` | 候选评分/复检/接受/回滚/重规划；仅在失败证据指向这里时改 |
| `src/baseline/tools/local.py`、`video_models.py` | 工具输入输出和时间约定，不重写模型算法 |
| `scripts/gpu/gpu_watch_launch_assessor.py` | 其他任务的训练 watcher，本任务不修改、不复用其训练启动行为 |

## 3. A：版本与运行前检查

1. `memory_list` 后显式读取最新相关 handoff；核对其他 Agent 是否已完成本文某块。
2. 查看 AGENTS.md、CLAUDE.md 和 `docs/REPRODUCTION_P0_P1.md`；查询 GPU 计算进程。
3. 原始 P0 快照 SHA256 为 `efb965083b9ff96e429e67a90ccd6b2ec22bd248e801bd74364e8c4389bbef68`；readiness 见 `experiments/reproduction/p1-readiness-20261028.json`。这是历史基线，不替代当前 verify。
4. 改动 scripts/src/configs 等已冻结文件后，必须创建新目录，例如 `p0-20261028-agent2-v1`。不要改写 final 快照，也不要跳过校验。
5. 当前 fingerprint 校验已有文件，不能假定它能发现冻结后新加的所有文件。新增启动器/审计脚本后须重新 freeze，确保新文件实际进入 snapshot。
6. 记录差异表：文件、原因、测试、对协议有无影响；不保存凭据或完整环境变量值。

A 完成条件：明确本轮基线与待办；无重复实现，无他人任务干扰。

## 4. B：GPU 等待与实验启动器（需要写代码）

建议新增 `scripts/gpu/wait_for_gpu_and_run_reproduction.py`；名字及以下参数为设计建议，当前尚不存在。优先使用标准库；复用主入口，不复制实验循环。

建议接口：`--manifest PATH --config PATH --snapshot PATH --output PATH --variants reflection --poll 30 --idle-confirmations 2 --dry-run`，可选 `--gpu-uuid UUID --max-wait-seconds N`。用参数数组调用子进程，不拼 shell 命令，不接收任意 shell 注入字符串。

必须行为：

- 使用 nvidia-smi 查询 GPU UUID 和 compute-apps；查询失败或输出无法解析时拒绝启动并记录原因，不能当作空闲。
- 候选卡必须无任何计算进程。连续两次空闲检查只是减少竞态；启动前仍须再查，并说明不能保证跨用户原子预留。作业内部锁只防本项目重复启动。
- 通过 `CUDA_VISIBLE_DEVICES=<UUID>` 限定整卡；检查配置中的逻辑设备与单可见卡一致，拒绝引用不可见 `cuda:1` 等设置。
- 完整 snapshot verify 在模型启动前执行；哈希完成后再检查空闲，避免长时间哈希期间卡已被使用。
- 空闲等待期间不加载模型、不占显存、不触发训练。dry-run 只展示计划和选择理由，不启动模型。
- 输出持久化 `launch.json`（命令、UUID、时间、快照哈希、退出码）和 GPU 采样 JSONL；不要预先创建 run_experiments 的 output 目录，元数据放相邻的独立 launcher 目录。
- 没有卡就保持等待；用户中断时正常清理自己启动的子进程，绝不按 GPU 杀进程。超时只记录资源阻塞，不能算实验成功。
- 遵守 CLAUDE.md：训练或超过半小时的测试涉及显存 >24G、5分钟滑窗利用率 >25% 的要求。记录本作业进程和卡级指标，不把他人的占用冒充本作业合规。达不到时报告/暂停自己的长任务，不用 dummy allocation 或无效计算凑数，不擅自拼入训练任务。

CPU 测试：无卡、全占用、查询失败、卡短暂空闲后被占、确认次数、UUID过滤、dry-run不启动、snapshot失效、输出目录冲突、中断及进程归属。通过依赖注入 fake clock/query/process，不让测试真实 sleep 或触碰 GPU。

## 5. C：离线证据审计（需要写代码）

建议新增 `scripts/eval/audit_reproduction_run.py` 和可复用小模块/函数；不要仅凭主脚本 exit=0 判成功，也不要直接改变既有 acceptance 语义。

建议接口：`--run-dir PATH --manifest PATH --snapshot PATH --output PATH`。只读实验目录，不加载模型。输出结构至少包含 `schema_version`、`run_integrity`、`execution_coverage`、`metric_coverage`、`limitations`、`evidence_paths`、`quality_validated:false`、`paper_comparable:false`。

审计规则：

1. 逐个核对预期 `(variant, case_id)` 与实际 records：缺失、重复、额外case都报告；检查记录路径存在且属于本次run。
2. 检查 snapshot/manifest/config 的关系、有效 router/backend/候选列表、模型路径及运行模式。对 CLI overlays（llm、assessor/identifier-config、tools、rounds）建立实际生效配置指纹；现有 `--snapshot` 并不自动证明所有覆盖参数也属于原协议。
3. 每案例报告 complete/incomplete/error/no-op、returncode、pending_tasks、有效六指标与分母；指标须有限，不能仅检查 output_metrics 键存在。保留所有失败，缺失指标不能填0。
4. 多候选须同一 case、round、task 中至少两个不同 tool、有效有限 assessment.raw_score；重复一条 trial 不能充数。检查选中者确为当轮有效候选最高 MOS，沿用既有平分规则。
5. accepted 必须有关联 Identifier 复检及对应任务判定；用 case/trial/transition 路径给证据，不要求每个样本都触发所有分支。
6. rollback / rescheduled 分别报告；校验可用的 prior/new plan、恢复前后帧数和 FPS。生产日志缺必要字段时添加兼容性的观测字段及测试；缺证据先报 unknown，不能推断通过。
7. 插帧逐案例检查实际输入FPS、整数倍率k、输出FPS与 `(N-1)*k+1`，比较实际媒体/metadata和密集GT端点；不静默resize或重采样以通过。
8. 运行完整性、真实分支覆盖、质量结论三个维度分开。自然运行未出现 rollback 时写 not_observed，引用CPU分支测试；不得改阈值、伪造模型判断去凑正式通过。固定任务诊断必须独立协议/输出。

CPU 测试包括：空目录、缺/重复case、伪 complete、非有限指标、不同task假多候选、同tool重复、选错MOS、缺复检、缺回滚证据、时序错误、正常记录。测试数据是fixture，不可标记为真实模型结果。

## 6. D：真实 GPU 验证（先运行，按证据决定是否修代码）

B/C 修改后生成包含新代码的新快照。先用确定性的 `--max-samples 1` 运行工程 smoke（必须标明subset），再使用同一新快照跑完整11案例。smoke与正式输出分开；不依据 smoke 质量重挑正式样本。

正式不使用 `--tools` 缩减候选，不用 constant_shift 替代，不把 FineVQ 混入固定 InternLM e007 协议；需要对照时另建协议。Router 默认改为 online（`benchmark_standard*.yaml` 的 `system.router: deepseek_custom`，backend 由 pipeline 配置的 `selected_llm_backend` 选择，当前为 `myds` 中转站）。需要确定性、无网络对照时显式设回 `offline`；两种协议的结果不可直接比较，切换后要重新冻结协议。消融 runner 仍强制 offline，以保持 A/B/C/D/E 的公平性。

完整产物：protocol、launch与监测、results.jsonl、summary.json、execution_acceptance.json、离线audit、逐case pipeline.log/summary/report/result_frames。保留原始失败，重试用新输出目录，记录父运行和失败原因。

P1 的验收结论须分别列出：

- 工程完整性：所有预期案例有记录，状态/退出码一致，无未解释的缺失报告或指标。
- 核心真实路径：模型模式、同轮同任务多候选MOS排序、Identifier复检、至少一个真实accepted有证据。
- 分支覆盖：真实rollback/reschedule/插帧是否观察到；没观察到继续列待办，不把CPU通过冒充真实路径。
- 恢复质量：独立列指标与有效分母；当前11案例不足以证明总体提升，也不与论文表格直接比高低。

任何一项失败，都交付诊断和局部修复计划，不删除失败案例或降低验收标准。

## 7. E：P1 后的扩展框架（本轮仅规划）

先完成 D 的结论，再按用户指示进入下列任务，不一口气启动全部实验。

| 顺序 | 工作 | 必要产物/边界 |
|---|---|---|
| E1 | 同协议 linear / reflection 对照 | 相同 manifest、模型、工具、预算和指标；按 `(case, variant)` 配对，报告共同有效子集与各自完成率 |
| E2 | 有效配置与公平计时 | 已有 pipeline_seconds/metrics_seconds/timing 优先复用；补充冷启动/模型加载/工具/反思耗时，明确CPU指标是否计入总时间 |
| E3 | Router与检索对照 | 先确认真实backend与实际检索调用；offline 的 full/no_retrieval 可能不构成有效RAG对照，不能只凭variant名归因 |
| E4 | 扩大独立测试与双/三退化 | 预先固定多源/严重度方案和隔离，确保真的有三退化组合；重新冻结；不得看结果后选样 |
| E5 | 论文特定协议/指标 | MoA-VD/OOT、Res-VQ及正确方向跨域、TOPIQ、Random/Expert/Reverse/search；先核查资产与论文定义，再单列设计 |

现有 ABLATIONS 仅为 linear/reflection/full/no_retrieval/no_rollback/no_reschedule；Random/Expert/Reverse/search 不是现有CLI选项，不能直接给不存在的命令。FineVD→KoNViD 不等于论文 Res-VQ→FineVD；模型官方资产无法取得时保留替代声明。训练、付费API、下载另按用户指示执行。

## 8. 现有可执行命令模板

下列是已有入口，B/C 设计中的新增命令要实现并通过 `--help`/CPU测试后才能作为可执行命令交付。所有命令在项目根目录执行。

```bash
# 只检查资源
nvidia-smi --query-gpu=index,uuid,memory.used,memory.total,utilization.gpu --format=csv,noheader
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader

# 验证原基线；若代码已变化，预期可能失败，应创建新快照
/data1/rrj/conda_envs/agentic_video/bin/python -B scripts/data/prepare_reproduction.py \
  --verify experiments/reproduction/p0-20261028-final/snapshot.json

# 新代码冻结：目录必须尚不存在
PYTHONDONTWRITEBYTECODE=1 /data1/rrj/conda_envs/agentic_video/bin/python -B \
  scripts/data/prepare_reproduction.py --output experiments/reproduction/p0-20261028-agent2-v1 --hash-assets

# 运行前检查；此命令不加载模型
PYTHONDONTWRITEBYTECODE=1 /data1/rrj/conda_envs/agentic_video/bin/python -B scripts/run/run_experiments.py \
  --manifest experiments/reproduction/p0-20261028-agent2-v1/manifest.json \
  --config experiments/reproduction/p0-20261028-agent2-v1/config.yaml \
  --snapshot experiments/reproduction/p0-20261028-agent2-v1/snapshot.json \
  --variants reflection --output experiments/reproduction/p1-agent2-v1 --plan-only

# 仅在确认整卡空闲并满足资源规则后运行；替换UUID，不照抄占位符
CUDA_VISIBLE_DEVICES='<idle-gpu-uuid>' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
/data1/rrj/conda_envs/agentic_video/bin/python -u -B scripts/run/run_experiments.py \
  --manifest experiments/reproduction/p0-20261028-agent2-v1/manifest.json \
  --config experiments/reproduction/p0-20261028-agent2-v1/config.yaml \
  --snapshot experiments/reproduction/p0-20261028-agent2-v1/snapshot.json \
  --variants reflection --output experiments/reproduction/p1-agent2-v1 --device cpu --timeout 1800
```

## 9. 每块完成后的交付格式

- 任务编号、改动文件、设计与实际偏差。
- 实际命令、退出码、测试数量、日志和报告路径；标注CPU fixture/真实模型。
- 当前快照与生效配置指纹；是否改变测试选择/模型/阈值。
- 完成项、失败项、资源阻塞、下一步；状态只用实际证据支撑。
- 更新 `docs/IMPLEMENTATION_STATUS.md` 的最新区和共享handoff，不把历史段落当当前结论。

可直接发给接手 Agent：

> 请先读 AGENTS.md、CLAUDE.md、docs/IMPLEMENTER_AGENT_GUIDE.md 和 docs/REPRODUCTION_P0_P1.md，读取共享记忆 handoff:agentic-video-p0-p1-20261028 与 handoff:agentic-video-implementer-guide-20261028。先核对其他 Agent 的修改并展示 A–F 清单，再按用户指示执行。优先做 B/C 的非训练代码和CPU测试，然后重新冻结并等待空闲整卡执行 D。保留固定 e011/e007、候选与独立 test 协议，不干扰已有训练/watch，不启动新训练。每块给命令、报告和共享交接；GPU未跑或分支未覆盖必须如实保留待办。E仅为后续规划。
