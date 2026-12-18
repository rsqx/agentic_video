# 非训练任务交接指导清单

更新时间：2026-10-17。供下一个 agent 按顺序执行；状态为交接时快照，执行前须重新核实共享记忆、文件和进程。

**当前进度：§1.1 / §1.2 / §1.4 / §2 / §5 已完成；§1.3 仍被外部资产阻塞；§3、§4 尚未开始。**

## 约束与执行方式

- **默认不启动训练、续训、反向传播或参数更新测试。** `decision:agentic-video-training-paused` 已于 2026-10-17 被用户明确指令覆盖**仅一次**：Identifier 正式训练正在卡 0 运行（PID 201253，`configs/train_identifier_reds236.yaml`，输出 `experiments/identifier-qwen-reds236-run1`）。该授权不延伸到任何其他训练；Assessor 及其他训练仍须新的明确指令。数据生成完成本身仍不得触发训练。
- 开始前调用共享记忆 `memory_list`，显式读取相关 handoff，尤其 `handoff:agentic-video-nontraining-execution`、`note:correction-agentic-video-audit-2026-10-16` 和 `note:audit-correction-2026-10-16`。后两条审计仍有旧计数，最终以实际报告为准。
- 当前用户已授权剩余非训练任务。先展示分块清单，再按以下顺序推进；每块结束同步结果和共享记忆，给出实际运行命令。
- 不直接修改共享 `external/` 仓库或原始 checkpoint；必要的上游补丁在临时副本实施。GPU 先检查空闲情况，以 UUID 选择，不停止他人进程。
- 新报告使用独立输出目录；保留失败记录。资源或下载阻塞可明确记录后继续独立任务。
- 仓库：`/data1/rrj/code/agentic_video`；主 Python：`/data1/rrj/conda_envs/agentic_video/bin/python`。

## 已有成果与证据

| 项目 | 当前状态与证据 |
|---|---|
| 既有非训练回归 | 178 passed、9 deselected；`docs/PRIORITY1_VALIDATION.md`。不覆盖本轮新代码 |
| 工具真实推理 | **39 个唯一工具，39 available / 0 unavailable / 0 missing**；`experiments/nontraining/tool-probes-merged/summary.json`。不代表增强质量已验证 |
| 最近通过工具 | RealBasicVSR、FastLLVE、RVRT 一致性探针均已 available（见 §1.1 / §1.2 / §1.4） |
| 六项指标 | `experiments/priority-run/metrics-smoke.json` 已有真实计算 |
| FastLLVE | **✅ 已完成**：IALUT 扩展编译安装、`indoor.pth` strict 加载、生产路径四种边界通过（§1.2） |
| RealBasicVSR | **✅ 已完成**：官方 EMA generator 严格加载，真实多帧 4 倍推理与四种边界通过（§1.1） |
| 完整闭环 | Qwen 真推理成功，但 `experiments/nontraining/e2e-reflection-gpu7/summary.json` 为 incomplete，FineVQ 未在该闭环调用；**§3 尚未开始** |
| 实验与审计入口 | 已实现，但新增部分尚未回归，不要重新从零实现（§4） |
| 正式 Identifier 数据 | **✅ 已验收**：236 源 / 10620 样本 / 全量解码，正式与严格审计均 accepted（§2）；训练已于 2026-10-17 启动 |

## 1. 补齐剩余工具验证

### 1.1 RealBasicVSR（需要配置修改）

- [x] 检查 `configs/baseline_p0.yaml` 的 `toolbox.models.realbasicvsr`。
- [x] checkpoint 切换到 `/data0/rrj/checkpoints/realbasicvsr/RealBasicVSR_x4_generator_ema.pth`。
- [x] 移除该项 `state_key: state_dict` 和 `state_prefix: generator_ema.`，提取文件已剥离两者；保留 strict 加载。
- [x] 保持使用环境内官方 MMEditing 的 `RealBasicVSRNet`、`architecture_from_environment: true` 及整段视频输入，避免退回会构建训练组件的原始 CLI。
- [x] 真实多帧推理检查输出数量、4 倍空间尺寸、帧顺序及有限数值。

**已完成 2026-10-17。** 5 帧 70×94 → 280×376（4 倍），帧序保持、数值有限；48×64 / 20×20 / 单帧 70×94 / 64×64 四种边界通过。证据：`experiments/nontraining/realbasicvsr-verify/`。同时修复 `restore_video` 对 <64px 片段无 padding 直接推理导致 `basicvsr_net.py:118` 断言崩溃的生产缺陷。

提取工具为 `scripts/data/extract_tool_weights.py`，已经执行成功，无需重复生成或覆盖。原始 checkpoint 保留不动。提取文件 SHA256：

```text
6558fa536046c5c405b8c33e3575b49b4ed501cc0b7d6c3452c937eeb8cbfe44
```

### 1.2 FastLLVE（已有代码，需验证／修复）

- [x] 检查 `src/baseline/tools/video_models.py::restore_fastllve`、`local.py` 和 YAML。
- [x] 已安装到 rainmamba 环境的 IALUT 扩展先检查 import，无需再次构建。
- [x] 实测 BCTHW 输入，取官方返回 tuple 的最终去噪输出 `[1]`，恢复 BTCHW；检查短视频、单帧复制、padding/cropping。
- [x] 特别检查五维 tensor 的 `F.pad(..., mode="replicate")` 与当前四元素 padding 是否兼容；若失败，改为正确的五维 padding 或展平帧后 pad。
- [x] 真实 checkpoint 严格加载，输出帧数、尺寸和有限数值正确；添加必要边界回归。
- [x] 上游 `backbone_name` 初始化错误仅在临时源码副本修复，不更改共享 checkout。

**已完成 2026-10-17。** 修复三处：5D `F.pad` 先 flatten 到 4D；单帧 `AdaptiveAvgPool3d` 时间轴为空，适配器 expand 到 2 帧后裁回；`pad_multiple` 8→32 并新增 `probe_size: 70` 使 padding 路径真正被执行。`indoor.pth` strict 加载 11,106,848 参数。生产路径四种边界（70×94×5f / 96×96×3f / 70×94×1f / 48×64×3f）通过；探针 `tool-probes-fastllve`、`tool-probes-fastllve-pad` 均 available。

构建入口：`scripts/train/install_fastllve_extension.py`。成功 wheel：

```text
/data1/rrj/conda_envs/.agentic-video-wheels/fastllve/ialut-1.0.0-cp310-cp310-linux_x86_64.whl
SHA256 887f075387dd9ac589a49f6999d5e7a81981971b415c470deb09fb8dc6136673
```

### 1.3 RainSynAll100（外部资产阻塞）

- [ ] `/data0/rrj/checkpoints/rainmamba/RainSynAll100.pth` 为截断文件（旧记录 138739712 bytes），先复核。
- [ ] 官方权重 Drive ID：`1ZepKftAvBVh3OPK2D01pXqnOeKY0XAbC`；不要误用 README 后段的数据集链接。
- [ ] 若可获取，下载为独立 `.part` 文件，安全加载／严格模型匹配通过后才替换；失败则记录来源与原因，继续其他任务。

验证命令模板（先将 GPU UUID 和新输出目录替换为实际值）：

```bash
nvidia-smi --query-gpu=index,uuid,memory.free --format=csv,noheader
CUDA_VISIBLE_DEVICES='<空闲 GPU UUID>' PYTHONDONTWRITEBYTECODE=1 \
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
/data1/rrj/conda_envs/agentic_video/bin/python -u -B scripts/eval/probe_toolbox.py \
  --output experiments/nontraining/tool-probes-next --tools realbasicvsr fastllve --timeout 300
```

### 1.4 RVRT 探针与生产配置一致性（需要代码）

- [x] `scripts/eval/probe_toolbox.py` 目前对非 SR RVRT 强制 256 输入并覆盖 `tile=[0,0,0]`，可能掩盖实际配置的失败。
- [x] 检查生产路径的输入下限、padding/cropping 和 tile 参数；在适配器或配置中正确解决，不能只靠探针覆盖。
- [x] 探针保留真实运行参数；若确有输入限制，报告明确声明。检查输出 count、scale、FPS，而非只确认不报错。
- [x] 合并每工具最新结果，按唯一 tool name 统计；不要再使用“45 个唯一工具”的旧数字。

**已完成 2026-10-17。** 15/15 tile/输入下限矩阵与预测一致（`experiments/nontraining/rvrt-tile-consistency/matrix.v2.repaired.jsonl`）；9/9 生产配置探针检查帧数、`size × scale`、FPS（`tool-probes-rvrt-consistency/`）。探针已移除 `size=256` 与 `tile=[0,0,0]` 覆盖。合并结果为 **39 configured / 39 available / 0 unavailable / 0 missing**（`tool-probes-merged/summary.json`）。

## 2. 修复数据审计并验收正式数据（需要代码）

修改位置：`src/baseline/data_audit.py`、`scripts/eval/audit_identifier_data.py`；参考 `degradations.py` 和 `identifier_data.py`，复用现有测试生成小样本的方法。

- [x] 当前 decoded shape 直接与 `clean_resize.output_hw` 比较，对 lowres/blur_lowres 会误报。按实际 operations、severity、downsample_factor 以及合成代码的取整规则推导尺寸。
- [x] 检查同一 source 的不同 `source_clip` 是否重叠；同一 clip 的多个退化样本是正常的，去重 clip 后再检测。
- [x] 完整性不能只从已存在样本反推严重程度，否则整档缺失也会通过。优先使用 protocol 显式 severities；旧正式生成进程没有该字段时，采用可验证的兼容依据或显式审计参数，无法确认时报告限制，不能猜测通过。
- [x] 覆盖缺文件、坏帧、重复 case、缺 severity、源跨 split 泄漏、片段重叠、低 FPS retained_indices 和密集 GT 端点。
- [x] `decode=none/controls` 与 `decode=all` 的验收范围区分清楚；不能将局部解码称为全量解码验收。清理未使用 import。
- [x] 复查 `experiments/priority-run/identifier-data.log` 和正式数据目录；生成期间只有 sources.json、末尾才发布 protocol 和 manifests，缺清单时不得判 ready。
- [x] 完成后核实源数、split 隔离、每源案例数与预计总数（236 × 45 = 10620，以最终协议为准）；REDS 000/011/015/020 排除情况一并核实。

**已完成 2026-10-17。** 正式与严格审计均 `ready=true, accepted=true, errors=0, limitations=[]`；`sources=236, aliases=0, clips=236, checked=10620, decoded=10620`；`severities_basis="recipe default confirmed by total count"`、`complete_decode=true`、`source_verification="all sources"`、`counts={train:8550,val:1035,test:1035}`。证据：`experiments/nontraining/formal-data-audit.json` 与 `formal-data-audit-strict.json`。

正式验收命令（先完成审计修复）：

```bash
PYTHONDONTWRITEBYTECODE=1 \
/data1/rrj/conda_envs/agentic_video/bin/python -u -B scripts/eval/audit_identifier_data.py \
  --dataset /data0/rrj/datasets/agentic-video-identifier-reds-v1 \
  --decode all --verify-sources \
  --output experiments/nontraining/formal-data-audit.json
```

验收不触发训练。合成数据是明确标注的 synthetic proxy，不声称等同论文 MoA-VD 精确配方。

## 3. 跑通真实闭环（需要时序对齐代码与验证）

相关文件：`src/baseline/experiments.py`、`orchestrator/loop.py`、`tools/video_models.py`、`scripts/data/prepare_experiment_manifest.py`、`scripts/run/run_experiments.py`。

- [ ] 先读失败报告；旧噪声样本被 Qwen 判为低 FPS，限制候选只有去噪工具，因此 no_candidates，不是完整闭环成功。
- [ ] 从独立 test split 选小案例；现有 `data/identifier-smoke` 的 lowfps medium 可先做工程 smoke，不能作为正式质量结论。
- [ ] smoke 中原视频 24 FPS、掉帧后 6 FPS，需 4 倍插帧；GIMM 默认 `n_interp: 8` 会不匹配。实现或显式配置合理倍率；如自动推导，明确目标 FPS 的来源，不应在真实部署偷偷依赖 GT。
- [ ] 维持时间跨度和密集 GT 端点：通常 N 个输入、倍率 k 对应 `(N-1)*k+1` 帧；检查项目具体约定。禁止静默拉伸或随意截断以通过指标。
- [ ] 给 Qwen 实际判定的任务保留有效工具候选；不篡改 Qwen 结果冒充真实识别。若固定任务做隔离诊断，报告明确标记。
- [ ] 使用真实 Qwen、真实工具、独立 FineVQ 与 Identifier 复检，保存候选 MOS、执行耗时、接受/回滚原因和失败状态。
- [ ] `archive/legacy-configs-20261211/assessor_finevq_dual_gpu.yaml`（原 `configs/` 下，已归档）可用于第二张可见 GPU；注意 CUDA 逻辑编号。模型配置分别决定 agent/tool device，CLI `--device` 仅为指标设备。
- [ ] 真实闭环至少证明候选执行、FineVQ 调用和复检走通；不得为了完成清单强求增强必然改善。接受和回滚分支另用确定性回归覆盖。

准备 smoke manifest 的命令：

```bash
PYTHONDONTWRITEBYTECODE=1 \
/data1/rrj/conda_envs/agentic_video/bin/python -B scripts/data/prepare_experiment_manifest.py \
  --dataset data/identifier-smoke --split test --cases lowfps --max-samples 1 \
  --output experiments/nontraining/e2e-lowfps-manifest-next
```

先用 `scripts/run/run_experiments.py --help` 和 `--plan-only` 核对计划，再运行。可用 `--offline-router` 单独排除外部路由 API 故障，但须记录，不能称为真实在线 Router 验证。严格 FPS/count 对齐默认保留。

## 4. 回归与批量实验（已有入口，需补测试）

- [ ] 补必要测试：架构 import 隔离、GridDehaze fallback、严格 checkpoint/prefix、FastLLVE 视频布局和 padding、审计合法与失败案例、manifest 时序端点、实验失败聚合和有效样本分母。
- [ ] 不重复实现已有实验 runner。先审查 `experiments.py` 的超时清理、耗时、六指标、输入基线与 delta、macro aggregation 和消融配置是否实际生效。
- [ ] 定向测试通过后执行非训练项目回归，沿用 `docs/PRIORITY1_VALIDATION.md` 的 9 项排除命令；新增测试也不得执行 backward/更新参数。
- [ ] 完整闭环通过后，再在独立测试集上安排至少 10 段批量实验及消融；先检查代码中 `ABLATIONS` 的实际名称，公平使用相同视频、随机种子和参数。
- [ ] 正式数据尚未完成时可先验收 runner，保留批量实验待办；smoke 子集不能称为正式复现结果。

## 5. 依赖、文档和共享记忆收尾

- [x] 同步 `requirements/video-legacy.txt`、相应 constraints/snapshots：本轮新增 basicsr 1.4.2、mmedit 0.16.0、future 1.0.0、av 17.1.0、tb-nightly 2.21.0a20251023，以实际环境为准。
- [x] 检查 tensorboard/tb-nightly 重叠，不盲目卸载共享文件；运行各环境适用的依赖检查，明确工具环境隔离。
- [x] 在 rainmamba 依赖／profile／文档中记录 FastLLVE 的 IALUT 构建方法、CUDA 版本和 wheel SHA256。现有 profile 的 extensions 仅指 RainMamba 安装器，需说明 FastLLVE 的额外安装步骤。
- [x] 更新 `docs/DEPENDENCIES.md`、`docs/IMPLEMENTATION_STATUS.md`，区分代码完成、真实推理通过、完整闭环通过和质量评估通过。
- [x] 更新本清单勾选状态和共享 `handoff:agentic-video-nontraining-execution`，写明实际命令、报告路径、唯一工具数、新回归结果和阻塞项。

**已完成 2026-10-17。** 实际改动：

- `requirements/video-legacy.txt`：新增 `mmedit==0.16.0`、`basicsr==1.4.2`、`av==17.1.0`、`future==1.0.0`、`tb-nightly==2.21.0a20251023`，并把 `tensorboard` 固定为 `2.21.0`；注释说明两者文件冲突的成因与处理。
- `environments/constraints/video-legacy.txt`：同步上述 5 项，日期改为 2026-10-17。
- `environments/snapshots/video-legacy.json`：重新生成，`declared_versions` 26 项、`packages` 61 项、`errors=[]`、`warnings=[]`，7 项检查全部 ok。因当时 8 张 GPU 均有他人进程，`--cuda` 未重跑，`checks.cuda` 沿用 2026-10-16 的结果并写入 `cuda_carried_over` 字段标注来源。
- **tb-nightly / tensorboard 重叠**：两者各自声明 **526 个 `tensorboard/` 文件，重叠 526/526**，无独占文件；磁盘实际生效版本是 `tb-nightly 2.21.0a20251023`。根源是 `basicsr 1.4.2 → tb-nightly`、`mmedit 0.16.0 → tensorboard`，同时安装必然覆盖。`pip check` 通过（pip 不查文件级冲突）。**不得卸载任何一个**，否则会删掉共享目录。
- **FastLLVE IALUT**：`environments/profiles.yaml` 的 rainmamba 段新增 `fastllve_extension`（installer、CUDA 12.1、arch 8.9、wheel 路径与 SHA256）；`requirements/rainmamba-extensions.txt` 追加构建说明（注释，不进入 pip 解析）；`docs/DEPENDENCIES.md` 新增“FastLLVE 的 IALUT 扩展”小节。
- `docs/DEPENDENCIES.md`：更新日期、video-legacy 版本表、新增 tb-nightly/tensorboard 兼容说明、补 FastLLVE IALUT 构建段、把“45 个工具”改为 39。
- `docs/IMPLEMENTATION_STATUS.md`：把 45/45 与 44 个 `ready_unverified` 改为 39/39 available；把“暂不训练”改为当前训练状态；补充 §1.1/§1.2/§1.4/§2 的完成记录，并区分“真实推理通过”与“质量评估通过”。

复现命令：

```bash
cd /data1/rrj/code/agentic_video
PYTHONDONTWRITEBYTECODE=1 /data1/rrj/conda_envs/video-legacy/bin/python -B \
  scripts/maintenance/check_environment.py --profile video-legacy \
  --cuda-home /data1/rrj/conda_envs/cuda118-build --imports \
  --snapshot environments/snapshots/video-legacy.json
```

## 接手完成后的交付

1. 修改文件及目的；新增代码的测试证据。
2. 39 个唯一工具的最新合并结果；未通过项及外部原因。
3. 至少一段真实 Qwen → 工具 → FineVQ → Identifier 复检的完整执行记录。
4. 正式数据验收报告，或尚未生成完的准确进度。
5. 批量实验／消融结果，或明确的资源、数据阻塞；不以 smoke 冒充正式结果。
6. 依赖与文档同步；训练仅按用户 2026-10-17 的明确授权执行了 Identifier 一次，其余训练保持暂停。
