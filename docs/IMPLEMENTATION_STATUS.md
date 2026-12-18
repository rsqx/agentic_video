# Baseline 实现状态

更新日期：2026-11-19。2026-10-17 条目保留为历史记录；[BASELINE_PLAN.md](BASELINE_PLAN.md) 保留早期研究规划，不作为已完成清单。

## 2026-11-19：冻结双协议 + per-trial 无损候选帧

本轮只做代码与 CPU 验证：**未训练、未下载、未启动 GPU 实验**。定向回归 **99 passed, 360.50 s**；含模型加载的更大定向集 **137 passed, 1952.12 s**。

### 1. paper_strict / engineering 双协议

`loop._resolve_protocol()` 在构造期解析一次，必须是两者之一：

| 协议 | 核验范围 | best 恢复 | Ai 验收 |
|---|---|---|---|
| `paper_strict` | 只核验 SelectBest 的 1 个候选 | 强制关闭；显式 `true` 直接报错 | 必须 `identifier` |
| `engineering`（默认） | 按 Aa 排序逐一核验直到通过 | 保留（同协议严格增益） | `identifier` 或 legacy `assessor` |

- 配置：`configs/moa_vr.yaml` 的 `router.protocol: engineering`；基准可用 `system.closed_loop_protocol` 覆盖。
- 记录：每例 summary 新增 `closed_loop_protocol`；`_policy_record` 新增 `protocol` 并记录解析后的 `rollback_recovers_best`。
- `paper_strict` 下未被核验的候选不写入 `failed_cache`（它们没有失败，只是没被尝试）。
- 原因：逐候选核验与 best 恢复都是本地扩展，论文 Algorithm 1 只核 SelectBest；两者收益不能记在论文方法上。

### 2. per-trial 无损候选帧 + sha256

- `loop._save_candidate_frames()`：开启 `inference.save_intermediates` 时，把每个工具的**自身输出**写成 `work/candidates/round_<n>_<task>_<tool>.npz`（`np.savez_compressed`，uint8，无损），trial 记录 `{path, sha256, frame_count, dtype}`。
- `scripts/eval/tool_oracle.py`：`_candidate_frames` 解析相对路径并**校验 sha256**；匹配才打分，缺失/被改动报 unavailable，不估算。`_score` 支持 `.npz`；`trial_gt_available` 由 `trial_gt_scored > 0` 计算。
- 这修正了此前“开 `save_intermediates` 就能补 per-trial GT”的错误说法：旧实现只写 `round_N_before.npz`（round 的**输入**）。
- 局限：只覆盖 MOS 质量分支；旧 run 无候选帧，必须重跑才能得到 per-trial GT。

### 3. SR / VFI 独立评测协议（2026-11-19）

`gt_composite_v1` 继续拒绝 `low resolution` / `low frame rate`（严格 PSNR 会被 resize/retiming 吸收）。本轮新增**独立协议**，不改 v1：

- `src/baseline/benchmark/geometry_protocols.py`：协议 `gt_geometry_v1`，`sr → gt_sr_v1`、`vfi → gt_vfi_v1`。
  - SR：输入仅空间下采样（帧数/FPS 不变），GT 保持目标尺寸；medium 参数阶梯的 downsample factor = 4。
  - VFI：输入仅抽帧（FPS 降低），GT 保持稠密并**裁到最后一个保留帧**。原因：`synthesize_video` 丢弃尾部不完整区间；GT 若保留全片，稠密输出端点永远无法严格对齐。
  - `prepare()` 写 `manifest.jsonl` / `protocol.json`，行内记录 `retained_step`、`frame_span_seconds`/`input_span_seconds` 与 `pixel_digest_gt`/`pixel_digest_input`，并拒绝重复源名、空 kind/severity、`frames<2`、`fps<=0`、裁剪后 `<16`。
  - `audit_dataset()` 三层校验：字段完整性、行内交叉不变量（SR 两轴缩放一致且确实下采样、时间跨度不变；VFI 输入 FPS 必须低于 GT、保留索引递增唯一且步长与 FPS 比一致、端点/计数/像素身份一致）、像素摘要与 GT 保留帧比对；协议页脚的 `same_resolution/same_fps/kinds/counts` 也参与校验。
- `src/baseline/benchmark/geometry_scoring.py`：
  - 输出必须回到 GT 几何（帧数/尺寸/FPS 全等），否则抛 `ValueError`——**协议违规不是低分**。
  - 输入侧基线显式对齐并记录方式：SR → `bicubic_upscale`；VFI 默认 → `linear_interpolation`（保留帧之间确定性线性插值，覆盖全部 GT 帧，`coverage=1.0`），`baseline="retained"` 仍可用并记录覆盖率（如 4/13）。两种口径都与稠密输出在同一时间轴上评分。
- `scripts/data/prepare_geometry_dataset.py`：`--plan-only` / `--verify` / `--score-case --output-frames`。失败语义是契约的一部分：`--verify` 在 `ready=false` 时退出码 **2**，审计未通过时拒绝 `--score-case`；构建期的 `GeometryProtocolError` 同样退出 2；成功退出 0。
- 测试 `tests/test_geometry_protocol.py`（12）：SR 只改空间轴、VFI 只改时间轴、审计抓出被篡改声明、SR 基线为显式双三次上采样、VFI 保留帧口径与稠密插值口径、输出未回目标几何时拒绝打分、交叉字段自相矛盾被拒、输入像素被替换被拒、prepare 拒绝重复源名/非法请求、CLI 干净数据集退出 0、审计失败退出 2、审计失败时 `--score-case` 被阻止、批量构建器从已审计数据集取几何 case。
- **已接入 `system.run()` 批量套件**：`build_cases` 识别 `dataset.geometry_manifest`（与 `manifest`/`gt_sources` 三选一，不混用）；`cases_from_geometry_manifest` 先审计再建 case，逐 case 带 `geometry_spec` 与 `same_resolution/same_fps`；`score_pair(..., geometry=...)` 委托 `score_geometry_pair`；`dataset_block` 按 case 汇总几何标志；`_sha_of_case` 纳入 `geometry_spec`，resume 不会把两种几何的 case 当成同一份输入。
- 回归：定向 **46 passed**；阶段一全量 CPU 回归（9 个测试文件）**213 passed, 190.62 s**。

### 4. 阶段一闭环协议缺陷修复（2026-11-20）

按 `handoff:agentic-video-acceptance-review-20261120` 的四个 P1 缺陷逐项处理：

- **A 严格协议约束**：新增 `src/baseline/orchestrator/protocol_policy.py`，`loop._resolve_protocol` 与 `system._policy_record` 共用同一解析器。`paper_strict` 下拒绝 `acceptance != identifier`、`execution_mode: linear`、`with_rollback: false`、`rollback_recovers_best: true`、非 video-MOS Assessor（会走 legacy band-only 路径），并保留 `with_reschedule: true`（Ar 重排是 Algorithm 1 第 5 步，关闭它即不是同一算法；显式关闭会被拒绝）；解析结果写入 `protocol_resolution`。任何一侧都不再私自归一。
- **B oracle 边际归因**：`loop._save_round_snapshot` 把 `round_N_before.npz` 连同 sha256/帧数/尺寸/FPS/state_version 记录到该轮每个 trial 的 `round_before`；`tool_oracle._attribution` 分离 `cumulative_delta`（对流水线原始输入）与 `marginal_delta`（对该轮输入快照），快照先验摘要再评分，缺失/哈希不符/几何不一致各自给出原因，不跨几何做同分母相减。回归样例 10→20→18：累计 +8、边际 −2。
- **C 几何审计**：见第 3 节，已补交叉不变量、像素摘要与 prepare 限制。
- **D CLI 失败语义**：见第 3 节，`--verify` 未通过退出 2，且阻止 `--score-case`。

**定向测试**：`test_closed_loop_protocol.py` 12 项、`test_geometry_protocol.py` 12 项、`test_tool_oracle.py` 22 项，合计 46 passed。
**全量回归**：9 个测试文件 **213 passed, 190.62 s**。

### 测试

新增 `tests/test_closed_loop_protocol.py`（12）：默认 engineering、未知协议构造期失败、paper_strict 拒绝 `rollback_recovers_best`、paper_strict 要求 Ai 验收、paper_strict 只核 1 个候选（次选保持 `scored` 且无 `verification`）、候选帧落盘 + sha256 校验、`_policy_record` 记录 paper_strict。

### 尚未完成

- GPU 对照（在线 Router / `sample_stride` 8→4 / 消融阶梯）：等空闲卡。
- 独立测试源扩样：未开始（SR/VFI 单独协议已完成并接入批量套件）。
- 全量 80 例重跑以取得 per-trial GT：未启动。

## 2026-11-03（第二轮）：80 例重审 + 触发阈值 + Ai 验收 + 证据驱动的 best 恢复

本轮只做代码与 CPU 验证：**未训练、未下载、未启动 GPU 实验**。全量 CPU 回归 **701 passed, 129.18 s**。

### 0. 80 例重审：结论与先前报告不一致的三处

用 `scripts/eval/audit_closed_loop.py` 直接从 `cases.jsonl` 与每例 `summary.json` 重算，
不读 markdown 结论。

**失败结构是四类，不是"33 incomplete，25 个 rain"：**

| 类 | n | 含义 |
|---|---|---|
| `all_tasks_completed` | 29 | 每个计划任务都被接受 |
| `agenda_but_no_acceptance` | 21 | 工具跑了，没有一个通过验收 |
| `agenda_empty` | 18 | Identifier 什么都没路由，**根本没问工具** |
| `partially_completed` | 12 | 接受了一部分，还剩 pending |

**这四类的共同原因是不同的修复**，合并统计会让人以为一个改动能同时解决。

**三处与先前结论不符：**

1. **`no_op` 口径**：`system.py:468` 的 `no_op` 是 `initial_plan == []`（agenda 空），
   不是"trials 全 error"。18 例确认是 agenda 空。
2. **18 例 no-op 的归因**：逐例核对 `summary.evaluations`（Identifier 的原始判级）后，
   18 例中 **13 例** 的目标退化被判定为 `low`（低于 `>=medium` 门槛），
   **5 例** 被判为 `very low`（`car-race_blur_000`、`salsa_haze_000`、
   `slackline_noise_000`、`rollercoaster_haze+compression_001`、
   `car-race_blur+compression_003`）。降低门槛只能救前 13 例。
   "18 例都是判级问题"这个说法不成立。
3. **`decision_source` 覆盖**：62 个有 severity 记录的 case 里，只有 **2 个**
   （`golf_compression_000`、`gym_dark_000`，16:07/16:10 写入）缺该字段；
   二者早于 `loop.py` 的修改时间（16:18）。其余记录都有。**不存在"大量 legacy 记录"需要推断**。
   审计脚本据此把 `scored` 类 trial 标为 `no_decision`，而不是 `unknown(legacy)`——
   未进入验收的候选本来就没有判定，把它算作"缺失"会虚增不可靠记录。

**其余计数：**

- 逐像素等于输入：**20**（18 例 agenda 空 + 2 例工具跑过但回退）
- PSNR 持平（|Δ|≤0.05 dB）：**22**
- 拒绝按任务：deraining 29、denoising 7、brightening 2、motion deblurring 1、
  video_decompression 1
- **84/84 条进入验收的 trial 的 `decision_source` 都是 `identifier`**：
  full80 的 MOS 分支确实用 Identifier 验收。先前"把 rejection 归因于 Assessor"
  在这批数据上**是错的**——Assessor 只负责排序。

### 1. 触发阈值可配置（`router.trigger_level`）

原实现有两道都等于 2 的门，且**聚合层会先丢掉 `low` 票**，
所以只改 `_eval_to_agenda` 的门槛不会有任何效果。本轮：

- `_aggregate_eval` 只排除**最低档**（表示不存在），不再丢弃 `low`；
- `_eval_to_agenda` 用 `trigger_level` 判是否入列，默认 `medium`（历史策略）；
- 最低档永远不能作为 `trigger_level`（构造时即报错）；
- 在 `ThreeAgentLoop.__init__` 解析一次，拼错在构造期暴露。

按 full80 的 Identifier 判级离线重算：`low` 触发可让 **13/18** 的 no-op 例进入路由，
另外 5 例仍不会被触发（它们被判 `very low`）。

### 2. 统一 Ai 验收（`router.acceptance`）

- `"identifier"`（默认）：Assessor 只排序，Identifier 判定目标退化是否消除。
- `"assessor"`：legacy 兼容模式，显式标注，不是默认。

**候选按 Aa 排序后逐一 Ai 核验**，不再"最高分失败就放弃"。
核验异常记 `verification_error`，**fail closed**，继续试下一个候选。
full80 共 86 个 round，其中 **85 个 round 有 ≥2 个工具候选，却只有 1 个被核验**
（58 个 round 里 ≥2 个候选已被打分、其余候选连分都没有）。这是真实损失面：
次选从未被核查，首选失败即整轮失败。

### 3. best 恢复改为证据驱动

旧的 `rollback_recovers_best` 保留"本轮得分最好的被拒输出"，
**从未与输入比较**。本轮改为 `_recovery_decision`：

候选替换 snapshot 需同时满足：

1. 与基线**同一评价协议**（同 agent、同词表、同判据）；
2. 在同一协议下**严格更优**且超过 `recovery_min_gain`（默认 1 级）；
3. 策略允许恢复。

基线由 `_score_snapshot` 在**候选所用同一个 agent** 上测量（不是另选一个），
否则两个数字看着可比、实际不可比。基线测量失败 → 保持 snapshot（失败不能变成放行）。

transition 记录 `baseline`（含 severity、score、protocol、帧数、FPS）与
`recovered`（同结构）；**恢复后任务仍然 pending**，不进 `completed_tasks`。
`recover_best` 与 `rollback` 在 `metrics` 里分别计数。

**明确的能力边界**：Identifier 的等级下降是"目标退化"的证据，
Assessor 的分档下降是无参考偏好。**两者都不是 PSNR 改善的证明**。

### 4. 离线工具 oracle（`scripts/eval/tool_oracle.py`）

- 只用已有记录 + GT，CPU 可跑；**GT 只在离线评估进程里**，不回流到在线排序/验收。
- 已有 full80 **没有保存逐工具候选帧**（loop 只存 per-round snapshot，
  且需 `save_intermediates`），所以 **per-trial GT 度量不可得**，
  脚本如实报 `candidate_frames_not_recorded`，**不估算、不摊派**。
- 可给的是 case 级：最终输出相对输入的 GT 变化与 better/tie/worse。
- 阈值必须显式（PSNR 0.05 / SSIM 0.0005 / LPIPS 0.0005），避免舍入噪声造出"改善"。

### 5. 新增/修改的测试

新增 `tests/test_closed_loop_policy.py`（15 个），覆盖验收要求的全部项：
`low` 触发、`medium` 默认、clean 不误触发、最低档不可作阈值、
拼写错误构造期失败、Ai 决定验收、首选被拒后次选通过、全部更差时保留基线、
核验异常不受理、恢复后 pending/FPS 一致、跨协议不比较、必须严格增益、可关闭恢复。

修改的既有测试都对应**行为变更**（旧断言写的是旧行为）：
`test_pipeline.py`（3 个）、`test_video_tasks.py`（1 个）、
`test_priority_regressions.py`（1 个）、`test_internlm_assessor.py`（1 个改为新契约 + 1 个新增）。

### 行为变更提示

- **被拒 round 默认回到 snapshot**，除非候选在**同一协议**下证明更优。
  这与上一轮 C 块（无条件保留本轮最好）相反，上一轮的行为是错的。
- `router.acceptance: assessor` 可复现旧验收；`rollback_recovers_best: false` 可关恢复。
- 历史 full80 结果不能与新结果直接对比：验收与恢复语义都变了。

### 尚未完成（本轮未做）

- **GPU 对照实验**：按要求 CPU 验证通过后才排期，本轮未启动。
- **per-trial GT 度量**：需要一次保存候选帧的重跑。

### 4b. 离线 oracle 的实跑结果（复用已存指标，未重算）

`cases.jsonl` 里已经存了每例 input/output 相对 GT 的指标，重算只是把同样的数再算一遍。
`scripts/eval/tool_oracle.py` 因此默认读取已存值，`--rescore` 供存疑时才用
（`metric_source: {stored_metrics: 80}`）。产物落在 run 目录：
`tool_oracle.json` / `tool_oracle.md`。

**case 级 GT 判定（最终输出 vs 它自己的输入）**：improved 31 / tie 20 /
mixed 18 / regressed 11。

**三项请求的表的 case 级形式**，并按"最终帧来自哪条路径"归因（每例只进一个桶）：

| finding | n | 机制 |
|---|---|---|
| `improved_but_not_accepted` | 11 | 8 例全靠"被拒候选被保留"，3 例 accepted+保留 |
| `worse_than_input_after_acceptance` | 3 | 3 例全部来自 **accepted** 的 dehazing |
| `metric_conflict_after_acceptance` | 6 | 6 例全部 accepted |
| `no_improvement` | 20 | 18 例 agenda 空（没跑 round）+ 2 例跑过但 `rollback` 回原帧 |

三条结论：

1. **11 例"GT 变好却没被验收"里 8 例是旧 `recover_best` 救回来的**。
   这说明旧的"保留本轮最好"并非全错——它能捞到真改善，但它**没有证据、
   也没有拒绝规则**，所以同一机制下不可能区分"捞对"和"捞错"。新的恢复规则
   要求同协议下严格增益，正是为了保留这个收益而去掉那个风险。
2. **3 例 GT 变差都出自被接受的 dehazing**，不是 rain 工具。
   `man-bike_haze_000` −4.61 dB、`giant-slalom_dark+haze+compression_002` −6.53 dB、
   `monkeys-trees_compression+haze+noise_002` −2.42 dB。这些是**验收判错**，
   不是排序判错——Assessor 排序无关紧要，Identifier 说"haze 没了"而 GT 说画面更差。

   **旧 `recover_best` 的净效果可以量化**：21 例"工具跑了但没被验收"的 case 里
   19 例最终帧来自 `recover_best`，GT ΔPSNR 均值 **+0.86 dB**、中位数 +0.36、
   范围 [−1.45, +5.17]（对照：回退到 snapshot 则全部为 0.000）。
   全部 32 例走到 `recover_best` 的 case 均值 **+1.85 dB**。
   净值为正，但**分散度大且下界为负**——这正是"没有证据规则"的含义：
   它整体上占了便宜，却无法逐例判断哪次保留是对的。
3. **6 例指标冲突**（PSNR 升但 LPIPS 升，或反之）。无参考门没有跨指标权衡能力，
   这是方法本身的限制，不能记成"回归"。

**重要口径限制**：18 例 no-op 的 GT 判定**全部是 tie，ΔPSNR 恰好 0.000**。
这是因为输出逐像素等于输入，**不是因为 oracle 证明工具帮不上忙**——没有工具跑过。
其中 5 例连 `low` 触发都救不了（Identifier 判 `very low`），
它们是否可修仍然未知，需要单独的工具可行性实验才能回答。

PSNR 低于输入的共 **13 例**：3 例全接受且判定 regressed（上表）、
3 例全接受且判定 mixed、7 例仍有 pending（部分任务没被接受，最终帧是中途状态）。
完整列表在 `tool_oracle.md`。**这些都不是工具级上限**：
单步 oracle 不是多步组合恢复的上限。

### 5. 报告重整（原任务 5）

`reporting.py` 与 `run_standard_tests.py report` 已改：

- **test-only 为主结果**（20 例 / 4 源），val（12/4）、train（48/16）标为诊断，
  另给"全部 80 例池化（诊断）"。三个池**各有自己的分母与 CI**。
- 新增分层：`operation_count`（1/2/3）、`rain`（rain/no_rain），
  与已有的 geometry/recipe/severity/cell/combo_seen 并列。
- 新增"均值掩盖的案例"表：no-op（18）、pending（33）、严重负增益（8，阈值 −1 dB，逐例列 id）。
- 新增 **Closed-loop policy** 段：本批数据早于字段，如实报 `not_recorded`，
  不给一个推断出的策略。同一 run 出现两个策略时报 `mixed` 且说明不可归因。
- `provenance.json` 增加 `code.sha256`（`src/baseline/**/*.py` 的 tree hash），
  每个 case 记录写 `closed_loop_policy`（trigger/acceptance/recovery 解析后的实值），
  protocol 里也记一份。**换代码再 resume 现在会被 `_check_drift` 拒绝。**
- `report` 命令对 system 套件改为**从 `cases.jsonl` 重算**，而不是回放
  `metrics.json` 那天的分析结果——否则新段落永远进不了报告。

注意：full80 的 `provenance.json` 是旧代码写的，**没有 code 指纹**，
它跨了自己的 `loop.py` 修改，这一点无法回溯补上，只能在报告里标注。

### 6. 消融阶梯（`baseline.experiments.POLICY_LADDER`）

按用户要求"依次对照，避免一次改完无法归因"：

| variant | trigger | acceptance | recovery |
|---|---|---|---|
| `policy_legacy_aa` | medium | assessor | off |
| `policy_trigger_low` | low | assessor | off |
| `policy_ai_acceptance` | low | identifier | off |
| `policy_recovery` | low | identifier | on |

测试 `test_policy_ladder_changes_exactly_one_knob_per_rung` 保证每级只动一个开关
（为此 `recovery_min_gain` 放在 base 里，即使 inert）。四个 variant 都注册进
`ABLATIONS`，可直接 `run_experiments.py --variants policy_*`。

### 本轮测试

- 全量 CPU 回归：**701 passed, 21 warnings, 129.18 s**。
- 新增 `tests/test_tool_oracle.py`（15）：tie band、低阈值不算改善、
  pending 才算"未被验收"、部分接受不给结论、mixed 不记成 regressed、
  机制互斥且求和等于表大小、per-trial 如实不可得、缺 cases.jsonl 直接失败、
  存值复用与 `--rescore`、manifest 相对路径解析。
- 新增报告契约 7 项 + 阶梯 3 项。

## 2026-11-03：判定字段拆分 + best-so-far 恢复（A/B/C 块）

来源：`handoff:agentic-video-improvement-guidance-20261102`。本轮完成 A（字段拆分）、
B（边界测试）、C（best-so-far），未动训练、未跑 GPU、未下载。

### A. Ai 判定与 Aa 分数不再共用一个字段

历史问题：`trial["severity"]` 在三个执行分支里是三个不同东西——
MOS 分支是 **Identifier** 的定向复核（`loop.py:279`），legacy IQA 分支是 **Assessor**
的质量分档（`loop.py:145`），linear 分支又是 Assessor（`loop.py:326`）。
现场证据（`cats-car_dark+haze+compression_medium_002` / mapnet）：`trial.severity = very low`
（Identifier）与 `assessment.severity = high`（Assessor, raw=35.75）并存。

新增两个字段（`loop._decision_fields`）：

| 字段 | 含义 |
|---|---|
| `decision_source` | `"identifier"` 或 `"assessor_quality_band"` |
| `identifier_severity` | Identifier 的判定；非 Ai 决策时为 `None`（不复制 Assessor 值） |

`severity` 保持历史值与含义，旧 summary 仍可读。`audit._candidate_review` 对缺失
`decision_source` 的旧记录按"有无 Identifier 复核证据"推断，不会默认成 `identifier`。
`experience._quality` 不再把 Assessor 分档写进 `severity`，改为 `assessor_band`。

### B. `quality_to_severity` 改名并补边界回归

新增 `iqa.quality_band()`，`quality_to_severity` 保留为别名。docstring 明确：返回值是
**质量分档，不是退化诊断**，不能当作 Ai 判定。边界固定为五等分，`very low` 仅质量 >80
才成立（80 本身是 `low`）。新增 22 个参数化测试覆盖每个边界、半开区间、
以及现场值 `35.75/35.8 → high`。

### C. 失败时恢复 best-so-far，而非全量回滚

`router.rollback_recovers_best`（默认 `True`）：
- 拒绝后保留本轮在该 snapshot 上最好的候选，transition 记为 `recover_best`，
  并记录 `recovered: {tool, round, task, severity, assessor_band}`；
- 设为 `False` 时回到历史的 `rollback` 语义（恢复原始 snapshot）；
- **best 只在本轮同一 snapshot 内比较**，不跨轮携带（跨快照的分数不可比）。

`audit._transition_review` 认识到 `recover_best`：不要求 frame count 与 before 相同
（工具可能改帧数），但要求必须带 `recovered` 记录，否则报
`recover_best_evidence_missing`。`benchmark/system.py` 单独统计 `recoveries`，
不并入 `rollbacks`——两者留下的视频不同。

### 验收

全套 CPU **658 passed**（新增 26 个测试）。改动文件：`iqa.py`、`orchestrator/loop.py`、
`audit.py`、`experience.py`、`benchmark/system.py`、`tests/{test_p0,test_pipeline,
test_video_tasks,test_priority_regressions}.py`。

**行为变更提示：** 默认配置下，被拒绝的 round 现在会保留工具输出而不是回到原始帧。
历史结果不可与新结果逐字节对比；需要旧语义时设 `router.rollback_recovers_best: false`。

## 2026-11-02：Identifier 把复合退化判成"过小" —— 已定位并修复

`gt_composite_v1` 上 noise/blur 被判 `low`（低于 agenda 阈值 `medium`），闭环不调工具。

**根因是训练/服务的退化顺序不一致，不是模型弱、也不是数据集标错：**
- 训练（`baseline/data/identifier.py:115-133`）先 area resize 到 `max_side=512` 再退化；
- 数据集在原生 854×480 上退化；
- Qwen 处理器随后把两者都降到 224×420，降采样把在 854 尺度加的高频噪声平均掉。

实测残留噪声 σ（同 seed、同参数，经真实 `smart_resize`）：noise 8.85 → 6.04、blur 7.81 → 5.50、
compression 5.97 → 4.43；dark/haze/rain 几乎不变（低频/全局，不受降采样影响）。
6.04 正好落在模型自己训练阶梯的 `low`（5.9）上——**模型相对其训练分布的判断是对的**。
模型在自身 held-out 上 exact match 1.00，进一步排除"模型太弱"。

**否决的修法：提高 `max_pixels`。** 100352→275000 能让单例触发，但破坏训练分布精度：
200 例 held-out 上 exact 1.000 → 0.940，noise active acc 1.000 → 0.806。

**采纳的修法：数据侧 `--max-side 512`**（`gt_dataset.py` 新增 `max_side` / `_resize_clean`）。
先 resize 后退化，几何与 `baseline.data.identifier` 完全一致（854×480 → 280×512）。
协议新增 `max_side` 与 `degradation_order`；默认 `None` 保持 v1 原生行为逐字节不变；
`_verify_written`、审计、`_resume_problems`、manifest/metadata 全部跟随。

**效果（60 例 train+val，同模型同预算同 case 集）：** 触发 47/60 → **59/60**；
逐退化检出 50.0% → **70.8%**；**单退化 6 类全部 100% 检出**。

**剩余局限（不是回归）：** 漏检集中在 3-op 复合（compression 单例 4/4 但复合 1/19）。
这是 Identifier 在多种退化并存时的固有能力边界，与分辨率无关（提高像素预算也修不好）。
不计入本次数据构造缺陷，需单独评估/训练。

**闭环验证（12 例）：诊断明显改善，端到端质量未定。**

agenda 非空 7/12 → **12/12**，逐 op 召回 37.5% → **62.5%**，误报仍为 0。
但 ΣΔPSNR +14.391 → +1.468，**这组数字支撑不了任何端到端结论**：
12 例只覆盖 4 个 source，`cats-car_haze+blur_medium_001` 一个 case 就贡献 +10.563
（占 ΣΔ 的 73%）；去掉它之后是 3.828 vs 1.468，而修复后 source-cluster 均值
ΔPSNR 为 +0.122，**95% CI [−0.398, 0.577] 跨 0**。所以既不能说变好，也不能说变差。

一个自然的解释是"修复前验收误放行"，但两条证据不支持：
(1) 同一工具同一评测逻辑，after 判定从 `very low` 跳到 `high`，更像分布外推而非"看得更准"；
(2) 修复后逐 op 与真值（全为 medium）比较，exact match 反从 5/24 降到 **4/24**，
误差从"单向低估 12 处"变成"双向抖动（偏低 9、偏高 9）"。
**修复把系统性低估换成了双向抖动，这不是"更准"。**

要定论必须做**工具级 GT-PSNR 对比（绕过 Identifier 验收）**并扩到
`test_seen_combo` + `test_unseen_combo` 全部 case；12 例不够。
详见 report.md 第 6、7 节。

**实验卫生提示：** 跑闭环时不要在父进程设 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments`，
`video-legacy` 环境的 torch 2.0 不认该选项，会让 DSTNet 全家族 + mapnet 全部
`Unrecognized CachingAllocator option` 失败。`partial12-gtc-ms512b` 因此作废。

详见 [experiments/nontraining/identifier-pixel-budget/report.md](../experiments/nontraining/identifier-pixel-budget/report.md)。

## 2026-10-31：六阶段 baseline 优化 —— 阶段一/二完成

本轮授权范围：**不启动训练、不下载模型或数据、不改变现有 checkpoint 的标签语义**。

### 阶段一：无 GT 真实视频评测（完成）

- `src/baseline/evaluation.py` 重写：`reference` 可选；无参考时只算 MANIQA / CLIP-IQA / MUSIQ，全参考指标记 `not_applicable`（`None` + 状态），既不是 0，也不拿输入冒充 GT。新增 `metric_status`、`metrics_computed`、`not_applicable`、`metric_denominators`。
- `src/baseline/experiments.py`：manifest `gt` 可选；`aggregate` 新增 `by_reference_mode`（按 present/absent 各自记分母）与三个独立计数 `inference_succeeded` / `tasks_completed` / `metrics_computed`。
- `scripts/{eval_metrics,prepare_experiment_manifest}.py`：`--gt` 可选、`--no-reference`。
- `tests/test_no_reference_evaluation.py`（15）。

### 阶段二：指标体系（完成）

**新增 `src/baseline/iqa_metrics.py`（MOS 指标唯一实现）**
- MAE / RMSE / SRCC / KRCC(tau-b，手写，不引入 scipy 作为核心依赖) / 线性 PLCC；可选 `plcc_nonlinear`，**独立命名**，附带 `plcc_nonlinear_status` / `_beta` / `_curve`。
- 退化输入返回 `None` + 明确状态（`too_few_samples` / `constant_input` / `fit_failed`），**从不静默返回 0**；非常量但非有限值直接 `ValueError`。
- `src/baseline/training/assessor.py` 与 `scripts/eval/evaluate_finevq_dataset.py` 都改为委托该模块，杜绝第二份实现。
- **checkpoint 选择规则不变**：`validation_criterion()` 仍只读 `mos_mae`，有回归测试锁定。

**非线性 PLCC 的拟合协议（重要更正）**
- 最初实现把曲线写成 `b1+(b2-b1)/(1+exp(-(x-b3)/|b4|))^|b5|`，并在 docstring 里标称 pyiqa 风格。**那是错的**：pyiqa 的 5 参数形式是 `b1*(0.5-1/(1+exp(b2*(x-b3))))+b4*x+b5`（含线性项，来自 DBCNN），其 4 参数形式才是单调 VQEG logistic。
- 现按 pyiqa `pyiqa/metrics/correlation_coefficient.py::fit_curve` 逐字转写两条曲线，默认 `logistic_4params`（与 pyiqa 默认一致），`--nonlinear-curve` 可切换。**逐值对照通过**：4 参数 `|Δ|=8.88e-16`、5 参数 `|Δ|=2e-10` 量级，属机器精度。
- 因为我们把 `maxfev` 从 pyiqa 的 1000 提到 20000，在 pyiqa 自身不收敛的样本上我们仍能给出结果（12 个种子里 pyiqa 只收敛 1 个）。**这是鲁棒性差异，不是数值口径差异**，测试里用 skip 区分。
- 曲线单调但不一定递增，因此**反向预测在映射后也能得高分**；`plcc_nonlinear` 不得当作带符号的 `plcc` 使用，有测试锁定。

**TOPIQ 可配置化（`src/baseline/iqa.py`）**
- 新增 `OPTIONAL_METRICS` 白名单（`topiq_nr` 无参考 / `topiq_fr` 全参考），每项声明 pyiqa 变体名、论文出处、方向、权重文件名。pyiqa 注册 10 个 TOPIQ 变体且不可互换，故**拒绝笼统的 `topiq`**。
- `metric_spec()`：未知名字 → `ValueError`；已知但权重缺失 → `MissingWeightsError`（点名文件与论文），绝不静默跳过或用别的指标替代。
- `metrics_for()` 区分两种情况：全参考 extra 在无参考运行里本来就不可能算，降级为 `not_applicable`（否则混合 manifest 会整轮失败）；而无参考 extra 缺权重仍必须报错。`score_media` 在解码任何帧之前先做该校验。
- `scripts/run/run_experiments.py` 与 `scripts/eval/eval_metrics.py` 新增 `--extra-metrics`，并把实际请求写进 protocol / plan。

**测试**：新增 `tests/test_iqa_metrics.py`（20）、`tests/test_optional_metrics.py`（9）；扩充 `tests/test_assessor_training.py`。
- 定向：32 passed（iqa + optional）
- 全量 CPU 回归：**406 passed / 21 warnings / 45.54 s**（阶段一基线 376）

**未验证 / 兼容性**
- **TOPIQ 数值未验证**：`/data1/rrj/torch_cache/hub/pyiqa` 只有 `ckpt_koniq10k.pt` / LPIPS / musiq，`topiq_nr.pth`、`topiq_fr.pth` 不存在，本轮禁止下载。已验证的只有「配置正确 + 缺权重时明确报错 + 混合 manifest 正确降级」这三条路径。
- 新增字段全部为增量，旧 GT 实验行为不变；`plcc_nonlinear` 默认不出现，不改变既有报告口径。
- **CPU 测试通过不代表 GPU 指标数值已验证。**

运行命令：
```
PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  /data1/rrj/conda_envs/agentic_video/bin/python -B -m pytest tests -p no:cacheprovider \
  --basetemp /tmp/p2-full -q
```

### 阶段三：公平的顺序基线（完成）

详见 [ORDER_BASELINES.md](ORDER_BASELINES.md)。**本轮只交付机制与审计，没有任何 GPU 对比结果。**

- 新增 `src/baseline/orchestrator/order.py`：`router` / `reverse` / `random` / `expert` 四种策略。全部只重排、不增删；`random` 必须给整数种子，否则报错而不回退到时钟种子；`expert` 规则表写死在代码里、未覆盖任务按输入顺序追加。
- `src/baseline/experiments.py` 新增 4 个顺序消融 `order_router` / `order_reverse` / `order_random` / `order_expert`，**除 `order_policy` 外与既有 `reflection` 消融的 router 设置逐字相同**（reflection 开、retrieval 关、rollback 开、reschedule 开）。`--order-seed` 只对 random 有效，其余变体传了会报错。
- `Router.schedule()` 应用策略并在重排后二次校验；**不配置 `order_policy` 时行为逐字不变**。
- 记录：单案例 `summary.json` 新增 `task_order`（policy / seed / agenda / planned_order / **executed_order** / policy_record）；批处理目录写 `order_policy.json` 声明“只改顺序”及被固定的设置。
- 审计新增 `_order_review()`：计划必须是 agenda 的排列、执行顺序必须是计划的前缀、同案例跨变体的**诊断必须相同**（不同则对照作废）、策略名必须与变体声明一致、random 必须有种子；顺序完全相同只是 warning（该案例无信息量）。
- 测试新增 3 文件 49 用例（策略语义、审计注入失败、真实 `ThreeAgentLoop` 记录）。

**Ar-Zero-Shot：本轮未实现、未改名。** 仓库内检索不到该名字的任何定义；`no_retrieval` 是“关闭经验检索”，与零样本不是同一概念，保持原样。它是**待确认项**，需要原始出处与具体配置定义才能落实。

**已知缺口**：审计未逐项比对不同变体的候选工具列表；多种子聚合未实现；`reverse` 的基准随 router 提议变化。

全量 CPU 回归：**455 passed / 21 warnings / 47.44 s**（阶段二基线 406）。

### 阶段四：未见组合数据协议（完成）

**独立协议，不动 `video8`。** 现有 `identifier.py` 的 `video8` 是 8 个单退化 + 3 个手写组合，每种组合在每个划分里都出现，结构上无法回答"没见过的组合能不能泛化"。新协议单独成模块，旧数据集/清单/快照语义不变。

新增 `src/baseline/data/unseen_combinations.py`、`src/baseline/data/unseen_audit.py`、`scripts/data/prepare_unseen_combination_data.py`、`scripts/eval/audit_unseen_combination_data.py`。

**四格设计**（源 × 组合）

| cell | 源 | 组合 |
|---|---|---|
| `train` / `val` | 已见 | 已见 |
| `test_seen_combo` | **未见过** | 已见 |
| `test_unseen_combo` | **未见过** | **未见过** |

两个 test 格都必须是未见源，否则"组合"这个变量不干净。

**组合身份：集合 vs 序列（关键设计）**
- 默认 `--combo-identity set`：按**集合**留出，整个集合的所有排列都进 unseen 池。这样序列隔离是集合隔离的推论，不是独立保证。
- 可选 `--combo-identity sequence`：按**单个排列**留出，同一个集合可以出现在训练里、另一个顺序出现在测试里。此时集合隔离是**按定义被违反的**，只有序列那一维的结论成立。
- 两种模式都审计两维，但只有划分所依据的那一维是硬错误，另一维降级为 warning 并在报告里用 `held_out_axis` 标出来。这个区分是必须的——把两者混为一谈正是"以为避开了组合、其实只避开了顺序"的来源。
- 在 `set` 模式下，实际施加的顺序由种子抽取并逐样本记录，不继承划分键。

**划分先于生成**
`fold_combinations` 是 (degradations, sizes, seed, fraction, identity) 的纯函数，运行时先算、写进 `combination_split.json` / `protocol.json`，再产帧。审计**重算同一个函数**并与声明比对，所以"生成完再挑一个好看的划分"过不了。

**审计三轴 + 参数**
1. `source_id`：声明的身份，抓明显的复制粘贴；
2. `source_sha256`：内容哈希，抓一物两名——身份检查看不见；
3. `combination`：分别按集合与按序列各审一次；
再加逐行池成员校验（每行必须属于其 cell 声明的池，且 `combo_seen` 与之一致）、参数逐项对照 `PARAMETERS` 表、帧数/FPS 解码校验、源重哈希。

**规模与 1080P**
`--max-side` / `--clip-frames` 支持 1080P 与 100 帧，但默认保持小样本（`max_side=512`、`clip_frames=16`）：1920×1080×100 帧无损 PNG 约 200–300 MB/条，那是存储决策不是默认值。

**验证**
- 合成数据（含故意注入）：源 ID 泄漏、改名后的内容泄漏、组合泄漏、训练集出现留出组合、篡改划分文件、只改两个文件之一、计数不符、参数篡改、序列模式下的顺序泄漏、两个 test 格同源——**全部 exit≠0 并点名对应检查**；干净数据 `accepted=true`。
- 真实 REDS 数据（6 源 → `/tmp/p4test/ds2`）：`counts={"train":16,"val":4,"test_seen_combo":4,"test_unseen_combo":4}`，`--decode all --verify-sources` → **ready=true / accepted=true**，四轴 `leaked` 均为 0，28/28 样本解码通过。
- 相同种子逐字节重现；不同种子改变留出池。
- 新增 `tests/test_unseen_combinations.py`（15，纯函数）、`tests/test_unseen_audit.py`（18，端到端 + 注入失败）。
- 全量 CPU 回归：**515 passed / 21 warnings / 46.94 s**（阶段三基线 455）。

**兼容性 / 未验证**
- 全部是新增文件与新增脚本，`video8`、旧清单、旧快照未改动。
- **只做小样本验证**：未生成 1080P / 100 帧数据，未跑过 Identifier 训练或评测，因此"未见组合泛化"这一结论**尚无任何模型侧证据**。
- 审计通过只说明协议与数据自洽，不代表恢复质量或论文复现。
- 阶段四期间另一 agent 正在改 `src/baseline/benchmark/*`（19:44–19:49）；有一轮全量回归因此出现 2 个 `test_standard_benchmark` 瞬时失败，复跑三次均 512 passed / 515 passed 通过，与本阶段改动无关。

运行命令：
```
# 生成（小样本）
python scripts/data/prepare_unseen_combination_data.py --sources sources.jsonl --output data/unseen-combos \
  --seed 0 --combo-sizes 2 --combos-per-cell 2 --combos-per-source 1 --unseen-combo-fraction 0.2
# 全量验收审计
python scripts/eval/audit_unseen_combination_data.py --dataset data/unseen-combos \
  --output reports/unseen-audit.json --decode all --verify-sources
```

### 阶段六：视频经验与恢复候选数据接口（完成，2026-11-01）

本阶段只做数据结构与离线流程：**不标注、不训练、不下载权重**。

**一、图像域经验降级为显式历史选项**
`src/memory/schedule_experience.json` 是 AgenticIR 的**图像域**统计（dark+noise、defocus blur+haze、jpeg artifacts），此前被无条件喂给视频 pipeline。现在 `orchestrator/experience.ExperienceStore` 要求 `use_image_history=True` 才能加载它，`domain` 记为 `image`，`provenance.kind=image_history`；默认路径直接抛 `ValueError`。`configs/moa_vr.yaml` 显式写入 `use_image_history: true`（沿用历史行为，但不再隐式）。每次运行的 `summary.json` 新增 `experience` 块记录 `domain` 与来源摘要。

**二、视频经验记录格式** `src/baseline/experience.py`（`video_experience_v1`）

每条 attempt 记录 `source_key / task / tool / round / plan_position / status / outcome / failure_kind / quality_bearing / quality{raw_score,severity,verification,rechecked,recheck_frames} / timing_seconds / frame_contract / failure_detail`。

**失败分类是核心，不是一个 "failed" 计数**：

| failure_kind | 来源 | 是否说明恢复质量 |
|---|---|---|
| `tool_error` | 工具抛异常 / 缓存失败 | **否** |
| `invalid_output` | 帧数/形状/FPS 违反契约、复检或评分报错 | **否** |
| `restoration_ineffective` | 工具跑通、复检仍判该退化 | **是** |
| `no_candidate` | 工具箱没有对应任务 | **否**（覆盖缺口） |

只算"失败率"会把 OOM 和"方法偏弱"混成一个数，这正是本阶段要拆开的。未映射的状态一律抛错，不猜。

**单路径 vs 顺序探索**：一次运行 = 一种顺序（`single_path`），只能说明"在这条输入上有效"，不能说明顺序。要得到顺序结论必须是**同一输入**在 2 种以上顺序下的运行（`order_exploration`）；`exploration_record` 校验 `source_key` 一致、顺序不重复、与声明的顺序集合吻合，不同输入直接拒绝。

**三、蒸馏接口** `src/baseline/experience_distill.py`：请求/响应各自带版本号、`prompt_version`、输入 sha256、记录数、截断标记；`offline_stand_in()` 提供确定性替身以便离线测试；证据只有 `single_path` 时请求里明确写 `may_state_ordering_preference=False` 并要求模型不得给顺序偏好。

**四、评测冻结** `src/baseline/experience_audit.py`：`freeze(evaluation=...)` 写入 `frozen_for` + `pinned` + 新摘要；`assert_usable(..., expected_sha256=...)` 在评测中途发现库内容变化即拒绝（测试结果回流）；`append_refused()` 回答"现在能否追加"。内容变更检测走规范化 JSON 的 sha256，所以手改 JSON 也会被抓到。

**五、恢复候选代理数据集** `src/baseline/data/restoration_candidates.py`（`restoration_proxy_v1`）

- 一行 = `source / degraded / candidate / tool{task,name,variant,parameters} / label_source / label / rank_within_group / seed`。
- `label_source ∈ {human_mos, iqa_pseudo, none}`；只有 `human_mos` 能支撑"感知质量"结论，`rank_within_group` 仅允许人类标签（伪标签互排是循环论证）；`evaluate_groups()` 按标签种类分桶，混合直接拒绝。
- `group_by_source()` **按源**划分而不是按候选行，并在返回前断言同一源不跨划分（是证明不是假设）。
- 数据集名固定为 "restoration-video proxy dataset"；`assert_dataset_name` 拒绝任何含 `Res-VQ/ResVQ/res_vq` 的命名。

**验证**
- 新增 73 项测试：`tests/test_video_experience.py`（37）、`tests/test_restoration_candidates.py`（16）、`tests/test_training_budget.py`（13）、`tests/test_experience_builders.py`（7）；另在 `tests/test_pipeline.py` 加 1 项验证 `summary.json` 的 `experience` 块如实标出 `domain=image`。
- 真实数据（`experiments/capability-check-20261030/t5-real-6cases-e016-e030/reflection`）：经验库 6 条记录、`ok=true`，警告如实分开——`record[0]: 4 tool error(s)` 与 `record[0]: 1 ineffective-but-valid attempt(s)`；冻结到 `real-eval-20261101` 后 `limitations` 为空。
- 同一份报告的候选集：6 个案例各只有最终输出，`final_output_only` 逐条记录"中间候选未落盘"，划分 `train/val/test = 4/1/1`。
- 全量 CPU 回归：**631 passed / 21 warnings / 127.64 s**（阶段四基线 515；本阶段新增 73 + 1，其余为另一 agent 同期新增）。

**训练预算：仅审查，未改任何配置** `src/baseline/training/budget.py` + `scripts/eval/audit_training_budget.py`

| 项 | 本仓库 identifier | 论文 identifier | 说明 |
|---|---|---|---|
| optimizer | AdamW | AdamW | 一致 |
| lr | 2e-5 constant | 1e-3 | **差 50×，不擅自对齐** |
| effective batch | 4（accum 4 × 1/step） | 4 | 一致 |
| LoRA | r16 α32（language+vision） | r16 α32 | 一致 |
| epochs | 记录 16（配置 3） | 5 | 配置与历史不一致 |
| 可训练参数 | 8,978,432 | 未报告 | 单一 AdamW param group |

论文**没有说明 1e-3 对应哪些参数**，而 LoRA 场景下 1e-3 与 2e-5 相差 50 倍，含义完全不同（adapter / base / 合并参数）。审计因此只输出 blocker 而 `changed_any_configuration=false`。assessor：论文未报告学习率，本仓库 2e-5 cosine、30 epochs、r32 α64（konvid 12 epochs r16），batch 4 vs 论文 8。

**兼容性 / 未验证**
- `ExperienceStore()` 默认不再接受图像历史：`tests/test_pipeline.py` 改为显式 `use_image_history=True`，`scripts/run/smoke_test_router.py` 跟随配置开关。历史产物、快照、checkpoint 未改动。
- `build_experience()`（旧图像蒸馏）保留未删，仍被旧测试使用。
- **CPU 通过不代表效果已验证**：经验库从未被真实 LLM 蒸馏，统计结论只来自 6 个真实案例；候选集每个组只有 1 个候选，`evaluate_groups` 会返回 `too_few_candidates`，**同组排序评测尚无可用数据**；没有任何人工 MOS。
- 训练预算只审查不修改；`lr=1e-3` 是否适用仍未定。

运行命令：
```
python scripts/train/build_experience_library.py --summaries <run_dir> --output <lib.json> --freeze-for <eval_id>
python scripts/run/build_restoration_candidates.py --reports <run_dir> --output <dir> [--labels labels.json]
python scripts/eval/audit_training_budget.py --output reports/training-budget.json
```

## 2026-10-31（终）：P2 全部完成 —— P2-1 / P2-2 修复经真机重跑验证

**结论：两个缺陷都已修复且有真机证据；但 OOM 残局是容量问题，不是 P2 能解决的。**

- 重跑：`experiments/reproduction/p1-agent2-v7-rerun3`，快照 `p0-20261028-agent2-v7-rerun2`（1631 files / 131 assets，`full_sha256`，`--verify` → `ok:true`），案例 s00077 / s00103 / s00024，GPU6，15 分 12 秒，`returncode 2`。
- 快照 `p0-20261028-agent2-v7-rerun2` 是重建快照：第三次排队时因外部会话重构 `src/`（删了 `assessor_training.py` / `identifier_training.py`）触发 `Frozen assets changed`（19 文件）而中止。重建方式是**字节复制旧 config/manifest/protocol，只重算 `snapshot.json`**，不用 `prepare_reproduction.py --cases`（那会从 `configs/baseline_p0.yaml` 重建 cfg，丢掉手工覆盖）。`p0-20261028-agent2-v4` / `p1-agent2-v4` 未改动。
- 审计 `p1-agent2-v7-rerun3-audit.json`，**exit 0**。完整报告见 `experiments/reproduction/p1-agent2-v7-rerun3-P2-conclusion.md`。

### P2-1 验证：通过

31 个真正 spawn 过的 trial 全部写 `worker_cleanup`，`gpu_release_confirmed=true` 31/31，`process_group_leftovers` 为空 31/31，`trials_without_cleanup_record = 0`，覆盖正常/异常/OOM 三条路径。s00103 的 fastllve OOM 之后仍留下 `pgid 541692 / leftovers [] / confirmed true`，且同 case 后续工具正常跑完。**s00077 的 fastllve 由 v4 的 OOM 变为 `scored`（25.4 s）。**

### P2-2 验证：通过

`s00024` 输入 **128×72**、64 帧、24.0 FPS：round 1 的四个 DSTNet（gopro / gopro_large / dvd / bsd）在 v4 全部 `AssertionError: kpn_pixel.py:235`，本轮 **4/4 `scored`**，单次 7.6–9.2 s，逐 trial `input_fps == output_fps == 24.0`。最终输出 512×288 是 round 2 超分放大的结果，不是 DSTNet 输出——DSTNet 自身只做去模糊，不改尺寸。

**局限**：单测用 identity stub，`test_video_model_probes.py:140` 也 stub 了 `basicsr.archs`。本轮只证明真实网络在 80×128 上跑通、尺寸与帧率语义正确，**没有**逐像素质量对照。

### 残局：s00103 fastllve 与 s00024 round 3 DSTNet 仍 OOM（容量问题，非 P2）

见下方「★ OOM 根因修正」——这不是 worker 残留，P2-1 修的是清理逻辑，修不了这个。

### 审计脚本两处已知缺陷（未修，因在快照冻结范围内）

1. `original_failure_resolution()` 只按 **tool 名**匹配，把 s00024 round 1（KPN）与 round 3（OOM）合并成同一条，因此报 `resolved_tools: []` / `status_resolved: false`，**低估了 P2-2 的修复**。正确读法是逐 round 对照。
2. `dstnet_evidence()` 的 note 断言「最终输出尺寸必须等于输入尺寸」，对 s00024 不成立（128×72 → 512×288）。该断言只在 DSTNet 自身输出层面成立。

修这两处需要新快照，等指示。

---

## 2026-10-31：P2-1 / P2-2 修复完成，P2-3 定向重跑排队中（历史）

**两个 D 阶段确认的真实缺陷已在代码层修复并有回归测试；真实重跑证据尚待 GPU 空闲后产出。**

### 第一次重跑无效（环境 + 同卡竞争），已记录并作废

`experiments/reproduction/p1-agent2-v7-rerun` 3/3 `incomplete`，但**不能用于判断 P2 是否修好**，两个原因都不在 P2 代码里（完整证据见 `experiments/reproduction/p1-agent2-v7-rerun-CONTAMINATED.md`）：

1. **我自己的启动命令污染了工具环境**：为跑别的任务，shell 里导出了 `CUDA_HOME=/data1/rrj/conda_envs/cuda118-build`。`launch_environment()` 与 `LocalTool._subprocess()` 都复制 `os.environ`，只有工具配置自带 `cuda_home` 时才覆盖；RVRT / VRT 没有该字段，于是继承 nvcc 11.8，而 torch 2.13 要 `-std=c++20` → `nvcc fatal: Value 'c++20' is not defined`。v4 的启动环境是 `:/usr/local/cuda`（13.0），所以从未暴露。连带把 `~/.cache/torch_extensions/py311_cu130/deform_attn/build.ninja` 污染成 11.8，已用干净环境重建并验证导入通过。
2. **同卡跨用户竞争**：启动器确认 GPU1 有 0 个计算进程后启动，约 1 分钟后用户 `wza` 的 `cluie` 进程（PID 1652815）在**同一张卡**占了 15.86 GiB，三个案例的 OOM 原文都点名了它。我方 31–36 GiB + 外来 15.9 GiB 必然超出 47.37 GiB 容量。

**这轮唯一有效的证据是 P2-1**：15 个真正 spawn 过的 trial 全部写了 `worker_cleanup`，全部 `gpu_release_confirmed=true`、`process_group_leftovers=[]`，**包括 OOM 之后的清理路径** —— 说明上一轮那种"自己的 worker 还占着卡"没有复现。P2-2 完全没被触发（`dstnet_*` 都在 `model.to(device)` 就 OOM，没走到 padding）。

改以干净环境（`env -u CUDA_HOME -u CUDA_PATH -u LD_LIBRARY_PATH`）重新排队，输出 `experiments/reproduction/p1-agent2-v7-rerun2`，失败目录原样保留不覆盖。

### 启动器必须脱离会话运行（本次教训）

第二次排队时用后台 shell 跑启动器，会话轮转把整个任务组带走了，`launch.json` 停在过期的 `waiting`（`launcher_pid` 已不存在），产物目录是空的。这既浪费等待时间，也让人误以为还在等。

两次过期 launcher 目录都改名为 `*.wait-aborted*` 归档，不删除。现在的做法：

```bash
nohup setsid env -u CUDA_HOME -u CUDA_PATH -u LD_LIBRARY_PATH \
  PYTHONDONTWRITEBYTECODE=1 /data1/rrj/conda_envs/agentic_video/bin/python -B \
  scripts/gpu/wait_for_gpu_and_run_reproduction.py ... \
  > experiments/reproduction/_launch_logs/v7-rerun2.out 2>&1 < /dev/null &
```

`setsid` + `nohup` 让启动器成为独立 session leader，不再随工具会话终止；判断存活以 `launch.json` 的 `launcher_pid` 是否存在为准，不以 shell 任务状态为准。

### P2-1 工具 worker 显存释放（`src/baseline/tools/local.py`、`src/baseline/orchestrator/loop.py`）

- **★ OOM 根因修正（2026-10-31，原文误判已作废）**：本节原先写「是**我们自己**上一个 worker 的 CUDA 上下文在下一个工具启动时还没释放」。rerun3 的证据不支持这个归因，现更正为**模型共置的容量不足**：
  - rerun3 的 s00103 OOM 现场：`Process 513765 has 4.42 GiB`（`scripts/run/run_experiments.py` 编排进程）+ `Process 524704 has 33.06 GiB`（该 case 的 `scripts/run/run_baseline.py`，**常驻加载 Identifier + Assessor**）+ worker 自身 9.12 GiB，合计 **46.60 GiB / 47.37 GiB**，仅剩 0.75 GiB；worker 还需 `Tried to allocate 2.25 GiB` → 超 1.48 GiB。
  - `524704` **不在任何 trial 的 `worker_cleanup.pgid` 里**（31 个 pgid 全部核对过），且与多个工具 worker 在不同采样里并存（`[513765, 524704, 526892]`、`[513765, 524704, 544829]`…）。它是常驻 agent 进程，不是残留 worker。
  - v4 原文点名的 `203019` / `231630`（33.03 / 33.06 GiB）与本轮 `524704` 量级相同、`122625`（4.42 GiB）正是 launcher 116626 的 child —— **同一组常驻/编排进程**，当时被误读成了 worker 残留。
  - 因此 P2-1 修好的是**清理逻辑**（已用 31/31 验证），但它**不能**消除这个 OOM；s00077 成功、s00103 越线，差别在常驻占用余量，不是清理行为。
  - 要真正修，需要降占用（Assessor bf16 已启用、串行化 Assessor 与工具、或降 fastllve 分辨率），属于新工作项，**未启动**，等用户决定。
- 新增 `process_group_members()`（读 `/proc/<pid>/stat` 的 pgid 字段，注意跳过最后一个 `)` 之后才能可靠取字段）、`reap_process_group()`（先扫描再 `SIGTERM` **一次**，超时如实汇报残余 PID；`PermissionError` 直接放弃，不碰非自有进程组）、`compute_app_pids()`（只解析 csv 第 2 列 pid）、`wait_for_gpu_release()`（轮询 `nvidia-smi`，只以自己 pid 是否仍在列表判定；`nvidia-smi` 不可用返回 `confirmed=false`，绝不当作已释放）、`_finish_worker()`。
- `LocalTool._subprocess()` 在成功、异常退出、超时三条路径上都写 `last_cleanup`；`run()` / `probe()` 入口清空它 —— 否则一次在 `Popen` 之前就失败的调用会继承上一轮的成功释放记录（假阳性，已由 `test_a_run_that_never_spawns_inherits_no_previous_cleanup` 锁住）。
- `ThreeAgentLoop._record_worker_cleanup()` 把该记录写进 4 处 trial（quality 成功/异常、linear 成功/异常、reflection 非质量成功/异常），OOM 与泄漏因此可以在事后被区分。
- 不杀非自有进程，不靠抢占 GPU：`os.killpg` 只作用于 `start_new_session=True` 建立的、pid==pgid 的自有进程组。

### P2-2 DSTNet 低分辨率输入（`src/baseline/tools/video_models.py`）

- 实测约束不是 4 而是 **16**：`external/DSTNet-main/basicsr/archs/kpn_pixel.py:235` 的 `assert input.size(-2)//stride == weight.size(-2)` 要求每边是 16 的倍数；72 失败、80 通过。旧适配器只 pad 到 4 的倍数，所以 128×72 仍然崩。
- 新增 `DSTNET_SIZE_MULTIPLE=16`、`DSTNET_MIN_SIZE=16`、`dstnet_pad_extent()`；适配器改为 replicate pad 到 16 倍数（最小 16）→ 前向 → 裁回原尺寸。裁不回就抛 `ValueError`，**不静默 resize**。
- 帧数与 FPS 语义不变（per-frame 处理，输出帧数 == 输入帧数）；未修改探针。

### 测试

- 新增 `tests/test_tool_worker_lifecycle.py`（15）、`tests/test_dstnet_padding.py`（25）、`tests/test_audit_p2_rerun.py`（7）。
- 全量 CPU **360 passed / 21 warnings in 46.18 s**（D 阶段基线 311）。
- `tests/test_audit_p2_rerun.py` 在编写过程中抓到审计脚本自身的缺陷：工具在重跑里**根本没运行**却被算作"已解决"。已改为只有同一工具重新执行且无错误记录才算 resolved，缺席记 `untested_tools`。

### 快照与重跑

- 新快照 `p0-20261028-agent2-v7`（11 案例）与 `p0-20261028-agent2-v7-rerun`（3 案例：s00077 / s00103 / s00024），均 `full_sha256`、`--verify` → `ok:true / changed_or_missing:[]`。`p0-20261028-agent2-v4` 及 `p1-agent2-v4` 全部保留未改动。
- v5、v6 为中途快照，因后续代码修改已漂移，仅作历史保留（同 v2/v3 的处理方式）。
- 重跑目标目录 `experiments/reproduction/p1-agent2-v7-rerun`，经 `wait_for_gpu_and_run_reproduction.py --snapshot` 先校验再等整卡空闲。**当前 8 张卡均有计算进程（卡 7 于 10-30 20:0x 起被其他用户的 Restormer 训练占用），启动器在等待，未抢占。**
- 审计入口新增 `scripts/eval/audit_p2_rerun.py`：在既有三维之外补 worker 清理证据、DSTNet 输入/输出尺寸与 FPS、原失败是否消失。

## 2026-10-30：D 块完成 —— 真实 GPU 11 案例闭环（审计通过）

**结论：工程完整性通过；5 条分支全部真实 observed；恢复质量结论保守（5/11 完成，1 例指标下降）。**

- 运行：`experiments/reproduction/p1-agent2-v4`，快照 `p0-20261028-agent2-v4`，11 案例 / `reflection` / 不缩减 `--tools` / offline router / assessor bf16 / `metric_device: cuda`。
- 结果：`status finished`，**36.5 分钟**（2188.2 s），`returncode 2`（= 存在非 complete 案例的正常语义）；5 complete / 6 incomplete（后者均为候选被 Identifier 拒绝后回滚）。
- 审计 `p1-agent2-v4-audit.json` **exit 0**：`run_integrity ok`、`expected_pairs 11 / record_pairs 11`、missing/dup/extra 全空、issue 计数 `{}`、`no_op 0`、快照 `changed_or_missing: []`。
- 分支覆盖 **5/5 observed**：多候选 10 案例、accepted+Identifier 8 次、rollback 8 次、reschedule 2 次、插帧 1 案例（16 帧@6fps → 61 帧@24fps，`(16−1)×4+1=61`）。
- 选路正确性：16 个 `(round, task)` 候选组**全部**选中最高的 MOS，零违规；8 个 accepted 全部带 Identifier 复检。
- 资源合规：`utilization_ok / memory_ok / compliant` 均 **true**，7 个 5 分钟窗口最低均值 30.6%，最大自有显存 46368 MiB。metrics 合计 **228 s**（CPU 方案同量约 9.7 h）。
- **恢复质量**：完成样本 5 个，六指标均值单列分母 5（PSNR 20.87 / SSIM 0.7375 / LPIPS 0.1618 / MANIQA 0.3809 / CLIP-IQA 0.4169 / MUSIQ 68.11）。`s00055` ΔPSNR **−2.19**、`s00103` ΔPSNR **−2.10** 但 ΔSSIM +0.25 / ΔMUSIQ +26.18 —— Assessor 的 MOS 判优不等于像素保真改善。`quality_validated:false`、`paper_comparable:false` 保留。
- **两个真实失败（保留，未掩饰）**：① DSTNet 全族在 128×72 输入上 `AssertionError`（`kpn_pixel.py:235`，高度需可整除），4 次；② FastLLVE 两次 `CUDA OOM`。~~根因是本次运行自己的前一个工具 worker 释放显存延迟（同 PID 在 `own_pids` 内）~~ ← **该根因判断已于 2026-10-31 被 rerun3 推翻，见文档顶部「★ OOM 根因修正」；实际是常驻 Identifier+Assessor（约 33 GiB）+ 工具峰值的共置容量不足。**
- 详细四维结论：`experiments/reproduction/p1-agent2-v4-D-conclusion.md`。

## 2026-10-30：D 正式运行启动 + 两处实测修正

- **D 正式运行已启动**：快照 `p0-20261028-agent2-v4`，11 案例 / `reflection` / 不缩减 `--tools` / offline router / assessor bf16，输出 `experiments/reproduction/p1-agent2-v4`，钉住 GPU 7（`GPU-910e1310-...`）。命令与证据见 `handoff:agentic-video-d-formal-run-20261030`。
- **v4 快照**：`full_sha256`，11 案例 / 11 独立源，`--verify` ok:true、`changed_or_missing:[]`。v2、v3 已漂移，仅作历史保留（v3 因本轮改 `gpu_wait.py` 失效）。
- **修正 1（C 子集误报）**：`audit_run()` 原先无条件用全 manifest 构造 expected，导致合法的 `--max-samples 1` smoke 被报 10 条 error 级 `case_missing`。新增 `_expected_pairs`/`_planned_subset`：subset 运行按 `selected_cases` 取 manifest 前缀，超出部分为 `subset_deferred_cases`（info）+ `run_integrity.outside_declared_subset`；子集外的额外记录照常审计（`subset_record_outside_plan`）。smoke 重审：11 error → 1 error（只剩真实快照漂移）。
- **修正 2（启动器线程显式化）**：`launch_environment()` 增 `cpu_threads`（默认 2），launcher 增 `--cpu-threads`，写入 `launch.json` 的 `cpu_policy`。原先 `OMP_NUM_THREADS=2` 硬编码且不可覆盖。
- **协议偏离（须明示）**：正式运行用 `--device cuda`（原文档为 metrics 在 CPU）。依据：smoke 单案例 `metrics_seconds` 3162.5 s vs `pipeline_seconds` 342.9 s，GPU 空转约 90%，`utilization_ok:false`；11 案例按 CPU 推算约 9.7 h 空转，违反 CLAUDE.md 规则 6。等价性实测（`experiments/reproduction/evidence/metric-device-parity-real-case-20261030.json`）：用 smoke 真实输出重算，`max_rel_diff` 5.3e-5、GPU 可复现、快 58×。详见 [REPRODUCTION_P0_P1.md](REPRODUCTION_P0_P1.md)。
- CPU 回归 **311 passed / 21 warnings**（`tests/test_audit.py` 29、`tests/test_gpu_wait.py` 27）。

## 2026-10-29：实现指导 B/C 块（D 待运行）

- 新增 `src/baseline/gpu_wait.py` + `scripts/gpu/wait_for_gpu_and_run_reproduction.py`：nvidia-smi 解析失败拒绝启动（不视为空闲）；候选卡必须 0 计算进程；连续确认 + 启动前复查；`CUDA_VISIBLE_DEVICES=<UUID>`；拒绝 `cuda:1` 等不可见设备；等待期不加载模型；超时=资源阻塞(exit 3)；中断只清自己的子进程组。
- 新增 `src/baseline/audit.py` + `scripts/eval/audit_reproduction_run.py`：8 条离线审计规则，三维分离（完整性/真实分支覆盖/质量结论），输出恒含 `quality_validated:false`、`paper_comparable:false`。
- `src/baseline/orchestrator/loop.py`：`state_transitions` 增补 `frame_count_before/after`、`fps_before/after`，供回滚/重规划取证；无新阈值、无判定逻辑变化。
- CPU 回归 **276 passed / 21 warnings**（原 223，新增 53），日志 `experiments/reproduction/agent2-cpu-tests.log`。
- 新快照 `experiments/reproduction/p0-20261028-agent2-v2`（`full_sha256`，11 案例/11 源）verify 通过。`p0-20261028-final` 与 `p0-20261028-agent2-v1` 保留不动：前者因 `loop.py` 变更失效，后者冻结期间另一 agent 正在改 `assessor_training.py`。
- **D 未完成**：真实 GPU 11 案例闭环尚未产生产物。smoke launcher 已在等待整卡空闲（卡 7 于 21:0x 被其他用户占用）。

## P0/P1 最新进度（2026-10-28）

- 用户授权 P0 协议冻结 + P1 正式闭环。详细对齐矩阵、验收标准和命令见 [REPRODUCTION_P0_P1.md](REPRODUCTION_P0_P1.md)。
- 固定验证集选择的 Identifier e011 和 Assessor e007，新增独立推理 overlay，不修改训练导出/运行中的训练 watcher。
- 新增 `scripts/data/prepare_reproduction.py`：源隔离 test 子集、低 FPS 密集 GT 端点、代码/权重/数据 SHA256 冻结及 verify。
- 修复 video8 任务误走图像候选/constant_shift、GIMM 固定倍率、实验默认 FineVQ 覆盖、backend 在子进程重载丢失、初始化无 summary、无候选阻断其他任务；增加可追踪重规划记录。
- 汇总单列 complete 指标及其有效分母、no-op 数量，输出执行验收报告，不把旧 smoke 当作质量证据。
- 全量 CPU 回归 **223 passed / 21 第三方弃用警告**；P0 已生成 11 个组合、11 个独立 test 源的清单与完整 SHA256 资产快照。真实 GPU P1 尚未通过。沙箱外 GPU 检查为 8/8 均有进程占用，未抢占运行，也未新增训练。
- 后续 Assessor 训练仍由其他 agent 管理；下面“没有正式 checkpoint”“训练已暂停”等旧描述仅反映 10 月 17 日情况。

## 当前变更（2026-10-17）

- **RainSynAll100 工具禁用**：`/data0/rrj/checkpoints/rainmamba/RainSynAll100.pth` 仅 132MB、缺 ZIP 中央目录；同目录其他 3 个 RainMamba 变体 450MB 完整；穷尽 HF 镜像 / ModelScope / OpenReview / arXiv / GitHub Releases 均无完整镜像。已从 `configs/baseline_p0.yaml` 的 `video_deraining` 列表移除并注释配置块；合并探针为 **39/39 available、0 unavailable**（配置 39 个唯一工具名）；`video_deraining` 任务剩 3 个变体（lwdds/vidss/vrds）。不影响 MoA-VR 论文对齐（论文 toolbox 列 1 个 RainMamba 不分子数据集）。详见 `note:rainsynall100-drive-corrupted-2026-10-17`。

- **非训练收尾（§1.1 / §1.2 / §1.4 / §2 完成）**：
  - **RealBasicVSR**：配置切到提取的 EMA generator（无 `state_key` / `state_prefix`，`architecture_from_environment: true`，官方 `RealBasicVSRNet`，整段视频输入，strict 加载）。真实多帧 5 帧 70×94 → 280×376（4 倍），帧序与有限数值检查通过；四种边界通过。证据：`experiments/nontraining/realbasicvsr-verify/`。同时修复生产缺陷：`restore_video` 原先对 <64px 片段无 padding 直接推理会在 `basicvsr_net.py:118` 断言崩溃，现先补到 64 下限再按 `pad_multiple` 对齐并裁回；avernet / basicvsrpp 回归通过（`tool-probes-padfix2`，3/3）。
  - **FastLLVE**：IALUT 扩展在 rainmamba 环境构建并安装，wheel SHA256 匹配；`indoor.pth` strict 加载，11,106,848 参数。修复 5D `F.pad`（先 flatten 到 4D）、单帧时间轴为空、`pad_multiple` 8→32（原值无效）与探针尺寸 70 使 padding 路径真正被执行。生产路径四种边界通过，探针 `tool-probes-fastllve` / `tool-probes-fastllve-pad` 均 available。
  - **RVRT 一致性**：15/15 tile/输入下限矩阵与预测一致（`experiments/nontraining/rvrt-tile-consistency/matrix.v2.repaired.jsonl`）；9/9 生产配置探针检查帧数、`size × scale`、FPS（`tool-probes-rvrt-consistency/`）。探针不再强制 256 输入或覆盖 `tile=[0,0,0]`。
  - **工具合并**：`experiments/nontraining/tool-probes-merged/summary.json` 为 39 configured / 39 available / 0 unavailable / 0 missing；`rainmamba_synall100` 已从配置移除，不计入不可用。
  - **正式数据验收**：`experiments/nontraining/formal-data-audit.json` 与 `formal-data-audit-strict.json` 均 `ready=true, accepted=true, errors=0, limitations=[]`；236 源 / 10620 样本 / 全量解码；`severities_basis="recipe default confirmed by total count"`；REDS 000/011/015/020 已排除。**这是数据验收，不是质量评估。**

**训练状态（2026-10-17 更新）**：用户明确要求恢复训练，Identifier 正式训练已在空闲的卡 0 启动，覆盖此前的 `decision:agentic-video-training-paused`。Assessor 正式训练 PID 3280847 此前已按要求停止并确认退出，最后日志为 epoch 1 的 240/960 条样本、60 次更新，未产生正式 checkpoint，保留 `experiments/assessor-internlm-run1` 和 `experiments/priority-run/assessor-train.log`。

Identifier 运行中：PID 201253，配置 `configs/train_identifier_reds236.yaml`，输出 `experiments/identifier-qwen-reds236-run1`，日志 `experiments/identifier-qwen-reds236-run1.log`，3 epochs / 8550 train / 1035 val，LoRA r16 可训练参数 8,978,432。Epoch 1：train loss 0.01682、val loss 0.005669、峰值 CUDA allocated 24.995 GiB（满足单卡 >24 GiB 的调度要求）、耗时 6882 s。除本次明确授权外，不自动启动其他训练。数据准备与指标验证可继续。

最近验证补充：完整 Qwen 7B 已完成 2 训练/1 验证、一次 LoRA 更新并导出到 `experiments/identifier-qwen-smoke/epoch-001`；独立重载生成 12 条 smoke 留出样本，解析失败 0，severity accuracy=0.15625，exact match=0。这只证明链路可运行（`experiments/identifier-qwen-smoke` 产物已于 2026-12-09 清理）。RQLLIE 三变体已使用官方 stage-2 Network 严格加载 query codebook 和权重，真实 forward 与输出数量/分辨率检查通过。优先级 1 的代码验证已完成：专项 21 passed；项目非训练回归 178 passed、9 deselected、21 条第三方 TorchScript 弃用警告。详见 [PRIORITY1_VALIDATION.md](PRIORITY1_VALIDATION.md)。

## 本轮必要代码

- [x] 第 5 项 Identifier 训练链路：批量源分组/内容哈希隔离的 train/val/test、video8 单/复合退化与干净对照指令、Qwen 语言/视觉 rank-16 LoRA、assistant-only CE、验证/导出/生产接口加载、独立生成评估及主流程 overlay。真实小型 Qwen+PEFT 的更新/导出/重载、训练入口与评估 CLI、本地完整 tokenizer 标签边界均通过。REDS 小样本清单和完整 7B 小规模更新/独立重载已完成；正式训练已于 2026-10-17 由用户明确授权后在卡 0 启动。详见 [IDENTIFIER_TRAINING.md](IDENTIFIER_TRAINING.md)。

- [x] 第 6 项视频任务对齐：主配置采用论文 video8 类别，Qwen 接收 RGB 视频、源/采样 FPS 与时间戳；低帧率结果自动进入 GIMM 多候选插帧任务。候选复检、工具传输、接受和回滚均携带当前 FPS。合成支持真实 H.264 和丢帧，记录每个 case 的时间对应与密集 GT；自定强度明确标注为代理协议。详见 [VIDEO_TASK_ALIGNMENT.md](VIDEO_TASK_ALIGNMENT.md)。
- [x] 补齐CLIP ViT-B/32空间骨干和官方Kinetics SlowFast-R50运动特征模型，固定来源并校验文件；提供 `scripts/data/prepare_assessor_assets.py`，不向主环境安装旧PyTorchVideo，不借用FineVQ微调权重。训练支持小样本限制、进度日志、MAE/SRCC/PLCC和训练专用预检；target-only CE与完整causal CE的loss/梯度对照通过，MOS L1保留float32标签精度。
- [x] 完整InternLM3-8B真实训练检查：KoNViD 2训练/1验证、一次优化更新、双分支LoRA与回归头导出，73,162,753个可训练参数，训练/验证阶段105.73秒，进程峰值CUDA allocated17.429 GiB。操作指南见 [ASSESSOR_TRAINING.md](ASSESSOR_TRAINING.md)。正式960/240训练曾启动，已在首轮途中按要求停止。
- [x] InternLM Assessor 训练入口：`scripts/train/train_assessor.py`、`configs/train_assessor.yaml`、`src/baseline/agents/assessor_training.py`。支持 JSON/JSONL MOS 数据、训练/验证视频隔离、语言与空间 rank-16 LoRA、冻结 SlowFast、CE+L1、梯度累积和裁剪、验证 MAE、逐 epoch 导出与最优 checkpoint 记录。
- [x] 训练产物包含严格加载的空间/运动投影和质量头、两类可选 adapter，以及可直接用于推理的 `assessor.yaml`。训练允许新建回归头；推理仍要求已训练权重。小型真实 Llama + CLIPVision LoRA 已完成训练、导出、重载及预测一致性验证。
- [x] Assessor 第一阶段训练数据：KoNViD-1k 1,200 段视频已下载至 `/data0/rrj/datasets/KoNViD-1k`，全部大小/SHA256 和逐帧解码/FPS/时长检查通过。固定来源版本，显式将 1–5 MOS 映射到 0–100，按源 ID/相同文件分组以 seed=0 划分为 960 训练、240 验证，清单位于 `data/assessor`。新增数据准备测试 9 项通过，详见 [ASSESSOR_DATA.md](ASSESSOR_DATA.md)。该 UGC 数据不等同论文恢复后视频的 Res-VQ。
- [x] MAP-Net、DSTNet、RainMamba、GIMM-VFI 改为官方模型 API 调用；探针执行权重加载、forward 和输出解码检查。增加 `--tools` 选择指定工具，错误和超时不会伪造成功。
- [x] DSTNet 按官方 YAML 构造对应架构，包含 GOPRO large 和空间 padding；RainMamba 保留官方时空切块，完整本地 checkpoint 加载前禁用不必要的骨干预训练初始化。
- [x] GIMM 支持 RAFT / FlowFormer 本地权重、Python 3.11 dataclass 兼容、无损 PNG 输出；关闭 FlowFormer ImageNet 在线预训练。插帧输出 `(T-1)*N+1` 帧、帧率乘 N，保留原端点；编排器允许此帧数变化，拒绝候选时恢复原帧数和帧率。
- [x] 核对其他 agent 的工作：RQLLIE 三变体已接入，后续修正为直接加载官方 stage-2 Network 并完成真实探针；DehazeFormer 已存在，未把历史拼写 “Debazormer” 当成独立模型新增。保留多候选工具列表及独立的 low-light 任务。

## 已有功能与验证边界

本地 Qwen 识别、Router、linear/reflection、候选排序、Identifier 复检与回滚已实现。退化合成默认采用包含 H.264 和低帧率的 video8，覆盖 8 类单退化和 3 类指定复合退化，输出无损 PNG 及清单；旧图像代理协议通过显式参数保留。独立评估支持 PSNR、SSIM、LPIPS、MANIQA、CLIP-IQA、MUSIQ。

当前工具配置包含 **39 个唯一模型名**，覆盖论文工具族。合并探针（`experiments/nontraining/tool-probes-merged/summary.json`）为 39 configured / 39 probed / 39 available / 0 unavailable / 0 missing，另有一个已从配置移除的 `rainmamba_synall100` 不再计入。这表示每个配置工具都完成过一次真实 forward 与输出检查，**不代表**增强质量或论文指标已复现。工具在不同任务中的引用可能重复，统计一律按唯一 tool name。

| 后端/工具 | 当前验证状态 |
|---|---|
| InternLM3-8B Assessor | 完整8B小规模更新、导出及重载通过；正式960/240训练在首轮途中按用户要求停止，未导出正式 checkpoint |
| FineVQ（独立可选） | 新建不继承父包的 `finevq-isolated`，8 帧 DAVIS slackline 真实推理 raw MOS=46.25、运动采样 32 帧；overlay 已切换，旧环境保留 |
| MAP-Net / DSTNet | 独立 `video-legacy` 环境；MAP-Net 和 DSTNet 四变体均已严格加载本地权重、完成 forward 并检查输出。Large 宽度按发布权重显式修正 |
| GIMM-VFI | 独立 `gimmvfi` 环境；RAFT 和 FlowFormer 均已真实 forward 并检查插帧数量/分辨率/FPS；默认探针 128×128 |
| RainMamba | 独立环境和官方捆绑 Bi-Mamba 编译、CUDA 计算通过；LWDDS / VRDS / RainVIDSS 真实推理通过。两处上游语法错误在临时副本修正；RainSynAll100 本地权重被截断，等待补齐后复测 |
| RQLLIE 三变体 | 官方 stage-2 Network，depth=6/8/6；query codebook 和权重严格加载、64×64 真实 forward、输出数量/分辨率检查通过 |
| RealBasicVSR | 官方 MMEditing `RealBasicVSRNet` + 提取的 EMA generator，strict 加载；真实多帧 4 倍放大、帧序与有限数值通过；四种边界通过。真实推理通过，**未做质量评估** |
| FastLLVE | rainmamba 环境 + 自建 IALUT 扩展（wheel SHA256 校验）；`indoor.pth` strict 加载；四种边界（含单帧、非 32 倍数尺寸）通过。真实推理通过，**未做质量评估** |
| RVRT | video-legacy 环境；15/15 tile/输入下限矩阵与 9/9 生产配置探针（帧数、`size × scale`、FPS）通过。真实推理通过，**未做质量评估** |

当前 Identifier 已有视频八类识别接口和自动插帧任务规划，主配置使用该接口。完整 Qwen 的真实视频识别准确率仍待验证；视频预处理、FPS/时间戳、规划、复检与回滚由离线测试验证。主配置的 `reference_fps` 与合成强度是项目选择；当前读入接口按 CFR 处理。

## 运行命令

第 5 项完成后的最新回归：**166 passed，21 个第三方弃用警告**。新增 10 项 Identifier 测试覆盖源隔离、真实合成、Qwen LoRA 梯度、导出重载、训练/评估入口、完整本地 tokenizer 标签边界与失败计数。实际命令：

```bash
PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
/data1/rrj/conda_envs/agentic_video/bin/python -B -m pytest tests \
  -p no:cacheprovider --basetemp /tmp/agentic-video-identifier-final -q
```

本轮分批运行的工具探针如下；各模型的验证结果见上表：

```bash
CUDA_VISIBLE_DEVICES=1 PYTHONDONTWRITEBYTECODE=1 /data1/rrj/conda_envs/agentic_video/bin/python -B \
  scripts/run/run_baseline.py --probe \
  --tools mapnet dstnet_gopro dstnet_gopro_large dstnet_dvd dstnet_bsd \
  rainmamba_lwdds rainmamba_vrds rainmamba_vidss gimmvfi_r_arb gimmvfi_f_arb
```

视频任务对齐时的全量回归：**156 passed，21 个第三方 TorchScript 弃用警告**。新增 18 项测试覆盖真实 H.264、Qwen 视频预处理、丢帧时间对应、自动插帧任务及 FPS 复检/回滚；原有训练、导出重载、工具失败/超时和环境检查继续通过。不代表所有真实模型均已运行或质量有效。实际命令：

```bash
PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
/data1/rrj/conda_envs/agentic_video/bin/python -B -m pytest tests \
  -p no:cacheprovider --basetemp /tmp/agentic-video-temporal-final -q
```

Identifier 正式训练入口（2026-10-17 已由用户明确授权，训练代码现支持 epoch 边界断点续训；`run_training()` 在新运行的输出目录已存在时抛 `FileExistsError`，恢复时使用 `--resume <epoch-dir> --epochs <total-epochs>`）：

```bash
cd /data1/rrj/code/agentic_video
nohup env CUDA_VISIBLE_DEVICES='GPU-2808d88e-73b1-7351-a33d-39412546505a' \
  PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  /data1/rrj/conda_envs/agentic_video/bin/python -u -B scripts/train/train_identifier.py \
  --config configs/train_identifier_reds236.yaml \
  > experiments/identifier-qwen-reds236-run1.log 2>&1 &
```

Assessor 正式训练入口（仍未恢复；使用时须换新输出目录）：

```bash
/data1/rrj/conda_envs/agentic_video/bin/python -B \
  scripts/train/train_assessor.py --config configs/train_assessor.yaml
```

## 后续事项

- [x] Identifier 正式数据验收：`experiments/nontraining/formal-data-audit.json` 与 `formal-data-audit-strict.json` 均 `ready=true, accepted=true, errors=0`，236 源 / 10620 样本 / 全量解码，split 隔离与 REDS 000/011/015/020 排除已核实。
- [ ] Identifier 正式训练：2026-10-17 已由用户授权并在卡 0 运行（3 epochs）。训练完成后需报告每 epoch val loss、峰值显存，并在独立 test split 上评估；代理严重度尚无人工感知校准。

- [x] 准备 KoNViD-1k MOS 训练/验证清单并完成全量数据验证；FineVD 本轮未下载，其镜像要求申请访问。
- [x] 提供InternLM配套CLIP空间编码器和去分类头SlowFast TorchScript，完成完整8B的小规模真实训练检查。训练产物不是论文未公开权重。
- [ ] 使用已准备的960/240 MOS清单执行正式训练，评估MAE、SRCC、PLCC，并在恢复后视频上检验候选排序效果。当前小规模检查权重不具有质量有效性结论。
- [x] 主环境与 FineVQ、MAP-Net、DSTNet、GIMM-VFI 的隔离、版本兼容、pip check 与真实运行验证。依赖分层、环境清单、约束版本和安装/检查命令见 [DEPENDENCIES.md](DEPENDENCIES.md)。
- [x] 完成 RainMamba 的定制扩展编译、Bi-Mamba GPU 运算及 LWDDS / VRDS / RainVIDSS 真实探针。
- [ ] 补齐 RainSynAll100 checkpoint 并复测：现有 138,739,712 字节文件缺失 ZIP 中央目录，官方 Google Drive 下载域名本次连接超时。其环境检查已通过。
- [ ] 完整本地 Qwen 已完成 12 条 smoke 样本生成式评估，正式识别质量仍待评估；继续验证 pyiqa 六项指标权重及真实推理结果。
- [ ] 在正式数据规模上运行端到端、指标及消融实验，记录质量与耗时；不把离线测试或单段 FineVQ 推理视为论文指标复现。

详细用法见 [INTERNLM_ASSESSOR.md](INTERNLM_ASSESSOR.md) 和 [FINEVQ_ASSESSOR.md](FINEVQ_ASSESSOR.md)。
