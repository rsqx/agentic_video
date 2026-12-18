# P2 验证结论：工具 worker 显存释放 + DSTNet 低分辨率输入

运行日期：2026-10-31
Run：`experiments/reproduction/p1-agent2-v7-rerun3`（variant `reflection`，3 案例定向重跑）
快照：`experiments/reproduction/p0-20261028-agent2-v7-rerun2`（`full_sha256`，1631 files / 131 assets，`verify` → `ok:true`）
基线对照：`experiments/reproduction/p1-agent2-v4`
审计：`experiments/reproduction/p1-agent2-v7-rerun3-audit.json`，**exit 0**

`quality_validated = false`，`paper_comparable = false`——本轮只验证两个缺陷是否修复，不构成质量结论。

## 一、运行命令（规则 1）

```bash
cd /data1/rrj/code/agentic_video
nohup setsid env -u CUDA_HOME -u CUDA_PATH -u LD_LIBRARY_PATH PYTHONDONTWRITEBYTECODE=1 \
  /data1/rrj/conda_envs/agentic_video/bin/python -B \
  scripts/wait_for_gpu_and_run_reproduction.py \
  --manifest experiments/reproduction/p0-20261028-agent2-v7-rerun2/manifest.json \
  --config   experiments/reproduction/p0-20261028-agent2-v7-rerun2/config.yaml \
  --snapshot experiments/reproduction/p0-20261028-agent2-v7-rerun2/snapshot.json \
  --output   experiments/reproduction/p1-agent2-v7-rerun3 \
  --variants reflection --device cuda --alignment strict \
  --gpu-uuid GPU-c69da17f-c414-b483-be50-4b93894fa0e9 \
  --poll 10 --idle-confirmations 3 --timeout 3600 --cpu-threads 8

env -u CUDA_HOME -u CUDA_PATH -u LD_LIBRARY_PATH PYTHONDONTWRITEBYTECODE=1 \
  /data1/rrj/conda_envs/agentic_video/bin/python -B scripts/audit_p2_rerun.py \
  --run-dir experiments/reproduction/p1-agent2-v7-rerun3 \
  --manifest experiments/reproduction/p0-20261028-agent2-v7-rerun2/manifest.json \
  --snapshot experiments/reproduction/p0-20261028-agent2-v7-rerun2/snapshot.json \
  --baseline-run experiments/reproduction/p1-agent2-v4 \
  --output experiments/reproduction/p1-agent2-v7-rerun3-audit.json
```

## 二、四个维度

### 1. 工具 worker 清理证据 — **通过**

31 个真正 spawn 过的 trial，全部带 `worker_cleanup` 记录：

| 指标 | 值 |
|---|---|
| `trials_with_cleanup_record` | 31 |
| `trials_without_cleanup_record` | **0** |
| `gpu_release_confirmed = true` | **31 / 31** |
| 带 `process_group_leftovers` 的 | **0** |

覆盖了正常退出、错误退出与 OOM 路径：s00103 的 fastllve OOM 之后仍写出
`{"pgid": 541692, "process_group_leftovers": [], "gpu_release_confirmed": true, "gpu_release_reason": "released"}`，
且后续 `rqllie_lolv1` 正常 `accepted`、`rqllie_lolv2_real/syn` 正常 `scored`——OOM 未污染同一 case 的后续工具。

**s00077 的 fastllve 在 v4 是 OOM，本轮变成 `scored`（tool 用时 25.4 s）。** 这是 P2-1 最直接的效果证据。

### 2. DSTNet 输入/输出尺寸与 FPS — **通过**

`s00024-c000-blur_lowres-medium`：

| 项 | 值 |
|---|---|
| 输入尺寸 | **128 × 72** |
| 最终输出尺寸 | 512 × 288（下游 SR round 放大，非 DSTNet 输出） |
| 帧数 | 64 |
| 输入 FPS → 输出 FPS | 24.0 → **24.0** |
| DSTNet trial 的 input_fps → output_fps | 24.0 → 24.0（逐 trial 保持） |

round 1 四次 DSTNet 全部 `scored`，用时 7.6–9.2 s：

| round | tool | v4 | rerun3 |
|---|---|---|---|
| 1 | dstnet_gopro | error (KPN assert) | **scored** |
| 1 | dstnet_gopro_large | error (KPN assert) | **scored** |
| 1 | dstnet_dvd | error (KPN assert) | **scored** |
| 1 | dstnet_bsd | error (KPN assert) | **scored** |

v4 的失败原文：
```
File "external/DSTNet-main/basicsr/archs/kpn_pixel.py", line 235, in _idynamic_cuda
  assert input.size(-2) // stride == weight.size(-2)
AssertionError
```
本轮同一输入（128×72）下该断言不再触发，说明适配器的 replicate padding 到 16 的倍数、推理后裁回原尺寸在生产路径上生效。

**注意**：这不等于真实 DSTNet 的输出质量可用。单测用的是 identity stub，`test_video_model_probes.py:140` 也 stub 了 `basicsr.archs`；「真实网络在 80×128 上跑通且输出合理」只有本轮真机结果支持，没有逐像素质量对照。

### 3. 原失败是否消失 — **部分消失，须逐 round 解读**

| 案例 | 原失败 | 本轮 | 判定 |
|---|---|---|---|
| s00077 fastllve | OOM | `scored`（25.4 s） | **消失** |
| s00103 fastllve | OOM | 仍 OOM | **未消失** |
| s00024 dstnet ×4 **round 1** | KPN assert | `scored` ×4 | **消失** |
| s00024 dstnet ×4 **round 3** | OOM | 仍 OOM | **未消失** |

**审计脚本在这里有两个盲区，必须人工修正，不能直接引用它的 `resolved_tools`：**

1. `original_failure_resolution()` 按 **tool 名**匹配，把 s00024 round 1 的 KPN 失败和 round 3 的 OOM 失败合并成同一个 `dstnet_gopro`。因此它报 `resolved_tools: []`、`status_resolved: false`，**低估了 P2-2 的修复**。逐 round 对照才是正确的读法。
2. `dstnet_evidence()` 的 note 断言「最终输出尺寸必须等于输入尺寸」。这对 s00024 **不成立**：输入 128×72，最终输出 512×288（round 2 超分放大），帧数与 FPS 保持。该断言只在「DSTNet 自身输出」层面成立，不是 case 级输出。

### 4. 完整性 / 分支覆盖 / 有效指标分母

**完整性**：`run_integrity: ok`，`expected_pairs 3 / record_pairs 3`，missing / duplicates / extra / outside_declared_subset 全空，`issue_counts {}`。快照 `--verify` → `ok:true`，`changed_or_missing: []`。

**分支覆盖**（3 案例子集，非全量协议）：
- s00077：5 候选、1 个 `rejected`（rqllie_lolv2_syn）→ Identifier 复检路径 observed；`status: incomplete`，`pending: ["brightening"]`
- s00103：7 trial、1 accepted（rvrt_denoise_davis）、1 OOM 后继续
- s00024：19 trial、跨 3 轮、round 2 有 `accepted`（rvrt_sr_bd_vimeo）

**有效指标分母**（`metric_coverage.per_variant.reflection`）：attempted 3 / complete 2。
六指标 `denominator_all = 3`，`denominator_complete = 2`。均值分别报告，**不混用分母**：

| 指标 | mean_all (n=3) | mean_complete (n=2) |
|---|---|---|
| psnr | 15.5060 | 18.0620 |
| ssim | 0.73504 | 0.82915 |
| lpips | 0.15929 | 0.14681 |
| maniqa | 0.40353 | 0.40580 |
| clipiqa | 0.44218 | 0.39338 |
| musiq | 66.994 | 70.975 |

n=2 / n=3 不足以支撑任何质量结论，与 `quality_validated=false` 一致。

**资源合规**（`resource_report`）：`utilization_ok: true`、`memory_ok: true`、`compliant: true`。5 分钟窗口均值 44.9% / 27.3%，最大自有显存 48426 MiB / 49140 MiB。运行 15 分 12 秒。

## 三、一个与 v4 记录冲突的发现（重要，需修正历史结论）

v4 的 handoff 把 fastllve OOM 归因为「**本次运行自己的工具 worker 释放 CUDA 上下文滞后、与下一个工具启动重叠**」。本轮证据不支持这个归因。

s00103 的 OOM 现场原文：
```
Tried to allocate 2.25 GiB. GPU 0 has 47.37 GiB of which 746.62 MiB is free.
Process 513765 has 4.42 GiB in use.
Process 524704 has 33.06 GiB in use. Including non-PyTorch memory,
this process has 9.12 GiB in use.
```

- `513765` = `scripts/run_experiments.py`（编排主进程）
- `524704` = 该 case 的 `scripts/run_baseline.py`（**agent 常驻进程**，加载 Identifier + Assessor）
- `9.12 GiB` = fastllve worker 自身

**`524704` 不在任何 trial 的 `worker_cleanup.pgid` 里**（31 个 pgid 全部核对：517933 … 573883，无 524704），且它在 GPU 采样中与多个 tool worker 并存（`[513765, 524704, 526892]`、`[513765, 524704, 544829]`、`[513765, 524704, 546035]`）。常驻进程 ≠ 残留 worker。

显存算术：4.42 + 33.06 + 9.12 = 46.60 GiB，卡片 47.37 GiB，仅剩 0.75 GiB；worker 还需 2.25 GiB → 超 1.48 GiB。

v4 的同类 OOM 点名的 `122625`（4.42 GiB）正是 handoff 记录的 launcher 116626 的 child pid；`203019` / `231630`（33.03 / 33.06 GiB）与本轮 `524704` 的量级一致——**同一个 33 GiB 常驻模型进程**，不是工具 worker。

**正确结论**：fastllve OOM 的显存压力来自「Identifier + Assessor 常驻（约 33 GiB）+ fastllve 峰值（约 11 GiB）+ 编排进程（4.4 GiB）」之和逼近 47.37 GiB，属于**模型共置的容量不足**，不是 worker 生命周期缺陷。P2-1 修的是 worker 释放（已验证有效），它**不能**解决这个容量问题。

这也解释了为什么 s00077 的 fastllve 从 OOM 变成成功：该 case 的常驻占用略低，落在容量内；s00103 越线。

## 四、仍未解决的

1. **fastllve 容量问题未修**（s00103）。修法方向是降 Occupancy（如 Assessor 换 bf16、串行化 Assessor 与工具、或降低 fastllve 分辨率），不在 P2 范围内，需用户决定。
2. **s00024 round 3 的 DSTNet OOM 未修**。round 3 输入已是 512×288（round 2 SR 之后），DSTNet 的显存需求叠加常驻进程后越线。同样属于容量问题。
3. **审计脚本两处缺陷**（`original_failure_resolution` 按 tool 名合并 round；`dstnet_evidence` 的尺寸断言）。它在快照冻结范围内，修它需要新快照。
4. s00077 仍 `incomplete`（`pending: ["brightening"]`，rqllie_lolv2_syn 被 Identifier 拒绝）。这与 v4 语义一致，是协议行为，不是缺陷。

## 五、结语

- **P2-1（worker 显存释放）：通过。** 31/31 确认释放，0 残留，覆盖 OOM 路径；s00077 fastllve 由 OOM 转为成功。
- **P2-2（DSTNet 低分辨率）：通过。** 128×72 输入下 4 个 DSTNet 从 KPN assert 全部转为 `scored`，帧数 64 与 FPS 24.0 保持，输出语义未被 resize 破坏。
- **两者都没有解决容量不足**，s00103 fastllve 与 s00024 round 3 DSTNet 仍 OOM，根因是常驻模型 33 GiB + 工具峰值的共置超限，与 worker 生命周期无关。
- `quality_validated=false` / `paper_comparable=false` 保持不变。3 案例定向子集不支持任何总体质量主张。
