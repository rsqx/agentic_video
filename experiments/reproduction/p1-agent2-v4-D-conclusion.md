# D 块真实 GPU 运行：四维结论（2026-10-30）

运行目录 `experiments/reproduction/p1-agent2-v4`，快照 `p0-20261028-agent2-v4`，
离线审计 `experiments/reproduction/p1-agent2-v4-audit.json`（`AUDIT_EXIT=0`）。

运行条件：11 案例 / `reflection` / 不缩减 `--tools` / offline router / assessor bf16 /
`metric_device: cuda` / `alignment: strict` / seed 0 / 单卡 `GPU-910e1310-...`（index 7）。

启动器结果：`status: finished`、`returncode: 2`、耗时 **2188.2 s（36.5 分钟）**、
`utilization_ok: true`、`memory_ok: true`、`compliant: true`、7 个 5 分钟窗口最低均值 30.6%。

> `returncode: 2` 是 `run_experiments.py` 的**正常语义**：只要存在非 complete 案例就返回 2
> （见 `scripts/run_experiments.py` 末行）。5 个 `incomplete` 全部是「候选被 Identifier 复检
> 拒绝并回滚」，不是崩溃，`results.jsonl` 里每例都有完整 summary/report。

## 一、工程完整性 —— 通过

| 检查项 | 结果 |
|---|---|
| 审计状态 | `run_integrity: ok`，退出码 **0** |
| 案例覆盖 | `expected_pairs 11 / record_pairs 11` |
| 缺失 / 重复 / 多余 | `[] / [] / []` |
| issue 计数 | `{}`（零 error、零 warning） |
| 快照校验 | `ok: true`，`changed_or_missing: []`（运行期间代码未漂移） |
| no-op 案例 | **0** |
| 非有限指标 | `[]` |
| 状态与退出码 | 全部一致，无 `returncode_contradicts_status` |

## 二、核心真实路径 —— 通过（真实模型，非 CPU fixture）

- `mode_counts: {'model_agents': 11}` —— **11/11 全部走真实模型代理**，无降级模式。
- **同轮同任务多候选 MOS 排序**：10 个案例出现 ≥2 个不同工具在同一轮同一任务中被评分。
- **选中最高 MOS**：16 个「(round, task)」候选组**全部**选中该组最高分，零违规。
  例：`s00024` 三轮分别是 3/5/3 个候选取最大；`s00091` 5 选 1 取 45.75（最大）。
- **Identifier 复检**：8 个 accepted trial **全部**带 `verification: identifier`。
- **至少一个真实 accepted**：8 个 accepted，分布见下表。

## 三、分支覆盖 —— 5/5 全部 observed

| 分支 | 状态 | 证据 |
|---|---|---|
| `multi_candidate_same_round_task` | observed | 10 案例 |
| `accepted_with_identifier_recheck` | observed | 8 个 accepted trial |
| `rollback` | observed | **8** 次回滚，全部带 frame/fps 前后值 |
| `reschedule` | observed | **2** 次重规划，均带 prior/new plan |
| `frame_interpolation` | observed | 1 案例 |

**不需要再列为待办**（与此前 CPU-only 阶段不同）。插帧验证细节：
`s00072` 输入 16 帧 @ 6 fps → 输出 **61 帧 @ 24 fps**，`(16−1)×4+1 = 61` ✓，k=4 整数倍 ✓。

## 四、恢复质量 —— 单列，结论保守

完成案例 **5/11**，指标有效分母 **5**（不是 11）：

| 指标 | 完成样本均值 | 分母 |
|---|---|---|
| PSNR | 20.8681 | 5 |
| SSIM | 0.7375 | 5 |
| LPIPS | 0.1618 | 5 |
| MANIQA | 0.3809 | 5 |
| CLIP-IQA | 0.4169 | 5 |
| MUSIQ | 68.1115 | 5 |

**逐案例 Δ（输出 − 输入）只在输入与 GT 可直接比较时才有值：**

| 案例 | 状态 | 完成任务 | ΔPSNR | ΔSSIM | ΔLPIPS | ΔMUSIQ |
|---|---|---|---|---|---|---|
| s00055 haze | complete | 1/1 | **−2.19** | −0.07 | +0.06 | −0.08 |
| s00066 haze_rain | incomplete | 1/2 | +5.05 | +0.05 | — | −1.07 |
| s00103 noise_lowlight | complete | 2/2 | **−2.10** | +0.25 | −0.32 | **+26.18** |

6 个案例没有 `metric_delta`，原因**明确记录在产物里**，不是缺失：
- `s00024`、`s00091`：`input_metrics_error: Output/GT resolution mismatch`（输入 128×72，GT 512×288，strict 对齐拒绝比较）。
- `s00072`：`input_metrics_error: FPS mismatch: 6.0 vs GT 24.0`（插帧前输入不可与 GT 直接比）。
- `s00010`、`s00035`、`s00077`、`s00098`、`s00107`：全部任务被拒并回滚，输出等于输入，Δ 恒为 0。

**结论**：Assessor 选中的结果与全参考指标**不一致**——`s00055`、`s00103` 的 PSNR 都下降，
但 `s00103` 的 SSIM/LPIPS/MUSIQ 明显改善。这说明 MOS 代理判优不等于像素级保真改善。
`quality_validated: false`、`paper_comparable: false`；**11 案例（实际 5 个完成）不足以证明总体提升，
不与论文 Table II 比高低。**

## 五、发现的真实失败（保留，不掩盖，不重试伪装）

### 1. DSTNet 全族在低分辨率输入上不可用（4 次，可复现）

`s00024`（输入 128×72）中 `dstnet_gopro`、`dstnet_gopro_large`、`dstnet_dvd`、`dstnet_bsd`
全部抛 `AssertionError`：

```
external/DSTNet-main/basicsr/archs/kpn_pixel.py:235
assert input.size(-2) // stride == weight.size(-2)
```

DSTNet 的像素级 KPN 金字塔要求输入高度可被 stride 整除，72 不满足。
被正确记为 trial `status: error`，未伪造成功；同案例其余候选正常，选路与决策不受影响。
其余 10 个案例输入为 512×288，DSTNet 未再失败 → 是分辨率条件性限制，非代码回归。

### 2. FastLLVE 显存不足（2 次，可复现）

`s00077`、`s00103` 中 `fastllve` 抛 `torch.cuda.OutOfMemoryError`（需额外 2.25 GiB）。
OOM 现场显示同卡另有一个 33 GiB 进程；经核对该 PID 属于**本次运行自己的工具 worker 进程树**
（`own_pids` 记录），即前一个工具 worker 释放 CUDA 上下文存在延迟，与下一个工具启动重叠。
这是**运行编排层面的真实问题**，不是数据或指标问题，需作为独立待办：
在工具 worker 之间增加显存释放确认或串行化等待。

> **★ 更正（2026-10-31，rerun3 后）**：上述"前一个工具 worker 释放 CUDA 上下文存在延迟"的判断**不成立**，本节保留原文作为历史记录，实际归因见下。
>
> rerun3 的 s00103 OOM 现场：`Process 513765 has 4.42 GiB`（`run_experiments.py` 编排进程）+ `Process 524704 has 33.06 GiB`（该 case 的 `run_baseline.py`，**常驻加载 Identifier + Assessor**）+ worker 自身 9.12 GiB = **46.60 / 47.37 GiB**，仅余 0.75 GiB，而 worker 要 `Tried to allocate 2.25 GiB` → 超 1.48 GiB。
>
> `524704` **不在 31 个 trial 的任何 `worker_cleanup.pgid` 里**，且在多次 GPU 采样中与不同工具 worker 并存——它是常驻 agent 进程，不是残留 worker。本文提到的 `own_pids` 记录只说明"该 PID 属于我们的进程树"，**不足以推出"它是上一个 worker"**：`run_baseline.py` 也是我们进程树的一部分。
>
> 因此根因是**常驻模型（约 33 GiB）+ 工具峰值的共置容量不足**，不是 worker 生命周期缺陷。P2-1 修好的是清理逻辑，真机验证 31/31 确认释放，但它**不消除**这个 OOM——rerun3 里 s00077 的 fastllve 转为成功、s00103 仍越线，差别在常驻余量。要真正解决需要降占用（串行化 Assessor 与工具 / 降 fastllve 分辨率等），属新工作项。

## 六、协议偏离（显式记录）

1. **`metric_device: cuda`**（原协议为 cpu）。依据见 `docs/REPRODUCTION_P0_P1.md` 与
   `experiments/reproduction/evidence/metric-device-parity-real-case-20261030.json`：
   同一真实产物 `max_rel_diff 5.3e-5`、GPU 可复现、单案例 54.3 s vs CPU 3162.5 s。
   本次运行 metrics 合计 **228 s**；按 CPU 方案 11 案例的 metrics 需约 **9.7 小时**。
   审计报告 `cli_overlay.metric_device` 已原样记录为 `cuda`。
2. **`--cpu-threads 8`**：线程数显式固定并记入 `launch.json` 的 `cpu_policy`。

## 七、限制

- Router 为 offline 排序代理，未验证 GPT-4o 路由或 RAG 收益。
- 本地 REDS 合成 + FineVD/InternLM3，非论文 MoA-VD / Res-VQ。
- 无 TOPIQ；六指标为当前集合。
- 跨用户 GPU 竞争无法仅从产物检出；`launch.json` 与 `gpu_samples.jsonl` 有完整采样。
- `quality_validated: false`、`paper_comparable: false`。

## 八、下一步（E 块，待用户指示）

按指南 §7，E 仅为规划：同协议 `linear` / `reflection` 对照、有效配置与公平计时、
Router 与检索对照、扩大独立测试、论文特定协议。本轮**不启动**。
优先修复项：工具 worker 间显存释放（第五节第 2 条）。
