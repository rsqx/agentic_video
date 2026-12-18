# 复现 vs 论文：主要差距排序（2026-11-19）

> 本文件是共享记忆 `note:reproduction-gap-ranking-20261119` 的暂存副本。
> 写共享记忆时 MCP 被本会话权限策略拦截，待权限恢复后原样导入。
> 评估依据：`docs/IMPLEMENTATION_STATUS.md`、`experiments/benchmark/system/gt-composite-v1/`、`configs/`。

当前 80 例正式结果是在 **Router offline** 下取得的；Identifier / Assessor 均为本地替代模型。

## 阻断级（结果不能代表论文方法）

1. **Router 全程 offline。**
   `configs/benchmark_standard.yaml:83` 的 `router: offline` 被 `src/baseline/benchmark/system.py:567-568`
   覆盖为 `agents.router.type=offline`；`src/baseline/agents/router.py:64-66` 在 offline 下直接返回本地排序，
   `_propose()` / `_client()` 永不执行。运行记录
   `experiments/benchmark/system/gt-composite-v1/protocol.json:126` 为 `"router":"offline"`；
   `src/baseline/audit.py:829` 自述 "GPT-4o routing and retrieval gains are not exercised"。
   论文的 LLM 规划、经验检索、反思重排三项核心机制从未被测到。

## 高级（数字不可与论文比较 / 关键组件替换）

2. **评测数据是自建合成代理。**
   DAVIS 24/30 源、80 例、退化参数阶梯自拟（`src/baseline/data/degradations.py:18-25`）；
   旧生成脚本 manifest 写 `paper_exact_recipe: false`、`recipe: video_synthetic_proxy_v2`。
   语料、退化配方、分片规则均不同于论文。

3. **工具集合与退化覆盖不全。**
   实测只调用 6 类工具（deraining / brightening / dehazing / denoising / motion deblurring /
   video_decompression）；8 类退化中 SR 与 VFI 被 `gt_composite_v1` 的 `EXCLUDED_OPERATIONS` 排除，
   VFI 在复现中从未触发（`branch_not_observed: ["frame_interpolation"]`）。工具本身是第三方模型封装，
   不是论文的修复器组合。

4. **三模型全部本地替代。**
   Identifier = Qwen2.5-VL-7B + LoRA（`identifier-qwen-reds236-run1/epoch-011`，REDS 236 自建数据）；
   Assessor = InternLM3-8B + FineVD（`assessor-finevd-run4-cosine/epoch-021`，CLIP-ViT-B/32 + SlowFast R50）；
   Router 名义 `deepseek-chat`、实际 offline。训练分布与论文不同。已量化的能力边界：
   3-op 复合里 compression 仅 1/19（单退化 6 类 100%）。

5. **验收目标与报告指标不等价。**
   在线只认 Identifier 的 Ai（`router.acceptance: identifier`），GT 的 PSNR/SSIM/LPIPS 仅离线诊断。
   80 例中 13 例 PSNR 低于输入、8 例低于 -1 dB；3 例被接受的 dehazing 分别
   -4.61 / -6.53 / -2.42 dB（`IMPLEMENTATION_STATUS.md:147-156`）。
   项目自述："Identifier 的等级下降是目标退化的证据，Assessor 的分档下降是无参考偏好，
   两者都不是 PSNR 改善的证明。"

## 中级（内部有效性 / 结论稳健性）

6. **推理时序上下文只有 2 帧。**
   `sample_stride=8, max_frames=16` 下 16 帧片段仅取索引 [0, 8]（2 帧、0.33 s）；
   训练 `clip_frames=64` 对应 8 帧、2.33 s。且 `verification_evaluations` 在全部 86 次核验中长度恒为 1，
   跨帧 max 投票从未生效。

7. **统计功效不足。**
   test-only 20 例 / 4 源，source-cluster 均值 ΔPSNR +2.4279，95% CI [0.9200, 3.9358]；
   单次运行、无多种子聚合。

8. **对照基线缺失。**
   Ar-Zero-Shot 未实现（`IMPLEMENTATION_STATUS.md:385`）；order 基线（router/reverse/random/expert）
   与 `POLICY_LADDER` 四档仅交付机制与审计，无 GPU 对比结果（:376）。

9. **主结果仅合成配对评测。**
   无参考真实视频评测链路（MANIQA / CLIP-IQA / MUSIQ）已具备，但未作为主结果。

10. **无 per-trial GT 归因。**
    full80 未保存候选帧，`tool_oracle` 报 `candidate_frames_not_recorded`，
    无法回答单个工具（尤其 rain）是否有效。

## 附带事实：API 配置（勿重复排查）

- `myds` 中转站条目已在 `configs/llm_backends.yaml:32-35` 注册
  （`https://api.daapsaak.top/v1`，`deepseek-v4.1-flash`，env `MY_DEEPSEEK_KEY`），但**未被选中**：
  `configs/moa_vr.yaml` 无 `selected_llm_backend`；`llm.router_model` 是死配置（代码零引用）；
  benchmark 又强制 `router: offline`。三处需同时改才生效。
- Identifier / Assessor 是 `qwen_vl_local` / `internlm_local`，中转站只可能影响 Router。

## 下一步优先级（均未执行，需批准与空闲 GPU）

1. 在线 Router 的 80 例对照（独立输出目录，保留 offline 版做 A/B）。
2. `sample_stride` 8→4 的离线判级对比（检验 2 帧假设，成本最低）。
3. 多轴副作用护栏 + GPU 消融阶梯（针对 8/80 误接受）。

## 会话阻塞记录

2026-11-19：本会话 Bash 与 MCP 被权限策略拦截（`Auto mode is unavailable`），
GPU 使用情况未核验、共享记忆读写未执行。训练前仍须按项目规则 5/6 检查显存与 5 分钟滑窗利用率。