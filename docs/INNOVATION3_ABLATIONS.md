# 创新点 3 的消融配置

## 当前状态

这是消融**配置和运行入口**。当前没有可用 GPU，未加载 Identifier、Assessor 或专家模型，未运行任何处理质量或模块效果消融。CPU 计划检查只读取 JSONL 清单和 YAML。

配置生成命令如下。

```bash
/data1/rrj/conda_envs/agentic_video/bin/python -B scripts/run/make_innovation3_ablations.py
/data1/rrj/conda_envs/agentic_video/bin/python -B scripts/run/make_innovation3_ablations.py --check
```

它生成 16 份完整 YAML，位于 `configs/ablations/innovation3`。每份都可以交给现有 `scripts/run/run_baseline.py --config ...`，也可由下方成对运行器直接加载。不会因为缺少经验库而跳过配置生成。E1 和 E2 真正启动前必须先冻结有效的验证经验库，运行入口会拒绝缺库。

## 三套配对设计

**主模块组 R0–R7** 逐步加入 post-commit 复诊、风险门控、部分恢复、收益早停、一步前瞻、累积风险约束和调用成本惩罚。L1–L3 相对 R7 做功能移除，查看模块在完整配置中的作用。所有 R/L 组使用固定工具清单、同一输入窗口和每窗最多 5 次实际工具调用。

**经验库组 E0–E2** 限定在同窗同时出现 blur 和 noise 的窗口，只比较无经验、普通经验、经验加自适应阈值。训练经验库只从 REDS V4 validation 构建，留出的测试来源用于评估。该子集较小，结果解释需要报告实际窗口和 source_group 数量。

**失败反馈组 F0–F1** 只增减 `failure_feedback`。Router 使用在线 DeepSeek 后端，组间路由类型、工具清单、模型配置和预算一致。运行必须显式提供 `DEEPSEEK_API_KEY`，也会产生 API 调用费用。如果只用 offline Router，失败反馈不会进入 Router 决策，不能作为有效对照。

统一设置记录在 `support.yaml`。manifest 是 REDS V4 test temporal same-geometry，按退化切换区间和 source_group 固定采样，默认 24 个 source_group，每个抽 4 窗，共 96 个 10 帧窗口。seed 为 0，窗口每帧率沿用 manifest。每个组重新从相同退化输入运行，单窗硬预算 5 次。GT 仅用于离线 PSNR/SSIM，绝不传给 Identifier 或 Router。样例顺序和内容在同一 suite 的组之间完全配对。

当前风险上限和费用系数是**预先待验证的初始配置**，不能在 test 上调参。正式测试前应只用 validation 运行或独立验证轨迹固定它们，再冻结配置哈希。若一个值在验证中不合理，先修改所有对应组并重新生成，不能查看 test 结果后只修改某个处理组。

## CPU 计划检查

下面只检查数据覆盖、配对样例、模块差异、固定预算和前置条件，不会启动模型。

```bash
PY=/data1/rrj/conda_envs/agentic_video/bin/python
env PYTHONPATH=src CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  "$PY" -B scripts/run/run_innovation3_ablation.py --suite main --limit 96 --plan-only
env PYTHONPATH=src CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  "$PY" -B scripts/run/run_innovation3_ablation.py --suite experience --plan-only
env PYTHONPATH=src CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  "$PY" -B scripts/run/run_innovation3_ablation.py --suite feedback --limit 96 --plan-only
```

主组及反馈组各 96 窗。经验组从完整候选窗口中保留整窗操作集合恰为 blur+noise 的测试窗口，不把单步窗口混入复合退化组。计划输出中的路径、分布和组对照会写到 stdout。

## 经验库构建

真实模型可运行且 validation 轨迹采齐后，按下列方式冻结经验库。该命令使用验证集，绝不能把 test 轨迹用于 E1/E2 的在线经验库。

```bash
PY=/data1/rrj/conda_envs/agentic_video/bin/python
OUT=experiments/innovation3-v4/validation-trajectories
env PYTHONPATH=src "$PY" -B scripts/run/collect_v4_trajectories.py \
  --manifest data/benchmark/identifier-reds-v4/val.jsonl \
  --stratified --length 10 --limit 92 \
  --tool noise=vrt_denoise --tool blur=vrt_deblur --output "$OUT"
"$PY" -B scripts/eval/build_reflection_experience.py \
  "$OUT/trajectories.json" \
  --output experiments/innovation3-v4/experience/library.json
"$PY" -B scripts/eval/eval_reflection_experience.py \
  experiments/innovation3-v4/experience/library.json \
  --output experiments/innovation3-v4/experience/heldout.json
```

实际验证库需确认匹配覆盖率、按 source_group 的支持样本数和分来源留出结果。上述 `--limit 92` 是按 23 个 REDS V4 验证来源进行四窗分层的起始建议，不代表已完成采集。

## 运行及输出

等设备可用且预算已统一后，先跑 validation 定阈值，再跑 held-out test。

```bash
PY=/data1/rrj/conda_envs/agentic_video/bin/python
"$PY" -B scripts/run/make_innovation3_ablations.py --check
"$PY" -B scripts/run/run_innovation3_ablation.py --suite main \
  --limit 96 --output experiments/innovation3-v4/main
"$PY" -B scripts/run/run_innovation3_ablation.py --suite experience \
  --output experiments/innovation3-v4/experience-test
DEEPSEEK_API_KEY=... "$PY" -B scripts/run/run_innovation3_ablation.py \
  --suite feedback --limit 96 --output experiments/innovation3-v4/feedback
```

实际运行入口会先核验模型和专家资源、需要的经验库及 API 凭证，并拒绝没有可见 GPU 时启动。每 suite 记录 manifest 和 suite 配置哈希。每组记录窗口 PSNR/SSIM、工具调用与耗时、风险拒绝、恢复、前瞻、早停、完整率和逐窗明细。由于当前不是执行阶段，没有生成实验结果或替代模型预测数字。
