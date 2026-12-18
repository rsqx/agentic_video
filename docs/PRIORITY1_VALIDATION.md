# 优先级 1：近期修改回归验证

2026-10-16 已完成。训练保持暂停；本轮测试使用 CPU、严格离线，不执行反向传播或参数更新。

## 修改与验证

- `scripts/eval/evaluate_identifier.py`：评估报告同时记录训练来源 `training_smoke_run` 和评估是否指定子集 `evaluation_subset`，两者任一为真即标记 `smoke_run`。没有训练标记时保留 `null`，不推断已有正式训练。新增测试通过真实清单读取、源隔离检查、Identifier 解析和报告落盘验证上述组合；预测使用注入响应，不加载完整 Qwen。
- 发现并修复 `--max-samples 0` 被当成未指定的问题；现在 0、负数都在模型加载前报错。
- `loop.py`：验证导出的 Identifier overlay 省略 `severity_levels` 时，使用标准五档完成聚合、规划、linear 执行、reflection 复检和接受/回滚；MOS 候选分支也覆盖。显式自定义等级顺序仍优先使用，无效等级报错。使用实际视频读写和注入后端，不声称完整模型端到端质量验证。
- RQLLIE：针对三份实际配置，使用带延迟注册 query codebook 的微型外部架构验证严格加载，缺键、多余键和形状不符均拒绝；真实 worker 子进程执行 forward 和无损多帧往返，检查 padding/cropping、颜色和帧顺序。另验证可加载但 forward 失败的模型不能通过探针，以及 NaN/正负 Inf 像素必须报错。这些测试不替代此前三个官方 checkpoint 的真实 GPU 探针。
- 已纠正 `experiments/identifier-qwen-smoke/eval-test/metrics.json` 中旧的 `smoke_run:false`，补充训练来源/评估子集标记及修正说明。预测与指标数值保持原样，此次没有重新运行推理。（注：`experiments/identifier-qwen-smoke` 及其 eval 产物已于 2026-12-09 清理，此引用为历史记录。）

## 实际运行命令与结果

项目根目录执行专项测试：

```bash
PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES='' \
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
/data1/rrj/conda_envs/agentic_video/bin/python -B -m pytest \
  tests/test_priority_regressions.py -p no:cacheprovider \
  --basetemp /tmp/agentic-video-priority1-targeted -q
```

结果：**21 passed in 28.97s**。

项目范围回归排除 9 个涉及反向传播或参数更新的已有测试；数据、前处理、加载、推理、工具、编排、报告和训练前配置拒绝测试仍执行：

```bash
PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES='' \
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
/data1/rrj/conda_envs/agentic_video/bin/python -B -m pytest tests \
  -p no:cacheprovider --basetemp /tmp/agentic-video-priority1-regression -q \
  -k 'not (test_real_qwen_lora_training_export_reload or test_full_training_entry_and_evaluation_cli or test_accumulation_averages_last_partial_group or test_target_only_ce_matches_full_causal_loss_and_gradients or test_training_updates_heads_and_checkpoint_roundtrip or test_training_entry_two_epochs_exports_history or test_real_language_and_vision_lora_train_export_reload or test_regression_uses_pre_numeric_state_and_combined_loss or test_decoder_only_mos_matches_training_state_and_keeps_lora)'
```

结果：**178 passed, 9 deselected, 21 warnings in 113.78s**。21 条警告来自已有测试使用的第三方 TorchScript 弃用接口。

此前包含训练测试的历史全量结果为 166 passed；本轮增加 21 项，排除 9 项后得到 178 passed。当前不将未重跑的训练测试计入本轮通过数。
