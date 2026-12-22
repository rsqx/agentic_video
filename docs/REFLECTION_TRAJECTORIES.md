# 创新点 3 的轨迹采集与经验评估

从项目根目录执行。默认使用 REDS V4 验证集和 configs/ablations/innovation1/A.yaml。GT 仅供离线打分。暂时限定同帧数、同分辨率、同帧率。

## CPU 检查

```bash
PY=/data1/rrj/conda_envs/agentic_video/bin/python
collect=(scripts/run/collect_v4_trajectories.py --tool noise=vrt_denoise --tool blur=vrt_deblur)
CUDA_VISIBLE_DEVICES= "$PY" -B "${collect[@]}" --stratified --length 10 --limit 92 --preview
CUDA_VISIBLE_DEVICES= "$PY" -B "${collect[@]}" --case 096-v4-val-18 --stratified --length 10 --limit 1 --check-inputs
env PYTHONPATH=src PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 "$PY" -B -m pytest -q -s -p no:cacheprovider \
  tests/test_v4_trajectories.py tests/test_reflection_experience.py tests/test_closed_loop_policy.py \
  tests/test_closed_loop_protocol.py tests/test_tool_oracle.py tests/test_local_restoration.py tests/test_router_cost.py
```

默认按整段 operations 精确匹配指定退化，固定模式从 --start 起截取。分层模式在每个足够长的稳定区间中心和切换点附近生成候选，去掉纯净窗口，按来源轮换，优先选取样本少的时间区间类型、退化组合类型和最高等级组合。--seed 默认为 0，--limit 按窗口计。窗口内任一时段存在同时叠加的退化时计为复合。单退化窗口也会运行全部选定工具，以保留可能的负收益记录。

## 真实模型阶段

以下命令需要已选好推理 GPU 的环境。--smoke 只运行一个真实窗口，不写入采集目录。--check-inputs 只检查帧配对。预检和采集会检查资源及可见 CUDA，读取模型文件计算 SHA-256，可能需要较长时间。

```bash
"$PY" -B "${collect[@]}" --case 096-v4-val-18 --start 20 --length 10 --smoke
out=experiments/reflection-v4-val
"$PY" -B "${collect[@]}" --stratified --length 10 --limit 92 --retries 1 --output "$out"
```

续采时在原采集命令末尾加 --resume。每次成功或失败都会原子写入对应窗口的 JSON，失败计入实际调用次数，重试耗尽后继续其他可执行分支。汇总中存在未完成窗口时返回非零退出码。查看 errors 和 missing_paths。输入读取或初始诊断失败会中止此次运行，修复后可续采。已经完成的分支不会重跑，补子路径时需要重新生成并核对父工具的中间帧及诊断。配置、工具参数、窗口顺序、指标或资源指纹变化时使用新目录。

## 建库与按来源留出验证

```bash
"$PY" -B scripts/eval/build_reflection_experience.py "$out/trajectories.json" --output "$out/library.json"
"$PY" -B scripts/eval/eval_reflection_experience.py "$out/library.json" --output "$out/heldout.json" --min-sources 3
```

可用 --call-cost-db 和 --risk-cost-db 设置非负代价。评估风险门控时用 --risk-limits 传入与在线配置一致的 JSON 映射，按需加 --adaptive。风险代价和自适应阈值都需要风险上限。采集器对窗口 RGB 均方误差整体计算 PSNR，SSIM 按灰度帧取均值。tool_oracle 使用逐帧评分路径，两种来源应分别建库。

- 每折排除同一 source_group 的所有窗口和视图，旧库按 source_id 处理。默认至少需要 3 个其他来源支持同一状态与动作。无分母的比率记为 null。
- coverage 是有预测的动作占比。gain_mae_db 和 sign_accuracy 只统计匹配动作，按原始 PSNR 增益及是否大于零计算。
- 对每个样例、窗口、轮次和状态下已观测的路径进行比较。A→B 的联合收益与 A、B 单步同组，A 后执行 B 的边际收益另组。联合路径预估扣两次调用成本，在线已支付父工具费用后选择修复仅扣剩余一次。
- 可信正净收益优先继续，所有动作均可信且净收益非正时停止，其余回退规则。fallback_rate 是经验决策弃权比例。false_stop_rate 是所有经验早停中有正净收益路径的比例，missed_gain_db 对每次误停的最佳净收益求和。未采齐窗口不纳入决策统计。
- risk_miss_rate 表示 PSNR 下降却通过风险阈值的比例，false_reject_rate 表示 PSNR 提升却被风险阈值拦截的比例。它们用 PSNR 变化近似标注质量损失，不能替代对闪烁等副作用的独立人工标注。
- overall 汇总观测记录，by_source 给出每个来源的结果。离线统计仅覆盖已采集路径，未模拟在线路由、工具预算和副作用触发的完整过程。
