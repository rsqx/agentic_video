# InternLM Assessor 训练操作

> 当前状态（2026-10-16）：用户要求暂不训练，GPU 6 上的正式训练 PID 3280847 已用 `kill -TERM 3280847` 停止并确认退出。最后日志为 epoch 1、240/960 条样本、60 次更新，未完成首轮验证或 checkpoint 导出。`experiments/assessor-internlm-run1` 仅有配置和进度日志；运行日志为 `experiments/priority-run/assessor-train.log`。以下命令仅供以后明确恢复时参考，目前不会自动启动训练。

Identifier（Qwen 八类退化识别）的数据与 LoRA 训练为独立流程，见 [IDENTIFIER_TRAINING.md](IDENTIFIER_TRAINING.md)；本文的 KoNViD MOS 标签用于 Assessor。

在 `/data1/rrj/code/agentic_video` 下运行以下命令。使用现有主环境，无需再安装依赖。训练是单 GPU、每次一段视频、梯度累积的实现；`CUDA_VISIBLE_DEVICES=2` 是本轮检查所用设备，正式启动前请用 `nvidia-smi` 查看实时占用并选择显存充足的卡。

## 资产与数据

KoNViD-1k 数据及 `data/assessor/train.jsonl`（960）、`val.jsonl`（240）已准备完成，见 [ASSESSOR_DATA.md](ASSESSOR_DATA.md)。空间编码器为 OpenAI CLIP ViT-B/32；运动编码器为官方 Kinetics 预训练 SlowFast-R50，去分类头并全局平均池化，输出 2304 维。没有借用 FineVQ 的微调权重。CLIP 每帧保留 50 个 token，8 帧为空间前缀贡献 400 个 token。

本地路径由 `configs/train_assessor.yaml` 配置：

| 资产 | 路径 |
|---|---|
| 语言骨干 | `/data0/rrj/models/InternLM3-8B-Instruct` |
| 空间骨干及处理器 | `/data0/rrj/models/assessor/clip-vit-base-patch32-vision` |
| 运动特征编码器 | `/data0/rrj/models/assessor/slowfast-r50-features.ts` |
| 固定来源与 SHA256 | `/data0/rrj/models/assessor/provenance.json` |

资产准备脚本可重跑，复用校验通过的文件；导出失败的未提交目录需要人工检查或使用新的 `--root`，不会直接覆盖：

```bash
/data1/rrj/conda_envs/agentic_video/bin/python -B scripts/data/prepare_assessor_assets.py
```

仅准备阶段联网，运行时严格加载本地文件。CLIP 固定 revision 为 `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`，源权重按 SHA256 校验；SlowFast 来自 PyTorchVideo 官方 URL，按大小及官方对象 MD5 校验并记录 SHA256。SlowFast 导出调用已有的 `finevq-isolated` Python，不向主环境安装 PyTorchVideo。

训练前检查（允许新建回归头）：

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
/data1/rrj/conda_envs/agentic_video/bin/python -B scripts/eval/check_assessor.py \
  --training --config configs/train_assessor.yaml --probe-language
```

预期为 `ready: true`、`language_probe.status: compatible`。这一步不分配完整 8B 权重，不测量训练显存。普通推理预检仍要求已训练的回归权重。

## 先运行小规模检查

```bash
CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
HF_HUB_DISABLE_PROGRESS_BARS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
/data1/rrj/conda_envs/agentic_video/bin/python -u -B scripts/train/train_assessor.py \
  --config configs/train_assessor.yaml --epochs 1 \
  --max-train-samples 2 --max-val-samples 1 \
  --output-dir experiments/assessor-internlm-smoke
```

`output-dir` 必须不存在；本轮已生成的目录请保留，新检查可使用 `experiments/assessor-internlm-smoke-2`。检查使用真实 8B 骨干、真实完整视频、双分支 LoRA、反向传播及 checkpoint 导出；样本限制不会更改原始清单。两条样本以实际组大小进行一次优化更新。单条验证无法计算相关系数，因此 SRCC/PLCC 为 `null`，不是错误。这个产物仅验证训练链路，不适合实际质量排序。（注：`experiments/assessor-internlm-smoke` 产物已于 2026-12-09 清理，上述命令保留为历史记录。）

2026-10-16 本轮检查通过：73,162,753 个可训练参数，一次优化更新，训练 CE=4.6543、MOS L1=72.5273；训练与验证阶段105.73秒（不含模型加载和导出），进程峰值 CUDA allocated 为17.429 GiB。单条验证 MAE=48.8115；这是只更新一次的初始化阶段结果，没有质量有效性含义。显存实测只涵盖这三段视频，正式运行建议选择至少约24 GiB可用显存并观察实时占用，长视频和修改采样协议可能增加用量。

导出后已在独立进程重载两类LoRA与回归头，对 `10008004183.mp4` 完成8帧空间/200帧运动评分，原始分数0.267578125，说明产物可独立加载。分数接近初始化范围，不表示模型已学会MOS；首次独立推理在当前共享GPU上耗时数分钟，训练阶段耗时不能直接用作首次推理延迟估计。

## 正式训练

配置默认 `epochs=3`、学习率 `2e-5`、`gradient_accumulation=4`、LoRA rank16/alpha32、bfloat16、梯度检查点、最大梯度范数1。冻结语言/空间骨干和 SlowFast，训练语言与空间 q/v LoRA、两组投影及质量头。目标为 numeric-token causal CE + MOS L1。只在被监督的位置计算词表 logits，避免为视频前缀分配完整词表输出。

```bash
mkdir -p logs
nohup env CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  HF_HUB_DISABLE_PROGRESS_BARS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  /data1/rrj/conda_envs/agentic_video/bin/python -u -B scripts/train/train_assessor.py \
  --config configs/train_assessor.yaml \
  --output-dir experiments/assessor-internlm-run2 \
  > logs/assessor-internlm-run2.log 2>&1 &
```

正式训练曾启动，现按用户要求停止，详见页首。已有 run1 目录不能覆盖，未来启动示例改用全新的 run2。当前没有 optimizer/RNG 精确恢复，也没有此次正式训练的 checkpoint，不能从中断位置续训。960 条训练样本每 epoch 240 次更新，3 epoch 共720次更新；每 epoch 验证240条视频。用单卡运行即可，当前没有 DDP；同时指定多张可见卡不会自动切分模型。发生显存不足时先选择空闲卡；降低梯度累积不能降低单视频峰值，减少 `sample_frames` 会改变输入协议，应在新实验中记录。

查看进度：

```bash
tail -f logs/assessor-internlm-run2.log
tail -n 5 experiments/assessor-internlm-run2/progress.jsonl
cat experiments/assessor-internlm-run2/history.json
cat experiments/assessor-internlm-run2/best_checkpoint.txt
nvidia-smi
```

日志有 loading/ready 阶段，训练更新数、已处理视频数、平均 CE/L1、耗时与进程峰值 CUDA allocated GiB。`progress.jsonl` 默认每10次更新或验证样本写入，并记录首条与末条；`history.json` 在完整 epoch 后更新。验证输出原始回归分数的 MOS MAE、SRCC、PLCC；恒定预测的相关系数为 `null`。这里 PLCC 为直接 Pearson，没有进行非线性拟合。checkpoint 按验证 MAE 选择，SRCC/PLCC 用于辅助观察。MAE 使用0–100量表，除以25可换算到原1–5量表的误差。

## 使用训练产物

每 epoch 导出 `assessor_regression.pt`、`language_adapter/`、`spatial_adapter/`、`assessor.yaml` 和 `training.json`；导出 YAML 记录绝对资产路径，直接用于推理。

```bash
CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
/data1/rrj/conda_envs/agentic_video/bin/python -B scripts/eval/score_assessor.py \
  --assessor-config experiments/assessor-internlm-run1/epoch-001/assessor.yaml \
  --input /data0/rrj/datasets/KoNViD-1k/videos/10008004183.mp4
```

将路径改为 `best_checkpoint.txt` 记录的 epoch。必须使用完整 `assessor.yaml`，使两类 LoRA 和回归头一起加载。整体 baseline 同样可通过 `--assessor-config` 使用这个文件。未经训练的默认回归路径不应拿来评分。

每个完整 epoch 同时保存推理产物和 `training_state.pt`，其中包含 optimizer、历史指标、最佳验证指标以及 Python/NumPy/PyTorch/数据顺序 RNG。可从 epoch 边界断点续训；训练 epoch 中途终止时，会从上一个完整 epoch 重新开始。恢复时 `--epochs` 表示恢复后的总目标 epoch 数，不能小于等于 checkpoint 的 epoch。

从 `epoch-001` 继续训练到总计 3 个 epoch：

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
/data1/rrj/conda_envs/agentic_video/bin/python -u -B scripts/train/train_assessor.py \
  --config configs/train_assessor.yaml \
  --resume experiments/assessor-internlm-run2/epoch-001 \
  --epochs 3
```

恢复必须使用同一 run 的输出目录；代码会拒绝缺少 `training_state.pt`、配置漂移或覆盖旧 epoch 目录的请求。

KoNViD 是自然 UGC 替代数据，当前80/20划分没有独立测试集；验证结果不能当作论文 Res-VQ 或独立测试指标。论文未明确 CLIP 型号或精确 InternLM checkpoint，这些本地选择属于项目实现。

本轮全项目回归138项通过，执行命令：

```bash
PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
/data1/rrj/conda_envs/agentic_video/bin/python -B -m pytest tests \
  -p no:cacheprovider --basetemp /tmp/agentic-video-assessor-training-final-tests -q
```
