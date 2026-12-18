# Identifier 数据、训练与评估

第 5 项的代码入口已补齐：按源视频分组构造 train/val/test、video8 指令监督、Qwen2.5-VL 语言/视觉 rank-16 LoRA、产物加载和生成式评估。使用主环境 `/data1/rrj/conda_envs/agentic_video/bin/python`，无需安装新依赖。以下命令在项目根目录执行。

## 数据协议

Identifier 学习识别八种退化和五档严重度，不能直接用 KoNViD/FineVD 的 MOS 代替标签。推荐使用干净的 REDS/DAVIS 视频；REDS 目录是有序 PNG 序列。Vimeo90K triplet 只有三帧，不能直接运行需要至少九帧的本协议。

生成器先按原始 `source_id` 与完整源内容 SHA256 的连通分组划分，再抽取非重叠片段、合成退化。同一源 ID 下不同剪辑必须放在同组；完全相同内容的文件/目录别名也会合并。哈希不会识别经过重新编码的近似重复视频，跨数据集拼接时应在源清单中手动统一原始 ID。训练与评估再次检查源 ID、分组、哈希、源路径和输入路径的隔离，检查发生在 smoke 样本截断前。

默认每个源取一个最多 64 帧的片段，干净片段先使用 area resize 将最长边缩至最多 512，宽高向下取 8 的倍数；输入源必须至少 16×16、至少九帧。默认 11 个退化配方：八类单退化和 noise+dark、blur+low-resolution、haze+rain 三类复合，各四档强度，另加一条干净对照，共 **45 条/源/片段**。所有激活操作使用相同严重度，操作顺序保存在清单中；这是有限配方，未覆盖任意混合组合。增加 `--clips-per-source` 可取更多非重叠片段。

`very low` 专用于未施加该退化的标签；激活退化使用 `low/medium/high/very high`，对应 `src/baseline/degradations.py` 的 PARAMETERS 索引 1–4。索引 0 的微弱退化本生成器不使用。压缩为实际 H.264/libx264 编解码，低 FPS 为按 3/4/6/8 倍间隔保留帧并同步降低 FPS；源 FPS 必须不低于 reference，且降帧后必须低于 reference。其他强度沿用现有确定性代理参数。

这些是**项目合成标签**，不等同人类感知标注或论文未公开的精确 MoA-VD 配方。干净源本身若已有压缩、噪声等，会造成标签偏差；应先筛查源数据。最终输入无损 PNG 传输，避免落盘编码引入额外压缩标签。丢帧保留原时间端点对应；支持 CFR，不恢复 VFR 的原始 PTS。

准备全量 REDS 的示例（本轮未执行全量生成）。排除 REDS4 常用评测序列，避免与后续外部恢复评测重叠。目录必须不存在：

```bash
/data1/rrj/conda_envs/agentic_video/bin/python -B scripts/data/prepare_identifier_data.py \
  --source-root /data0/rrj/datasets/REDS/train_sharp \
  --exclude-source-ids 000 011 015 020 \
  --source-fps 24 --reference-fps 24 \
  --clip-frames 64 --clips-per-source 1 --max-side 512 \
  --seed 0 --output data/identifier
```

PNG 数据有大量重复内容，生成全量前应确认磁盘空间；通过更小的 `--max-side`、`--clip-frames` 或 `--severities medium` 缩减首轮规模，并在独立目录记录协议。改变像素尺度也会改变合成退化的视觉表现。

也可传入 `--sources sources.jsonl`：每行 `{"source_id":"original-video-001","video":"relative/path/to/clip","fps":24}`，路径相对于该清单。`fps` 只作为缺少 metadata.json 的帧目录回退值；视频使用自身 FPS。多个来自同一原始视频的片段必须共享 `source_id`。生成器拒绝不足三个独立源组的输入。

输出 `sources.json`（含别名与分组）、`protocol.json`（参数/版本/数量）、`train.jsonl`、`val.jsonl`、`test.jsonl` 和 `clips/`。每条清单包含完整八类 `labels`、可读 `messages`、来源、片段索引、resize、退化次序、种子和时间对应。训练从解码后的视频重建同一提示，不盲信可能过期的文本；采样 stride、帧上限、reference FPS 必须与 protocol.json 一致。

## 训练

`configs/train_identifier.yaml` 使用本地 `/data0/rrj/models/Qwen2.5-VL-7B-Instruct`，严格离线加载。语言 `q_proj/v_proj`、视觉 attention `qkv/proj` 配置为 rank16/alpha32 LoRA，冻结其余骨干；模块按完整路径选择，避免匹配到无关层。默认 bfloat16、梯度检查点、单 GPU、每次一段视频、梯度累积 4。最后不足四条时按实际组大小平均梯度。

训练与推理共享视频采样、RGB 转换、源/采样 FPS、时间戳提示以及 processor。processor 接收已采样视频和 sampled FPS，禁止二次采样。损失为 assistant JSON 和回合结束符的 causal CE；提示和视频 token 置 -100。代码比较完整序列与生成前缀的实际 token，边界不一致会拒绝训练。序列超过 `max_length` 时明确报错，请降低视频像素/帧预算，不会静默截断视觉 token 或目标。

先检查 GPU 当前空闲显存，再选择设备。7B 权重加训练激活的完整显存用量本轮尚未测成；仅权重本身已需约 16 GB，现有共享 GPU 空闲量会变化。

```bash
nvidia-smi
CUDA_VISIBLE_DEVICES=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
/data1/rrj/conda_envs/agentic_video/bin/python -B scripts/train/train_identifier.py \
  --config configs/train_identifier.yaml \
  --epochs 1 --max-train-samples 2 --max-val-samples 1 \
  --output-dir experiments/identifier-qwen-check-1
```

确认小规模运行后，正式训练命令如下；本轮未启动：

```bash
CUDA_VISIBLE_DEVICES=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
/data1/rrj/conda_envs/agentic_video/bin/python -B scripts/train/train_identifier.py \
  --config configs/train_identifier.yaml
```

每个 epoch 输出 adapter、processor、`identifier.yaml` 和训练元数据；`history.json`、`progress.jsonl` 保存损失、更新数、耗时和可用的峰值显存记录。按验证 CE 选择 `best_checkpoint.txt`；测试清单只检查隔离，绝不用于更新或 checkpoint 选择。验证 CE 不等于生成准确率，需独立运行下节评估。

每个完整 epoch 同时保存推理产物和 `training_state.pt`，其中包含 optimizer、历史指标、最佳验证指标以及 Python/NumPy/PyTorch/数据顺序 RNG。支持 epoch 边界断点续训；训练 epoch 中途终止时，会从上一个完整 epoch 重新开始。恢复时 `--epochs` 表示恢复后的总目标 epoch 数，不能小于等于 checkpoint 的 epoch。仍不支持 DDP 或量化训练，默认不使用 `device_map=auto`。

从 `epoch-001` 继续训练到总计 3 个 epoch：

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
/data1/rrj/conda_envs/agentic_video/bin/python -u -B scripts/train/train_identifier.py \
  --config configs/train_identifier.yaml \
  --resume experiments/identifier-qwen-run1/epoch-001 \
  --epochs 3
```

恢复必须使用同一 run 的输出目录；代码会拒绝缺少 `training_state.pt`、配置漂移或覆盖旧 epoch 目录的请求。

## 评估与接入主流程

将下面 epoch 路径替换为 best_checkpoint.txt 记录的实际路径。评估从真实生成结果计算完整八类准确率、全部类别同时正确率、每类五档混淆矩阵、每类 balanced accuracy、激活类严重度准确率、有效响应 ordinal MAE。解析失败计入准确率分母，混淆矩阵第六列记录 invalid；ordinal MAE 明确只统计有效响应，需同时查看失败率。I/O、processor、模型/OOM 错误会使评估失败，不能伪装成 JSON 解析错误。

```bash
CUDA_VISIBLE_DEVICES=1 /data1/rrj/conda_envs/agentic_video/bin/python -B \
  scripts/eval/evaluate_identifier.py \
  --config experiments/identifier-qwen-run1/epoch-001/identifier.yaml \
  --manifest data/identifier/test.jsonl \
  --output experiments/identifier-qwen-test-1
```

报告包含 `metrics.json` 与逐样本 `predictions.jsonl`。导出训练元数据提供 train 清单进行源隔离检查；外来 adapter 需要显式 `--train-manifest`。基础模型可以直接使用训练 YAML 评估，用同一测试集比较微调前后表现。`--max-samples` 只用于检查，会在报告标记 smoke_run；不要用此结果作为正式指标。

```bash
CUDA_VISIBLE_DEVICES=1 /data1/rrj/conda_envs/agentic_video/bin/python -B \
  scripts/run/run_baseline.py --config configs/baseline_p0.yaml \
  --identifier-config experiments/identifier-qwen-run1/epoch-001/identifier.yaml \
  --assessor-config configs/assessor_finevq.yaml \
  --input /path/to/video.mp4 --output experiments/identifier-enhancement-1
```

overlay 直接替换 Identifier 配置块，加载本地基础模型、导出的 processor 与 PEFT adapter；保持 Assessor 可独立选择，并保留现有多候选工具配置。

## 本轮验证记录

- 3 个本地 REDS 源（001、002、003），各取 9 帧、只合成 medium，`data/identifier-smoke` 中 train/val/test 各 12 条。该小样本只验证链路，不能作为正式训练数据规模。其 `sources.json` 可复用为 `--sources`，在新目录重新生成。
- 真实小型 Qwen2.5-VL + PEFT 完成语言/视觉参数反向更新、最后不足累积组处理、导出及通过生产 Identifier 加载接口重载，logits 一致；完整训练入口和独立进程评估 CLI 通过。使用本地完整 Qwen tokenizer 检查 JSON 与回合结束符的监督边界也通过。
- 完整 7B 的 2 训练/1 验证检查首次因共享 GPU 显存变化而 OOM，随后成功完成一次 LoRA 更新及导出。产物为 `experiments/identifier-qwen-smoke/epoch-001`，训练 CE=0.1931907、验证 CE=0.1534273、峰值 CUDA allocated=16.417 GiB。独立重载生成全部 12 条 smoke 留出样本，解析失败 0、severity accuracy=0.15625、exact match=0；只证明链路可运行。已有报告的 smoke 来源标记已依据 `training.json` 修正，未重新运行推理。以下是历史 smoke 运行命令（小样本链路验证）。正式训练已于 2026-10-17 由用户明确授权在卡 0 启动：配置 `configs/train_identifier_reds236.yaml`，输出 `experiments/identifier-qwen-reds236-run1`，日志 `experiments/identifier-qwen-reds236-run1.log`，3 epochs / 8550 train / 1035 val，`gradient_checkpointing: false`（峰值 CUDA allocated 24.995 GiB，满足单卡 >24 GiB 的调度要求）。`run_training()` 在输出目录已存在时抛 `FileExistsError`，且不保存优化器/RNG 状态、不支持续训，中断后必须换新输出目录。历史命令同样不能覆盖已有输出目录：

```bash
CUDA_VISIBLE_DEVICES=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
/data1/rrj/conda_envs/agentic_video/bin/python -B scripts/train/train_identifier.py \
  --config data/identifier-smoke/train-smoke.yaml --epochs 1 \
  --max-train-samples 2 --max-val-samples 1 \
  --output-dir experiments/identifier-qwen-smoke
```

> 注：`experiments/identifier-qwen-smoke` 的产物已于 2026-12-09 随仓库清理删除（只保留 run1/run2 两条主线的 identifier 权重）。上述 CE 数值为删除前的历史记录。

本轮新增 10 项专项测试，最终全量回归 **166 passed，21 个第三方 TorchScript 弃用警告**。全量回归命令：

```bash
PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
/data1/rrj/conda_envs/agentic_video/bin/python -B -m pytest tests \
  -p no:cacheprovider --basetemp /tmp/agentic-video-identifier-final -q
```

## 数据集版本与泄漏检查的路径回退

`training.json` 是**训练时刻**的快照：它记录的 `train/val_manifest` 指向导出当时的
数据集（如 `agentic-video-identifier-reds-v1`）。若数据集后来按新版本重建
（如 `agentic-video-identifier-reds-v2`），记录的路径会失效。泄漏检查不会跟随一个
不存在的记录路径，而是回退到**test manifest 的同级 `train.jsonl` / `val.jsonl`**，
并把被回退的旧路径写入 protocol 的 `dataset.manifest_fallbacks`。因此：

- 换数据集版本后，泄漏检查仍然按"test 同级目录"的 train/val 执行，不会因陈旧路径
  而失败或静默跳过；
- protocol 里能看到回退发生以及旧路径是什么；
- 若要显式指定（例如对比不同版本的 train split），在 benchmark 配置的 identifier
  条目写 `train_manifest:` / `val_manifest:`，显式值仍优先且必须存在。
``````

后续实验包括：完整 7B 的真实训练检查、正式规模合成/训练、干净独立视频与真实退化数据的八类识别评估，以及恢复任务中路由/候选选择效果。本轮代码测试不代表论文精确复现或真实识别有效性。
