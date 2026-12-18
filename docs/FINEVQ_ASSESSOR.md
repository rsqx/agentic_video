# FineVQ Assessor 后端

本项目现在支持一个独立的 `finevq_local` 视频 MOS 后端。默认配置仍使用 `internlm_local`；FineVQ 只在显式传入 assessor overlay 时启用。

## 来源与推理契约

实现对齐 FineVQ 官方 `internvl/train/inference.py` 与 `internvl/model/internvl_chat_infer`：空间分支按 8 个 midpoint 帧采样，运动分支按 `max(32, 视频帧数)` 重采样，所有图像采用 448 方形 ImageNet 预处理。提示词和固定回答保持官方文本：

```text
Frame1: <image>
...
Frame8: <image>
Motion Feature: <image>How would you rate the overall quality of this video?
The overall quality of the video is excellent.
```

模型从最后一层 `hidden_states[:, -4, :]` 经过官方五层 ReLU `mlpscore` 输出 `score1`。Assessor 保留原始 MOS，`quality_0_100` 只用于现有排序接口的兼容等级；质量是否改善仍由 Identifier 复检决定。FineVQ 论文将 z-score 线性映射到 `[0,100]` 后计算 MOS，因此 overlay 的 `score_range` 为 `[0,100]`。

## 准备本地资产

需要 FineVQ 官方源码和 `IntMeGroup/FineVQ_score` 的完整本地 snapshot。代码会在启动 worker 前检查源码、配置、tokenizer、全部 safetensors 分片以及 `vision_model`、`language_model`、`slowfast_model`、投影层和 `mlpscore.fc1..fc5`。任何缺失、路径越界或严格加载报告中的 missing/unexpected/mismatched key 都会直接失败，不会用随机 MOS 头继续运行。

```bash
git clone https://github.com/IntMeGroup/FineVQ external/FineVQ
# 将 Hugging Face IntMeGroup/FineVQ_score snapshot 放到 /data0/rrj/models/FineVQ_score
```

FineVQ 官方依赖 Transformers 4.37.2，当前使用不继承父环境包的 `/data1/rrj/conda_envs/finevq-isolated`，配置已指向该解释器。旧 `finevq` 环境保留但不再用于默认 overlay。`requirements-finevq.txt` 包含隔离依赖；本机验证组合为 torch 2.4.1、torchvision 0.19.1、PEFT 0.10.0、NumPy 1.26.4。PyTorchVideo 0.1.5 使用旧 `torchvision.transforms.functional_tensor` 接口，worker 在导入前提供局部别名。解码使用 `eva-decord==0.6.1`，仍导入 `decord`。worker 设置离线变量，不会下载 SlowFast 或 Hugging Face 文件。安装与检查命令见 [DEPENDENCIES.md](DEPENDENCIES.md)。

## 检查与运行

```bash
cd /data1/rrj/code/agentic_video
ENV=/data1/rrj/conda_envs/agentic_video/bin/python
$ENV -B scripts/eval/check_assessor.py --assessor-config configs/assessor_finevq.yaml
$ENV -B scripts/eval/score_assessor.py --assessor-config configs/assessor_finevq.yaml --input /path/to/video.mp4
$ENV -B scripts/run/run_baseline.py --assessor-config configs/assessor_finevq.yaml \
  --input /path/to/video.mp4 --output experiments/finevq --qwen-model /path/to/Qwen2.5-VL-7B-Instruct
```

将 `configs/assessor_finevq.yaml` 的 `python` 改为独立环境解释器即可。`LocalFineVQBackend` 会启动一个常驻子进程并复用已加载模型；每次请求通过临时 `.npy` 传递完整 RGB 帧，调用结束或出错时自动清理。

2026-10-16 前序会话已完成真实推理：源码 `external/FineVQ`、完整权重 `/data0/rrj/models/FineVQ_score`（4 个 safetensors 分片）。严格资产检查返回 `ready=true`；8 帧 DAVIS aerobatics 输入得到 `raw_score=57.0`、运动采样 32 帧，证明真实推理链路已打通，不代表论文质量指标复现。适配层还处理了官方 config 相对 cwd 打开 `config.json` 的行为。

本轮在新隔离环境重新完成真实加载与推理：DAVIS slackline 的前 8 帧，raw MOS=46.25，运动采样 32 帧。与前序会话的 aerobatics 输入不同，两次分数不用于环境间数值对比。实际运行命令如下；临时输入若已清理，应替换为现有视频或帧目录。

```bash
CUDA_VISIBLE_DEVICES=1 PYTHONDONTWRITEBYTECODE=1 \
/data1/rrj/conda_envs/agentic_video/bin/python -B scripts/eval/score_assessor.py \
  --assessor-config configs/assessor_finevq.yaml --input /tmp/agentic-video-finevq-eight
```
