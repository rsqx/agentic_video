# InternLM 视频质量 Assessor

对应论文 `/data1/rrj/papers/01_MoA-VR_2510.08508.pdf` III-D、III-E、IV-A：空间视觉编码器 + SlowFast 运动编码器，通过投影与文本 token 拼接输入 InternLM-8B；数值预测前一 token 的最后层隐状态经过两层 MLP，得到 MOS。训练目标为语言 CE + MOS L1，论文 LoRA rank 为 16。

论文只写了 InternLM-8B，没有准确的 Hugging Face checkpoint ID，也没有明确 Assessor 的空间编码器型号。代码提供 CLIPVisionModel 和 AutoModel 两种空间编码器接入方式；默认 CLIP ViT-B/32 是本项目选择。提示词、分段预处理、MLP 中间维度及 checkpoint 格式也为本项目定义，需与后续训练保持一致。已完成真实8B小规模训练链路检查，尚无正式训练的质量结果。按步骤训练见 [ASSESSOR_TRAINING.md](ASSESSOR_TRAINING.md)。

## 当前本地骨干

用户已提供 `/data0/rrj/models/InternLM3-8B-Instruct`，两份 YAML 均已配置该路径。目录包含配置、自定义模型/tokenizer 代码和两个 safetensors 分片（索引总计 17,608,482,816 字节 tensor 数据）。这是本项目选用的 InternLM3-8B-Instruct，论文仅注明 InternLM-8B，不代表已经确认同一 checkpoint。

当前共享环境为 PyTorch 2.13.0 / Transformers 5.17.0。原始 `AutoModelForCausalLM + trust_remote_code` 导入本地模型代码时缺少 `transformers.utils.LossKwargs`；另一现有 Transformers 4.57.6 环境也缺少这个接口。本轮未降级共享环境、修改模型目录或下载依赖。

两份 YAML 现在显式配置 `language_backend: internlm3_llama`。这一兼容运行时读取**原有 InternLM3 权重**，将其配置映射到 Transformers 原生 Llama 解码器：下载版本的 GQA、SwiGLU、RMSNorm、动态 NTK RoPE、残差结构和 tensor 命名相同。保留原 InternLM3 tokenizer，未替换为 Llama 模型权重。仅支持 `InternLM3ForCausalLM`，要求 `qkv_bias` 与 `bias` 一致；加载前以 meta 模型核对所有 safetensors tensor 名称和形状，加载后拒绝 missing/unexpected/mismatched keys。自定义或其他 InternLM checkpoint 可显式使用 `language_backend: auto`，依赖其 remote code 与环境兼容，代码不会自动切换模型。

验证通过：本地435个张量的名称/形状、完整8B严格加载、小型CPU解码器forward、原InternLM3 tokenizer；离线测试对照独立InternLM3解码公式验证短序列、动态RoPE扩展与恢复、padding。真实小checkpoint的严格加载、logits一致性和LoRA梯度/推理生效也已验证。主环境固定使用Transformers 5系列；FineVQ等旧运行时留在隔离环境。

配套CLIP ViT-B/32与官方Kinetics预训练SlowFast-R50已导出到 `/data0/rrj/models/assessor`，训练/推理配置已更新。默认推理的 `checkpoints/assessor_regression.pt` 仍需正式训练产物；小规模检查产物位于 `experiments/assessor-internlm-smoke/epoch-001`，只用于链路验证（注：该产物已于 2026-12-09 清理）。

资产检查会一次性列出所有缺项，在任何大模型分配之前执行。兼容探针只读取 safetensors 形状，运行小型 CPU 解码器和本地 tokenizer，不加载完整 8B 权重。资产未齐或探针失败时退出码为 2，即使语言探针自身已通过。

```bash
PYTHONDONTWRITEBYTECODE=1 /data1/rrj/conda_envs/agentic_video/bin/python -B scripts/eval/check_assessor.py
PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
/data1/rrj/conda_envs/agentic_video/bin/python -B scripts/eval/check_assessor.py --probe-language
```

## 接口与流程

```python
from baseline.agents import Assessor
from baseline.config import load_config
cfg = load_config("configs/baseline_p0.yaml")
assessor = Assessor(cfg["agents"]["assessor"])  # 不加载权重
result = assessor.assess(bgr_uint8_frames, focus="denoising")
mos = result["quality_0_100"]
raw = result["raw_score"]
```

- `assess()` 一次评估整段视频；空间分支按 `sample_frames` 均匀采样，运动分支使用全部帧。输入 BGR 转为 RGB。
- 运动分支切分连续 `motion_frames` 帧，末段重复尾帧补齐；短边 resize 后中心裁剪，按 mean/std 标准化，构造 SlowFast 双路径。每段产生运动 token，按时间拼接。非常长的视频超过 LLM 上下文时明确报错。
- 输出保留线性回归原始分数，`quality_0_100` 截断到目标范围。原始分数用于候选排序，避免范围截断造成排序信息丢失。
- `evaluate()` 返回旧五级严重度字符串，仅为 MOS 质量区间映射，不能用来诊断某类退化是否清除。`sample_stride` 仅兼容旧签名；InternLM 采样由独立的 `sample_frames` 控制。
- InternLM reflection 路径对全部可执行候选评分，选 MOS 最高者，再由 Identifier 检查目标退化；当前实现要求所有采样帧的目标退化均为 `very low`。P0 linear 路径记录 MOS 后继续后续任务。
- `pyiqa` / `stub` 模式仍需显式选择。独立六指标评估使用原来的 `baseline.iqa`。

## 本地资产约定

所有 Transformers/PEFT 加载使用 `local_files_only=True`；`internlm3_llama` 不执行原始模型代码，tokenizer 和 `auto` 分支按 `trust_remote_code` 配置从本地加载；不调用在线 chat 或下载模型。

| 配置 | 需要的本地资产 |
|---|---|
| `model_path` | 兼容 AutoModelForCausalLM 的 InternLM 目录，包含 tokenizer |
| `spatial_model_path` | 含 image processor 的 CLIPVisionModel 或 AutoModel 目录，forward 返回 `last_hidden_state` |
| `motion_model_path` | SlowFast **特征编码器** TorchScript 文件，接受 `[slow, fast]` NCTHW tensor 列表，返回 `[B,D]` 或 `[B,T,D]`；需移除分类头 |
| `regression_checkpoint` | 下面约定的已训练空间投影、运动投影、质量回归头 |
| `lora_path` / `spatial_lora_path` | 可选的本地 PEFT adapter 目录；用于加载已训练 LoRA |

`internlm_local` 可以加载已合并的模型；`internlm_lora` 额外要求 `lora_path`。未提供完整资产时明确报错，不退回 pyiqa，不使用随机初始化头评分。默认 `motion_dim=2304` 只是常见特征维度，必须与实际导出的编码器匹配；`spatial_dim` 默认读取空间模型 config，可手动配置。

投影层和质量头由 `InternLMQualityModel` 创建。训练或转换工具应使用同一模型定义，保存：

```python
torch.save(model.regression_state_dict(), "assessor_regression.pt")
```

文件精确包含 `spatial_projector`、`motion_projector`、`quality_head` 三个 state_dict，加载时严格核对键和形状。骨干/adapter另行保存。`scripts/data/prepare_assessor_assets.py` 提供官方 `.pyth` SlowFast checkpoint转换：移除分类头，对慢/快两路stage-5输出全局平均池化，再拼接成2304维；没有借用FineVQ微调参数，也不包含原论文的训练权重。

## 训练入口与数据

训练入口为 `scripts/train/train_assessor.py` 和 `configs/train_assessor.yaml`。独立空间编码器、SlowFast特征模型及MOS标注已经准备完成；训练时 `regression_checkpoint: null` 允许新建投影/回归头，指定已有文件则加载其参数作为warm start。推理仍拒绝缺失的回归checkpoint。

清单支持 JSON 数组或 JSONL，每行格式如下。`video` 可为视频文件或帧目录，相对路径以清单所在目录为基准；MOS 必须已显式归一化到 `[0,100]`，不把 PSNR 等指标自动当成主观 MOS。

KoNViD-1k 的固定版本下载、全量校验、MOS 归一化及训练/验证清单准备由 `scripts/data/prepare_assessor_data.py` 提供，见 [ASSESSOR_DATA.md](ASSESSOR_DATA.md)。生成的默认路径与 `configs/train_assessor.yaml` 一致。

```json
{"video": "clips/video001", "mos": 62.5, "focus": "denoising"}
{"video": "clips/video002.mp4", "mos": 43.0}
```

`focus` 可省略。训练和验证清单不得包含同一路径视频。按原始源视频分组划分的责任仍在数据准备阶段，应避免同一原视频不同退化版本跨训练/验证集。

```bash
/data1/rrj/conda_envs/agentic_video/bin/python -B \
  scripts/train/train_assessor.py --config configs/train_assessor.yaml
```

默认冻结语言/空间骨干，只训练它们的 rank-16、q_proj/v_proj LoRA，以及空间/运动投影和质量头；SlowFast 冻结。每次处理一段完整视频，通过梯度累积形成有效 batch，尾部不足组按实际样本数平均。目标为 causal CE + MOS L1，支持梯度检查点、有限值检查、梯度裁剪和验证 MOS MAE。当前支持 float32/bfloat16，未提供多 GPU 分布式或 float16 GradScaler。

每 epoch 导出 `epoch-001/assessor_regression.pt`、可选 `language_adapter/` 与 `spatial_adapter/`、tokenizer、`assessor.yaml`、训练元数据和 `training_state.pt`；根目录记录 `history.json` 与 `best_checkpoint.txt`。有验证集时按 MAE 选最优，否则按训练 loss。`training_state.pt` 保存 optimizer、历史/最佳指标和 RNG，可用 `scripts/train/train_assessor.py --resume <epoch-dir> --epochs <total-epochs>` 从完整 epoch 边界继续训练。训练中途终止时从上一个完整 epoch 重新开始；不支持 batch/step 级精确恢复。

```bash
/data1/rrj/conda_envs/agentic_video/bin/python -B scripts/eval/score_assessor.py \
  --assessor-config experiments/assessor-internlm-run1/epoch-001/assessor.yaml \
  --input /path/to/video.mp4
```

已用小型真实Llama/CLIPVision完成双分支LoRA训练、导出、重载及预测一致性测试；完整InternLM3-8B也已在2条真实KoNViD训练样本与1条验证样本上完成优化更新和导出。正式960/240训练尚未启动。

## 训练 forward

`InternLMQualityModel` 支持 `encode_spatial()`、`encode_motion()` 和训练 `forward()`。上述训练入口负责数据、骨干、PEFT adapter 和优化器；也可直接调用底层接口：

```python
out = model(
    visual_tokens=spatial_tokens, motion_tokens=motion_tokens,
    input_ids=text_ids, attention_mask=text_mask,
    labels=labels,                 # prompt 为 -100，数值响应及 EOS 为真实 token
    score_positions=positions,     # 每条 text_ids 中数值首 token 的前一位置
    mos=mos_targets,                # [B]，有效范围 [0,100]
)
out["loss"].backward()              # language_loss + quality_loss
```

推理时不传 labels/mos，文本停在 `The quality score is`，直接读取回归头，不调用generate解析数字。对于提供 `get_decoder()` 的骨干，训练和推理直接调用解码器，仅保留最后层隐状态；训练只对被监督的下一token位置计算词表logits，和完整causal CE的loss/梯度对照测试通过。已验证注入的LoRA仍生效。空间/运动token的语言标签自动补为-100，MOS L1以float32计算，避免将标注量化成bfloat16。

## 离线验证

```bash
PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
/data1/rrj/conda_envs/agentic_video/bin/python -B -m pytest tests/ \
-p no:cacheprovider --basetemp /tmp/agentic-video-assessor-refine-final -q
```

测试使用小型真实torch模块、模拟tokenizer/processor和本地临时特征模型；无需大模型、网络或GPU。当前完整测试138项通过，详见IMPLEMENTATION_STATUS.md。另已完成真实8B小规模训练，正式质量结论需要完整训练与独立评估。
