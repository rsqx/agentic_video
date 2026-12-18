# Agentic Video Baseline — 实施蓝图 v2

> 目标：搭建视频多退化复合复原 baseline，对齐 MoA-VR (JSTSP 2025) 的 3-Agent 闭环架构，复用 `self_study/papers-repro/agenticir/codebase/` 已有实现。
>
> 创建日期：2026-10-14
>
> 实现进度更新（2026-10-16）：当前可执行命令及限制见 [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md)。下文保留早期规划，除明确更新的 Phase 4 外，不应假定规划脚本均已实现；性能目标和工期尚未由实验验证。

---

## 0. 战略总结

**避免重复造轮子**：`self_study/papers-repro/agenticir/` 已有**生产级 AgenticIR 代码**：
- `pipeline/iragent.py` — 完整 IRAgent + 回滚 + 重调度 (`IRAgent.roll_back`, `IRAgent.reschedule`)
- `llm/custom_api.py` — OpenAI-compatible 客户端，**已支持 DeepSeek / GLM / Zhipu**
- `llm/gpt4.py,llama.py,local_model.py,depictqa.py` — 多 LLM 后端
- `executor/` — 8 大图像 IR 工具族
- `exploration/explore.py,distill.py` — 经验库预蒸馏
- `memory/schedule_experience.json` — 已蒸馏的经验库
- `dataset/synthesize.py` — 退化合成

**实际增量**：fork agenticir → 加视频工具 + 三 Agent 拆解 + 切 LLM 后端 ≈ **1.5 周**。

---

## 1. 已完成（Phase 0）

```bash
mkdir -p src/baseline/{agents,tools,llm,orchestrator,utils} scripts configs tests docs data external checkpoints

# 11 个工具仓库软链（已建好）
ln -s /data1/rrj/code/self_study/HAT-main external/HAT
ln -s /data1/rrj/code/self_study/MambaIR-main external/MambaIR
ln -s /data1/rrj/code/self_study/NAFNet-main external/NAFNet
ln -s /data1/rrj/code/self_study/RealBasicVSR-inference external/RealBasicVSR-inf
ln -s /data1/rrj/code/self_study/RealBasicVSR-master external/RealBasicVSR
ln -s /data1/rrj/code/self_study/Real-ESRGAN external/RealESRGAN
ln -s /data1/rrj/code/self_study/2024-NeurIPS-AverNet-main external/AverNet
ln -s /data1/rrj/code/self_study/DSTNet-main external/DSTNet
ln -s /data1/rrj/code/self_study/Restormer-main external/Restormer
ln -s /data1/rrj/code/self_study/KAIR external/KAIR
ln -s /data1/rrj/code/self_study/FLAVR-main external/FLAVR
```

配置文件：
- `configs/llm.yaml` — DeepSeek/GLM/Zhipu 切换（OpenAI 兼容）
- `configs/moa_vr.yaml` — 主配置（agents + toolbox + 数据）
- `requirements.txt` — Python 依赖

代码骨架（已写）：
- `src/baseline/orchestrator/loop.py` — 3-Agent 主循环
- `src/baseline/orchestrator/experience.py` — 经验库检索
- `scripts/run/smoke_test_pipeline.py` — 端到端冒烟测试

---

## 2. 阶段化执行（每步含运行命令）

### Phase 1：环境 + LLM 后端冒烟（0.5 天）

**最关键风险点**——DeepSeek-V3 / GLM-4 / Zhipu 在 routing 类复杂推理任务上**未公开 benchmark**。

```bash
# 1.1 切到 conda venv (Python 3.11, PyTorch-friendly)
source /data1/anaconda3/bin/activate agentic_video
python --version  # 应: Python 3.11.x

# 1.2 装所有运行时依赖
pip install "setuptools<70" wheel
pip install -r requirements.txt

# 1.3 注入 API key 到环境（重要：永不入代码）
export DEEPSEEK_API_KEY="sk-your-key-here"
export ZHIPU_API_KEY="your-key"
export DASHSCOPE_API_KEY="your-key"

# 1.4 单独跑通 LLM 后端（agenticir 已有）
cd /data1/rrj/code/self_study/papers-repro/agenticir/codebase
# 编辑 config.yml: LLM_BACKEND: custom, BASE_URL: deepseek/api.deepseek.com/v1
cp config.yml config.yml.bak
# 然后用 DeepSeek 跑 smoke test
python scripts/smoke_test_llm_backends.py --backend custom --model deepseek-chat
```

**通过判据**：3 个测试用例（多退化调度、排他性检查、JSON 输出）每个 ≤ 60s 出响应，且 JSON 格式正确率 ≥ 90%。**若失败，回退方案：直接用 OpenAI API，预算上 GPT-4o-mini，~$0.15/百万 token。**

### Phase 2：数据准备（MoA-VD-like + Res-VQ-like）— 1 天

```bash
# 2.1 合成 MoA-VD：300 个 4K 视频 → 8 类复合退化
cd /data1/rrj/code/agentic_video
python scripts/01_synth_degraded_videos.py \
    --source /data1/rrj/code/self_study/DAVIS-test/ \
    --output data/MoA-VD/ \
    --num 300 \
    --degradations noise,blur,haze,rain,low-light,jpeg,compression,low-res

# 2.2 抽样标注退化类型 + 严重度（300 张 × 8 类 × 5 等级 = 12000 标签）
# 用 DeepSeek-VL 或 GLM-4V 给每帧打退化标签
python scripts/01b_label_degradations.py \
    --videos data/MoA-VD/ \
    --output data/MoA-VD/labels.json \
    --backbone deepseek-vl   # 或 glm-4v

# 2.3 为 Res-VQ-style 数据准备"低质量视频"
# 2,000 个恢复后视频 + MOS 主观评分（可用现成数据集 PSNR/SSIM 当 proxy）
python scripts/01c_make_resvq.py \
    --videos data/MoA-VD/clean/ \
    --output data/Res-VQ/ \
    --num 2000
```

### Phase 3：𝒜ᵢ 微调（Qwen2.5-VL-7B LoRA）— 1.5 天

```bash
# 3.1 LoRA 配置
python scripts/02_finetune_identifier.py \
    --base Qwen2.5-VL-7B-Instruct \
    --train-data data/MoA-VD/labels_train.json \
    --val-data data/MoA-VD/labels_val.json \
    --output checkpoints/identifier_lora \
    --lora-rank 16 --lora-alpha 32 \
    --batch-size 4 --grad-accum 4 \
    --epochs 3 --lr 1e-4 \
    --gpus 0,1,2,3   # 4×A100 80GB

# 3.2 验证：与 zero-shot Qwen2.5-VL 对比
python scripts/02b_eval_identifier.py \
    --lora checkpoints/identifier_lora \
    --test data/MoA-VD/test_300_frames.json
# 通过判据: avg accuracy ≥ 80% over 8 degradations (MoA-VR 论文 87.2%)
```

### Phase 4：𝒜ᵤ 微调（InternLM-8B 多模态 MOS 回归 + LoRA）— 1 天

2026-10-16：已实现空间编码器 + SlowFast + InternLM + 两层质量回归头及 CE+L1 训练入口，包含双分支 rank-16 LoRA、验证及推理产物导出，详见 [INTERNLM_ASSESSOR.md](INTERNLM_ASSESSOR.md)。完整 8B 训练仍需配套特征模型及 MOS 数据；论文没有给出准确 HF checkpoint ID。

```bash
# 编辑配置中的本地特征模型、MOS 清单和全新输出目录后运行
/data1/rrj/conda_envs/agentic_video/bin/python -B \
    scripts/train/train_assessor.py --config configs/train_assessor.yaml
# 每 epoch 记录验证 MOS MAE；SRCC/RMSE 的正式基准仍待实验
```

### Phase 5：视频工具封装（1 天）

```bash
# 5.1 给每个视频工具写 wrapper（统一 Tool 接口）
ls src/baseline/tools/
# sr_video.py: BasicVSRpp, RealBasicVSR
# denoise_video.py: VRT, DSTNet
# derain_video.py: RainMamba
# lowlight_video.py: FastLLVE, RELLIE
# vfi.py: GIMM-VFI, FLAVR
# deblur_video.py: VRT-deblur

# 5.2 包装测试 (逐个跑通)
python scripts/04_smoke_video_tools.py \
    --tool BasicVSRpp \
    --input data/sample.mp4 \
    --output experiments/tools_test/

# 5.3 制作注册表：tools/__init__.py 中 load_toolbox(config) 返回 dict[subtask, list[Tool]]
```

### Phase 6：经验库预探索（2 天）

```bash
# 6.1 跑遍所有退化对的排列组合（约 8! / 2 = ~20k 排列 × 5 帧 = 100k 调用）
# 借鉴 AgenticIR/exploration/exhaust_seq.py，扩展为视频帧级
python scripts/05_build_video_experience.py \
    --videos data/explore_videos/ \  # 约 20 个干净视频
    --degradations config/all_pairs.yaml \
    --output memory/video_fail_rate.json \
    --gpus 0,1,2,3

# 6.2 用 DeepSeek-V3 蒸馏为自然语言规则
python scripts/05b_distill_experience.py \
    --input memory/video_fail_rate.json \
    --output memory/video_schedule_experience.json \
    --llm deepseek

# 6.3 验证：把经验库注入 router，比无经验提升
python scripts/05c_eval_experience.py \
    --test data/test_videos/ \
    --with-vs-without-experience
```

### Phase 7：完整 pipeline + MoA-VR Table 对齐（2 天）

```bash
# 7.1 完整推理
python scripts/06_run_video_agent.py \
    --config configs/moa_vr.yaml \
    --input data/test_videos/ \
    --output experiments/main_results/ \
    --llm deepseek \
    --tools image_tools+video_tools \
    --gpus 0,1,2,3

# 7.2 评估 6 个指标
python scripts/06b_eval_metrics.py \
    --results experiments/main_results/ \
    --gt data/test_videos_gt/ \
    --metrics psnr,ssim,lpips,maniqa,clipiqa,musiq
# 通过判据:
# 双退化 PSNR ≥ 21 dB (MoA-VR 23.47, baseline 期望 21~22 due to LLM swap)
# 𝒜ᵢ 准确率 ≥ 80%
# 𝒜ᵤ SRCC ≥ 0.85

# 7.3 Ablations (Tables IV-VII 对齐):
python scripts/06c_ablation.py \
    --ablate-without reflection \
    --ablate-without rollback \
    --ablate-without experience \
    --ablate-random-tools
```

---

## 3. 关键架构决策记录

### 3.1 LLM 后端选型矩阵

| 维度 | DeepSeek-V3 | GLM-4-Plus | Qwen2.5-Max | (回退) GPT-4o-mini |
|---|---|---|---|---|
| 中文 routing 稳定性 | ★★★★ | ★★★★★ | ★★★★ | ★★★★★ |
| 复杂 JSON 格式输出 | ★★★★ | ★★★★ | ★★★★ | ★★★★★ |
| 价格 (元/百万 token) | ~2 | ~7 | ~4 | ~30 |
| 视觉模型 | DeepSeek-VL | GLM-4V | Qwen2.5-VL | GPT-4V |
| 推荐用 | ✓ 路由 | ✓ 备选 | ✓ 视觉一致 | ✓ 最后回退 |

### 3.2 自包含 vs 复用 agenticir 的边界

**复用**：
- 全部 LLM 后端（`llm/{custom_api,base_llm,gpt4,llama,depictqa,local_model}.py`）
- 8 大图像工具族定义（`executor/*/tools/` 与 `executor/*/__init__.py`）
- 经验库蒸馏脚本（`exploration/{explore,distill}.py`）
- 退化合成（`dataset/synthesize.py` + `degradations.txt`）
- 评估（`eval/{compare_methods,compute_scores}.py`）

**重写**（视频专有）：
- `src/baseline/tools/*.py`：视频变体工具
- `src/baseline/orchestrator/loop.py`：3-Agent 拆解（已写骨架）
- `src/baseline/agents/{identifier,router,assessor}.py`：3 个独立 Agent 类
- `src/baseline/orchestrator/experience.py`：视频版经验库

### 3.3 风险与 Mitigation

| 风险 | 概率 | 影响 | Mitigation |
|---|---|---|---|
| DeepSeek-V3 routing 漂移 | 高 | 中 (PSNR -1~2dB) | Phase 1 早期冒烟；fallback GPT-4o-mini |
| Qwen2.5-VL vision encoder 不识别 8 类 | 中 | 高 | 预实验不用 LoRA 看 zero-shot 准确率 |
| 视频工具权重加载失败 | 中 | 高 | 5.1 逐个 smoke test |
| 经验库蒸馏 budget 超时 | 中 | 低 | 减小排列数（8! → 4! 子集） |
| 30 × 1080P 视频推理太慢 | 高 | 中 | 用小尺寸 + 8-frame sample |

---

## 4. 复现 MoA-VR 论文的关键对照

| MoA-VR 报告 | 我们的目标 | 折扣理由 |
|---|---|---|
| PSNR 23.47 (双退化) | ≥ 21.0 | LLM swap -2dB |
| PSNR 22.94 (三退化) | ≥ 20.0 | LLM swap -2.5dB |
| 𝒜ᵢ avg acc 87.2% | ≥ 80% | 数据集是合成 vs MoA-VD 真值 |
| 𝒜ᵤ SRCC 0.9165 | ≥ 0.85 | Res-VQ 是合成 vs MoA 真标注 |
| Abaltion: -rollback MANIQA -3.6 | 类似 | 同架构同样有效 |

---

## 5. 进度追踪（边实施边更新）

- [x] Phase 0：脚手架 + 11 软链
- [x] configs/{llm,moa_vr}.yaml
- [x] orchestrator/{loop,experience}.py 骨架
- [x] scripts/run/smoke_test_pipeline.py（显式 mock 感知/评估 + 真实 CPU 工具）
- [x] 配置、工具适配、回滚和失败状态回归测试
- [x] Router 接入 CustomAPI，离线 smoke 通过；真实 API 验证待办
- [ ] conda env agentic_video + torch cu121
- [ ] Phase 1: DeepSeek/GLM backend smoke
- [ ] Phase 2: 数据合成
- [ ] Phase 3: 𝒜ᵢ LoRA
- [ ] Phase 4: 𝒜ᵤ LoRA
- [ ] Phase 5: 视频工具
- [ ] Phase 6: 经验库
- [ ] Phase 7: 完整 pipeline

---

**重要参考文献链接**：
- MoA-VR GitHub: https://github.com/MediaX-SJTU/MoA-VR （待开源主代码）
- AgenticIR GitHub: https://github.com/Kaiwen-Zhu/AgenticIR
- 复用自: `/data1/rrj/code/self_study/papers-repro/agenticir/codebase/`
