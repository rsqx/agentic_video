# 依赖与隔离环境

2026-10-17：主流程通过 pip + 分层 requirements 管理；有 ABI 或 Transformers 版本冲突的视频模型使用独立 Python worker。`configs/baseline_p0.yaml` 与 `configs/assessor_finevq.yaml` 记录实际解释器，`environments/profiles.yaml` 汇总环境、Python 和 CUDA 工具链。不要把全部模型依赖安装到主环境。

| 环境 | Python | 核心版本 | 用途 |
|---|---|---|---|
| agentic_video | 3.11 | torch 2.13.0+cu130、Transformers 5.17.0、pyiqa 0.1.16 | 编排、Qwen、InternLM、评估和多数已有工具 |
| finevq-isolated | 3.11 | torch 2.4.1 / torchvision 0.19.1、Transformers 4.37.2、PEFT 0.10.0 | FineVQ |
| video-legacy | 3.10 | torch 1.13.1+cu117、torchvision 0.14.1、MMCV 1.7.2、MMEditing 0.16.0 / BasicSR 1.4.2、CuPy 11.6 | MAP-Net、DSTNet、RealBasicVSR |
| gimmvfi | 3.11 | torch 2.4.1+cu121、torchvision 0.19.1、timm 0.4.12、CuPy 12.3 | GIMM-VFI RAFT / FlowFormer |
| rainmamba | 3.10 | torch 2.1.1+cu121、torchvision 0.16.1、MMCV 1.7.2 | RainMamba 自定义 Bi-Mamba 扩展 |

## 文件与安装

`requirements.txt` 包含 `requirements/core.txt`、`models.txt` 和 `evaluation.txt`；开发、检索和量化分别放在 `dev.txt`、`retrieval.txt`、`quantization.txt`，按需安装。各 worker 有独立 requirements。`requirements-finevq.txt` 保留为兼容入口。

`environments/constraints/*.txt` 固定本机验证过的直接依赖版本；`environments/snapshots/*.json` 记录实际完整包清单和检查结果，包含检查时的 Python 与 CUDA 信息。快照是环境库存，不是带哈希的可移植锁文件；主环境还含原有服务的其他包。CUDA wheel 与本地编译产物受 Python、torch、平台和 GPU 架构约束。

新 worker 必须不继承父环境 site-packages。例如在相应 Python 版本下：

```bash
python3.11 -m venv /data1/rrj/conda_envs/finevq-isolated
/data1/rrj/conda_envs/finevq-isolated/bin/python -m pip install \
  -r requirements/finevq.txt -c environments/constraints/finevq.txt

/data1/rrj/conda_envs/agentic_video/bin/python -m pip install \
  -r requirements.txt -c environments/constraints/main.txt
# 可选开发依赖
/data1/rrj/conda_envs/agentic_video/bin/python -m pip install -r requirements/dev.txt
```

FineVQ、GIMM 和 RainMamba 需要 CUDA 12.1 的 torch wheel 时，可先从 `https://download.pytorch.org/whl/cu121` 安装对应版本；video-legacy 使用 `https://download.pytorch.org/whl/cu117`。不要让其他包自动升级 legacy 的 torch：`ptflops` 固定为 0.7.2.2。

video-legacy 的 MMCV 使用与 torch 1.13 / CUDA 11.7 匹配的预编译 wheel：

```bash
/data1/rrj/conda_envs/video-legacy/bin/python -m pip install mmcv-full==1.7.2 \
  -f https://download.openmmlab.com/mmcv/dist/cu117/torch1.13/index.html
/data1/rrj/conda_envs/video-legacy/bin/python -m pip install \
  -r requirements/video-legacy.txt -c environments/constraints/video-legacy.txt
```

## CUDA 工具链、RainMamba 和 FastLLVE

本机 `/usr/local/cuda` 为 CUDA 13，不能直接编译上述旧 torch 扩展。以下工具链已单独安装，不改变全局 CUDA：

```bash
/home/rrj/miniconda3/bin/conda create --yes \
  --prefix /data1/rrj/conda_envs/cuda121-build --override-channels \
  -c nvidia/label/cuda-12.1.1 \
  cuda-nvcc=12.1 cuda-cudart-dev=12.1 cuda-nvrtc-dev=12.1 cuda-cccl=12.1

/home/rrj/miniconda3/bin/conda create --yes \
  --prefix /data1/rrj/conda_envs/cuda118-build --override-channels \
  -c nvidia/label/cuda-11.8.0 \
  cuda-nvcc=11.8 cuda-cudart-dev=11.8 cuda-nvrtc-dev=11.8 cuda-cccl=11.8 \
  libcufft libcurand libcusolver libcusparse
```

RainMamba 必须使用仓库捆绑的 `causal-conv1d` 和带 `bimamba_type` 的 Bi-Mamba，不能用通用 PyPI Mamba 替换。先在干净 Python 3.10 环境安装 torch 2.1.1、torchvision 0.16.1、NumPy 1.26.4、packaging、ninja 和 wheel，然后运行：

```bash
PYTHONDONTWRITEBYTECODE=1 /data1/rrj/conda_envs/rainmamba/bin/python -B \
  scripts/train/install_rainmamba_extensions.py \
  --cuda-home /data1/rrj/conda_envs/cuda121-build \
  --wheel-dir /data1/rrj/conda_envs/.agentic-video-wheels --jobs 4
```

安装器从 NVIDIA pip 包加入编译所需头文件与动态库，构建 MMCV，然后复制 RainMamba 源码到临时目录，强制本地构建带 `+rainmamba` 标识的扩展 wheel，再安装到当前解释器。共享的 `external/` 源码保持原状。MMCV 按本机 RTX 4090 的 8.9 架构构建，迁移 GPU 时须调整并重建。

本次三个 wheel 已编译成功，保存在 `/data1/rrj/conda_envs/.agentic-video-wheels`；校验值见 `environments/rainmamba-wheels.sha256`。它们只适用于上述 Python / torch / CUDA 组合。复用本机 wheel 时：

```bash
/data1/rrj/conda_envs/rainmamba/bin/python -m pip install --no-deps \
  /data1/rrj/conda_envs/.agentic-video-wheels/mmcv_full-1.7.2-cp310-cp310-linux_x86_64.whl \
  /data1/rrj/conda_envs/.agentic-video-wheels/causal_conv1d-1.0.0+rainmamba-cp310-cp310-linux_x86_64.whl \
  /data1/rrj/conda_envs/.agentic-video-wheels/mamba_ssm-1.0.1+rainmamba-cp310-cp310-linux_x86_64.whl
/data1/rrj/conda_envs/rainmamba/bin/python -m pip install \
  -r requirements/rainmamba.txt -c environments/constraints/rainmamba.txt
```

工具配置中的 `cuda_home` 仅传递给对应子进程，同时设置环境内 NVIDIA 动态库路径，避免使用全局 CUDA 13。

### FastLLVE 的 IALUT 扩展

FastLLVE 的 `IALUT` 不是 pip 依赖，也不由 `install_rainmamba_extensions.py` 构建。它在同一个 rainmamba 解释器里单独编译，使用同一套 CUDA 12.1 工具链：

```bash
PYTHONDONTWRITEBYTECODE=1 /data1/rrj/conda_envs/rainmamba/bin/python -B \
  scripts/train/install_fastllve_extension.py \
  --cuda-home /data1/rrj/conda_envs/cuda121-build \
  --wheel-dir /data1/rrj/conda_envs/.agentic-video-wheels/fastllve --jobs 2
```

安装器把 `external/FastLLVE/models/IALUT/IALUT_transform` 复制到临时目录再构建，共享上游 checkout 保持不变；它会校验 `nvcc` 的 CUDA 版本与当前 torch 的 `torch.version.cuda` 一致，并把 `TORCH_CUDA_ARCH_LIST` 固定为 `8.9`（RTX 4090）。换 GPU 架构时须重建。

已验证 wheel：

```text
/data1/rrj/conda_envs/.agentic-video-wheels/fastllve/ialut-1.0.0-cp310-cp310-linux_x86_64.whl
206,362 bytes
SHA256 887f075387dd9ac589a49f6999d5e7a81981971b415c470deb09fb8dc6136673
```

`environments/profiles.yaml` 的 rainmamba 段用 `fastllve_extension` 单独记录这条构建链；`extensions` / `extensions_requirements` 仍然只描述 RainMamba 自己的两个扩展。`requirements/rainmamba-extensions.txt` 末尾有同样的构建说明，但那些行是注释，不会进入 pip 解析。

## 已处理的兼容问题

- 主环境 pyiqa 0.1.16 需要 Transformers >=5；FineVQ 的 Transformers 4.37.2 放在独立环境，不能降级主环境来兼容 FineVQ。
- 用 `eva-decord==0.6.1` 提供 `decord` 导入，替换内部 wheel 标签错误的上游 decord 0.6.0；无需手改包元数据。
- 删除同名但无关的 `clip` 包，使用 `openai-clip`。
- PyTorchVideo 0.1.5 使用旧 torchvision 模块名，FineVQ worker 提供局部兼容别名。
- GIMM 使用匹配旧代码的 timm / CuPy；对缺失的 `compile_with_cache` 提供 RawModule 兼容入口。
- GIMM 光流相关性金字塔在 64×64 输入时最粗层仅 1 像素，坐标归一化除零；默认探针增大至 128×128。实际输入也应满足最粗层两维均大于 1 的要求。
- DSTNet 发布的 Large 权重为 64 通道特征提取、96 通道递归分支，官方 YAML 却把特征提取宽度写成 96。项目通过 `network_options: {num_feat: 64}` 显式修正；仍使用官方 Deblur_L、30 个 block 和严格权重加载。
- RainSynAll100 源码的 `gap_before_final_norm=False,s` 和 RainVIDSS 的类注释缩进导致 Python 语法错误；worker 在临时副本中定点修正，结束后清理。共享源码不变。
- RainMamba 本地完整权重包含训练损失模块，构造时跳过 VGG16 / VGG19 在线初始化，随后严格加载完整 state_dict。各变体使用官方 Hilbert 网格：LWDDS / VRDS 为 5×256×256，RainSynAll100 为 5×128×128，RainVIDSS 为 7×128×128；短片或小图补边后裁回原始帧数与尺寸。
- video-legacy 同时安装 `tensorboard==2.21.0` 与 `tb-nightly==2.21.0a20251023`，两个 distribution **各自声明同一组 526 个 `tensorboard/` 文件，重叠 526/526**，没有任何一方独占。磁盘上的实际版本是 tb-nightly（`tensorboard.__version__ == 2.21.0a20251023`）；`pip check` 通过，因为 pip 不检查文件级冲突。根源在上游：`basicsr 1.4.2` 依赖 `tb-nightly`，`mmedit 0.16.0` 依赖 `tensorboard`，同时安装两者就必然发生覆盖。**不要卸载其中任何一个**——卸载会删掉共享的 `tensorboard/` 目录并破坏幸存者；与下面 opencv 的情况同理。需要干净环境时，两者都装、接受后者覆盖前者，并记录实际生效版本。
- 主环境同时存在 opencv-python 与 opencv-python-headless：facexlib 和 pyiqa / 其他既有包分别声明它们。当前导入与 pip check 已通过，检查器保留提示；不要直接卸载其中一个而遗漏共同的 cv2 文件，后续升级需要一起核对。
- MAP-Net 原 checkpoint 含旧 torch 的安全反序列化器不支持的元数据。使用现代 torch 安全加载并导出纯张量副本，原文件保留；配置指向 `_state.pth`：

```bash
/data1/rrj/conda_envs/agentic_video/bin/python -B scripts/data/prepare_legacy_weights.py \
  --input /data0/rrj/checkpoints/mapnet/mapnet_hazeworld_40k.pth \
  --output /data0/rrj/checkpoints/mapnet/mapnet_hazeworld_40k_state.pth
```

## 验证命令

```bash
/data1/rrj/conda_envs/agentic_video/bin/python -B scripts/maintenance/check_environment.py \
  --profile main --imports --cuda --snapshot environments/snapshots/main.json
/data1/rrj/conda_envs/finevq-isolated/bin/python -B scripts/maintenance/check_environment.py \
  --profile finevq --imports --cuda --snapshot environments/snapshots/finevq.json
/data1/rrj/conda_envs/video-legacy/bin/python -B scripts/maintenance/check_environment.py \
  --profile video-legacy --cuda-home /data1/rrj/conda_envs/cuda118-build \
  --imports --cuda --snapshot environments/snapshots/video-legacy.json
/data1/rrj/conda_envs/gimmvfi/bin/python -B scripts/maintenance/check_environment.py \
  --profile gimmvfi --cuda-home /data1/rrj/conda_envs/cuda121-build \
  --imports --cuda --snapshot environments/snapshots/gimmvfi.json
/data1/rrj/conda_envs/rainmamba/bin/python -B scripts/maintenance/check_environment.py \
  --profile rainmamba --cuda-home /data1/rrj/conda_envs/cuda121-build \
  --imports --cuda --snapshot environments/snapshots/rainmamba.json

CUDA_VISIBLE_DEVICES=1 PYTHONDONTWRITEBYTECODE=1 \
/data1/rrj/conda_envs/agentic_video/bin/python -B scripts/run/run_baseline.py \
  --probe --tools mapnet dstnet_gopro dstnet_gopro_large dstnet_dvd dstnet_bsd \
  rainmamba_lwdds rainmamba_synall100 rainmamba_vidss rainmamba_vrds \
  gimmvfi_r_arb gimmvfi_f_arb
```

环境检查验证版本、pip check、隔离性、导入及 CUDA 运算；模型探针进一步验证本地权重加载、forward、输出帧数/分辨率/FPS。单段探针不是论文效果复现，也不代表配置中全部 39 个工具均已验证。

本次五个环境的检查均通过；RainMamba 还完成了带 `bimamba_type='v2'` 的真实 CUDA 扩展计算。FineVQ、MAP-Net、DSTNet 四变体、GIMM 两变体、RainMamba LWDDS / VRDS / RainVIDSS、RealBasicVSR 与 FastLLVE 的真实推理均通过。RainSynAll100 的 138,739,712 字节本地 checkpoint 缺失 ZIP 中央目录，仍需补齐权重后复测；本次连接官方 Google Drive 下载域名超时。

video-legacy 的 2026-10-17 检查使用 `--imports` 而未使用 `--cuda`：当时 8 张 GPU 均有其他进程，未为一次分配检查打扰他人。`checks.cuda` 沿用 2026-10-16 的结果（`1.13.1+cu117 11.7 NVIDIA GeForce RTX 4090`），其余检查为本次实测。有卡空闲时应补跑：

```bash
CUDA_VISIBLE_DEVICES='<空闲 GPU UUID>' \
/data1/rrj/conda_envs/video-legacy/bin/python -B scripts/maintenance/check_environment.py \
  --profile video-legacy --cuda-home /data1/rrj/conda_envs/cuda118-build \
  --imports --cuda --snapshot environments/snapshots/video-legacy.json
```
