# FineVD Assessor 训练准备

本次只准备数据和配置，不启动训练。实际下载目录为 `/data0/rrj/datasets`，其中 `FineVD.zip` 是标签包，`videos_all.zip` 是视频包。

2026-10-18 全量准备已通过：5074 个已标注视频完成 CRC/SHA256/完整解码，排除两条训练侧验证重复后发布 **4056 训练 / 1016 验证**，`data/assessor-finevd/provenance.json` 为 `ready: true`。模型资产预检也为 `ready: true`。新增数据与解码专项测试 16 项通过；扩大管线回归 68 项通过、1 项旧工具数断言失败（测试要求4个去雨工具，当前配置按既有决定保留3个）。未进行 GPU 训练或质量有效性评估。

最终复核：训练器 `MOSDataset` 实际加载 4056/1016，跨集路径和 SHA256 交集均为0，训练/验证 MOS 范围均为0–100。隔行视频通过直接 PyAV 路径读到241帧，首帧 BGR 均值54.66391878858025，与独立解码一致。增加隔行标志分流回归后，数据与管线测试 **69 passed, 1 deselected**；唯一跳过项为上述已确认过时的工具数量断言。

## 标签协议

- 使用 `MOS_train.csv` / `MOS_val.csv` 提供的划分，原始为 4058 训练、1016 验证。实际发现两组文件名不同但 SHA256 相同的跨集视频；保留验证集、删除训练侧重复样本，最终预期 4056 训练、1016 验证。排除记录保留在 provenance。验证参与模型选择，不作为独立测试。
- 视频包共 6104 段；原始 CSV 未覆盖的 1030 段不纳入训练，名单保留在 provenance。
- 使用原始 `overall`（1–5），通过 `(overall - 1) * 25` 映射到 0–100，与现有 KoNViD 训练量表一致。
- 不混用 `MOSz_*.csv` 或 JSONL 中的另一套评分。六维原始 MOS 全部保留在 `mos_dimensions_original`，只有 overall 参与当前回归目标。不生成虚假的 focus 标签。
- 保留包内划分，校验视频 ID 和文件 SHA256 跨集无交集；不能据此排除重新编码的同源内容。

## 数据准备

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
/data1/rrj/conda_envs/agentic_video/bin/python -u -B scripts/data/prepare_finevd_data.py \
  --root /data0/rrj/datasets --output data/assessor-finevd --workers 2
```

脚本解压已标注视频到 `FineVD/videos`，校验 ZIP CRC、SHA256、FPS、全部帧和帧数。全部通过后提交 train/val 清单和 `provenance.json`；失败不会发布可训练清单。输出目录必须不存在。逐视频结果缓存在 `FineVD/decode_audit_v1`，复用前重新核对视频 SHA256；已存在的相同视频可复用，不同内容会拒绝覆盖。ZIP CRC 仅证明本地归档完整性，没有上游校验值时不能声明已验证发布者真实性。

验收发现一段隔行扫描视频 `0_05_00_1528200248.mp4` 在当前 OpenCV 构建中转为 BGR 时静默返回全黑或未初始化像素。`baseline.video_io.read_video` 先通过 PyAV 检查首帧隔行标志，隔行视频直接由 PyAV 解码，不依赖全黑检测；普通视频首帧全零也会触发独立解码核验。读取时忽略无效编码的容器文本元数据，保留原文件与像素内容，不转码数据。脚本对隔行视频增加独立解码检查。

## 后续训练

配置：`configs/train_assessor_finevd.yaml`，独立输出目录，不修改 KoNViD 运行。

离线模型资产预检（不加载完整模型、不训练）：

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
/data1/rrj/conda_envs/agentic_video/bin/python -B scripts/eval/check_assessor.py \
  --training --config configs/train_assessor_finevd.yaml
```

启动前须按 CLAUDE.md 检查空闲 GPU 和显存/利用率约束；本配置不是已完成 GPU 标定的配置。取得训练授权并确认设备后运行：

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
/data1/rrj/conda_envs/agentic_video/bin/python -u -B scripts/train/train_assessor.py \
  --config configs/train_assessor_finevd.yaml
```

这是新数据集上的独立训练，不应对 KoNViD checkpoint 使用 `--resume`。如果要从 KoNViD 权重做迁移，应在新配置中指定双 LoRA 和回归头、建立新优化器，并使用新输出目录。当前不自动选取某个 KoNViD checkpoint，也不合并两个数据集。
