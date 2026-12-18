# Assessor 训练数据

第一阶段使用 KoNViD-1k 的 1,200 段自然 UGC 视频及主观 MOS，后续再扩展 FineVD。这是本项目的替代训练数据，不是论文未公开的 Res-VQ，也不能由此声称复现了论文在恢复后视频上的结果。

2026-10-16 实际准备完成：1,200 段视频（2,412,945,110 字节、270,051 帧）的大小、SHA256、全帧解码、FPS 和时长均通过检查，无失败。已发布 960 条训练、240 条验证清单，归一化 MOS 范围为 5.5–91；新增数据准备测试 9 项通过。现有训练器 `MOSDataset` 实际读取两份清单及首训练样本成功，源 ID 与文件哈希均无跨集重叠。

## 准备与校验

在仓库根目录运行：

```bash
/data1/rrj/conda_envs/agentic_video/bin/python -B scripts/data/prepare_assessor_data.py --download
```

原始数据保存在 `/data0/rrj/datasets/KoNViD-1k`，包括 `videos/*.mp4`、原始 `labels.txt` 和带 LFS 校验信息的 `video_repository.json`。脚本默认使用 `https://hf-mirror.com`，支持 `--endpoint` 指定 HTTPS 镜像。

来源固定为：

- 视频镜像：[shuoxing/KoNViD_1k_videos](https://hf-mirror.com/datasets/shuoxing/KoNViD_1k_videos)，revision `f78418908e095639c815c5b75700dab5cfe0b128`。这是第三方 MP4 镜像，校验保证本地副本与固定镜像一致，不表示已与原始发布视频逐像素对照。
- MOS 标签：[VQAssessment/DOVER](https://github.com/VQAssessment/DOVER/blob/f1ddc96215bc7fbcf8f315c65d47905f339c3419/examplar_data_labels/KoNViD/labels.txt)，revision `f1ddc96215bc7fbcf8f315c65d47905f339c3419`。原始列为视频路径、时长、FPS、MOS；标签文件 SHA256 为 `0f738fd2831aab3eb8c9bac08fa79bb782ec9ea767866753b77e3515150333c5`。

脚本首先核对 1,200 个视频 ID 与标签一一对应，再验证全部视频的大小、SHA256、完整帧解码、FPS 和时长。下载通过临时 `.part` 文件提交；已有有效视频可复用，损坏视频移入带原文件哈希的 `.invalid-*` 文件保留。失败时写入数据根目录的失败报告，不发布训练清单；修复网络或文件后可重跑。

## 清单与划分

成功时生成 `data/assessor/train.jsonl`、`val.jsonl` 和 `provenance.json`，可直接匹配 `configs/train_assessor.yaml`。输出目录必须不存在，避免覆盖已有实验划分；已有数据的离线重新检查应指定新目录：

```bash
/data1/rrj/conda_envs/agentic_video/bin/python -B scripts/data/prepare_assessor_data.py \
  --output data/assessor-rechecked
```

MOS 显式使用理论量表端点归一化：`mos = (mos_original - 1) * 25`，不按全部样本的最小/最大值拟合，不把 PSNR、模型评分或合成强度当成主观 MOS。原始标签值保留在 `mos_original`。记录还包括视频 ID、绝对路径、校验值、时长、FPS 和实际解码结果；训练器读取 `video` 和 `mos`，不为 UGC 样本伪造某项恢复任务的 `focus`。

划分为 80% 训练、20% 验证，固定 seed=0，按源视频和精确文件哈希分组，避免相同文件跨集合；相同输入的顺序变化不影响划分。若没有重复文件，数量为 960/240。这是本项目定义的单次验证划分，不是 DOVER 官方实验 split，也未单独预留测试集；用于调参后的验证分数不应作为独立测试结果。不同文件编码的同源内容不能仅靠文件哈希检出。

配套空间编码器和SlowFast特征模型也已补齐，完整8B小规模训练检查已通过；正式训练步骤见 [ASSESSOR_TRAINING.md](ASSESSOR_TRAINING.md)。

## 验证代码

```bash
PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
/data1/rrj/conda_envs/agentic_video/bin/python -B -m pytest \
  tests/test_assessor_data.py -p no:cacheprovider \
  --basetemp /tmp/agentic-video-assessor-data-tests -q
```

## FineVD 后续扩展

2026-10-18 更新：用户已提供本地 `FineVD.zip` 和 `videos_all.zip`，实际位于 `/data0/rrj/datasets`。新增独立准备脚本 `scripts/data/prepare_finevd_data.py` 和训练配置 `configs/train_assessor_finevd.yaml`；使用原始 overall MOS 与包内 4058/1016 划分，完整解码通过后发布 `data/assessor-finevd`。视频包其余 1030 段没有原始 CSV 标签，不纳入训练。操作与评分口径见 [FINEVD_TRAINING.md](FINEVD_TRAINING.md)。下述未下载记录为 2026-10-16 的历史情况。

2026-10-16 查询 `IntMeGroup/FineVD` 镜像时其状态为 `gated: auto`；仓库描述要求向维护者申请，包含姓名、机构和用途。本轮未申请、未下载，不将其视为现成可访问数据。后续拿到访问权限后，应单独解析各维 MOS，明确整体质量列和原始量表；不能把不同维度混为一个 MOS 标签。
