# 视频任务与时间信息

本轮完成待办第 6 项的代码：视频输入时间信息、低帧率识别到插帧的自动任务规划，以及 H.264/丢帧退化协议。尚未验证完整 Qwen 模型的识别准确率。

## 与论文的对应关系

原文 `01_MoA-VR_2510.08508.pdf` 第 III-A 节、第 5 页明确写明：低帧率通过 frame dropping 合成，压缩通过 H.264 encoding 合成；第 IV-A 节指定 GIMMVFI 用于低帧率恢复。原文没有公开完整 CRF、丢帧倍率和五档强度的数值表。

`configs/baseline_p0.yaml` 与 `configs/moa_vr.yaml` 现在均显式选择 `schema: video8`。后者复用前者的本地多候选工具配置，启用 reflection。无 `schema` 的旧 Python 调用默认保留 `legacy_image8`。

| 视频识别键 | 含义 | 当前编排任务 |
|---|---|---|
| noise | 噪声 | denoising |
| compression | 视频编码伪影，如 H.264 | video_decompression |
| blur | 合并的模糊类别 | motion deblurring |
| dark | 低照度，保留项目既有命名 | brightening |
| low resolution | 低分辨率 | super-resolution |
| low frame rate | 低帧率 | video_frame_interpolation |
| rain | 雨 | deraining |
| haze | 雾 | dehazing |

`video_decompression` 使用已注册的 AverNet 作为视频全能恢复候选，没有把 JPEG 专用工具当作 H.264 解压缩模型。候选的真实恢复效果仍需实验验证。统一的 `blur` 当前交给既有去模糊候选，不表示已按模糊成因细分选型；其余任务保留原有映射。

## 视频识别与 FPS 传递

`Identifier.evaluate(frames, sample_stride=8, fps=...)` 在 `video8` 模式下要求有效 FPS，返回一个视频级八类结果。一次推理使用真实 video token 和 RGB 视频张量；不再逐帧独立识别。最多采样 `max_video_frames`（默认 16）帧，保持均匀采样间隔。短片段会减小 stride，尽可能观察至少两帧。

提示包含源 FPS、源帧数、原端点时间跨度、采样 FPS 和采样帧的时间戳。处理器禁止二次采样，Qwen 的 `second_per_grid_ts` 使用采样 FPS，避免把采样稀疏误认为源视频帧率降低。配置的 `reference_fps: 24` 是项目推理参考值，不是论文公开的阈值；低帧率严重度由模型结合视频与提示判断，代码没有通过固定 FPS 阈值替代模型输出。

编排器把 `medium` 及以上的低帧率结果加入插帧 agenda，Router 负责排序。主配置中保留 GIMM 的 RAFT、FlowFormer 两个候选。工具接收当前 FPS；插帧后的复检使用候选 FPS。reflection 的 MOS 后端仍先对候选评分排序，再由 Identifier 判断目标退化是否消除；图像 IQA/stub 分支的插帧成功判定也使用 Identifier。候选被拒绝并回滚时，帧与 FPS 一起恢复。linear 模式保持原有“执行并记录评分”的 P0 行为，不增加 reflection 或成功复检。

时间约定是保留原始端点：插帧后 `T_out=(T_in-1)*N+1`，`FPS_out=FPS_in*N`。`summary.json` 和 trial 记录源/候选 FPS；`endpoint_span_seconds` 指 `(T-1)/FPS`，不是容器的 `T/FPS` 播放时长。

输入仍使用现有恒定帧率接口。可变帧率视频需先显式转为 CFR；当前接口不保留逐帧原始容器 PTS。单帧输入没有可观察的运动过程。

## 退化合成

```bash
/data1/rrj/conda_envs/agentic_video/bin/python -B scripts/data/generate_degradations.py \
  --input /path/to/video_or_frames --output data/baseline \
  --protocol video8 --severity medium --seed 0
```

默认 `video8` 生成八种单退化、三种复合退化。`--protocol legacy_image8` 保留旧版 JPEG、motion/defocus 分离的协议。新协议使用真实 PyAV/libx264 编码再解码，最终写无损 PNG；不额外依赖系统 `ffmpeg` 命令。环境需已有 PyAV 及 libx264 编码器，缺失时直接报错。

项目自行定义的五档强度（依次 very low、low、medium、high、very high）：

| 参数 | 五档取值 |
|---|---|
| H.264 CRF | 18 / 23 / 28 / 33 / 38 |
| 丢帧倍率 | 2 / 3 / 4 / 6 / 8 |
| Gaussian blur sigma | 0.5 / 1 / 1.5 / 2 / 3 |

CRF 编码固定 `preset=medium`、`yuv420p`、单编码线程，清单记录 PyAV/libavcodec 版本。低帧率保留索引 `0,N,2N,...` 并令 FPS 除以 N；不足一整段的尾部裁去，不强行补尾帧或改变播放速度。输入至少需 N+1 帧，过短时在写出数据前拒绝。

每个 case 单独记录 FPS、帧数、保留源索引和时间戳。低帧率 case 的 `gt` 指向裁到相同末端时间的密集参考序列，供插帧恢复后评估。GT、保留源索引和合成标签只写入离线清单，不输入 Identifier。

例如 medium 下 18 帧、24 FPS 的视频保留索引 `[0,4,8,12,16]`，得到 5 帧、6 FPS；对应密集 GT 为前 17 帧、24 FPS。评估时需将所选 GIMM 配置的 `n_interp` 设为 **4**，得到 17 帧、24 FPS。工具默认倍率仍为配置中的 8，Router 当前只规划任务顺序，不自动修改倍率。`scripts/eval/eval_metrics.py` 继续严格检查帧数、FPS 和空间对齐，不默默截短或重采样 GT。

清单标识 `recipe=video_synthetic_proxy_v2`、`paper_exact_recipe=false`。噪声、雨雾、低照度等仍是项目代理实现；本次对齐八类任务、H.264 和丢帧机制，不代表完整复现未公开的 MoA-VD 数据生成过程。

## 验证命令

本轮全量结果：**156 passed，21 个第三方弃用警告**，新增视频任务测试 18 项。

```bash
PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
/data1/rrj/conda_envs/agentic_video/bin/python -B -m pytest tests \
  -p no:cacheprovider --basetemp /tmp/agentic-video-temporal-final -q
```

新增测试覆盖实际 H.264 编解码、实际 Transformers 视频预处理与时间 RoPE 输入、合成脚本/密集 GT、自动插帧规划、各 Assessor 分支下复检与回滚、不同候选倍率，以及后续工具的 FPS 传递。识别与工具规划集成测试注入预测结果，不证明完整 Qwen 的准确率或真实插帧质量。
