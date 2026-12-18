# Identifier 把复合退化判成"过小"的根因与修复

日期：2026-11-02
对象：agentC 构造的 `gt_composite_v1`（80 例）+ Identifier `identifier-qwen-reds236-run1/epoch-011`
GPU：GPU7（`GPU-910e1310-cc8d-7eac-d983-4b67a0ad9df7`），每次运行前三次确认 0 计算进程 / 15 MiB

## 0. 结论先行

| 问题 | 答案 |
|---|---|
| 是模型太弱吗？ | **不是**。它在自身训练分布上 exact match 1.00（200 例 held-out） |
| 是数据集 severity 标错了吗？ | **不是**。PSNR 5.6–35.9 dB，退化是真实的、严重的 |
| 根因是什么？ | **训练/服务的退化顺序不一致**：训练先缩到 512 再退化，服务在原生 854 上退化 |
| 修哪里？ | **数据侧**。`--max-side 512`，不是改推理预算 |
| 修好了吗？ | **单退化 6 类全部 100% 检出**；整体触发 47/60 → 59/60 |
| 端到端质量变好了吗？ | **测不出来**。12 例太少（4 个 source，单个 case 就占 ΣΔ 的 73%），ΣΔPSNR +14.39 → +1.47 不足以说明任何事，见第 6、7 节 |

## 1. 现象

`gt_composite_v1` 上 4 例 smoke：

| case | 声明 | Identifier 判定 | agenda |
|---|---|---|---|
| `aerobatics_noise_medium_000` | noise=medium | **noise=low** | `[]` ← 不调工具 |
| `chamaleon_blur_medium_000` | blur=medium | **blur=low** | `[]` ← 不调工具 |
| `golf_compression_medium_000` | compression=medium | compression=medium | `[video_decompression]` |
| `gym_dark_medium_000` | dark=medium | dark=medium | `[brightening]` |

agenda 门槛是 `levels.index(severity) >= 2`（`loop.py:_eval_to_agenda`），`low=1` 不足以入列。
12 例 stratified formal 里也是同一个模式：noise/blur 反复落空。

## 2. 根因：退化施加的分辨率不同

- **训练**（`src/baseline/data/identifier.py:115-133`）：
  `clean → cv2.INTER_AREA resize 到 max_side=512（边长 //8*8）→ synthesize_video`
  协议记录 `max_side: 512`，真实样本 `clean_resize.output_hw = [288, 512]`
- **服务**（`gt_composite_v1`）：直接在原生 480×854 上 `synthesize_video`

之后两者都进 Qwen 处理器（`max_pixels=100352`，28 对齐），**都降到 224×420**。
差别在于退化是在哪个尺度施加的：在 854 上加的高频噪声，被随后的降采样平均掉了。

### 实测残留噪声（同一 seed、同一参数，经真实 `smart_resize`）

| 退化 | 训练顺序 σ | 服务顺序 σ | 比值 |
|---|---|---|---|
| noise | 8.85 | 6.04 | 0.68 |
| blur | 7.81 | 5.50 | 0.70 |
| compression | 5.97 | 4.43 | 0.74 |
| rain | 17.20 | 15.54 | 0.90 |
| dark | 37.37 | 37.57 | 1.01 |
| haze | 19.59 | 19.68 | 1.00 |

**6.04 正好落在模型自己训练阶梯的 `low`（5.9）上。模型的判断相对它的训练分布是对的。**

这解释了为什么 dark / haze / rain 不受影响：它们是低频或全局变化，不依赖高频能量，
降采样不会削掉；而 noise / blur / compression 的高频成分会被平均掉。

## 3. 已否决的方案：提高 `max_pixels`

直觉上把推理分辨率提上去就能让噪声"回来"。4 例单例上确实有效（100352→275000，全部触发），
但**它在破坏模型既有的能力**：

| max_pixels | in-distribution exact | noise active acc |
|---|---|---|
| 100352（训练值） | **1.000** | **1.000** |
| 275000 | 0.940 | **0.806** |

200 例 held-out（`agentic-video-identifier-reds-v1/test.jsonl`）上的结果。
显存几乎不变（15.55 → 15.64 GiB），所以不是显存问题，是模型没见过这个分辨率。

**结论：不能靠改推理预算解决。** 也不该为了一个数据集去改所有基准的默认值。

## 4. 采纳的修复：`--max-side 512`

`src/baseline/benchmark/gt_dataset.py`：

- 新增 `DEFAULT_MAX_SIDE = 512` 与 `_resize_clean()`，几何与
  `baseline.data.identifier` **完全一致**（INTER_AREA，边长 `//8*8`）
- `plan_dataset` / `prepare` / `load_clip` 传递 `max_side`
- `_verify_written`、审计路径、`_resume_problems`、manifest、metadata、`protocol.json` 全部跟随
- `protocol.json` 新增 `max_side` 与 `degradation_order`（`resize_then_degrade` / `degrade_native`）
- **默认 `None`，v1 原生行为逐字节不变**

854×480 → **280×512**，与 identifier protocol 记录一致。

### 实测效果（60 例 train+val，同一模型、同一 100352 预算、同一 case 集合）

| 指标 | 修复前（原生） | 修复后（max_side=512） |
|---|---|---|
| 任意触发 | 47/60 | **59/60** |
| 逐退化检出 | 60/120 (50.0%) | **85/120 (70.8%)** |
| 单退化案例 | 12/20 | **19/20** |
| 复合案例 | 35/40 | **40/40** |

逐退化：

| op | 修复前 | 修复后 |
|---|---|---|
| noise | 3/18 | **14/18** |
| blur | 3/16 | **15/16** |
| compression | 1/23 | 5/23 |
| dark | 20/22 | 19/22 |
| rain | 21/21 | 21/21 |
| haze | 12/20 | 11/20 |

修复后在 8 例抽样上做三选一直接对比（shipped / 提高预算 / 训练顺序）：
**训练顺序 7/8，提高预算 6/8，原样 2/8**。且只有训练顺序能救 compression
（`orchid_compression_medium_000`：原生 low → 训练顺序 medium，提高预算仍 low）。

## 5. 剩余局限（**不是回归**）

修复后**单退化 6 类全部 100% 检出**（noise 3/3、blur 3/3、compression 4/4、dark 4/4、rain 3/3、haze 2/3）。
剩余漏检集中在 3-op 复合：

| op | 单例 | 复合 |
|---|---|---|
| noise | 3/3 | 11/15 |
| blur | 3/3 | 12/13 |
| compression | 4/4 | **1/19** |
| dark | 4/4 | 15/18 |
| rain | 3/3 | 18/18 |
| haze | 2/3 | 9/17 |

这是 Identifier 在**多种退化同时存在**时的固有分辨能力限制，与分辨率无关：
提高 `max_pixels` 也修不好 compression（275000 时仍是 3/23）。

**不要把它写成"数据集还有问题"。** 正确说法是：该 Identifier checkpoint 能可靠处理单一退化，
复合场景下的逐项分辨是已知能力边界，需要单独评估/训练，不属于本次数据构造缺陷。

## 6. 闭环验证：诊断明显改善，端到端质量**未定**

12 例 stratified 闭环（同一模型、同一工具集、同一 case 顺序），
`partial12-gtc`（原生数据集）vs `partial12-gtc-ms512c`（修复后数据集）：

### 6.1 诊断（Identifier 首轮判定 → agenda）

| 指标 | 修复前 | 修复后 |
|---|---|---|
| agenda 非空 | 7/12 | **12/12** |
| 逐 op 召回 | 9/24 (37.5%) | **15/24 (62.5%)** |
| 误报（agenda 里有但 case 没声明的 op） | 0 | 0 |

逐 op：

| op | 修复前 | 修复后 |
|---|---|---|
| noise | 3/5 | **5/5** |
| blur | 0/7 | **5/7** |
| compression | 0/4 | 0/4 |
| dark | 3/4 | 3/4 |
| rain | 1/1 | 1/1 |
| haze | 2/3 | 1/3 |

`haze` 少了一条：`cats-car_haze+blur_medium_001` 修复前判 haze=medium / blur=very low，
修复后判 haze=very low / **blur=high**。这不是"模糊盖过雾"，而是这把 case 的两个退化
在两种采样顺序下的相对可见度被互换了——训练顺序把模糊放大到可见，同时让雾掉到阈值下。
两侧都只报出 2 个退化中的 1 个。

### 6.2 闭环质量：**这 12 例证明不了"C 比 B 好还是差"**

| 指标 | 修复前 B | 修复后 C |
|---|---|---|
| ΣΔPSNR（12 例累加） | +14.391 | +1.468 |
| 去掉唯一大赢家 `cats-car_haze+blur` 后 | **+3.828** | **+1.468** |
| best / worst | +10.563 / −1.259 | +3.617 / −1.390 |
| 完成任务数 | 4 | 4 |
| 全部 12 例 source-cluster 均值 ΔPSNR (95% CI) | +1.199 [0.0, 2.357] | **+0.122 [−0.398, 0.577]** |

**ΣΔPSNR 的差距几乎全部来自一个 case。** 12 例只覆盖 4 个 source，
`cats-car_haze+blur_medium_001` 一个 case 就贡献 +10.563（占四个 source 之一）。
去掉它之后差距只剩 3.828 vs 1.468，而 C 轮的 95% CI 跨 0。

**所以正确的读法是：C 轮的优势不显著，B 轮的优势由单例驱动、同样不可靠。**
不能说"修复让质量变差了"。

逐例：

| case | done 前 → 后 | ΔPSNR 前 → 后 |
|---|---|---|
| `cats-car_haze+blur_medium_001` | `dehazing` → `(none)` | **+10.563 → 0** |
| `car-race_rain+blur+noise_medium_004` | `denoising` → `(none)` | **+1.532 → 0** |
| `aerobatics_compression+blur+noise_medium_002` | `(none)` → `motion deblurring` | 0 → −0.606 |
| `car-race_haze+dark+noise_medium_002` | `(none)` → `brightening` | 0 → −0.153 |
| `car-race_blur+dark_medium_001` | `brightening` → `brightening` | +3.554 → +3.617 |
| 其余 7 例 | 均 `(none)` | 0 → 0 |

### 6.3 机制归因：**我只能给出假说，现有数据不足以定论**

一个自然的解释是"修复前 Identifier 判得偏小，连没修好的工具也放行（`loop.py:145/278`
的验收门槛是 `very low`），修复后它能看见真实残留，于是开始拒绝"。
**这个解释与两条关键证据不符，不能直接采用：**

**反证 1：验收判定并没有系统性变严。**
若修复让 Identifier 整体"看得更清楚残留"，则所有 after 判定都应上移。实际不是：

| case | 修复前 selected 的 after 判定 | 修复后 |
|---|---|---|
| `cats-car_haze+blur_medium_001` | mapnet → `very low`（**放行**） | vrt_deblur → `high`（拒绝） |
| `car-race_rain+blur+noise_medium_004` | rvrt_denoise → `very low`（**放行**） | rvrt_denoise → `high`（拒绝） |

同样的工具、同样的评测逻辑，判定从 `very low` 跳到 `high`。这更像**输入分布外推**，
而不是"看得更准"。注意 `cats-car_haze+blur` 修复前的初始诊断根本没报 blur（判 `very low`），
修复后报 `blur=high` —— 同一段视频，两个顺序给出相反的相对可见度。

**反证 2：修复后的诊断有过冲，不是"更准"。**
把 12 例每个声明的 op 与真值（全部 `medium`）逐项比较：

| 指标 | 修复前 | 修复后 |
|---|---|---|
| exact match (=medium) | 5/24 | **4/24** |
| 平均带符号误差 | −0.96 级 | **−0.21 级** |
| 误差分布 | 偏低 12 例，偏高 4 例 | 偏低 9 例，**偏高 9 例** |

修复把系统性**低估**换成了**双向抖动**（11 处判成 high / very high）。召回升上去的代价是
分级失去校准。误差的绝对值分布并没有变好。

**结论：** 现有证据能支持的是"修复显著改变了 Identifier 对这个分布的行为"，
不能支持"修复让它更准，因此闭环质量应上升/下降"。要分离原因，必须做
**工具级 GT-PSNR 对比（绕过 Identifier 验收）**，见第 8 节。

### 6.4 一次被污染的实验（记录以免误读）

`partial12-gtc-ms512b` 那轮在父进程设了 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`，
`video-legacy` 环境的 torch 2.0 不认该选项，DSTNet 全家族 + mapnet 共 21 次调用

### 6.4 一次被污染的实验（记录以免误读）

`partial12-gtc-ms512b` 那轮在父进程设了 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`，
`video-legacy` 环境的 torch 2.0 不认该选项，DSTNet 全家族 + mapnet 共 21 次调用
全部报 `Unrecognized CachingAllocator option` 而失败（基线轮 0 个工具错误）。
该轮**作废**，上面所有闭环数字来自干净的 `partial12-gtc-ms512c`。

## 7. 这组测试能说明什么 / 不能说明什么

**能说明：**

1. **根因是确定的。** 训练/服务的退化顺序不一致，这一点由 σ 实测（8.85 vs 6.04）
   和 in-distribution 精度对比（1.000 vs 0.940）双重支撑，与闭环指标无关。
2. **修复方向是对的。** 把采样顺序对齐到自己训练分布，`blur` 从 0/7 变成 5/7，
   `noise` 从 3/5 变成 5/5，`chamaleon_blur` 从 `low` 变成 `medium`。
   60 例离线集上单退化 6 类全部检出。
3. **服务端方案被排除。** 提高 `max_pixels` 会破坏训练分布精度，有明确数据。

**不能说明：**

1. **不能说修复改善了端到端质量。** C 轮均值 +0.122 [−0.398, 0.577] 跨 0。
2. **不能说修复损害了端到端质量。** B 轮 +1.199 [0.0, 2.357] 的下界贴 0，
   且 ΣΔ 里 73% 来自单个 case。
3. **不能确定"验收门槛误放行"是主因。** 6.3 节的两条反证都不支持这个解释。
4. **不能确定复合退化下的逐项分辨能力。** 修复后 compression 仍是 0/4，
   haze 只有 1/3，而这两种 op 在离线 60 例上是 4/4 和 2/3——12 例样本量撑不起结论。

**根本限制：** 12 例 / 4 个 source，单例就能左右 ΣΔPSNR 和 source-cluster CI。
要回答"修复是否值得保留"，**12 例不够**，至少要跑完 `test_seen_combo` 与
`test_unseen_combo` 两个 cell 的全部 case，并做工具级 GT-PSNR 对比。

## 8. 建议的下一步（需决策）

1. **工具级 GT-PSNR 对比**（最有信息量、成本最低）：对 `car-race_blur_medium_000`、
   `cats-car_haze+blur_medium_001` 这类 case，直接比较各工具输出与 GT 的 PSNR/SSIM/LPIPS，
   **绕过 Identifier 验收**。这一步能干净地区分"工具真弱"与"验收过严"，不受 12 例样本量影响。
2. **扩样**：在 `gt-composite-v1-ms512` 的 test_seen_combo + test_unseen_combo 上
   各跑一轮完整闭环，才有资格谈端到端结论。
3. **校准评估**：修复后误差从"单向低估"变成"双向抖动"（偏高 9 处），
   若要保持分级语义，需要单独评估是否需要重新校准，而不是继续改顺序。

## 9. 复现命令

```bash
cd /data1/rrj/code/agentic_video
PY=/data1/rrj/conda_envs/agentic_video/bin/python

# 构建修复后的数据集
$PY -B scripts/prepare_gt_composite_dataset.py \
  --sources data/DAVIS/DAVIS-GT \
  --output data/benchmark/gt-composite-v1-ms512 \
  --splits train=16,val=4,test_seen_combo=4,test_unseen_combo=4 \
  --frames 16 --fps 24 --combo-sizes 2 3 --severity medium --seed 20261031 \
  --max-side 512

# 逐例测量 Identifier 判定（无需 GPU 的部分用 CPU，模型部分需 GPU）
CUDA_VISIBLE_DEVICES=GPU-910e1310-cc8d-7eac-d983-4b67a0ad9df7 \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 $PY -u -B scripts/validate_identifier_pixel_budget.py \
  --dataset data/benchmark/gt-composite-v1-ms512 \
  --identifier-config experiments/identifier-qwen-reds236-run1/epoch-011/identifier.yaml \
  --output experiments/nontraining/identifier-pixel-budget/validation-ms512.json \
  --budgets 100352 --cells train val
```

## 10. 产物

| 文件 | 内容 |
|---|---|
| `data/benchmark/gt-composite-v1-ms512/` | 80 例修复后数据集，审计 `ready: true` |
| `experiments/nontraining/identifier-pixel-budget/sweep.json` | 4 例 × 4 档像素预算 |
| `.../validation.json` | 60 例 × 4 档预算（原生数据集） |
| `.../validation-ms512.json` | 60 例修复后数据集 |
| `.../fix-directions.json` | 8 例三方案直接对比 |
| `.../in-dist-{100352,275000}/metrics.json` | 训练分布精度回归检查 |
| `scripts/{sweep,validate}_identifier_pixel_budget.py`、`compare_identifier_fix_directions.py` | 测量脚本 |
| `tests/test_gt_composite_dataset.py` | 新增 4 个 `max_side` 测试；40 passed |
| `experiments/benchmark/system/{partial12-gtc,partial12-gtc-ms512c}/` | 闭环对比两轮（后者为干净重跑） |
