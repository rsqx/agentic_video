# Assessor 对比报告：run2（常量 LR） vs run4（cosine LR）

测试日期：2026-10-31
GPU：GPU6（`GPU-c69da17f-c414-b483-be50-4b93894fa0e9`），bf16，逐次运行前确认 0 计算进程
被测：`run2-e030`（常量 LR 2e-5，30 epoch）vs `run4-e021`（cosine 2e-5→0，best FineVD MAE）
覆盖层：`experiments/nontraining/inference/assessor-{run2-e030,run4-e021}-bf16.yaml`，除 3 个 checkpoint 路径外逐字节相同

## 0. 结论先行

| 问题 | 答案 | 证据强度 |
|---|---|---|
| FineVD 同域，谁更强？ | **噪声内打平**，不得宣称任何一方更好 | 差距 0.028 ≪ 1σ 0.13 |
| cosine 带来了什么？ | **平台期方差降约 11 倍**（sd 0.130 → 0.011） | 训练曲线，明确 |
| 跨域泛化有改善吗？ | **没有**。两个数据集上 MAE 都没变好 | 见下 |
| 排序能力（SRCC）有改善吗？ | **噪声内打平**，两个数据集均不含 0 外 | 95% bootstrap CI |
| 该选哪个 checkpoint？ | 无实质差别；若必须选，**cosine 的选择更可靠**（不靠运气） | — |

**最重要的一条：cosine 的收益是"稳定性"，不是"精度"。任何把它写成精度提升的说法都站不住。**

## 1. FineVD 同域（复用 history，未重跑）

run2 的 val 只有 FineVD，无 `by_dataset`；run4 用 `by_dataset.FineVD`。**不用 run4 的 pooled `mos_mae`（11.2111）**——它混了 FineVD+LSVQ。

| | run2 ep30 | run4 ep21 |
|---|---|---|
| FineVD MAE | 7.0750 | 7.0467 |
| PLCC | 0.87118 | 0.87566 |
| SRCC | 0.85956 | 0.86176 |
| samples | 1016 | 1016 |

差值 0.028，**远小于 1016 条验证集上 MAE 的 1σ ≈ 0.13** → 噪声内打平。

平台期（ep20–30，n=11）：

| | mean | sd | 极差 |
|---|---|---|---|
| run2 | 7.2579 | **0.1299** | 0.5157 |
| run4 | 7.0594 | **0.0114** | 0.0406 |

**cosine 的真实收益在这里：sd 小约 11.4 倍。** run2 的 best 出现在最后一轮且与 ep20 差 0.18，本质上是"随机挑了个稍好的时刻"；run4 从 ep20 起锁在 7.05–7.09。

> 同理，run4 内部也不得写"ep21 优于 ep30"。best 只是按 min val MAE 机械选出的最小值所在轮，是 ±0.01~0.04 的选择噪声。正确说法：**ep20–30 在噪声内打平**。

## 2. KoNViD 跨域（240 条，核心）

`data/assessor/val.jsonl`，两次运行使用同一 manifest（`manifest` 字段与 240 条 records 全部一致）。

| 指标 | run2-e030 | run4-e021 | 差 (run4−run2) | 95% bootstrap CI | 判定 |
|---|---|---|---|---|---|
| MAE | **16.237** | 16.927 | +0.690 | **[+0.084, +1.307]** | **run4 更差，CI 不含 0** |
| PLCC | 0.6467 | 0.6626 | +0.0159 | — | — |
| SRCC | 0.6295 | 0.6396 | +0.0112 | **[-0.032, +0.053]** | 噪声内 |

逐样本预测差（n=240）：

- mean **−0.869**，sd **5.026**，median −1.094，范围 [−16.75, +13.50]
- |Δ|>1：197 条（82.1%）；|Δ|>3：135 条（56.2%）；|Δ|>5：77 条（32.1%）
- `corr(Δ, run2_pred) = −0.027`，`corr(Δ, target) = 0.146`

**这两个相关系数接近 0，说明差异不是系统性偏移，而是大幅随机抖动。** 32% 的样本差异超过 5 分——两个 checkpoint 对同一视频的判断可以差很多。

**严重的尺度偏移（两者都有，不是本次对比的差异）**：预测均值 run2 37.10 / run4 36.23，而目标均值 **51.49**——两个模型在 KoNViD 上都低估约 15 分。这在 FineVD 上不存在，属于跨域校准崩塌。**绝对 MAE 在这种偏移下意义有限，SRCC/PLCC 才是更该看的指标。**

## 3. LSVQ 跨域（头部 300 条，同一批行）

按 TEST_PLAN 要求，**先冻结子集再跑两个 checkpoint**，避免 `--limit` 语义漂移：

`experiments/nontraining/cmp-run2e030-vs-run4e021/lsvq-head300.jsonl`
- 300 行，SHA256 `a14aa1c6983f9c2403ca156d2fa102a1d775cae90663fe0dc33733e43469f618`
- 首行 `yfcc-batch1/747.mp4`，末行 `yfcc-batch3/2376.mp4`
- MOS 均值 **58.6113**（sd 18.562），全集均值 54.4961

两次运行 `manifest` 字段相同、`samples` 均为 300、records 覆盖完全一致的 300 个 `video` 路径 → **同一批样本，SRCC 对照前提成立**。

| 指标 | run2-e030 | run4-e021 | 差 (run4−run2) | 95% bootstrap CI | 判定 |
|---|---|---|---|---|---|
| MAE | **12.264** | 12.817 | +0.553 | **[-0.065, +1.150]** | **跨 0，不能判定** |
| PLCC | 0.7438 | 0.7533 | +0.0095 | — | — |
| SRCC | 0.7242 | 0.7337 | +0.0094 | **[-0.018, +0.038]** | 噪声内 |

逐样本预测差（n=300）：mean **−1.285**，sd **5.467**，median −1.250，范围 [−16.00, +17.25]；|Δ|>5 占 34.0%；`corr(Δ, run2_pred)=0.067`、`corr(Δ, target)=0.201`。

**MAE 的 CI 跨 0 是关键**：KoNViD 上 run4 更差且显著，LSVQ 上方向相同但不显著。合起来是"**没有证据表明 cosine 改善跨域精度，KoNViD 上甚至有轻微的负面证据**"，不是"cosine 损害泛化"这种更强的断言。

> **绝对 MAE 不可横向比较**：本组是头部 300 条截断（MOS 均值 58.611 vs 全集 54.496，样本分布系统性偏高约 4.1 分），只可与本组内另一个 checkpoint 比，不可与组 1、组 2 的 MAE 并列，也不可与全量 LSVQ 结果比。

## 4. 跨域结论：两组同向吗？

**同向，但强度不同。**

- MAE：KoNViD +0.690（显著变差）、LSVQ +0.553（不显著变差）→ 方向一致，均不支持 cosine 改善精度
- SRCC：KoNViD +0.0112、LSVQ +0.0094 → 方向一致，量级几乎相同，**两处均在噪声内**

所以关于排序能力的诚实结论是：**cosine 可能带来极小的 SRCC 提升（+0.01 量级），但样本量不足以支持这个claim。** 两个独立数据集上方向一致这一点，是唯一让人倾向于"存在微小真实效应"的信号；但它仍然远小于噪声 CI 的宽度，不能写成结论。

## 5. 与 MoA-VR 闭环的关系

Assessor 在闭环里用于给候选排序，**SRCC 比 MAE 更重要**。按本次测量：

- 排序能力：两者在噪声内打平（+0.01，CI 跨 0）
- 校准能力（MAE）：run4 在 KoNViD 上显著更差，在 LSVQ 上方向相同

**因此从"服务闭环排序"的角度，没有理由换用 run4。** 换用 run4 的唯一正当理由是**训练稳定性**——checkpoint 选择不再依赖运气，这在需要重复实验时有工程价值，但不是质量收益。

## 6. 复现命令

```bash
cd /data1/rrj/code/agentic_video
GPU=GPU-c69da17f-c414-b483-be50-4b93894fa0e9
PY=/data1/rrj/conda_envs/agentic_video/bin/python
OUT=experiments/nontraining/cmp-run2e030-vs-run4e021

# 组 2：KoNViD 240 条（两个 checkpoint）
for R in run2-e030 run4-e021; do
  CUDA_VISIBLE_DEVICES=$GPU HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -B scripts/evaluate_finevq_dataset.py \
    --assessor-config experiments/nontraining/inference/assessor-$R-bf16.yaml \
    --manifest data/assessor/val.jsonl --output $OUT/konvid-$R.json
done

# 组 3：LSVQ 冻结头部 300 条（两个 checkpoint 跑同一文件）
for R in run2-e030 run4-e021; do
  CUDA_VISIBLE_DEVICES=$GPU HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -B scripts/evaluate_finevq_dataset.py \
    --assessor-config experiments/nontraining/inference/assessor-$R-bf16.yaml \
    --manifest $OUT/lsvq-head300.jsonl --output $OUT/lsvq-$R.json
done
```

耗时：KoNViD 460 s / 499 s；LSVQ 833 s / 1012 s。单进程峰值约 17.9 GiB，GPU6 每次运行前均确认 0 计算进程，未与其他用户并发。

## 7. 产物清单

| 文件 | 内容 |
|---|---|
| `konvid-run2-e030.json` / `konvid-run4-e021.json` | 240 条逐样本预测 |
| `lsvq-run2-e030.json` / `lsvq-run4-e021.json` | 300 条逐样本预测 |
| `lsvq-head300.jsonl` | 冻结的 LSVQ 子集（sha256 见 §3） |
| `logs/*.log` | 四次运行的完整日志 |

## 8. 本报告明确拒绝的说法

- ❌ "run4 在 FineVD 上更好"（差 0.028 ≪ 1σ 0.13）
- ❌ "ep21 优于 ep30/ep22"（选择噪声）
- ❌ "cosine 改善了跨域泛化"（两数据集 MAE 均未改善，KoNViD 显著变差）
- ❌ "cosine 提升了排序能力"（SRCC 提升在噪声内，CI 跨 0）
- ❌ 用 run4 的 pooled MAE 11.2111 与 run2 的 7.0750 对比（不同量纲）
- ❌ 把 LSVQ head-300 的 MAE 与其他组或全量 LSVQ 并列

**唯一可写进论文/报告的正向结论：cosine LR 使 FineVD 平台期的验证 MAE 方差降低约 11 倍（sd 0.130 → 0.011），使 checkpoint 选择更可复现；精度与排序能力均无统计学可辨的改善。**
