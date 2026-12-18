# Assessor 对比测试方案：run2（常量 LR） vs run4（cosine LR）

写作对象：接手测试的 agent 会话。你只需要按本文件执行，不需要重新推导背景。

## 1. 要回答的问题

本轮训练只改了一个训练参数——**学习率日程**：run4 把 run2 的常量 2e-5 换成 warmup 3% + cosine 衰减到 0，其余（数据、模型、LoRA r32/a64、dtype、epoch 数、batch）完全相同。

已观察到的事实：FineVD 同域 MAE 两者几乎持平（7.0467 vs 7.0750，差距小于 1016 条验证集的噪声），但 run4 在平台期的方差小 10 倍（sd 0.012 vs 0.124）。

所以测试要回答的不是"谁在 FineVD 上更强"，而是：

1. **同域**：两者是否真的有差异，还是差异在噪声内？
2. **跨域**：cosine 带来的稳定性，是否转化为更好的泛化？
3. **排序能力**：MoA-VR 闭环里 Assessor 用于给候选排序，SRCC 比 MAE 更重要。

## 2. 两个被测 checkpoint

| 代号 | checkpoint | 训练参数 |
|---|---|---|
| `run2-e030` | `experiments/assessor-finevd-run2-auto/epoch-030` | 常量 LR 2e-5，30 epoch |
| `run4-e021` | `experiments/assessor-finevd-run4-cosine/epoch-021` | cosine LR 2e-5→0，30 epoch，best FineVD MAE |

`run4-e021` 是 run4 的 best checkpoint（`best_checkpoint.txt` 指向它）。run2 的 best 是它自己最后一轮 epoch-030，两者都是各自 run 的最优。

> ⚠️ **上面这句是训练尚未结束时的瞬时观察，不是结论。** 只要 epoch-029/030 还没落盘，
> `best_checkpoint.txt` 随时可能被改写。报告里引用的 run4 路径**必须以训练完全结束后
> 重读的 `best_checkpoint.txt` 为准**；届时若 best 不再是 epoch-021，下面这两个 bf16
> 覆盖层里的三个 checkpoint 路径要一并替换、覆盖层重做，否则测试对象是错的。

**已备好 bf16 推理覆盖层**，两者除 checkpoint 路径外逐字节相同：

- `experiments/nontraining/inference/assessor-run2-e030-bf16.yaml`
- `experiments/nontraining/inference/assessor-run4-e021-bf16.yaml`

用 bf16 而非 float32：float32 训练峰值 42.8 GB，装不进共享卡（历史上已发生过 OOM 抢占）。

## 3. 三组测试

### 组 1 — FineVD 同域（复用已有结果，不必重跑）

run4 的 `history.json` 里已经有 FineVD 1016 条的验证结果，直接取：

- run4 ep21：`validation.by_dataset.FineVD.mos_mae = 7.0467`
- run2 ep30：`validation.mos_mae = 7.0750`（run2 的 val 只有 FineVD，无 `by_dataset`）

**不要**用 run4 的 `validation.mos_mae`（=11.3371，是 FineVD+LSVQ 混合值），那和 run2 不可比。

如需独立复核，可跑 `--manifest data/assessor-finevd-540p/val.jsonl --limit 200` 抽样。

### 组 2 — KoNViD 跨域（核心）

`data/assessor/val.jsonl`，240 条，与两个 run 的训练数据都不同域。

这是判断 cosine 是否真的改善泛化的关键。FineVD 同域已看不出差别。

**run2 已有基线**（epoch-015，非 epoch-030）：SRCC 0.6497 / PLCC 0.6680 / MAE 13.44。
→ 建议用 run2-e030 重跑一次，保证和 run4-e021 是同代码、同环境的对照。

### 组 3 — LSVQ 跨域（新，用于交叉验证，**只作 SRCC 参考**）

`data/assessor-lsvq/val.jsonl`（7186 条，**已做分位映射对齐到 FineVD 尺度**）。
未缓存的视频，CPU 上每条约 4 s；建议 `--limit 300` 只跑前 300 条。

**`--limit` 不是分层抽样，而是按文件顺序取头部。** `scripts/evaluate_finevq_dataset.py`
里是 `rows = rows[:args.limit]`（见该文件 `--limit` 分支），不是随机或分层抽取。
而 LSVQ 的 val.jsonl 每行只有 `filename / mos_original / video / dataset / mos`，
没有 source/content/split 字段，所以脚本层也**无法**做真正的分层——要做必须改代码并重跑。

头部截断带来的偏差是实测过的：前 300 条的 **MOS 均值 58.611**，全集均值 54.496。
准确的说法是——**截断样本的 MOS 分布系统性偏高约 4.1 分**，所以绝对 MAE 不可与
全量结果、也不可与其它数据集的 MAE 横向比较。**不要把它读成"MAE 会偏 4.1"**，
两回事：MAE 的偏移量取决于模型在这 300 条上的误差结构，没有直接换算关系。

因此本组结论的定位是：

- **SRCC / PLCC 可用**，但有一个前提：两次推理必须是**完全相同的 300 行**。
  去掉 `--limit`、换 manifest、换任何抽样参数都会破坏这个前提。
  → 报告里附证据：两次运行的 **manifest 行数**一致 + 输出 json 里的
  **`samples` 字段**一致。对不上就说明不是同一批样本，SRCC 对照作废。
- **绝对 MAE 不可比**，也不可与组 1、组 2 的 MAE 并列比较。报告里必须写这句话。
- LSVQ 的 MOS 本身就是 pairwise 拟合后经分位映射的，绝对误差的意义本来就弱于排序。

> 另一种做法是全量 7186 条（约 8 h）以消掉偏置，但本轮不做：训练期间的 LSVQ 曲线
> 早期（ep1–08）波动后均值就停在 14.21 附近、其后无趋势（见 §6），全量跑出来大概率
> 仍是同一个"没有跨集增益"的结论，不值得 8 h。需要时再单独立项。

## 4. 执行命令

环境：`/data1/rrj/conda_envs/agentic_video/bin/python`

```bash
cd /data1/rrj/code/agentic_video

# --- 组 2：KoNViD 跨域 ---
CUDA_VISIBLE_DEVICES=<UUID> HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  /data1/rrj/conda_envs/agentic_video/bin/python -B scripts/evaluate_finevq_dataset.py \
  --assessor-config experiments/nontraining/inference/assessor-run2-e030-bf16.yaml \
  --manifest data/assessor/val.jsonl \
  --output experiments/nontraining/cmp-run2e030-vs-run4e021/konvid-run2-e030.json

CUDA_VISIBLE_DEVICES=<UUID> HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  /data1/rrj/conda_envs/agentic_video/bin/python -B scripts/evaluate_finevq_dataset.py \
  --assessor-config experiments/nontraining/inference/assessor-run4-e021-bf16.yaml \
  --manifest data/assessor/val.jsonl \
  --output experiments/nontraining/cmp-run2e030-vs-run4e021/konvid-run4-e021.json

# --- 组 3：LSVQ 跨域（抽样） ---
CUDA_VISIBLE_DEVICES=<UUID> HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  /data1/rrj/conda_envs/agentic_video/bin/python -B scripts/evaluate_finevq_dataset.py \
  --assessor-config experiments/nontraining/inference/assessor-run4-e021-bf16.yaml \
  --manifest data/assessor-lsvq/val.jsonl --limit 300 \
  --output experiments/nontraining/cmp-run2e030-vs-run4e021/lsvq-run4-e021.json
```

**跑之前必须先看 `nvidia-smi`**：按 CLAUDE.md 规则 5，只在自己的卡空闲时跑；规则 6/7 的显存与利用率要求同样适用。单次评估约 4–6 s/视频，240 条 ≈ 20 min。

## 5. 报告要求

产出 `experiments/nontraining/cmp-run2e030-vs-run4e021/report.md`，必须包含：

1. 三组结果的 SRCC / PLCC / MAE 对照表（两个 checkpoint 并列）
2. **明确写出哪些差异落在噪声内**。FineVD 1016 条上 MAE 的 1σ ≈ 0.13，7.0467 与 7.0750 的差距（0.028）远小于此，**不得宣称 run4 在 FineVD 上更好**。
   同一条逻辑**也适用于 run4 内部的 epoch 之间**：ep20–ep28 的 FineVD MAE 是
   7.0467–7.0873，极差 0.041、均值 7.0609、sd 0.013，全部远小于 1σ 0.13。
   所以即便 `best_checkpoint.txt` 最终指向 ep21，也**不得**写成"ep21 优于 ep22/ep26"——
   best 只是按 min val MAE **机械选出的最小值所在轮**，那是 ±0.01~0.04 的选择噪声，
   不代表该轮学到了更好的模型。正确写法：「ep20–ep28 在噪声内打平」。
3. 跨域结论分开写：KoNViD 与 LSVQ 是否同向？若不同向，如实写"证据不一致"。
4. 逐条样本预测差异（可算同一样本两个 checkpoint 的预测差），判断差异是系统性偏移还是随机抖动。

## 6. 已知会误导结论的坑

- **不要用 run4 的 pooled MAE**（11.3371）。它混了 FineVD 和 LSVQ 两个分布，与 run2 的 7.0750 不同量纲。
- **run2 的 `history.json` 只有 `validation.mos_mae`，没有 `by_dataset`**，因为它当时只用 FineVD 做验证。这是正常的。
- **run4 在 LSVQ 上没有跨集增益，但也不是"单调退化"——不要用单点当起点下这个结论。**
  ep3 的 11.528 是孤立尖峰：ep2 = 14.887、ep4 = 14.854，它比 ep4–ep8 的均值低 2.07 分。
  拿它当"起点"会凭空造出一条下降曲线。真实走势只有两段：

  | 区间 | LSVQ 均值 | sd | 范围 |
  |---|---|---|---|
  | ep1–08（含早期瞬态） | 13.79 | 1.49 | 11.53 – 15.88 |
  | ep9–28（均值平台） | 14.21 | 0.50 | 13.04 – 15.21 |
  | ep14–28（更稳的尾部） | 14.21 | 0.26 | 13.71 – 14.60 |

  正确结论是"**ep9–28 的 LSVQ 均值停在 14.21（sd 0.50，逐点范围 13.04–15.21），
  无趋势；训练没有给它带来进一步改善**"，而不是"越训越差"。

  ⚠️ 注意区分**均值平台**和**逐点范围**：ep9–28 的**均值**在 14.21 附近稳定，
  但**逐点**波动是 ±1.1（13.04–15.21），不是一条平直线。不要把它写成
  "走平在 14.19–14.22"这种窄带——那 0.03 的窄带只是三个块均值之间的差，
  不是样本序列的范围。

  *不要*拿"相邻 epoch 差的中位数"当阈值——那个统计量本身就在噪声里，用它当门限
  会系统性过宽。（我先前写过"全序列中位差 0.539、所以 <0.5 分不可解读"，那是错的用法：
  0.539 是 ep1–28 全部 27 个**相邻差绝对值的中位数**，因含早期瞬态而偏高；
  同一统计量在 ep14–28 上只有 0.239。两个数都只是描述噪声水平，不能反推门限。）
- **FineVD 训练集已过拟合**：train loss 23.31 → 0.66（35 倍），而 val MAE 在 ep20 后完全平在 7.06。低 train loss 不代表模型更好。
- **两次 run 的随机种子相同（seed=0）**，但数据顺序受 dataloader 影响，不保证逐样本一致的初始化路径。不要假设唯一变量严格受控。

## 7. 本轮训练状态

run4 在 2026-10-30 18:49 启动于 GPU6，30 epoch，约 45 min/epoch。测试开始前先确认 `experiments/assessor-finevd-run4-cosine/epoch-030` 已存在（训练完全结束），否则 `best_checkpoint.txt` 可能还会被后续 epoch 改写。

```bash
/usr/bin/ls -d experiments/assessor-finevd-run4-cosine/epoch-030 2>/dev/null \
  && cat experiments/assessor-finevd-run4-cosine/best_checkpoint.txt
```

如果 best 不是 epoch-021 了，**用 `best_checkpoint.txt` 里的实际路径**替换上面的 `run4-e021` 覆盖层，并同步更新本文件（含覆盖层文件名里的 `e021` 字样，建议直接改名成 `assessor-run4-best-bf16.yaml` 以免下次再对不上）。

读 `best_checkpoint.txt` 是**事实读取**，不需要推断：训练脚本按 min val MAE 机械写它，写的是哪轮就是哪轮。但由此推"这轮更好"是**结论**，两者必须分开——见 §5 第 2 条。
