# RVRT 瓦片 / 输入下限一致性矩阵（交接文档 §1.4）

## 结论

1. **生产配置 `tile=[16,64,64]` 对非 SR RVRT 在任何输入尺寸下都失败。**
   `main_test_rvrt.py::test_clip` 把每个空间 patch 限制为 `tile[1]=64`；非 SR 分支在送 SpyNet 前先做 ×0.25 下采样，64 → 16；`SpyNet.forward` 把短边 floor 到 `ceil(h/32)*32` 后连续 5 次 `avg_pool2d(2,2)`，16 → 0，光流张量为 0×0，`F.interpolate(..., scale_factor=2)` 抛
   `RuntimeError: Input and output sizes should be greater than 0, but got input (H: 0, W: 0)`。
   256×256 输入下实测同样失败（77.08 s 后报错），证明这不是小尺寸边界问题，而是 patch 尺寸本身不可用。
2. **非 SR 输入硬下限：每边 >128 px。** 132 通过、128 失败；129–131 未逐点测试。配置取 **136**（8 的倍数），适配器在低于下限时用 `BORDER_REPLICATE` 填充，再在输出端裁回请求尺寸。
3. **SR 输入硬下限：每边 ≥33 px。** 40 通过、32 失败。SR 分支把原帧直接送 SpyNet（不做 ×0.25 下采样），所以下限比非 SR 低 4 倍。配置取 **40**。
4. 因此修复分两层，且都落在生产路径上，不靠探针覆盖：
   - **配置层**：非 SR tile 改为上游 README 推荐值（deblur `[16,256,256]/[2,20,20]`，denoise `[0,256,256]`）；SR 保持 `[14,64,64]`（实测可用）。
   - **适配器层**：`src/baseline/tools/worker.py` 的 RVRT 分支按 `min_input_size` 填充输入、按原始尺寸 × scale 裁回输出。
5. 探针不再覆盖任何生产参数，并新增 `probe_sizes`：在低于下限的尺寸上跑**同一条生产路径**，直接验证 pad + crop，而不只是验证"已经合法的尺寸不报错"。

## 15 例矩阵

全部 15 例的 `got` 与预测 `expected` 一致（`ok: true`）。第 1–13 例记录在 `matrix.repaired.jsonl`；加入第 14、15 例后的完整重跑记录在 `matrix.v2.repaired.jsonl`（15 条，时间列为第二次在空闲 GPU 5 上的实测值）。

| # | 工具 | 输入 | tile | 预期 | 实测 | 秒 | 输出 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `rvrt_deblur_dvd` | 256 | `[16,64,64]` | fail | fail | 77.08 | — |
| 2 | `rvrt_deblur_dvd` | 256 | `[16,192,192]` | pass | pass | 11.72 | 3 × 256×256×3 |
| 3 | `rvrt_deblur_dvd` | 136 | `[16,192,192]` | pass | pass | 12.22 | 3 × 136×136×3 |
| 4 | `rvrt_deblur_dvd` | 132 | `[16,192,192]` | pass | pass | 8.20 | 3 × 132×132×3 |
| 5 | `rvrt_deblur_dvd` | 128 | `[16,192,192]` | fail | fail | 7.91 | — |
| 6 | `rvrt_denoise_davis` | 256 | `[0,0,0]` | pass | pass | 10.78 | 3 × 256×256×3 |
| 7 | `rvrt_denoise_davis` | 136 | `[0,0,0]` | pass | pass | 12.90 | 3 × 136×136×3 |
| 8 | `rvrt_denoise_davis` | 132 | `[0,0,0]` | pass | pass | 10.12 | 3 × 132×132×3 |
| 9 | `rvrt_denoise_davis` | 128 | `[0,0,0]` | fail | fail | 10.07 | — |
| 10 | `rvrt_sr_bi_vimeo` | 128 | `[14,64,64]` | pass | pass | 9.12 | 3 × 512×512×3 |
| 11 | `rvrt_sr_bi_vimeo` | 64 | `[14,64,64]` | pass | pass | 10.64 | 3 × 256×256×3 |
| 12 | `rvrt_sr_bi_vimeo` | 40 | `[14,64,64]` | pass | pass | 11.09 | 3 × 160×160×3 |
| 13 | `rvrt_sr_bi_vimeo` | 32 | `[14,64,64]` | fail | fail | 8.37 | — |
| 14 | `rvrt_deblur_dvd` | 256 | `[16,256,256]` | pass | pass | 5.81 | 3 × 256×256×3 |
| 15 | `rvrt_denoise_davis` | 256 | `[0,256,256]` | pass | pass | 6.70 | 3 × 256×256×3 |

第 14、15 例直接跑**生产配置的 tile 值**，闭合了「tile 256 在 ≥256 输入下未直接验证」的缺口：此时 `test_clip` 走空间切块分支（`h ≥ tile[1]`），确实切出 256×256 patch 而不是整帧。

第 1、5 例证明"生产 tile 坏 + 输入够大"仍然失败；第 5、9、13 例给出下限；第 2–4、6–8、10–12 例给出可用区间。

## 生产配置一致性探针（9/9 通过）

`probe_toolbox.py` 在**不改任何参数**的前提下跑九个 CLI 工具，并在低于 `min_input_size` 的尺寸上走同一条生产 pad + crop 路径：

| 工具 | scale | 正常输入 | 低于下限输入 |
| --- | --- | --- | --- |
| `rvrt_sr_bi_reds` / `_vimeo` / `_bd_vimeo` | 4 | 72 → 3 × 288×288×3 @25 | 32 → 3 × 128×128×3 @25（下限 40） |
| `rvrt_deblur_dvd` / `_gopro`、`rvrt_denoise_davis` | 1 | 144 → 3 × 144×144×3 @25 | 96 → 3 × 96×96×3 @25（下限 136） |
| `vrt_denoise` / `vrt_deblur` | 1 | 72 → 3 × 72×72×3 @25 | — |
| `vrt_sr` | 4 | 72 → 3 × 288×288×3 @25 | — |

每项都校验帧数、`shape == size × scale`、fps 原样保留，不只看"没报错"。原始记录见 `../tool-probes-rvrt-consistency/{results.jsonl,summary.json}`。

## 代码改动

- `src/baseline/tools/worker.py`
  - RVRT 分支：读原始帧 → 按 `min_input_size` replicate 填充 → 写入临时输入目录 → 跑上游 CLI → `_finalize_outputs(..., crop_hw=原始尺寸 × scale)` 裁回。
  - 新增 `_input_fps()` / `_finalize_outputs()`：上游 CLI 只写 PNG，不写 `metadata.json`，`read_media` 会静默回退 24 fps；现在所有 CLI 分支（drbnet / realesrgan / VRT / RVRT）都补写 fps 元数据。
- `scripts/probe_toolbox.py`
  - `probe_cli()` 不再设置 `size=256`、不再传 `tile=[0,0,0]`，所有参数取自 YAML。
  - 校验三项：帧数、`shape == (size*scale, size*scale, 3)`、`fps` 原样保留。
  - 新增 `probe_sizes`：同一工具按多个输入尺寸各跑一次，逐尺寸记录 `checks`。
- `configs/baseline_p0.yaml`：RVRT 六个变体补 `scale` / `min_input_size` / `tile` / `tile_overlap` / `probe_size(s)`；VRT 补 `scale: 4`（SR）与 `sigma: 10`（非盲去噪），`probe_size: 72` 以覆盖 `tile[1]=64` 的空间切块。

## 复现命令

```bash
cd /data1/rrj/code/agentic_video

# 1) 15 例矩阵（每例约 6–80 s；每行一条记录）
#    脚本以追加模式写文件，务必只跑一个实例、输出到新文件
CUDA_VISIBLE_DEVICES='GPU-719f554c-85eb-0c60-6eff-2f9f059a9a71' \
/data1/rrj/conda_envs/agentic_video/bin/python -u scripts/rvrt_tile_matrix.py \
  --output experiments/nontraining/rvrt-tile-consistency/matrix.v2.jsonl

# 2) 生产配置一致性探针（RVRT 6 + VRT 3）
CUDA_VISIBLE_DEVICES='GPU-719f554c-85eb-0c60-6eff-2f9f059a9a71' \
/data1/rrj/conda_envs/agentic_video/bin/python -u scripts/probe_toolbox.py \
  --output experiments/nontraining/tool-probes-rvrt-consistency \
  --tools rvrt_sr_bi_reds rvrt_sr_bi_vimeo rvrt_sr_bd_vimeo \
          rvrt_deblur_dvd rvrt_deblur_gopro rvrt_denoise_davis \
          vrt_denoise vrt_deblur vrt_sr

# 3) 合并所有探针目录，按配置里的唯一工具名取最新结果
/data1/rrj/conda_envs/agentic_video/bin/python scripts/merge_tool_probes.py \
  --output experiments/nontraining/tool-probes-merged
```

## 已知缺口 / 记录

- ~~**tile 256 在 ≥256 输入下未直接进矩阵。**~~ **已闭合（2026-10-17）**：新增第 14、15 例，256 输入 + 生产 tile 256 均通过。此前 `probe_size ≤144` 时 `test_clip` 走整帧分支（`h < tile[1]`），确实不覆盖 256×256 patch。
- **`matrix.jsonl` 曾被两个后台任务并发追加**，第 5–13 行记录粘连（`}{"tool"`）并出现重复 `{`。所有 outcome 字段（`ok` / `got` / `seconds` / `count` / `shape`）都位于粘连点之前，未丢失；仅两条 `error` 字符串在磁盘上被截断。用
  `/data1/rrj/conda_envs/agentic_video/bin/python scripts/normalize_jsonl.py experiments/nontraining/rvrt-tile-consistency/matrix.jsonl`
  可重写为一行一条记录。
- **同一问题在 `matrix.v2.jsonl` 上重演了一次**：两个实例各追加 15 条，得到 30 行（每行仍是合法 JSON，没有粘连）。按 `(tool, size, tile)` 去重后写入 `matrix.v2.repaired.jsonl`，两次运行的 `ok` 与 `shape` 完全一致。教训：该脚本是追加写，**同一输出文件只能有一个实例**。
- 上游 `external/RVRT-main` 与 `external/VRT-main` 未修改；所有适配都在本仓库的 worker/config 层。
