# MoA-VR P0/P1 复现协议（2026-10-28）

## 范围与验收

- P0：固化本地可复现代理协议、按验证集选择的 checkpoint、源隔离 test 子集、代码与资产 SHA256、运行命令。不是论文逐项严格复现。
- P1：修复正式模型的多候选执行、MOS 排序、Identifier 复检、回滚、重规划与插帧时序；CPU 分支测试和真实 GPU 运行证据分开记录。
- 不重新训练，不改变其他 agent 的训练配置、导出文件或 watcher。
- 原 `IMPLEMENTATION_STATUS.md` 的 2026-10-17 条目属于历史状态；本协议不使用旧 smoke 指标冒充正式结果。

## 论文目标与本地替代

原文：`/data1/rrj/papers/01_MoA-VR_2510.08508.pdf`，arXiv 2510.08508。

| 模块/表 | 论文参照 | 本地冻结协议与限制 |
|---|---|---|
| Identifier / Table IV | Qwen2.5-VL-7B LoRA r16；Group A 87.22%，OOT 84.38% | REDS236 合成、按源隔离；e011 按 validation CE 选择。训练轮次/学习率与论文不同，准确率不可横比 |
| Assessor | InternLM-8B；Res-VQ；SRCC .9165 / PLCC .9284 / RMSE 5.65 | InternLM3-8B + CLIP + SlowFast；FineVD；e007 按 validation MAE 选择。训练 rank/架构/数据不同 |
| Assessor 跨域 | Res-VQ→FineVD SRCC .5884 / PLCC .6211 / RMSE 11.22 | 目前已有 FineVD→KoNViD 的替代评估，方向/数据不同 |
| 双退化 / Table II | PSNR 23.47 / SSIM .6852 / LPIPS .3386 / MANIQA .2238 / CLIP-IQA .3367 / MUSIQ 36.14 | REDS 合成 medium 测试样本，不是论文原始划分/配方 |
| 三退化 / Table II | 22.94 / .6497 / .3074 / .2585 / .3156 / 30.43，同上指标顺序 | 当前 manifest 只覆盖已有合成组合；不声称完整三退化复现 |
| 真实/多阶段 / Table III | 包含 TOPIQ | 当前六指标无 TOPIQ，后续任务 |
| Router / Table V | GPT-4o；Ours 21.65、Reverse 18.24、Random 19.63、Expert 20.39 PSNR | 此轮 offline 排序替代，仅闭环调试；不能验证 LLM 路由或 RAG 收益 |
| 效率 | 三退化相对搜索约 66% 优势 | 尚未完成相同条件下耗时/搜索对照 |

原文数据/官方 checkpoint 是否可取得需独立核查，当前没有将本地替代权重当作官方权重。

## 固定输入与模型

- `configs/identifier_repro_e011.yaml`：Qwen 本地基座 + e011 adapter/processor；推理 adapter 不可训练。
- `configs/assessor_repro_e007.yaml`：InternLM3 本地基座 + e007 language/spatial adapters、质量头；推理使用 bf16，原训练导出配置保留。
- 选择依据只来自 validation，不根据 test 分数择优。即使后续训练出现更优 epoch，此协议仍使用上述固定路径。
- test 来自 `/data0/rrj/datasets/agentic-video-identifier-reds-v1/test.jsonl`；准备程序同时校验 train/val/test 的 source_id、source_sha256 隔离。
- 每个现有退化组合选 medium，并按源轮换；选择是确定性的，不查看模型输出。默认每组合 1 个，不能推断总体性能。
- 使用视频专用工具成员与学习型低照度工具，保留全部候选；不以 constant_shift 替代正式低照度工具。
- GIMM target_fps=24，从实际输入 FPS 求整数倍。6→24 为 4 倍；不支持的非整数倍率/降帧直接失败，不伪造 FPS。
- 插帧 `(N-1)*k+1`，GT 截到相同端点；候选拒绝时恢复帧与 FPS。其余空间/时间对齐采用 strict，不静默 resize/重采样。

## 准备、校验、运行

所有命令均在项目根目录执行，使用同一个主环境：

```bash
PYTHONDONTWRITEBYTECODE=1 /data1/rrj/conda_envs/agentic_video/bin/python -B scripts/data/prepare_reproduction.py --output experiments/reproduction/p0-20261028-final --hash-assets
PYTHONDONTWRITEBYTECODE=1 /data1/rrj/conda_envs/agentic_video/bin/python -B scripts/data/prepare_reproduction.py --verify experiments/reproduction/p0-20261028-final/snapshot.json
PYTHONDONTWRITEBYTECODE=1 /data1/rrj/conda_envs/agentic_video/bin/python -B scripts/run/run_experiments.py --manifest experiments/reproduction/p0-20261028-final/manifest.json --config experiments/reproduction/p0-20261028-final/config.yaml --variants reflection --output experiments/reproduction/p1-20261028 --plan-only
```

准备目录禁止覆盖。`--hash-assets` 流式读取基座及工具权重，可能耗时；不加该参数仅做基础权重 inventory，不能称完整权重冻结。代码树/外部工具 Python 源码、数据/清单、训练 adapters/质量头始终 SHA256；`snapshot.json` 记录包版本。当前目录无 `.git`，用源文件内容哈希标识版本。运行前重新 verify；发现修改后创建新协议目录，不篡改旧快照。

只有确认整张卡无进程后，才将下列 `<idle-gpu-uuid>` 替换为该卡 UUID 执行；当前不能直接复制占位符启动。禁止挤占其他 agent 的训练或 watcher：

```bash
CUDA_VISIBLE_DEVICES=<idle-gpu-uuid> HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /data1/rrj/conda_envs/agentic_video/bin/python -u -B scripts/run/run_experiments.py --manifest experiments/reproduction/p0-20261028-final/manifest.json --config experiments/reproduction/p0-20261028-final/config.yaml --snapshot experiments/reproduction/p0-20261028-final/snapshot.json --variants reflection --output experiments/reproduction/p1-20261028 --device cpu --timeout 1800
```

该命令不训练，且关闭网络模型下载。模型/工具 CUDA 逻辑设备继承所选 UUID；metrics 在 CPU。正式 GPU 运行仍需现场监测显存、利用率并遵循 AGENTS.md/CLAUDE.md 调度要求。未来使用真实 Router 时，显式选择 backend，重新冻结协议；不能把 offline 的 full 变体当作 RAG 消融。

## 输出与失败策略

- `protocol.json`、`manifest.json`、`config.yaml`、`snapshot.json` 为 P0 固定产物；不包含 API key 值。
- P1 每案例保留 `pipeline.log`、`summary.json`、无损 `result_frames`、`report.json`；异常初始化也写错误 summary，批量报告保留根因。
- `results.jsonl` 与 `summary.json` 保留所有 attempted/complete/incomplete/error；`metrics` 是可用输出诊断均值，`complete_metrics` 单列完成样本及各指标分母。
- `no_op_videos` 单列：无计划无工具的 complete 不算成功修复。
- `execution_acceptance.json` 单列真实运行中多候选、accepted+Identifier、rollback 的观察情况；没覆盖的分支不假称通过，另附 CPU 分支证据。
- 输入低 FPS/低分辨率与密集 GT 不匹配时，input_metrics/delta 可失败并明确记录。输出仍严格对齐，不用零分填补。
- `quality_validated=false` 与 `paper_comparable=false` 保留；执行通过不能证明质量提升或论文指标对齐。

## B/C 新增入口（2026-10-29）

非训练、只读，二者都不加载模型。B 在等待期不占显存，C 完全不碰 GPU。

```bash
# B：先 verify 快照，再等整卡空闲（0 计算进程），连续 2 次确认 + 启动前再查
PYTHONDONTWRITEBYTECODE=1 /data1/rrj/conda_envs/agentic_video/bin/python -B \
  scripts/gpu/wait_for_gpu_and_run_reproduction.py \
  --manifest experiments/reproduction/p0-20261028-agent2-v2/manifest.json \
  --config experiments/reproduction/p0-20261028-agent2-v2/config.yaml \
  --snapshot experiments/reproduction/p0-20261028-agent2-v2/snapshot.json \
  --output experiments/reproduction/p1-agent2-v2 --variants reflection \
  --poll 30 --idle-confirmations 2 --timeout 1800

# B 只出计划，不查 GPU、不建目录
... --dry-run

# C：离线审计，只读
PYTHONDONTWRITEBYTECODE=1 /data1/rrj/conda_envs/agentic_video/bin/python -B \
  scripts/eval/audit_reproduction_run.py \
  --run-dir experiments/reproduction/p1-agent2-v2 \
  --manifest experiments/reproduction/p0-20261028-agent2-v2/manifest.json \
  --snapshot experiments/reproduction/p0-20261028-agent2-v2/snapshot.json \
  --output experiments/reproduction/p1-agent2-v2-audit.json
```

- B 退出码：0 子进程成功、非 0 为子进程退出码、**3 = 资源阻塞**（无空闲卡或 nvidia-smi 不可信，绝不算成功）、130 = 被中断。
- `launch.json` 与 `gpu_samples.jsonl` 写入 `<output>.launcher/`，不预建 run_experiments 输出目录。
- 中断只杀自己启动的子进程组，从不按 GPU 选进程；等待期不加载模型、不分配显存。
- B 会拒绝 `device: cuda:1` 这类在单可见卡下不可见的设置；`--gpu-uuid` 必须是完整 UUID。
- C 输出固定含 `quality_validated:false` / `paper_comparable:false`；退出码 0 完整性通过、2 失败、3 无可审计内容。审计通过只说明证据自洽，**不说明画质提升或论文对齐**。
- C 的 subset 语义（2026-10-30 修正）：`protocol.subset` 为真时，expected 只取 manifest 前缀的 `selected_cases` 个案例，超出部分记 `subset_deferred_cases`（info）与 `run_integrity.outside_declared_subset`，不再算 `case_missing` 错误。声明子集之外的额外记录会被审计（`subset_record_outside_plan` warning），不丢弃。`selected_cases` 不可用时回退全 manifest 并给 `subset_plan_unknown`。
- B 的 `--cpu-threads`（默认 2）显式固定 OMP/MKL 线程数并写入 `launch.json` 的 `cpu_policy`；不显式传就永远不继承外部环境。

## D 运行的 metric device（2026-10-30 修正）

原协议写「metrics 在 CPU」。2026-10-29 的 smoke（`experiments/reproduction/p1-agent2-v2-smoke`，真实 GPU、单案例）推翻了这一选择的可行性：

| 观测 | 数值 |
|---|---|
| 单案例 `pipeline_seconds` | 342.9 s |
| 单案例 `metrics_seconds`（CPU） | **3162.5 s** |
| launch.json 5 分钟窗口最低利用率 | 0.0% / 0.2% |
| `resource_report.utilization_ok` | **false** |

即 CPU 指标评分占单案例墙钟约 90%，期间 GPU 完全空转。11 案例按此推算约 9.7 小时 GPU 空转，必然触发 CLAUDE.md 规则 6 的利用率下限导致进程被 kill。

因此正式 D 运行改用 `--device cuda`，并先做等价性验证（证据 `experiments/reproduction/evidence/metric-device-parity-real-case-20261030.json`）：

| 检验 | 结果 |
|---|---|
| 用 smoke 真实输出帧在 GPU 重算同一案例 | `max_abs_diff` 2.2e-4，`max_rel_diff` **5.3e-5** |
| 同一输入重复跑 GPU | 逐位相同（`gpu_run_to_run_identical: true`） |
| 耗时 | GPU 54.3 s vs CPU 3162.5 s（**58×**） |
| 合成扰动案例（4 帧，6 指标） | `max_rel` 7.9e-5，加速 3.9–4.2× |

这是对原协议的一处**显式偏离**，不是静默改动：`protocol.json` 的 `metric_device` 记录为 `cuda`，审计报告的 `cli_overlay.metric_device` 会原样保留；跨运行比较指标时需注意 CPU/GPU 差异量级为 1e-4。

## P2 修复与定向重跑（2026-10-31）

D 阶段的 11 案例运行留下两个真实缺陷，P2 只修这两处并只重跑受影响的案例。

### P2-1 工具 worker 之间的显存交接

改动：`process_group_members()` / `reap_process_group()` / `compute_app_pids()` / `wait_for_gpu_release()` / `_finish_worker()`，`LocalTool._subprocess()` 在成功、异常、超时三条路径都记录 `last_cleanup`，编排层把记录写进 trial 的 `worker_cleanup`。

边界：只对 `start_new_session=True` 建立的自有进程组发信号（pid==pgid），`PermissionError` 直接放弃；`nvidia-smi` 不可用时 `confirmed=false` 而非假设已释放；只以自己 pid 是否仍在列表判定，别的租户占卡不影响结论。

> **★ 本节原先写的根因（"33 GiB 是本次运行自己上一个 worker 的 CUDA 上下文"）已被 rerun3 推翻，勿再引用。**
> rerun3 的 s00103 OOM 现场：`Process 513765 has 4.42 GiB`（`run_experiments.py`）+ `Process 524704 has 33.06 GiB`（该 case 的 `run_baseline.py`，**常驻加载 Identifier + Assessor**）+ worker 自身 9.12 GiB = 46.60 / 47.37 GiB，只剩 0.75 GiB，而 worker 要 2.25 GiB，超 1.48 GiB。
> `524704` **不在 31 个 trial 的任何一个 `worker_cleanup.pgid` 里**，且在多次 GPU 采样中与不同工具 worker 并存。它是常驻 agent 进程，不是残留 worker。v4 日志里的 `203019` / `231630`（33.03 / 33.06 GiB）与 `122625`（4.42 GiB，launcher 116626 的 child）是同一组常驻/编排进程。
> 所以 fastllve OOM 的根因是**常驻模型 + 工具峰值的共置容量不足**；P2-1 修的是清理逻辑（已验证 31/31 有效），它不消除这个 OOM。s00077 成功、s00103 越线，差别在常驻余量。

### P2-2 DSTNet 的合法 padding

DSTNet 的 KPN 每层降采样后再上采样，`kpn_pixel.py:235` 断言 `input.size(-2)//stride == weight.size(-2)`，实测**每边必须是 16 的倍数**（72 失败、80 通过），旧适配器 pad 到 4 的倍数因此无效。

改动：`dstnet_pad_extent()` 计算到 16 倍数（下限 16）的补边量，用 replicate 模式补边，前向后裁回原尺寸；裁不回抛错而不是 resize。帧数与 FPS 不变，探针未改。

### 定向重跑（已完成，rerun3）

最终成功的一轮是 `p1-agent2-v7-rerun3`，快照 `p0-20261028-agent2-v7-rerun2`。完整命令与结论见
`experiments/reproduction/p1-agent2-v7-rerun3-P2-conclusion.md`。核心命令：

```bash
# 先 verify 再等整卡空闲后运行。必须清掉外部 CUDA 环境：见下方"环境隔离"。
env -u CUDA_HOME -u CUDA_PATH -u LD_LIBRARY_PATH PYTHONDONTWRITEBYTECODE=1 \
  /data1/rrj/conda_envs/agentic_video/bin/python -B \
  scripts/gpu/wait_for_gpu_and_run_reproduction.py \
  --manifest experiments/reproduction/p0-20261028-agent2-v7-rerun2/manifest.json \
  --config   experiments/reproduction/p0-20261028-agent2-v7-rerun2/config.yaml \
  --snapshot experiments/reproduction/p0-20261028-agent2-v7-rerun2/snapshot.json \
  --output   experiments/reproduction/p1-agent2-v7-rerun3 \
  --variants reflection --device cuda --alignment strict \
  --gpu-uuid GPU-c69da17f-c414-b483-be50-4b93894fa0e9 \
  --poll 10 --idle-confirmations 3 --timeout 3600 --cpu-threads 8

# 重审（含 worker 清理、DSTNet 尺寸/FPS、原失败是否消失）
env -u CUDA_HOME -u CUDA_PATH -u LD_LIBRARY_PATH PYTHONDONTWRITEBYTECODE=1 \
  /data1/rrj/conda_envs/agentic_video/bin/python -B scripts/eval/audit_p2_rerun.py \
  --run-dir experiments/reproduction/p1-agent2-v7-rerun3 \
  --manifest experiments/reproduction/p0-20261028-agent2-v7-rerun2/manifest.json \
  --snapshot experiments/reproduction/p0-20261028-agent2-v7-rerun2/snapshot.json \
  --baseline-run experiments/reproduction/p1-agent2-v4 \
  --output experiments/reproduction/p1-agent2-v7-rerun3-audit.json
```

### 重建快照（`p0-20261028-agent2-v7-rerun2`）

第三次排队时快照校验失败（`Frozen assets changed`，19 个文件），原因是**另一个会话重构了 `src/`**（删除了 `src/baseline/agents/assessor_training.py` 与 `identifier_training.py`），与本轮 P2 改动无关。核对过 6 个 P2 关键文件 sha 未变、361 个测试全过、推理导入正常。

重建方式**不是** `prepare_reproduction.py --cases`——那会从 `configs/baseline_p0.yaml` 重建 cfg，丢掉手工覆盖（`save_lossless`、router offline/rollback/reschedule、`gimmvfi target_fps: 24`）。正确做法是字节复制旧 `config.yaml` / `manifest.json` / `protocol.json`，只重算 `snapshot.json`：

```python
cfg = yaml.safe_load((old / "config.yaml").read_text())
rows = json.loads((old / "manifest.json").read_text())["cases"]
new.mkdir(parents=True)
for name in ("config.yaml", "manifest.json", "protocol.json"):
    (new / name).write_bytes((old / name).read_bytes())
snapshot = freeze(cfg, rows, ROOT, manifest=new / "manifest.json", hash_assets=True)
```

**教训**：判断外部改动是否结束，不能用"安静了多久"——用 `find -name "*.py"` 扫描检测不到**纯删除**。正确判据是"diff 集合是否闭合"（旧快照里的路径是否都还在、sha 是否可重算一致）。

### 环境隔离（2026-10-31，一次真实踩坑）

第一次定向重跑（`p1-agent2-v7-rerun`）3/3 失败，**与 P2 代码无关**，原因是启动 shell 里导出了 `CUDA_HOME=/data1/rrj/conda_envs/cuda118-build`：

- `launch_environment()` 与 `LocalTool._subprocess()` 都整体复制 `os.environ`，只有工具配置自带 `cuda_home` 时才覆盖。RVRT / VRT 系列配置没有该字段，于是继承了 nvcc 11.8；torch 2.13+cu130 的 cpp_extension 要 `-std=c++20`，nvcc 11.8 不认，报 `nvcc fatal: Value 'c++20' is not defined for option 'std'`。
- v4 当时继承的是 `CUDA_HOME=:/usr/local/cuda`（13.0），所以从未暴露。要复现 v4 的环境，就必须**不导出**这些变量。
- 该次污染还把 `~/.cache/torch_extensions/py311_cu130/deform_attn/build.ninja` 写成 11.8；恢复方式是干净环境 + `TORCH_CUDA_ARCH_LIST=8.9` 重新 import 一次 `models.op.deform_attn`，确认 `build.ninja` 只剩 `/usr/local/cuda`。

同一次运行还撞上跨用户竞态：启动器确认 GPU1 有 0 个计算进程后启动，约 1 分钟后用户 `wza` 的 `cluie` 进程在同一张卡占了 15.86 GiB，三个案例的 OOM 原文都点名该 PID（我方 31–36 GiB + 外来 15.9 GiB > 47.37 GiB）。启动器文档已声明这是无法消除的竞态。**未杀任何进程，也未抢占。**

失败目录 `p1-agent2-v7-rerun` 及其 launcher 原样保留，证据摘要见 `experiments/reproduction/p1-agent2-v7-rerun-CONTAMINATED.md`。该轮唯一可用证据是 P2-1：15 个真正 spawn 的 trial 全部 `gpu_release_confirmed=true` / `process_group_leftovers=[]`，含 OOM 之后的清理路径。

`--cases` 只接受确定性全量选择里已有的 id，因此定向重跑不可能引入全量协议不会选的案例，也不能靠看结果挑案例。子集协议在 `protocol.json` 里记 `subset: true` / `targeted_rerun: true` / `case_ids`，并追加"结果不可与全量均值比较"的限制。

`scripts/eval/audit_p2_rerun.py` 的判定口径：只有**同一个工具**在重跑里重新执行且没有错误记录，才算 resolved；工具没跑记 `untested_tools`；换别的工具成功不算修复证据。

> **★ 该口径有两个已知盲区，引用 `resolved_tools` 前必须人工核对（2026-10-31 实测）：**
> 1. **按 tool 名而非 (round, tool) 匹配。** s00024 的 `dstnet_gopro` 在 round 1 是 KPN 断言失败、round 3 是 OOM；两者被合并成一条，重跑后 round 3 仍 OOM，于是 `resolved_tools: []` / `status_resolved: false`——**低估了 P2-2 的修复**。实际逐 round 对照是 round 1 由 `error×4` 变为 `scored×4`。正确读法必须分 round。
> 2. **`dstnet_evidence()` 的 note 断言"最终输出尺寸 == 输入尺寸"**，对 s00024 不成立：输入 128×72，最终输出 512×288（round 2 超分放大）。该断言只在 DSTNet 自身输出层面成立，不是 case 级输出。
>
> 两处都在快照冻结范围内，修它们需要新快照，当前**未修**。

同样地，P2-2 的证据只认 `dstnet_*` 真正跑到网络前向的那次 trial。若 DSTNet 在 `model.to(device)` 就 OOM，审计只会在 `dstnet.cases[].trials[]` 里看到 OOM，**不构成 padding 修复的证据**；extent 的语义边界（pad 到 16 倍数再裁回）由 `tests/test_dstnet_padding.py` 对真实架构覆盖。

## 当前待验收

P0/P1 代码与 CPU 验证结果见 `IMPLEMENTATION_STATUS.md` 最新区。真实 GPU 实验必须有新运行产物才能完成 P1 验收。2026-10-28 沙箱内 nvidia-smi 驱动不可见；沙箱外确认驱动正常，但 8 张 GPU 均有计算进程，故本轮尚未启动真实端到端测试。


CPU 验证命令（本轮全量 223 passed；不加载 GPU 权重，不等于真实端到端验收）：

```bash
PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /data1/rrj/conda_envs/agentic_video/bin/python -B -m pytest tests -p no:cacheprovider --basetemp /tmp/agentic-video-p0p1-verified -q
```

初版 `p0-20261028` 和中间版 `p0-20261028-v2` 保留为历史中间快照；最终使用 `p0-20261028-final`，因为完成入口核验后代码版本发生变化。真实运行命令通过 `--snapshot` 强制先校验资产，再启动模型。
