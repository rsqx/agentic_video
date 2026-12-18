# 第一次 P2 定向重跑：无效（环境与同卡竞争），不作为 P2 证据

运行目录：`experiments/reproduction/p1-agent2-v7-rerun`
启动器目录：`experiments/reproduction/p1-agent2-v7-rerun.launcher`
快照：`p0-20261028-agent2-v7-rerun`（`full_sha256`，启动前 verify 通过）
结果：3/3 `incomplete`，`returncode 2`。**本轮不能用来判断 P2-1 / P2-2 是否修好。**

两个互相独立的失败原因，都不在 P2 代码里：

## A. 启动命令把 `CUDA_HOME` 污染进所有工具子进程

启动时我给启动器 shell 显式加了：

```
CUDA_HOME=/data1/rrj/conda_envs/cuda118-build CUDA_PATH=... LD_LIBRARY_PATH=...
```

`launch_environment()` 复制 `os.environ`，`LocalTool._subprocess()` 也复制 `os.environ`，只在工具配置自己有
`cuda_home` 时才覆盖。RVRT / VRT 等工具没有该配置，于是继承了 11.8 的 `CUDA_HOME`，torch 的
`cpp_extension` 用 nvcc 11.8 编译，而 torch 2.13 要求 `-std=c++20`：

```
nvcc fatal : Value 'c++20' is not defined for option 'std'
```

受影响：`rvrt_deblur_dvd`、`rvrt_deblur_gopro`、`rvrt_denoise_davis`、`rvrt_sr_bi_reds`、
`rvrt_sr_bi_vimeo`、`rvrt_sr_bd_vimeo`、`vrt_sr`。它们在 v4 里是能跑通的（`scored`/`accepted`）。

v4 的 `launch.json` 没有 `CUDA_HOME` 覆盖，继承的是 `:/usr/local/cuda`（13.0），所以没问题。
**这是我这次启动命令的错误，不是代码回归。** 附带污染了 `~/.cache/torch_extensions/py311_cu130/deform_attn`
的 `build.ninja`；已用干净环境重建（nvcc 13.0），`deform_attn` 导入验证通过。

## B. 同卡被别人的进程抢占，导致真正的 OOM

启动器在 attempt 63 确认 GPU1 有 **0 个计算进程**（15 MiB，连续 3 次确认）后启动。约 1 分钟后，
用户 `wza` 的 `cluie` 进程（PID 1652815）在同一张卡上占了 **15.86 GiB**。

三个 OOM 的原始信息里都点名了这个外来 PID：

| 案例 | 失败工具 | 外来 PID 1652815 | 我方差一点的那个进程 |
|---|---|---|---|
| s00077 | mirnet | 15.86 GiB | 31.44 GiB |
| s00103 | vrt_denoise | 15.86 GiB | 26.97 GiB + 父进程 4.42 GiB |
| s00024 | vrt_deblur | 15.90 GiB | 26.97 GiB + 父进程 4.42 GiB |

卡容量 47.37 GiB，我方 31–36 GiB + 外来 15.9 GiB 必然打爆。启动器文档里已写明
"cross-user race cannot be eliminated"，这次就是被这个竞态打中了。**没有杀别人的进程，也没有抢占。**

## 本轮仍然有效的证据（唯一一条）

P2-1 的进程组回收与 CUDA 释放确认在这轮**真实产生并全部为阳性**：15 个真正 spawn 过的 trial
每个都写了 `worker_cleanup`，全部 `gpu_release_confirmed=true`、`process_group_leftovers=[]`，
包括 OOM 之后的清理路径。也就是说 OOM 场景下 worker 确实被完整回收，没有出现第二次重跑里
"自己的上一个 worker 还占着卡"的现象。

P2-2 完全没被触发：`dstnet_*` 全部在 `model.to(device)` 就 OOM 了，根本没走到 padding 逻辑。

## 处理

`p0-20261028-agent2-v4` / `p1-agent2-v4` 与本次失败目录全部保留，不删除、不覆盖。
用干净环境（不导出 `CUDA_HOME` / `LD_LIBRARY_PATH`）重新排队，输出到新的目录。
