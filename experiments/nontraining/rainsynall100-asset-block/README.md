# §1.3 RainSynAll100 checkpoint：外部资产阻塞记录

日期：2026-10-17
状态：**未解决（网络阻塞）**，其余三个 RainMamba 变体已可用。

## 1. 本地文件复核（确认截断）

`/data0/rrj/checkpoints/rainmamba/RainSynAll100.pth`

| 文件 | 字节数 | zip 状态 |
| --- | --- | --- |
| VRDS.pth | 472,572,541 | OK，2321 个成员，testzip 干净 |
| LWDDS.pth | 472,572,605 | OK，2321 个成员，testzip 干净 |
| RainSynAll100.pth | **138,739,712** | **BadZipFile: File is not a zip file** |
| RainVIDSS.pth | 472,572,669 | OK，2321 个成员，testzip 干净 |

手工遍历本地文件头：截断文件只有 **1 个完整条目** `archive/data.pkl`，其后数据流在
第 2 个条目中途被切断，且完全没有 ZIP 中央目录。即这是约 472 MB 权重的一次**未完成下载**，
不是格式错误、也不是选错了文件。

复核命令：

```bash
/data1/rrj/conda_envs/agentic_video/bin/python -I - <<'PY'
import zipfile
for name in ("VRDS", "LWDDS", "RainSynAll100", "RainVIDSS"):
    path = f"/data0/rrj/checkpoints/rainmamba/{name}.pth"
    try:
        with zipfile.ZipFile(path) as archive:
            print(name, "OK", len(archive.namelist()), archive.testzip())
    except Exception as error:
        print(name, "FAIL", type(error).__name__, error)
PY
```

## 2. 官方来源与本次可达性

官方权重表（`external/RainMamba-main/README.md:136`，Pretrained Model 列，非后段数据集链接）：

- Drive ID：`1ZepKftAvBVh3OPK2D01pXqnOeKY0XAbC`
- 链接：`https://drive.google.com/file/d/1ZepKftAvBVh3OPK2D01pXqnOeKY0XAbC/view?usp=drive_link`

网络探测（`curl -sI`，15–25 s 超时）：

| 主机 | 结果 |
| --- | --- |
| drive.google.com | 连接超时（ConnectTimeout，非 HTTP 错误） |
| drive.usercontent.google.com | 连接失败 |
| docs.google.com | 连接失败 |
| www.googleapis.com | 连接失败 |
| hf-mirror.com | 200（可用） |
| github.com | 200（可用） |
| hkustgz-my.sharepoint.com | 302（可达） |
| gitee.com / pypi.tuna.tsinghua.edu.cn | 200（可用） |

本机未配置任何 HTTP/HTTPS 代理：`env | grep -i proxy` 为空，`~/.gitconfig` 无 `http.proxy`，
常见本地代理端口（7890/7891/10809/1080/8888/20171）均未监听。`gdown 6.4.2` 已装在
`agentic_video` 环境，但 `gdown` 也走 drive.google.com，同样 ConnectTimeout。

## 3. 已尝试的镜像／代理（全部失败）

| 途径 | 结果 |
| --- | --- |
| hf-mirror 模型搜索 `HunterWu/RainMamba`（作者账号） | 仓库存在，但仅含 `README.md` + `.gitattributes`，**无权重** |
| hf-mirror 数据集搜索 `rainmamba` / `RainSynAll100` | `[]` |
| HF 全文检索 `search/full-text?q=RainSynAll100` | 无结果 |
| 作者 OneDrive 分享（README:329） | HTTP 403 |
| ModelScope API 搜索 | 404（接口路径不可用） |
| ghproxy.net / gh-proxy.com / ghfast.top 转发 Drive | 403 `Invalid input`（只转发 GitHub 域名） |
| api.codetabs.com CORS 代理 | 连接失败 |
| api.allorigins.win raw 代理 | 408 Request Timeout（服务端取大文件超时） |

## 4. 结论与后续

- RainSynAll100 是 RainMamba 四个变体之一，**其余三个（VRDS / LWDDS / RainVIDSS）已通过真实推理探针**，
  基线覆盖率不受阻断性影响，仅少一个 deraining 变体。
- 本轮不做任何替代：不用其它变体权重冒充，不做训练/微调（用户"暂不训练"约束有效）。
- 若日后 drive.google.com 可达或出现镜像，按交接要求执行：下载为独立 `.part`，
  严格加载／严格模型匹配通过后才替换现有文件，失败则保留失败记录。

## 5. 复现命令

```bash
# 复核截断
/data1/rrj/conda_envs/agentic_video/bin/python -I - <<'PY'
import zipfile
path = "/data0/rrj/checkpoints/rainmamba/RainSynAll100.pth"
try:
    with zipfile.ZipFile(path) as archive:
        print("OK", len(archive.namelist()))
except Exception as error:
    print("FAIL", type(error).__name__, error)
PY

# 可达性
for h in https://drive.google.com/ https://drive.usercontent.google.com/ https://hf-mirror.com/; do
  timeout 15 curl -sI -o /dev/null -w "$h -> %{http_code} %{time_total}s\n" "$h" || echo "$h -> FAIL"
done
```
