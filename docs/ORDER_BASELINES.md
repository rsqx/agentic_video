# 顺序基线（阶段三）设计说明与待确认项

日期：2026-10-31
状态：**代码完成，CPU 回归通过；未在 GPU 上产生任何对比结果。**

本轮只做“可公平比较的顺序基线”，不声明任何一条策略更好。下文区分三种东西：**已实现并测试的事实**、**按定义必然成立的性质**、**尚未确认的事项**。

---

## 1. 为什么要单独做这一层

原有 6 个消融（`linear` / `reflection` / `full` / `no_retrieval` / `no_rollback` / `no_reschedule`）改变的是 **反思、回滚、重排、检索** 这些开关，不是任务顺序。想回答“换个执行顺序会不会更好”，用它们做对照会把两个变量混在一起：例如 `linear` 同时关掉了回滚与重排。

因此新增 4 个顺序消融，**除 `order_policy` 外所有 router 键完全相同**：

```python
_ORDER_BASE = dict(execution_mode="reflection", with_retrieval=False,
                   with_rollback=True, with_reschedule=True)
```

这组设置与既有 `reflection` 消融一致 —— 也就是说，顺序比较的默认环境是“有反思、无检索”，而不是凭空新造的一个配置。这一点由 `tests/test_order_policies.py::test_order_variants_hold_every_other_switch_identical` 锁定。

---

## 2. 四个策略的定义

实现在 `src/baseline/orchestrator/order.py`，接入点是 `Router.schedule()`。

| 变体名 | `order_policy` | 定义 |
|---|---|---|
| `order_router` | `router` | 保持 router 的原始提议（**默认行为，等同于本轮之前的所有运行**） |
| `order_reverse` | `reverse` | 反转 **router 对此案例的提议** |
| `order_random` | `random` | 用显式整数种子对 router 提议做均匀洗牌 |
| `order_expert` | `expert` | 固定的规则表排序 |

### 2.1 `reverse` 反转的是什么

**反转的是 router 的提议，不是 agenda。**

原因：LLM router 可能给出与 agenda 不同的顺序。如果 `reverse` 反转 agenda，而 `order_router` 用 router 顺序，那两边差的是“顺序 + router 与 agenda 的差异”两件事，对照就不成立。以 router 提议为基准，`order_reverse` 相对 `order_router` 只差一次反转。

副作用（已在本轮记为限制）：当 router 恰好返回 agenda 顺序时，`reverse` 是 agenda 的完整反转；当 router 返回别的排列时，反转的是那个排列。**两种情况下都只改顺序**，但“反转的基准”会随 router 变化，这一点必须写进任何结果解读。

### 2.2 `random` 的种子与复数次运行

- 种子是**实验输入**（`--order-seed`），不写死在变体定义里。只支持一个固定种子的“随机基线”不是基线。
- 未给种子直接报错，**不会**回退到时钟种子。理由：无法复现的洗牌，事后无法复核，等于制造不可撤销的数字。
- 脚手架支持“多种子运行”的方式是**多次调用**，每次一个种子、一个输出目录：
  ```bash
  for s in 0 1 2 3 4; do
    scripts/run/run_experiments.py --manifest M.json --output runs/random-seed$s \
      --variants order_random --order-seed $s
  done
  ```
  **本轮未做多种子聚合**：跨种子的均值和方差还没有实现，也没有对应的统计口径。已知的限制写在下面第 6 节。

### 2.3 `expert` 规则与不匹配时的处理

规则表在**写代码时固定**，写在 `EXPERT_RULES`，不做逐案例调整：

1. `video_frame_interpolation`
2. `super-resolution` / `video_super_resolution`
3. `motion deblurring` / `video_deblurring` / `defocus deblurring`
4. `dehazing` / `video_dehazing`
5. `deraining` / `video_deraining`
6. `denoising` / `video_denoising`
7. `video_decompression` / `jpeg compression artifact removal`
8. `brightening` / `low_light_enhancement`

理由（也在代码里写明）：帧率变化改变帧数、后续工具都是按原帧数验证的，所以时间维度放最前；超分放几何退化之前没意义，所以几何退化先做；雾/雨模型作用在模糊帧上无法分离场景与伪影，所以几何退化先于去噪；提亮是唯一会与噪声放大复合的单调光度步骤，所以放最后。

**不匹配时的确定性处理**：规则表未覆盖的任务统一追加在**所有已知规则之后**，彼此保持输入顺序。这样结果是稳定可复现的，而不是“随便塞在后面”。被追加的任务会出现在 `unknown_for_expert()` 的返回值里，供记录核对。

### 2.4 顺序完整性

所有策略的返回值都必须是输入的**排列**：不增、不删、不重复。这一点有三重保证：

1. `order()` 只做重排，不构造新任务名；
2. `Router._apply_order_policy()` 在重排后再次调用 `Router.validate_plan(reordered, plan)`；
3. 审计 `_order_review()` 独立检查 `sorted(planned) == sorted(agenda)` 且无重复。

---

## 3. 记录了什么

单案例 `summary.json` 新增：

```json
"task_order": {
  "policy": "reverse",
  "seed": null,
  "changes_order_only": true,
  "agenda": ["denoising", "deraining", "brightening"],
  "planned_order": ["brightening", "deraining", "denoising"],
  "executed_order": ["brightening"],
  "policy_record": { "...": "describe() 的完整输出，含 affect/fixed 声明" }
}
```

`planned_order` 是应用策略后的计划；`executed_order` 是**实际被接受的**任务序列。反思可能提前终止，所以后者可能只是前者的前缀 —— 记录两者才能验证“只改了顺序”这个声明，而不是只能相信它。

批处理目录新增 `order_policy.json`：

```json
{
  "variants": { "order_reverse": { "policy": "reverse", "changes_order_only": true,
                                   "affects": ["task_order"],
                                   "fixed": ["diagnosis","task_set","candidate_tools","budget",
                                             "reflection","rollback","reschedule"] } },
  "order_seed": null,
  "shared_settings": { "execution_mode": "reflection", "with_retrieval": false,
                       "with_rollback": true, "with_reschedule": true }
}
```

这个文件存在的意义是把“只改了顺序”写成**运行产物**，而不是只写在提交说明或本文档里。

---

## 4. 审计如何证明对照成立

`src/baseline/audit.py::_order_review()` 做四项检查，任何一项失败都会进入 `run_integrity.issues`：

| code | 含义 | 严重度 |
|---|---|---|
| `order_plan_not_a_permutation` | 计划不是 agenda 的排列（增/删/重复） | error |
| `order_executed_reordered` | 实际执行顺序不是计划的前缀（发生了重排） | error |
| `order_agenda_differs_between_variants` | 同案例在不同变体下**诊断不同**，对照无效 | error |
| `order_policy_mismatch` | summary 里的策略名与变体声明的策略不符 | error |
| `order_random_unseeded` | random 策略没有整数种子 | error |
| `order_identical_across_variants` | 所有变体计划顺序完全相同，该案例无法区分策略 | **warning** |

最后一条是 warning 不是 error：顺序相同不是错误，只是这个案例对比较没有信息量。

**没有做的一件事**：审计不检查候选工具列表在不同变体之间是否一致。候选工具来自 config，而 `order_policy.json` 已经固定了共享设置、`config_sha256` 也在 record 里；但审计没有像 `_provenance()` 那样逐项比对 `_candidate_map`。这是一处**已知缺口**，若要严格证明“候选工具未变”，需要额外加一项检查（本轮未加，因为它依赖 run 目录里的 variant config 与快照对齐，属于另一条已有逻辑）。

---

## 5. 测试

新增 3 个测试文件，共 49 个用例：

- `tests/test_order_policies.py`（29）：四个策略都是排列；`reverse` 反转 router 而非 agenda；random 种子可复现且跨种子确实变化；无种子报错；expert 确定且忽略输入顺序、规则顺序、未覆盖任务处理；`describe()` 的 affect/fixed 声明；四个变体除 `order_policy` 外完全相同；`experiment_config` 的种子校验；router 集成；默认策略不改变既有行为；批处理写出 `order_policy.json` 并记录具体顺序。
- `tests/test_order_audit.py`（10）：一致记录无 finding；**故意注入**不同的 agenda、丢任务、重复任务、执行顺序乱序、策略名不符、random 无种子，逐条断言被抓到；提前终止的前缀被接受；顺序相同只是 warning；旧记录（无 `task_order` 字段）被忽略而不是报错。
- `tests/test_loop_order_recording.py`（7）：驱动**真实的 `ThreeAgentLoop`**（注入 identifier/assessor/tool），验证 summary 里确实写了 policy / agenda / planned_order；reverse 只改顺序、诊断不变；expert 按规则排；random 记录种子；未接受任何任务时 `executed_order` 为空而不是伪造；审计接受一致记录、拒绝被篡改的诊断。

全量 CPU 回归：**455 passed / 21 warnings / 47.44s**（阶段二基线 406）。

运行命令：
```
PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  /data1/rrj/conda_envs/agentic_video/bin/python -B -m pytest tests -p no:cacheprovider \
  --basetemp /tmp/p3-full -q
```

实测命令（stub 案例，plan-only，不加载任何模型）：
```
/data1/rrj/conda_envs/agentic_video/bin/python -B scripts/run/run_experiments.py \
  --manifest M.json --output OUT --variants order_router order_reverse order_random order_expert \
  --order-seed 0 --offline-router --plan-only
```

---

## 6. 兼容性与未验证内容

**兼容性**
- 不给 `order_policy` 时行为**逐字不变**（`Router.schedule` 走原路径），有测试锁定。
- `ABLATIONS` 新增 4 个键，既有 6 个的定义与顺序未改。
- `summary.json` / `results.jsonl` 只新增 `task_order` 字段，未删除或改名既有键。
- `--order-seed` 只对 `order_random` 有效，其他 variant 传了会报错，避免“标了种子其实没生效”。

**未验证 / 已知限制**
1. **没有 GPU 对比结果。** 本轮不启动训练，也没有跑任何真实 agent 的顺序对比。所有结论仅限于“记录与审计机制正确”。
2. **多种子聚合未实现。** `random` 可以跑多次，但没有跨种子的聚合与置信区间。
3. **审计未比对候选工具列表**（见第 4 节末尾）。
4. **`reverse` 的基准随 router 变化**（见 2.1 末尾）。
5. **`expert` 规则是人工先验，未经实验标定。** 表里的顺序来自常见的退化恢复实践，不是在本项目数据上调出来的；它作为**固定基线**使用是合适的，但不能声称它是最优顺序。

---

## 7. 待确认项：Ar-Zero-Shot

任务书要求 **"Ar-Zero-Shot 先核对原文定义，不能将 `no_retrieval` 重命名充数"**。

本轮核查结果：

- 在仓库内检索 `Ar-Zero-Shot` / `ArZero` / `ar_zero` 等写法，**未找到任何定义、引用或实现**。
- 现有 `no_retrieval` 消融的定义是 `with_retrieval=False`，是**关闭经验检索**，与“零样本”不是同一个概念（零样本通常指不使用任何训练示例，与是否检索经验库无关）。
- 因此本轮**没有**新增、改名或声称任何 Ar-Zero-Shot 基线；`no_retrieval` 保持原名与原语义。

需要提供才能落实的信息：Ar-Zero-Shot 的原始出处（论文/章节）、它在这套三 agent 系统中的具体配置（哪些开关、是否禁用经验库、是否禁用验证器），以及它与 `no_retrieval` 的预期差异。在这些确认之前，任何以该名字提交的配置都只能算**待确认草案**，不能算对照实验。
