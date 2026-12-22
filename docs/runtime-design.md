# 运行时设计原则

本文记录 botlab-python 本地运行时（`src/botlab/_runtime/`，入口 `LocalRuntimeSession`）
逐帧路径的设计原则，以及评审这类改动时的口径。写的是**决定**，不是愿景：落地的地方由
具名测试锁定（见文末），评审按同一张清单走。读者是改 `_runtime/` 的贡献者与评审者。
写 `controller.py` 的作者看 [decision-table.md](decision-table.md) 的「判断法」，那是
同一条思路在用户代码一侧的对应物；逐帧路径的公共接口见 [embedding.md](embedding.md)。

目录：

1. [实时控制循环只处理随帧变化的信息](#实时控制循环只处理随帧变化的信息)
2. [一项工作放在哪里做：三类处理时机](#一项工作放在哪里做三类处理时机)
3. [前后对照：按键声明与命令回读](#前后对照按键声明与命令回读)
4. [提前计算的结果：归属、有效期与重建时机](#提前计算的结果归属有效期与重建时机)
5. [控制图的算术怎样执行](#控制图的算术怎样执行)
6. [逐帧改动的评审与验收清单](#逐帧改动的评审与验收清单)
7. [边界与常见误区](#边界与常见误区)
8. [由这些测试锁定](#由这些测试锁定)

## 实时控制循环只处理随帧变化的信息

**能在编译期、初始化期确定的信息，就不要在每个控制周期重新计算。**

适用范围是逐帧执行路径，以及它前面的几个阶段——静态工作就是前移到这些阶段去的：

- **控制计划编译**（`PlanExecutor.compile()`）：执行序、端口到槽位的连线、观测绑定。
- **会话初始化与控制器注册**（`LocalRuntimeSession.__init__()`、
  `registerPolicyController()` 的单计划与控制器组两条路径、`registerStep()`）：
  节点与机器人的归属、布局与索引、命令节点与按键声明。
- **每个 rollout 之前的 reset 前奏**（`reset_for_run()` / `_reset_group_rollout()`）：
  随回合失效的状态在这里清掉或重建，不留到首帧去补。
- **逐帧执行路径**：`compute_control()` → `_evaluate()`（填观测、执行计划、组装
  控制量、构造 `ControllerOutput`）、`step_native()`、物理子步与子步限幅器。

原则的另一半同样重要：**可能每帧变化的输入，必须在当前控制周期读取、检查和处理。**
对无法保证不变的输入，保留运行时处理和必要的安全检查。这条原则划的是一项工作的位置，
不是「能缓存就缓存」（见[边界与常见误区](#边界与常见误区)）。

为什么立这条原则：

- **预算是固定的。** 默认 50 Hz 控制，每个控制步 20 ms；推理与物理子步各占一块，
  Python 一侧每帧多出的常量开销直接从余量里扣。issue #51 / #52 的测量环境是 RK3576
  板卡：一个 121 节点、既没有按键节点也没有命令节点的计划，每帧整理 `claimed_keys`
  的表达式（遍历结果恒为空集）单次中位约 96 µs，恒返回 `{}` 的回读表达式约 41 µs。
- **成本会随无关规模增长。** 逐帧遍历全部节点，代价随计划规模涨，与「本帧真正需要的
  信息」无关。
- **一个事实只推导一次。** 注册期算一次、重建点明确，就不会出现「每帧重新推导、两帧
  推出不同结果」的漂移；测试也只需在重建点上断言。

## 一项工作放在哪里做：三类处理时机

判断一项工作放在哪里做，只问一件事：**它的输入什么时候变。**

| 信息何时变化 | 处理时机 | 形态 | 本仓示例 |
| --- | --- | --- | --- |
| 只有计划结构变化时 | 编译计划或注册控制器时计算，计划替换时更新 | 提前算好，随计划或会话保存 | 按键声明 `_declared_user_input_key_codes`；命令节点列表 `_command_node_ids` 与声明快照 `_command_plans`；节点与机器人的归属（`scoped_node_id()`、绑定上的 `owner`）；执行序与连线 `PlanExecutor._steps`；metrics 绑定 `_metric_bindings`；状态机表 `_machines`；`end_after_steps` 的步数上限 `_run_step_limit` |
| 只有运行环境或会话绑定变化时 | 初始化或重新绑定时解析，按会话保存 | 提前解析，重新绑定即重建 | 观测绑定的作用域（`_scope_observation_bindings()` 写入的 `qposOffset` / `qvelOffset` / `namePrefix`）；关节索引与数据布局 `_layouts`、`_pd_index_cache`；自定义控制器的 `_custom_bindings` / `_sensor_bindings`；模型路径 `_resolve_model_paths()`；`$botlab` 计划引用 `_resolve_plan_references()`；每个控制步的物理子步数 `_sample_substeps` |
| 可能每帧变化 | 在当前控制周期读取、检查和处理 | 当步读取与处理，不当缓存用 | 物理状态与传感器数据、节点输出缓冲；实际按下的键 `pressed_keys()`；Python 控制器用 `key_pressed()` 动态查询的键 `_queried_keys`；命令节点的当前值 `_readback`；`Frame`、metrics、场景事件 |

**静态与动态的区分。** 同一个节点上两种信息并存。**计划是否包含命令节点**是静态
信息——注册时 `_publish_command_nodes()` 就把 `_command_node_ids` 定成了元组。
**命令节点的当前值**是动态信息——每个 `obs-commands` 节点在填观测时算出自己的向量，
才写进 `_readback`。所以无节点时可以直接给出空结果，连读都不必读；有节点时依然要
每帧读取当前值。

判据是「这项输入在两次调用之间会不会变」，不是「它看起来像不像常量」。处理器可能
替换输出缓冲，所以 `PlanExecutor` 的连线里存的是源处理器而不是缓冲对象，每一步仍从
当前的源槽位读——编译期定下的是调度，不是缓冲。

## 前后对照：按键声明与命令回读

两处改动（issue #51、#52，PR #58）都落在 `_evaluate()` 构造 `ControllerOutput` 的同一次
调用里。下面的代码取自 `src/botlab/_runtime/_host_runtime.py`，只留相关行。

### 按键声明（#51）：从每帧遍历到注册期收集

`claimed_keys` 是页面要认领的键（`preventDefault` 并转发）：Python 控制器用
`key_pressed()` 问过的键，加上计划里 `obs-user-input` 节点声明的键。后者只取决于已
注册的计划。

**改前**——每帧重新读一遍计划：

```python
return ControllerOutput(
    ...,
    claimed_keys=sorted(self._queried_keys | self._declared_user_input_keys()),
)

def _declared_user_input_keys(self):
    return {
        str(code)
        for plan in self.compiled_plans()
        for node in plan["nodes"]
        if node.get("type") == "obs-user-input"
        for code in (node.get("data") or {}).get("keys") or ()
    }
```

每个控制步都调 `compiled_plans()`（新建一个元组、每个计划一个临时字典），再遍历每个
计划的全部节点。成本是 O(节点总数)，与计划里有没有按键节点无关。

**改后**——注册期收集，按会话保存，逐帧只做并集与排序：

```python
# __init__：空集起步
self._declared_user_input_key_codes = frozenset()

def _rebuild_declared_user_input_keys(self):
    """Refresh the session's cached static key codes after plan changes/reset."""
    self._declared_user_input_key_codes = frozenset(
        self._collect_declared_user_input_keys()      # 上面那同一个遍历
    )

# _evaluate()：每个控制步
claimed_keys=sorted(
    self._queried_keys | self._declared_user_input_key_codes
),
```

遍历原样保留，只是挪到了重建点（见下一节的表）：注册单计划或控制器组时、reset 前奏、
步内 reset 重建那一步之前。交互模式下每步调用的 `_publish_claimed_keys()` 读的也是这份
缓存。

逐帧留下的 `self._queried_keys` 是动态信息——Python 控制器任何一帧都可能多问一个键——
所以并集与排序留在每帧，成本随**认领的键数**增长，而不是随节点数。代价是注册时与每次
reset 前奏各多一遍 O(节点数) 的遍历——一次注册、每个 rollout 各付一次；稳态每帧的节点
遍历次数为零。

### 命令回读（#52）：无命令节点时跳过读取

**改前**——每帧都读：

```python
readback=self.command_readback(),
```

会话没有 `obs-commands` 节点时，`_command_node_ids` 在注册时就已经是空元组；
`command_readback()` 里那次函数内 import、两层调用和新建的空字典，换回来的恒为 `{}`。

**改后**——用静态事实做判据：

```python
readback=self.command_readback() if self._command_node_ids else {},
```

- 有命令节点：行为不变，每帧按会话读取当前值，包括「没有新输入时保留上一次值」。
- 无命令节点：直接给出空字典，跳过读取。
- 判据只用「计划里有没有命令节点」。**不**拿「是否挂着显示端」或「本帧有没有新输入」
  来判断：前者与 `ControllerOutput` 无关，后者是动态信息，拿它做判据会丢掉上一次的值。
- 空字典每帧新建。`ControllerOutput` 是 frozen dataclass，但 `readback` 字段是可变
  字典，共用一个实例会让调用方改了上一帧的回读、下一帧跟着变。

代价为零：判据 `_command_node_ids` 是注册时本来就算好的。

### 常量节点：从每拍复制到填一次保持

`obs-constant` 的值只在声明里变，但过去每个控制步都 `set_data(processor._constant.copy())`：
每个常量一次数组复制加一次槽位写入，g1-instinct-supermimic 有 50 个常量。之所以每拍
复制，是因为下游可能保留或原地改写输入；要保持，就得先知道下游不会写。

**判据是「谁读这个常量」**，这是编译期能回答的问题。`PlanExecutor._hold_constants()`
在编译时、建执行程序之前看一遍连线：常量的每个读者（穿过 `proc-reroute` /
`proc-signal-*` 这类输出就是输入的直通节点）都是 `_executor._READONLY_READERS` 里的
内置处理器、且实例上没有被替换过 `compute`，才给常量处理器标上 `_constant_hold`。
`compute()` 节点、动作钩子、`model-onnx`（它的输入视图交给推理会话与观察者）、项目
自己的处理器类、编译时已替换的 `compute`：常量照旧每拍复制。新增处理器类必须被归到
`_READONLY_READERS` 或 `_PROJECT_READERS` 一侧，`test_every_builtin_processor_is_audited`
盯着这张表。

**改后**——`fill_observation` 对标过的常量只装一次缓冲，之后每拍只比对对象：

```python
buffer = processor._constant_buffer
if buffer is not None and buffers and buffers[0] is buffer:
    return                      # 保持中：声明值还在原处
value = processor._constant.copy()
processor.set_data(value)
if processor._constant_hold:
    processor._constant_buffer = value
```

回放用自己的样本 `set_data` 覆盖时，对象变了（float32 换缓冲）或原地写入时
`set_output_data` 清掉 `_constant_buffer`（float64 写入现有缓冲），下一次
`fill_observation` 就恢复声明值，与过去逐拍复制时完全一致；`reset()` 同样让它重新填一次。

**编译后还会变的是读者的 `compute`**（实例上替换或类上包装），这是运行期事实，所以
不能只在编译时看一次：

- `step()` 每步核对一次（`_holds_intact`）：读者类的 `compute` 仍是审计过的那个、
  观测访问器仍是原函数，以及**换了就会立刻生效**的读者——普通步骤与 NumPy 分组里的
  读者——实例上没有 `compute`。编译循环的成员不逐步核对：循环到下一次 reset 前只跑
  自己的指令行，不调用成员的 `compute`，`reset()` 再把全部读者看一遍（与 `recheck()`
  同一个边界）。`available_metrics` 进入和退出时，按当前编译循环重新确定要核对的读者。
- 发现变化即 `_drop_holds()`：全部常量回到每拍复制，循环也重新拷入。只降不升：标记
  只在编译时给出。

**编译循环**（`TapeUnit`）把保持中的常量排在输入块末尾：其余输入仍每拍校验长度并
`np.concatenate` 进块，保持中的常量只在缓冲对象变了的那一步再拷一次（同样走
`np.concatenate(..., casting="no")`，所以形状或类型不对时一样交还给处理器报错）。
每一步仍然读当前的源槽位，缓存的是「这个缓冲还没被换掉」这个事实，不是值。

**代价。** 编译时多一遍连线遍历（O(边数)）；每步多一次 `_holds_intact`，成本随
**保持中的常量的、不在循环里的读者数**增长，无保持的常量时是一次 `is not None`。
前后对照的数字（本机与板端）见引入它的 PR。

### 改前测量与验证

issue #51 / #52 在 RK3576（Python 3.10.12）上用同一个 121 节点计划给出了**改前基线**：

| 测量 | `claimed_keys` 表达式 | `readback` 表达式 |
| --- | --- | --- |
| cProfile 只跟踪控制计算，含子调用，两轮均值 | 125.27 / 132.25 µs/帧 | 53.71 / 57.81 µs/帧 |
| 关闭 profiler，逐帧随机抽测的单次中位 | 96.42 µs | 41.22 µs |
| 同法测的对照路径（改后逐帧保留的那部分工作） | 8.84 µs（只整理动态查询的键） | 2.10 µs（空节点列表直接返回空字典） |

上表不是前后对照：改后的耗时要用相同输入对合并后的代码复测，不能由基线推算。PR #58
的验证是调用计数测试加行为一致性测试（见文末）——稳态的步不再遍历节点表，无命令节点
时会话回读调用为零；`claimed_keys` 与 `readback` 在无按键节点、静态与动态键重叠、
控制器组、会话隔离、reset 与更换计划各情形下保持一致。

## 提前计算的结果：归属、有效期与重建时机

| 提前计算的结果 | 归属 | 有效期 | 重建时机 |
| --- | --- | --- | --- |
| `_declared_user_input_key_codes`（`frozenset`） | 会话实例的属性，不是模块级状态 | 从一次重建到下一次重建，随会话关闭消失 | ① `registerPolicyController()`（单计划）与 `_register_controller_group()`（控制器组）的末尾；② `reset_for_run()` 与 `_reset_group_rollout()`；③ `_evaluate()` 里步内 reset 之后、重建那一步之前 |
| `_command_node_ids`（元组）、`_command_plans`（声明快照） | 会话实例的属性；它们指向的斜坡与回读是进程级状态 | 注册到 `close()` | 只在注册时的 `_publish_command_nodes()`；`close()` 置空，并按这些 id 释放进程级状态 |
| 常量的保持标记 `ObservationProcessor._constant_hold`，以及 `PlanExecutor` 上的 `_held`（被保持的常量）、`_held_readers`、`_held_classes`、`_held_watched` | 计划（`PlanExecutor`）的属性，标在它编译出的处理器上 | 从一次编译到下一次编译；中途任一读者的 `compute` 被替换即整体撤销 | 编译时 `_hold_constants()`（建执行程序之前）与 `_watch_held_readers()`（之后）；`step()` 每步核对，`reset()` 全量核对，只降不升；`dispose()` 清空 |

四个场景要逐项说明：

- **计划更换。** `registerPolicyController()` 重新注册时整体换掉会话的旧计划，并在
  末尾重建按键声明，旧计划的键不会留下：先注册声明 `KeyA` / `KeyB` 的计划，换成无按键
  计划后声明为空，再换成声明 `KeyC` 的计划。注册期重建点必须出现在**每一条**注册
  路径上（目前单计划与控制器组各一处）；新增注册路径时把重建一起加上。
- **会话重建。** 缓存随会话对象生灭：新会话从空集、空元组起步，不继承上一个会话的
  任何声明。`botlab run --native` 的 Recompile 换的是新的 runner 进程，
  `open_headless()` 每次进入新建会话，都天然满足。要单独交代的只有进程级状态：命令
  斜坡与回读存在 `_command_input` 的模块级字典里，不随会话生灭，所以 `close()` 按
  `_command_node_ids` 逐个 `release_command_node()`，下一个用同样节点 id 的会话从
  静止起步。
- **多机器人。** 控制器组是每个机器人一份子计划，缓存是全部子计划的并集：按键声明
  取所有 `obs-user-input` 节点的键码；命令节点 id 经 `scoped_node_id()` 带上 owner
  前缀（`first:commands`、`second:commands`）再去重，同名节点在不同机器人下互不
  覆盖，回读按这些 id 取值后合并成一个按参数名的字典。
- **会话隔离。** 同一进程可以有多个会话。静态声明是实例属性，会话 A 的节点不会算进
  会话 B；进程级回读表按节点 id 分列，会话只读 `_command_node_ids` 列出的那些。

新增一项提前计算的结果时照同样的方式交代：归属（计划、会话还是进程）、有效期（到
下一个重建点）、重建时机（选在信息可能变化的边界上）。

reset 前奏里的重建在计划没换时是多余的一遍，但一个 rollout 只付一次 O(节点数)，换来的
是「每个 rollout 首帧之前缓存一定与已注册计划一致」，不必去论证 reset 路径上没有人动
过计划——宁可在这种低频边界多重建一次，也不要把「是否过期」的判断留在逐帧路径上。

另外两条：调度本身变了，依赖它的结果要跟着重建——`available_metrics` 缩小执行序时同步
缩减 `_metric_bindings` 与 `_machines`，按保留的节点重建分支和编译循环或 NumPy 分组。
如果仅移除无输入的被动观测，保留节点不会读取这些观测。编译循环可沿用原指令、
分支分派和动作帧表，避免首拍复制整套动作。重建时若输出或历史状态换了缓冲区，
退出时会把值写回原缓冲区并恢复外层程序和绑定。嵌套调用和异常退出也按这个顺序恢复。
对外的值是副本或不可变对象
（`_declared_user_input_keys()` 返回新的 `set`，空回读每帧新建），缓存的内部表示不外露。

## 控制图的算术怎样执行

控制图编译时，执行序里相邻的算术节点会翻译成一张指令表（`_tape.py`），每个控制步由一个
通用循环（`_tape_kernel.py`）一次执行完。循环用 [Numba](https://numba.pydata.org/) 编译，
每个安装环境只编译一次并缓存到磁盘；换项目只换指令表，不重新编译。

- **安装：**`pip install 'botlab-python[fast]'`。没装 Numba 时，同一份计划改由 `_batch.py`
  用 NumPy 分组执行，再不满足条件就逐个节点执行，结果相同，只是更慢。
- **提前编译：**`python -m botlab._runtime._tape`。首次编译在 RK3588 上约 20 到 45 秒，
  板端应在安装或服务启动时完成，不要留给第一个控制器。
- **关闭：**设置 `BOTLAB_COMPILED_LOOP=0`，宿主可在循环尚未编译好时用它避免现场编译。
- **顺序与结果不变：**节点仍按原执行序计算，结果与处理器逐位一致。
- **错误仍由处理器给出：**输入会被处理器拒绝时，循环停在该节点之前，由处理器自己运行、
  报错并留下状态，然后从下一个节点继续。
- **不翻译的节点：**模型推理、`compute()`、深度图来源和被替换过 `compute` 的节点仍单独执行。

处理器仍是语义的唯一定义。改动某个处理器的算术时，要同步修改 `_tape.py` 里对应的翻译，
`tests/runtime/test_plan_tape.py` 会逐个算子比较两边。

### 带按需分支的计划

`proc-mode-select` 只计算选中的分支（`on_demand` 的来源处理器），其余分支这一步不运行。编译循环
在选择器与全部分支都能翻译（内置处理器、`compute` 与 `selected_slot`/`compute_selected` 未被替换）
时，把选择器、每个分支和选中的输出写入编进同一批指令行：先由 `DECIDE` 把选中的输入偏移记进循环
私有的状态槽，每个分支前的 `GUARD` 只在偏移相符时跳过或进入该分支的行，最后由 `EMIT` 从该偏移拷贝
（passive 模式写零）。未选中的分支一行也不运行；分支被处理器拒绝时停下由该处理器自己计算、报错，
再从该分支行块之后继续，状态与 `_run_schedule` 的 `_run_entry` 一致。

选择器或任一分支不能翻译时（例如测试里的 `CountingSampler` 子类、被替换的方法），选择器连同分支
仍作为程序里的一项（`_executor._Branching`）由 Python 按 `_run_entry` 运行，编译循环的单元在这一项
前后断开。NumPy 分组把这一项当普通步骤，等分支与选择器的全部输入就绪才运行。因此哪些分支运行、
分支的报错与状态都与逐节点执行一致。`tests/runtime/test_plan_branches.py` 逐字节对比两条路径。

Numba 的磁盘缓存按 `_tape_kernel.py` 整个源文件的哈希失效：新增或修改指令、常量或内联辅助函数都会
让旧缓存不再命中并重新编译；指令编号只在末尾追加，`run` 的签名保持不变。

## 逐帧改动的评审与验收清单

改动触及逐帧路径时，作者把下面这段贴进 PR 描述逐项填，评审对着它和后面的细则看。

```text
逐帧路径改动（docs/runtime-design.md「逐帧改动的评审与验收清单」）
- 依赖的实时输入：<哪个量可能每帧变；没有则写明挪到了哪里>
- 成本随什么增长：<…>；无关节点时：<空集合 / 空结果 / 跳过调用>
- 提前计算的结果：<名称>；归属 <计划 / 会话 / 进程>；有效期 <…>；重建时机 <…>
- 验证：<测试名>；测量环境 <机器 / Python 版本 / 是否开 profiler>
  初始化（注册 + reset 前奏）前 → 后；稳态每帧 前 → 后
```

细则分四组：前两组是说明义务，后两组是验收。

**逐帧新增的遍历、查找或临时对象构造**

- [ ] 说明它依赖哪一项实时输入（哪个量可能每帧变）。说不出来，就按上面的表挪到编译、
  注册或初始化。
- [ ] 说明成本随什么增长。随节点总数、计划数这类与本题无关的规模增长时，给出无关节
  点时的退化路径：空集合、空结果，或跳过调用（#52）。
- [ ] 输入无法保证不变时保留运行时检查。可以提前计算并用廉价检查守着，像
  `_pd_index_cache` 那样每帧比对索引数组的内容签名，变了才重算。

**提前计算的结果**

- [ ] 写明归属、有效期和重建时机；每条注册路径都重建。
- [ ] 覆盖计划更换（旧声明不残留）、会话重建（从空开始，进程级状态有释放点）、多
  机器人（并集与 owner 前缀，同名节点不互相覆盖）、会话隔离（同进程两个会话互不可见）。
- [ ] 对外返回副本或不可变对象；空结果也是每帧独立的对象。

**行为一致**

- [ ] 控制结果逐帧不变：`control`、`substep_pd`、`action`。
- [ ] 外部可观察行为不变：`claimed_keys`（去重排序）、`readback`（含保留上一次值）、
  发给页面的 `commandNodes` / `claimedKeys` / `readback` 帧、报错信息。

**性能验收**

- [ ] 相同输入做前后对照：同一个计划、同一段帧序列，预热后再测。
- [ ] 分别报告初始化代价和稳态每帧耗时：前者给注册与 reset 前奏的一次性开销，后者给
  预热后若干帧的逐帧中位数，写明测量环境（机器、Python 版本、是否开 profiler）。只给
  改前基线，或只给一组数字，都不算对照。
- [ ] 空结果路径与有内容的路径都测到。
- [ ] 调用计数测试防回归：给被怀疑的遍历或调用包一层计数器，断言稳态若干帧内次数
  为零或等于预期值。写法见下。

### 调用计数测试的写法

`tests/runtime/test_compute_control.py` 里的两段，分别盯住 #51 与 #52 守住的路径。
计数器加在**会话保存的节点表**与**会话的方法**上，所以任何一条重新扫描静态信息的
路径都会让它归不了零；控制器组的节点表在各组项的 `nodes` 上，同样的写法适用。

```python
# 稳态的步不再为提取声明遍历节点
touched = []

class CountingNodes(list):
    def __iter__(self):
        touched.append(1)
        return super().__iter__()

session._plan_nodes = CountingNodes(session._plan_nodes)
for index in range(1, 4):
    step = _step_plan(session, index)
    assert step.claimed_keys == ["KeyA", "KeyW", "Space"]
assert touched == []
```

```python
# 无命令节点的计划：会话回读调用为零
original = session.command_readback
calls = []

def counting_readback():
    calls.append(1)
    return original()

session.command_readback = counting_readback
first = _step_plan(session, 0)
second = _step_plan(session, 1)
assert calls == []
assert first.readback == {} and second.readback == {}
assert first.readback is not second.readback
```

断言里同时核对输出（`claimed_keys`、`readback` 的值与「每帧独立」），计数为零而输出
变了同样不通过。

## 边界与常见误区

- **把原则读成「能缓存就缓存」。** 每帧会变的值——按键状态、命令值、传感器数据、
  输出缓冲——缓存起来是正确性错误，比慢更糟。
- **拿动态信息当判据。** #52 不用「本帧有没有新输入」决定是否回读，因为那会破坏
  「没有新输入时保留上一次值」。
- **共用空结果。** `{}`、`[]` 看起来可以复用，但调用方能改它；每帧新建（代价可忽略）
  或返回不可变类型。
- **在逐帧路径上判过期。** `if stale: rebuild` 放在每帧，等于把「何时重建」的推理留在
  最热的地方；把重建放到注册、reset 这些边界上。
- **以「是 O(1)」为由跳过说明。** 常数不小的调用同样按清单交代，#52 的空回读就是
  O(1) 的。
- **缓存对象本身。** 只缓存事实（有没有、是什么、归谁），不缓存每帧要重新读的值；
  `PlanExecutor` 的连线存源处理器而不是缓冲对象，就是为了允许处理器替换缓冲。

## 由这些测试锁定

- `tests/runtime/test_compute_control.py`
  - `test_plan_without_user_input_keeps_empty_claimed_keys`——无按键节点时声明为空集。
  - `test_static_and_dynamic_keys_are_merged_deduped_and_sorted`——静态与动态键并集、
    去重、排序；稳态的步不遍历节点表。
  - `test_group_claimed_keys_union_and_sessions_stay_isolated`——控制器组的并集；两个
    会话互不可见。
  - `test_reset_and_plan_replacement_refresh_static_keys`——reset 后保持，更换计划后
    重建。
  - `test_plan_without_commands_returns_fresh_empty_readback_without_calls`——无命令
    节点：回读调用为零，空字典每帧独立。
  - `test_command_readback_retains_last_values_and_isolates_sessions`——有命令节点：
    保留上一次值，会话隔离；底层 API 里 `None`（全部节点）与 `()`（一个不取）语义
    不同。
  - `test_group_command_readback_merges_owner_scoped_nodes`——控制器组的回读按带
    owner 前缀的节点 id 合并。
- `tests/runtime/test_host_runtime.py` 的 `CommandNodeOwnershipTest`——回读只取本会话
  的节点；`close()` 释放斜坡、注入与回读。
- `tests/runtime/test_constant_hold.py`——常量只被内置处理器读取时保持一个缓冲；
  被 `compute()` 节点（直接或经直通节点）或项目自己的处理器类读取时每拍复制；回放的
  `set_data`（换缓冲或原地写入）与 reset 后恢复声明值；读者的 `compute` 在实例或类上
  被替换时撤销保持；每个内置处理器类都归入了「只读」或「交给项目代码」一侧；保持与
  逐拍复制在随机输入、换缓冲与 reset 下逐位一致。
- `tests/runtime/test_observations.py` 的 `FillObservationTest`——保持中的常量在
  `set_data` 两种写入与 `reset()` / `init()` 之后的缓冲语义。
- `tests/runtime/test_command_input.py` 的 `MappedCommandTest`——映射按键的门按声明
  只规范化一次，一条映射向量只读一次按键集合，与逐映射读快照的旧实现随机输入逐位
  一致（含报错）。
- `tests/runtime/test_plan_tape.py`——编译后的循环与处理器逐位一致，错误、状态和回退路径
  也一致；循环对保持中的常量每个缓冲只拷入一次（逐步计数 `np.concatenate`），
  换缓冲、reset 与撤销保持后重新拷入。
- `tests/runtime/test_plan_batching.py`——没有 Numba 时的 NumPy 分组与处理器逐位一致。
