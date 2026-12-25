# 嵌入与扩展：在本地运行时之外驱动同一个控制器

`botlab` 包除了 `project()` / `Robot` 这套项目词汇，还有一组**给程序调用**的公共面：
`open_headless`（逐帧驱动本地仿真）之外，`ControllerInput` / `ControllerOutput` +
`LocalRuntimeSession.compute_control()` 让**别的物理拥有者**（真机、回放、远端仿真、
硬件在环）驱动**同一个**已编译的控制器。本文列出这些接口与运行时的扩展点：签名、
契约、缺失时的行为。全部遵守同一条规矩——**扩展点缺失或不支持时硬失败或显式报告，
绝不静默回落**。

公共模块总览（均有显式 `__all__`，由本仓测试锁定）：

| 模块 / 成员 | 内容 |
| --- | --- |
| `botlab` | `open_headless`、`ControllerInput`/`ControllerOutput`/`ObservationFrame`/`PD_COLUMNS`、SDK 全部声明词、`parse_restricted_yaml` |
| `botlab.plan_description` | `PLAN_DESCRIPTION_VERSION`、13 种 `*Op`、`PlanDescription`/`PlanStep`/`PlanLink`/`PlanGuard`/`PlanOperation`/`OPERATION_NAMES` |
| `botlab.plan_kernel` | `PlanKernel`、`PlanKernelUnsupported`、`register_plan_kernel`、`registered_plan_kernel`、`KernelBinding`、`PlanExecutor` |
| `botlab.observations` | `fill_observation`、`ObservationProcessor`、`SET_DATA`/`SET_OUTPUT_DATA`、`observation_mapping`、`transform_vector`、`projected_gravity_from_quaternion`、查询表、`derived_body_velocities`、相机配置函数 |
| `botlab.display` | `parse_input_snapshot`、`DisplayCommandError` |
| `botlab.command_input` | `set_input_snapshot`、`restore_input_snapshot`、`release_command_node`、`release_all_command_nodes`、`reset_input_state` |
| `botlab.control_plan` | `load_project`、`export_control_plan`、`validate_control_plan` 和项目清单工具 |
| `botlab.inference` | `configure_inference`、`controller_inference_info`、`OnnxSessionPool`、`shared_session_pool` |
| `botlab.compat` | Python 3.8/3.9 所需的 `zip(strict=True)`、`cache`、`ulp`、`is_relative_to` 和 `SLOTS` |
| `botlab.hil` 子模块 | `protocol`、`service`、`wsstream`、`worker`、`backends`、`agent`、`gateway`、`artifacts`、`onnx`（见 §8） |

目录：

1. [`compute_control`：外部供观测快照的控制步](#compute_control外部供观测快照的控制步)
2. [会话自省：驱动方在步进前要问的问题](#会话自省驱动方在步进前要问的问题)
3. [输入快照、reset 与 `reset_for_run(reset_physics=False)`](#输入快照reset-与-reset_for_runreset_physicsfalse)
4. [场景事件接收端](#场景事件接收端)
5. [推理观察者](#推理观察者)
6. [物理子步执行器限幅](#物理子步执行器限幅)
7. [计划描述与计划执行内核](#计划描述与计划执行内核)
8. [被动机器人](#被动机器人)
9. [HIL 存储与网关的扩展点](#hil-存储与网关的扩展点)
10. [配置解析与公共接口索引](#配置解析与公共接口索引)

## `compute_control`：外部供观测快照的控制步

```python
from botlab import ControllerInput, ControllerOutput, open_headless

with open_headless(project_dir) as run:            # 装配与 botlab-run 相同的运行时
    session = run.session
    session.reset_for_run(reset_physics=False)     # 只重置会话这一半；物理由调用方重置
    result = session.compute_control(ControllerInput(
        index=step,                                # 控制步序号
        fill_observations=fill,                    # (last_action, read_parameter) -> 原始状态
        last_action=previous.action,               # 上一步的 action；组控制器是 {robot_id: action}
        parameters={"gain": 1.5},                  # 仅本步有效的参数覆盖
        commands=[{"type": "keys", "pressed": ["KeyW"]}],   # 仅本步有效的页面输入样本
        reset=apply_reset,                         # 控制器请求 reset 时由调用方应用
    ))
    apply(result.control, result.substep_pd)       # 调用方自己的物理
```

- **`ControllerInput`**（frozen dataclass，`botlab` 导出）
  - `index: int`——控制步序号。
  - `fill_observations(last_action, read_parameter)`——观测生产者：按
    `session.observation_bindings()` 的顺序把一帧快照填进各绑定的处理器
    （`binding["processor"].set_data(...)`，或直接用
    `botlab.observations.fill_observation(binding, context)`），并返回
    `ObservationFrame` 协议约定的原始状态（`qpos` / `qvel` 为**完整模型向量**、
    `ctrl`、`actuator_force`、`time`）供自定义控制器的 `Robot.observe()` 读取；
    plan 控制器可以返回 `None`。控制器请求 reset 后会被**再次调用**，永远不在物理步之后。
  - `last_action`——上一步的 `ControllerOutput.action`。
  - `parameters: Mapping[str, float]`、`commands`——只对本步有效的覆盖；`commands`
    是页面发给 display socket 的同一组物理输入消息（`keys` / `gamepad` / `touch`，
    每种至多一条），由 `botlab.display.parse_input_snapshot` 做**同一套**校验，坏样本直接失败。
  - `reset(reason, spec)`——给定则控制器在步内的 reset 请求延迟到回调结束再交给它，
    它应用 reset 并返回新的起始时间；随后本步**从 reset 后的快照重建**（预 reset 的
    输出丢弃）。不给则由会话自己的物理应用 reset（本地运行的行为）。
- **`ControllerOutput`**（frozen dataclass，`botlab` 导出）——一步的产出，物理推进之前：
  - `frame`、`completed`——帧与结束条件。
  - `control`——原始 ctrl 向量（模型宽度）或 `None`；`substep_pd`——子步 PD 缓冲或
    `None`，在其绝对执行器下标上优先于 `control`。缓冲是**本步的活缓冲**，下一步前取走。
    启用前馈时，`substep_pd["tau_ff"]` 与 `target` 同序。外部物理每个子步应先计算
    `kp * (target - q) - kd * dq + tau_ff`，再应用 `effort_min` 和 `effort_max`。
    整组均未设置前馈时省略该列，混合组内未设置前馈的机器人对应项补零。
  - `action`——回灌给下一步的 `last_action`：float32 数组，组控制器为
    `{robot_id: array}`；自定义控制器为 `None`。
  - `metrics`（最近一次 `sim.metrics.update()` 的值，reset 前保留）、`decisions`
    （每个 `state_machine` 节点后的状态）、`scene_events`（本步 `sim.emit_scene()`）、
    `readback`（策略刚看到的命令值，按参数名；本步独立的字典，已注册计划没有命令节点时
    为空字典且不做回读）、`claimed_keys`（页面需要 claim 并转发的键码，去重排序：
    计划里 `user_input()` 声明的键——与 `key_pressed()` 的键码同样归一，`"w"` 即 `KeyW`——
    并上 Python 控制器用 `key_pressed()` 查询过的键）、`calls` / `inference_ms`
    （本步的 ONNX 调用次数与最近一次耗时）。
  - `action_buffers()`——控制量的 JSON 形式：`{"ctrl": [...]}` 和/或
    `{"substepPd": {...}}`，必填列名见 `botlab.PD_COLUMNS`，可选前馈列为 `tauFf`。被动步仍返回
    `{"ctrl": []}`。
- 会话关闭后或运行已结束时调用报 `RuntimeError`。`compute_control` **从不推进物理**。
- `session.control_payload(data=None)`——返回本步控制器产生的 `(ctrl, substep_pd)`；
  首步前无参调用可读取输出布局（raw ctrl 向量、单 plan 的 substep PD 载荷，或组控制器
  按机器人合成后的组合载荷）。已关闭/无控制器时同样硬失败。

本地拥有物理时钟的一方（`botlab-run`、`open_headless`）走同一个原语：
`session.step_native(step_index, last_action) -> ControllerOutput` 先 `compute_control`
再推恰好一个周期；`plan_step()` / `custom_step()` 与 `HeadlessRun.step()` 都是它的薄封装。
`HeadlessRun.last_output` 与 `LocalRuntimeSession.last_output` 给出最近一步的
`ControllerOutput`。

## 会话自省：驱动方在步进前要问的问题

| 成员 | 返回 | 用途 |
|------|------|------|
| `session.compiled_plans()` | `({"robot_id", "executor", "nodes", "output"}, ...` | 已编译的计划：组控制器每机器人一个；单计划一项（`robot_id` 为 `None`）；自定义控制器为空。组计划公开节点 id 带 owner 前缀（`<robot>:<id>`），单计划保留 plan 局部 id |
| `session.observation_bindings()` | 绑定列表 | 本步要填的全部观测绑定：plan 的各节点，或自定义控制器的 `bind_observations` 字段（带 `owner`/`field` 与机器人作用域）和传感器相机；组 binding 的 `nodeId`/`data["robot"]` 已按 owner/作用域填写 |
| `session.controller_fields()` | `{"ctrl", ...}` | 快照除观测节点外必须携带的原始状态：自定义控制器需要 `ctrl`、`actuator_force`；含原始控制输出的组控制器需要 `ctrl`；单计划为空 |
| `session.command_plans()` | `[{"owner", "nodes"}]` | 已注册的 `obs-commands` 节点（注册时声明快照，含初始 `values`、不含运行期向量），页面据此画控件 HUD / 认领按键；组节点 id 带 owner 前缀 |
| `session.control_payload(data=None)` | `(ctrl, substep_pd)` | 首步前读取控制负载布局；步内读取实时载荷 |
| `session.has_custom_controller` / `has_controller_group` | `bool` | 控制器种类 |
| `session.command_readback()` | `{name: value}` | 只读**本会话**命令节点的回读（同进程多个会话互不串扰） |
| `session.available_metrics(unavailable)` | 上下文管理器，产出缩减后的绑定列表 | 某些观测源给不出时，丢掉依赖它们的可选 metrics 分支，保留全部 sink 与反馈动作；调用方只填产出的绑定 |
| `session.reset_for_run(placement, *, reset_physics=True)` | — | 每次 rollout 前的 reset 前奏；`reset_physics=False` 只重置会话这一半（回调、输入斜坡、执行器、计数器、场景事件、metrics） |

> 驱动方自己的逐帧代码守同一条原则——编译期、初始化期能定的信息不在每个控制周期重算：
> `compiled_plans()`、`observation_bindings()`、`command_plans()` 与首步前的
> `control_payload()` 每个 rollout 问一次并保存（注册或更换控制器之后重新问），循环里
> 每帧只做 `fill_observations` 与 `compute_control()`；`available_metrics` 产出的缩减
> 绑定列表就是循环里该填的那一份。原则、判断表与前后对照见
> [runtime-design.md](runtime-design.md)。

## 输入快照、reset 与 `reset_for_run(reset_physics=False)`

- `botlab.display.parse_input_snapshot(messages)`——页面一次发来的整组控件：
  只收物理输入，每种来源至多一条，去掉请求 id；无效则抛 `DisplayCommandError`。
- `botlab.command_input.set_input_snapshot(samples)` /
  `restore_input_snapshot(previous)`——为一步安装**完整**输入快照并恢复（缺失的来源
  视为中立，快照不是补丁）。`compute_control` 内部就用它们。
- 命令斜坡的时钟是**显式的** `now_seconds`（取步的仿真时间），时间倒退报错，没有模块级
  可钉的时钟；reset 时手柄摇杆斜坡**销毁**（与浏览器 `ControlCommandInputState.reset()`
  及 `command-input.json` 第 10 步一致）。
- `botlab.command_input.release_command_node(node_id)` /
  `release_all_command_nodes()` / `reset_input_state()`——会话 `close()` 释放它注册的每个
  `obs-commands` 节点（注入命令、位姿速度状态、键/摇杆斜坡、回读），同进程多次开会话
  不泄漏输入状态；`reset_input_state()` 只清每回合斜坡状态。

## 场景事件接收端

```python
session.register_scene_event_receiver(receiver)   # receiver(event)；None 以外的非可调用报 TypeError
```

本地运行时没有仿真器侧的场景模块。注册接收端后，控制步内 `Simulation.emit_scene(event)`
的事件（深拷贝）同步交给它，同时可在步内用 `Simulation.scene_events` 读回、并随
`ControllerOutput.scene_events` 返回；接收端抛异常则该步失败。**没有接收端时两者保持硬报错**
（"needs a simulator-side scene module"）——不会静默返回空。事件只能在控制步内发出、
必须是 dict；每步开始与 reset 时清空。

## 推理观察者

```python
session.add_inference_observer(observer)
# observer(node_id, resource_id, feeds, outputs, elapsed_ns)
```

看到本会话的**每一次** ONNX 调用：已注册与之后注册的 `model-onnx` 节点、
`Model.predict`（`node_id` 为 `None`）。`elapsed_ns` 只计 `session.run` 本身（门控与
控制步抽取之后，只记成功的调用）；`feeds` / `outputs` 是精确的输入输出数组。可以注册多个，
按注册顺序全部调用；观察者抛异常则产生该调用的控制步失败。会话自己用同一个钩子维护
`ControllerOutput.calls` / `inference_ms`；开启 `BOTLAB_REPORT_IO` 的运行报告也用它。
底层 `ModelProcessor` / `PooledModelRuntime` 提供 `inference_observers` 列表与
`add_inference_observer()`，单观察者属性 `inference_observer` 仍兼容。

## 物理子步执行器限幅

```python
run.physics.set_substep_limiter(limiter)           # 或 session.set_substep_limiter(limiter)
# limiter(SubstepCommand)；None 清除；非可调用报 TypeError
```

每个物理子步写完 ctrl（含子步 PD）、`mj_step` 之前调用，就地修改 `data.ctrl`。
`SubstepCommand` 带：`model`、`data`、`qpos` / `qvel`（步首实时状态）、`command`
（本控制步的原始请求加上 PD 写入其槽位的力矩——与实际写到 ctrl 的分开保存，被限幅的槽位
在每个子步仍能看到原始请求）、`substep_pd`（本期准备好的 PD 视图，含 `ctrl_indices` /
`effort_min` / `effort_max`）、`substep`（期内序号）。限幅器抛异常则本控制步失败并写明
物理步号。转矩-转速包络这类限幅实现在包外注册即可，**不需要子类化** `MujocoPhysics`；
`session.set_substep_limiter` 对没有该钩子的物理适配器明确拒绝。

## 计划描述与计划执行内核

内置节点类型的替代执行器（典型是原生内核）不读处理器的私有属性，读 bp 公开维护的描述：

- `botlab.plan_kernel.register_plan_kernel(kernel)` /
  `registered_plan_kernel()`——进程级注入点；注册时校验 `kernel.name` 与
  `kernel.compile` 可调用。之后编译的每个计划都会描述并交给内核。
- `kernel.compile(description) -> runner`：先核对 `description.version`
  （`botlab.plan_description.PLAN_DESCRIPTION_VERSION`），返回的 runner 以
  `run(frame, execution_data)` 执行计划（与 `PlanExecutor.step` 同契约，可选
  `dispose()`）；返回 `None` 或抛 `botlab.plan_kernel.PlanKernelUnsupported(reason)`
  表示不接。
- `botlab.plan_kernel.PlanExecutor.kernel -> KernelBinding(accelerated, reason, description, kernel)`：
  接了就是内核；没接**写明原因**（未注册内核 / 内核拒绝 / 版本不支持 / 计划已销毁）。
  `PlanExecutor.description` 给出当前运行的调度（`available_metrics` 缩小后重新描述并
  重新绑定，退出时恢复）。要求内核的一方读 `executor.kernel.accelerated`，为 False 即硬失败。
- 描述结构（`botlab.plan_description`）：`PlanDescription(version, steps)`、
  `PlanStep`（节点 id / 种类、活处理器、`PlanLink` 输入连接、`operation` 或
  `unsupported` 原因、`guards`、`still_described()` / `inputs()` / `run()`）、
  `PlanGuard`（`owner` / `attribute` / `expected`，`holds()`）；13 种 operation 数据类
  （`observation` / `model` / `clock` / `scalar` / `affine` / `vector` / `clamp` / `reorder` /
  `mux` / `motion` / `history` / `pd` / `copy`，见 `OPERATION_NAMES`），参数全是公开字段。
  `compute` 被覆盖、类不是内置类、配置非静态（动态增益 PD、插值或 gather 列的动作采样等）
  的步骤 `operation is None` 且 `unsupported` 给出原因；`PlanDescription.snapshot()` 是
  可 JSON 序列化的锁定形式，本仓测试逐项锁定每个内置处理器的描述。
- 内核在依赖某步的 `operation` 前重查 `step.still_described()`，变了就对该步用
  `step.run(inputs, frame)` 回退到 Python。

外部驱动方的观测公共面在 `botlab.observations`（与内部实现同源，测试锁定）：

- `fill_observation(binding, context)` 把一条绑定推入处理器；`ObservationProcessor` 是
  被动观测处理器，`set_data()` / `set_output_data(slot, data)`（公开别名）写入输出缓冲。
  `SET_DATA` / `SET_OUTPUT_DATA` 是未包装的原始方法对象，快路径在确认处理器仍使用原始
  实现时用它保持零拷贝语义。
- `projected_gravity_from_quaternion(quat)`、`transform_vector(values, config)`、
  `observation_mapping(length, indices, defaults, scale)`（返回 `(gather, defaults, scale)`）
  是观测节点共享的纯变换，与本地运行时逐值一致。
- 查询表：`SNAPSHOT_FIELDS`（接触快照字段集合）、`RAW_QUERIES`（query id → 数据字段）、
  `ROW_QUERIES`（query id → `(实体种类, 字段, 行宽, 计数属性)`）、`JOINT_QUERIES`、
  `SENSOR_QUERIES`（读 `sensordata`）、`SCALAR_ENTITY_QUERIES` 与
  `derived_body_velocities(model, data)`（派生 body 线/角速度）。
- 相机配置：`camera_output_mode(data)`、`camera_frame_size(data)`。

## 被动机器人

`actionDimension: 0` 的机器人参与场景、被观测，但不占执行器槽位（与
`pythonDeclaredProject.ts` 一致）。自定义控制器仍须为它产出恰好一个动作——空向量；
`action_buffers()` 对这种步返回 `{"ctrl": []}`。`jointQposOffset` / `jointQvelOffset`
与 qpos/qvel 范围检查原样保留；负数、布尔、非整数的 `actionDimension` 仍被拒绝。
`MujocoPhysics.fill_bindings(bindings, ...)` 给持有自己的绑定列表的调用方填充。

## HIL 存储与网关的扩展点

HIL 的公共模块都声明了 `__all__`（`botlab.hil` 下无前导下划线的子模块即公共路径）：

- `botlab.hil.protocol`——帧格式与协议常量、校验：`VERSION`、`MAX_MODEL_BYTES`、
  `MAX_CHUNK_BYTES`、`MAX_FRAME_BYTES`、`MAX_TENSOR_ELEMENTS`、`SHA256`、
  `LEASE_RELEASE_CLOSE_CODE`、`GATEWAY_LOOPBACK_HOSTS`、`HilError`、`error_details`、
  `endpoint_address`、`gateway_endpoint`、`receive`、`send`、`tensor`、`tensors`、`ports`。
- `botlab.hil.service`——systemd 用户服务：`unit_hash`、`check_env_token`、
  `user_manager_available`、`linger_enabled`、`try_enable_linger`、`unit_body`、
  `install_service`、`uninstall_service`、`UNIT_TARGET`。
- `botlab.hil.onnx`——`require_embedded_tensors(content)`：拒绝外部张量文件、要求权重
  内嵌（不依赖 ONNX 编译器）；`botlab.hil._onnx` 仅保留兼容别名。
- `botlab.hil.artifacts`——`ProjectStore` 与常量 `PROJECT_ID`、`RESOURCE_KIND`、
  `STAGING_ID`、`UPLOAD_OPS`、`MODEL_KINDS`、`MANIFEST_KEYS`、`LEGACY_MANIFEST_KEYS`、
  `MAX_MODELS_PER_DEPLOYMENT`、`MAX_RESOURCES_PER_DEPLOYMENT`、`MAX_CONFIG_BYTES`、
  `PACKAGEABLE_SCHEME_SEP`；校验与打包 `build_digest`、`resources_of`、
  `validate_manifest`、`validate_artifact`、`build_resource_entries`、`build_project`、
  `validate_loaded_project`、`dispatch_upload(store, owner, request)`；存储原语
  `atomic_json(path, value)`、`exclusive_lock(path, *, wait)`（跨进程租约上下文管理器，
  产出是否取得锁）、`file_sha256(path)`、`regular_path(path)`（拒绝任意路径分量中的
  符号链接）、`directory_entries(folder)`（有序目录项或空列表）。
- `botlab.hil.agent`——`AgentState(..., operations={op: handler})`、`AgentServer`、
  `StreamEnded`、`serve_stream(state, stream) -> str | None`、`AgentHandler`、`main`。
  注册设备端额外操作 `handler(state, owner, request)` 在状态锁外运行；
  `raise StreamEnded(reason)` 表示操作按设计结束了连接（`serve_stream` 返回 reason，
  `botlab-agent connect` 随即重拨、不退避）；注册操作抛 `HilError` 保留租约。传给
  `serve_stream` 的流可实现 `check_lease()`：每帧分发前调用。
- `botlab.hil.gateway`——`Gateway(token, local=(device_id, serve_stream))`、
  `make_server(gateway, host, port)`、`RECV_TIMEOUT`、`AUTH_TIMEOUT`、`GATEWAY_UNIT`、
  `main`。网关自己服务一个内置设备：协调端连接交给 `serve_stream(stream)`，`make_server`
  统一回环绑定、分帧与存活限制，返回带 `serve_forever()` / `shutdown()` / `socket` 的
  服务对象。
- `botlab.hil.wsstream`——`WebSocketStream`、`gateway_url`、`connect_gateway`、
  `GATEWAY_TIMEOUT_HEADER`。
- `botlab.inference`——统一且硬件无关的推理插件契约与路由：`InferenceBackend`、
  `InferenceSession`、`BoundInference`、`PortMeta`、`ModelSource`、`ModelBinding`、
  `BACKEND_ENTRY_POINT_GROUP`（`"botlab.inference.backends"`）、
  `discover_inference_backends()`、`create_inference_backend()`、`BackendRouter`、
  内置通用多 EP `OnnxRuntimeBackend`、`OnnxRuntimeSession`、`OnnxSessionPool`、
  `configure_inference()`、`controller_inference_info()`、`shared_session_pool()`。

`ProjectStore` 的扩展契约：

- `ProjectStore.transaction()`——跨进程临界区（内核级租约，持有者崩溃也释放），同线程
  可重入；`ProjectStore` 的公开方法都在事务内运行。多个进程可以共享同一个 root：启动时
  只回收没有租约的 staging 目录，垃圾回收看得见别的进程在途的上传。
- `ProjectStore.staged_manifest(staging, owner)`——重新校验磁盘上的 manifest 并与注册时
  比对；`manifest(verify_files=True)` 对所有资源按内容校验。
- `botlab.hil.artifacts.dispatch_upload(store, owner, request)`（`UPLOAD_OPS`）——
  `projects.stage` / `blob.put` / `projects.commit` / `projects.cancel` 的统一入口。

## 配置解析与公共接口索引

- `botlab.parse_restricted_yaml(path, text)`（也由 `botlab.sdk.parse_restricted_yaml`
  导出）——解析 BotLab 的受限 YAML 1.2 子集，返回 JSON 兼容的纯 Python 数据，错误信息
  带文件名与行号。`path` 只用于报错；不执行 `read_config` 的 `_label` 剥离或
  `config/*.yaml` 路径限制，因此可解析任意项目内文件（如 preset 或运行配置）。
- 非公开（下划线）模块 `botlab._runtime.*` 是本仓内部实现，不承诺导入稳定性；外部代码
  应使用上表的公共模块。`botlab.observations`、`botlab.display`、`botlab.command_input`、
  `botlab.plan_description`、`botlab.plan_kernel` 与 `botlab.hil` 公共子模块的符号集合由
  `tests/test_public_interfaces.py` 锁定。
