# 组件速查表（AI 编码词汇表）

`controller.py` 能用的**全部**公开符号都在 `botlab` 包里，一个不多一个不少。
写代码前先查这张表：不在此表的 API 不存在，编造即报错。

## 资源构造器（模块顶层调用，声明进 manifest）

| 构造器 | 关键参数 | 说明 |
|--------|---------|------|
| `Robot(source, *, preset=None, config=None, name=None)` | `source`: MJCF 相对路径 | preset 载入关节布局/PD/初始状态 |
| `Model(source, *, provider=None, config=None, name=None)` | `provider`: auto/webgpu/webnn/wasm | ONNX 策略；同源多模型用 `name=` 区分 |
| `Sensor(robot, *, preset=None, config=None, name=None)` | — | 深度相机等传感器，挂在 robot 上 |
| `Motion(source, *, config=None, name=None)` | — | motion 参考数据 |
| `Scene(source, *, preset=None, config=None, name=None)` | — | 场景（含程序化 heightfield） |
| `project(name, *, control_hz=50, physics_hz=200, parameters=None, panels=None)` | `parameters`、`panels` 见下 | 工程声明；缺省频率 50/200 |

`project(parameters=...)` 每项：`{"label", "default", "range": [min, max], "step", "unit"}`，
`default` 必填且有限，`range` 内必须含 `default`，`step > 0`。

`project(panels={"watch": read_config("config/curves.yaml"),
"metrics": read_config("config/readouts.yaml")})` 显式接入监控和指标展示配置；文件名可改，
用途由 `watch` / `metrics` 键决定。声明在编译时校验并写入 manifest，不改变控制 plan。
`panels={}` 使用面板默认配置，省略时保留旧工程行为；不把旧固定文件隐式合并进显式声明。
原生无头运行保留展示元数据，指标数值仍由控制器或运行时产出。

`declare_observation(observation_profile(bodies=[...]))` 紧跟 `project()`，声明特权外部
观察要读世界真值（位置、线速度）的场景刚体：1–16 个不重复的非空 body 名，必须是组合场景
里的最终 MuJoCo body 名；只能调一次，没有 `feedback` 开关。声明在编译时校验并写入
manifest（`observation`）；浏览器运行时把 `world_bodies` 发布给特权观察者（其余恒为
`null`），`botlab control` 配对原样透传。body 名找不到就硬失败：浏览器在注册期报，
`botlab run --native` 在启动时报（原生只组合机器人，不合并 `Scene` MJCF）。

## 观测信号（从 robot/sensor 取，维度自动）

| 调用 | 维度 | 备注 |
|------|------|------|
| `robot.base_angular_velocity(scale=, source=)` | 3 | 自由根关节读取机体系角速度，无需再次逆旋转 |
| `robot.base_linear_velocity(scale=, source=)` | 3 | |
| `robot.projected_gravity(target=)` | 3 | `target="root"` 或 body 名 |
| `robot.base_height()` | 1 | |
| `robot.joint_position(order=, default=, scale=)` | actionDim | `default` 不自动填——减参考位姿是算法选择 |
| `robot.joint_velocity(order=, default=, scale=)` | actionDim | |
| `robot.joint(name).position()` / `robot.joint(name).velocity()` | 1 | 按 `jointNames` 中的原生顺序读取关节位置或速度 |
| `robot.last_action()` | actionDim | 上一帧 `Signal.action()` 的值 |
| `robot.imu(order=, scale=)` | — | |
| `robot.qpos(indices, default=, scale=)` / `qvel(...)` | len(indices) | 直接按 MuJoCo 索引读 |
| `robot.mujoco(query, size, target=, start=, scale=)` | size | 逃生口：`sensor.data` 等原生查询，`size` 必填 |
| `robot.commands(*names, ...)` | len(names) | 轴上下界来自参数 `range`；`ramp_rate` 为每仿真秒最大变化量（按仿真时间积分，`0` 关闭平滑） |
| `robot.height_scan(points, *, body, frame=, lift=, max_distance=, geom_groups=)` | 点数 | 每个 (x, y) 点垂直向下投射，返回世界系地形高度 |
| `robot.ray_scan(directions, *, body, offset=, max_distance, geom_groups=, exclude_tree=, sweep_steps=1)` | 射线数 | 挂载 `body` 坐标系下的单位方向；未命中 / 超量程读作 `max_distance`；见[射线扫描](#射线扫描与物理子步采样原生运行时) |
| `robot.sensor_samples(name, *, size)` | 子步数 × size | 每个物理子步一行、从旧到新；子步数 = `physics_hz / control_hz`，注册时写入节点；见[物理子步采样](#射线扫描与物理子步采样原生运行时) |
| `sensor.rgb(max_age=)` | 相机宽×高×3 | `outputMode: rgb`；归一化到 [0, 1] |
| `sensor.depth(max_age=)` | 相机宽×高 | 超龄报错，无兜底 |
| `sensor.depth_frame(max_age=)` | data + age_steps | 共享一次采样 |
| `sensor.semantic(max_age=)` | 相机宽×高 | `outputMode: semantic`，每像素类别编号（整数，不归一化） |
| `sensor.thermal(max_age=)` | 相机宽×高 | `outputMode: thermal`，每像素摄氏度（不归一化） |
| `camera.gimbal_angles(max_age=)` | 2 | preset 带 `gimbal` 的相机：该帧实际的 `[pan, tilt]`（弧度） |
| 相机 preset 字段 | — | 语义 / 热成像 / 排除 / 投影 / 云台见[相机](#相机输出模式排除投影与云台原生运行时) |
| `user_input(keys)` | len(keys) + 84 | 键码（`KeyboardEvent.code`）去重后按声明顺序取按下标志，再接 4 个手柄槽位（各 4 轴 + 17 按钮）；无设备读 0；用 `UserInput(values, keys)` 解读，见[逐帧 Python 计算节点](#逐帧-python-计算节点compute) |

### 按名称读取关节

在机器人 preset 中按模型原生顺序填写 `jointNames`。例如，两个关节的模型在
`actionDimension: 2` 时可声明 `jointNames: [left_hip, right_hip]`。

```python
position = robot.joint("left_hip").position()
velocity = robot.joint("right_hip").velocity()
```

两者都返回标量 `Signal`。这里的 `position` 与
`robot.joint_position(order="native").at(0)` 编译成相同的控制图。
`policyJointOrder` 不影响名称查找。按名称读取时，`jointNames` 必须有
`actionDimension` 个互不重复的非空字符串，名称不能有首尾空白。
表缺失、格式错误或找不到指定关节时会报错。模型调整原生顺序后请同步更新 preset 并重新编译。

## 动作采样与启动朝向

`motion.sample(time, *, channel, indices, interpolation="linear", loop=False, preview=False)`
按绝对时间（秒数或标量 `Signal`）采样。要让策略从机器人当前朝向开始跟踪，先调用一次
`motion.align_heading(*, to, root_body=0, start_time=0.0)`，再用返回的对象采样所有前瞻帧。

```python
# 在 create_controller 里使用已声明的 robot 和 motion
q = robot.imu(order=[0, 1, 2, 3])
ref = motion.align_heading(to=q)
t = clock()
q_next = ref.sample(t + 0.02, channel="body_quaternion", indices=[0])
p_next = ref.sample(t + 0.02, channel="body_position", indices=[0])
```

- `to` 是一个有效的 wxyz 四元数或对应的四维 `Signal`，`root_body` 是动作文件中的刚体索引或名称。
  两者应使用相同的机体坐标轴约定。首个控制步只绕世界 Z 轴旋转参考姿态，使 X、Y、Z 三根机体轴与目标对应轴的平方误差之和最小。
  之后即使 IMU 朝向变化，整段参考仍沿用这个旋转，保留动作里的转身、俯仰和横滚。
- 站立、侧卧、仰卧和俯卧使用同一算法。例如两者都仰卧、头朝相反方向时，参考动作会绕世界 Z 轴旋转 180°。
  如果两者机体系中的重力方向相反（例如一个仰卧、一个俯卧），最优角度不唯一。
  当单位相对四元数的 `(w, z)` 投影长度不超过 `1e-6` 时，保留参考动作的原始朝向。
- `start_time` 指参考起点（秒数或标量 `Signal`），与第一次 `sample` 的前瞻时间无关。
  多段动作拼在同一文件时，传入所选片段的起始秒数，采样时间也要加上这段偏移。
  控制器复位（含 `reset_on_change`）会重新对齐，暂停续播、时间回绕或单独改变 `start_time` 都不会。
- 世界系位置绕参考起点的根位置旋转，刚体姿态、世界系线速度和角速度同步旋转。
  关节角和关节速度保持原值。对齐不会平移根位置、修改 IMU 或改变仿真复位姿态。
- 原始 `motion` 仍用于 `load()`、`reset_to()` 和 `reset_on_change`。`preview=True` 只指定原始 Ghost 的播放时间，
  画布中的 Ghost 保留文件朝向。未调用 `align_heading` 的项目维持原有采样行为。
- 控制计划复用现有空间运算和 `sample_hold`，无需逐帧 Python 回调。保持周期为 `2**52` 个控制步，
  在 1 kHz 下超过 14 万年。运行时需支持计划中的这些算子，保持期间输入也须始终有效。

## 处理/组合节点（Signal → Signal）

| 调用 | 用途 | 关键契约 |
|------|------|---------|
| `concat(signals)` | 拼接 | 单项不加节点；`concat` 顺序即观测顺序 |
| `take(sig, indices)` / `sig[indices]` | gather | 允许短/重复索引；**单下标和切片报错** |
| `split(sig, sizes 或 {"name": size})` | 拆分 | 返回 tuple 或具名字典 |
| `constant(value, size=n)` | 常量 | 标量广播 |
| `sig.clip(low, high)` | 限幅 | 标量或等长向量 |
| `scale * sig + offset` | 仿射 | 折叠为单节点 |
| `history(src, size, stride=1, layout=, order=)` | 时间堆叠 | `layout="by-frame"`(IsaacGym) / `"by-term"`(IsaacLab) **必须显式** |
| `delay(src, total_steps, age=, fill=0.0)` | 显式总延迟 | `age` 接 `depth_frame().age_steps` 计入已发生延迟 |
| `noise(src, *, distribution=, scale=, bias=, seed)` | 加噪 | `seed` 必填 uint32；`scale` / `bias` 为数或等长数列；reset 后重播同一序列 |
| `sample_hold(src, *, every)` | 低频保持 | 第 0 步采样，此后每 `every` 个控制步放行一次，其余步保持上次采样；保持期间输入仍须有限 |
| `dropout(src, *, probability, fill, seed)` | 随机丢点 | 逐元素独立以 `probability` 替换为 `fill`；随机数与 `noise` 同一生成器，每元素每步取一个 |
| `where(cond, a, b)` | 逐帧二选一 | 两边都执行（不短路）；昂贵分支用 `mode_select` |
| `all_of / any_of / logical_not` 或 `& \| ~` | 布尔组合 | 操作数必须是布尔 Signal |
| `sig.gt/gte/lt/lte/eq/ne(other)` 或比较运算符 | 比较节点 | |
| `sig.at(i)` | 取标量 | 索引必须在维度内 |
| `resize(src, input_size=(w,h), output_size=(w,h), layout=, flip_x=, flip_y=)` | 图像缩放 | 尺寸顺序恒为 (width, height) |
| `rule_index(src, rules, default=0)` | 规则分类 | 首个匹配的整数值；rules 用比较节点构造 |
| `one_hot(src, size)` / `one_hot_index(src, threshold=, default=)` | 独热 | |
| `compute(name, *, inputs, outputs, run, reset=None)` | 逐帧 Python 计算节点（`proc-python`） | 命名输入 Signal、固定输出维度；**每个控制步只执行一次 `run`，结果由所有消费者共享**；见[逐帧 Python 计算节点](#逐帧-python-计算节点compute) |
| `motion_reference(...)` | motion 参考信号 | 见 Robot/Controller API 文档 |

## 控制流（每帧分支的唯一合法形态）

| 调用 | 用途 | 备注 |
|------|------|------|
| `state_machine(command, initial=, transitions=[])` | 状态机 | 返回 `.state` 和 `.steps` 两个 Signal |
| `mode_select(mode, hold, choices={}, passive=0)` | 按模式选信号 | 全部分支同宽；元组键=状态共用；`passive=-1` 输出全零 |
| `mode_switch(command, initial=, transitions=[])` | 简单模式切换 | 无步数/条件触发时的简化形态 |
| `phase_clock(steps, period_steps=)` | 周期 cos/sin 相位 | 配合周期性技能 |

transition 行字段：`from`（默认 any）/ `command`（指令脉冲，优先级最高）/ `after_steps` /
`when`（布尔 Signal）/ `to`（必填）/ `reset_steps`（默认 True）。同行多条件**同时满足**才触发；
同级按声明顺序取首个匹配。

## 策略调用与输出

| 调用 | 用途 | 关键契约 |
|------|------|---------|
| `model(*inputs, input_name=, output_name=, constants=, control_decimation=, call_id=)` | 单模型推理 | 输出宽度来自 ONNX session；同模型多调用共享 session |
| `policy_bank(mode, inputs= 或 sources=, policies=[], control_decimation=, call_id=, enabled=)` | 多策略调度 | 每 mode 唯一；`sources`+`fields` 是高层写法；`enabled=` 接一维 Signal：值 > 0 才推理，否则输出全零并把降频计数归零（上游特征照常计算） |
| `sig.action(*, modify=None)` | 标记动作 | **全计划有且仅有一个**；`modify` 见限制章节 |
| `PolicyController(robot, *, target= 或 control=, kp=, kd=, tau_ff=, effort_limit=)` | 输出段 | 二选一；`target`=平台 PD，`control`=直通 actuator |
| `PositionController(robot, kp=, kd=, effort_limit=, target=)` | 定值保持 | 无策略的静止/调试工程 |
| `robot.velocity_pd(target)` / `robot.effort_control(effort)` | 速度/力矩输出 | 产 native effort 信号，传 `control=` |

### 位置 PD 的前馈力矩

`PolicyController(robot, target=target, tau_ff=torques)` 允许项目给每个关节提供带正负号的前馈力矩。
`tau_ff` 可传标量（所有关节共用）、与 `target` 同顺序的向量，或每个控制步输出等宽向量的
`Signal`。每个物理子步都用当前的 `q`、`dq` 重新计算 PD，与本控制步的前馈相加后统一限幅。

```python
# 两个关节，前馈力矩单位与 effort_limit 相同
controller = PolicyController(robot, target=action, tau_ff=[-0.4, 0.2])
# 每个控制步从策略或计算节点读取前馈向量
controller = PolicyController(robot, target=action, tau_ff=torque_signal)
```

`tau = clip(kp * (target - q) - kd * dq + tau_ff, -effort_limit, effort_limit)`

省略 `tau_ff` 时前馈为零，控制图与原来一致。显式设置时控制图使用
`pdType="position-feedforward"`，需要支持该类型的运行时，旧版会拒绝加载。
`control=` 直接写执行器，不能同时传 `tau_ff`。

## 机器人标定（preset 读取，项目只引用）

`robot.policy_order` / `motor_order` / `action_scale` / `default_angles` / `kp` / `kd` /
`effort_limit`。preset 缺字段直接报错指名字段，无静默兜底。

> 程序侧的公共面（`ControllerInput` / `ControllerOutput`、`compute_control`、观察者、
> 内核注入点、子步限幅等）见 [embedding.md](embedding.md)。

## 其余工具（纯 Python，构图期用）

`require_vector`、`clip`、`reorder`、`affine`、`quaternion_yaw`、`inverse_rotate`、
`projected_gravity`（四元数版）、`waypoint_tracking`、`policy_inputs`（policy_bank 低层
拆分）、`Frame`、`HistoryBuffer`、`Controller`（自定义基类）、`Simulation`、`UserInput`
（解读 `user_input()` 向量）。

自定义 `Controller.step()` 专用的运行时读取（只在运行期有效）：

| 调用 | 用途 | 关键契约 |
|------|------|---------|
| `robot.observe()` | 当前控制步的观测字典 | `step` 内读到的是本步开始前冻结的快照；`step` 外实时读取当前状态 |
| `robot.bind_observations(**named_signals)` | 给观测字典加字段 | 在 `create_controller` 里绑定**直接的** `robot.mujoco()` / `body_position()` 等查询 Signal；名称不得覆盖 `qpos` 等基础字段，同一机器人内唯一；绑定值与基础字段同帧采样 |
| `robot.read(query, *, target=, start=, length=)` | 读任意 MuJoCo 查询 | 查询名同 `robot.mujoco()`，返回 `list[float]`；读的是调用时刻的值，不是冻结快照 |
| `sim.emit_scene(event)` / `sim.scene_events` | 控制图与场景模块之间的事件 | `emit_scene` 发可 JSON 化的字典；`scene_events` 在场景回调里读本步事件。依赖仿真器侧的场景模块（浏览器编辑器），本地 `botlab run` 没有场景模块时明确报错 |

## 逐帧 Python 计算节点（compute）

逐帧 Python 扩展点只有两种：`Signal.action(modify=fn)`（一个计划只能有一个，挂在动作
通路上）和 `compute()`（计划节点 `proc-python`，可以有多个）。标准 RL 链已有 TS 原语的
环节（history、encoder、actor、mapping、PD）不得改用 `compute` 重写——控制循环的这部分
留在引擎热路径里，不逐帧回 Python。

```python
from botlab import UserInput, compute, user_input

def player_input():
    keys = ["Space"]

    def decide(values, frame):
        controls = UserInput(values["controls"], keys)
        shoot = controls.key_pressed("Space") or controls.gamepad_pressed(0, gamepad=0)
        return {"shoot": [float(shoot)]}

    intent = compute("intent", inputs={"controls": user_input(keys)},
                     outputs={"shoot": 1}, run=decide)
    return intent["shoot"]
```

- `inputs` 是具名 Signal，`outputs` 声明各输出的正整数维度；`run(values, frame)` 每步
  收到输入向量的**拷贝**（普通 `list`），返回 `{输出名: 向量}`，名称、维度、有限性必须
  完全匹配。`run` 可同步可异步（`async def`）；同一控制步里无论多少分支读它的输出，
  只执行一次，所有消费者拿到同一份结果。
- 节点名在项目内唯一。各自持有历史的分支用各自的节点名和状态，并通过同步、无参的
  `reset()` 复位（每个 episode 开始时调用一次；期间没运行过的节点不重复复位）。
- 这是逐帧项目 Python：网页仿真在浏览器执行计算节点，发布包因此**不带**编译计划——
  `botlab build` 照常产出项目包供编辑器导入运行，`--site` 明确拒绝。
- 含 `compute` 的工程在 `botlab run --native/--headless` 下由原生运行时执行：`run` 在
  会话的事件循环上完成，异步 `run` 的写法与浏览器一致。

跨机器人读观测：直接用目标机器人的句柄（`other.body_position("pelvis")`）。这样的观测
节点在计划里带 `robot` 字段指明被读的机器人，运行时在该机器人的命名空间与 qpos/qvel
偏移里采样；`last_action()` 只能读当前输出分支所属机器人自己的上一拍动作。

---

完整语义和示例见 BotLab 仓库 `docs/api/` 与 `docs/examples/`：
[controller.md](https://github.com/OpenLegged/BotLab) 是 Signal/状态机/policy_bank 的
权威契约，[multi-policy.md](https://github.com/OpenLegged/BotLab) 是多策略完整教程。

## 射线扫描与物理子步采样（原生运行时）

`obs-ray-scan`、`obs-sensor-samples`、`proc-sample-hold`、`proc-signal-dropout` 四个节点类型
都在 `SUPPORTED_NODE_TYPES` 白名单（`botlab build` / `validate` 接受）和原生处理器注册表里；
原生 runner（`botlab run --native`、`--headless`、`open_headless()`）与多机器人控制器组都能
跑含这些节点的计划。数值语义对照浏览器端的 `rayScanObservation.ts`、
`mujocoWorkerRayScan.ts`、`sensorSamplesObservation.ts`、`mujocoWorkerSensorSamples.ts`、
`SampleHoldProcessor.ts`、`SignalDropoutProcessor.ts`；处理器逐位回放 `processors.json` 的
golden 用例。

### 射线扫描（`obs-ray-scan`）

- 每条射线从 `offset`（挂载 `body` 的 body 坐标系）出发，沿 body 坐标系的单位方向投射，
  两者都由 body 的旋转矩阵转到世界系。方向的范数偏离 1 超过 `1e-6` 即在注册时报错，不替你
  归一化；一个扫描至多 4096 条射线。
- 挂载 `body` **自身**的 geom 被跳过；`exclude_tree="<body 名>"` 再把该 body 及其全部后代
  的 geom 排除。排除只在投射的那一瞬间生效：临时去掉这些 geom 的材质引用并把自身 alpha
  置 0，投完两样都恢复，材质本身不动，物理与快照看不到。（带材质的 geom 对射线是否可见只看
  材质的 alpha，所以只改它自身的 alpha 藏不住它——`exclude_tree` 对带材质的连杆同样有效。）；
  `geom_groups` 是 6 位组过滤，每一位只能是 0 或 1。
- 未命中、或命中距离超过 `max_distance`，都读作 `max_distance`；射线起点落在 geom 内部时
  读到的是到出射面的距离。
- `body` / `exclude_tree` 用**名字**在注册时解析（纯数字也按名字查）：先在所属机器人的
  命名空间里找（组合场景里第二个起的机器人带 `r1_` 等前缀），再按场景全局名找。找不到、
  或解析到 world body，注册失败。
- 时机与 `height_scan` 同一条路：每个控制步的物理子步跑完后投射，下一步的策略读到；仿真
  reset（含 `reset_to()`）之后的第一个控制步读到的是 reset 状态下的完整一圈。挂载位姿取自
  MuJoCo 的 `xpos` / `xmat`，它们在 `mj_step` 之后不重算，所以比 `qpos` 和时钟落后一个
  物理步——浏览器 worker 读的是同一组字段，两端一致。
- `sweep_steps=N` 把一圈分摊到 N 个控制步：首次（reset 之后、扫描定义变化之后）投全部
  射线，之后每次只投 `directions` 顺序里的第 `t mod N` 段（连续、尽量等长：第 k 段是
  下标 `ceil(k·射线数/N)` 到 `ceil((k+1)·射线数/N)−1`），其余射线保持上次读数。
  `botlab run --native` 暂停后继续运行时的第一次采样也是完整一圈。

### 物理子步采样（`obs-sensor-samples`）

- 宽度 = 子步数 × `size`，子步数 = `physics_hz / control_hz`。SDK 只写传感器名和行宽；
  运行时在**注册**时把 `substeps` 和 `dim` 写进节点，离线打包（`botlab build`）也一样写入，
  所以发布包里的计划与编辑器存的相同。节点里已有另一个 `substeps` 就报错——为另一个频率
  编译的计划不会被改写去凑数。
- `name` 的解析与 `sensor.data` 相同：先在所属机器人的命名空间里找，再按全局名；纯数字是
  sensor 下标。`size` 必须等于该传感器在 MJCF 里的维度，不截断、不补零。
- 每行对应哪个时刻：MuJoCo 在积分**之前**填 `sensordata`，所以一个物理步结束后读到的是该步
  **起点**的读数。控制步末尾拿到的是 `(T − 子步数·dt, …, T − dt]` 上逐物理步的读数，最后
  一行与同一控制步里 `sensor_data` 读到的相同。
- 首个控制步（以及 reset 之后的第一个控制步）之前没有物理步：每一行都是当前状态的读数，
  不填零、不沿用上一段。暂停后恢复运行时保留暂停前最后几个物理步的行。
- 一个控制步实际走的物理子步数与声明的 `substeps` 不同时，向量宽度与 `dim` 不符，在读的
  地方报错（`Sensor samples "…" returned … samples, expected …`）。

### 与浏览器一致、但容易踩的点

- `height_scan` / `ray_scan` / `sensor_samples` 的向量**原样**进入节点：`scale=` 和下标映射对
  这三类节点不生效（浏览器控制器同样把向量直接 `setData`，两端一致）。要缩放就在表达式里
  写，例如 `2.0 * robot.ray_scan(...)`。
- `sample_hold` / `dropout` 的配置不做字符串或布尔转换：`every="3"`、`probability="0.2"`、
  `seed=True` 都是编译错误。
- `botlab build` / `validate` 只校验计划和打包、不加载模型：射线挂载的 body、采样的传感器
  是否存在，要到注册计划的运行时（浏览器或原生 runner）才检查。

### 各 MuJoCo 版本上的投射方式

射线的**结果**在所有支持的 MuJoCo（3.2 起）上都一样：每条射线到首个命中 geom 的距离，
也就是浏览器端（MuJoCo 4.0.1）`mj_multiRay` 所复现的 `mj_ray` 的结果。怎样投出这些射线则
取决于安装的版本，由原生 runner 自己在**第一次投射时实测一次**确定，之后不再变化：

| 安装的 MuJoCo | 投射方式 | 原因（实测） |
|---------------|----------|--------------|
| 4.0 及以上 | 每次投射一次 `mj_multiRay`，量程作 cutoff | 与浏览器 worker 的调用相同 |
| 3.5 – 3.17 | 每次投射一次 `mj_multiRay`，但不传 cutoff，由扫描自己截断到量程 | 这些版本的 `mj_multiRay` 在 cutoff 小于“射线原点到平面中心的距离”时会把平面丢掉（离原点远的地板读成量程）；不剪枝时与 `mj_ray` 逐位一致 |
| 3.2 – 3.4 | 每条射线一次 `mj_ray` | 这些版本的 `mj_multiRay` 还会漏掉贴着盒子棱边进入的掠射命中，不剪枝也不一致 |

- 判定方法是在一个很小的参考场景上（远处一块平面、一盒、一球，170 条射线）把
  `mj_multiRay` 的两种调用与 `mj_ray` 逐一比较，取其中最快且精确的一种；首次投射的开销
  约 2 ms。调用哪种参数形式则按绑定的签名在导入时确定（3.2–3.4 的 `mj_multiRay` 是 11 个
  参数，3.5 起多一个 `normal`）。当前用的是哪一档：
  `botlab._runtime._observations.ray_scan_cast_strategy()`，返回 `"batched"`、
  `"batched-unpruned"` 或 `"per-ray"`。
- 速度：`"batched"` 与浏览器相同；`"batched-unpruned"` 少了按包围球的预剪枝，大场景里略慢；
  `"per-ray"` 是 Python 循环，2880 条射线一次投射约 4 ms（`sweep_steps` 会把它分摊）。
  测距值不受影响。
- 不在表里的版本按同样的实测归类，不按版本号猜。没有 `mj_multiRay` 的版本在第一次投射时
  明确报错 `[mujocoWorker] ray scan needs mj_multiRay, which this MuJoCo build does not provide`。

### 原生运行时的限制

- runtime-io 的 `scan/<name>`、sensor-samples 导出话题属于浏览器 runtime-io 端点，原生
  runner 没有该端点，不适用。
- 原生在 `reset_to()`（动作帧复位）之后物理时钟从 0 重新开始（既有行为），所以复位后
  `ray_scan_segment_times()` 读到的是从 0 起的时刻；计划读到的测距值不受影响。
- headless 下的只读访问器：`run.physics.ray_scan(key)`、`run.physics.sensor_samples(key)`、
  `run.physics.ray_scan_segment_times(key)`。`key` 是节点 id，控制器组里是
  `controller-<n>:<节点 id>`（与浏览器给组内节点加的命名空间相同）。`HeadlessRun.step()`
  只驱动单控制器计划，控制器组用 `run.session.run(steps)`。

## 相机：输出模式、排除、投影与云台（原生运行时）

相机的 preset 字段、数值语义和报错条件与浏览器同一份（错误前缀 `[CameraObservation]`、
`[CameraGimbal]`、`[CameraWideProjection]`）。原生 runner 用 MuJoCo 离屏渲染出图，需要 EGL
（`MUJOCO_GL=egl`）；离屏缓冲**不做多重采样**，和浏览器的相机渲染目标一样按像素中心读回——
深度不会带子采样偏移，分割编号也不会在物体边缘混色。

### 输出模式与信号

| `outputMode` | 通道（输出槽顺序） | 信号 | 数据 |
|------|------|------|------|
| `rgb` | `rgb` | `sensor.rgb()` | `宽×高×3`，归一化到 [0, 1] |
| `depth` | `depth` | `sensor.depth()`、`sensor.depth_frame()` | `宽×高`，`clamp01(米 / depthScale)` → 高斯模糊 → 噪声 / 丢点 |
| `rgbd` | `rgb`、`depth` | 同一个相机节点的两个输出 | rgb 在前 |
| `semantic` | `semantic` | `sensor.semantic()` | `宽×高`，每像素是类别编号（整数，0 = 未标注 / 背景） |
| `thermal` | `thermal` | `sensor.thermal()` | `宽×高`，每像素是摄氏度 |

语义和热成像**不归一化、不加噪声**；要噪声在项目里接 `noise()`，要 one-hot 在项目里写。
帧龄、`max_age` 与深度通道同一套语义（原生同步渲染，帧龄恒为 0）。自定义控制器对单通道相机
直接 `sensor.observe()`，不传 `channel`；向没有该通道的相机要通道直接报错。

preset 字段按 `outputMode` 各管各的，写串了（给 `rgb` / `depth` / `rgbd` 相机写下面任一字段）
就报错：

| 字段 | 适用 | 含义 |
|------|------|------|
| `semanticClasses` | `semantic`，必填 | `[{id, name, geoms?, bodies?, bodyTrees?}]`；`id` 是 1–255 的整数，`id` 与 `name` 各自不能重复 |
| `thermalBackground` | `thermal`，必填 | 没打到物体时的摄氏度 |
| `thermalAmbient` | `thermal`，必填 | 没被 `thermalSources` 列出的物体的摄氏度 |
| `thermalSources` | `thermal`，必填 | `[{temperature, geoms?, bodies?, bodyTrees?}]`，可以是空列表 |
| `thermalDisplay` | `thermal`，可选 | `{min, max}`：浏览器预览伪彩的温度范围；原生没有预览，**只校验不使用** |

`geoms` / `bodies` / `bodyTrees` 填模型里的名字，每项至少给一个非空列表：`geoms` 选 geom，
`bodies` 选该 body 上的 geom，`bodyTrees` 选该 body 及其全部后代上的 geom。名字不存在、
同一个 geom 被两项选中都报错，SDK 不替你挑；没有名字的 geom 只能通过它的 `body` 选中。

```yaml
# config/semantic-camera.preset.yaml
kind: sensor
outputMode: semantic
targetKind: body
target: pelvis
width: 64
height: 64
semanticClasses:
  - {id: 1, name: robot, bodyTrees: [pelvis]}
  - {id: 2, name: ball, geoms: [ball]}
  - {id: 3, name: terrain, geoms: [floor]}
```

### 排除：`excludeGeoms` / `excludeBodies` / `excludeBodyTrees`

对所有 `outputMode` 生效：被排除的 geom 不参与这次渲染，像素看到的是它后面的东西。相机装在
机器人身上又不想拍到自己的腿，写 `excludeBodyTrees: [pelvis]`（该 body 及其全部后代）。
`excludeBodies` 只隐藏点名的 body，不带走它的后代。名字不存在直接报错。原生在渲染这一帧时
临时把这些 geom 的 alpha 置零（MuJoCo 不画全透明 geom），场景建好立即写回模型，渲染中途
出错也不会留下痕迹。MuJoCo 查看器的辅助物（肌腱线、site / 测距标记）从不进入相机观测——
浏览器场景同样不画它们。

### 投影：内参、畸变、鱼眼与全景

| 字段 | 适用 | 含义 |
|------|------|------|
| `projection` | 可选 | `pinhole`（缺省）、`fisheye` 或 `equirectangular` |
| `fx`、`fy`、`cx`、`cy` | `pinhole` | 像素内参，四个一起给；主点 `(cx, cy)` 从图像左上角量起 |
| `distortion` | `pinhole` | Brown-Conrady 畸变 `{k1, k2, k3, p1, p2}`（径向 + 切向） |
| `fisheyeFov` | `fisheye`，必填 | 鱼眼圆的完整视场（度），`0 < fov ≤ 360`；圆的直径对应图像宽度 |
| `fisheyeDistortion` | `fisheye` | Kannala-Brandt `{k1, k2, k3, k4}`，θd = θ·(1 + k1θ² + k2θ⁴ + k3θ⁶ + k4θ⁸)；须在视场内单调，否则报错 |
| `projectionFaceSize` | 重采样时必填 | 重采样源面的边长（像素）：鱼眼 / 全景是每个 90° 立方体面的边长，带畸变的针孔是覆盖整个视锥的那一张源面 |

三条渲染路径：

1. **只写 `fov` 的针孔**（现有相机）：透视相机直接出图，数值不变。
2. **无畸变的内参针孔**：`fx/fy/cx/cy` 换成离轴视锥，仍是一次渲染；给了内参就不许再给
   `fov`、`horizontalFov` 或裁剪字段。
3. **其余**（鱼眼、全景、带 `distortion` 的针孔）：先把场景画成源面（若干 90° 立方体面，或一张
   覆盖整个视锥的面），再按每个像素的射线方向重采样：深度和编号取最近邻，颜色线性插值。此时
   必须给 `projectionFaceSize`；`depth` / `rgbd` 相机必须 `depthReadbackFormat: linear-float32`；
   不许裁剪（`fullWidth` / `fullHeight` / `cropX` / `cropY`），不许 `horizontalFov`；鱼眼和全景
   也不许 `fov`。深度：鱼眼 / 全景是**沿射线的距离**，针孔（含畸变）是 **z 深度**。

鱼眼圆外的像素：rgb 为 0，depth 为 `far`，编号通道为 0（`semantic` 是 0，`thermal` 是
`thermalBackground`）。字段与模型不匹配（如 `pinhole` 写了 `fisheyeFov`、`fisheye` 少了
`fisheyeFov`）一律报错。

```yaml
# config/fisheye-camera.preset.yaml —— 210° 鱼眼
kind: sensor
outputMode: rgbd
targetKind: body
target: head
width: 128
height: 128
projection: fisheye
fisheyeFov: 210
fisheyeDistortion: {k1: -0.04, k2: 0.01, k3: 0.002, k4: 0.0}
projectionFaceSize: 128
depthReadbackFormat: linear-float32
depthScale: 10
```

### 云台

preset 里写 `gimbal`，相机就装在云台上。角度用度，角速度用度/秒：

```yaml
gimbal:
  pan:  {parameter: camera_pan,  range: [-170, 170], maxRate: 120}
  tilt: {parameter: camera_tilt, range: [-30, 60],   maxRate: 90}
  stabilize: true
```

- `pan`、`tilt` 至少给一个，各读一个 `project(parameters=...)` 里的同名参数作为**目标角**。
  参数不存在，在控制器注册时报错（`botlab build` 同样会报）。
- **pan 为正是向左转**（绕基座的上轴），**tilt 为正是向上看**（绕相机自己的右轴）；tilt 轴随 pan 一起转。
- 云台按**仿真时间**以不超过 `maxRate` 的角速度逼近目标，实际角限制在 `range` 内；reset 回零位
  （零位不在 `range` 内时取最近的端点）。同一控制步里多次渲染，角度一致。
- 每次仿真 reset 都把相机放回起点（与浏览器 reset 时重置所有相机渲染器一致）：云台回零位、深度
  噪声流从第 0 帧重新起算。`run.reset()`、控制器里的 `sim.reset_to()` / `request_reset()`、以及
  带动作钩子的计划复位都算，自定义控制器和控制器组同样生效。
- 目标角取**本控制步**的参数值，与控制器读到的是同一份；`run.set_parameter()` 改了参数，下一步
  开始转动。
- `cameraOffset` 是云台基座上的安装偏移，**不随 pan / tilt 转**。`stabilize: true` 时基座只保留
  世界系的偏航角（等价 `rayAlignment: yaw`），机体的滚转与俯仰传不到相机。
- 其余字段（`raycastGeomGroups`、`exclude*`、投影、读回管线等）照常生效。

```python
angles = camera.gimbal_angles(max_age=2)   # 2 维信号 [pan, tilt]，弧度
pan = take(camera.gimbal_angles(), [0])    # 只要一个轴就取下标
```

`sensor.gimbal_angles()` 是该相机节点的一个输出槽，排在图像通道之后（和 `depth_frame().age_steps`
一个先例）。值是**与所给图像同一帧**的实际角。相机 preset 没有 `gimbal` 却要这个信号，注册计划时
报错。

### 原生与浏览器的差异、原生限制

- 深度来自 MuJoCo 的浮点深度缓冲，没有浏览器 `packed-rgba8` 的 24 位读回量化；
  `depthReadbackFormat` 对原生出图没有区别，但重采样相机仍然按浏览器的要求校验它。
- 编号只来自 geom：浏览器里「挂在 body 上、本身不是 geom 的视觉网格」（OBJ 视觉模型）有独立的
  编号段，原生没有这类对象，`bodies` / `bodyTrees` 选中的就是这些 body 上的 geom。
- 颜色是 MuJoCo 自己的光照模型，与浏览器的着色数值不同（几何位置一致）。浏览器项目环境里的
  `rgbNoiseAmplitude`（演示环境的随机 RGB 噪声）原生不实现。
- `thermalDisplay`、runtime-io 相机描述符里的 `projection` / `intrinsics`、以及「相机射线」调试层
  （浏览器预览功能）原生没有对应物，不适用。
- 读回节流字段（`readbackMode` / `*ReadbackMs` / `readbackPipelineDepth`）照旧校验但不起作用：
  原生同步渲染。
- 渲染尺寸受 MuJoCo 离屏缓冲限制（默认 640×480）：相机 `fullWidth` / `fullHeight` 或
  `projectionFaceSize` 超过时明确报错（`[CameraObservation] Image width … > framebuffer width …`），
  可在模型 XML 的 `<visual><global offwidth= offheight=>` 里调大。

## Named option parameters

`project(parameters={"mode": {"label": "Mode", "default": 0,
"options": [{"label": "Stand", "value": 0}, {"label": "Walk", "value": 2}]}})`
creates a dropdown in compatible browser runtimes. Option values are unique safe
integers, labels are non-empty, and the default must belong to the list. Do not
combine `options` with `range`, `step`, or `unit`. Existing range parameters
remain sliders. Native `run.set_parameter()` rejects non-member values.

The control code still decides how a selection changes behavior. A
`Signal.action(modify=...)` hook may call `sim.reset_to()` when the selection
changes. In the native single-plan runner this reset is applied between plan
execution and physics: the transitional action is discarded, history and last
action are cleared, and the next action is recomputed at the reset frame. A
controller that requests reset again on that first frame is rejected to prevent
an endless reset loop. Native custom-controller/group reset behavior is unchanged.

For exportable motion switching, prefer the compiled declaration:
`PolicyController(robot, control=control, reset_on_change={"parameter": "mode",
"motions": {0: stand_motion, 2: walk_motion}})`. Every option value must map to a
Motion. The single-controller rule resets to frame zero with root body channel
zero and native joint ordering; it supports editor, standalone browser and native
execution without Python callbacks. It cannot be combined with `action(modify=...)`.

### Independent camera field of view

A `Sensor` preset/config accepts optional `horizontalFov` in degrees (finite,
strictly between 0 and 180). `fov` remains the vertical FoV of the full sensor.
Omitted/null `horizontalFov` preserves the aspect-derived horizontal view.
For example, `fov: 58`, `horizontalFov: 87`, `fullWidth: 48`, `fullHeight: 27`
calibrates the two axes independently, before applying `cropX`/`cropY` and
`width`/`height`. Use a matching browser runtime for editor and published sites.


## 有限时长演示与重播

`PolicyController(..., end_after_steps=500)` 在提交第 500 个控制步（含物理子步）后结束。
也可以写 `end_after_steps={"parameter": "motion_id", "steps": {0: 417, 1: 523}}`，
映射必须覆盖该选项参数的所有值。步数是正安全整数；秒数由项目显式乘控制频率并向上取整。
每次复位后的第一控制步读取所选步数，暂停和续播不重置预算。配合已有
`reset_on_change={"parameter": "motion_id", "motions": ...}`，动作切换会复位并开始新一轮。

`open_headless()` 返回值的 `completed` 表示已达到声明的结束条件；`steps(count)`
到点提前返回，结束后 `step()` 报错，调用 `reset()` 才能重播。原生 `run()` 自动返回。
编辑器和静态演示显示“已结束”，点击播放自动复位后重播。未声明时继续原有连续运行行为。
此阶段只支持单个无 Python action modifier 的 `PolicyController`；不推断任务成功、失败或跌倒。
发布包含该字段的工程时，BotLab 浏览器运行时与 Python SDK 必须一起更新到支持该字段的版本。
