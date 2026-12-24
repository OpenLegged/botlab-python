# 项目搭建指南（botlab-python / CLI 视角）

一个 BotLab 项目 = 两个固定入口 + `config/` 声明文件 + `assets/` 资产。浏览器编辑器与
本 CLI 消费同一份契约；本页讲本地从零搭一个可 `botlab run` 的项目。API 语义详见
BotLab 仓库的 `docs/api/`；组件速查见
[component-reference.md](./component-reference.md)。

## 标准骨架

```text
my-robot-project/
├── main.py                    # 固定四行入口，不改动
├── controller.py              # 声明段 + create_controller（observation/policy/output 三段）
├── config/                    # 声明数据（受限 YAML 子集），read_config("config/<name>.yaml") 引用
│   ├── runtime.yaml           # name、control_hz、physics_hz
│   ├── parameters.yaml        # 可调参数：label / default / range / step / unit
│   ├── keyboard.yaml          # 键盘绑定；gamepad.yaml 可选
│   ├── watch.yaml             # Watch 面板曲线
│   ├── metrics.yaml           # Metrics 面板读数
│   ├── control.yaml           # 外部控制面 control_profile（接 botlab control 才需要）
│   ├── observation.yaml       # 场景刚体观测名单 observation_profile（bodies: [...]）
│   └── <设备名>.preset.yaml   # 按资源标定：robot、depth-camera、scene……
├── assets/
│   ├── robot/<机器人名>/*.xml + meshes/   # MJCF 与网格
│   ├── models/*.onnx                       # 策略网络
│   └── scenes/*.xml                        # 场景
└── <辅助模块>.py              # 复杂策略拆分；controller.py 显式 import
```

规则：

- preset 住 `config/`（`config/<name>.preset.yaml`）；根级 `*.preset.yaml` 是旧工程
  形态，读取兼容但不新建。
- 长向量（关节顺序、PD、初始姿态、相机外参）只进 preset，用通用 camelCase 字段名
  （`policyJointOrder`、`motorJointOrder`、`actionScale`、`defaultJointPositions`、
  `kp`、`kd`、`limits`、`initialQpos`），不复制进 Python。
- 取决于策略训练方式的量必须显式声明：`history(..., layout=)` 恒显式（`"by-frame"` =
  IsaacGym、`"by-term"` = IsaacLab），观测顺序即列表顺序，减参考位姿是算法选择。
- 资源构造器用**字面量**路径；循环或 f-string 会把资源从工作区树里藏掉。
- 算法拓扑不进 preset：observation 顺序、history、归一化写在项目代码里。

### 目录规则

| 位置 | 规则 |
| --- | --- |
| 根级 | 只放 `main.py`、`controller.py` 与辅助 `*.py` 模块（显式 import，顶层段不得叫 `botlab`）；说明文档可放根级 |
| `config/` | 只接受一级 `config/<name>.yaml` 与 `config/<name>.preset.yaml`——无子目录、无点文件 |
| `assets/robot/` | **每台机器人一个以机器人名命名的文件夹**（含 `meshes/`）：相对引用按 XML 所在目录解析，命名文件夹隔离各机器人的 mesh 集；按类型分目录（`xml/`、`meshes/` 混放）是旧形态 |
| `assets/models/` | 单文件 ONNX 平铺；一组模型带附属文件时按模型组一个文件夹 |
| 其他资产 | 场景 XML 连同贴图放同目录；`motions/`、`meshes/`、`data/` 沿用惯例目录 |
| `import_tools/` | 仅动作导入类项目放 `file_rules.json` 等处理器声明 |
| `botlab.identity.json` | 工程身份（`{"id": "<uuid>"}`）：`botlab run` / `botlab build` 首次运行时在工程根写一次，随项目包走，与编辑器保存的工程同形；别删、别手改（`botlab validate` 与 `--headless` 不写） |
| 不要建 | `manifest.json`（平台模板专属，工程根出现即跳过）、根级 `*.preset.yaml`、`botlab.yaml`（旧形态） |

`assets/` 之外只放文本文件：二进制或未知类型的文件放在外面，`botlab run` / `build` /
`validate` 与编辑器打开文件夹一样直接拒绝，不静默丢掉。目录 `.git`、`.hg`、`.svn`、
`.botlab`、`__MACOSX`、`__pycache__`、`node_modules`、`tmp`、`.venv` 在任意层级都跳过
（与编辑器一致）；`.github/` 这类其他点目录是工程文本，照常进包。

板端部署生成的 `.omo/robot.json` 不参与工程源码摘要计算。这个精确路径留给部署工具，其他同名文件仍按工程文件处理。

### 机器人预设中的关节限制

安装 `botlab-python[runtime]` 后，可以从机器人 MJCF 生成预设。以下命令把 YAML
输出到终端。加 `--out config/robot.preset.yaml` 可新建文件，已有文件不会被覆盖。

```sh
botlab preset assets/robot/robot.xml
```

使用 `autoActuators: true` 的模型加 `--auto-actuators`。生成和运行都读取 MuJoCo
编译后的模型，包含 `include`、默认类、单位转换和有效的执行器限制。机器人应该使用连续排列的
受控铰链或滑动关节，每个关节对应一个执行器。无执行器的被动对象显式写 `actionDimension: 0`。
生成工具不推测策略的增益、动作缩放、策略顺序或默认关节角。

下面是双关节预设示例，数值仅供仿真测试。速度、增益范围、变化率和转速曲线都可以省略。

```yaml
kind: robot
actionDimension: 2
jointNames: [shoulder, elbow]
jointQposOffset: 0
jointQvelOffset: 0
limitPdTargetToJointRange: false
kp: [10, 20]
kd: [0.5, 0.8]
limits:
  position: [-2, 2]
  velocity: [-5, 5]
  effort:
    shoulder: [-5, 6]
    elbow: [-7, 7]
  gains:
    kp: [0, 25]
    kd: [0, 1]
  slew: 2
  torqueSpeed:
    shoulder: {max_effort: 5, rated_speed: 2, no_load_speed: 5}
    elbow: {max_effort: 7, rated_speed: 2, no_load_speed: 6}
```

`jointNames` 按模型原生状态顺序列出。运行时主动控制的机器人需要能确定
`actionDimension`、`jointNames`、`jointQposOffset`、`jointQvelOffset`、`limits.position`
和 `limits.effort`。缺失时会尝试从模型补齐并给出警告，不会改写文件。执行器顺序不同时
也会推导 `actuatorJointOrder`。关节映射冲突、无可靠的力矩范围、无效数值或不完整的按名称映射
都会报错。若预设与模型的可比较范围不同，程序警告并采用预设值，MuJoCo 自身的物理约束仍然有效。
旧仿真若已显式声明维度和两个偏移，无法从模型取得可靠力矩范围时会保留原行为并警告。
真机输出前仍须确定完整的位置和力矩范围。

`initialQpos` 和 `initialQvel` 只设定仿真初态。使用 `robot.default_angles` 或
`robot.default_joint_positions()` 时再提供 `defaultJointPositions`。未设置该值时，
首次读取会警告并尝试截取 `initialQpos` 的关节段。两者都缺失时，读取默认角会报错。

| 字段 | 写法与执行规则 |
| --- | --- |
| `position` | 目标角范围，单位 rad。填写全体共用的 `[min, max]` 或逐关节范围。连续轮关节可写 `{wheel: null}`。开启 `limitPdTargetToJointRange` 后检查位置 PD 参考角。 |
| `velocity` | 目标角速度范围，单位 rad/s。检查 `robot.velocity_pd` 的输入目标。位置 PD 的目标速度为 0。 |
| `effort` | 力矩范围，单位 N·m。直接力矩和控制器声明的 PD 力矩上下界必须在范围内。SDK 通过 `robot.effort_limit` 读取对称预算时逐关节取 `min(-min, max)`，上例得到 `[5, 7]`。使用这一默认预算时，每个范围必须跨过 0。 |
| `gains.kp`、`gains.kd` | 允许的非负增益范围。预设顶层 `kp`、`kd` 仍是工作值，可用标量或原生顺序数组。控制器动态更新的增益也会校验。 |
| `slew` | 每个关节可分别设置正数，也可以统一设置。限制相邻位置目标的变化率（rad/s）或直接力矩变化率（N·m/s），按仿真时间计算，复位后重新开始。 |
| `torqueSpeed` | 每个关节都要填写一条曲线。`max_effort` 为正数，`0 < rated_speed < no_load_speed`。沿运动方向的允许力矩从额定转速开始线性降低，到空载转速为零，反向制动仍可使用峰值。 |

位置、速度、力矩与增益都接受统一范围或逐关节范围。控制指令越界会在推进物理前报错。
`robot.velocity_pd` 手动指定的 `kp` 和 `effort_limit` 也受预设约束。
`robot.effort_control` 在裁剪之前检查力矩目标和预算，避免控制器掩盖越界输入。
直接力矩电机在每次物理子步根据显式配置的限制和当前速度计算允许力矩。
原生位置、速度执行器的 `control=` 输入是目标位置、速度，实际出力范围由 MJCF 约束。
`limits.torqueSpeed` 只直接限制力矩电机。对非单位传动和原生伺服使用 `control=`，
BotLab 位置 PD 的子步计算要求单位力矩传动。

**迁移旧预设**

- `limits.effort`、`limits.position` 和 `limits.torqueSpeed` 优先于旧字段
  `effortLimit`、`jointPositionLimits` 和顶层 `torqueSpeed`。识别到旧字段时会警告。
  `effortLimit` 按标量或原生顺序数组转为对称范围。推导或兼容得到的值供策略读取，
  不额外对已有仿真策略重复限幅。SDK 仿真仅对显式的 `limits.torqueSpeed` 执行曲线限幅。
  OMO 仍兼容顶层 `torqueSpeed` 的旧限矩行为。
- 生成器显式写入 `limitPdTargetToJointRange: false`。预设中的开关优先于旧
  `config/runtime.yaml` 中的 `limit_pd_target_to_joint_range`，检测到旧开关会警告。
  若两处都没写开关，只有手填 `limits.position` 才会保留原来的目标角检查并告警。
  从 MJCF 补全或从 `jointPositionLimits` 转换的位置范围不会自动开启检查。
- 将停止阻尼放到真机配置的 `lifecycle.on_stop[0].kd`。旧预设中的 `limits.gains.safe_damping`
  会给出迁移提示。配置了停止阻尼时，旧字段须与生命周期中的增益一致。

## 搭建步骤

1. **建骨架**：手工创建上面的目录；`main.py` 固定为：

   ```python
   from botlab import Simulation
   from controller import create_controller

   sim = Simulation.from_project()
   sim.run(create_controller(sim))
   ```

2. **放资产**：MJCF（连同 `meshes/`）、ONNX、场景 XML 放进 `assets/`。机器人 XML 的
   相对 include、mesh、纹理按其所在目录解析；所有资源必须在项目目录内（自包含）。

3. **写 preset**：`config/robot.preset.yaml` 以 `kind: "robot"` 开头，填关节布局、PD、
   初始状态；深度相机/场景同理（`kind: "sensor"` / `"scene"`）。

4. **controller.py 声明段**：`read_config` + `project(...)` + 资源构造器
   （`Robot` / `Sensor` / `Model` / `Motion` / `Scene`，字面量路径 + `preset=`）。

5. **create_controller 三段式**：observation（`robot.*` 观测 + `history`）→ policy
   （`Model(...)` 调用 + `.clip(...).action()`）→ output（`PolicyController`）。
   `target=` 走位置 PD；`control=` 直接写原生 MuJoCo 执行器控制，二者恰选其一。

6. **抽离声明数据**：超过几个键的声明进 `config/*.yaml`，源码只留结构与连线。
   命令轴在 `robot.commands(...)` 调用点声明一次；`keyboard.yaml` 只放绑定表。
   各类文件的最小形状：

   ```yaml
   # config/runtime.yaml
   name: My Robot
   control_hz: 50
   physics_hz: 200
   ```

   ```yaml
   # config/parameters.yaml —— 每项 label/default 必填，交互轴必须带 range
   target_velocity:
     label: {en: Forward speed, zh: 前进速度}
     default: 0.4
     range: [0, 0.5]
     step: 0.05
     unit: m/s
   ```

   ```yaml
   # config/keyboard.yaml —— 轴绑定 / 离散映射 / 复活键，按需取用
   velocity_command:
     bindings:
       target_velocity: {increase: KeyW, decrease: KeyS}
   respawn:
     key: KeyR
   ```

   ```yaml
   # config/gamepad.yaml —— stick: L|R 与 axis: 0|1；手柄复活键是 button:
   velocity_command:
     bindings:
       target_velocity: {stick: L, axis: 1}
     deadzone: 0.06
   ```

   ```yaml
   # config/watch.yaml / config/metrics.yaml —— 面板展示，经 project(panels={...}) 接入
   watch: [metric:forward_velocity]
   ```

   ```yaml
   # config/control.yaml —— 事件值必须与 commands 映射节点里的编码一致
   robot: MicroDuck
   state_node: state-machine
   vx: forward_velocity
   actions:
     - {name: sit, event_value: 1, allowed_states: [0], target_states: [2]}
   ```

   ```yaml
   # config/observation.yaml —— 要读世界真值的场景刚体名（组合场景里的最终 MuJoCo body 名）
   bodies: [soccer_ball]
   ```

   完整字段见 BotLab 仓库 `docs/api/`（parameters / controller / outputs / control / observation 各篇）。

7. **复杂算法拆模块**：同目录 `.py`（顶层段不得叫 `botlab`），显式 import；辅助模块与
   显式表达式必须生成同一份 plan。要外部控制再加
   `declare_control(control_profile(**read_config("config/control.yaml")))`；要让特权外部
   观察读到场景刚体（位置、线速度）再加
   `declare_observation(observation_profile(**read_config("config/observation.yaml")))`，两者
   都紧跟 `project()`。声明进 manifest（`observation`）：浏览器运行时按它把 `world_bodies`
   发布给特权观察者（非特权恒为 `null`），`botlab control` 配对原样透传这一段；名字必须
   是组合场景里的 body，找不到就硬失败——浏览器在注册期报，`botlab run --native` 在启动
   时报（原生 runner 只组合机器人、不合并 `Scene` MJCF，场景里的刚体只在浏览器运行时有）。

## 接线总览

项目里没有连线文件——每条线都是 `controller.py` 里的一次显式引用：

| 线 | 从 | 接到 | 在哪里接 |
| --- | --- | --- | --- |
| 资源标定 | `config/<设备>.preset.yaml` | 资源句柄 | 构造器字面量：`Robot(..., preset="config/robot.preset.yaml")` |
| 指令轴 | `parameters.yaml` 各参数的 `range` | `robot.commands(...)` 对应轴 | 调用点按参数名写轴；常量维写字面量 `0` |
| 设备输入 | `keyboard.yaml` / `gamepad.yaml` 绑定表 | 指令轴 | `robot.commands(..., keyboard=read_config(...)["<节>"], gamepad=...)` |
| 复活键 | `keyboard.yaml` / `gamepad.yaml` 的 `respawn` 键 | 项目声明 | `project(respawn={"keyboard": ..., "gamepad": ...})` |
| 面板 | 控制器 `metrics={...}` 命名 Signal | Watch / Metrics 面板 | `project(panels={...})`；yaml 用 `metric:<名字>` 引用 |
| 控制面 | `control.yaml` | `botlab control` / AI 控制 | `declare_control(control_profile(**read_config(...)))` |
| 观测面 | `observation.yaml` 的 `bodies` | 特权外部观测的 `world_bodies` | `declare_observation(observation_profile(**read_config(...)))` |

三条红线：**字面量、无中间层**（preset 经构造器 `preset=` 字面量接线，不建装配
yaml）；**设备文件是纯绑定表**（只说哪个键驱动哪一维，互不镜像，向量只在 `commands`
调用点声明一次）；**名字即接线**（参数名、`metric:` 名、`event_value` 编码写错都在
编译期报错，无静默回退）。

## 命名与 label 体系

| 名字 | 写在哪 | 作用 | 形态 |
| --- | --- | --- | --- |
| `name=` | 资源构造器 | 资源 ID；同源多资源必须显式区分 | 字符串 |
| `_label` | `config/*.yaml` 顶层保留键 | 工程树叶名（展示名）；`read_config` 返回前剥离，不进声明数据 | 字符串或 `{en, zh}`（`en` 必填），非法形态硬失败 |
| `label`（preset 内） | `*.preset.yaml` | 资源语义字段，随 config 消费——与 `_label` 是两个键 | 字符串 |
| `label`（面板项） | `parameters.yaml` 每项、`metrics.yaml`、keyboard `mappings` | 显示文字，跟随界面语言 | 字符串或 `{en, zh}`（`en` 必填）；纯字符串所有语言原样显示 |

规范：面向用户的显示名一律写 `{en, zh}` 译文表并至少给 `en`；只有不需要本地化的
内部标识（preset `label`）用纯字符串。译文表 key 只能是 `en`、`zh`，缺译文回落 `en`。

## 验证环

```bash
botlab validate            # 收集声明、编译 plan、内存打包，不起服务
botlab run                 # 浏览器调试环：本地目录实时装载，刷新生效
botlab run --native        # 原生 CPython 执行（mujoco + onnxruntime），编辑器演示模式负责显示与输入
botlab run --headless      # 无头跑（CI/冒烟），BOTLAB_STEPS=<n> 限定步数
botlab build               # 导出 project.botlab.zip（项目包，与编辑器「保存项目」「发布」同形：源码 + assets/，不带编译计划）
botlab build --site <dir>  # 另出静态站点：站点自己的 release.zip = 项目包 + 根级 compiled.json（embed 唯一需要计划的地方）
```

`--native` 下点编辑器的 Recompile（顶栏「更多运行操作」菜单，或 ⌘↵）：页面把此刻的源码
（含 Monaco 里未保存的改动）发给 CLI，CLI 在 `<project>/.botlab/` 下铺一份临时工程（源码 +
硬链接的资产，磁盘上的文件不动）换一个新 runner，页面跟着换 socket 重新应用同一份源码。
资产仍读磁盘：编辑器里导入但没落盘的资产会挡住 Recompile 并说明原因。工程已应用后顶栏
主按钮只是 Play / Pause，刷新页面只重读声明、不重启 runner。

编译失败会点名缺失文件与字段；修完再验。动作导入类资产（NPZ/CSV）先在浏览器编辑器
走 `prepare_asset` 转换，再回到 CLI 迭代。

## 参考

- BotLab 仓库 `docs/concepts/project-setup.md` — 浏览器侧同一搭建路径与模板对照表
- [component-reference.md](./component-reference.md) — `botlab` 包全部公开符号
- [decision-table.md](./decision-table.md) — 需求到组件的映射与常见错误
- [onnx-export.md](./onnx-export.md) — 把策略网络导出为单文件 ONNX
