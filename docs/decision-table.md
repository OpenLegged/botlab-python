# 选型决策表（需求 → 组件）

写 `controller.py` 前对着这张表选组件。第一列覆盖实践中绝大多数需求；
不在表里的需求先看「判断法」，再考虑逃生口。

## 分支与逻辑

| 需求 | 用什么 | 不要用 |
|------|--------|--------|
| 每帧按条件二选一（便宜分支） | `where(cond, a, b)` | — |
| 每帧按条件二选一（昂贵分支） | `mode_select` + 状态 | `where`（两边都执行） |
| 按键触发技能切换 | `commands(mappings=...)` + `state_machine` | Python `if`（构图期只跑一次） |
| 翻倒/姿态自动恢复 | `state_machine` 的 `when` 转移 | — |
| 定时返回（N 步后切状态） | `after_steps=N` 转移 | `frame.index` 手算（可行但脆） |
| 周期性动作（步态相位） | `phase_clock(machine.steps, period_steps=)` | — |
| 多个布尔条件的组合 | `&`/`\|`/`~` 或 `all_of`/`any_of` | — |
| 阈值分类为整数 | 比较 + `rule_index` | — |

## 观测

| 需求 | 用什么 |
|------|--------|
| 标准姿态观测（ang vel + gravity + dof pos/vel + last action + command） | 各观测信号 + `concat`，顺序照抄训练侧 |
| 堆叠历史帧（frame stack） | `history(src, n, layout=)`——layout 必须匹配训练惯例 |
| 减去默认关节位姿 | `robot.joint_position(default=robot.default_angles)`（**不会自动减**） |
| 观测缩放（训练时乘了系数） | `scale=` 参数原样写 |
| 深度图入观测 | `sensor.depth_frame()` + `delay(..., age=frame.age_steps)` + `resize` |
| 读平台没有命名的状态 | `robot.mujoco("sensor.data", size, target=, start=)` |
| 测距（到首个命中 geom 的距离） | `robot.ray_scan(directions, body=, offset=, max_distance=, exclude_tree=, sweep_steps=)`——未命中读作量程；要不拍到机器人自己写 `exclude_tree=` |
| 逐物理子步的传感器读数 | `robot.sensor_samples(name, size=)`——每个子步一行、从旧到新，首步与 reset 后首步取当前读数 |
| 传感器低频更新 / 输出延迟 | `sample_hold(src, every=N)`，再接 `delay(src, steps)` |
| 随机丢点、无回波 | `dropout(src, probability=, fill=, seed=)`；噪声与丢点用 `noise` / `dropout`（同一个种子生成器） |
| 语义分割 / 热成像观测 | `sensor.semantic()` / `sensor.thermal()`；类别、温度在相机 preset 里静态声明（`semanticClasses` / `thermalSources`），不归一化、不加噪声 |
| 相机不拍到机器人自己 | preset 写 `excludeBodyTrees: [根 body]`（该 body 及全部后代），对所有输出模式生效 |
| 鱼眼 / 全景 / 带畸变的标定相机 | preset 写 `projection`（及 `fisheyeFov`、`distortion`、`fx/fy/cx/cy`）和 `projectionFaceSize`；读法与普通相机相同 |
| 云台相机 / 读该帧的实际转角 | preset 写 `gimbal`（目标角来自项目参数）；`camera.gimbal_angles()` 读 `[pan, tilt]`（弧度，与图像同一帧） |
| 指令向量宽度不齐 | `concat` 补 `constant(0, size=k)`（microduck：3 速度 + 10 零） |

## 策略与输出

| 需求 | 用什么 |
|------|--------|
| 单策略 | `actor(obs).action()` → `PolicyController(robot, target=)` |
| 多策略、同一观测 | `policy_bank(inputs={key: obs})` 低层写法 |
| 多策略、观测不同 | `policy_bank(sources=..., fields=...)` 高层写法 |
| encoder→actor 流水线 | policy 的 `pipeline=[{...}, ...]` |
| MJCF 自带 position actuator | `PolicyController(robot, control=目标)`（PD 在 MJCF 里） |
| 平台 PD（preset kp/kd） | `PolicyController(robot, target=目标)` |
| 位置 PD 加前馈力矩 | `PolicyController(robot, target=目标, tau_ff=前馈力矩)`，相加后统一限幅 |
| 速度/力矩控制 | `robot.velocity_pd` / `robot.effort_control` + `control=` |
| 静止/调试工程 | `PositionController` |

## 判断法：这行代码该落在哪一层

对每一行 Python 问一个问题——**「它的结果每帧都变，还是整个运行期定一次？」**

- **定一次** → 普通 Python 随便写（`for` 生成 7 个 Model、字典推导转移表、numpy 算增益），
  只要末端落在 Signal 表达式上。
- **每帧变且是数据变换** → 上表选节点。
- **每帧变且是分支/循环** → 控制流组件（state_machine / mode_select / where / phase_clock）。
- **每帧变且白名单拼不出来** → 逃生口（见下），但要接受其限制。

运行时自己也守同一条原则——编译期、初始化期能定的信息不在每个控制周期重算。那是 SDK
维护者视角的同一张判断表，连同逐帧改动的评审清单见
[runtime-design.md](runtime-design.md)。

## 逃生口与限制（CLI 语境）

| 逃生口 | 能力 | `botlab run` | `botlab run --native` | `botlab build` |
|--------|------|--------------|----------------------|----------------|
| `Signal.action(modify=fn)` | 每帧一个任意 Python 回调（fn 可 async） | ✅ 浏览器内 Pyodide 运行 | ✅ 本地 CPython 运行 | ✅ 项目包照常产出、导入编辑器运行；出不了 `release.zip`，`--site` 拒绝并提示 |
| 自定义 `Controller.step()` | 整控制器走 Python | ✅ 同上（Pyodide 形态） | ✅ 同上 | ✅ 同上 |
| `compute(name, inputs=, outputs=, run=)` | 计划里的逐帧 Python 计算节点（可多个；命名输入、固定输出维度；同一控制步只执行一次、结果共享） | ✅ 浏览器内 Pyodide 运行 | ✅ 本地 CPython 运行 | ✅ 项目包照常产出、导入编辑器运行；出不了 `release.zip`，`--site` 拒绝并提示 |

三种逃生口都**没有 compiledController**。发布不依赖编译：`modify=fn`、`compute()` 和自定义 `Controller`
的工程照样产出 `project.botlab.zip` 项目包（与编辑器「保存项目」「发布」同形，编辑器
「导入工作区」读的就是它）。项目包本来就只有源码与资产、不带编译计划；`compiled.json`
只进站点自己的 `release.zip`（项目包 + 根级 `compiled.json`），embed 运行时和静态站点读的
是它——没有计划的工程拼不出它，`--site` 明确拒绝。两者都只能在编辑器或原生运行里
跑：浏览器内 Pyodide 加载 Python stdlib（首次多几秒、内存多几十 MB），每控制步一次回调
边界；或本地原生运行。
发布给大众的 demo 优先降级成图节点；逃生口留给开发期和确实无法声明式表达的逻辑。

优先级永远是：**能用图节点就不用逃生口**。

## 常见错误模式（写之前看一眼）

- 一个 plan 写了两个 `Signal.action()` → 报错；只留一个
- `signal[0]`（单下标）→ 报错；用 `signal.at(0)` 返回标量 Signal
- `history` 不写 `layout` → 报错；训练用 IsaacGym 写 `by-frame`，IsaacLab 写 `by-term`
- `where` 两边宽度不同 → 编译期报错；先 `constant` 补齐
- 参数没写 `range` 却用 `bindings` → 启动报错；交互轴必须有 `range`
- `mode_select` 分支宽度不一 → 编译期报错
- 模型输出直接当 motor 目标（忘记 `motor_order` 重排和 `action_scale` 仿射）→ 不报错但
  行为诡异；输出段必须 `default_angles + action_scale * action[motor_order]`
