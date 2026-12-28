# 报错对照（错误 → 原因 → 修复）

CLI 的错误全部是硬失败：缺什么、哪条契约破了、字段名是什么都会写明。
按错误信息关键词查这张表。

## CLI 打包期（botlab run / build / validate）

| 报错关键词 | 原因 | 修复 |
|-----------|------|------|
| `A BotLab project requires "main.py"` / `"controller.py"` | 工程缺入口文件 | 按两文件契约补齐 |
| `standard main.py entrypoint` | main.py 不是标准四行 | 照抄 README 的四行模板 |
| `legacy browser format` | 存在非空 `botlab.yaml` | 改写为 Python 声明工程（YAML 是旧格式） |
| `Resources can only be declared while a project is being applied` | main.py 阶段调用了 `Robot(...)` 等构造器 | 资源声明只能在 controller.py 模块顶层 |
| `project() can only be called once` | 两个模块都调了 `project()` | 只在 controller.py 顶层调一次 |
| `does not support project(panels=...)` | 浏览器运行时早于显式面板声明契约 | 安装支持该声明的 BotLab 浏览器运行时，并保持 SDK 与运行时配套 |
| `project.panels` / 配置路径后跟 `invalid channel id`、`unknown key` | 面板字段或变量标识非法 | 按 `watch` / `metrics` 配置结构修正；变量使用显式 `telemetry:` / `runtime:` / `metric:` 等来源 |
| `Unknown BotLab resource preset` | preset 名既不是文件也不是已知内置 | 检查 `*.preset.yaml` 文件名与 `preset=` 一致 |
| `must be a flat "<name>.preset.yaml"` | preset 路径带目录 | preset 文件放工程根，扁平命名 |
| `needs a positive integer actionDimension` | robot 无 preset 或 config 缺字段 | 补 preset：actionDimension/jointQposOffset/jointQvelOffset |
| `physics_hz must be an integer multiple of control_hz` | 频率比非整数 | 如 50/200 合法，60/200 不合法 |
| `Parameter "x" has unknown field` | 参数声明带未知键 | 参数只有 label/default/range/step/unit |
| `default is outside its range` | 参数默认值出界 | 修 default 或 range |
| `does not exist in the project` | 资源 source 指向不存在的文件 | 核对工程内相对路径 |
| `Motions package either as a single .npz archive …` | motion 按 .bin 文件夹打包但缺文件 | 动作源要么以 `.npz` 结尾（单文件归档），要么是含全部 7 个 `.bin` 的文件夹；报错里列出缺哪些 |
| `not a valid ONNX model` | model 资产字节解析失败（装了 `onnx` 包才检查） | 重新导出模型；见 `docs/onnx-export.md` |
| `stores weights in external file(s)` | torch 2.x dynamo 导出把权重放进了旁边的 `.data` 文件 | 用 `convert_model_from_external_data` 内联回单文件；见 `docs/onnx-export.md` |
| `call declares input_name/output_name … but the model … are […]` | 声明的图输入/输出名与 ONNX 图不符 | 导出时 `input_names=["obs"], output_names=["action"]`，或改声明与图一致 |
| `main.py did not register a controller` | create_controller 没返回 PolicyController，也没返回自定义 Controller | 检查返回值与四行 main |
| `control plan needs exactly one Signal.action()` | 0 个或 ≥2 个 action 标记 | 全计划恰好一个 `.action()` |
| `requires unsupported node type` | plan 里有引擎白名单外节点 | SDK 版本与 BotLab 构造版本不匹配，重同步 UI/SDK |
| `compiled controller does not match the current manifest` | 改了源码但 digest 过期 | 重新 build（正常流程不会触发） |
| `carries no compiled plan (no compiled.json)` | 工程含 `Signal.action(modify=...)`、`compute()` 节点或自定义 `Controller.step()`，编不出计划，拼不出站点用的 `release.zip`（项目包 + 根级 `compiled.json`）；`botlab build --site` 需要它。也可能是把纯项目包（`botlab build` 的产物，本来就不带计划）直接喂给了 `--site` | `botlab build`（不带 `--site`）产出的项目包可导入编辑器运行；要网页 embed 得把控制器改写成纯 Signal 表达式，再用 `--site` 出 `release.zip` |
| `compiled plan was captured from different project sources` | `--site` 读到的 `release.zip` 里源码与 `compiled.json` 对不上（编译后改过包） | 重新 `botlab build --site`，不要手工改包 |
| `text and JSON exceed` | 站点读取的源码和 JSON 解压后合计超过 64 MiB，二进制资产不计入 | 将内嵌的大数据移到资产文件中 |
| `entry "…" is not listed in botlab.project.json` | `--site` 读到的 zip 里有清单没列的条目：手工往 release.zip / 项目包里塞了文件 | 重新 `botlab build --site`；项目包只由 `botlab build` / 编辑器产出 |
| `Browser runtime v… is not installed and no download source is configured` / `BotLab UI is missing index.html under …` | 本机没有与 CLI 同版本的浏览器 runtime（wheel 不带 UI，runtime 是独立的版本匹配归档） | 先在 BotLab 仓 `npm run build`，再 `botlab ui sync --botlab <BotLab 路径>`；或 `botlab ui fetch --archive botlab-browser-runtime-<version>.zip`（也可设 `BOTLAB_RUNTIME_URL` 走镜像） |

## SDK 构图期（import controller 时）

| 报错关键词 | 原因 | 修复 |
|-----------|------|------|
| `must be a BotLab Signal` | 普通数值传进了 Signal 参数位 | 需要常量时先 `constant(value, size=)` |
| `subscript must be a sequence` | `signal[0]` 单下标 | `signal.at(0)`；gather 用 `signal[[0, 2]]` |
| `history layout must be ...` | layout 缺失或拼错 | `by-frame`（IsaacGym）/ `by-term`（IsaacLab） |
| `dimensions must match` / 宽度类报错 | concat/mode_select/where 分支宽度不一致 | 用 constant 补齐或修正拼接顺序 |
| `commands binding ... outside N parameters` | bindings 轴号越界 | 轴索引 < len(names) |
| `commands bindings require parameter ranges` | 交互轴参数无 range | project 参数补 `range` |
| `duplicated`（key/键/节点 id） | 重名 | 键、指令键位、节点 id 必须唯一 |
| `policy_bank policy "x" has no matching input` | inputs 键和 policies key 不齐 | 两边键集合一致 |
| `must define exactly one of model or pipeline` | 策略表同时有/都没有 | 二选一 |

## 浏览器运行期（embed 页面红条）

| 报错关键词 | 原因 | 修复 |
|-----------|------|------|
| `Failed to fetch release.zip` | 托管站点的静态服务器没起/被代理拦 | 托管 `botlab build --site` 产物的静态服务器要在跑；代理需放行 `/release.zip` |
| `Invalid project package: project archive entry "botlab.project.json" is missing` | zip 根级没有工程清单：手工把源码压成 zip、把工程文件夹整个压进 zip（清单在下一层目录），或不是项目包的 zip | 用编辑器「下载发布包」或 `botlab build` 重新出包，不要手工拼 zip |
| `Invalid Python release package: package size must be between` / `ZIP central directory` / `duplicate archive entry` | 包为空、超过 200 MB，或 zip 本身坏（被截断、条目重名、加密、ZIP64） | 重新 `botlab build`；检查代理是否改写字节（gzip 透明解压等） |
| `Invalid Python release package: it carries no compiled plan` | 页面拿到的 `release.zip` 里没有 `compiled.json`：工程是逐帧 Python（`action(modify=…)` / `compute()` 节点 / 自定义 `Controller.step()`），或者把纯项目包（`botlab build` 的产物）当成了 `release.zip`；embed 里没有 Python | 这种包只能导入编辑器运行；要 embed 就把控制器改写成 Signal 表达式，再用 `botlab build --site` 出站点 |
| `Compiled App does not match the project files` / `compiled controllers require the standard main.py entrypoint` | `compiled.json` 不是从包里的源码编译的，或 `main.py` 不是标准入口 | 重新 `botlab build --site`，不要手工拼包；`main.py` 用标准四行 |
| `Unsupported or invalid BotLab project archive` / `Unsupported BotLab project runtime` | 包的格式 / 版本不对：不是 `botlab-project` version 1（编辑器「保存项目」「发布」与 `botlab build` 写的唯一格式；旧版 `botlab-python` 自己写的 v2 已删） | 两端同批升级后重新出包；旧版 `botlab-python` 产出的包读不了 |
| `engine ABI` | 浏览器 runtime 与 plan 编译期版本差代 | `botlab ui sync` / `botlab ui fetch` 重装与 CLI 同版本的 runtime |
| 仿真黑屏 + 控制台 WebGL 报错 | 浏览器无硬件 WebGL | 换 Chrome/Edge，查 `chrome://gpu` |

## 原生运行时注册期 / 运行期（射线扫描、子步采样、保持与丢点）

注册计划（`Simulation.run()`）时和跑起来之后，浏览器与原生 runner 报同一批错误。

| 报错关键词 | 原因 | 修复 |
|-----------|------|------|
| `[rayScan] node "…" …` | `obs-ray-scan` 节点缺字段或字段不对：`dim` / `sweepSteps` 不是正整数，`directions` 长度不是 `dim × 3`，`direction N must be a unit vector`（范数偏离 1 超过 `1e-6`），`offset` 不是 3 个数，`maxDistance` 不是正数，`geomGroups must contain 6 flags of 0 or 1` | 射线图案是训练契约：显式归一化方向、写全字段；直接用 `robot.ray_scan(...)` 构造 |
| `node "…" has N rays, fewer than its sweepSteps M` / `casts N rays, at most 4096 are supported` | `sweep_steps` 大于射线数；射线超过 4096 | `sweep_steps ≤ 射线数`；更密的图案拆成几次 `ray_scan` 再 `concat` |
| `[botlab] MuJoCo body "…" was not found` | 射线的挂载 `body` 或 `exclude_tree` 不在组合场景里（名字先在机器人命名空间找、再按全局名找） | 写模型里的 body 名；多机器人场景里按该机器人自己的名字写 |
| `… body "world" is the world body: a scan mounted on it excludes the whole static scene` / `excludeTree "world" is the world body …` | 挂载或排除的是 world body | 挂载到机器人上的 body，排除整台机器人写它根 body 的名字 |
| `[sensorSamples] node "…" size must be a positive integer` / `data must be a mapping` | `obs-sensor-samples` 节点的 `size` / `data` 不对 | 直接用 `robot.sensor_samples(name, size=…)` 构造 |
| `[sensorSamples] node "…" declares N physics substeps per control step, but this project runs M` | 计划里的 `substeps` 与本项目的 `physics_hz / control_hz` 不一致（为另一个频率编译的计划） | 用当前项目的 `project(control_hz=, physics_hz=)` 重新生成控制器 |
| `[mujocoAccessRegistry] sensor "…" was not found` / `sensor index N is out of bounds` | 采样的传感器名不在模型里 | 核对 MJCF `<sensor>` 的 `name`；多机器人场景先在机器人命名空间里找 |
| `[sensorSamples] node "…" declares size N, but MJCF sensor "…" has M values` | 行宽与传感器维度不符 | `size=` 写传感器自己的维度，不截断也不补零 |
| `Python project control period …` | 项目的频率比不是一个控制步能容纳的物理子步数（> 250，或不是整数倍） | 调整 `physics_hz` / `control_hz` |
| `[botlab] No ray scan for node "…"` / `[botlab] No sensor samples for node "…"` | 声明了扫描/采样节点，但还没 reset 或走过一个控制步就去读 | 先 `run.reset()`（`run.step()` 会自动做）再读 |
| `Ray scan "…" returned N samples, expected M` / `Sensor samples "…" returned N samples, expected M` | 读到的向量宽度与节点的 `dim` 不符（例如一个控制步实际走的物理子步数与声明不同） | 每个控制步走 `physics_hz / control_hz` 个物理子步；用 `run.step()` 而不是手动推物理 |
| `….ranges[i] must be finite` / `….rows[i] must be finite` | 测距或传感器读数出现 NaN / Inf（通常是物理本身发散） | 检查模型与控制量 |
| `[mujocoWorker] ray scan needs mj_multiRay, which this MuJoCo build does not provide` | 安装的 MuJoCo 里没有 `mj_multiRay`（低于项目支持的 3.2） | 升级 `mujoco` 到 3.2 或更高；3.2 起的所有版本都能给出与浏览器相同的测距，只是投射方式由 runner 在首次投射时实测选定 |
| `[SampleHoldProcessor] every must be a positive integer` / `[SignalDropoutProcessor] probability must be a finite number in [0, 1]` / `seed must be a uint32 integer` / `fill must …` / `input dimensions changed after init` | `sample_hold` / `dropout` 的配置或输入宽度不对；这些配置不做字符串、布尔转换 | `every` 正整数；`probability` 0–1 的数；`seed` 显式 uint32；`fill` 一个数或与信号等宽的数列 |
| `[SampleHoldProcessor] input[i] must be finite` / `[SignalDropoutProcessor] input[i] must be finite` | 上游信号出现非有限值；保持期间同样报错，不被保持掩盖 | 检查上游观测 |
| `[motionReference] metadata.json field joint_names must contain N unique non-empty names…`（或 `body_names`） | 七文件 `.bin` 动作目录的可选 `metadata.json` 里名称数量与关节数 / 刚体数不符、空白、重复或不是字符串；报错指出字段与下标 | 名称数 = `joint_pos.bin` 的列数 / `body_pos_w.bin` 的刚体数，逐个非空且唯一；只声明 `joint_names`、`body_names` 其中一项也可以，规则与网页端相同 |
| `[MotionSampleProcessor] named … selection requires explicit motion name metadata` / `… name "…" is not present in motion metadata` | 计划按名称选关节 / 刚体，但动作没有名称元数据，或名字不在其中 | `.npz` 里放 `dof_names` / `body_names`；`.bin` 目录放 `metadata.json`（原生运行时与 `botlab.load_motion()` 都读它）；或改用下标 |

## 原生运行时注册期 / 运行期（相机：语义、热成像、投影、云台）

相机 preset 在读取配置时按浏览器的顺序校验，错误前缀 `[CameraObservation]`、`[CameraGimbal]`、
`[CameraWideProjection]`（来自镜头模型本身）。

| 报错关键词 | 原因 | 修复 |
|-----------|------|------|
| `[botlab] Camera "…" gimbal.pan reads parameter "…", which the project does not declare` | 云台的目标角参数没有在 `project(parameters=…)` 里声明；注册控制器时（`botlab build` 也会）就报 | 补上该参数的声明，或改成已声明的参数名 |
| `gimbal needs pan or tilt` / `gimbal.stabilize must be a boolean (got …)` / `gimbal.pan.range must satisfy min < max` / `gimbal.tilt.maxRate must be a finite number` | `gimbal` 块写错：两个轴都没给、`stabilize` 不是布尔、`range` 不是 `[min, max]` 且 `min < max`、`maxRate` 不是正数、两个轴用了同一个参数 | 照[相机](component-reference.md#云台)一节的写法补全 |
| `gimbal.pan reads parameter "…", which has no value this control step` / `[CameraGimbal] simTime must be a finite number` | 这一步拿不到目标角（参数读回不是有限数）或仿真时间非有限——通常是物理发散 | 检查模型与控制量 |
| `[CameraGimbal] the camera's right axis must not be parallel to the up axis; check the camera roll` | 相机的静止姿态滚转了 90°（右轴指向正上方），云台没有可用的 tilt 轴 | 调整 `cameraEulerDeg` / `cameraXyaxes` 的滚转 |
| `semanticClasses requires outputMode semantic` / `thermalSources requires outputMode thermal` | 给 `rgb` / `depth` / `rgbd` 相机写了语义或热成像字段，或两类字段写串了 | 只给对应模式的相机写这些字段 |
| `outputMode semantic requires semanticClasses` / `outputMode thermal requires thermalBackground` | 缺该模式的必填字段 | 补齐字段（`semanticClasses`；热成像三个必填字段） |
| `semanticClasses declares id 1 twice` / `semanticClasses declares name "…" twice` / `semanticClasses[0].id must be an integer between 1 and 255` | 类别 `id` / `name` 重复，`id` 不在 1–255 | 改成互不重复的 `id` 和 `name` |
| `semanticClasses[0] must list geoms, bodies or bodyTrees` / `semanticClasses[0] has unknown keys […]` / `semanticClasses[0] must be a mapping` | 类别条目没有选中任何对象、带未知键、不是映射 | 每项至少给 `geoms` / `bodies` / `bodyTrees` 之一，键名照文档写 |
| `thermalDisplay.min must be less than thermalDisplay.max` / `thermalDisplay.max must be a finite number` | 预览温度范围写反或缺字段 | `{min, max}` 且 `min < max` |
| `semanticClasses[0] ("robot") and semanticClasses[1] ("head") both claim geom #3 "head_geom"` | 两个类别条目选中了同一个 geom（或同一个 body） | 一个 geom 只能属于一个类别；调整选择器 |
| `geom "…" not found in the model` / `body "…" not found in the model` | 选择器或 `exclude*` 里的名字不在模型里（报错列出全部找不到的名字） | 写模型里的 geom / body 名；没有名字的 geom 用它的 body 选 |
| `fx needs projection pinhole, not projection fisheye` / `fisheyeFov needs projection fisheye, not projection pinhole` | 投影字段与 `projection` 模型不匹配 | 每个字段只写在它所属的模型下 |
| `fx, fy, cx and cy are given together (fx given)` | 内参只给了一部分 | 四个一起给 |
| `projection fisheye needs fisheyeFov` / `projection fisheye needs projectionFaceSize` / `a pinhole with distortion needs projectionFaceSize` | 重采样相机缺必填字段 | 补 `fisheyeFov` 和 / 或 `projectionFaceSize` |
| `projectionFaceSize is only for a resampled camera: …` | 给只写 `fov` 的针孔或无畸变内参针孔写了 `projectionFaceSize` | 去掉它，或换成一个重采样的投影 |
| `… resamples the whole sensor` / `… takes its field of view from its model` / `fx, fy, cx and cy are the calibration` | 重采样相机 / 内参针孔旁边又写了裁剪字段或 `fov` / `horizontalFov` | 去掉这些字段：重采样相机取整个传感器，视场来自镜头模型 |
| `outputMode depth with projection fisheye needs depthReadbackFormat linear-float32` | 重采样相机的 `depth` / `rgbd` 没写 `depthReadbackFormat: linear-float32` | 补上该字段 |
| `[CameraWideProjection] fisheyeFov must be in (0, 360] degrees` / `fisheyeDistortion must be strictly increasing over the field of view` | 鱼眼视场越界，或畸变多项式在视场内不单调（会折叠） | 换合法的 `fisheyeFov` / 系数 |
| `Brown-Conrady undistortion did not converge at pixel (x, y)` | 畸变模型在该像素反解不出来（图像角落在镜头模型的有效范围外） | 换一组覆盖整个画面的畸变系数，或减小视场 |
| `[botlab] Camera node "…" asks for gimbal angles, but sensor "…" has no gimbal in its preset` | 对没有 `gimbal` 的相机用了 `sensor.gimbal_angles()` | 给该相机 preset 写 `gimbal`，或去掉这个信号 |
| `has no "depth" channel; published channels are […]` | `sensor.observe(channel=…)` 要了该相机不发布的通道 | 单通道相机不传 `channel`，或写它 `outputMode` 对应的通道名 |
| `[CameraObservation] MuJoCo GL renderer is unavailable on this machine` | 没有可用的离屏 OpenGL 上下文 | 设 `MUJOCO_GL=egl`（无显示器的机器也可试 `osmesa`） |
| `[CameraObservation] Image width … > framebuffer width …` / `Image height … > framebuffer height …` | 相机尺寸（`fullWidth` / `fullHeight`）或 `projectionFaceSize` 超过 MuJoCo 离屏缓冲（默认 640×480） | 调小，或在模型 XML 的 `<visual><global offwidth= offheight=>` 里调大 |

## HIL 部署期（网关部署/装载/会话）

| 报错关键词 | 原因 | 修复 |
|-----------|------|------|
| `HIL requires static, positive tensor dimensions` | 模型输入/输出带符号维（训练侧 `dynamic_axes` 导出的 `batch`）；本地 ORT 与浏览器推理都不报错，部署装载/首帧推理才暴露 | 把维度声明钉成静态正整数（batch=1），只改元数据不动权重；见 `onnx-export.md` 第 4 条 |

## 仍然报错时

1. `botlab validate` 单独跑，拿到最早的失败点（错误按声明顺序抛出，修第一个）。
2. 读 `compiled.json` 里 manifest 的 `runtime.requiredNodeTypes`，与组件表对照定位节点。
3. BotLab 平台编辑器里打开同构工程 Apply——平台报错带行号，能定位到 controller.py 具体位置。
