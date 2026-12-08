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
| `carries no compiled plan (no compiled.json)` | 工程含 `Signal.action(modify=...)` 或自定义 `Controller.step()`，编不出计划，拼不出站点用的 `release.zip`（项目包 + 根级 `compiled.json`）；`botlab build --site` 需要它。也可能是把纯项目包（`botlab build` 的产物，本来就不带计划）直接喂给了 `--site` | `botlab build`（不带 `--site`）产出的项目包可导入编辑器运行；要网页 embed 得把控制器改写成纯 Signal 表达式，再用 `--site` 出 `release.zip` |
| `compiled plan was captured from different project sources` | `--site` 读到的 `release.zip` 里源码与 `compiled.json` 对不上（编译后改过包） | 重新 `botlab build --site`，不要手工改包 |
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
| `Invalid Python release package: package size must be between` / `ZIP central directory` / `duplicate archive entry` / `total uncompressed content exceeds` | 包为空、超过 200 MB，或 zip 本身坏（被截断、条目重名、加密、ZIP64） | 重新 `botlab build`；检查代理是否改写字节（gzip 透明解压等） |
| `Invalid Python release package: it carries no compiled plan` | 页面拿到的 `release.zip` 里没有 `compiled.json`：工程是逐帧 Python（`action(modify=…)` / 自定义 `Controller.step()`），或者把纯项目包（`botlab build` 的产物）当成了 `release.zip`；embed 里没有 Python | 这种包只能导入编辑器运行；要 embed 就把控制器改写成 Signal 表达式，再用 `botlab build --site` 出站点 |
| `Compiled App does not match the project files` / `compiled controllers require the standard main.py entrypoint` | `compiled.json` 不是从包里的源码编译的，或 `main.py` 不是标准入口 | 重新 `botlab build --site`，不要手工拼包；`main.py` 用标准四行 |
| `Unsupported or invalid BotLab project archive` / `Unsupported BotLab project runtime` | 包的格式 / 版本不对：不是 `botlab-project` version 1（编辑器「保存项目」「发布」与 `botlab build` 写的唯一格式；旧版 `botlab-python` 自己写的 v2 已删） | 两端同批升级后重新出包；旧版 `botlab-python` 产出的包读不了 |
| `engine ABI` | 浏览器 runtime 与 plan 编译期版本差代 | `botlab ui sync` / `botlab ui fetch` 重装与 CLI 同版本的 runtime |
| 仿真黑屏 + 控制台 WebGL 报错 | 浏览器无硬件 WebGL | 换 Chrome/Edge，查 `chrome://gpu` |

## HIL 部署期（网关部署/装载/会话）

| 报错关键词 | 原因 | 修复 |
|-----------|------|------|
| `HIL requires static, positive tensor dimensions` | 模型输入/输出带符号维（训练侧 `dynamic_axes` 导出的 `batch`）；本地 ORT 与浏览器推理都不报错，部署装载/首帧推理才暴露 | 把维度声明钉成静态正整数（batch=1），只改元数据不动权重；见 `onnx-export.md` 第 4 条 |

## 仍然报错时

1. `botlab validate` 单独跑，拿到最早的失败点（错误按声明顺序抛出，修第一个）。
2. 读 `compiled.json` 里 manifest 的 `runtime.requiredNodeTypes`，与组件表对照定位节点。
3. BotLab 平台编辑器里打开同构工程 Apply——平台报错带行号，能定位到 controller.py 具体位置。
