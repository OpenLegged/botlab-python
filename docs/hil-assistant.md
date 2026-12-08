# BotLab HIL 设备链路部署 runbook（AI 助手专用）

> English version: [hil-assistant.en.md](hil-assistant.en.md)。两份内容同步维护，改其一必须改另一份。

本文件是 BotLab 网页版「设备网关」面板提示词的**目标文档**：面板提示词只需一句话指向本文件。
读者是用户委托的 AI 助手。按本文件执行即可把「浏览器 ↔ 网关 ↔ 设备 agent」链路跑通。

**目标**：让浏览器「设备网关」面板连上网关，模型推理下发到目标设备执行。

## 0. 先确认场景与令牌选择，再动手

部署前一起确认部署场景和连接令牌的来源：由用户自定义，还是由 AI 随机生成。当前对话中已明确的信息直接采用，不重复询问；未明确的事项必须等待用户答复，期间只做只读检查。部署场景如下：

- **A. 本机试跑（无板卡）**：同一台电脑起网关 + agent，浏览器连 `ws://127.0.0.1:50060`。
- **B. 真实 Linux 板卡（板卡 HIL 需 Python ≥3.11，系统 Python 更旧时传独立 CPython，见第 4 步），网线/局域网连着用户本机且 SSH 可达**：网关 + agent 都跑在板卡回环，本机一条 `ssh -L` 隧道把网关投到本机回环，浏览器仍连 `ws://127.0.0.1:50060`。板卡装包一律**离线装**（第 4 步），不要求板卡出网。本流程要求 SSH 可达；无法连接时先恢复 SSH 链路。

令牌选择按用户答复执行：

- **自定义**：使用用户提供的非空令牌；若尚未提供或值为空，继续询问并等待，不自行改成随机生成。
- **随机生成**：用户选择后，用 `secrets.token_urlsafe(32)` 等安全随机数生成器生成一次。
- 将选定的同一令牌用于网关的 `BOTLAB_HIL_GATEWAY_TOKEN`、Agent 的 `BOTLAB_HIL_TOKEN` 和浏览器连接；后文的 `<令牌>` 均指这个值。部署时显式传入，不另行生成。

## 1. 组件检查（只读）

- `which botlab-hil-gateway botlab-agent botlab`；若存在，看脚本 shebang 定位所属 Python 环境（`~/.local/share/uv/tools/<name>/bin/python` = uv tool 安装），用对应方式查版本（`uv tool list` / `python3 -m pip show botlab-python`）。
- 若本机有该仓库 checkout，`git fetch origin main` 后 `git rev-list --count HEAD..origin/main`，>0 才需要更新。
- 用 `importlib.util.find_spec` 探测工具环境内 `websockets` / `numpy` / `onnxruntime` 是否齐备，缺哪个补哪个 extras。

## 2. 安装 / 更新

- 源：GitHub `main` 源码 `git+https://github.com/OpenLegged/botlab-python.git@main`（不从 PyPI 安装）。
- ⚠️ **git 源构建必须前缀 `BOTLAB_ALLOW_MISSING_UI=1`**（PowerShell 用 `$env:BOTLAB_ALLOW_MISSING_UI='1';`）：UI 快照（`src/botlab/ui`）是生成产物不进 git，否则构建钩子拒绝出包。HIL 场景用不到 UI，此为官方支持用法。
- 本地 checkout 若含 `src/botlab/ui`，可直接从该目录安装（同一提交、免开关、保留 UI，严格更优）。
- extras：`[gateway]` = websockets（网关机）；`[target]` = numpy + onnxruntime + websockets（设备端推理必需，缺了 agent 能注册但跑不了模型）；`[runtime]` = 本地 MuJoCo 仿真，HIL 不需要。
- **板卡等无外网机器一律离线装**：助手机构建本包 wheel + 按目标机标签下载依赖 wheel，scp 后 `pip install --no-index --find-links`（完整命令见第 4 步）。不要靠临时共享网络或蹭 Wi-Fi 在线装。
- **HIL 硬门槛 Python ≥3.11**：`websockets>=17.1` 与本包的 Requires-Python 均为 ≥3.11（助手机从 GitHub 源码构建 wheel 同样需要 Python ≥3.11 与 git），且拨号代码（`hil/wsstream.py`）传 17.1 才有的 `legacy=True`，降到 16.x 会直接 TypeError。板卡系统 Python 更旧时用独立 CPython（第 4 步）。离线装的 wheel 的 cp/ABI 标签必须与板卡 venv 实际 Python 一致（cp310 wheel 在 3.12 venv 里 pip 视而不见，报 `from versions: none`）。
- 系统 pip 受限先建 venv；Windows 用 `py -3 -m pip`；uv 工具化环境用 `BOTLAB_ALLOW_MISSING_UI=1 uv tool install --reinstall "botlab-python[...] @ git+https://github.com/OpenLegged/botlab-python.git@main"`。

## 3. 场景 A 命令（本机试跑）

```bash
# 启动前确认端口空闲：lsof -nP -iTCP:50060
# 终端 1（使用第 0 步选定的令牌，由 --print-token 打印供交付）
BOTLAB_HIL_GATEWAY_TOKEN=<令牌> botlab-hil-gateway --host 127.0.0.1 --port 50060 --print-token
# 终端 2（省略 BOTLAB_HIL_TOKEN 则 getpass 交互输入，不落 shell 历史）
BOTLAB_HIL_TOKEN=<令牌> botlab-agent connect --gateway ws://127.0.0.1:50060 --device my-laptop
```

两个进程保持前台运行。注意：`registered` 日志打印在网关校验令牌**之前**——错令牌也会先出现 registered 再 `gateway link dropped`。验证标准：registered 之后链路保持（无 dropped），且 `lsof -iTCP:50060` 显示 ESTABLISHED；最终以浏览器设备窗口点「连接」成功为准。助手可代跑（会话后台任务），但必须告知用户进程随会话结束而停止，并附自行重启的两条终端命令。要长期常驻/开机自启，改用第 4 步的服务安装（`botlab-hil-gateway install` / `botlab-agent install`）。

## 4. 场景 B 命令（板卡直连本机 + SSH 隧道）

两段 `ws://` 都不离开各自主机回环（浏览器拨本机回环、agent 拨板卡回环），跨网线
流量由 SSH 加密。HIL 设备网关只使用回环 `ws://`，跨机器连接统一通过 SSH 本地端口转发。

**先做硬件适配**：SSH 可达后先识别板卡——`cat /proc/device-tree/model`、
`. /etc/os-release && echo "$PRETTY_NAME"`——再加载匹配的硬件 skill。skill 固定在
**本仓库根的 [`skills/`](../skills/README.md) 目录**（本文件位于 `docs/`，两者同分支）：
本地 checkout 直接读 `skills/*/SKILL.md`；只拿到本文件 URL 时，把 URL 路径中的
`docs/hil-assistant.md` 替换成 `skills/README.md` 即为 skill 索引。用各 skill
frontmatter 的 `metadata.hardware` / `metadata.os` 与识别结果匹配，命中则把该 skill
作为本节的板卡侧补充（默认组网、系统坑、实测版本都写在里面，只加载命中的那一份）；
未命中则按本节通用命令走，跑通后欢迎按 `skills/README.md` 回来贡献一个。

```bash
# 助手机（有外网、Python ≥3.11 与 git）：从 GitHub main 构建本包 wheel + 按板卡标签下载依赖 wheel
# --python-version/--abi 必须等于板卡 venv 将使用的 Python 版本（示例 3.12/aarch64）
# 若本机已有含 src/botlab/ui 的本仓库 checkout，也可用 `uv build --wheel && cp dist/botlab_python-*.whl botlab-pkgs/` 替代第一条
BOTLAB_ALLOW_MISSING_UI=1 python3 -m pip wheel --no-deps -w botlab-pkgs \
  "git+https://github.com/OpenLegged/botlab-python.git@main"
python3 -m pip download -d botlab-pkgs --no-cache-dir --only-binary=:all: \
  --python-version 3.12 --abi cp312 --implementation cp \
  --platform manylinux2014_aarch64 --platform manylinux_2_17_aarch64 \
  --platform manylinux_2_27_aarch64 --platform manylinux_2_28_aarch64 \
  numpy "onnxruntime>=1.18" "websockets>=17.1" "pyyaml>=6.0" "rfc8785>=0.1.4,<0.2"
scp -r botlab-pkgs <用户>@<板卡地址>:~/

# 板卡建 venv：系统 Python ≥3.11 时直接
python3 -m venv ~/botlab-venv
# 系统 Python <3.11（websockets>=17.1 要求 ≥3.11）或 venv 报缺 ensurepip 时，
# 先由助手机从 astral-sh/python-build-standalone releases 下载
# cpython-3.12.*-<板卡架构>-install_only.tar.gz（自带 ensurepip）scp 到板卡，然后：
mkdir -p ~/botlab-python && tar xzf cpython-*.tar.gz -C ~/botlab-python --strip-components=1
~/botlab-python/bin/python3 -m venv ~/botlab-venv

# 板卡：离线安装（全程不要求板卡出网）
~/botlab-venv/bin/pip install --no-index --find-links ~/botlab-pkgs "botlab-python[gateway,target]"

# 板卡：一次性安装两个常驻 systemd 用户服务（令牌固定进 0600 环境文件，
# 重启后自动回来，不再需要板卡终端；卸载用各自的 uninstall 子命令）
# 令牌用第 0 步选定的值（自定义或随机生成），两条 install 必须用同一令牌：
#   助手代跑用 env 前缀传入；用户手动跑则省略 env、按提示交互输入（不落 shell 历史）
BOTLAB_HIL_GATEWAY_TOKEN=<令牌> ~/botlab-venv/bin/botlab-hil-gateway install \
  --host 127.0.0.1 --port 50060
BOTLAB_HIL_TOKEN=<令牌> ~/botlab-venv/bin/botlab-agent install \
  --gateway ws://127.0.0.1:50060 --device <设备ID> --enable-linger

# `--enable-linger` 失败时安装器会打印需要的 sudo 命令：原样交给用户执行，
# 助手不代跑 sudo；未开 linger 时服务仍在，只是要等该用户首次登录才启动。

# 本机终端（唯一保留的前台进程）：SSH 隧道，断开后重跑同一条命令即可恢复
ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 \
  -L 127.0.0.1:50060:127.0.0.1:50060 <用户>@<板卡地址>
```

验证标准：板卡上 `systemctl --user is-active botlab-hil-gateway.service` 与
`botlab-agent-*.service`（`systemctl --user list-units 'botlab-*'` 查全名）均为
`active`；`journalctl --user -u <agent 服务名>` 出现
`BotLab HIL agent: registered as <id> (onnxruntime)` 且**之后无**
`gateway link dropped`（registered 打印在令牌校验之前，错令牌也会先出现——
错令牌时改令牌需先 `uninstall` 再用新令牌重装两个服务）；本机
`lsof -nP -iTCP:50060` 显示 ssh 监听 `127.0.0.1:50060`；最终以浏览器设备窗口
点「连接」成功为准。

## 5. 安全规则

令牌只在用户对话中转述；除服务安装写入的 0600 环境文件（网关 `~/.config/botlab/gateway-token.env`、agent `<root>/agent/gateway-token.env`，卸载即删）外，绝不写入其他文件、日志或提交，也绝不作为命令行参数传递。`ws://` 仅限各自主机回环（场景 A 的本机回环、场景 B 的板卡回环），场景 B 的跨机流量只走 SSH 隧道。令牌来源遵守第 0 步的用户选择。

## 6. 交付

跑通后把「**网关端点 / 设备 ID / 令牌**」三项列表交给用户，并提醒：回浏览器工程树「硬件」分支添加设备（填端点与设备 ID，名称自定），再对设备行点「连接…」输入令牌——令牌只在连接对话框内存中出现，不会被保存。

## 7. 出错纪律

贴完整报错、分析根因后再行动，不盲目换端口或重装。已知坑速查：

- `src/botlab/ui is missing` → git 源缺 UI 快照，安装命令加前缀 `BOTLAB_ALLOW_MISSING_UI=1`；
- 端口相关报错 → 先 `lsof -iTCP:<port>` 查占用再决定，不要直接换端口；
- agent 能注册但推理报错 → 缺 `[target]` extras（numpy/onnxruntime），补装即可。
- 离线装报 `from versions: none` → wheel 的 cp/ABI 标签与板卡 venv 的 Python 不一致，按 venv 实际版本重新 `pip download`。
- 装不上 `websockets>=17.1`（17.x Requires-Python ≥3.11）→ 板卡 Python 太旧，用独立 CPython 建 venv；不要降级 16.x（拨号传 `legacy=True` 会 TypeError）。
- 浏览器连不上但板卡 agent 已注册 → 本机 `ssh -L` 隧道断了或本机 50060 被占，`lsof -nP -iTCP:50060` 查明后重跑隧道命令。
- 板卡特有报错（系统时钟漂移、远端 `pkill` 自匹配、系统 Python 缺组件等）→ 先查 `skills/<硬件>/SKILL.md` 的实测坑清单，再按通用路径排查。

架构与协议背景见 [hil.md](hil.md)。
