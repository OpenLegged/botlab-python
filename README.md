# botlab-python (Python SDK + CLI)

BotLab's Python SDK and command-line interface. Declare robot projects with
`project()`, `Robot`, `Model`, `Sensor`, `Motion`, and `Scene` in
`controller.py`, express control logic as composable signals, and run them
in the browser with one command — MuJoCo WASM physics and ONNX Runtime Web
inference. Native CPython execution is available with `--native`.

```bash
# Install from GitHub main
pip install "git+https://github.com/OpenLegged/botlab-python.git@main"
cd my-robot-project
botlab run
```

`botlab run` (the default) is the live editor debug loop: it opens the
complete BotLab editor — the same web UI as the platform, not a
stripped-down release page — with the project tree, Monaco editor, Console,
Watch, and Metrics panels, and the browser itself executes the project
(MuJoCo WASM + ONNX Runtime Web):

1. Import `controller.py` and collect the project declarations, including
   resources, parameters, and runtime frequencies.
2. Start a local server and open the editor. Browser runs bind to `127.0.0.1`
   by default. A `--local-ui` run prints the Vite-style startup banner with a
   clickable `Local` link, and takes `--host 0.0.0.0` for ordinary LAN access
   (HIL is disabled).

The editor itself comes from one of two places — the BotLab web page by
default. Run `botlab run` in any project directory, on a machine with the
browser runtime cached (see [Browser runtime](#browser-runtime)) or without
one: it opens the BotLab web page — `https://botlab.enkeebot.com`, or
`--web-url <page>` / `$BOTLAB_WEB_URL` for another one, `--web` for the
default — connected back to this server through a local bridge. The cached
runtime is not consulted. The link it opens is
`<page>#botlab-local=api=http://127.0.0.1:<port>&localToken=…&mode=browser`
(`mode=native` under `--native`, plus the runner's `nativeToken` and `ws`):
the parameters travel in the URL fragment, so they never reach the web
page's server, its logs or a `Referer`; the page keeps them in the tab's
session storage and clears the address bar at once (F5 stays connected). The
bridge is loopback-only, serves no UI, and answers CORS for exactly the
web page's origin: the project JSON and the native endpoints behind their
tokens plus that origin, the project's assets under
`/s/<localToken>/project/<path>` (the token in the path is what lets the
page's workers fetch MJCF, meshes, ONNX and motions with a plain `fetch`).
Nothing is installed, nothing is packed into a static UI. `--local-ui` is
the other place: the server hosts the cached runtime instead, and a missing
one is then the error (`--hil` runs always use it). The bridge listens on
loopback only, so `--host 0.0.0.0` is a `--local-ui` run.

Under `--local-ui` the editor opens at `/`. Its localized `index.html`
includes the `window.BOTLAB_LOCAL_PROJECT` flag, so it loads the current
directory from `/local-project.json` without adding parameters to the URL,
then executes `main.py` in the browser and compiles the `PolicyController`
signal expressions into a control plan. There is no embed player in a local
run: `/embed.html` answers 404 (preview a published package with
`botlab build --site`).

In the debug loop, edit the source and refresh the page — the editor rereads
the directory without restarting the command.

`botlab run --native` is the native flow instead: the CLI loads the project
and executes it in a CPython subprocess (native `mujoco` + `onnxruntime` +
NumPy), then opens the same editor straight in presentation mode. The page
drives the native process over a loopback display socket — parameter sliders,
Reset / Play / Stop, keyboard / gamepad / touch / drag input go upstream as
raw device state, state frames, metrics and the clock come back — so
interaction is the presentation mode's, not a read-only viewer.
`Ctrl+C` stops the run. Use `--no-browser` to skip auto-opening, or
`--headless` to run without a browser or HTTP server. In the native flow,
edits take effect by restarting the run: Recompile in the editor (the
header's more-actions menu, or ⌘↵) sends the editor's current text files —
unsaved Monaco buffers included — and the CLI spawns a fresh runner on them
(a scratch copy under `<project>/.botlab/` with the assets linked in; the
files on disk stay as they are) and the page follows its new socket. Assets
still come from disk: an asset imported in the editor but not on disk blocks
Run with a message. Once the project is applied the header's main button is
only Play / Pause, and refreshing the page rereads the declarations without
restarting the runner.

Use `--verbose` to show resources, plan size, and archive size. Use
`botlab build` when you need a `project.botlab.zip` to publish: the project
archive — the same `botlab-project` version 1 container the BotLab editor
saves and uploads, sources and assets with no compiled plan (the plan travels
only inside the `release.zip` a standalone site is built around).

The CLI is project-agnostic: it works with any BotLab project that follows the
two-file `main.py` + `controller.py` contract and contains no robot- or
policy-specific behavior.

## Hardware-in-the-loop

For BotLab's **Add device** workflow and full controller deployment, follow the
[OMO board guide](https://github.com/OpenLegged/onboard-magic-os/blob/1c9f7b2c093f0c467c70e060c6923e242de986a1/docs/hil-assistant.en.md).
One OMO service handles both SSH forwarding and a direct LAN or USB network
connection. Use the installation command from your version of BotLab.

### Standalone model inference

Run `botlab run --local-ui` (HIL runs on the local UI; a plain `botlab run`
opens the bridged web page), open **Target manager**, and add a Linux target over SSH.
BotLab can inspect a clean system, help configure a supported network interface,
and install its Agent plus matching Linux inference dependencies. The board needs
a booted Linux system, Python 3.8+ and reachable SSH; it does not need BotLab,
robot-specific programs, pip or Internet access preinstalled. New SSH host keys
require explicit verification; passwords are transient.

Once prepared, choose the target and **Run on Target**. BotLab builds, deploys and
loads the current project's ONNX models before running them on the board, while
browser MuJoCo and the controller graph remain on the host. The separate run menu
provides Build → Deploy → Load project → Run: deployment uses the last successful
build, Load project directly connects that exact version after it is deployed to
the connected target, and Run starts only that connected version with matching
local source and models. Choose other projects or versions explicitly in Target
manager's Deployed projects tab. Stop and Unload remain separate actions. The
target manager keeps multiple projects and versions under `~/botlab/projects/`; one session executes
at a time. The CLI also supports `botlab target discover/add/inspect/provision`,
`botlab deploy --target <name>`, and `botlab run --hil <name>`.

The standalone Agent runs ONNX Runtime CPU on compatible Linux ARM64/x86_64
targets over verified SSH forwarding. It serves model inference while the host
runs the controller. Existing scripts can keep using `botlab-agent` and
`botlab-hil-gateway`. OMO embeds the SDK and manages its own board service.
Install the matching SDK and browser runtime. See the [HIL guide](docs/hil.md)
for first connection, CLI commands, deployment layout and current limits.

## Project structure

```text
my-robot-project/
├── main.py                 # Fixed four-line entry point
├── controller.py           # Project declarations and control expressions
├── config/                 # Declaration data, referenced via read_config("config/<name>.yaml")
│   ├── runtime.yaml        # name, control_hz, physics_hz
│   ├── parameters.yaml     # tunable parameters (label/default/range/step/unit)
│   ├── keyboard.yaml       # keyboard bindings (gamepad.yaml optional)
│   ├── watch.yaml          # Watch panel curves    ┐ fed via project(panels={...})
│   ├── metrics.yaml        # Metrics panel readouts ┘
│   ├── control.yaml        # optional control_profile for external control
│   ├── observation.yaml    # optional scene-body observation profile (bodies: [...])
│   └── robot.preset.yaml   # Joint order, PD gains, initial state, and calibration
│                            # (one <device>.preset.yaml per calibrated resource)
└── assets/                 # Project-relative MJCF (+ meshes), ONNX, and scene XML
```

See [docs/project-setup.md](docs/project-setup.md) for the step-by-step scaffold:
write the skeleton, drop assets, calibrate presets, declare resources, then the
three-section `create_controller` (observation → policy → output). Root-level
`*.preset.yaml` files are a legacy form: read-compatible, never created new.

`main.py` must use the standard four-line entry point required by compiled
controller releases:

```python
from botlab import Simulation
from controller import create_controller

sim = Simulation.from_project()
sim.run(create_controller(sim))
```

Write observations, models, and outputs in `controller.py` with the same
general-purpose components used by the browser editor. The same source runs in
both environments:

```python
from botlab import Model, PolicyController, Robot, concat, project

project("My Robot", control_hz=50, physics_hz=200)
robot = Robot("assets/robot/scene.xml", preset="robot.preset.yaml")
actor = Model("assets/models/policy.onnx")


def create_controller(sim):
    observation = concat([
        robot.projected_gravity(),
        robot.joint_position(default=robot.default_angles),
    ])
    action = actor(observation).action()
    target = robot.default_angles + robot.action_scale * action[robot.motor_order]
    return PolicyController(robot, target=target)
```

See the BotLab repository's `docs/api/` directory for the complete API
contract, including signal expressions, `policy_bank`, state machines, and
resource preset fields.

Declaration data (runtime settings, parameters, IO bindings, sensor configs,
control profiles) may live in `config/*.yaml` files referenced from
`controller.py` through `read_config("config/<name>.yaml")` — the file is the
declaration data, the source is structure and wiring. The CLI collects them
recursively into the release `files` (same path rules as the browser editor,
so `botlab build` and a browser publish produce identical project digests):

```python
from botlab import Model, PolicyController, Robot, concat, project, read_config

runtime = read_config("config/runtime.yaml")
project(
    runtime["name"],
    control_hz=runtime["control_hz"],
    physics_hz=runtime["physics_hz"],
)
```

Declare Watch and Metrics panel settings through the same entry point:

```python
project(
    "My Robot",
    panels={
        "watch": read_config("config/curves.yaml"),
        "metrics": read_config("config/readouts.yaml"),
    },
)
```

The `watch` and `metrics` keys assign each file's role; filenames carry no
special meaning. Panel data is validated at declaration time and preserved
in the project manifest and project archive. Native and headless runs retain
that metadata without adding Python callbacks or changing the control plan.

Declare the scene bodies whose world truth privileged external observers read
right after `project()`:

```python
from botlab import declare_observation, observation_profile, read_config

declare_observation(observation_profile(**read_config("config/observation.yaml")))
```

`config/observation.yaml` is `bodies: [soccer_ball]` (1–16 unique names; the
final MuJoCo body names in the composed scene). The profile is validated at
declaration time and carried in the manifest (`observation`): the browser
runtime checks the names against its composed scene and publishes
`world_bodies` to privileged observers only (`null` for everyone else), and
`botlab control` passes that section through untouched. The native runner
(`--native`) composes robots only and never merges `Scene` MJCF, so it checks
the names against its model at startup and fails with the browser's message
when a declared body is missing.
`panels={}` explicitly selects the built-in panel defaults. Omit `panels` to
leave older project manifests unchanged; the browser editor retains its legacy
fixed-filename behavior for those projects. Explicit declarations never merge
with unused legacy files. Use a browser runtime that supports `project(panels=...)`.

## Commands

| Command | Description |
| --- | --- |
| `botlab run [DIR]` | Run in the browser: open the complete editor (the platform web UI); the browser executes the project and edits land on reload. The editor is the BotLab web page connected to a local bridge — the default, on any machine, cached runtime or not — or, with `--local-ui`, the installed browser runtime served from this machine (see [Browser runtime](#browser-runtime)). `--native` executes locally instead (local MuJoCo + ONNX Runtime), driven from the editor's presentation mode. Neither writes a zip. Supports `--verbose`, `--no-browser`, `--host`, and `--port`, plus `--web` / `--web-url <page>` (the default BotLab web page, or that one, through the bridge) and `--local-ui` (serve the cached runtime instead; the only form `--host 0.0.0.0` takes). |
| `botlab build [DIR]` | Write `project.botlab.zip` to the project directory or a path selected with `--out`: the project archive (`botlab-project` version 1, the same container the BotLab editor saves and uploads — sources and assets, no compiled plan) for the editor's workspace import. `--site <dir>` additionally assembles a self-contained static site around the site's own `release.zip` (see below). |
| `botlab validate [DIR]` | Collect declarations, compile the plan, and build the archive in memory without starting a server. |
| `botlab run [DIR] --headless` | Native headless run without the viewer server. Supports custom Python controllers and requires the `runtime` extra. |
| `botlab ui sync --botlab <path>` | Cache the browser runtime built from a BotLab checkout's `dist/` for local development (the same archive `ui export` writes and `ui fetch --archive` installs). |
| `botlab ui fetch` | Install the browser runtime built by the BotLab frontend: `--archive <file>` imports an offline archive, `--url <url>` downloads from a mirror (or set `BOTLAB_RUNTIME_URL`). |
| `botlab ui export --botlab <path> --out <file.zip>` | Export the separate version-matched browser runtime distribution from a BotLab build. |
| `botlab ui status` | Show the browser runtime cache location and whether this version's runtime is installed. |
| `botlab docs` | Print where the bundled docs (project setup guide, component reference, decision table, error guide) live in this install. |

Resource names are identities: `Sensor(robot, name="Depth")` refers to the
robot's declared ID even when `Robot(..., name="G1")` has a separate MJCF path.
The CLI validates that reference without treating `G1` as a file.

For MJCF robot and scene resources, validation collects XML includes and file
assets (including compiler `meshdir`, `texturedir`, and `assetdir`) into the
release asset inventory. Relative dependencies may live in sibling directories
inside the project; missing files, cycles and dependencies escaping the project
are reported before packaging. Native model transforms preserve that dependency
layout, so terrain meshes do not need to be copied beneath the robot directory.

## Control Plan v1 and robot observations

`botlab build ./project --control-plan ./project/control-plan.json` writes a
standalone graph document for a compatible runtime such as OMO. Include
`--out ./project/project.botlab.zip` to also write a source archive. Build
only trusted projects. The compiler runs their Python declarations.

The JSON contains the resolved `manifest` and `compiledController`. The latter
carries the graph version, engine ABI, required node types and `projectDigest`.
Deploy the plan with its original text files and resources. The digest binds
the manifest and source text. Transport integrity must cover the whole archive,
including the plan and binary assets. The reserved root file `control-plan.json`
is excluded from compilation inputs. Rebuild it after edits.

A scene callback, `compute()`, action modifier or custom controller requires
a live Python host. Export the source project for these cases. Static export
fails when a callback would be lost.

In a controller snapshot, `qpos` and `qvel` retain their scene-wide meaning.
Use `scene_qpos` and `scene_qvel` to request it explicitly. The corresponding
`robot_qpos` and `robot_qvel` select the current robot's root and joints.
Use `joint_position` and `joint_velocity` for actuated joints alone. Signal
graph indices supplied to `Robot.qpos()` and `Robot.qvel()` remain robot-local.

## Standalone site (`botlab build --site <dir>`)

`botlab build --site docs/demo` writes a directory you can push to any static
host — GitHub Pages included — around the `release.zip` the embed player
fetches: the project archive (`project.botlab.zip`, exactly as `botlab build`
writes it) plus its `compiled.json` as a root entry. The JSON matches the
standalone Control Plan export.

```text
docs/demo/
├── index.html        ← the embed runtime entry, renamed
├── assets/, wasm/    ← the runtime closure scanned from the installed browser runtime
└── release.zip       ← fetched by the page itself: project.botlab.zip + compiled.json
```

Every runtime URL is page-relative, so the site works from a sub-path such as
`user.github.io/<repo>/` and needs no special response headers (the embed
runtime is single-threaded). Visitors can drag the robot, drive it with the
keyboard, and switch policies without installing anything.

The site is assembled from the release alone, verified the way the embed
player verifies it on load (container format, compiled plan, sources); nothing
is copied from the project directory. Optional engine builds the release never
selects — the multi-threaded MuJoCo, ONNX Runtime variants for other providers
— are dropped according to the browser runtime's `runtime-variants.json`, so
the result matches BotLab's own `scripts/build-embed.mjs` byte for byte. The
output directory must not exist yet. Keep it outside the project directory, or
delete it before the next build: the next build walks the folder again and
refuses the site's binaries (nothing outside `assets/` may be non-text).

The project must be self-contained: every resource lives under `assets/` in
the project directory, and Python sources, presets and config stay outside
it. A project whose controller needs a live Python runtime
(`Signal.action(modify=...)`, a `compute()` node or a custom `Controller.step()`)
has no compiled plan, hence no `release.zip`: `botlab build` still writes its project archive
(for workspace import), but `--site` refuses it with a hint before anything
is written.

## Native local runtime (`botlab run --native` / `--headless`)

Plain `botlab run` executes the simulation in the browser (MuJoCo WASM +
ONNX Runtime Web). With `--native`, everything runs natively in a CPython
process: native `mujoco` physics, `onnxruntime` inference, and NumPy signal
math. `botlab run --native` opens the editor straight in presentation mode
— the BotLab web page through the local bridge by default, the cached
runtime it serves with `--local-ui` (see above); `--headless` runs without a
browser or HTTP server (CI, smoke tests, no runtime archive needed).

```bash
pip install "botlab-python[runtime] @ git+https://github.com/OpenLegged/botlab-python.git@main"
BOTLAB_STEPS=500 botlab run my-robot-project --headless
```

- `BOTLAB_STEPS=<n>` caps the run at `n` control steps and prints the
  completed count to stderr; without it the loop runs until interrupted.
- Robot/scene sources resolve against the project directory first, then the
  shared assets root (`../..`), so BotLab templates that reference
  `models/...` trees run as-is.
- Resource presets are project-local `*.preset.yaml` files (the built-in
  named-preset registry was removed; see `docs/local-python-runtime.md`).
- Headless depth/RGB cameras need a working EGL driver: start with
  `MUJOCO_GL=egl`. GPU inference needs `onnxruntime-gpu` matching your local
  CUDA/cuDNN; CPU works out of the box.
- Without the `runtime` extra the CLI still compiles and packages projects;
  `botlab run --native` and `--headless` fail up front listing the missing
  packages and the install command — plain `botlab run` keeps working, since
  the browser brings its own runtimes.
- `botlab run --native` installs the live session before `main.py` executes,
  so it runs the same projects as `botlab build` (compiled `PolicyController`
  plans and `Signal.action(modify=...)` hooks), `compute()` nodes and custom
  `Controller.step()` classes alike.
- Ray scans (`robot.ray_scan`), physics-step sensor rows (`robot.sensor_samples`)
  and the signal processors `sample_hold` / `dropout` run natively with the
  browser's semantics: the sampling width is written into the plan when the
  controller is registered, a sweep restarts on reset and on resume, and the
  first control step of a run reads the reset state. Details and the native
  limits: [docs/component-reference.md](docs/component-reference.md).
- Cameras render natively with the browser's camera semantics: the
  `semantic` and `thermal` output modes (class ids / degrees Celsius per
  pixel), `excludeGeoms` / `excludeBodies` / `excludeBodyTrees` for every
  mode, the `fisheye` / `equirectangular` / distorted-pinhole projections and
  a rate-limited `gimbal` read through `sensor.gimbal_angles()`. Label frames
  match an analytic ray cast exactly away from object edges; depth carries the
  same sampling error as the browser. Details and the native limits:
  [docs/component-reference.md](docs/component-reference.md).

`botlab run --native` opens a loopback-only WebSocket and prints a token URL
like `ws://127.0.0.1:<port>/display/<token>`; the editor receives it through
`window.BOTLAB_NATIVE_DISPLAY = { ws, token }` baked into `index.html` (`ws`
is `null` when the page is served before the runner is up; the page then asks
`GET native/display` until it has a socket). Downstream: metadata,
little-endian float32 `[time, *qpos, *qvel]` frames each followed by the
runner's `actuatorForces`, metrics / diagnostics, runner `state` / `stats`,
`ack`s, and the one-time facts replayed to every new page (the project's
command nodes, claimed keys, current command readback). Upstream:
`parameter`, `reset`, `play`, `keys`, `gamepad`, `touch`, `drag`, `place`
commands. The runner owns the clock (it holds until the browser plays and
paces the control rate); the socket validates browser origins, limits frame
sizes, and closes on any other message. The wire format is pinned by
`tests/fixtures/display-protocol.json`, mirrored from BotLab. The page
forwards raw device state; the runner computes each command node's vector
(`src/botlab/_runtime/_command_input.py`, a mirror of the browser's keyboard
/ gamepad / observation pipeline), pinned step by step by
`tests/fixtures/command-input.json`, which both repositories replay.

The process belongs to the CLI: `_native.py`'s `NativeRunner` supervises the
runner subprocess (it is up once it prints `display ready: ws://…` to
stderr); the first child runs the project directory itself, `restart(files)`
replaces it on the editor's text files — written into a scratch directory
under `<project>/.botlab/` with the assets hard-linked in, discarded with
the child — and `Simulation.write_result` output still lands in the real
directory (`BOTLAB_RESULTS_DIR`). Every exit of the CLI stops the runner —
`Ctrl+C`, `kill` (SIGTERM is handled like `Ctrl+C`), or an error — and a
runner whose CLI dies without the chance exits on its own once it notices
the parent is gone. On Windows the runner is terminated rather than
interrupted (a child cannot be sent SIGINT there), and it does not notice
a CLI that is ended outright.
Two loopback-only HTTP endpoints exist under `--native`
for the editor's Run: `GET native/display` answers the current `{ws}` (`null`
while the runner is starting), `POST native/run` takes the page's text files
as `{"files": {path: text}}`, restarts the runner on them and answers the
new `{ws}`; both require the session token as `X-Botlab-Native-Token` and
409 while a start or restart is in flight, 400 for a body that is not the
editor's file set, 500 `{error, exitCode, log}` when the subprocess fails to
come up (the editor shows the reason and the stderr tail). Through the local
bridge — the default, or `--web-url <page>` — the same endpoints also require
the page's `Origin` to be the web page's origin, and the runner's display
socket admits that origin besides loopback (`BOTLAB_DISPLAY_ALLOWED_ORIGIN`,
which the CLI sets from the page's address).

### Run report

`botlab run <dir> --native --report run.json` (or `BOTLAB_REPORT=run.json`) writes
the machine-readable **`botlab-run-report` v1** document on completion, error and
Ctrl+C alike: the project, how the run ended (with the project-code frame of a
failure), the primary robot's floating-base series at control rate, every
`sim.metrics` update and every requested reset with its reason. A relative
path resolves against the directory the command is run from; a request that
cannot be honored (a missing parent directory, `BOTLAB_REPORT_IO=1` without a
report) exits 2 before anything runs. `BOTLAB_REPORT_IO=1` additionally records
every ONNX input/output and the policy-order action into `<report stem>.io.npz`.

The schema is the contract in BotLab's `docs/local-python-runtime.md`
(§运行报告). This repository also runs multi-robot projects, so their reports
carry one extra field: `robots`, a floating-base section per declared robot in
the same shape as `base` (which stays the primary robot's). A single-robot
report has no `robots` key and is exactly the documented layout. The same
holds for the I/O sidecar of a controller group: `io.robots` holds each
robot's policy-order action (`io.action` is `null` — a group has no single
one) and `io.models` names a member's node `<robot>:<id>`, so two robots
running the same plan node on the same model stay two streams.

## Documentation

- [Project setup guide](https://github.com/OpenLegged/botlab-python/blob/main/docs/project-setup.md)
  — scaffold a runnable project from scratch: skeleton, assets, presets,
  declarations, three-section controller, config split, and the validate/run
  loop.
- [Component reference](https://github.com/OpenLegged/botlab-python/blob/main/docs/component-reference.md)
  — all public SDK symbols and their contracts.
- [Decision table](https://github.com/OpenLegged/botlab-python/blob/main/docs/decision-table.md)
  — requirement-to-component mapping, code ownership rules, and common
  mistakes.
- [Error guide](https://github.com/OpenLegged/botlab-python/blob/main/docs/error-guide.md)
  — error messages, causes, and fixes.
- [Embedding and extension points](https://github.com/OpenLegged/botlab-python/blob/main/docs/embedding.md)
  (Chinese) — driving a compiled controller from another physics owner
  (`ControllerInput` / `ControllerOutput` / `LocalRuntimeSession.compute_control`),
  session introspection, scene-event receivers, inference observers, the
  substep executor limiter, the versioned plan description and the plan-kernel
  injection point, passive robots, and the HIL store/gateway extension points.
- [Runtime design principles](https://github.com/OpenLegged/botlab-python/blob/main/docs/runtime-design.md)
  (Chinese) — the per-frame rule of the native runtime: information fixed at
  compile or initialization time is computed there and rebuilt only when the
  plan or the session binding changes, never re-derived in every control step;
  with the #51 / #52 before-and-after and the review checklist for per-frame
  changes.
- [ONNX export guide](https://github.com/OpenLegged/botlab-python/blob/main/docs/onnx-export.md)
  — exporting policy networks to the single-file ONNX the browser runtime loads.
- The same documents ship inside the wheel as `botlab/docs/`, so local AI
  coding agents can read them straight after `pip install`; `botlab docs`
  prints where they are.
- The BotLab repository's `docs/api/` and `docs/examples/` directories contain
  the complete API semantics and tutorials.

`botlab run --local-ui` binds to `127.0.0.1` on a random available port by
default (`--host 0.0.0.0` for the LAN). That server sends
`Cross-Origin-Opener-Policy` and `Cross-Origin-Embedder-Policy` headers
because MuJoCo and ONNX Runtime Web require `SharedArrayBuffer`. A proxy or
reverse proxy must preserve these headers. Successful static asset requests
are intentionally omitted from the access log; HTTP errors remain visible.
The bridge of a default run serves no page and sends none of these headers:
the BotLab web page brings its own.

## Browser runtime

The wheel includes the Python SDK, native runner and bundled docs — no UI of
its own. The editor is a separate, version-matched browser runtime archive
(the BotLab frontend build with its MuJoCo / ONNX Runtime Web WASM), built and
distributed by the BotLab frontend: the CLI never ships it and does not
download it unless a mirror is configured. Only the editor the CLI serves
itself needs it: `run --local-ui` (the browser debug loop; `--hil` runs
always do), `run --native --local-ui` (the same editor in presentation mode,
driving the native process) and `build --site`. A plain `run` / `run --native`
opens the BotLab web page through the local bridge instead and never touches
the archive, like `validate`, `--headless` and plain `build`. Install it from
a BotLab checkout or from an archive the frontend team produced:

```bash
botlab ui sync --botlab ../BotLab
botlab ui fetch --archive botlab-browser-runtime-<version>.zip
```

The installed archive is verified against its manifest and file hashes and then
cached for offline use. Missing, version-mismatched, or corrupt runtimes stop
the command and name what to install; execution never silently switches to
another runtime. The generated static site includes the needed WASM so visitors
need no Python installation and make no runtime download through the CLI.

A plain `botlab run` / `botlab run --native` needs no archive at all: by
default it opens the hosted BotLab web page through the local bridge without
consulting the cache — installed or not — and without announcing anything,
because the web page is the default and not a fallback. `--local-ui` makes it
what every other command is: the cached runtime is required, and a missing
one (with no `BOTLAB_RUNTIME_URL` to fetch it) is the error. `build --site`
requires it too.

`botlab ui fetch --url <url>` accepts an explicit mirror, and
`BOTLAB_RUNTIME_URL` sets the default download mirror for a team that hosts one.
The default cache is `${XDG_CACHE_HOME:-~/.cache}/botlab/browser/<version>`;
`BOTLAB_RUNTIME_CACHE_DIR` overrides the browser cache root. The runtime stays
outside the installed Python package; `botlab ui status` shows whether this
version's runtime is installed.

To build both distributions from the source checkouts:

```bash
# In BotLab, with the Node version from .nvmrc:
npm ci
npm run build
# In botlab-python:
botlab ui export --botlab ../BotLab --out tmp/botlab-browser-runtime-<version>.zip
uv build --wheel --out-dir tmp/core-wheel
```

The exported runtime archive is the frontend distribution named
`botlab-browser-runtime-<version>.zip`: the BotLab frontend publishes it and
`botlab-python` only consumes it (`ui sync`, `ui fetch --archive`, or a
configured mirror URL). Runtime archives exclude built-in demo apps, templates,
and shared models; project assets continue to be served from `/project/`.
`botlab build --site` trims the site with the cached runtime's
`runtime-variants.json`, so the runtime must come from a BotLab build that
ships `runtime-variants.json`; run `ui sync` or `ui fetch` again after
upgrading BotLab.

## Runtime model

The browser embed runtime reads `./release.zip`: the project archive
(`project.botlab.zip`, a `botlab-project` version 1 container — the one format
the BotLab editor saves and uploads) plus its `compiled.json` as a root entry.
A standalone site serves the same shape under that URL; the package
`botlab build` writes is the archive alone.

```text
project.botlab.zip                          release.zip (site only)
├── botlab.project.json  ← format, version, files, assets, assetBase, assetPaths
├── <text files>         ← main.py, controller.py, presets, config/*.yaml, helper packages, README/LICENSE, .gitignore
└── assets/**            ← every binary resource at its project-relative path
                                            + compiled.json  ← { manifest, compiledController } — the project manifest and the compiled controller plan
```

The archive holds the project's text files as plain entries and every file of
the `assets/` tree: the declared resources, each listed once under its
resource (`resourceId`, `source`, `path`, `name`, `mimeType`, `role`), plus
every other file — the MJCF files they include, an undeclared model, a note —
listed the way the editor lists the folder it opens: a `workspace-asset-…` id,
`source === path`, the `mesh` role.
Project text is whatever the editor treats as text: files with a text
extension, plus extensionless and dot-leading names (`LICENSE`, `NOTICE`,
`.gitignore`, `.env`) whose bytes must be NUL-free UTF-8. A file outside
`assets/` that is not project text is refused with a hint to keep it under
`assets/` — the rule the editor applies when a folder is opened, so nothing is
dropped silently. OS junk (`.DS_Store`, `._*` AppleDouble, `Thumbs.db`,
`desktop.ini`) is skipped by name, as are, wherever they appear, the
directories the editor skips (`.git`, `.hg`, `.svn`, `.botlab`, `__MACOSX`,
`__pycache__`, `node_modules`, `tmp`, `.venv`) and the root-level files the
tools leave behind (`release.zip`, `*.botlab.zip`, the unpacked
`compiled.json` / `botlab.project.json`, MuJoCo's `MUJOCO_LOG.TXT` from a
native run, a template's gallery `manifest.json`).
Other dot directories such as `.github/` are project text like any other.
`compiled.json` pins the plan to these exact
sources — `compiledController.projectDigest` covers the manifest plus every
text file — so a release edited after compiling is rejected instead of run.
`compiled.json` is a derived root entry of the release, never a source file:
the project directory walker skips it, so unpacking a `release.zip` and
building again yields the same files, digest and package. Both zips are
deterministic: the same project snapshot yields the same bytes.

`botlab.identity.json` (`{"id": "<uuid>"}`) is the project's identity and is
ordinary project text. The editor mints it when it installs a workspace and
every package it saves carries it, so `botlab run` and `botlab build` mint it
into the project folder the same way — once, before the project is loaded —
and two builds of one project yield the same bytes. `botlab validate` never
writes it; `botlab run --headless` does not need it.

A release with a compiled controller does not need Pyodide in the browser. The
TypeScript simulation engine—MuJoCo worker plus ONNX Runtime Web—executes the
plan on every control frame without crossing into Python.

Current constraints:

- `main.py` must use the standard four-line entry point.
- `Signal.action(modify=...)` callbacks, `compute()` nodes and custom
  `Controller.step()` implementations need a live Python runtime: the browser
  debug loop (`botlab run`) runs them in Pyodide and `botlab run --native` /
  `--headless` runs them locally. The project has no compiled plan, so there is no
  `release.zip` for it: `botlab build` writes its project archive all the same
  (it imports into the editor), while `botlab build --site` refuses it with a
  hint.
- Legacy projects with a non-empty `botlab.yaml` are not supported by the CLI;
  Python declarations are the only CLI entry point.
- Project assets must use project-relative paths, live under `assets/` and
  exist in the project directory; any other file outside `assets/` must be
  project text. (`botlab run --headless` additionally resolves the shared
  assets root, but `botlab build`/`validate` still require self-contained
  projects.)

## Saved runtime results

Inside an active controller step, `sim.write_result("results/run.1/output.json", value)`
saves JSON output in the project directory. Safe numeric or dotted result directories
are supported. The local editor exposes these files as project text and keeps them
when saving the workspace. `botlab build` and the project digest exclude files only
when both the `results/` JSON path and the `botlab.runtime-result` version 1 envelope
match; ordinary or malformed JSON remains a project input. Updating a generated
result therefore does not change the compiled project or add it to the archive.

## Development

Python 3.8 or newer. The sources are kept importable on the floor version:
`tests/test_python_310_compatibility.py` parses every packaged module with the
3.8 grammar and refuses unguarded 3.11+ standard-library names, and CI runs
the suite on 3.10 as well.

```bash
uv venv
uv pip install -e '.[dev]'
pytest
```

`[dev]` includes the `runtime` extras (mujoco, onnxruntime, numpy, websockets)
so the native runtime tests run; a bare
`uv pip install -e .` skips them and those tests skip too.

Editable installs ship no UI either. Build the full frontend with
`npm run build` in BotLab, then run `botlab ui sync --botlab <BotLab checkout>`
to cache the runtime. Only commands that open the editor or export a site
acquire it.

The Python SDK is authored here: `src/botlab/sdk/` holds the flat modules
BotLab serves in the browser, and BotLab references this repository as a
submodule (`vendor/botlab-python`) instead of keeping a copy. Edit the SDK
only in `src/botlab/sdk/`. The native runner and its tests are maintained in
this repository under `src/botlab/_runtime/` and `tests/`. `_host.py` is the
CPython counterpart of the browser's JavaScript bridge; the native runtime
installs its session into it via `set_runtime_session` before a project's
`main.py` runs.

Changes to the per-frame runtime path (`LocalRuntimeSession.compute_control()`,
`PlanExecutor.step()`, observation filling, the physics substeps) follow one
rule: information that is fixed at compile or initialization time is computed
there and rebuilt only when the plan or the session binding changes — never
re-derived in every control step; inputs that may change every frame are read,
checked and handled in the step. Authors and reviews of such changes apply the
checklist in [docs/runtime-design.md](https://github.com/OpenLegged/botlab-python/blob/main/docs/runtime-design.md)
(Chinese): which real-time input each new per-frame traversal, lookup or
temporary object depends on; the owner, lifetime and rebuild points of
anything precomputed; and, for performance-sensitive changes, a same-input
before/after that reports initialization cost and steady-state per-frame time
separately.

Data flows the other way: `python scripts/sync_botlab_data.py --botlab
<BotLab checkout>` mirrors what BotLab's own tests generate into
`tests/fixtures/` — the processor golden traces and the shared conformance
vectors — byte for byte. Never copy those files by hand. A new or changed
plan node therefore travels in three steps:

1. Commit the SDK change and the native processor here.
2. In BotLab, upgrade the submodule and add the TypeScript side of the node
   together with its golden case.
3. Back here, run the sync script and check that the golden passes
   (`python -m botlab._runtime.golden_check tests/fixtures/processors.json`).

## Candidate wheel acceptance

Before uploading a release, verify the **exact wheel to be uploaded** together
with the separate browser runtime archive it serves and that website assembly
trims with (candidate acceptance requires `--browser-runtime`). From this
checkout, with `uv` on PATH:

```bash
python scripts/verify_wheel.py dist/release-<version>/botlab_python-<version>-py3-none-any.whl \
  --browser-runtime tmp/botlab-browser-runtime-<version>.zip \
  --out tmp/wheel-acceptance-<version>
```

Use a new output directory for each run. The command installs that wheel with
`[runtime]` into a fresh isolated venv, checks the installed docs, the absence of
any UI snapshot and the single `botlab` CLI entrypoint, then runs `docs`,
`ui status`, `validate`, a bounded real native `run --headless` simulation and
`build`; candidate mode additionally imports the runtime archive, drives a real
`run --native --local-ui --no-browser --port 0` (the served page is the editor carrying the
runner's socket, `embed.html` is 404, Ctrl+C stops the runner with exit 130; on
Windows, where no SIGINT can reach a child, the process tree is ended and only
the closed runner socket is checked) and runs `build --site`.
It uses a generated self-contained `main.py` / `controller.py` project with local
MJCF; no BotLab checkout, existing venv, fixed machine path, or fixed port is
required. It does not rebuild, modify, or upload the input wheel.

`report.json` records the input wheel and runtime archive SHA-256, each
command's exit code and the site
directory; command output is saved as separate logs. `validate`, the headless
run and `build` must leave the isolated browser cache absent; candidate mode
imports the runtime before the native run and the site assembly. Browser
acceptance is a separate required step: serve `site/` using an ordinary static
server, open it at a nested URL without isolation headers, and verify the robot
runs and can be dragged. The script deliberately records `browser_verified: false`.

CI additionally runs this command with `--source-wheel` against a non-editable
wheel built from the public checkout. This checks docs, CLI, compilation and
native MuJoCo without runtime import, native run or site assembly; **it is not
the candidate release gate**. Building from a source checkout needs no UI
artifact: the wheel bundles `docs/` (a missing `docs/` fails the build) and
nothing else outside `src/`. Release uploads remain wheel only; this
verification command does not upload an sdist or any other artifact.

## License

Proprietary — same as the main BotLab repository.
