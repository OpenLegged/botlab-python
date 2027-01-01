"""Physical regression for the shipped g1-wbc project and its four real actors.

Ported from BotLab's ``runtime_tests/test_g1_wbc_template.py``. The template runs
through the real native runtime (``botlab._headless.open_headless``) with its four
policy ONNX models on CPU. Keyboard input goes through the runner's own input
snapshot (``_command_input.set_pressed_keys``, what ``botlab run --native`` receives
from the page), so mode commands and the magnitude velocity axes follow the same
code path as a browser-driven run.

The template is read from the BotLab checkout next to this repository
(``BOTLAB_CHECKOUT``, default ``../BotLab``); without it these tests skip.
"""

from __future__ import annotations

import copy
import importlib.util
import os
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from botlab._runtime import _command_input

REPO_ROOT = Path(__file__).resolve().parents[2]
BOTLAB_CHECKOUT = Path(os.environ.get("BOTLAB_CHECKOUT", REPO_ROOT.parent / "BotLab"))
TEMPLATE = BOTLAB_CHECKOUT / "public" / "templates" / "g1-wbc"

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("mujoco") is None
    or importlib.util.find_spec("onnxruntime") is None
    or not TEMPLATE.is_dir(),
    reason="runtime extras or the BotLab checkout (public/templates/g1-wbc) missing",
)

# mode_command 在 config/keyboard.yaml 里是双键和弦，映射值即模式机的事件码。
MODE_COMMAND_KEYS = {
    1: ("Enter",),
    6: ("KeyI", "KeyJ"),
    7: ("KeyO", "KeyK"),
    8: ("KeyU", "ArrowUp"),
    13: ("KeyI", "KeyK"),
}


@pytest.fixture()
def cpu_session_pool():
    """One single-threaded CPU session per model: the same exports, fast and stable."""
    import onnxruntime as ort

    from botlab._runtime._processors import _model_session
    from botlab._runtime._processors._ort_binding import bound_session

    def cpu_session(model_bytes, _providers):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(
            model_bytes, sess_options=options, providers=["CPUExecutionProvider"]
        )
        return bound_session(session)

    previous = _model_session._SHARED_SESSION_POOL
    _model_session._SHARED_SESSION_POOL = _model_session.OnnxSessionPool(
        session_factory=cpu_session, available_providers=["CPUExecutionProvider"]
    )
    try:
        yield
    finally:
        _model_session._SHARED_SESSION_POOL = previous
        # The run's obs-commands nodes keep their last vector in the merged
        # command readback and their ramp state after close(); release them so a
        # later test in the same process does not see this template's nodes.
        _command_input.set_pressed_keys(())
        _command_input.reset_input_state()
        _command_input.release_all_command_nodes()


def _registration_starting_in(mode):
    """A patch that rewrites ``proc-mode-switch``'s ``initialMode`` when main.py
    registers the plan.

    The template's controller fixes the initial mode; recompiling the state machine
    from another mode is what lets a rollout begin in rest, AMP, WBC or MJAMP.
    """
    from botlab._runtime._host_runtime import LocalRuntimeSession

    original = LocalRuntimeSession.registerPolicyController

    def register(session, plan, modifier=None):
        patched = copy.deepcopy(plan)
        node = next(item for item in patched["nodes"] if item["type"] == "proc-mode-switch")
        node["data"]["initialMode"] = mode
        return original(session, patched, modifier)

    return mock.patch.object(LocalRuntimeSession, "registerPolicyController", register)


def simulate(*, initial_mode=None, seconds=10, speed=0, switches=None, hold_keys=()):
    """Run the template and return (qpos per control step, upright, mode per step,
    final PD gains, robot config).

    ``switches`` maps a control step to the mode command chord held for that step
    only; ``hold_keys`` stays down for the whole run.
    """
    from botlab._headless import open_headless

    switches = switches or {}
    hold_keys = tuple(hold_keys)
    registration = None if initial_mode is None else _registration_starting_in(initial_mode)
    if registration is not None:
        registration.start()
    try:
        run = open_headless(TEMPLATE)
    finally:
        # 只在 main.py 注册计划期间生效；之后不再有注册。
        if registration is not None:
            registration.stop()
    try:
        robot = next(item for item in run.manifest["resources"] if item["kind"] == "robot")
        config = robot["config"]
        run.set_parameter("target_velocity", speed)
        states, modes = [], []
        for step in range(round(seconds * run.manifest["control_hz"])):
            _command_input.set_pressed_keys(
                (*MODE_COMMAND_KEYS.get(switches.get(step, 0), ()), *hold_keys)
            )
            run.step()
            states.append(run.physics.data.qpos.copy())
            mode = run.session._executor.get_processor("mode-switch")
            modes.append(int(mode.output_buffers[0][0]))
        _command_input.set_pressed_keys(())
        gains = run.session.control_payload()[1]
        copied = {"kp": np.array(gains["kps"], copy=True), "kd": np.array(gains["kds"], copy=True)}
    finally:
        run.close()
    states = np.array(states)
    # Rotation matrix Rzz = 1 - 2(x*x + y*y), positive when upright.
    upright = 1 - 2 * (states[:, 4] ** 2 + states[:, 5] ** 2)
    return states, upright, modes, copied, config


def assert_upright(states, upright):
    assert states[:, 2].min() > 0.60
    assert upright.min() > 0.80


def test_default_actively_balances_in_loco_instead_of_unsupported_fixed_pose(
    cpu_session_pool,
):
    states, upright, modes, gains, config = simulate()
    assert_upright(states, upright)
    assert set(modes) == {2}
    np.testing.assert_allclose(gains["kp"], config["balanceStiffness"])


@pytest.mark.parametrize("mode", [2, 3, 4, 5])
def test_four_real_policy_models_stay_upright(cpu_session_pool, mode):
    states, upright, modes, gains, config = simulate(initial_mode=mode)
    assert_upright(states, upright)
    assert set(modes) == {mode}
    np.testing.assert_allclose(
        gains["kp"], config["balanceStiffness"] if mode == 2 else config["kp"]
    )


def test_loco_walks_in_the_commanded_forward_direction(cpu_session_pool):
    # 幅值轴：按住 W 时指令向 +参数幅值（0.5）爬升，松开静息 0。
    states, upright, _modes, _kps, _config = simulate(speed=0.5, hold_keys=("KeyW",))
    assert_upright(states, upright)
    assert states[-1, 0] - states[0, 0] > 3.0


def test_mode_transitions_keep_balance_and_restore_loco_gains(cpu_session_pool):
    states, upright, modes, gains, config = simulate(
        seconds=12, switches={100: 6, 200: 8, 300: 6, 400: 13}
    )
    assert_upright(states, upright)
    assert set(modes) == {2, 3, 4, 5}
    np.testing.assert_allclose(gains["kp"], config["balanceStiffness"])


def test_rest_releases_position_pd_and_stand_selects_active_balance(cpu_session_pool):
    # Rest 已无独立按键（dev 78c9b7d 收掉 KeyR 映射）：rest 作为 initial 模式
    # 直接覆盖——覆盖的是同一物理事实（rest 松位置 PD），Enter 仍选主动平衡。
    _states, _upright, modes, gains, _config = simulate(initial_mode=0, seconds=0.04)
    assert set(modes) == {0}
    np.testing.assert_array_equal(gains["kp"], np.zeros(29))
    np.testing.assert_array_equal(gains["kd"], np.full(29, 3))
    states, upright, modes, gains, config = simulate(
        initial_mode=0, switches={0: 1}
    )
    assert_upright(states, upright)
    assert set(modes) == {2}
    np.testing.assert_allclose(gains["kp"], config["balanceStiffness"])
