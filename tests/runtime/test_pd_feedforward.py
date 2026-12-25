"""Optional feedforward in SDK plans, runtime state and the substep checks."""

import numpy as np
import pytest

from botlab import PolicyController, Robot, _host, constant
from botlab._runtime import _checks, _tape
from botlab._runtime._processors._pd import PDProcessor


@pytest.fixture
def robot():
    _host.begin_project_declaration(lambda _: None)
    try:
        yield Robot("assets/robot.xml", config={
            "actionDimension": 2, "jointQposOffset": 0, "jointQvelOffset": 0,
        })
    finally:
        _host.end_project_declaration()


def pd_config(robot, **options):
    plan = PolicyController(robot, target=constant([1, 2]).action(), **options).plan
    return next(node["data"] for node in plan["nodes"] if node["type"] == "proc-pd")


def test_feedforward_is_opt_in_and_dynamic_slots_follow_the_gains(robot):
    old = pd_config(robot)
    assert old["pdType"] == "position" and "tauFf" not in old and "tauFfInputSlot" not in old
    assert pd_config(robot, tau_ff=None) == old
    assert pd_config(robot, tau_ff=0) == {**old, "pdType": "position-feedforward", "tauFf": [0, 0]}
    assert pd_config(robot, tau_ff=-1.5)["tauFf"] == [-1.5, -1.5]
    assert pd_config(robot, tau_ff=[-1, 2])["tauFf"] == [-1, 2]
    torque = constant([-2, 1])
    assert pd_config(robot, tau_ff=torque)["tauFfInputSlot"] == 3
    dynamic = pd_config(robot, kp=constant([1, 2]), kd=constant([3, 4]), tau_ff=torque)
    assert "tauFf" not in dynamic
    assert [dynamic[key + "InputSlot"] for key in ("kps", "kds", "tauFf")] == [3, 4, 5]
    with pytest.raises(ValueError, match="tau_ff"):
        PolicyController(robot, control=constant([1, 2]).action(), tau_ff=0)
    for value in (np.nan, [1], [1, np.inf]):
        with pytest.raises(ValueError, match="tau_ff"):
            pd_config(robot, tau_ff=value)


CONFIG = dict(pdType="position-feedforward", kps=[12, 8], kds=[1, 2], effortLimit=[10, 10])


@pytest.mark.parametrize("options", [
    {}, {"tauFf": [1]}, {"tauFf": [0, np.inf]}, {"tauFf": [0, 1e50]}, {"tauFf": [True, 1]},
    {"tauFf": [1, -1], "tauFfInputSlot": 3},
    {"pdType": "position", "tauFf": [1, 2]}, {"pdType": "effort", "tauFfInputSlot": 3},
    {"tauFfInputSlot": 2}, {"tauFfInputSlot": 4}, {"tauFfInputSlot": 3, "kdsInputSlot": 3},
])
def test_invalid_feedforward_plan_fails_on_init(options):
    with pytest.raises(ValueError, match="tauFf"):
        PDProcessor().init({**CONFIG, **options}, [2] * 4)


def test_bad_feedforward_does_not_partially_update_dynamic_inputs():
    plan = dict(CONFIG, kpsInputSlot=3, tauFfInputSlot=4)
    pd = PDProcessor()
    with pytest.raises(ValueError, match="tauFfInputSlot"):
        pd.init(plan, [2, 2, 2, 2, 1])
    pd.init(plan, [2] * 5)
    view = pd.get_substep_pd()
    inputs = np.array([[1, 1], [0, 0], [0, 0], [12, 8], [-4, 5]], dtype=np.float32)
    pd.compute(inputs)
    np.testing.assert_array_equal(pd.output_buffers[0], [8, 10])
    inputs[3, 0] = 1
    inputs[4, 0] = np.nan
    with pytest.raises(ValueError, match="tauFf"):
        pd.compute(inputs)
    np.testing.assert_array_equal(view["tau_ff"], [-4, 5])
    np.testing.assert_array_equal(view["kps"], [12, 8])
    pd.reset()
    np.testing.assert_array_equal(view["tau_ff"], [0, 0])


def test_pd_check_covers_the_sixth_row_in_both_implementations(monkeypatch):
    indices = np.arange(2, dtype=np.int64)
    frame = np.zeros((6, 2), dtype=np.float64)
    frame[5, 1] = np.nan
    check = _checks.pd_check()
    monkeypatch.setattr(_tape, "kernel", lambda: None)
    for function in (check, _checks.pd_check()):
        args = (indices, indices, indices, 2, 2, 2)
        assert function(frame[:5], *args) == 0
        assert function(frame, *args) == (_checks.PD_NONFINITE << 56) | (5 << 48) | 1
