"""One control period, independent of the owner of the physics clock.

``LocalRuntimeSession.compute_control`` evaluates exactly one control step
of the registered controller and hands back what it produced; who supplies
the observation snapshot, who resets and who steps the physics is the
caller's business. The local runner and :func:`botlab.open_headless` drive
their own MuJoCo through the same call; a hardware-in-the-loop adapter, a
replay or a remote simulator drive theirs.

.. code-block:: python

    with open_headless(project) as run:
        session = run.session
        result = session.compute_control(ControllerInput(
            index=step,
            fill_observations=fill_from_snapshot,   # fills session.observation_bindings()
            last_action=previous.action,
            parameters={"gain": 1.5},                # overrides for this call only
            commands=[{"type": "keys", "pressed": ["KeyW"]}],
            reset=apply_reset_and_return_start_time,  # optional
        ))
        apply(result.control, result.substep_pd)    # the caller's physics

``ControllerInput`` and ``ControllerOutput`` are the public contract:
``botlab`` exports both.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

from ._compat import SLOTS

if TYPE_CHECKING:
    import numpy as np

    from .sdk._runtime_types import Frame

#: Required ControllerAction columns of a substep PD buffer, by their JSON name.
PD_COLUMNS = {
    "target": "target",
    "kps": "kps",
    "kds": "kds",
    "effortMin": "effort_min",
    "effortMax": "effort_max",
    "ctrlIndices": "ctrl_indices",
    "qposIndices": "qpos_indices",
    "qvelIndices": "qvel_indices",
}


def _vector(values):
    return values.tolist() if hasattr(values, "tolist") else list(values)


class ObservationFrame(Protocol):
    """The raw state a custom controller's step reads besides its bound
    observation nodes: the arrays a snapshot producer returns from
    ``ControllerInput.fill_observations``.

    ``qpos`` / ``qvel`` are the complete model vectors; ``ctrl`` and
    ``actuator_force`` the actuator-width buffers; ``time`` the simulation
    time of the snapshot.
    """

    qpos: Sequence[float]
    qvel: Sequence[float]
    ctrl: Sequence[float]
    actuator_force: Sequence[float]
    time: float


@dataclass(frozen=True, **SLOTS)
class ControllerInput:
    """Input to a single synchronous controller evaluation.

    ``index`` is the control step's index and ``fill_observations`` the
    observation producer: called with the previous action (``None`` before the
    first step) and the parameter reader, it fills the session's observation
    bindings (``LocalRuntimeSession.observation_bindings``) from one snapshot
    and returns the raw state for callback controllers
    (:class:`ObservationFrame`; a plan controller's snapshot may return
    ``None``). It is called again after an explicit reset, never after a
    physics step.

    ``parameters`` (``{name: value}``) and ``commands`` (the presentation
    page's physical-input messages — ``{"type": "keys", "pressed": [...]}`` /
    ``gamepad`` / ``touch``, at most one of each; validated like the display
    socket, a bad sample fails the call) override the persistent state for
    this call only. ``reset(reason, spec)``, if given, applies a reset the
    controller asks for and returns the new start time (the step is then
    rebuilt from the reset state before it returns); without it the session's
    own physics applies the reset.
    """

    index: int
    fill_observations: Callable[..., ObservationFrame | None]
    last_action: np.ndarray | dict | None = None
    parameters: Mapping[str, float] | None = None
    commands: Sequence[Mapping] | None = None
    reset: Callable[[str, dict | None], float | None] | None = None


@dataclass(frozen=True, **SLOTS)
class ControllerOutput:
    """What one control step produced, before physics advances.

    Apply ``control`` (the raw ctrl vector, model width) once, if it is not
    ``None``. A ``substep_pd`` buffer, when present, takes priority at its
    absolute actuator indices on every physics substep of the period.
    ``action`` is the policy action to feed back as the next step's
    ``last_action`` — a float32 array, or ``{robot_id: array}`` for a
    controller group; custom controllers have none. Consume the buffers
    before the next call: they are the live ones of the step.

    ``metrics`` is what the controller published most recently with
    ``sim.metrics.update()`` (it persists across steps until a reset),
    ``decisions`` the state of every ``state_machine`` node after the step,
    and ``scene_events`` what the step emitted with ``sim.emit_scene()``.
    ``readback`` is the command values the policies just saw, by parameter
    name: a dict of this step alone, empty when the registered plans own no
    command node. ``claimed_keys`` are the sorted ``KeyboardEvent.code``
    values the page must claim and forward — the keys the plans'
    ``user_input()`` nodes declare (normalized like ``key_pressed()`` codes)
    plus the keys a Python controller asked ``key_pressed()`` about.
    ``calls`` and ``inference_ms`` count this step's ONNX runs and time the
    last one.
    """

    frame: Frame
    action: np.ndarray | dict | None
    control: Sequence[float] | None
    substep_pd: dict | None
    completed: bool = False
    metrics: dict = field(default_factory=dict)
    decisions: list[dict] = field(default_factory=list)
    scene_events: list[dict] = field(default_factory=list)
    calls: int = 0
    inference_ms: float = 0.0
    readback: dict = field(default_factory=dict)
    claimed_keys: list[str] = field(default_factory=list)

    def action_buffers(self) -> dict:
        """The JSON form of the step's control (BotLab's ControllerAction):
        ``{"ctrl": [...]}`` and/or ``{"substepPd": {...}}`` keyed by the
        columns of :data:`PD_COLUMNS`, plus ``tauFf`` for feedforward PD.
        A passive step still reports one
        frame with an empty control vector."""
        output = {}
        if self.control is not None:
            output["ctrl"] = _vector(self.control)
        if self.substep_pd is not None and len(self.substep_pd["target"]):
            output["substepPd"] = {
                name: _vector(self.substep_pd[key]) for name, key in PD_COLUMNS.items()
            }
            if "tau_ff" in self.substep_pd:
                output["substepPd"]["tauFf"] = _vector(self.substep_pd["tau_ff"])
        return output or {"ctrl": []}
