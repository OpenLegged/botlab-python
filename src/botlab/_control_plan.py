"""Export the existing static graph envelope independently of a browser site."""

from ._errors import BotLabError
from ._project import LoadedProject
from ._release import _compiled_plan


def export_control_plan(project: LoadedProject) -> bytes:
    """Return the same UTF-8 document as compiled.json, with external resources."""
    artifact = _compiled_plan(project)
    if artifact is None:
        raise BotLabError(
            "A static control plan cannot run scene effects, compute(), Signal.action(modify=...) "
            "or a custom Controller.step(). Use the source project instead."
        )
    return artifact[1]
