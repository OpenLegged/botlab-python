"""Public display/input validation helpers.

:func:`parse_input_snapshot` validates the physical-input messages a browser
page sends over the display socket (``keys`` / ``gamepad`` / ``touch``), so a
driver accepting equivalent snapshots uses the same strict schema.
"""

from ._runtime._display import DisplayCommandError, parse_input_snapshot

__all__ = ["DisplayCommandError", "parse_input_snapshot"]
