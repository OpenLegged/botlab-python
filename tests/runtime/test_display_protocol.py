"""Display socket wire contract, replayed from the fixture BotLab's editor
test replays too (``scripts/sync_botlab_data.py`` mirrors BotLab's
``scripts/fixtures/display-protocol.json`` byte for byte).

The runner writes the meta frame, the ``[t, *qpos, *qvel]`` float32 frames and
the state/stats/ack/metrics text frames the editor parses; the editor writes
the commands parsed here. Pinning the bytes on both sides means neither
implementation can rename a field alone.
"""

import json
import re
import unittest
from pathlib import Path

import numpy as np  # noqa: E402

from botlab._runtime import _display  # noqa: E402

GOLDEN = json.loads(
    (Path(__file__).parents[1] / "fixtures/display-protocol.json").read_text()
)


def _pinned_text_frame(message):
    """What the runner puts on the wire for ``message``."""
    return _display.DisplayServer._text_payload(message)


class DisplayProtocolGoldenTest(unittest.TestCase):
    def test_meta_frame_is_pinned_byte_for_byte(self):
        self.assertEqual(_pinned_text_frame(json.loads(GOLDEN["meta"])), GOLDEN["meta"])

    def test_every_runner_text_frame_round_trips_to_its_pinned_bytes(self):
        for case in GOLDEN["downstream"]:
            with self.subTest(case["name"]):
                self.assertEqual(
                    _pinned_text_frame(json.loads(case["text"])), case["text"]
                )

    def test_state_frame_bytes_are_little_endian_float32(self):
        frame = GOLDEN["frame"]
        sent = []

        class Client:
            def send(self, payload):
                sent.append(payload)

        server = _display.DisplayServer({"project": "Golden", "controlHz": 50})
        server._clients.add(Client())
        server.broadcast(
            time_seconds=0.02,
            qpos=np.array([1.0, -0.5, 0.25], dtype=np.float32),
            qvel=np.array([0.125, 2.0], dtype=np.float32),
        )
        self.assertEqual([payload.hex() for payload in sent], [frame["hex"]])

    def test_actuator_forces_follow_their_frame_as_text(self):
        """The browser never steps in native mode, so its own mj_forward would
        report the forces of a ctrl it never set: the runner sends its own
        right behind each frame."""
        sent = []

        class Client:
            def send(self, payload):
                sent.append(payload)

        server = _display.DisplayServer({"project": "Golden", "controlHz": 50})
        server._clients.add(Client())
        server.broadcast(
            time_seconds=0.02,
            qpos=np.array([1.0], dtype=np.float32),
            qvel=np.array([0.0], dtype=np.float32),
            actuator_force=np.array([12.5, -3.25]),
        )
        self.assertEqual(len(sent), 2)
        self.assertIsInstance(sent[0], bytes)
        self.assertEqual(json.loads(sent[1]), {"type": "actuatorForces", "values": [12.5, -3.25]})
        # Without forces (a paused placement's pose) no text frame follows.
        sent.clear()
        server.broadcast(time_seconds=0.02, qpos=np.array([1.0], dtype=np.float32), qvel=np.array([0.0], dtype=np.float32))
        self.assertEqual(len(sent), 1)

    def test_every_editor_command_parses_to_its_pinned_shape(self):
        for case in GOLDEN["upstream"]:
            if "command" not in case:
                continue
            with self.subTest(case["name"]):
                expected = case.get("normalized", {"id": None, **case["command"]})
                self.assertEqual(_display._parse_command(case["text"]), expected)

    def test_refused_commands_fail_with_their_pinned_reason(self):
        for case in GOLDEN["upstream"]:
            if "error" not in case:
                continue
            with self.subTest(case["name"]):
                # The pinned reason is a literal, not a pattern.
                with self.assertRaisesRegex(
                    _display.DisplayCommandError, rf"^{re.escape(case['error'])}$"
                ):
                    _display._parse_command(case["text"])


if __name__ == "__main__":
    unittest.main()
