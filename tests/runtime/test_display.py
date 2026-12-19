"""Local display server tests (tier B: needs websockets)."""

import json
import threading
import time
import unittest
from types import SimpleNamespace

import numpy as np  # noqa: E402
from websockets.exceptions import ConnectionClosedError  # noqa: E402
from websockets.sync.client import connect  # noqa: E402

from botlab._runtime import _display  # noqa: E402


class DisplayServerTest(unittest.TestCase):
    def start_server(self, **kwargs):
        server = _display.DisplayServer(
            metadata={"controlHz": 50, "qposDim": 3, "qvelDim": 2}, **kwargs
        )
        server.start()
        self.addCleanup(server.stop)
        return server

    def test_meta_then_state_frames_arrive_in_order(self):
        server = self.start_server()
        with connect(server.url, origin="http://127.0.0.1:5173") as client:
            meta = client.recv(timeout=5)
            self.assertIsInstance(meta, str)
            parsed = json.loads(meta)
            self.assertEqual(parsed["controlHz"], 50)
            self.assertEqual(parsed["qposDim"], 3)

            server.broadcast(
                time_seconds=1.25, qpos=np.array([1.0, 2.0, 3.0], dtype=np.float32),
                qvel=np.array([0.5, -0.5], dtype=np.float32),
            )
            frame = client.recv(timeout=5)
            values = np.frombuffer(frame, dtype="<f4")
            np.testing.assert_allclose(
                values, [1.25, 1.0, 2.0, 3.0, 0.5, -0.5], rtol=0, atol=0
            )

    def test_metrics_and_diagnostics_are_typed_json_messages(self):
        server = self.start_server()
        with connect(server.url) as client:
            client.recv(timeout=5)
            server.update_metrics({"speed": 1.5})
            self.assertEqual(
                json.loads(client.recv(timeout=5)),
                {"type": "metrics", "metrics": {"speed": 1.5}},
            )
            server.update_diagnostics([{"level": "warn", "message": "hot"}])
            self.assertEqual(
                json.loads(client.recv(timeout=5)),
                {
                    "type": "diagnostics",
                    "diagnostics": [{"level": "warn", "message": "hot"}],
                },
            )

    def test_intro_frames_reach_attached_and_later_viewers_replacing_by_type(self):
        server = self.start_server()
        server.publish_intro({"type": "commandNodes", "plans": []})
        server.publish_intro({"type": "readback", "values": {"forward": 0.0}})
        with connect(server.url) as client:
            client.recv(timeout=5)
            self.assertEqual(
                [json.loads(client.recv(timeout=5)) for _ in range(2)],
                [
                    {"type": "commandNodes", "plans": []},
                    {"type": "readback", "values": {"forward": 0.0}},
                ],
            )
            # A changed readback replaces the stored one; viewers attached now
            # hear it once.
            server.publish_intro({"type": "readback", "values": {"forward": 0.5}})
            self.assertEqual(
                json.loads(client.recv(timeout=5)),
                {"type": "readback", "values": {"forward": 0.5}},
            )
            # A page attached while the robot idles still learns the current
            # values: the latest frame of each type, right after meta.
            with connect(server.url) as later:
                later.recv(timeout=5)
                self.assertEqual(
                    [json.loads(later.recv(timeout=5)) for _ in range(2)],
                    [
                        {"type": "commandNodes", "plans": []},
                        {"type": "readback", "values": {"forward": 0.5}},
                    ],
                )

    def test_invalid_output_payloads_fail_before_broadcast(self):
        server = self.start_server()
        with self.assertRaises(ValueError):
            server.update_metrics({"bad": float("nan")})
        with self.assertRaises(ValueError):
            server.update_diagnostics({"not": "a list"})
        with self.assertRaisesRegex(ValueError, "at most 200"):
            server.update_diagnostics([{} for _ in range(201)])
        with self.assertRaisesRegex(ValueError, "text frame exceeds"):
            server.update_diagnostics([{"message": "x" * 65536}])

    def test_port_defaults_to_ephemeral_and_is_exposed(self):
        server = self.start_server()
        self.assertIsInstance(server.port, int)
        self.assertGreater(server.port, 0)

    def test_non_loopback_host_is_refused(self):
        with self.assertRaises(ValueError) as ctx:
            _display.DisplayServer(metadata={}, host="0.0.0.0")
        self.assertIn("127.0.0.1", str(ctx.exception))

    def test_token_path_and_browser_origin_are_required(self):
        server = self.start_server()
        with connect(
            f"ws://127.0.0.1:{server.port}/",
            origin="http://127.0.0.1:5173",
        ) as client:
            with self.assertRaises(Exception):
                client.recv(timeout=1)
        with connect(server.url, origin="https://example.com") as client:
            with self.assertRaises(Exception):
                client.recv(timeout=1)

    def test_an_extra_origin_is_allowed_exactly(self):
        # The hosted BotLab page a `botlab run --native --web-url` run bridges.
        allowed = "https://botlab.enkeebot.com"
        self.assertTrue(_display._allowed_browser_origin(allowed, {allowed}))
        self.assertTrue(_display._allowed_browser_origin("https://BotLab.EnkeeBot.com:443", {allowed}))
        self.assertTrue(_display._allowed_browser_origin("https://botlab.enkeebot.com/", {allowed}))
        # The same origin without it being allowed, another scheme or port, a
        # subdomain, a look-alike, and loopback as always.
        self.assertFalse(_display._allowed_browser_origin(allowed))
        self.assertFalse(_display._allowed_browser_origin(allowed, set()))
        self.assertFalse(_display._allowed_browser_origin("http://botlab.enkeebot.com", {allowed}))
        self.assertFalse(_display._allowed_browser_origin("https://botlab.enkeebot.com:8443", {allowed}))
        self.assertFalse(_display._allowed_browser_origin("https://botlab.enkeebot.com.evil.example", {allowed}))
        self.assertFalse(_display._allowed_browser_origin("https://user@botlab.enkeebot.com", {allowed}))
        self.assertFalse(_display._allowed_browser_origin("https://botlab.enkeebot.com/path", {allowed}))
        self.assertFalse(_display._allowed_browser_origin("https://botlab.enkeebot.com?x=1", {allowed}))
        self.assertFalse(_display._allowed_browser_origin("https://botlab.enkeebot.com:99999", {allowed}))
        self.assertTrue(_display._allowed_browser_origin("http://localhost:5173", {allowed}))
        self.assertTrue(_display._allowed_browser_origin(None, {allowed}))
        self.assertFalse(_display._allowed_browser_origin("https://evil.example", {allowed, "https://other.example"}))

    def test_allowed_origin_from_the_environment_is_validated(self):
        # `botlab run --native --web-url <page>` sets it to that page's origin.
        self.assertEqual(_display._allowed_origins_from_environ({}), frozenset())
        self.assertEqual(
            _display._allowed_origins_from_environ({"BOTLAB_DISPLAY_ALLOWED_ORIGIN": "  "}), frozenset()
        )
        self.assertEqual(
            _display._allowed_origins_from_environ(
                {"BOTLAB_DISPLAY_ALLOWED_ORIGIN": " https://BotLab.EnkeeBot.com:443 "}
            ),
            frozenset({"https://botlab.enkeebot.com"}),
        )
        for bad in (
            "botlab.enkeebot.com", "https://botlab.enkeebot.com/path", "https://botlab.enkeebot.com?x=1",
            "https://botlab.enkeebot.com#f", "https://user@botlab.enkeebot.com", "ftp://botlab.enkeebot.com",
            "https://botlab.enkeebot.com:0", "https://botlab.enkeebot.com:99999",
            "https://a.example,https://b.example", "https://",
        ):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "BOTLAB_DISPLAY_ALLOWED_ORIGIN"):
                _display._allowed_origins_from_environ({"BOTLAB_DISPLAY_ALLOWED_ORIGIN": bad})
        # A malformed value refuses the server outright: the run must not quietly
        # open a page that can never connect.
        with self.assertRaises(ValueError):
            _display.DisplayServer({}, environ={"BOTLAB_DISPLAY_ALLOWED_ORIGIN": "https://x.example/path"})

    def test_the_allowed_hosted_page_is_admitted_and_every_other_stays_out(self):
        server = _display.DisplayServer(
            {"controlHz": 50}, environ={"BOTLAB_DISPLAY_ALLOWED_ORIGIN": "https://botlab.enkeebot.com"}
        )
        server.start()
        self.addCleanup(server.stop)
        with connect(server.url, origin="https://botlab.enkeebot.com") as page:
            self.assertEqual(json.loads(page.recv(timeout=5))["type"], "meta")
        # Loopback pages (the CLI's own editor) and bare clients are admitted as before.
        with connect(server.url, origin="http://127.0.0.1:5173") as loopback_page:
            self.assertEqual(json.loads(loopback_page.recv(timeout=5))["type"], "meta")
        with connect(server.url) as cli_client:
            self.assertEqual(json.loads(cli_client.recv(timeout=5))["type"], "meta")
        for stranger in ("https://evil.example", "http://botlab.enkeebot.com",
                         "https://botlab.enkeebot.com:8443", "https://botlab.enkeebot.com.evil.example"):
            with self.subTest(stranger=stranger), connect(server.url, origin=stranger) as client:
                with self.assertRaises(ConnectionClosedError) as ctx:
                    client.recv(timeout=2)
                self.assertEqual(ctx.exception.rcvd.code, 1008)
        # The allowed page still needs the token path.
        wrong_path = f"ws://127.0.0.1:{server.port}/display/another_token_path_01234"
        with connect(wrong_path, origin="https://botlab.enkeebot.com") as client:
            with self.assertRaises(ConnectionClosedError) as ctx:
                client.recv(timeout=2)
            self.assertEqual(ctx.exception.rcvd.code, 1008)
        self.assertEqual(server.client_count, 0)

    def _wait_for_commands(self, server, count):
        """The handler thread queues each frame after its own recv; collect
        until the expected number arrived rather than racing the thread."""
        commands = []
        deadline = time.monotonic() + 5
        while len(commands) < count and time.monotonic() < deadline:
            commands.extend(server.poll_commands())
            time.sleep(0.005)
        return commands

    def test_browser_commands_are_validated_and_queued(self):
        server = self.start_server()
        pad = {"id": "pad", "index": 0, "connected": True, "axes": [0, -1], "buttons": [{"pressed": True, "value": 1}]}
        with connect(server.url) as client:
            client.recv(timeout=5)
            client.send(json.dumps({"type": "parameter", "name": "gain", "value": 2, "id": 7}))
            client.send(json.dumps({"type": "play", "playing": False}))
            client.send(json.dumps({"type": "reset"}))
            client.send(json.dumps({"type": "reset", "placement": "nearby"}))
            client.send(json.dumps({"type": "keys", "pressed": ["Space", "KeyW", "KeyW"]}))
            client.send(json.dumps({"type": "gamepad", "pads": [pad]}))
            client.send(json.dumps({"type": "touch", "active": True, "pressed": ["turnLeft", "accelerator", "turnLeft"]}))
            client.send(json.dumps({"type": "drag", "bodyID": 1, "force": [0, 0, 5], "point": [0.1, 0.2, 0.3]}))
            client.send(json.dumps({"type": "place", "bodyID": 1, "offset": [0.5, 0, 0]}))
            # The stream keeps flowing after commands; the loop drains later.
            server.update_metrics({"speed": 1})
            self.assertEqual(json.loads(client.recv(timeout=5))["type"], "metrics")
            self.assertEqual(
                self._wait_for_commands(server, 9),
                [
                    {"type": "parameter", "id": 7, "name": "gain", "value": 2.0},
                    {"type": "play", "id": None, "playing": False},
                    {"type": "reset", "id": None, "placement": "initial"},
                    {"type": "reset", "id": None, "placement": "nearby"},
                    {"type": "keys", "id": None, "pressed": ["KeyW", "Space"]},
                    {"type": "gamepad", "id": None, "pads": [
                        {"id": "pad", "index": 0, "connected": True, "axes": [0.0, -1.0],
                         "buttons": [{"pressed": True, "value": 1.0}]},
                    ]},
                    {"type": "touch", "id": None, "active": True, "pressed": ["accelerator", "turnLeft"]},
                    {"type": "drag", "id": None, "bodyID": 1, "force": [0.0, 0.0, 5.0], "point": [0.1, 0.2, 0.3]},
                    {"type": "place", "id": None, "bodyID": 1, "offset": [0.5, 0.0, 0.0]},
                ],
            )
            self.assertEqual(server.poll_commands(), [])
            server.reply(7, True)
            server.reply(None, True)
            server.reply("x", False, ValueError("nope"))
            self.assertEqual(json.loads(client.recv(timeout=5)), {"type": "ack", "id": 7, "ok": True})
            self.assertEqual(
                json.loads(client.recv(timeout=5)),
                {"type": "ack", "id": "x", "ok": False, "error": "nope"},
            )
            self.assertEqual(server.client_count, 1)

    def test_invalid_browser_commands_close_the_stream_with_the_reason(self):
        server = self.start_server()
        cases = (
            ("not allowed", "not valid JSON"),
            ("[]", "JSON object"),
            ('{"type":"nope"}', "unknown command type"),
            ('{"type":"parameter","name":"g"}', "missing fields: value"),
            ('{"type":"parameter","name":"g","value":true}', "must be a number"),
            ('{"type":"parameter","name":"g","value":1,"extra":1}', "unknown fields: extra"),
            ('{"type":"play","playing":"yes"}', "must be a boolean"),
            ('{"type":"keys","pressed":["a", 1]}', "array of key codes"),
            ('{"type":"reset","id":1.5}', "id must be"),
            ('{"type":"reset","placement":"here"}', "reset.placement must be one of initial, nearby"),
            ('{"type":"gamepad","pads":[{"id":"p","index":0,"connected":true,"axes":[0],"buttons":[],"rumble":1}]}', "unknown fields: rumble"),
            ('{"type":"gamepad","pads":[{"id":"p","index":4,"connected":true,"axes":[0],"buttons":[]}]}', "gamepad index 0..3"),
            ('{"type":"gamepad","pads":[{"id":"p","index":0,"connected":true,"axes":[0],"buttons":[{"pressed":1,"value":0}]}]}', "pressed must be a boolean"),
            ('{"type":"gamepad","pads":[{"id":"p","index":0,"connected":true,"axes":[1e999],"buttons":[]}]}', "must be finite"),
            ('{"type":"touch","active":"yes","pressed":[]}', "touch.active must be a boolean"),
            ('{"type":"touch","active":true,"pressed":[1]}', "array of button ids"),
            ('{"type":"drag","bodyID":1,"force":[0,0],"point":[0,0,0]}', "drag.force must be an array of 3 numbers"),
            ('{"type":"drag","bodyID":-1,"force":[0,0,0],"point":[0,0,0]}', "non-negative integer"),
            ('{"type":"place","bodyID":1,"offset":[0,0,1e999]}', "must be finite"),
        )
        for raw, reason in cases:
            with self.subTest(raw=raw):
                with connect(server.url) as client:
                    client.recv(timeout=5)
                    client.send(raw)
                    with self.assertRaises(ConnectionClosedError) as ctx:
                        client.recv(timeout=2)
                    self.assertEqual(ctx.exception.rcvd.code, 1008)
                    self.assertIn(reason, ctx.exception.rcvd.reason)
        self.assertEqual(server.client_count, 0)
        self.assertEqual(server.poll_commands(), [])

    def test_stop_disconnects_clients_and_is_idempotent(self):
        server = self.start_server()
        client = connect(server.url)
        try:
            client.recv(timeout=5)
            server.stop()
            with self.assertRaises(Exception):
                client.recv(timeout=1)
        finally:
            client.close()
        server.stop()
        with self.assertRaises(OSError):
            connect(server.url, close_timeout=1)

    def test_first_frame_is_not_lost_during_initial_message_send(self):
        server = _display.DisplayServer({})
        messages = []
        errors = []
        finished = threading.Event()

        def broadcast():
            try:
                server.broadcast(0.5, np.zeros(1), np.zeros(1))
            except Exception as error:
                errors.append(error)
            finally:
                finished.set()

        worker = threading.Thread(target=broadcast, daemon=True)
        test = self

        class Client:
            request = SimpleNamespace(path=f"/display/{server._token}", headers={})

            def send(self, payload):
                messages.append(payload)
                if isinstance(payload, str):
                    # Model a receiver starting a step before send returns.
                    # Without handshake locking, force that step to finish
                    # before the handler can register this client.
                    worker.start()
                    if not server._lock.locked():
                        test.assertTrue(finished.wait(5))

            def __iter__(self):
                test.assertTrue(finished.wait(5))
                return iter(())

        server._handler(Client())
        worker.join(timeout=5)
        self.assertFalse(worker.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(len(messages), 2)
        self.assertIsInstance(messages[0], str)
        self.assertIsInstance(messages[1], bytes)


if __name__ == "__main__":
    unittest.main()
