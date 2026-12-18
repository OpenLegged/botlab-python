"""Device gateway for hosted HIL: relays opaque HIL v2 frames between the
local coordinator and resident board agents that dial out.

The gateway never parses HIL frames — pairing and byte relay only — so the
inference path inherits no Control-command semantics: no receipts, no retry,
no task table. Native clients use a bearer token in the ``Authorization``
header. An SSH helper uses that header on ``/session/<device>`` to authorize
a single browser origin for that device while the helper stays connected.
Tunnel clients send binary HIL frames from the start. Local native clients
can set arbitrary headers, so both ends of the SSH forward must be trusted.
A relay may also bind a private LAN/USB IPv4 directly: every agent and
coordinator then authenticates with the shared token. An explicit LAN/USB
listener built around a device only serves its built-in device, with a token
in the first browser message instead of a tunnel grant.

What the paired link carries after an agent has answered is the agent's own:
once it confirms a byte pipe (``pipe.open``), every binary WebSocket message
passes each way as it came — unread, whole, never as text — so a page's OMOB
frames ride it with no compression and no delay (``TCP_NODELAY``).

Pairing rules:
- one agent per device ID: a re-registration takes over and closes the old
  agent connection together with its paired coordinator (device restart);
- one coordinator per device: a second coordinator is refused ("device busy");
- either side disappearing closes the other: a coordinator that completes its
  close handshake releases the agent for an immediate redial (close code
  ``LEASE_RELEASE_CLOSE_CODE``), while an abnormal drop leaves the agent on
  its retry-interval backoff.
"""
from __future__ import annotations

import argparse
import ipaddress
import json
import os
import re
import secrets
import sys
import threading
import time
from pathlib import Path

from .protocol import (
    GATEWAY_LOOPBACK_HOSTS,
    LEASE_RELEASE_CLOSE_CODE,
    MAX_FRAME_BYTES,
    HilError,
    is_allowed_gateway_host,
    set_nodelay,
)
from .wsstream import WebSocketStream

RECV_TIMEOUT = 600
AUTH_TIMEOUT = 5
_DIRECT_NETWORKS = tuple(ipaddress.IPv4Network(cidr) for cidr in (
    "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "169.254.0.0/16",
))


def valid_direct_host(host: str) -> bool:
    """Same private LAN and USB link-local IPv4 ranges as the BotLab page."""
    try:
        address = ipaddress.IPv4Address(host)
    except ValueError:
        return False
    return str(address) == host and any(
        address in network and address not in (network.network_address, network.broadcast_address)
        for network in _DIRECT_NETWORKS
    )


def valid_browser_origin(origin: str) -> bool:
    """Accept one serialized HTTPS origin or a loopback HTTP origin."""
    if not isinstance(origin, str):
        return False
    match = re.fullmatch(
        r"(https?)://([a-z0-9.-]{1,253}|\[[a-f0-9:]{2,39}\])(?::([1-9][0-9]{0,4}))?", origin)
    if not match or (match[3] and int(match[3]) > 65535):
        return False
    scheme, host, _ = match.groups()
    if host.startswith("[") or re.fullmatch("[0-9.]+", host):
        try:
            address = ipaddress.ip_address(host.strip("[]"))
        except ValueError:
            return False
        if str(address) != host.strip("[]"):
            return False
        return scheme == "https" or address.is_loopback
    if not all(re.fullmatch("[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", label)
               for label in host.split(".")):
        return False
    return scheme == "https" or host == "localhost"


def _parse_path(path: str) -> tuple[str, str] | None:
    if not path.startswith("/"):
        return None
    parts = path.split("/")
    if len(parts) != 3 or parts[1] not in ("agent", "device", "session") or not parts[2]:
        return None
    return parts[1], parts[2]


class _Agent:
    def __init__(self, websocket):
        self.websocket = websocket
        self.host = None
        self.closed = threading.Event()


class _Grant:
    """One device and origin, shared only by identical authorizations."""

    def __init__(self):
        self.owners = 0
        self.hosts = set()


class _LocalStream(WebSocketStream):
    """A revoked grant invalidates both WebSocket and partially read stream data."""

    def __init__(self, websocket, grant, stopped):
        super().__init__(websocket)
        self.grant = grant
        self.stopped = stopped

    def check_lease(self):
        """Reject messages already queued by a protocol reader when the grant ended."""
        if self.stopped.is_set() or (self.grant is not None and not self.grant.owners):
            raise OSError("gateway session ended")

    def recv(self, bufsize):
        self.check_lease()
        data = super().recv(bufsize)
        self.check_lease()  # The grant may have ended while recv was blocked.
        return data

    def sendall(self, data):
        self.check_lease()
        if len(data) > MAX_FRAME_BYTES:
            raise OSError("gateway frame exceeds the frame limit")
        super().sendall(data)


class Gateway:
    """Pair with resident agents or one built-in (device_id, serve_stream) handler."""

    def __init__(self, token: str, timing_path: str | None = None, *, local=None, direct=False):
        if direct:
            if local is None:
                raise HilError("Direct access requires a built-in device")
            if not isinstance(token, str) or not re.fullmatch(r"[!-~]{16,512}", token):
                raise HilError("Direct gateway token must be 16–512 printable ASCII characters without spaces")
        if local is not None:
            device_id, serve = local
            if not isinstance(device_id, str) or not device_id or not callable(serve):
                raise HilError("a built-in gateway device is (device id, serve_stream callable)")
        self.timing = open(timing_path, "a", encoding="utf-8") if timing_path else None
        self.timing_lock = threading.Lock()
        self.direct = direct
        self.token = token
        self.lock = threading.Lock()
        self.agents: dict[str, _Agent] = {}
        self.grants: dict[tuple[str, str], _Grant] = {}
        self.local = local
        if local is not None:
            self.agents[local[0]] = _Agent(None)  # Permanent registration, same pairing lock.

    def _forward(self, peer, message, direction):
        if self.timing is None:
            peer.send(message)
            return
        rx = time.time()
        peer.send(message)
        # A diagnostic write failure must not sever an active control connection.
        record = {"dir": direction, "bytes": len(message), "rx": rx, "done": time.time()}
        with self.timing_lock:
            if self.timing is None:
                return
            try:
                self.timing.write(json.dumps(record) + "\n")
                self.timing.flush()
            except OSError:
                self._stop_timing()

    def _stop_timing(self):
        log, self.timing = self.timing, None
        if log is not None:
            try:
                log.close()
            except OSError:
                pass

    # -- websockets.sync.server plumbing -----------------------------------

    def handler(self, websocket):
        # Small frames — an OMOB STATE, a COMMAND — leave as they are written,
        # not coalesced behind an acknowledgment. Text frames stay forbidden.
        set_nodelay(websocket)
        route = _parse_path(websocket.request.path)
        if route is None:
            websocket.close(1008, "unknown gateway path")
            return
        channel, device = route
        if self.direct and (channel != "device" or device != self.local[0]):
            websocket.close(1008, "unknown gateway path")
            return
        headers = websocket.request.headers.get_all("Authorization")
        origins = websocket.request.headers.get_all("Origin")
        if len(origins) > 1 or (origins and not valid_browser_origin(origins[0])):
            websocket.close(1008, "invalid browser origin")
            return
        if channel == "device" and not headers and self.local is None:
            # Standalone relays accept browser and native coordinator authentication.
            if self._frame_auth(websocket):
                self._device(websocket, device)
            return
        if channel == "device" and not headers:
            if not origins:
                websocket.close(1008, "invalid browser origin")
            elif not self.direct:
                self._device(websocket, device, origin=origins[0])
            elif self._authenticate_browser(websocket):
                self._device(websocket, device)
            return
        if len(headers) != 1 or not secrets.compare_digest(
                headers[0].encode("utf-8", "surrogatepass"), f"Bearer {self.token}".encode()):
            websocket.close(1008, "invalid gateway token")
            return
        if self.local is not None and (device != self.local[0] or channel == "agent"):
            websocket.close(1008, "unknown device" if device != self.local[0] else "agent registration disabled")
            return
        if channel == "session":
            self._session(websocket, device)
        elif channel == "agent":
            self._agent(websocket, device)
        else:
            self._device(websocket, device)

    def _frame_auth(self, websocket) -> bool:
        """Authenticate a header-less client (the browser) with one text frame.

        The frame is gateway control traffic, not an HIL frame — the relay
        itself still never parses HIL traffic, and any text frame after
        authentication remains a protocol error exactly as before.
        """
        try:
            message = websocket.recv(timeout=AUTH_TIMEOUT)
        except TimeoutError:
            websocket.close(1008, "gateway authentication timeout")
            return False
        except Exception:
            return False
        token = None
        if isinstance(message, str):
            try:
                frame = json.loads(message)
            except ValueError:
                frame = None
            if isinstance(frame, dict) and frame.get("type") == "gateway-auth" \
                    and isinstance(frame.get("token"), str):
                token = frame["token"]
        if token is None or not secrets.compare_digest(
                token.encode("utf-8"), self.token.encode("utf-8")):
            websocket.close(1008, "invalid gateway token")
            return False
        return True

    def _authenticate_browser(self, websocket) -> bool:
        """Consume only BotLab's gateway-auth text message, before claiming the device."""
        try:
            raw = websocket.recv(timeout=AUTH_TIMEOUT)
        except TimeoutError:
            websocket.close(1008, "gateway token timeout")
            return False
        except Exception:
            return False
        if isinstance(raw, str) and len(raw) <= 2048:
            try:
                auth = json.loads(raw)
            except (ValueError, RecursionError):
                auth = None
            if (isinstance(auth, dict) and auth.keys() == {"type", "token"}
                    and auth["type"] == "gateway-auth" and isinstance(auth["token"], str)
                    and auth["token"].isascii() and secrets.compare_digest(auth["token"], self.token)):
                return True
        websocket.close(1008, "invalid gateway token")
        return False

    def _session(self, websocket, device: str) -> None:
        try:
            origin = websocket.recv(timeout=AUTH_TIMEOUT)
        except TimeoutError:
            websocket.close(1008, "gateway authentication timeout")
            return
        except Exception:
            return
        if not valid_browser_origin(origin):
            websocket.close(1008, "invalid browser origin")
            return
        key = device, origin
        with self.lock:
            grant = self.grants.setdefault(key, _Grant())
            grant.owners += 1
        try:
            websocket.send("ready")
            websocket.recv()  # only ping/pong and close are allowed after registration
        except Exception:
            return
        finally:
            with self.lock:
                grant.owners -= 1
                if not grant.owners:
                    del self.grants[key]
                hosts = tuple(grant.hosts) if not grant.owners else ()
            for host in hosts:
                host.close(1008, "gateway session ended")
        websocket.close(1008, "unexpected session data")

    # -- registration -------------------------------------------------------

    def _agent(self, websocket, device):
        agent = _Agent(websocket)
        with self.lock:
            previous = self.agents.get(device)
            if previous is not None and not previous.closed.is_set():
                # Device restart or redeploy: the new resident agent wins and
                # the displaced pairing dies with it.
                previous.closed.set()
                previous.websocket.close(1012, "device re-registered")
            self.agents[device] = agent
        try:
            while not agent.closed.is_set():
                try:
                    message = websocket.recv(timeout=RECV_TIMEOUT)
                except TimeoutError:
                    continue
                except Exception:
                    break
                if isinstance(message, str):
                    websocket.close(1008, "binary frames required")
                    break
                with self.lock:
                    host = agent.host
                if host is None:
                    # Coordinators speak first (hello); unsolicited agent
                    # traffic before pairing violates the contract.
                    websocket.close(1008, "agent spoke before pairing")
                    break
                try:
                    self._forward(host, message, "down")
                except Exception:
                    break
        finally:
            with self.lock:
                if self.agents.get(device) is agent:
                    del self.agents[device]
            agent.closed.set()
            host = agent.host
            if host is not None:
                host.close(1011, "device agent disconnected")

    def _device(self, websocket, device, *, origin: str | None = None):
        # Imported as late as `serve` in make_server(): the module stays importable
        # without the websockets extra.
        from websockets.exceptions import ConnectionClosedOK

        # Resolve an origin grant and claim the device atomically with
        # respect to revocation. Never close a client while holding this lock.
        error = None
        with self.lock:
            grant = self.grants.get((device, origin)) if origin is not None else None
            agent = self.agents.get(device)
            if origin is not None and grant is None:
                error = "browser session unavailable"
            elif agent is None or agent.closed.is_set():
                error = "unknown device"
            elif agent.host is not None:
                error = "device busy"
            else:
                agent.host = websocket
                if grant is not None:
                    grant.hosts.add(websocket)
        if error:
            websocket.close(1008, error)
            return
        released = False
        try:
            if self.local is not None:
                try:
                    self.local[1](_LocalStream(websocket, grant, agent.closed))
                except (OSError, EOFError, HilError):
                    pass  # The local session ended. Its callback owns AgentState cleanup.
                return
            while not agent.closed.is_set():
                try:
                    message = websocket.recv(timeout=RECV_TIMEOUT)
                except TimeoutError:
                    continue
                except ConnectionClosedOK:
                    # A completed close handshake is a deliberate disconnect;
                    # the agent should redial now, not back off.
                    released = True
                    break
                except Exception:
                    break
                if grant is not None and not grant.owners:
                    break  # discard a queued frame after revocation
                if isinstance(message, str):
                    websocket.close(1008, "binary frames required")
                    break
                try:
                    self._forward(agent.websocket, message, "up")
                except Exception:
                    break
        finally:
            # A leaving coordinator still ends the device link — the HIL lease
            # is per agent connection, exactly like the TCP transport. A clean
            # goodbye asks the agent to redial at once; anything abnormal
            # leaves the agent its retry-interval backoff.
            with self.lock:
                if grant is not None:
                    grant.hosts.discard(websocket)
                agent.host = None
                if self.local is None:
                    agent.closed.set()
            websocket.close()
            if self.local is None:
                agent.websocket.close(
                    LEASE_RELEASE_CLOSE_CODE if released else 1011,
                    "coordinator disconnected")


class _LocalServer:
    """Also close idle /session and pre-pipe /device handlers on websockets 16."""

    def __init__(self, gateway, bind):
        self.gateway = gateway
        self.stopped = gateway.agents[gateway.local[0]].closed
        self.connections = set()
        self.started = False
        self.server = bind(self._handle)
        self.socket = self.server.socket

    def _handle(self, websocket):
        with self.gateway.lock:
            self.connections.add(websocket)
        try:
            if self.stopped.is_set():
                websocket.close(1001, "gateway stopping")
            else:
                self.gateway.handler(websocket)
        finally:
            with self.gateway.lock:
                self.connections.discard(websocket)

    def serve_forever(self):
        with self.gateway.lock:
            if self.stopped.is_set():
                return
            self.started = True
        self.server.serve_forever()

    def shutdown(self):
        with self.gateway.lock:
            if self.stopped.is_set():
                return
            self.stopped.set()
            connections = tuple(self.connections)
        if not self.started:
            # websockets 17 shutdown waits for serve_forever to exit, even
            # if the simulation failed before the server could start.
            self.socket.close()
            return
        for websocket in connections:
            websocket.close(1001, "gateway stopping")
        self.server.shutdown()


def make_server(gateway: Gateway, host: str, port: int):
    """Bind loopback, or a private LAN/USB IPv4 for a listener that checks its token.

    A built-in device exposed directly (``direct=True``) only accepts the
    page's LAN/USB ranges. A standalone relay — every agent and coordinator
    authenticates with the shared token — also takes any private LAN/USB IPv4
    that ``botlab-hil-gateway --host`` admits, so a board link needs no tunnel.
    """
    if gateway.direct:
        if not valid_direct_host(host):
            raise HilError("Direct gateway requires a private LAN or USB IPv4 address")
    elif host not in GATEWAY_LOOPBACK_HOSTS and not is_allowed_gateway_host(host):
        raise HilError("Gateway requires a loopback or private LAN/USB IPv4 address; "
                       "use SSH forwarding for other remote clients")
    try:
        from .._websocket import serve
    except ImportError as exc:
        raise HilError('The gateway needs websockets. Install botlab-python[gateway]') from exc

    def bind(handler):
        return serve(handler, host, port, max_size=MAX_FRAME_BYTES, compression=None,
                     ping_interval=20, ping_timeout=20)

    return _LocalServer(gateway, bind) if gateway.local is not None else bind(gateway.handler)


GATEWAY_UNIT = "botlab-hil-gateway.service"
PING_INTERVAL = 20
PING_TIMEOUT = 20


def serve_gateway(gateway: Gateway, host: str, port: int):
    """Listen for agents and coordinators on ``ws://host:port``, relaying for ``gateway``.

    One binary message is one frame and may fill the whole 48 MiB budget — an
    OMOB camera SENSOR, a tensor section — so none is compressed on the way and
    nothing is re-encoded or cut; the handler turns Nagle off on each live
    socket. ``websockets`` is imported here: the module stays importable
    without the gateway extra.
    """
    from websockets.sync.server import serve

    return serve(gateway.handler, host, port,
                 max_size=MAX_FRAME_BYTES, compression=None,
                 ping_interval=PING_INTERVAL, ping_timeout=PING_TIMEOUT)


def _install(options) -> int:
    """Install the gateway as a systemd user service with a pinned token.

    A service must not generate a fresh random token per restart — that would
    silently invalidate every enrolled agent — so the token is pinned from
    BOTLAB_HIL_GATEWAY_TOKEN or an interactive prompt into a 0600 env file.
    """
    import getpass

    from .service import check_env_token, install_service

    token = check_env_token("BOTLAB_HIL_GATEWAY_TOKEN",
                            os.environ.get("BOTLAB_HIL_GATEWAY_TOKEN")
                            or getpass.getpass("Gateway token to pin: "))
    exec_argv = [sys.executable, "-m", "botlab.hil.gateway",
                 "--host", options.host, "--port", str(options.port)]
    try:
        summary = install_service(
            GATEWAY_UNIT, "BotLab HIL device gateway",
            exec_argv, Path.home() / ".config/botlab/gateway-token.env",
            {"BOTLAB_HIL_GATEWAY_TOKEN": token}, enable_linger=options.enable_linger)
    except HilError as exc:
        print(f"botlab-hil-gateway install: {exc}", file=sys.stderr)
        return 1
    print(f"Installed {summary['unit']} with a pinned token ({summary['env_file']}, 0600)")
    print(f"  unit:  {summary['unit_file']}")
    print(f"  starts at login; logs: journalctl --user -u {summary['unit']} -f")
    if summary["autostart"]:
        print("  autostart at boot: yes (lingering enabled)")
    else:
        print("  autostart at boot: no — a user service only starts at login.")
        print("  to start at boot without a login, run: sudo loginctl enable-linger $USER")
    return 0 if summary["linger_error"] is None else 1


def _uninstall(options) -> int:
    from .service import uninstall_service

    try:
        summary = uninstall_service(GATEWAY_UNIT, Path.home() / ".config/botlab/gateway-token.env")
    except HilError as exc:
        print(f"botlab-hil-gateway uninstall: {exc}", file=sys.stderr)
        return 1
    print(f"Removed {summary['unit']} and {summary['env_file']}")
    return 0


def _validate_gateway_host(host: str) -> str:
    if not is_allowed_gateway_host(host):
        raise HilError(
            f"Gateway host {host!r} must be loopback (127.0.0.1/localhost/::1) "
            "or a private LAN/USB IPv4 address (e.g. 10.42.0.102, 192.168.x.x)"
        )
    return host


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] in (["install"], ["uninstall"]):
        install = argv[0] == "install"
        parser = argparse.ArgumentParser(
            description=("Install" if install else "Remove")
                      + " the gateway as a systemd user service with a pinned token")
        parser.add_argument("--host", default="127.0.0.1",
                            help="loopback or private LAN/USB IPv4 bind address")
        parser.add_argument("--port", type=int, default=50060)
        if install:
            parser.add_argument("--enable-linger", action="store_true",
                                help="also enable user lingering so the service starts at "
                                     "boot without a login (may need sudo)")
        options = parser.parse_args(argv[1:])
        if install:
            try:
                _validate_gateway_host(options.host)
            except HilError as exc:
                parser.error(str(exc))
        return (_install if install else _uninstall)(options)
    parser = argparse.ArgumentParser(
        description="Relay HIL device traffic for board agents dialing out")
    parser.add_argument("--host", default="127.0.0.1",
                        help="loopback or private LAN/USB IPv4 bind address")
    parser.add_argument("--port", type=int, default=50060)
    parser.add_argument("--print-token", action="store_true",
                        help="print the shared token at startup (operator channel only)")
    options = parser.parse_args(argv)
    try:
        _validate_gateway_host(options.host)
    except HilError as exc:
        parser.error(str(exc))
    token = os.environ.get("BOTLAB_HIL_GATEWAY_TOKEN") or secrets.token_urlsafe(32)
    from .protocol import TIMING

    timing_path = os.environ.get("BOTLAB_HIL_GATEWAY_TIMING_FILE") if TIMING else None
    try:
        gateway = Gateway(token, timing_path)
    except OSError as error:
        print(f"Cannot open gateway timing log: {error}", file=sys.stderr)
        return 2
    try:
        server = make_server(gateway, options.host, options.port)
    except OSError as error:
        gateway._stop_timing()
        print(f"Gateway cannot listen on {options.host}:{options.port}: {error}", file=sys.stderr)
        return 2
    port = server.socket.getsockname()[1]
    host = f"[{options.host}]" if ":" in options.host else options.host
    print(f"BotLab HIL gateway: ws://{host}:{port}", file=sys.stderr, flush=True)
    print(f"Agent enrollment: botlab-agent connect --gateway ws://{host}:{port} "
          f"--device <id>", file=sys.stderr, flush=True)
    if options.print_token:
        print(f"Token: {token}", file=sys.stderr, flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        with gateway.timing_lock:
            gateway._stop_timing()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "valid_browser_origin", "valid_direct_host",
    "RECV_TIMEOUT",
    "AUTH_TIMEOUT",
    "Gateway",
    "make_server",
    "GATEWAY_UNIT",
    "main",
]
