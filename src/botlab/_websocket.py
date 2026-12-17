"""Keep the synchronous WebSocket limits on the Python 3.8/3.9 runtime."""

import inspect
import os
import threading
import time
import weakref

from websockets.exceptions import ConnectionClosed


def start_keepalive(websocket, interval=20, timeout=20):
    """websockets 13.1 handles Pong frames but doesn't schedule Ping frames."""
    stopped = threading.Event()

    def run():
        delay = interval
        try:
            while not stopped.wait(delay):
                started = time.monotonic()
                if not websocket.ping().wait(timeout):
                    if not stopped.is_set():
                        websocket.close(1011, "keepalive ping timeout")
                    return
                delay = max(0, interval - (time.monotonic() - started))
        except ConnectionClosed:
            pass

    threading.Thread(target=run, name="botlab-ws-keepalive", daemon=True).start()
    return stopped


def serve(handler, host, port, **options):
    """Use native flow control and keepalive whenever available."""
    from websockets.sync.server import serve as _serve

    parameters = inspect.signature(_serve).parameters
    if "max_queue" not in parameters:
        # 13.1 waits for recv() to fetch each message before reading another.
        # A revoked or refused peer can leave an unread message in front of
        # the Close reply. Bound teardown below the gateway's 5s RPC timeout.
        options.pop("max_queue", None)
        options.setdefault("close_timeout", 1)
    if "ping_interval" in parameters:
        handle = handler
    else:
        interval = options.pop("ping_interval", 20)
        timeout = options.pop("ping_timeout", 20)

        def handle(websocket):
            stopped = start_keepalive(websocket, interval, timeout)
            try:
                handler(websocket)
            finally:
                stopped.set()

    server = _serve(handle, host, port, **options)
    # Both 13.1 and 16.x leave a POSIX wakeup pipe open after shutdown.
    # Wait for serve_forever to release the server before closing the pipe.
    # Newer versions manage a socket pair themselves.
    for name in ("shutdown_watcher", "shutdown_notifier"):
        descriptor = getattr(server, name, None)
        if isinstance(descriptor, int):
            weakref.finalize(server, os.close, descriptor)
    return server
