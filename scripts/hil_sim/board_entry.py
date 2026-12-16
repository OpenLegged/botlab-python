"""PID 1 of the simulated board: sshd + gateway + resident agent.

Mirrors the production layout on the real board: the gateway binds the board
loopback only, the resident agent dials it over loopback, and the coordinator
reaches the gateway through an SSH local forward into this container's sshd.
botlab-python itself is bind-mounted read-only at /opt/botlab-src, so the
image never needs rebuilding for code changes.

The agent root lives under the work volume; its legacy model cache persists
there between runs. PIDs land in run/pids.json for the harness.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

SSHD_CONFIG = """\
Port {ssh_port}
ListenAddress 0.0.0.0
HostKey /etc/ssh/ssh_host_ed25519_key
PermitRootLogin prohibit-password
PubkeyAuthentication yes
AuthorizedKeysFile /etc/ssh/authorized_keys
PasswordAuthentication no
KbdInteractiveAuthentication no
UsePAM no
AllowTcpForwarding yes
AllowAgentForwarding no
X11Forwarding no
PermitTunnel no
ClientAliveInterval 30
ClientAliveCountMax 3
PidFile {run}/sshd.pid
LogLevel INFO
"""


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, required=True, help="volume for logs, pids and the agent root")
    parser.add_argument("--device", default="rdk-sim")
    parser.add_argument("--gateway-port", type=int, default=50060)
    parser.add_argument("--ssh-port", type=int, default=22)
    parser.add_argument("--agent-arg", action="append", default=[],
                        help="extra botlab-agent connect argument (repeatable)")
    options = parser.parse_args()
    work = options.work.resolve()
    run, logs, root = (work / name for name in ("run", "logs", "root"))
    for directory in (run, logs, root):
        directory.mkdir(parents=True, exist_ok=True)
    os.makedirs("/run/sshd", exist_ok=True)
    if not Path("/etc/ssh/ssh_host_ed25519_key").exists():
        subprocess.run(["ssh-keygen", "-A"], check=True, stdout=subprocess.DEVNULL)
    # sshd refuses authorized_keys owned by anybody but root: the work volume
    # carries the host uid, so copy it into place.
    shutil.copyfile(work / "ssh/authorized_keys", "/etc/ssh/authorized_keys")
    os.chmod("/etc/ssh/authorized_keys", 0o644)
    (run / "sshd_config").write_text(SSHD_CONFIG.format(ssh_port=options.ssh_port, run=run))
    gateway_env = dict(os.environ, PYTHONPATH="/opt/botlab-src")
    agent_env = dict(os.environ, PYTHONPATH="/opt/botlab-src")
    children = {}

    def spawn(name, argv, env, append=False):
        log = open(logs / f"{name}.log", "a" if append else "w")
        child = subprocess.Popen(argv, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log)
        children[name] = child
        return child

    try:
        spawn("sshd", ["/usr/sbin/sshd", "-D", "-f", str(run / "sshd_config"), "-E", str(logs / "sshd.log")],
              dict(os.environ))
        spawn("gateway", [sys.executable, "-m", "botlab.hil.gateway", "--host", "127.0.0.1",
                          "--port", str(options.gateway_port), "--print-token"], gateway_env)
        spawn("agent", [sys.executable, "-m", "botlab.hil.agent", "connect", "--device", options.device,
                        "--gateway", f"ws://127.0.0.1:{options.gateway_port}", "--root", str(root),
                        "--retry-interval", "1", *options.agent_arg], agent_env)
        (run / "pids.json").write_text(json.dumps({name: child.pid for name, child in children.items()}))
        print(f"board: sshd={children['sshd'].pid} gateway={children['gateway'].pid} "
              f"agent={children['agent'].pid}", flush=True)
        while True:
            for name, child in children.items():
                if child.poll() is not None:
                    print(f"board: {name} exited with {child.returncode}", file=sys.stderr, flush=True)
                    return 1
            time.sleep(0.5)
    finally:
        # SIGINT lets the Python processes run atexit, which terminates the
        # agent's daemon inference worker; sshd gets the plain TERM.
        for name, child in children.items():
            if child.poll() is None:
                child.send_signal(signal.SIGINT if name != "sshd" else signal.SIGTERM)
        for child in children.values():
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


if __name__ == "__main__":
    raise SystemExit(main())
