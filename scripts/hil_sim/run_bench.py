"""Reproducible local stand-in for an RDK-class board plus the HIL latency benchmark.

Topology — two Docker containers on one private bridge, nothing else touched:

  [ laptop: ssh -L + bench_client (plays the browser) ]
        --netem on egress-->  bridge  <--netem on egress--
  [ board: sshd | gateway 127.0.0.1:50060 | resident agent | inference worker ]

The coordinator reaches the gateway through a real SSH local forward into the
board's sshd, exactly like in production; each side impairs its own egress
with `tc netem`, so a frame crosses one netem qdisc per direction. The board
is CPU-limited with --cpuset-cpus/--cpus to approximate the target's weaker
cores — it is NOT an A55 model; read the numbers as relative stage shares
(scripts/hil_sim/README.md).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import secrets
import shutil
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
IMAGE = "botlab-hil-sim:local"
LABEL = "botlab.hil_sim"
GATEWAY_PORT = 50060
SSH_PORT = 22
DEVICE = "rdk-sim"
CLIENT_FIELDS = ("validate_in_ms", "encode_ms", "send_ms", "rtt_ms", "decode_ms", "e2e_ms")
AGENT_FIELDS = ("decode_ms", "validate_in_ms", "ipc_ms", "validate_out_ms", "encode_ms")
WORKER_FIELDS = ("unbox_ms", "run_ms", "box_ms")

# Template -> models in control-step order (serial, like the browser plan).
TEMPLATES = {
    "g1-hiking-parkour": ["assets/models/parkour_depth_encoder.onnx",
                          "assets/models/parkour_actor.onnx"],
    "g1-php-parkour": ["assets/models/php_parkour_depth_backbone.onnx",
                       "assets/models/php_parkour_actor.onnx"],
    "g1-soccer": ["assets/models/loco_0731.onnx"],
}


def percentile(values, fraction):
    ordered = sorted(values)
    return ordered[max(0, math.ceil(fraction * len(ordered)) - 1)] if ordered else float("nan")


def stats(values) -> dict:
    values = [v for v in values if v is not None]
    if not values:
        return {}
    return {"n": len(values), "p50": percentile(values, .5), "p95": percentile(values, .95),
            "p99": percentile(values, .99), "max": max(values), "mean": sum(values) / len(values)}


def fmt(value, digits=3):
    if not isinstance(value, (int, float)) or math.isnan(value):
        return "-"
    return f"{value:.{digits}f}"


class Sim:
    """The laptop and board containers; owns every container, network and tunnel it starts."""

    def __init__(self, options, state: Path, log):
        self.options, self.state, self.log = options, state, log
        self.network = f"hil-sim-{options.tag}"
        self.board = f"{self.network}-board"
        self.laptop = f"{self.network}-laptop"
        self.board_ip = None
        self.token = secrets.token_urlsafe(32)
        self.owner = f"{LABEL}.run={secrets.token_hex(12)}"

    def docker(self, *args, check=True, capture=True):
        # Pass the ephemeral credentials by environment name, outside argv and error logs.
        env = dict(os.environ, BOTLAB_HIL_TOKEN=self.token, BOTLAB_HIL_GATEWAY_TOKEN=self.token)
        result = subprocess.run(["docker", *args], check=check, text=True, env=env,
                                stdout=subprocess.PIPE if capture else None)
        return result.stdout.strip() if capture else ""

    def build(self):
        platform = ["--platform", self.options.platform] if self.options.platform else []
        self.log(f"building {IMAGE} {' '.join(platform)}")
        self.docker("build", *platform, "-t", IMAGE, str(HERE), capture=False)

    def start(self):
        options, state = self.options, self.state
        board_work, laptop_work = state / "board", state / "laptop"
        # Host-owned so the harness can drop authorized_keys in before sshd starts.
        (board_work / "ssh").mkdir(parents=True, exist_ok=True)
        (board_work / "ssh/authorized_keys").write_text((state / "ssh/id_ed25519.pub").read_text())
        laptop_work.mkdir(parents=True, exist_ok=True)
        self.started = time.time()
        labels = ["--label", f"{LABEL}={self.network}", "--label", self.owner]
        self.docker("network", "create", *labels, "--internal", self.network)
        env = {}
        if options.timing:
            env["BOTLAB_HIL_TIMING"] = "1"
            env["BOTLAB_HIL_GATEWAY_TIMING_FILE"] = "/work/run/gateway-timing.jsonl"
        # argparse needs --opt=value when the value itself starts with a dash.
        agent_args = [f"--agent-arg={arg}" for arg in options.agent_arg]
        platform = ["--platform", options.platform] if options.platform else []
        mounts = ["-v", f"{REPO / 'src'}:/opt/botlab-src:ro", "-v", f"{HERE}:/opt/hil_sim:ro",
                  "-e", "PYTHONPATH=/opt/botlab-src"]
        self.docker("run", "-d", *platform, "--name", self.board, *labels,
                    "--network", self.network, "--cap-add", "NET_ADMIN",
                    *(["--cpuset-cpus", options.board_cpus] if options.board_cpus else []),
                    "--cpus", str(options.board_cpus_count),
                    "-e", "BOTLAB_HIL_GATEWAY_TOKEN", "-e", "BOTLAB_HIL_TOKEN",
                    *mounts, "-v", f"{board_work}:/work",
                    *[item for key, value in env.items() for item in ("-e", f"{key}={value}")],
                    IMAGE, "python3", "/opt/hil_sim/board_entry.py", "--work", "/work",
                    "--device", DEVICE, "--gateway-port", str(GATEWAY_PORT), "--ssh-port", str(SSH_PORT),
                    *agent_args, capture=False)
        self.docker("run", "-d", *platform, "--name", self.laptop, *labels,
                    "--network", self.network, "--cap-add", "NET_ADMIN",
                    *(["--cpuset-cpus", options.client_cpus] if options.client_cpus else []), *mounts,
                    "-v", f"{options.botlab / 'public/templates'}:/opt/templates:ro",
                    "-v", f"{state / 'ssh'}:/id:ro",
                    "-v", f"{laptop_work}:/laptop", IMAGE, "sleep", "infinity", capture=False)
        self.board_ip = self.docker("inspect", "-f",
                                    "{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}", self.board)
        self.wait_ready(board_work / "logs")
        self.start_tunnel(laptop_work)

    def remove(self):
        # A concurrent run or a kept container can use the same tag. Remove only our IDs.
        owned = ["--filter", f"label={self.owner}", "--quiet"]
        for container in self.docker("ps", "-a", *owned).split():
            self.docker("rm", "-f", container)
        for network in self.docker("network", "ls", *owned).split():
            self.docker("network", "rm", network)

    def wait_ready(self, logs: Path):
        deadline = time.time() + 90
        while time.time() < deadline:
            gateway_path, agent_path = logs / "gateway.log", logs / "agent.log"
            # The work directory is shared across tags: require logs written by this board.
            fresh = all(path.is_file() and path.stat().st_mtime >= self.started
                        for path in (gateway_path, agent_path))
            gateway = gateway_path.read_text() if fresh else ""
            agent = agent_path.read_text() if fresh else ""
            if "ws://" in gateway and "registered as" in agent:
                return
            status = self.docker("inspect", "-f", "{{.State.Status}}", self.board, check=False)
            if status and status not in ("created", "running"):
                raise RuntimeError(f"board {self.board} exited ({status}); see {logs}")
            time.sleep(0.25)
        raise RuntimeError(f"board did not come up; see {logs}")

    def start_tunnel(self, laptop_work: Path):
        # ssh insists on a private key owned by the connecting user with mode 0600.
        self.exec("laptop", "sh", "-c",
                  "mkdir -p /root/.ssh && cp /id/id_ed25519 /root/.ssh/id_ed25519 && chmod 600 /root/.ssh/id_ed25519")
        known = self.exec("laptop", "ssh-keyscan", "-p", str(SSH_PORT), "-t", "ed25519", self.board_ip)
        (laptop_work / "known_hosts").write_text(known + "\n")
        # `-L 127.0.0.1:<port>:127.0.0.1:<gateway>` lands on the board loopback, as in production.
        self.docker("exec", "-d", self.laptop, "ssh", "-N", "-o", "ExitOnForwardFailure=yes",
                    "-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes", "-o", "StrictHostKeyChecking=yes",
                    "-o", "UserKnownHostsFile=/laptop/known_hosts", "-o", "ServerAliveInterval=15",
                    "-i", "/root/.ssh/id_ed25519", "-p", str(SSH_PORT), "-L",
                    f"127.0.0.1:{self.options.local_port}:127.0.0.1:{GATEWAY_PORT}", f"root@{self.board_ip}")
        deadline = time.time() + 20
        probe = f"import socket; socket.create_connection(('127.0.0.1', {self.options.local_port}), 1).close()"
        while time.time() < deadline:
            result = subprocess.run(["docker", "exec", self.laptop, "python3", "-c", probe],
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if result.returncode == 0:
                return
            time.sleep(0.1)
        raise RuntimeError("ssh tunnel did not open the local forward inside the laptop container")

    def exec(self, host: str, *args, env=()):
        """`docker exec` into one of the simulated hosts; `env` holds KEY=VALUE entries."""
        options = [item for entry in env for item in ("-e", entry)]
        return self.docker("exec", *options, self.laptop if host == "laptop" else self.board, *args)

    def netem(self, delay: float, jitter: float) -> dict:
        for host in ("board", "laptop"):
            self.exec(host, "sh", "/opt/hil_sim/netem.sh", str(delay), str(jitter))
        # Validate with ICMP round trips laptop -> board: both egress qdiscs apply.
        ping = self.exec("laptop", "ping", "-c", "30", "-i", "0.02", "-q", self.board_ip)
        match = re.search(r"= [\d.]+/([\d.]+)/([\d.]+)/([\d.]+)", ping)
        return {"delay_ms": delay, "jitter_ms": jitter,
                "ping_avg_ms": float(match[1]) if match else None,
                "ping_max_ms": float(match[2]) if match else None, "ping_mdev_ms": float(match[3]) if match else None}

    def cpu_snapshot(self, host: str) -> dict:
        """CPU time per process, labelled by role."""
        lines = self.exec(host, "python3", "/opt/hil_sim/proc_snapshot.py").splitlines()
        procs = {}
        for line in lines[1:]:
            pid, ppid, comm, used, cmdline = (line.split(None, 4) + [""])[:5]
            role = None
            if host == "board":
                if comm.startswith("sshd"):
                    role = "sshd"  # sshd re-executes itself per connection.
                elif "botlab.hil.gateway" in cmdline:
                    role = "gateway"
                elif "botlab.hil.agent" in cmdline:
                    role = "agent"
                elif "multiprocessing" in cmdline:
                    role = "worker"  # the agent's spawned inference process
            else:
                if comm == "ssh":
                    role = "ssh_client"
                elif "bench_client.py" in cmdline:
                    role = "bench_client"
            if role:
                procs[int(pid)] = {"ppid": int(ppid), "comm": comm, "cpu_ticks": int(used), "role": role}
        return {"clk_tck": int(lines[0].split()[1]), "procs": procs}

    def gateway_timing(self, reset=False) -> list[dict]:
        if not self.options.timing:
            return []
        if reset:
            self.exec("board", "sh", "-c", ": > /work/run/gateway-timing.jsonl")
            return []
        out = self.exec("board", "cat", "/work/run/gateway-timing.jsonl")
        return [json.loads(line) for line in out.splitlines() if line.strip()]

    def stop(self):
        self.remove()


def cpu_per_request(before: dict, after: dict, count: int) -> dict[str, float]:
    used: dict[str, float] = {}
    for pid, proc in after["procs"].items():
        first = before["procs"].get(pid, {"cpu_ticks": 0})
        used[proc["role"]] = used.get(proc["role"], 0.0) + (proc["cpu_ticks"] - first["cpu_ticks"]) / after["clk_tck"]
    return {role: ms * 1000 / count for role, ms in used.items()}


def run_case(sim: Sim, options, netem: dict, template: str, out: Path) -> dict:
    label = f"{template}@{netem['delay_ms']}ms-{netem['jitter_ms']}ms"
    before = {host: sim.cpu_snapshot(host) for host in ("board", "laptop")}
    sim.gateway_timing(reset=True)
    command = ["python3", "/opt/hil_sim/bench_client.py", "--endpoint", f"ws://127.0.0.1:{options.local_port}",
               "--device", DEVICE,
               "--steps", str(options.steps), "--warmup", str(options.warmup), "--label", label,
               "--out", f"/laptop/{label}.json", *[part for path in TEMPLATES[template]
                                                   for part in ("--model", f"/opt/templates/{template}/{path}")]]
    print(f"== {label} (HIL v2 KServe binary)", flush=True)
    sim.exec("laptop", *command, env=("BOTLAB_HIL_TOKEN",))
    written = sim.state / "laptop" / f"{label}.json"
    record = json.loads(written.read_text())
    out.mkdir(parents=True, exist_ok=True)
    record["meta"].update(template=template, netem=netem)
    count = len(record["requests"])
    record["cpu_ms_per_request"] = {
        f"{host}.{role}": ms
        for host in ("board", "laptop")
        for role, ms in cpu_per_request(before[host], sim.cpu_snapshot(host), count).items()}
    record["gateway_timing"] = sim.gateway_timing()
    if options.timing:
        (out / f"{label}.gateway.jsonl").write_text(
            "".join(json.dumps(line) + "\n" for line in record["gateway_timing"]))
    (out / f"{label}.json").write_text(json.dumps({k: v for k, v in record.items() if k != "gateway_timing"}))
    return record


def cross_check(sim: Sim, options, model: str) -> dict:
    """`botlab target bench` on the same link: an independent RTT reading through HilHost."""
    cli = ["python3", "-c", "import sys; from botlab._cli import main; sys.exit(main(sys.argv[1:]))"]
    env = ["-e", "BOTLAB_TARGETS_FILE=/laptop/targets.json", "-e", "BOTLAB_HIL_TOKEN",
           "-e", "PYTHONPATH=/opt/botlab-src"]
    endpoint = f"ws://127.0.0.1:{options.local_port}"
    sim.docker("exec", *env, sim.laptop, *cli, "target", "add", DEVICE, "--gateway", endpoint, "--device", DEVICE)
    result = sim.docker("exec", *env, sim.laptop, *cli, "target", "bench", DEVICE, "--model", model,
                        "--iterations", str(min(options.steps, 500)))
    return {"model": model, **json.loads(result)}


def path_segments(record: dict, indices: list[int]) -> tuple[dict, bool]:
    """Per-request hop timings from the gateway's relay log, aligned by order and size.

    The client is strictly serial, so the last len(requests) relayed frames
    before the final stop are the recorded infers. Sizes must match on both
    legs; anything else is reported as unaligned instead of guessed.
    """
    requests = record["requests"]
    ups = [line for line in record["gateway_timing"] if line["dir"] == "up"]
    downs = [line for line in record["gateway_timing"] if line["dir"] == "down"]
    offset = len(ups) - len(requests) - 1
    aligned = offset >= 0 and len(downs) == len(ups) and all(
        ups[offset + i]["bytes"] == r["bytes_out"] and downs[offset + i]["bytes"] == r["bytes_in"]
        for i, r in enumerate(requests))
    if not aligned or not all(r.get("timing") for r in requests):
        return {}, aligned

    def leg(fn):
        return stats([fn(i, requests[i]) * 1000 for i in indices])

    return {
        "net_up_ms": leg(lambda i, r: ups[offset + i]["rx"] - r["sent"]),
        "gateway_up_ms": leg(lambda i, r: ups[offset + i]["done"] - ups[offset + i]["rx"]),
        "loopback_up_ms": leg(lambda i, r: r["timing"]["rx"] - ups[offset + i]["done"]),
        "loopback_down_ms": leg(lambda i, r: downs[offset + i]["rx"] - r["timing"]["tx"]),
        "gateway_down_ms": leg(lambda i, r: downs[offset + i]["done"] - downs[offset + i]["rx"]),
        "net_down_ms": leg(lambda i, r: r["received"] - downs[offset + i]["done"]),
    }, aligned


def summarize(records: list[dict]) -> dict:
    summary = {}
    for record in records:
        meta = record["meta"]
        entry = {"encoding": meta["encoding"], "netem": meta["netem"], "models": [],
                 "cpu_ms_per_request": record["cpu_ms_per_request"]}
        for index in range(len(meta["models"])):
            rows = [r for r in record["requests"] if r["model"] == index]
            model = {"name": Path(meta["models"][index]["path"]).name,
                     "elements_in": rows[0]["elements_in"],
                     "output_elements": sum(rows[0]["output_elements"].values()),
                     "bytes_out": rows[0]["bytes_out"], "bytes_in": rows[0]["bytes_in"],
                     "client": {key: stats([r[key] for r in rows]) for key in CLIENT_FIELDS}}
            if rows[0].get("timing"):
                model["agent"] = {key: stats([r["timing"][key] for r in rows]) for key in AGENT_FIELDS}
                model["agent"]["total_ms"] = stats([(r["timing"]["tx"] - r["timing"]["rx"]) * 1000 for r in rows])
                model["worker"] = {key: stats([r["timing"].get("worker", {}).get(key) for r in rows])
                                   for key in WORKER_FIELDS}
                if all(set(WORKER_FIELDS) <= r["timing"].get("worker", {}).keys() for r in rows):
                    model["worker"]["ipc_overhead_ms"] = stats([
                        r["timing"]["ipc_ms"] - sum(r["timing"]["worker"][key] for key in WORKER_FIELDS)
                        for r in rows])
                indices = [i for i, r in enumerate(record["requests"]) if r["model"] == index]
                path, entry["aligned"] = path_segments(record, indices)
                model["path"] = path
            entry["models"].append(model)
        entry["step_ms"] = stats([s["ms"] for s in record["steps"]])
        entry["achievable_hz_step_only"] = 1000 / entry["step_ms"]["p50"]
        summary[meta["label"]] = entry
    return summary


def render(summary: dict) -> str:
    def p50(segment):
        return segment.get("p50") if segment else None

    lines = [
        "| template | one-way netem | model (encoding) | elems in/out | bytes out/in | client validate/encode | net up | gw up | "
        "agent link up | agent decode | validate in | IPC | unbox | ORT run | box | validate out | encode | agent link down | "
        "gw down | net down | client decode | rtt p50/p95/p99 | e2e p50/p95 | step p50/p95 ms · Hz |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, entry in summary.items():
        netem = entry["netem"]
        for model in entry["models"]:
            client, agent, path = model["client"], model.get("agent", {}), model.get("path", {})
            rtt, e2e = client["rtt_ms"], client["e2e_ms"]
            lines.append(
                f"| {key.split('@')[0]} | {netem['delay_ms']}±{netem['jitter_ms']} | {model['name']} ({entry['encoding']}) | "
                f"{model['elements_in']}/{model['output_elements']} | {model['bytes_out']}/{model['bytes_in']} | "
                f"{fmt(p50(client.get('validate_in_ms')))}/{fmt(p50(client.get('encode_ms')))} | "
                f"{fmt(p50(path.get('net_up_ms')))} | {fmt(p50(path.get('gateway_up_ms')))} | "
                f"{fmt(p50(path.get('loopback_up_ms')))} | "
                f"{fmt(p50(agent.get('decode_ms')))} | {fmt(p50(agent.get('validate_in_ms')))} | "
                f"{fmt(p50(model.get('worker', {}).get('ipc_overhead_ms')))} | "
                f"{fmt(p50(model.get('worker', {}).get('unbox_ms')))} | "
                f"{fmt(p50(model.get('worker', {}).get('run_ms')))} | "
                f"{fmt(p50(model.get('worker', {}).get('box_ms')))} | {fmt(p50(agent.get('validate_out_ms')))} | "
                f"{fmt(p50(agent.get('encode_ms')))} | {fmt(p50(path.get('loopback_down_ms')))} | "
                f"{fmt(p50(path.get('gateway_down_ms')))} | {fmt(p50(path.get('net_down_ms')))} | "
                f"{fmt(p50(client.get('decode_ms')))} | {fmt(rtt['p50'])}/{fmt(rtt['p95'])}/{fmt(rtt['p99'])} | "
                f"{fmt(e2e['p50'])}/{fmt(e2e['p95'])} | "
                f"{fmt(entry['step_ms']['p50'])}/{fmt(entry['step_ms']['p95'])} · {entry['achievable_hz_step_only']:.1f} |")
    lines += ["", "CPU ms per request (board: sshd / gateway / agent / worker; laptop: ssh / bench client); "
              "values are snapshot deltas per recorded request, including warmup, with - for missing processes", "",
              "| template | one-way netem | ping avg/max/mdev | sshd | gateway | agent | worker | ssh | bench | aligned |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for key, entry in summary.items():
        cpu, netem = entry["cpu_ms_per_request"], entry["netem"]
        lines.append(f"| {key.split('@')[0]} | {netem['delay_ms']}±{netem['jitter_ms']} | "
                     f"{fmt(netem['ping_avg_ms'], 2)}/{fmt(netem['ping_max_ms'], 2)}/{fmt(netem['ping_mdev_ms'], 2)} | "
                     f"{fmt(cpu.get('board.sshd'))} | {fmt(cpu.get('board.gateway'))} | {fmt(cpu.get('board.agent'))} | "
                     f"{fmt(cpu.get('board.worker'))} | {fmt(cpu.get('laptop.ssh_client'))} | "
                     f"{fmt(cpu.get('laptop.bench_client'))} | {entry.get('aligned', '-')} |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, required=True, help="artifact directory (tmp/hil-perf)")
    parser.add_argument("--tag", default="run", help="label for this measurement (files and container names)")
    parser.add_argument("--botlab", type=Path, default=REPO.parent / "BotLab",
                        help="BotLab checkout supplying public/templates (default: sibling checkout)")
    parser.add_argument("--platform", help="docker --platform for the board image, e.g. linux/arm64 "
                                           "(needs binfmt_misc qemu; default: host arch)")
    parser.add_argument("--board-cpus", help="docker --cpuset-cpus for the board container")
    parser.add_argument("--board-cpus-count", type=float, default=2, help="docker --cpus quota for the board")
    parser.add_argument("--client-cpus", help="docker --cpuset-cpus for the laptop container")
    parser.add_argument("--local-port", type=int, default=15060)
    parser.add_argument("--netem", default="0:0,0.5:0.2,2:1",
                        help="comma-separated one-way delay:jitter pairs in ms, applied per direction")
    parser.add_argument("--templates", default=",".join(TEMPLATES))
    parser.add_argument("--steps", type=int, default=1000, help="recorded control steps per case")
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--agent-arg", action="append", default=[], help="extra botlab-agent connect argument")
    parser.add_argument("--timing", action="store_true", default=True,
                        help="enable the opt-in agent/gateway stage timing (default: on)")
    parser.add_argument("--no-timing", dest="timing", action="store_false",
                        help="skip agent and gateway stage timing")
    parser.add_argument("--cross-check", action="store_true",
                        help="also run `botlab target bench` per netem level as an independent RTT reading")
    parser.add_argument("--build", action="store_true", help="rebuild the board image first")
    parser.add_argument("--keep", action="store_true", help="leave the containers running")
    options = parser.parse_args(argv)
    options.botlab = options.botlab.resolve()
    options.out = options.out.resolve()  # Docker bind mounts need absolute paths.
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", options.tag):
        parser.error("use 1-64 letters, digits, underscores or hyphens for --tag")
    if options.steps <= 0 or options.warmup < 0 or not 1 <= options.local_port <= 65535:
        parser.error("expected positive steps, non-negative warmup and a valid local port")
    if not math.isfinite(options.board_cpus_count) or options.board_cpus_count <= 0:
        parser.error("expected positive --board-cpus-count")
    templates = options.templates.split(",")
    for template in templates:
        if template not in TEMPLATES:
            parser.error(f"unknown template {template!r}, choose from {', '.join(TEMPLATES)}")
        for model in TEMPLATES[template]:
            path = options.botlab / "public/templates" / template / model
            if not path.is_file():
                parser.error(f"missing {path}, check --botlab")
    try:
        conditions = [tuple(map(float, spec.split(":"))) for spec in options.netem.split(",")]
        if any(len(pair) != 2 or not all(math.isfinite(v) and v >= 0 for v in pair) for pair in conditions):
            raise ValueError
    except ValueError:
        parser.error("expected non-negative delay:jitter pairs in --netem")
    if not shutil.which("docker") or not shutil.which("ssh-keygen"):
        parser.error("the simulator requires Docker and ssh-keygen on the host")
    state = options.out / "sim" / options.tag
    (state / "ssh").mkdir(parents=True, exist_ok=True)
    if not (state / "ssh/id_ed25519").exists():
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "botlab-hil-sim", "-f",
                        str(state / "ssh/id_ed25519")], check=True)
    out = options.out / "runs" / f"{options.tag}-{time.strftime('%Y%m%d-%H%M%S')}"
    (out / "laptop").mkdir(parents=True)
    # The exact agent sources measured, for before/after comparisons.
    shutil.copytree(REPO / "src" / "botlab" / "hil", out / "agent-src-snapshot",
                    ignore=shutil.ignore_patterns("__pycache__"))
    log = lambda message: print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)  # noqa: E731
    sim = Sim(options, state, log)
    records, checks = [], []
    try:
        if options.build or subprocess.run(["docker", "image", "inspect", IMAGE], stdout=subprocess.DEVNULL,
                                           stderr=subprocess.DEVNULL).returncode:
            sim.build()
        sim.start()
        log(f"board {sim.board} at {sim.board_ip}; laptop {sim.laptop}; tunnel 127.0.0.1:{options.local_port} in the laptop")
        for delay, jitter in conditions:
            netem = sim.netem(delay, jitter)
            log(f"netem {delay}±{jitter} ms one-way; ping avg {netem['ping_avg_ms']} max {netem['ping_max_ms']}")
            for template in templates:
                records.append(run_case(sim, options, netem, template, out / "laptop"))
            if options.cross_check:
                model = f"/opt/templates/{templates[0]}/{TEMPLATES[templates[0]][-1]}"
                check = {**cross_check(sim, options, model), "netem": netem}
                checks.append(check)
                log(f"botlab target bench cross-check: rtt p50 {check['rtt_ms']['p50']} ms, "
                    f"effective {check['effective_hz']} Hz")
    finally:
        if options.keep:
            log(f"--keep: containers {sim.board} and {sim.laptop} left running on network {sim.network}")
        else:
            sim.stop()
    (out / "cross-check.json").write_text(json.dumps(checks, indent=1))
    summary = summarize(records)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    settings = "\n".join(f"- {key}: {getattr(options, key)}" for key in vars(options))
    (out / "summary.md").write_text(f"# HIL sim run `{options.tag}`\n\n{out}\n\n{settings}\n\n" + render(summary))
    print((out / "summary.md").read_text())
    log(f"results in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
