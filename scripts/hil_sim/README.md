# HIL v2 latency simulation

This developer tool measures the botlab-python inference agent. It reproduces
the agent and SSH topology on a private Docker bridge. It does not operate a
robot or exercise the OMO controller pipe.

- The board container runs sshd, a loopback HIL gateway, a resident agent and
  its inference backend: in-process, the agent's default, or a killable worker
  subprocess with `--agent-arg=--worker-mode=process`.
- The laptop container forwards the gateway with SSH and runs a Python client
  that models BotLab's HIL v2 binary tensor codec. It sends random inputs to
  actual ONNX models in template order. It does not simulate browser rendering,
  input preprocessing or physics.
- Each container applies one-way delay and jitter to its own egress with
  `tc netem`. No host port is published. The board defaults to a two-CPU
  quota. Timing comparisons are relative to the host CPU.

## Run

Use Python 3.8+, Docker with Linux containers and host `ssh-keygen`. The
containers require `NET_ADMIN` and a kernel with `netem`. From the repository
root, set `--botlab` to a checkout with the actual template model files.

```sh
python3 scripts/hil_sim/run_bench.py \
  --out tmp/hil-perf --tag myrun --botlab ../BotLab \
  --steps 200 --warmup 20 --netem 0:0,0.5:0.2,2:1 \
  --templates g1-hiking-parkour,g1-php-parkour,g1-soccer
```

Add `--board-cpus` and `--client-cpus` to pin the containers to CPU IDs
available to Docker. Use `--agent-arg=--ort-threads=2` to choose ONNX Runtime
threads. Use `--cross-check` to run `botlab target bench` on the same tunnel.
The first run builds the image. Add `--build` when changing the platform or
dependencies. Image dependencies follow the CPython 3.11 entries in `uv.lock`.

## Results and cleanup

See `<out>/runs/<tag>-<timestamp>/summary.md` for latency percentiles. CPU
estimates use process snapshots including warmup. Exited processes can be
absent. Stage timing defaults to on inside the simulation through
`BOTLAB_HIL_TIMING=1` and `BOTLAB_HIL_GATEWAY_TIMING_FILE`. Use `--no-timing`
to omit agent and gateway timing. The production default remains off.

Each run labels its containers and network with `botlab.hil_sim=hil-sim-<tag>`
and a unique run ID. Cleanup only removes that run's resources. With `--keep`,
inspect the resources before removing the two `hil-sim-<tag>-board` and
`hil-sim-<tag>-laptop` containers and the `hil-sim-<tag>` network. The private
simulation key remains under `<out>/sim/<tag>/ssh`. Keep that directory private.

Originally contributed by cmjang in botlab-python PR #48 (dbbb0a6, 9f607a8).
