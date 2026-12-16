# HIL latency simulation harness

Reproducible local stand-in for an RDK-class board running the real HIL stack:

- `board` container: sshd + `botlab.hil.gateway` (loopback only) + resident
  `botlab.hil.agent connect` + worker subprocess.
- `laptop` container: `ssh -L` local forward (production topology) +
  `bench_client.py`, a Python coordinator mirroring `src/domain/hil/hilWire.ts`.
- Both containers apply `tc netem` to their egress so each direction sees one
  impaired qdisc.

The board is limited with `--cpuset-cpus`/`--cpus` (default 2 cores) on the
host architecture because qemu-user aarch64 binfmt is unavailable on the lab
host without root. Treat measurements as relative stage shares and
before/after comparisons, not as absolute Cortex-A55 timings.

## Usage

```sh
# from the botlab-python worktree
.venv/bin/python scripts/hil_sim/run_bench.py \
  --out ../BotLab-hilperf/tmp/hil-perf --tag myrun \
  --botlab ../BotLab-hilperf --steps 200 --warmup 20 \
  --netem 0.5:0.2,2:1 --templates g1-hiking-parkour,g1-php-parkour
```

`--timing` (default on) sets `BOTLAB_HIL_TIMING=1` in the board container and
enables the opt-in stage timestamps in `protocol.py`/`agent.py`/`worker.py`/
`backends.py`/`gateway.py`. With the variable unset the production hot path
runs its single JSON encode/decode pass and no timing file is written.
`--build` rebuilds the board image (`Dockerfile`, dependencies pinned in
`requirements-board.txt`). `--keep` leaves containers for inspection; remove
them explicitly with `docker rm -f hil-sim-<tag>-board hil-sim-<tag>-laptop`
and `docker network rm hil-sim-<tag>`.

All containers/networks created by the harness carry the
`botlab.hil_sim=hil-sim-<tag>` label; `run_bench.py` cleans up only that tag.
