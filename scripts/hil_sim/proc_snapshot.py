"""Process CPU snapshot inside a simulated host (stdlib only).

Prints one line per process: pid ppid comm cpu_ticks cmdline. The harness
diffs two snapshots to attribute CPU time per request to the relay hops.
"""
import os
from pathlib import Path

CLK_TCK = os.sysconf("SC_CLK_TCK")
print(f"clk_tck {CLK_TCK}")
for entry in sorted(Path("/proc").iterdir(), key=lambda p: int(p.name) if p.name.isdigit() else -1):
    if not entry.name.isdigit():
        continue
    try:
        stat = (entry / "stat").read_text()
        cmdline = (entry / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()
    except OSError:
        continue  # The process exited between the listing and the read.
    fields = stat[stat.rindex(")") + 2:].split()
    comm = stat[stat.index("(") + 1:stat.rindex(")")]
    # stat fields after the comm: state(0) ppid(1) ... utime(11) stime(12).
    print(entry.name, fields[1], comm, int(fields[11]) + int(fields[12]), cmdline[:200])
