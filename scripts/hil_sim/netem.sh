#!/bin/sh
# Apply/clear the LAN impairment of one simulated host (runs inside the
# container, which needs CAP_NET_ADMIN). netem is egress-only: every container
# in the simulation impairs its own egress, so a frame crosses exactly one
# netem qdisc in each direction (one-way delay + jitter). "0 0" clears it.
# ifb-based ingress shaping is not usable here: the host kernel's ifb module
# cannot be auto-loaded from an unprivileged container.
set -eu
dev=eth0
delay=$1
jitter=$2
tc qdisc del dev "$dev" root 2>/dev/null || true
if [ "${delay%.0}" = "0" ] && [ "${jitter%.0}" = "0" ]; then
  echo "netem cleared on $dev"
  exit 0
fi
tc qdisc add dev "$dev" root netem delay "${delay}ms" "${jitter}ms"
tc -s qdisc show dev "$dev"
