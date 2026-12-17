# Board stand-in for scripts/hil_sim (HIL latency benchmark). Not a product
# image: it bundles only what the hot path needs — the agent/gateway Python
# dependencies, sshd for the SSH local forward and iproute2 for tc netem.
# Build with --platform linux/arm64 when binfmt_misc has qemu-aarch64
# registered; otherwise the plain amd64 build plus --cpuset-cpus/--cpus is the
# approximation (see README.md).
FROM python:3.11-slim
RUN apt-get update \
    && apt-get install -y --no-install-recommends openssh-server openssh-client iproute2 iputils-ping procps libgomp1 libstdc++6 \
    && rm -rf /var/lib/apt/lists/* \
    && rm -f /etc/ssh/ssh_host_* \
    && mkdir -p /run/sshd
COPY requirements-board.txt /tmp/hil-sim-requirements.txt
RUN pip install --no-cache-dir -r /tmp/hil-sim-requirements.txt
