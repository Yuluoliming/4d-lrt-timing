#!/bin/bash
# Phase 0 W1.1: provision the dedicated WSL distro "offset4d" (its ext4.vhdx lives in E:\Q4D-LRT\.wsl\offset4d).
# Everything (apt cache, podman image store, pip cache, colliderml cache, builds) stays inside that VHDX.
set -euxo pipefail
cat > /etc/wsl.conf <<'WSLCONF'
[boot]
systemd=true
[interop]
appendWindowsPath=false
[user]
default=root
WSLCONF
export DEBIAN_FRONTEND=noninteractive
apt-get update -q
apt-get install -y -q podman python3-venv python3-pip git curl ca-certificates jq xz-utils time
podman --version
podman info --format '{{.Store.GraphRoot}} {{.Store.GraphDriverName}} {{.Host.CgroupManager}}'
python3 -m venv /opt/cml-venv
/opt/cml-venv/bin/pip install -q --upgrade pip
/opt/cml-venv/bin/pip install -q "colliderml[sim]"
/opt/cml-venv/bin/pip show colliderml | head -3
mkdir -p /work/cache /work/runs
df -h / /work
