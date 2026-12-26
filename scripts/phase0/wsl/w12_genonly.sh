#!/bin/bash
# Generator-only higgs_portal reference (no Geant4) inside the pinned sim image.
# Usage: w12_genonly.sh N SEED NAME   -> outputs/phase0/w12/NAME.json (+ NAME.npz); never overwrites an existing file.
set -uo pipefail
IMG=ghcr.io/opendatadetector/sw@sha256:31dc28312308e87d7406c1b494b1eed46e6ae743c3dc9f9bb239e45e9bc5f08c
P=$(ls -d /work/cache/simulate/production/*/ | head -1)
mkdir -p /work/runs/w12_genonly
N=${1:-5000}; SEED=${2:-20261218}; NAME=${3:?give an output name}
DST=/mnt/e/Q4D-LRT/outputs/phase0/w12
[ -e "$DST/$NAME.json" ] && { echo "refusing: $DST/$NAME.json exists"; exit 2; }
podman run --rm --network host --entrypoint /bin/bash -v "$P":/workspace:ro -v /work/cache:/cache -v /work/runs/w12_genonly:/output \
  -v /mnt/e/Q4D-LRT/scripts/phase0/container:/scripts:ro "$IMG" -c \
  "source /workspace/scripts/cli/docker_stage_env.sh sim >/dev/null 2>&1; time python3 /scripts/gen_only_s_decay.py $N $SEED /output/$NAME.json"
cp /work/runs/w12_genonly/$NAME.json /work/runs/w12_genonly/$NAME.npz "$DST/"
