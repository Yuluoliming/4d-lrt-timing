#!/bin/bash
# W1.2 step 1: unmodified pinned pipeline (sw:pr-8, pipeline-v0.3.3), higgs_portal, pile-up 0, 10 events, 4 threads.
set -uo pipefail
export COLLIDERML_CACHE=/work/cache
OUT=/work/runs/w12_hp_pu0_unfixed_n10
date; free -g | head -2
/usr/bin/time -v /opt/cml-venv/bin/colliderml simulate --channel higgs_portal --events 10 --pileup 0 --seed 20261218 \
    --threads 4 --no-particle-flow --local --runtime podman --output "$OUT"
rc=$?
date; echo "exit $rc"; du -sh "$OUT"; find "$OUT" -maxdepth 4 -type f -size +100k | head -50