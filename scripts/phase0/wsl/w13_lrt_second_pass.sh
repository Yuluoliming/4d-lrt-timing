#!/bin/bash
# W1.3: run acts#5370 full_chain_odd_LRT_second_pass.py unmodified on 5 events with the image's ACTS (5c4c1b5).
# The script is not installed in the image; it and its configs come from the same ACTS commit, except
# odd-short-strip-spacepoint-selection.json, which does not exist at 5c4c1b5 and is taken from acts e687f1b (#6632).
set -uo pipefail
IMG=ghcr.io/opendatadetector/sw@sha256:31dc28312308e87d7406c1b494b1eed46e6ae743c3dc9f9bb239e45e9bc5f08c
P=$(ls -d /work/cache/simulate/production/*/ | head -1)
R=/work/runs/w13_lrt; rm -rf $R; mkdir -p $R
for MODE in gun ttbar; do
  ARGS="--events 5 --output /output/$MODE"; [ $MODE = ttbar ] && ARGS="$ARGS --ttbar"
  echo "=== mode $MODE: python3 full_chain_odd_LRT_second_pass.py $ARGS"; date
  podman run --rm --entrypoint /bin/bash -v "$P":/workspace:ro -v /mnt/e/Q4D-LRT/data/phase0/acts_5c4c1b5:/acts:ro \
    -v $R:/output "$IMG" -c "source /workspace/scripts/cli/docker_stage_env.sh sim >/dev/null 2>&1; mkdir -p /output/$MODE; cd /output/$MODE;
      start=\$(date +%s.%N); python3 /acts/Examples/Scripts/Python/full_chain_odd_LRT_second_pass.py $ARGS > /output/$MODE.log 2>&1; rc=\$?;
      end=\$(date +%s.%N); echo \"exit \$rc wall \$(python3 -c \"print(round(\$end-\$start,1))\") s\"; tail -25 /output/$MODE.log"
  echo "--- outputs ($MODE)"; ls -la $R/$MODE | head -60
done
mkdir -p /mnt/e/Q4D-LRT/outputs/phase0/w13
for MODE in gun ttbar; do cp $R/$MODE.log /mnt/e/Q4D-LRT/outputs/phase0/w13/lrt_second_pass_$MODE.log; [ -f $R/$MODE/timing.csv ] && cp $R/$MODE/timing.csv /mnt/e/Q4D-LRT/outputs/phase0/w13/timing_$MODE.csv; (cd $R/$MODE && ls -la) > /mnt/e/Q4D-LRT/outputs/phase0/w13/files_$MODE.txt; done
date
