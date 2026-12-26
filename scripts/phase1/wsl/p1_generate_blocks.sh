#!/bin/bash
# Phase 1 P1.1: higgs_portal pu0 signal blocks k = FIRST..LAST (50 events each, seed 20261218 + 1000 k) with the
# frozen DDG4-fixed image, exactly the command of Block 0 (scripts/phase0/wsl/w12_step4_fixed.sh) except seed/output.
# Resumable: a block whose copy on E: has SHA256SUMS is skipped.  Usage: p1_generate_blocks.sh FIRST LAST
set -uo pipefail
export COLLIDERML_CACHE=/work/cache
FIRST=${1:-1}; LAST=${2:-9}
podman images --digests | grep ddg4fix
for k in $(seq $FIRST $LAST); do
  SEED=$((20261218 + 1000 * k))
  OUT=/work/runs/p1_hp_pu0_b$k
  DST=/mnt/e/Q4D-LRT/data/phase1/signal_hp_pu0_n500/block_$k
  if [ -f $DST/SHA256SUMS ]; then echo "block $k done, skip"; continue; fi
  rm -rf $OUT
  echo "=== block $k seed $SEED start $(date -Is)"
  /usr/bin/time -v /opt/cml-venv/bin/colliderml simulate --channel higgs_portal --events 50 --pileup 0 --seed $SEED \
      --threads 8 --no-particle-flow --local --runtime podman --image localhost/offset4d/sw-pr8-ddg4fix:1 \
      --output "$OUT" > /work/runs/p1_b$k.log 2>&1
  rc=$?
  grep -E "Elapsed|Maximum resident" /work/runs/p1_b$k.log
  echo "=== block $k exit $rc end $(date -Is)"
  if [ $rc -ne 0 ]; then tail -30 /work/runs/p1_b$k.log; exit $rc; fi
  cp /work/runs/p1_b$k.log /mnt/e/Q4D-LRT/outputs/phase1/logs/gen_block_$k.log
  bash /mnt/e/Q4D-LRT/scripts/phase1/wsl/p1_copy_block.sh $OUT $k
done
echo "all blocks done $(date -Is)"
