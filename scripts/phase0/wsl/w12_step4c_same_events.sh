#!/bin/bash
# Same-event before/after: the fixed image with exactly the step-1 arguments (10 events, seed 20261218, 4 threads).
set -uo pipefail
export COLLIDERML_CACHE=/work/cache
OUT=/work/runs/w12_hp_pu0_fixed_n10_t4
date
/opt/cml-venv/bin/colliderml simulate --channel higgs_portal --events 10 --pileup 0 --seed 20261218 \
    --threads 4 --no-particle-flow --local --runtime podman --image localhost/offset4d/sw-pr8-ddg4fix:1 --output "$OUT"
echo "exit $?"
D=/mnt/e/Q4D-LRT/data/phase0/w12_hp_pu0_fixed_n10_t4/runs/0; mkdir -p $D
cp $OUT/runs/0/edm4hep.root $OUT/runs/0/events_signal.hepmc3 $OUT/runs/0/merged_events.hepmc3 $D/
cmp $OUT/runs/0/events_signal.hepmc3 /mnt/e/Q4D-LRT/data/phase0/w12_hp_pu0_unfixed_n10/runs/0/events_signal.hepmc3 && echo "events_signal.hepmc3 IDENTICAL to the unfixed run"
date
bash /mnt/e/Q4D-LRT/scripts/phase0/wsl/w13_lrt_second_pass.sh
