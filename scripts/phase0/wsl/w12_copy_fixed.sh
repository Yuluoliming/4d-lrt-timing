#!/bin/bash
set -euo pipefail
rmdir /runs/0 /runs 2>/dev/null || true
S=/work/runs/w12_hp_pu0_fixed_n50; D=/mnt/e/Q4D-LRT/data/phase0/w12_hp_pu0_fixed_n50
du -sh $S; ls -la $S/runs/0 | head -30
mkdir -p $D/runs/0
cp $S/runs/0/edm4hep.root $S/runs/0/events_signal.hepmc3 $S/runs/0/merged_events.hepmc3 $D/runs/0/
cp -r $S/configs $D/ 2>/dev/null || true; cp $S/pipeline_timing.csv $D/ 2>/dev/null || true
du -sh $D; cat $S/pipeline_timing.csv 2>/dev/null | head
