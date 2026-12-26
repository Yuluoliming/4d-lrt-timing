#!/bin/bash
# Phase 1: copy what the analysis needs from one local colliderml run (in the distro's VHDX on E:) to
# E:\Q4D-LRT\data\phase1\signal_hp_pu0_n500\block_K, with sha256 sums.  Usage: p1_copy_block.sh RUN_DIR K
set -euo pipefail
S=$1; K=$2
D=/mnt/e/Q4D-LRT/data/phase1/signal_hp_pu0_n500/block_$K
mkdir -p $D
cd $S/runs/0
cp -r tracker_hits tracker_simhits particles tracks $D/ 2>/dev/null || true
cp edm4hep.root measurements.root events_signal.hepmc3 merged_events.hepmc3 *.json timing.csv $D/ 2>/dev/null || true
[ -d $S/configs ] && cp -r $S/configs $D/configs
[ -f $S/pipeline_timing.csv ] && cp $S/pipeline_timing.csv $D/
(cd $D && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
du -sh $D; ls $D; ls $D/tracker_hits | head -3
