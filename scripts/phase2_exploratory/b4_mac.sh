#!/usr/bin/env bash
# B4 on the Mac mini (~/offset4d): first the unchanged G100_gate on 5 windows (reproduction check), then the two variants.
set -u
cd ~/offset4d
ulimit -n 4096
export Q4D_ROOT=$HOME/offset4d OFFSET4D_THREADS=8
PY=".venv/bin/python -I"
L=outputs/phase2_exploratory/logs/b4_mac.log
mkdir -p outputs/phase2_exploratory/logs
B4_OUT=$HOME/offset4d/outputs/phase2_exploratory/b4_gate_edge/check $PY scripts/phase2_exploratory/b4_gate_edge.py 0 4 G100_gate >> $L 2>&1 || exit 1
echo "CHECK_DONE $(date '+%F %T')" >> $L
$PY scripts/phase2_exploratory/b4_gate_edge.py 0 99 G100_gate_up3ns,G100_gate_up5ns >> $L 2>&1 || exit 1
echo "ALL_DONE $(date '+%F %T')" >> $L
