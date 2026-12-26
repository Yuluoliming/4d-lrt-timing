#!/usr/bin/env bash
# Phase 2 production, Windows host (Git Bash): heavy controls on the test windows, S0 on the slow-LLP windows, then the
# single-host timing benchmark (10 test windows, one process per scenario).  Resumable (p23_produce skips finished files).
set -u
cd /e/Q4D-LRT
PY="./.venv/Scripts/python.exe -I"
L=outputs/phase2/logs
export OFFSET4D_THREADS=16
$PY scripts/phase2/p23_produce.py test 400 499 S0,S0_true_along,S2_50 >> $L/p23_win_test.log 2>&1 || exit 1
$PY scripts/phase2/p23_produce.py slow 0 99 S0 >> $L/p23_win_slow.log 2>&1 || exit 1
export P23_OUT=E:/Q4D-LRT/data/phase2/timing
for c in S0 S0_true_along S2_50 S3a S3b S4 S5_center S5 S0_gate P50_gate S3b_gate S0_hw2 G100_gate \
         S3b_k4.0 S3b_k5.0 S4_k4.0 S4_k5.0 S5_k4.0 S5_k5.0 S5_jit50 S5_jit50_recal S5_tail500 S5_tail500_flag \
         S3b_t5x S3b_t5x_flag S5_t5x S5_t5x_flag; do
  $PY scripts/phase2/p23_produce.py test 400 409 $c >> $L/p23_win_timing.log 2>&1 || exit 1
done
echo ALL_DONE >> $L/p23_win_timing.log
