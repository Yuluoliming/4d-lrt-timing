#!/usr/bin/env bash
# Phase 2 production, Mac host: light controls on the test windows, the slow-LLP windows and the ttbar test events.
set -u
cd ~/offset4d
ulimit -n 4096
export Q4D_ROOT=$HOME/offset4d OFFSET4D_THREADS=8
PY=".venv/bin/python -I"
L=outputs/phase2/logs
LIGHT=S3b,S3a,S4,S5_center,S5,S0_gate,P50_gate,S3b_gate,S0_hw2,G100_gate,S3b_k4.0,S3b_k5.0,S4_k4.0,S4_k5.0,S5_k4.0,S5_k5.0,S5_jit50,S5_jit50_recal,S5_tail500,S5_tail500_flag,S3b_t5x,S3b_t5x_flag,S5_t5x,S5_t5x_flag
$PY scripts/phase2/p23_produce.py ttbar 50 99 S0,S0_gate,P50_gate,S3b,S4,S5 >> $L/p23_mac_ttbar.log 2>&1 || exit 1
$PY scripts/phase2/p23_produce.py slow 0 99 S0_gate,G100_gate,P50_gate,S3b,S4,S5_center,S5 >> $L/p23_mac_slow.log 2>&1 || exit 1
$PY scripts/phase2/p23_produce.py test 400 499 $LIGHT >> $L/p23_mac_test.log 2>&1 || exit 1
echo ALL_DONE >> $L/p23_mac_test.log
