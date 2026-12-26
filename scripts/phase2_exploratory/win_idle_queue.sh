#!/usr/bin/env bash
# Idle-host queue of the round-5 follow-up on Windows, one job at a time:
#   1. B2: speed test on one window and a stop if the projected total exceeds 6 h; then all windows (single thread, then the standard 16-thread configuration), one process per control
#   2. B3 for S0 (needs ~55 GB of memory; no timing is taken from it)
# Before every B2 job the host must be idle (b2_host_load.py wait); the load is logged every 15 s while it runs.
# Safe to start again: finished windows are skipped.
set -u
cd /e/Q4D-LRT
PY="./.venv/Scripts/python.exe -I"
D=scripts/phase2_exploratory
L=outputs/phase2_exploratory/logs
LOG=$L/b2_queue.log
LOAD=$L/b2_load.log
LOCK=outputs/phase2_exploratory/b2.lock
mkdir "$LOCK" 2>/dev/null || { echo "another queue is running"; exit 1; }
trap 'touch "$LOAD.stop"; rmdir "$LOCK"' EXIT
job() {   # control threads first last
  n=$(ls outputs/phase2_exploratory/b2_cpu_seconds/t$2/g4*_$1.json 2>/dev/null | wc -l)
  [ "$n" -ge 10 ] && return 0
  case $1 in S0|S2_50) $PY $D/b2_host_load.py mem >> $LOG 2>&1;; esac
  $PY $D/b2_host_load.py wait >> $LOG 2>&1 || exit 1
  rm -f "$LOAD.stop"
  $PY $D/b2_host_load.py monitor "$LOAD" "$1#t$2" & MON=$!
  echo "== $1#t$2 start $(date '+%F %T')" >> $LOG
  $PY $D/b2_cpu_seconds.py $1 $2 $3 $4 >> $LOG 2>&1; rc=$?
  touch "$LOAD.stop"; wait $MON
  echo "== $1#t$2 end $(date '+%F %T') rc $rc" >> $LOG
  [ $rc -eq 0 ] || exit 1
  $PY $D/b2_host_load.py summary "$LOAD" "$1#t$2" >> $LOG
}
until grep -q '^exit ' $L/b3_win.log 2>/dev/null; do sleep 30; done      # the light B3 controls have to be finished first
job S0 1 400 400
$PY $D/b2_project.py >> $LOG 2>&1 || { echo "STOPPED: projected single-thread total above 6 h $(date '+%F %T')" >> $LOG; exit 4; }
for c in S0 S0_gate S2_50 P50_gate S3b S4 S5; do job $c 1 400 409; done
for c in S0 S0_gate S2_50 P50_gate S3b S4 S5; do job $c 16 400 409; done
echo "B2_DONE $(date '+%F %T')" >> $LOG
$PY $D/b2_host_load.py wait >> $LOG 2>&1 || exit 1
for g in $(seq 0 19); do
  $PY $D/b2_host_load.py mem >> $LOG 2>&1
  OFFSET4D_THREADS=16 $PY $D/b3_pre_amb_eff.py $g $g S0 >> $L/b3_win.log 2>&1 || { echo "B3_S0_FAILED g$g $(date '+%F %T')" >> $LOG; exit 1; }
done
echo "B3_S0_DONE $(date '+%F %T')" >> $LOG
