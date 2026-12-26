#!/usr/bin/env bash
# Re-time timing-benchmark controls on the idle Windows host (QA rulings 2026-12-21).  For each control: wait until the
# host is idle (host_load.py wait), move the original g400-409 files to data/phase2/timing_superseded/<tag>/test/, re-run
# p23_produce with the settings of win_produce.sh (16 numba threads, one process per control, warm kernel cache), log the
# host load every 15 s (host_load.py monitor) and apply the core-placement guard (p24_timing_guard.py).  A rejected or
# interrupted attempt n goes to data/phase2/timing_superseded/<tag>_attempt<n>/ and the control is run again, at most
# MAXTRY times per call.  Safe to start again after an interruption (accepted controls are skipped).  One at a time (lock).
# Attempt 1 of S0_hw2 and S4_k5.0 was run by the first version of this script (no guard, load label without "#1").
# Usage: bash scripts/phase2/win_timing_rerun.sh TAG CONTROL [CONTROL ...]
set -u
cd /e/Q4D-LRT
PY="./.venv/Scripts/python.exe -I"
L=outputs/phase2/logs
TAG=$1; shift
MAXTRY=3
LOG=$L/p23_win_timing_$TAG.log
LOAD=$L/p23_win_timing_${TAG}_load.log
LOCK=data/phase2/timing_rerun.lock
T=data/phase2/timing/test
SUP=data/phase2/timing_superseded
export OFFSET4D_THREADS=16
export P23_OUT=E:/Q4D-LRT/data/phase2/timing
until mkdir "$LOCK" 2>/dev/null; do sleep 60; done
trap 'rm -f "$LOAD.stop"; rmdir "$LOCK"' EXIT

move_to() {   # move every g*/CONTROL.npz of the timing folder to $SUP/$1/test, never over an existing file
  for g in $(seq 400 409); do
    if [ -f "$T/g$g/$c.npz" ]; then
      [ -e "$SUP/$1/test/g$g/$c.npz" ] && { echo "refusing to overwrite $1 g$g $c" >> $LOG; exit 1; }
      mkdir -p "$SUP/$1/test/g$g" && mv "$T/g$g/$c.npz" "$SUP/$1/test/g$g/" || exit 1
    fi
  done
}
next_n() { n=1; while compgen -G "$SUP/${TAG}_attempt$n/test/g4*/$c.npz" > /dev/null; do n=$((n+1)); done; }

for c in "$@"; do
  if [ -f $LOG ] && grep -F "== $c#" $LOG | grep -q ACCEPTED; then continue; fi
  ok=0
  for try in $(seq 1 $MAXTRY); do
    $PY scripts/phase2/host_load.py wait >> $LOG 2>&1 || exit 1
    if [ -f "$SUP/$TAG/test/g409/$c.npz" ]; then next_n; move_to "${TAG}_attempt$n"; else move_to "$TAG"; fi
    next_n
    rm -f "$LOAD.stop"
    $PY scripts/phase2/host_load.py monitor "$LOAD" "$c#$n" &
    MON=$!
    echo "== $c#$n start $(date '+%F %T')" >> $LOG
    $PY scripts/phase2/p23_produce.py test 400 409 $c >> $LOG 2>&1; rc=$?
    touch "$LOAD.stop"; wait $MON
    echo "== $c#$n end $(date '+%F %T') rc $rc" >> $LOG
    [ $rc -eq 0 ] || exit 1
    $PY scripts/phase2/host_load.py summary "$LOAD" "$c#$n" >> $LOG
    if $PY scripts/phase2/p24_timing_guard.py check $c >> $LOG 2>&1; then echo "== $c#$n ACCEPTED" >> $LOG; ok=1; break
    else echo "== $c#$n REJECTED" >> $LOG; fi
  done
  [ $ok -eq 1 ] || echo "== $c not accepted after $MAXTRY tries (last attempt left in place)" >> $LOG
done
echo "ALL_DONE $(date '+%F %T')" >> $LOG
