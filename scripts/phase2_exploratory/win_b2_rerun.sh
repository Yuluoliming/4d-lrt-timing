#!/usr/bin/env bash
# Reruns of the B2 windows that were squeezed by memory (rule in b2_rerun_flags.py), after win_idle_queue.sh has ended.
# One process per window; before each one: 50 GB of physical memory free (46 GB after 2 h of waiting) and an idle host.
# The first measurement is archived in b2_cpu_seconds/squeezed/, not deleted.  The memory log runs from the start.
set -u
cd /e/Q4D-LRT
PY="./.venv/Scripts/python.exe -I"
D=scripts/phase2_exploratory
O=outputs/phase2_exploratory
LOG=$O/logs/b2_rerun.log
LOAD=$O/logs/b2_load.log
MEM=$O/logs/b2_mem.log
LOCK=$O/b2.lock
OWN=0
rm -f "$MEM.stop"
$PY $D/b2_mem_log.py "$MEM" b2_host_load.py & MP=$!
trap 'touch "$MEM.stop" "$LOAD.stop"; [ $OWN = 1 ] && rmdir "$LOCK"; wait $MP' EXIT
echo "WAITING for the queue $(date '+%F %T')" >> $LOG
while [ -d "$LOCK" ]; do sleep 30; done
grep -q '^B2_DONE' $O/logs/b2_queue.log || { echo "NO_B2_DONE: the queue stopped early $(date '+%F %T')" >> $LOG; exit 1; }
mkdir "$LOCK" || exit 1
OWN=1
physfree() { $PY -c "import psutil; print(int(psutil.virtual_memory().available / 2**30))" | tr -d '\r'; }
for round in 1 2; do
  $PY $D/b2_rerun_flags.py | tr -d '\r' > $O/logs/b2_flags_round$round.txt || exit 1
  echo "ROUND $round: $(wc -l < $O/logs/b2_flags_round$round.txt) windows $(date '+%F %T')" >> $LOG
  while read -r t g c k <&3; do
    n=0
    while :; do
      m=$(physfree); need=50; [ $n -ge 120 ] && need=46
      [ "$m" -ge $need ] && break
      n=$((n + 1)); [ $n -ge 480 ] && { echo "GIVE_UP memory $m GB free $(date '+%F %T')" >> $LOG; exit 1; }
      sleep 60
    done
    $PY $D/b2_host_load.py wait >> $LOG 2>&1 || exit 1
    echo "== g$g $c t$t run $((k + 1)) start $(date '+%F %T') physical free $(physfree) GB" >> $LOG
    A=$O/b2_cpu_seconds/squeezed/t$t; F=$O/b2_cpu_seconds/t$t/g${g}_$c.json
    mkdir -p $A && mv -n "$F" "$A/g${g}_${c}_run$k.json" || exit 1
    rm -f "$LOAD.stop"
    $PY $D/b2_host_load.py monitor "$LOAD" "$c#t$t#rerun" & MON=$!
    $PY $D/b2_cpu_seconds.py $c $t $g $g >> $LOG 2>&1; rc=$?
    touch "$LOAD.stop"; wait $MON
    echo "== g$g $c t$t end $(date '+%F %T') rc $rc" >> $LOG
    [ $rc -eq 0 ] || { [ -e "$F" ] || mv -n "$A/g${g}_${c}_run$k.json" "$F"; exit 1; }
  done 3< $O/logs/b2_flags_round$round.txt
done
echo "STILL_FLAGGED: $($PY $D/b2_rerun_flags.py | tr -d '\r' | wc -l) with a rerun left" >> $LOG
echo "RERUN_DONE $(date '+%F %T')" >> $LOG
