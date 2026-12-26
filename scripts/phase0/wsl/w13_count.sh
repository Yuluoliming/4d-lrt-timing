#!/bin/bash
# W1.3: per-event sizes of the LRT second-pass outputs (lines minus header).
for M in gun ttbar; do
  D=/work/runs/w13_lrt/$M
  for e in 0 1 2 3 4; do
    f=$(printf "%s/event%09d" $D $e)
    printf "%s evt %d: particles_simulated %s hits %s measurements %s tracks_ckf %s tracks_ambi %s lrt_ckf %s lrt_ambi %s\n" $M $e \
      $(( $(cat $f-particles_simulated.csv 2>/dev/null | wc -l) - 1 )) $(( $(wc -l < $f-hits.csv) - 1 )) $(( $(wc -l < $f-measurements.csv) - 1 )) \
      $(( $(wc -l < $f-tracks_ckf.csv) - 1 )) $(( $(wc -l < $f-tracks_ambi.csv) - 1 )) $(( $(wc -l < $f-tracks_lrt_ckf.csv) - 1 )) $(( $(wc -l < $f-tracks_lrt_ambi.csv) - 1 ))
  done
  ls $D | sed -e 's/event[0-9]*-//' | sort -u | tr '\n' ' '; echo
done
