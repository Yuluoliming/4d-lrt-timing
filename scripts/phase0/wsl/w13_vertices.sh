#!/bin/bash
# W1.3: generator-level content of the ttbar mode: distinct primary vertices (pile-up collisions) per event.
D=/work/runs/w13_lrt/ttbar
head -2 $D/event000000000-particles.csv | cut -c1-300
for e in 0 1 2 3 4; do
  f=$(printf "%s/event%09d-particles.csv" $D $e)
  awk -F, -v e=$e 'NR==1{for(i=1;i<=NF;i++){if($i=="vertex_primary")vp=i; if($i=="particle_id")pid=i; if($i=="q")q=i}; next}
       { if(vp) v[$vp]=1; else v[int($pid/4503599627370496)]=1; n++; if(q && $q!=0) nc++ }
       END{ nv=0; for(k in v) nv++; printf "evt %d: generator particles %d (charged %d), distinct primary vertices %d\n", e, n, nc, nv }' $f
done
grep -i -E "pileup|pile-up|npileup|Pythia8Generator|EventGenerator" /work/runs/w13_lrt/ttbar.log | grep -v "Add\|<-\|->" | head -12
