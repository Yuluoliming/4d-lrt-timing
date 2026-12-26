#!/bin/bash
# Phase 2 Step 2: slow-LLP control sample, higgs_portal H -> ss -> bbbb with m_s = 60 GeV, c tau = 500 mm, pu0,
# 2 blocks x 50 events, seeds 20361218 + 1000 k (independent of the Phase 1 blocks 20261218 + 1000 k, k = 0..9).
# Same chain as the Phase 1 signal (scripts/phase1/wsl/p1_generate_blocks.sh): colliderml 0.5.2 simulate, DDG4-fixed
# image localhost/offset4d/sw-pr8-ddg4fix:1, 8 threads, no particle flow.  The only change is the generator config:
# a copy of the pinned production checkout (pipeline-v0.3.3, commit 3c82672) whose
# configs_development/docker_test/higgs_portal/pythia_config.yaml has 36:m0/mMin/mMax/mWidth/tau0 changed; the pinned
# cache is not touched.  The diff is written next to the data.  Resumable: a block with SHA256SUMS on E: is skipped.
# Usage: p2_slowllp_generate.sh [FIRST] [LAST]
set -uo pipefail
export COLLIDERML_CACHE=/work/cache
FIRST=${1:-0}; LAST=${2:-1}
PIN=/work/cache/simulate/production/855f28f4f420544d8f1e468c484ed8cbd8c073afef3ffd3c63cec81d49c964c5
PROD=/work/prod_slowllp/production_m60_ctau500
E=/mnt/e/Q4D-LRT/data/phase2/slow_llp_hp_pu0_n100
mkdir -p $E /work/runs
if [ ! -f $PROD/.slowllp_ok ]; then
  rm -rf $PROD; mkdir -p $(dirname $PROD)
  cp -a $PIN $PROD
  F=$PROD/configs_development/docker_test/higgs_portal/pythia_config.yaml
  sed -i -e 's/"36:m0 = 55.0"/"36:m0 = 60.0"/' -e 's/"36:mMin = 54.5"/"36:mMin = 59.5"/' \
         -e 's/"36:mMax = 55.5"/"36:mMax = 60.5"/' -e 's/"36:mWidth = 1.97327e-15"/"36:mWidth = 3.94654e-16"/' \
         -e 's/"36:tau0 = 100.0"/"36:tau0 = 500.0"/' $F
  (cd $PROD && git diff > $E/pythia_config_slowllp.diff)
  grep -c '60.0\|59.5\|60.5\|3.94654e-16\|500.0' $F
  [ $(grep -c '"36:m0 = 60.0"\|"36:mMin = 59.5"\|"36:mMax = 60.5"\|"36:mWidth = 3.94654e-16"\|"36:tau0 = 500.0"' $F) -eq 5 ] || { echo "config edit failed"; exit 2; }
  touch $PROD/.slowllp_ok
fi
cat $E/pythia_config_slowllp.diff
for k in $(seq $FIRST $LAST); do
  SEED=$((20361218 + 1000 * k))
  OUT=/work/runs/p2_slowllp_b$k
  DST=$E/block_$k
  if [ -f $DST/SHA256SUMS ]; then echo "block $k done, skip"; continue; fi
  rm -rf $OUT
  echo "=== slow-LLP block $k seed $SEED start $(date -Is)"
  /usr/bin/time -v /opt/cml-venv/bin/python - > /work/runs/p2_slowllp_b$k.log 2>&1 <<PY
from colliderml.simulate import simulate
r = simulate(channel="higgs_portal", events=50, pileup=0, seed=$SEED, output_dir="$OUT", threads=8,
             image="localhost/offset4d/sw-pr8-ddg4fix:1", particle_flow=False, runtime="podman", prod_root="$PROD")
print(r)
PY
  rc=$?
  grep -E "Elapsed|Maximum resident" /work/runs/p2_slowllp_b$k.log
  echo "=== slow-LLP block $k exit $rc end $(date -Is)"
  if [ $rc -ne 0 ]; then tail -30 /work/runs/p2_slowllp_b$k.log; exit $rc; fi
  mkdir -p /mnt/e/Q4D-LRT/outputs/phase2/logs
  cp /work/runs/p2_slowllp_b$k.log /mnt/e/Q4D-LRT/outputs/phase2/logs/gen_slowllp_block_$k.log
  mkdir -p $DST
  cd $OUT/runs/0
  cp -r tracker_hits tracker_simhits particles tracks $DST/ 2>/dev/null || true
  cp edm4hep.root measurements.root events_signal.hepmc3 merged_events.hepmc3 *.json timing.csv $DST/ 2>/dev/null || true
  [ -d $OUT/configs ] && cp -r $OUT/configs $DST/configs
  [ -f $OUT/pipeline_timing.csv ] && cp $OUT/pipeline_timing.csv $DST/
  (cd $DST && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
  cd /
  du -sh $DST; grep -h "36:" $DST/configs/0/pythia_generation__pythia_config.yaml
done
echo "all slow-LLP blocks done $(date -Is)"
