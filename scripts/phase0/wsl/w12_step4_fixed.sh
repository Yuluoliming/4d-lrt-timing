#!/bin/bash
# W1.2 step 4b: same pinned pipeline as step 1, but with the derived image whose only change is libDDG4.so.1.32
# rebuilt with the AIDASoft/DD4hep#1717 backport.  higgs_portal, pile-up 0, 50 events, same seed as step 1.
set -uo pipefail
export COLLIDERML_CACHE=/work/cache
OUT=/work/runs/w12_hp_pu0_fixed_n50
date; free -g | head -2
podman images --digests | grep ddg4fix
/usr/bin/time -v /opt/cml-venv/bin/colliderml simulate --channel higgs_portal --events 50 --pileup 0 --seed 20261218 \
    --threads 8 --no-particle-flow --local --runtime podman --image localhost/offset4d/sw-pr8-ddg4fix:1 --output "$OUT"
rc=$?
date; echo "exit $rc"; du -sh "$OUT"
bash /mnt/e/Q4D-LRT/scripts/phase0/wsl/w12_genonly.sh 5000 20261218 genonly_s_decay_n5000_rerun_arrays
date
