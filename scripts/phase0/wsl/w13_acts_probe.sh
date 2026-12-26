#!/bin/bash
# W1.3 (scoped down per the 2026-12-18 decision): which ACTS is in sw:pr-8, does GridTripletSeedingAlgorithm have the
# acts#6101 time-cut switches, and where are full_chain_odd_LRT_second_pass.py and its configs.
set -uo pipefail
IMG=ghcr.io/opendatadetector/sw@sha256:31dc28312308e87d7406c1b494b1eed46e6ae743c3dc9f9bb239e45e9bc5f08c
P=$(ls -d /work/cache/simulate/production/*/ | head -1)
podman run --rm --entrypoint /bin/bash -v "$P":/workspace:ro "$IMG" -c '
source /workspace/scripts/cli/docker_stage_env.sh sim >/dev/null 2>&1
A=$(ls -d /spack/opt/spack/linux-x86_64/acts-* | head -1); echo "ACTS_PREFIX=$A"
python3 - <<PY
import json, glob
d = json.load(open(glob.glob("$A/.spack/spec.json")[0]))["spec"]["nodes"][0]
print("spack acts version:", d["version"]); print("variants commit:", d.get("parameters", {}).get("commit"))
print("git url:", d.get("parameters", {}).get("git"), "| patches:", d.get("patches"))
PY
python3 - <<PY
import acts, acts.examples
v = getattr(acts, "version", None)
print("acts module:", acts.__file__)
print("acts.version:", {k: getattr(v, k) for k in dir(v) if not k.startswith("_")} if v else None)
C = acts.examples.GridTripletSeedingAlgorithm.Config()
names = [a for a in dir(C) if not a.startswith("_")]
print("GridTripletSeedingAlgorithm.Config has useTimeDoubletCut:", hasattr(C, "useTimeDoubletCut"),
      "useTimeTripletCut:", hasattr(C, "useTimeTripletCut"))
print("Config attributes containing time/Time:", [a for a in names if "ime" in a])
print("seeding algorithms:", sorted(a for a in dir(acts.examples) if "Seed" in a))
PY
grep -rl -E "useTimeDoubletCut|useTimeTripletCut" $A/include 2>/dev/null | head; echo "headers with time switches: $(grep -rl -E "useTimeDoubletCut|useTimeTripletCut" $A/include 2>/dev/null | wc -l)"
find / -name "full_chain_odd_LRT_second_pass.py" -not -path "/proc/*" 2>/dev/null
find / -name "odd-short-strip-spacepoint-selection.json" -not -path "/proc/*" 2>/dev/null | head -3
find / -name "odd-digi-smearing-config.json" -not -path "/proc/*" 2>/dev/null | head -3
nproc; python3 -c "import acts.examples.odd as o; print(o.getOpenDataDetectorDirectory())"
'
