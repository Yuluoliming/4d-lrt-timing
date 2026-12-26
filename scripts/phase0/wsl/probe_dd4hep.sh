#!/bin/bash
# Probe the sw:pr-8 image: DD4hep install prefix, spack spec (patches, variants), build tools, ACTS info.
set -u
IMG=ghcr.io/opendatadetector/sw@sha256:31dc28312308e87d7406c1b494b1eed46e6ae743c3dc9f9bb239e45e9bc5f08c
podman run --rm --entrypoint /bin/bash "$IMG" -c '
P=$(dirname $(dirname $(find / -name libDDG4.so -not -path "*/proc/*" 2>/dev/null | head -1)))
echo "DD4HEP_PREFIX=$P"
ls $P/lib | head -50
ls $P/.spack 2>/dev/null
python3 - <<PY
import json,glob
f=glob.glob("$P/.spack/spec.json")
if f:
    d=json.load(open(f[0]))["spec"]["nodes"][0]
    print("name",d["name"],"version",d["version"])
    print("variants",{k:v for k,v in d.get("parameters",{}).items()})
    print("patches",d.get("patches"))
PY
ls $P/.spack/archived-files 2>/dev/null; find $P/.spack -name "*.patch" 2>/dev/null
strings $P/lib/libDDG4.so | grep -c FullTruth; ls $P/lib | grep -i -E "FullTruth|DDG4"
which cmake g++ make ninja; cmake --version | head -1; g++ --version | head -1
cat $P/.spack/spack-build-out.txt 2>/dev/null | grep -m5 -E "cmake.*-D|CMAKE_CXX_STANDARD"
ls $P/.spack/
'
