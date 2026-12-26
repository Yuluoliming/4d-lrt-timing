#!/bin/bash
# Give the rebuilt libDDG4.so.1.32 exactly the RPATH of the image's original (DT_RPATH), then rebuild the derived image.
set -euo pipefail
IMG=ghcr.io/opendatadetector/sw@sha256:31dc28312308e87d7406c1b494b1eed46e6ae743c3dc9f9bb239e45e9bc5f08c
P=/spack/opt/spack/linux-x86_64/dd4hep-git.a3fdbc4302494ee6dad3e3da460ec42b2b61c99f_master-q5v3piflv3v2bxjbnmvuil6jzlinmze2
B=/work/build
command -v patchelf >/dev/null || (apt-get update -qq && apt-get install -y -qq patchelf)
RP=$(podman run --rm --entrypoint /bin/bash "$IMG" -c "readelf -d $P/lib/libDDG4.so.1.32" | sed -n 's/.*Library rpath: \[\(.*\)\]/\1/p')
echo "orig RPATH length ${#RP}"
patchelf --force-rpath --set-rpath "$RP" $B/ddg4fix/libDDG4.so.1.32
NR=$(readelf -d $B/ddg4fix/libDDG4.so.1.32 | sed -n 's/.*Library rpath: \[\(.*\)\]/\1/p')
readelf -d $B/ddg4fix/libDDG4.so.1.32 | grep -c RUNPATH || true
[ "$NR" = "$RP" ] && echo "RPATH identical to original" || { echo "RPATH DIFFERS"; exit 1; }
podman rmi -f localhost/offset4d/sw-pr8-ddg4fix:1 >/dev/null 2>&1 || true
podman build -q -t localhost/offset4d/sw-pr8-ddg4fix:1 -f $B/ddg4fix/Containerfile $B/ddg4fix
# smoke test: the library loads inside the derived image and resolves all its dependencies
podman run --rm --entrypoint /bin/bash localhost/offset4d/sw-pr8-ddg4fix:1 -c "
sha256sum $P/lib/libDDG4.so.1.32; ldd $P/lib/libDDG4.so.1.32 | grep -c 'not found' || true
strings $P/lib/libDDG4.so.1.32 | grep -c 'V4 is here' || true"
podman images --digests | grep ddg4fix
sha256sum $B/ddg4fix/libDDG4.so.1.32
