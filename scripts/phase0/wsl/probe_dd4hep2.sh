#!/bin/bash
set -u
IMG=ghcr.io/opendatadetector/sw@sha256:31dc28312308e87d7406c1b494b1eed46e6ae743c3dc9f9bb239e45e9bc5f08c
P=/spack/opt/spack/linux-x86_64/dd4hep-git.a3fdbc4302494ee6dad3e3da460ec42b2b61c99f_master-q5v3piflv3v2bxjbnmvuil6jzlinmze2
podman run --rm --entrypoint /bin/bash "$IMG" -c "
cat $P/.spack/spack-configure-args.txt; echo
zcat $P/.spack/spack-build-out.txt.gz | grep -m3 -E 'CMAKE_CXX_COMPILER|The CXX compiler identification'
readelf -d $P/lib/libDDG4Plugins.so | grep -E 'RPATH|RUNPATH' | cut -c1-200
readelf -d $P/lib/libDDG4.so | grep -E 'SONAME|NEEDED' | head -30
grep -n -E 'spack|view|LD_LIBRARY|ROOT_INCLUDE' /etc/profile.d/* 2>/dev/null | head; env | grep -i -E 'spack|^PATH|LD_LIB|ROOT_INC|CMAKE_PREFIX' | cut -c1-300
"
/opt/cml-venv/bin/colliderml simulate --help 2>&1 | head -80
