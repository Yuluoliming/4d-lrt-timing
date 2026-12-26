#!/bin/bash
IMG=ghcr.io/opendatadetector/sw@sha256:31dc28312308e87d7406c1b494b1eed46e6ae743c3dc9f9bb239e45e9bc5f08c
podman run --rm --entrypoint /bin/bash "$IMG" -c '
F=/spack/opt/spack/linux-x86_64/dd4hep-git.a3fdbc4302494ee6dad3e3da460ec42b2b61c99f_master-q5v3piflv3v2bxjbnmvuil6jzlinmze2/.spack/spack-build-env.txt
grep -n -E "CMAKE_PREFIX_PATH|ROOTSYS" $F | cut -c1-300
ls /spack/opt/spack/linux-x86_64 | grep -E "^(root|geant4|edm4hep|podio|hepmc3|xerces-c|boost|clhep|vdt|tbb|nlohmann)-" 
ls -d /opt/view* /spack/var/spack/environments/*/.spack-env/view 2>/dev/null; cat /etc/profile.d/*spack* 2>/dev/null | head
'
