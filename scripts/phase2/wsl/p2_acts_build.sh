#!/bin/bash
# Phase 2 P2.2 priority 1: shallow clone of acts-project/acts main and a Core + seeding-unit-test build inside the
# project image + g++-14 (Containerfile.acts-build; base has gcc 13.3, cmake 3.28, boost 1.88, eigen 3.4 from the image's spack tree).  Everything lives in the
# offset4d distro (VHDX on E:) under /work/acts_main; nothing is installed.  Usage: p2_acts_build.sh [jobs]
set -uo pipefail
J=${1:-8}
W=/work/acts_main
mkdir -p $W
podman image exists localhost/offset4d/acts-build:1 || podman build -t localhost/offset4d/acts-build:1 -f /mnt/e/Q4D-LRT/scripts/phase2/wsl/Containerfile.acts-build /mnt/e/Q4D-LRT/scripts/phase2/wsl > $W/image_build.log 2>&1 || { tail -20 $W/image_build.log; exit 2; }
echo "=== start $(date -Is)"
podman run --rm --entrypoint /bin/bash -v $W:$W localhost/offset4d/acts-build:1 -c "
set -e
cd $W
if [ ! -d acts/.git ]; then git clone --depth 1 --branch main https://github.com/acts-project/acts.git acts; fi
cd acts; git log -1 --format='%H %cI %s' | tee $W/HEAD.txt; cd ..
BOOST=\$(dirname \$(dirname \$(find /spack/opt -name BoostConfig.cmake | head -1)))
EIGEN=\$(dirname \$(find /spack/opt -name Eigen3Config.cmake | head -1))
echo boost \$BOOST eigen \$EIGEN
export CMAKE_PREFIX_PATH=\$(dirname \$(dirname \$BOOST)):\$(dirname \$(dirname \$(dirname \$EIGEN)))
rm -rf build; CC=gcc-14 CXX=g++-14 cmake -S acts -B build -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DACTS_BUILD_UNITTESTS=ON \
      -DACTS_USE_SYSTEM_LIBS=OFF -DACTS_BUILD_EXAMPLES=OFF -DACTS_BUILD_PLUGIN_JSON=OFF \
      -DACTS_BUILD_FATRAS=OFF -DACTS_BUILD_ALIGNMENT=OFF -DACTS_BUILD_ODD=OFF > configure.log 2>&1 || { tail -60 configure.log; exit 3; }
tail -5 configure.log
ninja -C build -t targets all | grep -i -E 'Seed' | grep -i unittest | head -40 > seeding_targets.txt; cat seeding_targets.txt
/usr/bin/time -v ninja -C build -j $J ActsCore > build_core.log 2>&1 || { tail -40 build_core.log; exit 4; }
tail -3 build_core.log
"
rc=$?
echo "=== end $(date -Is) rc $rc"
