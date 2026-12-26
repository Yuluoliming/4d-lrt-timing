#!/bin/bash
# W1.2 step 4a: rebuild libDDG4 from the ColliderML DD4hep fork a3fdbc4 + backport of AIDASoft/DD4hep#1717
# (63d1ae1 + be75511), inside the sw:pr-8 image, with the image's own compiler, flags and dependencies.
# Then make a derived image that differs from sw:pr-8 only by libDDG4.so.1.32.  All build dirs: /work (E: VHDX).
set -euo pipefail
IMG=ghcr.io/opendatadetector/sw@sha256:31dc28312308e87d7406c1b494b1eed46e6ae743c3dc9f9bb239e45e9bc5f08c
P=/spack/opt/spack/linux-x86_64/dd4hep-git.a3fdbc4302494ee6dad3e3da460ec42b2b61c99f_master-q5v3piflv3v2bxjbnmvuil6jzlinmze2
B=/work/build; SRC=$B/dd4hep-src; mkdir -p $B
date
if [ ! -d $SRC/.git ]; then
  command -v git >/dev/null || (apt-get update -qq && apt-get install -y -qq git)
  git init -q $SRC && git -C $SRC remote add origin https://github.com/murnanedaniel/DD4hep.git
  git -C $SRC fetch -q --depth 1 origin a3fdbc4302494ee6dad3e3da460ec42b2b61c99f
  git -C $SRC checkout -q FETCH_HEAD
fi
echo "source HEAD: $(git -C $SRC rev-parse HEAD)"
git -C $SRC checkout -q -- DDG4/src/Geant4InputHandling.cpp
python3 /mnt/e/Q4D-LRT/scripts/phase0/backport/apply_backport.py $SRC/DDG4/src/Geant4InputHandling.cpp
git -C $SRC diff --stat
git -C $SRC diff > /mnt/e/Q4D-LRT/outputs/phase0/upstream/dd4hep_a3fdbc4_backport_1717.applied.diff
podman run --rm --entrypoint /bin/bash -v $B:/build "$IMG" -c "
set -euo pipefail
eval \"\$(grep -E '^export (CMAKE_PREFIX_PATH|PKG_CONFIG_PATH|ROOTSYS)=' $P/.spack/spack-build-env.txt)\"
echo \"CMAKE_PREFIX_PATH entries: \$(echo \$CMAKE_PREFIX_PATH | tr ':' '\\n' | wc -l)\"
CMK=\$(ls -d /spack/opt/spack/linux-x86_64/cmake-3.31.11-*/bin/cmake | head -1); echo \"cmake: \$CMK\"
RP=\$(readelf -d $P/lib/libDDG4.so.1.32 | sed -n 's/.*Library rpath: \[\(.*\)\]/\1/p')
echo \"orig RPATH length \${#RP}\"
rm -rf /build/dd4hep-bld && mkdir -p /build/dd4hep-bld && cd /build/dd4hep-bld
CC=/usr/bin/gcc CXX=/usr/bin/g++ \$CMK -G Ninja /build/dd4hep-src -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_DOCS:BOOL=OFF -DDD4HEP_USE_EDM4HEP:BOOL=ON -DDD4HEP_USE_XERCESC:BOOL=ON -DDD4HEP_USE_TBB:BOOL=OFF \
  -DDD4HEP_USE_GEANT4:BOOL=ON -DDD4HEP_USE_LCIO:BOOL=OFF -DDD4HEP_USE_HEPMC3:BOOL=ON -DDD4HEP_USE_GEANT4_UNITS:BOOL=OFF \
  -DDD4HEP_BUILD_DEBUG:BOOL=OFF -DCMAKE_CXX_STANDARD:STRING=20 -DDD4HEP_HEPMC3_COMPRESSION_SUPPORT:BOOL=ON \
  -DDD4HEP_LOAD_ASSIMP:BOOL=OFF -DBUILD_TESTING:BOOL=OFF \
  -DBOOST_ROOT:STRING=/spack/opt/spack/linux-x86_64/boost-1.88.0-ct5yf755tw2zro2uxlzlgew6z2h7i6ra -DBoost_NO_BOOST_CMAKE:BOOL=ON \
  '-DDD4HEP_BUILD_PACKAGES:STRING=DDG4 DDCond DDCAD DDRec DDDetectors DDAlign DDDigi UtilityApps' \
  -DCMAKE_SKIP_BUILD_RPATH=OFF -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON \"-DCMAKE_INSTALL_RPATH=\$RP\" \
  -DCMAKE_SHARED_LINKER_FLAGS=-Wl,--disable-new-dtags > /build/cmake_configure.log 2>&1 || { tail -40 /build/cmake_configure.log; exit 1; }
tail -3 /build/cmake_configure.log
time ninja -j 8 DDG4 > /build/ninja_ddg4.log 2>&1 || { tail -40 /build/ninja_ddg4.log; exit 1; }
tail -2 /build/ninja_ddg4.log
L=\$(find /build/dd4hep-bld -name 'libDDG4.so.1.32' | head -1); echo \"built: \$L\"
mkdir -p /build/ddg4fix && cp -L \$L /build/ddg4fix/libDDG4.so.1.32
readelf -d /build/ddg4fix/libDDG4.so.1.32 | grep -E 'SONAME|RPATH|RUNPATH' | cut -c1-160
NR=\$(readelf -d /build/ddg4fix/libDDG4.so.1.32 | sed -n 's/.*Library rpath: \[\(.*\)\]/\1/p')
[ \"\$NR\" = \"\$RP\" ] && echo 'RPATH identical to original' || echo 'RPATH DIFFERS'
nm -D --defined-only $P/lib/libDDG4.so.1.32 | awk '{print \$NF}' | sort > /build/ddg4fix/syms_orig.txt
nm -D --defined-only /build/ddg4fix/libDDG4.so.1.32 | awk '{print \$NF}' | sort > /build/ddg4fix/syms_new.txt
echo \"exported symbols: orig \$(wc -l < /build/ddg4fix/syms_orig.txt), new \$(wc -l < /build/ddg4fix/syms_new.txt), only-in-orig \$(comm -23 /build/ddg4fix/syms_orig.txt /build/ddg4fix/syms_new.txt | wc -l), only-in-new \$(comm -13 /build/ddg4fix/syms_orig.txt /build/ddg4fix/syms_new.txt | wc -l)\"
comm -3 /build/ddg4fix/syms_orig.txt /build/ddg4fix/syms_new.txt | head -20
ls -l $P/lib/libDDG4.so.1.32 /build/ddg4fix/libDDG4.so.1.32
"
cat > $B/ddg4fix/Containerfile <<CF
FROM $IMG
COPY libDDG4.so.1.32 $P/lib/libDDG4.so.1.32
LABEL offset4d.ddg4fix="DD4hep fork a3fdbc4 + backport AIDASoft/DD4hep#1717 (63d1ae1+be75511), libDDG4.so.1.32 only"
CF
podman build -q -t localhost/offset4d/sw-pr8-ddg4fix:1 -f $B/ddg4fix/Containerfile $B/ddg4fix
podman images --digests | grep -E "ddg4fix|opendatadetector"
sha256sum $B/ddg4fix/libDDG4.so.1.32
date
