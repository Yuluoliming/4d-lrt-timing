#!/bin/bash
podman run --rm --entrypoint /bin/bash localhost/offset4d/sw-pr8-ddg4fix:1 -c '
which cmake g++ gcc ninja git make 2>&1
cmake --version | head -1; g++ --version | head -1
ls -d /opt/* 2>&1 | head -20
echo "--- cmake configs"
find / \( -name "BoostConfig.cmake" -o -name "Eigen3Config.cmake" -o -name "Pythia8Config.cmake" -o -name "ActsConfig.cmake" \) 2>/dev/null | grep -v "^/proc" | head
echo "--- pythia"
find / -name "pythia8-config" 2>/dev/null | head -2
for p in $(find / -name "pythia8-config" 2>/dev/null | head -1); do $p --version; done
find / -path "*Pythia8/Pythia.h" 2>/dev/null | head -2
'
