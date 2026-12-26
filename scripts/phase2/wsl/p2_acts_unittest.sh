#!/bin/bash
# Phase 2 P2.2 priority 1: add the time-cut unit test (outputs/phase2/acts_pr/SeedFinderTimeCutTests.cpp) to the ACTS
# main clone of p2_acts_build.sh, build the seeding unit tests and run them; write the patch (git diff against main HEAD).
# Usage: p2_acts_unittest.sh [jobs]
set -uo pipefail
J=${1:-8}
W=/work/acts_main
O=/mnt/e/Q4D-LRT/outputs/phase2/acts_pr
cp $O/SeedFinderTimeCutTests.cpp $W/acts/Tests/UnitTests/Core/Seeding/SeedFinderTimeCutTests.cpp
echo "=== start $(date -Is)"
podman run --rm --entrypoint /bin/bash -v $W:$W localhost/offset4d/acts-build:1 -c "
set -e
cd $W/acts
grep -q SeedFinderTimeCut Tests/UnitTests/Core/Seeding/CMakeLists.txt || sed -i 's/^add_unittest(DoubletSeedFinder DoubletSeedFinderTests.cpp)$/add_unittest(DoubletSeedFinder DoubletSeedFinderTests.cpp)\nadd_unittest(SeedFinderTimeCut SeedFinderTimeCutTests.cpp)/' Tests/UnitTests/Core/Seeding/CMakeLists.txt
git add -N Tests/UnitTests/Core/Seeding/SeedFinderTimeCutTests.cpp
git diff > $W/time_cut_tests.patch
git log -1 --format='%H %cI %s'
cd $W
/usr/bin/time -v ninja -C build -j $J ActsUnitTestSeedFinderTimeCut ActsUnitTestDoubletSeedFinder ActsUnitTestBroadTripletSeedFilter ActsUnitTestSortByCotTheta > build_tests.log 2>&1 || { tail -60 build_tests.log; exit 4; }
tail -3 build_tests.log
for t in SeedFinderTimeCut DoubletSeedFinder BroadTripletSeedFilter SortByCotTheta; do
  echo \"--- ActsUnitTest\$t\"; build/bin/ActsUnitTest\$t --log_level=test_suite --report_level=short 2>&1 | tail -25
done
"
rc=$?
cp $W/time_cut_tests.patch $O/time_cut_tests.patch 2>/dev/null
cp $W/build_tests.log $O/build_tests.log 2>/dev/null
echo "=== end $(date -Is) rc $rc"
