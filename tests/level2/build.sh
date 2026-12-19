#!/bin/bash
# Builds tests/level2/protocol in build_Level2, in Release, with the library of
# this tree. It needs the Release dependencies of Conan (make release) and the
# sources of Platform:
#
#   PLATFORM_SOURCE=~/Code/cpp/Platform tests/level2/build.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
PLATFORM_SOURCE=${PLATFORM_SOURCE:-$HOME/Code/cpp/Platform}
TOOLCHAIN=build_Release/build/Release/generators/conan_toolchain.cmake
[ -f "$TOOLCHAIN" ] || { echo "Not found: $TOOLCHAIN (run make release)"; exit 1; }
cmake -S tests/level2 -B build_Level2 -DCMAKE_TOOLCHAIN_FILE="$PWD/$TOOLCHAIN" -DCMAKE_BUILD_TYPE=Release \
    -DPLATFORM_SOURCE="$PLATFORM_SOURCE" > build_Level2.log 2>&1 || { tail -30 build_Level2.log; exit 1; }
cmake --build build_Level2 --parallel "${JOBS:-$(nproc 2>/dev/null || sysctl -n hw.ncpu)}" >> build_Level2.log 2>&1 || { grep -E "error" -A6 build_Level2.log | head -60; exit 1; }
rm build_Level2.log
echo "OK: build_Level2/protocol build_Level2/memory"
