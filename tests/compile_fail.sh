#!/bin/bash
# Each tests/compile_fail/*.cc must FAIL to compile, and the compiler output must contain the text after
# "// EXPECT-ERROR: " on its first line: constructs that would be silently wrong have to stop with a readable message.
# usage: bash tests/compile_fail.sh [directory with a cofactor_dual.h to test instead of lib/ (searched first)]     exit 0 = every file failed as expected
cd "$(dirname "$0")/.."
INC=${1:-lib}; CXX=${CXX:-g++}; rc=0; n=0
for f in tests/compile_fail/*.cc; do
    want=$(head -1 "$f" | sed -n 's|^// EXPECT-ERROR: ||p')
    [ -n "$want" ] || { echo "TEST FAIL: $f: no '// EXPECT-ERROR: ' line"; rc=1; continue; }
    n=$((n + 1))
    out=$($CXX -std=c++14 -fsyntax-only -DCOFACTOR_DUAL_AD -I"$INC" -Ilib "$f" 2>&1)
    if [ $? -eq 0 ]; then echo "TEST FAIL: $f compiles; expected an error containing: $want"; rc=1
    elif ! printf '%s' "$out" | grep -qF -- "$want"; then
        echo "TEST FAIL: $f fails to compile, but without the expected message: $want"; printf '%s\n' "$out" | grep -m2 "error" ; rc=1
    else echo "TEST ok: $f does not compile: $want"; fi
done
echo "compile_fail: $n files, $([ $rc = 0 ] && echo PASSED || echo FAILED)"
exit $rc
