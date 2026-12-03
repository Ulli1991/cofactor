#!/bin/bash
# cofactor's own regression tests: extractor and CLI (Python), check/report library (C++, plain g++ or clang++).
# No Enzyme needed. Exit 0 only if everything passes.
set -u
cd "$(dirname "$0")/.."
CXX=${CXX:-g++}
TMP=$(mktemp -d)
rc=0
echo "== python tests"
python3 -m unittest discover -s tests -p 'test_*.py' -v || rc=1
echo "== check/report library"
$CXX -std=c++14 -Wall -Werror -Ilib tests/test_checks.cc -o $TMP/t_checks && $TMP/t_checks || rc=1
echo "== check/report library, forward-only build (incomplete runs exit 2)"
$CXX -std=c++14 -Wall -Werror -Ilib -DFWD_ONLY tests/test_checks.cc -o $TMP/t_checks_fwd && $TMP/t_checks_fwd || rc=1
echo "== Kokkos host shim & kepler_symplectic extraction"
PYTHONPATH=lib python3 examples/kepler_symplectic/.cofactor/checks/symplectic/spec.py examples/kepler_symplectic $TMP/gen $TMP/man || rc=1
cat << 'EOF' > $TMP/t_kokkos.cc
#include "cofactor_kokkos.h"
KOKKOS_INLINE_FUNCTION double sq_sum(Kokkos::UnmanagedView1D<double> v) { return Kokkos::sqrt(v(0)*v(0) + Kokkos::max(v(1), 0.0)); }
int main() { double d[2] = {3.0, 16.0}; Kokkos::UnmanagedView1D<double> v{d, 2}; return (sq_sum(v) == 5.0) ? 0 : 1; }
EOF
$CXX -std=c++17 -Wall -Werror -Ilib $TMP/t_kokkos.cc -o $TMP/t_kokkos && $TMP/t_kokkos || rc=1
rm -rf $TMP
echo "== $([ $rc = 0 ] && echo ALL TESTS PASSED || echo TESTS FAILED)"
exit $rc
