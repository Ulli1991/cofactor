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
echo "== Dual / DualComplex IEEE-754 forward-mode AD & out-of-the-box cofactor run"
cat << 'EOF' > $TMP/t_dual.cc
#include <cmath>
#include "cofactor_dual.h"
int main() {
    Dual x(2.5, 1.0);
    Dual f = exp(-0.3 * x) * sin(x * x) / sqrt(1.0 + x * x);
    double xv = 2.5;
    double exact_v = std::exp(-0.3 * xv) * std::sin(xv * xv) / std::sqrt(1.0 + xv * xv);
    double exact_d = std::exp(-0.3 * xv) * ((-0.3 * std::sin(xv * xv) + 2.0 * xv * std::cos(xv * xv)) / std::sqrt(1.0 + xv * xv)
                     - std::sin(xv * xv) * xv / std::pow(1.0 + xv * xv, 1.5));
    if (std::fabs(f.v - exact_v) > 1e-15 || std::fabs(f.d - exact_d) > 1e-15) return 1;
    Dual theta(0.7, 1.0);
    DualComplex z = exp(DualComplex(Dual(0.2, 0.0), theta));
    if (std::fabs(z.real().d - (-std::exp(0.2) * std::sin(0.7))) > 1e-15) return 2;
    if (std::fabs(z.imag().d - ( std::exp(0.2) * std::cos(0.7))) > 1e-15) return 3;
    return 0;
}
EOF
$CXX -std=c++14 -Wall -Werror -Ilib $TMP/t_dual.cc -o $TMP/t_dual && $TMP/t_dual || rc=1
COFACTOR_WORK=$TMP/work ./bin/cofactor run examples/kepler_symplectic/symplectic --accept > $TMP/run.log 2>&1 || rc=1
grep -q "2/2 configs as expected" $TMP/run.log || { cat $TMP/run.log; rc=1; }
rm -rf $TMP
echo "== $([ $rc = 0 ] && echo ALL TESTS PASSED || echo TESTS FAILED)"
exit $rc
