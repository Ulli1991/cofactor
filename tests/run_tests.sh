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
int main() {
    double d[2] = {3.0, 16.0};
    Kokkos::UnmanagedView1D<double> v{d, 2};
    int cnt = 2;
    int prev = Kokkos::atomic_fetch_add(&cnt, 3);
    if (prev != 2 || cnt != 5) return 2;
    return (sq_sum(v) == 5.0) ? 0 : 1;
}
EOF
$CXX -std=c++17 -Wall -Werror -Ilib $TMP/t_kokkos.cc -o $TMP/t_kokkos && $TMP/t_kokkos || rc=1
echo "== Unified AD wrapper (cofactor_ad.h: fwd_deriv, fwd_grad, fwd_jacobian, has_reverse_ad)"
cat << 'EOF' > $TMP/t_ad.cc
#include <cmath>
#include "cofactor_ad.h"
int main() {
    auto f = [](auto x) { return x * x * x - 2.0 * x; };
    double d = cofactor::fwd_deriv(f, 3.0);
    if (std::fabs(d - 25.0) > 1e-14) return 1;
    double x2[2] = {2.0, 5.0}, g[2] = {0, 0};
    cofactor::fwd_grad([](const auto *v) { return v[0] * v[0] * v[1]; }, x2, 2, g);
    if (std::fabs(g[0] - 20.0) > 1e-14 || std::fabs(g[1] - 4.0) > 1e-14) return 2;
    double J[4] = {0}, yp[2] = {0};
    cofactor::fwd_jacobian([](const auto *v, auto *y) {
        y[0] = v[0] * v[1];
        y[1] = v[0] + 3.0 * v[1];
    }, x2, 2, J, 2, yp);
    if (std::fabs(yp[0] - 10.0) > 1e-14 || std::fabs(yp[1] - 17.0) > 1e-14) return 3;
    if (std::fabs(J[0] - 5.0) > 1e-14 || std::fabs(J[1] - 2.0) > 1e-14 ||
        std::fabs(J[2] - 1.0) > 1e-14 || std::fabs(J[3] - 3.0) > 1e-14) return 4;
    if (cofactor::has_reverse_ad()) {
        double r = cofactor::rev_deriv([](double x) { return x * x * x - 2.0 * x; }, 3.0);
        if (std::fabs(r - 25.0) > 1e-14) return 5;
    } else {
        if (!std::isnan(cofactor::rev_deriv([](double x) { return x * x; }, 3.0))) return 6;
    }
    return 0;
}
EOF
$CXX -std=c++14 -Wall -Werror -Ilib -DCOFACTOR_DUAL_AD $TMP/t_ad.cc -o $TMP/t_ad_dual && $TMP/t_ad_dual || rc=1
if ./bin/cofactor check-env 2>/dev/null | grep -q "^ad_backend: enzyme"; then
    ENZ_PLUG=$(./bin/cofactor check-env | awk '/^enzyme plugin:/ {print $3}')
    $CXX -std=c++14 -O2 -ffp-contract=off -fplugin="$ENZ_PLUG" -mllvm -enzyme-loose-types=1 -mllvm -enzyme-globals-default-inactive=1 -Wall -Werror -Ilib $TMP/t_ad.cc -o $TMP/t_ad_enz && $TMP/t_ad_enz || rc=1
fi
echo "== Dual header, operation by operation: primal bitwise, derivative vs independent reference (tests/test_dual.cc)"
# compiled like a harness (-O2 -ffp-contract=off) and unoptimised; the test also checks that it is not FMA-contracted
for opt in -O2 -O0; do
    if $CXX -std=c++14 $opt -ffp-contract=off -Wall -Ilib -Itests tests/test_dual.cc -o $TMP/t_dual_full; then
        $TMP/t_dual_full > $TMP/t_dual_full.log 2>&1 || { grep -m 20 "TEST FAIL" $TMP/t_dual_full.log; rc=1; }
        tail -2 $TMP/t_dual_full.log | head -1
    else
        rc=1
    fi
done
echo "== constructs that would be silently wrong must not compile (tests/compile_fail)"
bash tests/compile_fail.sh > $TMP/compile_fail.log 2>&1 || { cat $TMP/compile_fail.log; rc=1; }
tail -1 $TMP/compile_fail.log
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
    /* the primal of a Dual computation is bitwise the double computation, and derivatives survive tiny denominators */
    for (double a = 0.1; a < 100; a *= 1.0137) for (double b = 3.0; b < 50; b += 0.7) {
        Dual q = Dual(a, 1.0); q /= Dual(b);
        if ((Dual(a, 1.0) / b).v != a / b || (Dual(a, 1.0) / Dual(b)).v != a / b || (a / Dual(b, 1.0)).v != a / b || q.v != a / b) return 4;
    }
    Dual s = Dual(1e-170, 1.0) / Dual(1e-170);
    if (std::fabs(s.d / 1e170 - 1.0) > 1e-15) return 5;
    Dual r = 1e-200 / Dual(1e-170, 1.0);
    if (std::fabs(r.d / -1e140 - 1.0) > 1e-15) return 6;
    /* self-aliasing compound assignments x *= x, x /= x, z *= z, z /= z */
    Dual sx(3.0, 2.0);
    sx /= sx;
    if (std::fabs(sx.v - 1.0) > 1e-15 || std::fabs(sx.d) > 1e-15) return 7;
    Dual sm(3.0, 2.0);
    sm *= sm;
    if (std::fabs(sm.v - 9.0) > 1e-15 || std::fabs(sm.d - 12.0) > 1e-15) return 8;
    DualComplex sc(Dual(3.0, 1.0), Dual(4.0, -2.0));
    sc /= sc;
    if (std::fabs(sc.real().v - 1.0) > 1e-15 || std::fabs(sc.imag().v) > 1e-15 ||
        std::fabs(sc.real().d) > 1e-15 || std::fabs(sc.imag().d) > 1e-15) return 9;
    /* pow(Dual, Dual) and pow(double, Dual) for x <= 0 with active exponent must propagate NaN, never silently drop y.d */
    Dual p_neg = pow(Dual(-2.0, 0.0), Dual(2.0, 1.0));
    if (!std::isnan(p_neg.d)) return 10;
    Dual p_neg_c = pow(-2.0, Dual(2.0, 1.0));
    if (!std::isnan(p_neg_c.d)) return 11;
    Dual p_zero = pow(Dual(0.0, 0.0), Dual(2.0, 1.0));
    if (!std::isnan(p_zero.d)) return 12;
    Dual p_neg_inact = pow(Dual(-2.0, 1.0), Dual(3.0, 0.0));
    if (std::fabs(p_neg_inact.v - (-8.0)) > 1e-15 || std::fabs(p_neg_inact.d - 12.0) > 1e-15) return 13;
    /* copysign, fmod, trunc, round, hypot scale invariance */
    Dual cs1 = copysign(Dual(3.5, 2.0), Dual(-1.0, 5.0));
    Dual cs2 = copysign(Dual(-3.5, 2.0), 1.0);
    if (cs1.v != -3.5 || cs1.d != -2.0 || cs2.v != 3.5 || cs2.d != -2.0) return 14;
    Dual fm = fmod(Dual(8.25, 3.0), Dual(2.5, 0.4));
    /* 8.25 - trunc(8.25/2.5)*2.5 = 8.25 - 3*2.5 = 0.75; d = 3.0 - 3*0.4 = 1.8 */
    if (std::fabs(fm.v - 0.75) > 1e-15 || std::fabs(fm.d - 1.8) > 1e-15) return 15;
    Dual tr = trunc(Dual(-2.7, 4.0)), rd = round(Dual(2.6, 4.0));
    if (tr.v != -2.0 || tr.d != 0.0 || rd.v != 3.0 || rd.d != 0.0) return 16;
    Dual hy = hypot(Dual(3e200, 1.0), Dual(4e200, 0.0));
    if (std::fabs(hy.v / 5e200 - 1.0) > 1e-15 || std::fabs(hy.d - 0.6) > 1e-15) return 17;
    /* integer std::min / std::max inside a re-typed block (#define std cofactor_dual_std, #define double cofactor::Dual) */
    {
#define std cofactor_dual_std
#define double cofactor::Dual
        int ia = 3, ib = 7;
        int imin = std::min(ia, ib), imax = std::max(ia, ib);
        double da(3.0, 1.0), db(7.0, 2.0);
        double dmin = std::min(da, db), dmax = std::max(da, 5.0);
        double dcs = std::copysign(da, -1.0), dfm = std::fmod(db, da);
        double dtr = std::trunc(da), drd = std::round(db);
#undef double
#undef std
        if (imin != 3 || imax != 7) return 18;
        if (dmin.v != 3.0 || dmin.d != 1.0 || dmax.v != 5.0 || dmax.d != 0.0) return 19;
        if (dcs.v != -3.0 || dcs.d != -1.0 || std::fabs(dfm.v - 1.0) > 1e-15 || std::fabs(dfm.d - 0.0) > 1e-15) return 20;
        if (dtr.v != 3.0 || drd.v != 7.0) return 21;
    }
    return 0;
}
EOF
$CXX -std=c++14 -Wall -Werror -Ilib $TMP/t_dual.cc -o $TMP/t_dual && $TMP/t_dual || rc=1
COFACTOR_WORK=$TMP/work ./bin/cofactor run examples/kepler_symplectic/symplectic > $TMP/run.log 2>&1 || rc=1
grep -q "2/2 configs as expected" $TMP/run.log || { cat $TMP/run.log; rc=1; }
# without Enzyme, c_cooling's reverse-mode row cannot run: the clean config must come out INCOMPLETE, never PASS
if ! ./bin/cofactor check-env 2>/dev/null | grep -q "^ad_backend: enzyme"; then
    # ... and that is the declared, expected outcome there (reverse_rows): 2/2 as expected, exit code 2
    COFACTOR_WORK=$TMP/work ./bin/cofactor run examples/c_cooling/cooling > $TMP/run2.log 2>&1; run2_rc=$?
    [ $run2_rc -eq 2 ] || { echo "TEST FAIL: c_cooling on a forward-only backend must exit 2 (incomplete), got $run2_rc"; rc=1; }
    grep -Eq "clean +INCOMPLETE +\(expected on a forward-only backend" $TMP/run2.log || { cat $TMP/run2.log; rc=1; }
    grep -Eq "planted_bug +FAIL +\(expected: fails on .*forward-only backend" $TMP/run2.log || { cat $TMP/run2.log; rc=1; }
    grep -q "2/2 configs as expected" $TMP/run2.log || { echo "TEST FAIL: c_cooling 2/2 as expected on a forward-only backend"; rc=1; }
fi
echo "== template check must never pass untouched"
mkdir -p $TMP/t_tmpl_proj/TODO/path/to
cat << 'EOF' > $TMP/t_tmpl_proj/TODO/path/to/file.c
double my_function(double x) { return x * x; }
EOF
./bin/cofactor init -C $TMP/t_tmpl_proj > /dev/null 2>&1 || rc=1
COFACTOR_WORK=$TMP/work ./bin/cofactor run $TMP/t_tmpl_proj/.cofactor/checks/example -s $TMP/t_tmpl_proj > $TMP/tmpl.log 2>&1
tmpl_rc=$?
if [ $tmpl_rc -eq 0 ] || ! grep -q "(1) TODO: hand derivative = Enzyme.*NOT RUN" $TMP/tmpl.log; then
    echo "TEST FAIL: untouched template row (1) did not stay NOT RUN (exit $tmpl_rc)"
    cat $TMP/tmpl.log
    rc=1
fi
rm -rf $TMP
echo "== $([ $rc = 0 ] && echo ALL TESTS PASSED || echo TESTS FAILED)"
exit $rc
