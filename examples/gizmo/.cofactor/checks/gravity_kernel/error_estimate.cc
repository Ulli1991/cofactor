// Rounding-error estimate behind the bars of rows g1 to g4 (bars.txt cites this file). Not run by cofactor.
// The copied kernel code is compiled six times: double and cofactor::Dual (what the harness does), long double and
// forward mode in long double (reference for value and derivative), and EB / forward mode over EB, where EB carries a
// value and a running first-order bound of its accumulated rounding error (Higham, Accuracy and Stability of Numerical
// Algorithms, 2002, section 3.1; unit roundoff 2^-53 per operation). For each row it prints, in the metric of the
// harness (same points, same denominators): the measured error, the error of the hand-coded side and of the AD side
// against long double, the defect of the identity in long double, and the bound. A bar below the bound asks for more
// than double precision arithmetic can deliver for these formulas.
//
// Build and run for kernel K, after 'cofactor extract examples/gizmo/gravity_kernel -c kK -s <GIZMO tree>' (GEN = the gen
// directory that command prints):
//   c++ -std=c++14 -O2 -ffp-contract=off -DKERNEL_FUNCTION=K -DNUMDIMS=3 -DCOFACTOR_DUAL_AD -I$GEN -I<cofactor>/lib \
//       error_estimate.cc -o error_estimate && ./error_estimate
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <type_traits>
#include <vector>
#include "cofactor_dual.h"
#include "ext_kernel_defs.h"
struct EB {   // value and bound of the accumulated absolute rounding error
    double v, e;
    EB() : v(0), e(0) {}
    template <typename S, typename = typename std::enable_if<std::is_arithmetic<S>::value>::type> EB(S x) : v((double)x), e(0) {}
    EB(double x, double err) : v(x), e(err) {}
};
static const double U = 0x1p-53;
static inline EB operator+(EB a, EB b) { double v = a.v + b.v; return EB(v, a.e + b.e + U * std::fabs(v)); }
static inline EB operator-(EB a, EB b) { double v = a.v - b.v; return EB(v, a.e + b.e + U * std::fabs(v)); }
static inline EB operator*(EB a, EB b) { double v = a.v * b.v; return EB(v, std::fabs(a.v) * b.e + std::fabs(b.v) * a.e + U * std::fabs(v)); }
static inline EB operator/(EB a, EB b) { double v = a.v / b.v; return EB(v, (a.e + std::fabs(v) * b.e) / std::fabs(b.v) + U * std::fabs(v)); }
static inline EB operator-(EB a) { return EB(-a.v, a.e); }
static inline EB &operator+=(EB &a, EB b) { a = a + b; return a; }
static inline EB &operator-=(EB &a, EB b) { a = a - b; return a; }
static inline EB &operator*=(EB &a, EB b) { a = a * b; return a; }
static inline EB &operator/=(EB &a, EB b) { a = a / b; return a; }
static inline bool operator<(EB a, EB b) { return a.v < b.v; }
static inline bool operator>=(EB a, EB b) { return a.v >= b.v; }
static inline bool operator==(EB a, EB b) { return a.v == b.v; }
template <class T> struct D {   // forward mode with the formulas of cofactor::Dual
    T v, d;
    D() : v(0), d(0) {}
    template <typename S, typename = typename std::enable_if<std::is_arithmetic<S>::value>::type> D(S x) : v(x), d(0) {}
    D(T x, T dx) : v(x), d(dx) {}
    D(const D &) = default;
    template <class X> D &operator*=(const X &o) { *this = *this * D(o); return *this; }
    template <class X> D &operator/=(const X &o) { *this = *this / D(o); return *this; }
    template <class X> D &operator+=(const X &o) { *this = *this + D(o); return *this; }
    template <class X> D &operator-=(const X &o) { *this = *this - D(o); return *this; }
};
template <class T> static inline D<T> operator+(D<T> a, D<T> b) { return D<T>(a.v + b.v, a.d + b.d); }
template <class T> static inline D<T> operator-(D<T> a, D<T> b) { return D<T>(a.v - b.v, a.d - b.d); }
template <class T> static inline D<T> operator*(D<T> a, D<T> b) { return D<T>(a.v * b.v, a.d * b.v + a.v * b.d); }
template <class T> static inline D<T> operator/(D<T> a, D<T> b) { T q = a.v / b.v; return D<T>(q, (a.d - q * b.d) / b.v); }
template <class T> static inline D<T> operator-(D<T> a) { return D<T>(-a.v, -a.d); }
#define MIX(op) \
    template <class T, class S, class = typename std::enable_if<std::is_arithmetic<S>::value>::type> static inline D<T> operator op(D<T> a, S b) { return a op D<T>(b); } \
    template <class T, class S, class = typename std::enable_if<std::is_arithmetic<S>::value>::type> static inline D<T> operator op(S a, D<T> b) { return D<T>(a) op b; }
MIX(+) MIX(-) MIX(*) MIX(/)
template <class T> static inline bool operator<(D<T> a, double b) { return a.v < T(b); }
template <class T> static inline bool operator>=(D<T> a, double b) { return a.v >= T(b); }
template <class T> static inline bool operator<(D<T> a, int b) { return a.v < T(b); }
template <class T> static inline bool operator>=(D<T> a, int b) { return a.v >= T(b); }

namespace p_ns {
#include "ext_kernel_fun.h"
}
namespace dual_ns {
#define double cofactor::Dual
#include "ext_kernel_fun.h"
#undef double
}
namespace l_ns {
#define double long double
#include "ext_kernel_fun.h"
#undef double
}
namespace dl_ns {
#define double D<long double>
#include "ext_kernel_fun.h"
#undef double
}
namespace eb_ns {
#define double EB
#include "ext_kernel_fun.h"
#undef double
}
namespace deb_ns {
#define double D<EB>
#include "ext_kernel_fun.h"
#undef double
}
typedef long double LD;
static double g(double u, int m) { return p_ns::kernel_gravity(u, 1.0, 1.0, m); }
static LD gl(LD u, int m) { return l_ns::kernel_gravity(u, 1.0L, 1.0L, m); }
static EB ge(double u, int m) { return eb_ns::kernel_gravity(EB(u), EB(1.0), EB(1.0), m); }
static cofactor::Dual gd(double u, int m) { return dual_ns::kernel_gravity(cofactor::Dual(u, 1.0), cofactor::Dual(1.0), cofactor::Dual(1.0), m); }
static D<LD> gdl(double u, int m) { return dl_ns::kernel_gravity(D<LD>((LD)u, 1.0L), D<LD>(1.0), D<LD>(1.0), m); }
static D<EB> gde(double u, int m) { return deb_ns::kernel_gravity(D<EB>(EB(u), EB(1.0)), D<EB>(1.0), D<EB>(1.0), m); }
static double W(double u) { double wk = 0, dwk = 0; p_ns::kernel_main(u, 1.0, 1.0, &wk, &dwk, -1); return wk; }
static EB We(double u) { EB wk, dwk; eb_ns::kernel_main(EB(u), EB(1.0), EB(1.0), &wk, &dwk, -1); return wk; }
static LD Wl(double u) { LD wk = 0, dwk = 0; l_ns::kernel_main((LD)u, 1.0L, 1.0L, &wk, &dwk, -1); return wk; }

struct Row { double meas = 0, hand = 0, ad = 0, ident = 0, bound = 0, bound_hand = 0, um = 0, ub = 0, meas_nofloor = 0, bound_cond = 0; };
static void upd(Row &r, double u, double a, double b, LD aL, LD bL, double ea, double eb, double den, double cond)
{
    double m = std::fabs(a - b) / den;
    if(m > r.meas) {r.meas = m; r.um = u;}
    r.hand = std::fmax(r.hand, (double)std::fabs((LD)a - aL) / den);
    r.ad = std::fmax(r.ad, (double)std::fabs((LD)b - bL) / den);
    r.ident = std::fmax(r.ident, (double)std::fabs(aL - bL) / den);
    if((ea + eb) / den > r.bound) {r.bound = (ea + eb) / den; r.ub = u;}
    r.bound_hand = std::fmax(r.bound_hand, ea / den);
    r.meas_nofloor = std::fmax(r.meas_nofloor, std::fabs(a - b) / cond);
    r.bound_cond = std::fmax(r.bound_cond, (ea + eb) / cond);
}
int main()
{
    const int N = 4000;
    std::vector<double> us; for(int i = 0; i < N; i++) {us.push_back((i + 0.5) / N);}
    double s1 = 0, s2 = 0, s0 = 0, sp = 0;
    for(double u : us) {s1 = fmax(s1, fabs(g(u, 1))); s2 = fmax(s2, fabs(g(u, 2))); s0 = fmax(s0, fabs(g(u, 0))); sp = fmax(sp, fabs(4 * M_PI * W(u)));}
    Row r1, r2, r3, r4;
    double g3_phi = 0, g3_dphi = 0, g3_phi_bound = 0, g3_cond = 0;
    for(double u : us)
    {
        cofactor::Dual P = gd(u, -1), M = gd(u, 1); double dphi = P.d, dm1 = M.d;   /* what the harness uses */
        D<LD> PL = gdl(u, -1), ML = gdl(u, 1);
        D<EB> PE = gde(u, -1), ME = gde(u, 1);
        EB ue(u);
        /* g1 */ { double a = g(u, 1), b = dphi / u; EB be = PE.d / ue;
                   upd(r1, u, a, b, gl(u, 1), PL.d / (LD)u, ge(u, 1).e, be.e, fmax(fabs(b), 1e-3 * s1), s1); }
        /* g2 */ { double a = g(u, 2), b = -dm1 / u; EB be = -(ME.d / ue);
                   upd(r2, u, a, b, gl(u, 2), -ML.d / (LD)u, ge(u, 2).e, be.e, fmax(fabs(b), 1e-3 * s2), s2); }
        /* g3 */ { double a = g(u, 0), b = -(g(u, -1) + u * dphi); EB be = -(PE.v + ue * PE.d);
                   upd(r3, u, a, b, gl(u, 0), -(PL.v + (LD)u * PL.d), ge(u, 0).e, be.e, fmax(fabs(b), 1e-3 * s0), s0); }
        { double den = fmax(fabs(-(g(u, -1) + u * dphi)), 1e-3 * s0);
          g3_phi = fmax(g3_phi, (double)fabsl((LD)g(u, -1) - PL.v) / den); g3_dphi = fmax(g3_dphi, (double)fabsl(u * ((LD)dphi - PL.d)) / den);
          g3_phi_bound = fmax(g3_phi_bound, PE.v.e / den);
          g3_cond = fmax(g3_cond, (fabs(g(u, -1)) + fabs(u * dphi)) / den); }
        /* g4 */ { double a = 3 * g(u, 1) + u * dm1, b = 4 * M_PI * W(u); EB ae = EB(3) * ge(u, 1) + ue * ME.d, be = EB(4) * EB(M_PI) * We(u);
                   upd(r4, u, a, b, 3 * gl(u, 1) + (LD)u * ML.d, 4 * (LD)M_PI * Wl(u), ae.e, be.e, sp, sp); }
    }
    const char *nm[4] = {"g1", "g2", "g3", "g4"}; Row *rr[4] = {&r1, &r2, &r3, &r4};
    for(int i = 0; i < 4; i++)
    {
        Row &r = *rr[i];
        printf("k%d %s measured %.2e (u=%.6f) | hand side %.2e, AD side %.2e, identity in long double %.2e | bound %.2e (u=%.6f), hand part %.2e | "
               "relative to row scale: measured %.2e, bound %.2e\n",
               KERNEL_FUNCTION, nm[i], r.meas, r.um, r.hand, r.ad, r.ident, r.bound, r.ub, r.bound_hand, r.meas_nofloor, r.bound_cond);
    }
    printf("k%d g3 AD side split: primal phi (double code, no AD) %.2e (bound %.2e), u * dphi (AD) %.2e; (|phi| + |u dphi|) / denominator up to %.0f\n",
           KERNEL_FUNCTION, g3_phi, g3_phi_bound, g3_dphi, g3_cond);
    return 0;
}
