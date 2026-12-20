// Tests of lib/cofactor_dual.h, operation by operation (no Enzyme needed).
//
// For every overloaded operation and at several points this checks
//   (P) the primal value is bitwise the result of the same operation on doubles (same IEEE operation / libm call);
//   (D) the derivative against an INDEPENDENT reference: the analytic derivative written out here in long double (in a
//       form that differs from the header's where there is a choice), within a stated number of ulp;
//   (F) the reference itself against a 4th-order central difference of the long double function, so that a wrong formula
//       typed twice (once in the header, once here) is still caught.
// Then the documented conventions at edge cases (inactive inputs, singular points, NaN in min/max, kinks), the casts, and
// a block of ordinary numerical code included twice (double and re-typed to Dual) as a harness does.
//
// Tolerances. (D): the header's derivative needs at most two libm calls (<= 1 ulp each on the libms in use, 2 ulp
// allowed) and at most four rounded operations (0.5 ulp each); the reference is rounded to double (0.5 ulp) and, where
// long double is only double precision (arm64), carries the same few ulp itself. 16 ulp = 3.6e-15 covers that with a
// factor ~2 to spare; operations with an ill-conditioned derivative state their own, larger bound next to the entry.
// (F): step h = 0.1 eps_ld^(1/5) min(1, |x|) (h = 0.1 eps_ld^(1/5) at x = 0), points with x = 0 or 1e-3 <= |x| <= 1e3.
// Truncation h^4 f^(5) / 30 and round-off eps_ld |f| / h are then below 1e-8 of |f'| (largest for asin/acosh/atanh near
// their singularities and where long double is only double precision), so 1e-6 is safe and still 6 orders of magnitude
// below the O(1) error of any wrong formula. Edge points and kinks are excluded from (F).
//
// Build: c++ -std=c++14 -O2 -ffp-contract=off -Ilib tests/test_dual.cc   (exit 0 = all passed)
#include <cfloat>
#include <cmath>
#include <complex>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>
#include "cofactor_dual.h"

typedef long double LD;
using cofactor::Dual;
using cofactor::DualComplex;

static int g_fail = 0;
static long g_checks = 0;
static void bad(const char *fmt, ...)
{
    va_list ap; va_start(ap, fmt); std::printf("TEST FAIL: "); std::vprintf(fmt, ap); std::printf("\n"); va_end(ap);
    g_fail++;
}
static bool same_bits(double a, double b) { return std::memcmp(&a, &b, sizeof(double)) == 0 || (std::isnan(a) && std::isnan(b)); }
static const double EPS = DBL_EPSILON;
static const double INF = std::numeric_limits<double>::infinity();
static const double QNAN = std::numeric_limits<double>::quiet_NaN();
static const LD PI_L = 3.141592653589793238462643383279502884L;

/* (D): |got - ref| <= ulps * eps * |ref|, exact equality when the reference is 0 */
static void check_d(const char *name, const char *what, double x, double y, double got, LD ref, double ulps)
{
    g_checks++;
    LD err = std::fabs((LD)got - ref), lim = (LD)ulps * EPS * std::fabs(ref);
    if(!(err <= lim)) {bad("%s %s at (%.17g, %.17g): derivative %.17g, reference %.17Lg, error %.2Le > %.1f ulp", name, what, x, y, got, ref, err / (std::fabs(ref) > 0 ? std::fabs(ref) : 1), ulps);}
}
static void check_p(const char *name, const char *what, double x, double y, double got, double want)
{
    g_checks++;
    if(!same_bits(got, want)) {bad("%s %s at (%.17g, %.17g): primal %.17g is not bitwise the double result %.17g", name, what, x, y, got, want);}
}
static LD fd_step(LD x) { return 0.1L * std::pow((LD)LDBL_EPSILON, 0.2L) * ((x == 0 || std::fabs(x) > 1) ? (LD)1 : std::fabs(x)); }
/* (F) is applied at x = 0 and for 1e-3 <= |x| <= 1e3: outside, the round-off eps_ld |f| / h of the difference quotient is
   no longer small against |f'| for functions of order 1 */
static bool fd_point(double x) { return x == 0 || (std::fabs(x) >= 1e-3 && std::fabs(x) <= 1e3); }
static void check_f(const char *name, const char *what, double x, double y, LD fdiff, LD ref, LD fscale)
{
    g_checks++;
    LD lim = 1e-6L * std::fmax(std::fabs(ref), fscale);
    if(!(std::fabs(fdiff - ref) <= lim)) {bad("%s %s at (%.17g, %.17g): reference derivative %.12Lg disagrees with central differences %.12Lg", name, what, x, y, ref, fdiff);}
}

/* ------------------------------------------------------------------ unary functions */
struct Unary
{
    const char *name;
    Dual (*fd)(const Dual &);
    double (*f)(double);
    LD (*fl)(LD);
    LD (*dfl)(LD);
    double ulps;
    std::vector<double> pts;
};
#define U(name, expr_dual, expr_double, expr_ld, deriv_ld, ulps, ...)                                                \
    {name, [](const Dual &x) -> Dual { return expr_dual; }, [](double x) -> double { return expr_double; },          \
     [](LD x) -> LD { return expr_ld; }, [](LD x) -> LD { (void)x; return deriv_ld; }, ulps, {__VA_ARGS__}}

static const std::vector<Unary> &unary_table()
{
    static const std::vector<Unary> t = {
        U("sqrt", sqrt(x), std::sqrt(x), sqrtl(x), 0.5L / sqrtl(x), 16, 1e-300, 1e-8, 0.3, 1.0, 2.0, 7.25, 1e10, 1e300),
        U("cbrt", cbrt(x), std::cbrt(x), cbrtl(x), cbrtl(x) / (3 * x), 16, -1e10, -8.0, -0.3, 1e-12, 0.5, 1.0, 27.0, 1e200),
        U("exp", exp(x), std::exp(x), expl(x), expl(x), 16, -700.0, -30.0, -1.0, 0.0, 1e-10, 0.5, 1.0, 10.0, 700.0),
        U("exp2", exp2(x), std::exp2(x), exp2l(x), exp2l(x) * logl(2.0L), 16, -1000.0, -3.5, 0.0, 0.5, 1.0, 10.25, 1000.0),
        U("expm1", expm1(x), std::expm1(x), expm1l(x), expl(x), 16, -30.0, -1.0, -1e-10, 0.0, 1e-20, 1e-5, 0.5, 1.0, 20.0),
        U("log", log(x), std::log(x), logl(x), 1 / x, 16, 1e-300, 1e-5, 0.5, 1.0, 2.0, 2.718281828, 1e5, 1e300),
        U("log10", log10(x), std::log10(x), log10l(x), 1 / (x * logl(10.0L)), 16, 1e-300, 1e-5, 0.5, 1.0, 2.0, 10.0, 1e5, 1e300),
        U("log2", log2(x), std::log2(x), log2l(x), 1 / (x * logl(2.0L)), 16, 1e-300, 1e-5, 0.5, 1.0, 2.0, 8.0, 1e5, 1e300),
        U("log1p", log1p(x), std::log1p(x), log1pl(x), 1 / (1 + x), 16, -0.999, -0.5, -1e-10, 0.0, 1e-20, 1e-5, 0.5, 1.0, 1e10),
        /* |x| <= 100: the long double reference (x87 fsin/fcos reduce the argument with a 66-bit pi) loses accuracy for
           large arguments, the double libm does not */
        U("sin", sin(x), std::sin(x), sinl(x), cosl(x), 16, -100.0, -3.0, -1.0, 0.0, 1e-10, 0.5, 1.0, 3.0, 30.0),
        U("cos", cos(x), std::cos(x), cosl(x), -sinl(x), 16, -100.0, -3.0, -1.0, 1e-10, 0.5, 1.0, 3.0, 30.0),
        /* 1 / cos^2: the relative error of cos at 1.5707 is still ~1 ulp of cos (argument reduction is exact enough) */
        U("tan", tan(x), std::tan(x), tanl(x), 1 + tanl(x) * tanl(x), 16, -1.5, -1.0, -0.3, 0.0, 1e-10, 0.5, 1.0, 1.5, 3.0),
        U("asin", asin(x), std::asin(x), asinl(x), 1 / sqrtl(1 - x * x), 16, -0.99, -0.5, 0.0, 1e-10, 0.3, 0.7, 0.99),
        U("acos", acos(x), std::acos(x), acosl(x), -1 / sqrtl(1 - x * x), 16, -0.99, -0.5, 0.0, 1e-10, 0.3, 0.7, 0.99),
        U("atan", atan(x), std::atan(x), atanl(x), 1 / (1 + x * x), 16, -1e10, -3.0, -1.0, 0.0, 1e-10, 0.5, 1.0, 3.0, 1e10),
        U("sinh", sinh(x), std::sinh(x), sinhl(x), coshl(x), 16, -30.0, -1.0, 0.0, 1e-10, 0.5, 1.0, 5.0, 300.0),
        U("cosh", cosh(x), std::cosh(x), coshl(x), sinhl(x), 16, -30.0, -1.0, 1e-10, 0.5, 1.0, 5.0, 300.0),
        /* reference 1 - tanh^2 as 4 / (e^x + e^-x)^2; header: 1 / cosh^2, two rounded operations on one libm call */
        U("tanh", tanh(x), std::tanh(x), tanhl(x), 4 / ((expl(x) + expl(-x)) * (expl(x) + expl(-x))), 16, -20.0, -3.0, -1.0, 0.0, 1e-10, 0.5, 1.0, 3.0, 5.0, 20.0),
        U("asinh", asinh(x), std::asinh(x), asinhl(x), 1 / sqrtl(1 + x * x), 16, -1e10, -3.0, -1.0, 0.0, 1e-10, 0.5, 1.0, 3.0, 1e10),
        U("acosh", acosh(x), std::acosh(x), acoshl(x), 1 / sqrtl(x * x - 1), 16, 1.01, 1.5, 2.0, 10.0, 1e10),
        U("atanh", atanh(x), std::atanh(x), atanhl(x), 1 / (1 - x * x), 16, -0.99, -0.5, 0.0, 1e-10, 0.3, 0.7, 0.99),
        /* d erf = 2/sqrt(pi) exp(-x^2): the rounding of x^2 (0.5 ulp) is amplified by x^2 <= 9 in the exponent: 16 + 2*9 */
        U("erf", erf(x), std::erf(x), erfl(x), 2 / sqrtl(PI_L) * expl(-x * x), 34, -3.0, -1.0, -0.3, 0.0, 1e-10, 0.5, 1.0, 2.0, 3.0),
        U("erfc", erfc(x), std::erfc(x), erfcl(x), -2 / sqrtl(PI_L) * expl(-x * x), 34, -3.0, -1.0, -0.3, 0.0, 1e-10, 0.5, 1.0, 2.0, 3.0),
        U("fabs", fabs(x), std::fabs(x), fabsl(x), (x > 0 ? 1.0L : -1.0L), 0, -1e10, -3.0, -1e-300, 1e-300, 0.5, 1e10),
        U("abs", abs(x), std::fabs(x), fabsl(x), (x > 0 ? 1.0L : -1.0L), 0, -1e10, -3.0, -1e-300, 1e-300, 0.5, 1e10),
        U("unary minus", -x, -x, -x, -1.0L, 0, -3.0, 0.5, 1e10),
        U("unary plus", +x, +x, +x, 1.0L, 0, -3.0, 0.5, 1e10),
        /* exact scalings */
        U("ldexp(x, 5)", ldexp(x, 5), std::ldexp(x, 5), ldexpl(x, 5), 32.0L, 0, -3.0, 0.3, 1e10),
        U("ldexp(x, -3)", ldexp(x, -3), std::ldexp(x, -3), ldexpl(x, -3), 0.125L, 0, -3.0, 0.3, 1e10),
        U("scalbn(x, 4)", scalbn(x, 4), std::scalbn(x, 4), scalbnl(x, 4), 16.0L, 0, -3.0, 0.3, 1e10),
    };
    return t;
}

static void test_unary()
{
    const double seeds[2] = {1.0, -2.5};
    for(const Unary &u : unary_table())
        for(double x : u.pts)
        {
            for(double s : seeds)
            {
                Dual r = u.fd(Dual(x, s));
                check_p(u.name, "", x, s, r.v, u.f(x));
                check_d(u.name, "", x, s, r.d, u.dfl((LD)x) * s, u.ulps);
            }
            LD h = fd_step(x), X = x;
            bool kink = (std::strcmp(u.name, "fabs") == 0 || std::strcmp(u.name, "abs") == 0) && std::fabs(x) < 1e-3;
            bool edge = (x - 2 * (double)h <= 0 && (std::strcmp(u.name, "sqrt") == 0 || std::strncmp(u.name, "log", 3) == 0));
            if(kink || edge || !fd_point(x) || std::fabs(u.fl(X)) > 1e100L) {continue;} /* (F) at regular points of moderate size only */
            LD fdiff = (-u.fl(X + 2 * h) + 8 * u.fl(X + h) - 8 * u.fl(X - h) + u.fl(X - 2 * h)) / (12 * h);
            check_f(u.name, "", x, 0, fdiff, u.dfl(X), std::fabs(u.fl(X)));
        }
}

/* ------------------------------------------------------------------ binary operations */
struct Binary
{
    const char *name;
    Dual (*dd)(const Dual &, const Dual &);
    Dual (*ds)(const Dual &, double);   /* (Dual, scalar) overload, or nullptr */
    Dual (*sd)(double, const Dual &);   /* (scalar, Dual) overload, or nullptr */
    double (*f)(double, double);
    LD (*fl)(LD, LD);
    LD (*fx)(LD, LD);
    LD (*fy)(LD, LD);
    double ulps;
    bool smooth;                        /* (F) applies */
    std::vector<std::pair<double, double>> pts;
};
#define NOFN nullptr
#define DD(e) [](const Dual &a, const Dual &b) -> Dual { return e; }
#define DS(e) [](const Dual &a, double b) -> Dual { return e; }
#define SD(e) [](double a, const Dual &b) -> Dual { return e; }
#define FF(e) [](double a, double b) -> double { return e; }
#define LL(e) [](LD a, LD b) -> LD { (void)a; (void)b; return e; }
typedef std::vector<std::pair<double, double>> Pts;
template <typename B> static Dual c_add(const Dual &a, const B &b) { Dual r = a; r += b; return r; }
template <typename B> static Dual c_sub(const Dual &a, const B &b) { Dual r = a; r -= b; return r; }
template <typename B> static Dual c_mul(const Dual &a, const B &b) { Dual r = a; r *= b; return r; }
template <typename B> static Dual c_div(const Dual &a, const B &b) { Dual r = a; r /= b; return r; }

static const std::vector<Binary> &binary_table()
{
    static const Pts generic = {{1.5, 2.5}, {-1.5, 2.5}, {1.5, -2.5}, {-0.3, -7.0}, {1e-10, 3.0}, {3.0, 1e-10}, {1e10, 1e-5}, {0.1, 0.3}, {2.0, 2.0}};
    static const Pts positive = {{1.5, 2.5}, {0.3, 7.0}, {1e-10, 3.0}, {3.0, 1e-10}, {1e10, 1e-5}, {0.1, 0.3}, {2.0, 2.0}, {2.0, -1.5}, {0.5, -0.5}, {10.0, 0.0}};
    static const Pts distinct = {{1.5, 2.5}, {-1.5, 2.5}, {1.5, -2.5}, {-0.3, -7.0}, {1e-10, 3.0}, {3.0, 1e-10}, {1e10, 1e-5}, {0.1, 0.3}};
    static const Pts modpts = {{8.25, 2.5}, {-8.25, 2.5}, {8.25, -2.5}, {7.9, 2.0}, {1.25, 3.0}, {100.3, 0.7}, {5.5, 2.0}, {-9.6, 3.1}};
    static const std::vector<Binary> t = {
        {"a + b", DD(a + b), DS(a + b), SD(a + b), FF(a + b), LL(a + b), LL(1.0L), LL(1.0L), 0, true, generic},
        {"a - b", DD(a - b), DS(a - b), SD(a - b), FF(a - b), LL(a - b), LL(1.0L), LL(-1.0L), 0, true, generic},
        {"a * b", DD(a * b), DS(a * b), SD(a * b), FF(a * b), LL(a * b), LL(b), LL(a), 4, true, generic},
        {"a / b", DD(a / b), DS(a / b), SD(a / b), FF(a / b), LL(a / b), LL(1 / b), LL(-a / (b * b)), 8, true, generic},
        {"a += b", DD(c_add(a, b)), DS(c_add(a, b)), NOFN, FF(a + b), LL(a + b), LL(1.0L), LL(1.0L), 0, true, generic},
        {"a -= b", DD(c_sub(a, b)), DS(c_sub(a, b)), NOFN, FF(a - b), LL(a - b), LL(1.0L), LL(-1.0L), 0, true, generic},
        {"a *= b", DD(c_mul(a, b)), DS(c_mul(a, b)), NOFN, FF(a * b), LL(a * b), LL(b), LL(a), 4, true, generic},
        {"a /= b", DD(c_div(a, b)), DS(c_div(a, b)), NOFN, FF(a / b), LL(a / b), LL(1 / b), LL(-a / (b * b)), 8, true, generic},
        {"atan2(a, b)", DD(atan2(a, b)), DS(atan2(a, b)), SD(atan2(a, b)), FF(std::atan2(a, b)), LL(atan2l(a, b)), LL(b / (a * a + b * b)), LL(-a / (a * a + b * b)), 16, true, generic},
        {"hypot(a, b)", DD(hypot(a, b)), DS(hypot(a, b)), SD(hypot(a, b)), FF(std::hypot(a, b)), LL(hypotl(a, b)), LL(a / hypotl(a, b)), LL(b / hypotl(a, b)), 16, true, generic},
        /* d/da = b a^(b-1), d/db = a^b log a; two libm calls, and the exponent b - 1 is rounded: (b - 1) log a <= 30 ulp-amplification at these points */
        {"pow(a, b)", DD(pow(a, b)), DS(pow(a, b)), SD(pow(a, b)), FF(std::pow(a, b)), LL(powl(a, b)), LL(b * powl(a, b) / a), LL(powl(a, b) * logl(a)), 64, true, positive},
        {"fmod(a, b)", DD(fmod(a, b)), DS(fmod(a, b)), SD(fmod(a, b)), FF(std::fmod(a, b)), LL(fmodl(a, b)), LL(1.0L), LL(-truncl(a / b)), 4, false, modpts},
        {"remainder(a, b)", DD(remainder(a, b)), DS(remainder(a, b)), SD(remainder(a, b)), FF(std::remainder(a, b)), LL(remainderl(a, b)), LL(1.0L), LL(-rintl(a / b)), 4, false, modpts},
        {"fdim(a, b)", DD(fdim(a, b)), DS(fdim(a, b)), SD(fdim(a, b)), FF(std::fdim(a, b)), LL(fdiml(a, b)), LL(a > b ? 1.0L : 0.0L), LL(a > b ? -1.0L : 0.0L), 0, false, distinct},
        {"fmin(a, b)", DD(fmin(a, b)), DS(fmin(a, b)), SD(fmin(a, b)), FF(std::fmin(a, b)), LL(fminl(a, b)), LL(a < b ? 1.0L : 0.0L), LL(a < b ? 0.0L : 1.0L), 0, false, distinct},
        {"fmax(a, b)", DD(fmax(a, b)), DS(fmax(a, b)), SD(fmax(a, b)), FF(std::fmax(a, b)), LL(fmaxl(a, b)), LL(a > b ? 1.0L : 0.0L), LL(a > b ? 0.0L : 1.0L), 0, false, distinct},
        {"min(a, b)", DD(min(a, b)), DS(min(a, b)), SD(min(a, b)), FF(std::min(a, b)), LL(fminl(a, b)), LL(a < b ? 1.0L : 0.0L), LL(a < b ? 0.0L : 1.0L), 0, false, distinct},
        {"max(a, b)", DD(max(a, b)), DS(max(a, b)), SD(max(a, b)), FF(std::max(a, b)), LL(fmaxl(a, b)), LL(a > b ? 1.0L : 0.0L), LL(a > b ? 0.0L : 1.0L), 0, false, distinct},
        {"copysign(a, b)", DD(copysign(a, b)), DS(copysign(a, b)), NOFN, FF(std::copysign(a, b)), LL(copysignl(a, b)), LL((a < 0) == (b < 0) ? 1.0L : -1.0L), LL(0.0L), 0, false, distinct},
    };
    return t;
}

static void test_binary()
{
    const double seeds[4][2] = {{1, 0}, {0, 1}, {0.7, -1.3}, {-2.0, 0.25}};
    for(const Binary &u : binary_table())
        for(const auto &pt : u.pts)
        {
            double a = pt.first, b = pt.second;
            LD A = a, B = b;
            for(const auto &s : seeds)
            {
                Dual r = u.dd(Dual(a, s[0]), Dual(b, s[1]));
                check_p(u.name, "(Dual, Dual)", a, b, r.v, u.f(a, b));
                check_d(u.name, "(Dual, Dual)", a, b, r.d, u.fx(A, B) * s[0] + u.fy(A, B) * s[1], u.ulps);
                if(u.ds)
                {
                    Dual q = u.ds(Dual(a, s[0]), b);
                    check_p(u.name, "(Dual, scalar)", a, b, q.v, u.f(a, b));
                    check_d(u.name, "(Dual, scalar)", a, b, q.d, u.fx(A, B) * s[0], u.ulps);
                }
                if(u.sd)
                {
                    Dual q = u.sd(a, Dual(b, s[1]));
                    check_p(u.name, "(scalar, Dual)", a, b, q.v, u.f(a, b));
                    check_d(u.name, "(scalar, Dual)", a, b, q.d, u.fy(A, B) * s[1], u.ulps);
                }
            }
            if(!u.smooth || !fd_point(a) || !fd_point(b)) {continue;}
            LD ha = fd_step(A), hb = fd_step(B);
            if(std::strncmp(u.name, "pow", 3) == 0 && a - 2 * (double)ha <= 0) {continue;} /* pow needs a > 0 on the whole stencil */
            LD da = (-u.fl(A + 2 * ha, B) + 8 * u.fl(A + ha, B) - 8 * u.fl(A - ha, B) + u.fl(A - 2 * ha, B)) / (12 * ha);
            LD db = (-u.fl(A, B + 2 * hb) + 8 * u.fl(A, B + hb) - 8 * u.fl(A, B - hb) + u.fl(A, B - 2 * hb)) / (12 * hb);
            check_f(u.name, "d/da", a, b, da, u.fx(A, B), std::fabs(u.fl(A, B)));
            check_f(u.name, "d/db", a, b, db, u.fy(A, B), std::fabs(u.fl(A, B)));
        }
}

/* ------------------------------------------------------------------ pow with constant exponents of every type, fma */
template <typename S> static void pow_const(const char *tname, S n, double x)
{
    Dual r = pow(Dual(x, 1.5), n);
    char nm[64]; std::snprintf(nm, sizeof(nm), "pow(Dual, %s)", tname);
    check_p(nm, "", x, (double)n, r.v, std::pow(x, n));
    LD ref = ((double)n == 0.0) ? 0.0L : (LD)n * powl((LD)x, (LD)n - 1) * 1.5L;
    check_d(nm, "", x, (double)n, r.d, ref, 16);
}
static void test_pow_and_fma()
{
    const double xs[] = {-3.0, -0.5, 0.25, 1.0, 2.0, 7.5};
    for(double x : xs)
    {
        for(int n : {-3, -1, 0, 1, 2, 5}) {pow_const("int", n, x); pow_const("long", (long)n, x); pow_const("long long", (long long)n, x);}
        for(unsigned n : {0u, 1u, 2u, 5u}) {pow_const("unsigned", n, x); pow_const("size_t", (std::size_t)n, x);}
        if(x > 0) {for(double y : {-1.5, 0.0, 0.5, 1.0, 2.5}) {pow_const("double", y, x); pow_const("float", (float)y, x);}}
    }
    /* scalar base, active exponent: d/dy a^y = a^y log a */
    for(double a : {0.5, 1.0, 2.0, 10.0}) for(double y : {-2.0, 0.0, 0.5, 3.0})
    {
        Dual r = pow(a, Dual(y, -1.25));
        check_p("pow(scalar, Dual)", "", a, y, r.v, std::pow(a, y));
        check_d("pow(scalar, Dual)", "", a, y, r.d, powl((LD)a, (LD)y) * logl((LD)a) * -1.25L, 16);
        Dual ri = pow(2, Dual(y, 1.0));
        check_d("pow(int, Dual)", "", 2, y, ri.d, powl(2.0L, (LD)y) * logl(2.0L), 16);
    }
    /* fma: the primal is the fused operation of <cmath> (a.v * b.v + c.v rounds twice and differs in the last bit) */
    int differs_from_unfused = 0;
    for(int i = 1; i < 2000; i++)
    {
        double a = 1.0 + i * 1e-3 / 3.0, b = 1.0 - i * 1e-3 / 7.0, c = -a * b;
        volatile double prod = a * b; /* volatile: the product is rounded before the sum whatever the compiler flags */
        double unfused = prod + c;
        Dual r = fma(Dual(a, 0.5), Dual(b, 2.0), Dual(c, 3.0)); /* seeds of one sign: the three terms do not cancel */
        check_p("fma", "", a, b, r.v, std::fma(a, b, c));
        check_d("fma", "", a, b, r.d, 0.5L * (LD)b + (LD)a * 2.0L + 3.0L, 8);
        Dual q = fma(Dual(a, -1.0), Dual(b, 0.0), Dual(c, 0.0)), w = fma(Dual(a, 0.0), Dual(b, -1.0), Dual(c, 0.0));
        check_d("fma d/da", "", a, b, q.d, -(LD)b, 0);
        check_d("fma d/db", "", a, b, w.d, -(LD)a, 0);
        check_d("fma d/dc", "", a, b, fma(Dual(a, 0.0), Dual(b, 0.0), Dual(c, -1.0)).d, -1.0L, 0);
        if(!same_bits(std::fma(a, b, c), unfused)) {differs_from_unfused++;}
    }
    /* this file (like every harness) must be compiled without FMA contraction: a plain a * b + c is two rounded operations */
    for(int i = 1; i < 2000; i++)
    {
        double a = 1.0 + i * 1e-3 / 3.0, b = 1.0 - i * 1e-3 / 7.0, c = -a * b;
        volatile double va = a, vb = b, vc = c, prod = va * vb;
        double pa = va, pb = vb, pc = vc, plain = pa * pb + pc, unfused = prod + vc;
        g_checks++;
        if(!same_bits(plain, unfused)) {bad("a * b + c was contracted into an FMA at (%.17g, %.17g): compile with -ffp-contract=off", a, b); break;}
        Dual dp = Dual(pa, 1.0) * Dual(pb, 0.0) + Dual(pc, 0.0);
        check_p("Dual a * b + c", "", a, b, dp.v, unfused);
    }
    g_checks++;
    if(differs_from_unfused < 1000) {bad("fma test inputs do not separate fused from unfused evaluation (%d of 1999)", differs_from_unfused);}
    Dual m = fma(Dual(3.0, 1.0), 2.0, 1.0); /* arithmetic arguments convert */
    g_checks++; if(m.v != 7.0 || m.d != 2.0) {bad("fma(Dual, double, double) = (%g, %g), want (7, 2)", m.v, m.d);}
}

/* ------------------------------------------------------------------ conventions at edge cases */
#define EXPECT(cond) do { g_checks++; if(!(cond)) {bad("line %d: %s", __LINE__, #cond);} } while(0)

static void test_edges()
{
    /* inactive operands: derivative exactly 0, also where the formula alone gives 0 * inf or 0 / 0 */
    EXPECT(asin(Dual(1.0, 0.0)).d == 0.0);   EXPECT(asin(Dual(-1.0, 0.0)).d == 0.0);
    EXPECT(acos(Dual(1.0, 0.0)).d == 0.0);   EXPECT(acos(Dual(-1.0, 0.0)).d == 0.0);
    EXPECT(log(Dual(0.0, 0.0)).d == 0.0);    EXPECT(log(Dual(0.0, 0.0)).v == -INF);
    EXPECT(log10(Dual(0.0, 0.0)).d == 0.0);  EXPECT(log2(Dual(0.0, 0.0)).d == 0.0);
    EXPECT(log1p(Dual(-1.0, 0.0)).d == 0.0); EXPECT(atanh(Dual(1.0, 0.0)).d == 0.0);
    EXPECT(acosh(Dual(1.0, 0.0)).d == 0.0);  EXPECT(sqrt(Dual(0.0, 0.0)).d == 0.0);
    EXPECT(cbrt(Dual(0.0, 0.0)).d == 0.0);   EXPECT(exp(Dual(800.0, 0.0)).d == 0.0);
    EXPECT(exp2(Dual(2000.0, 0.0)).d == 0.0); EXPECT(expm1(Dual(800.0, 0.0)).d == 0.0);
    EXPECT(sinh(Dual(800.0, 0.0)).d == 0.0); EXPECT(cosh(Dual(800.0, 0.0)).d == 0.0);
    EXPECT(tan(Dual(1.0, 0.0)).d == 0.0);    EXPECT(sin(Dual(INF, 0.0)).d == 0.0);
    EXPECT(cos(Dual(INF, 0.0)).d == 0.0);    EXPECT(atan(Dual(INF, 0.0)).d == 0.0);
    EXPECT(tanh(Dual(INF, 0.0)).d == 0.0);   EXPECT(asinh(Dual(INF, 0.0)).d == 0.0);
    EXPECT(erf(Dual(INF, 0.0)).d == 0.0);    EXPECT(erfc(Dual(-INF, 0.0)).d == 0.0);
    EXPECT(atan2(Dual(0.0, 0.0), Dual(0.0, 0.0)).d == 0.0);
    EXPECT(atan2(Dual(0.0, 0.0), 0.0).d == 0.0); EXPECT(atan2(0.0, Dual(0.0, 0.0)).d == 0.0);
    EXPECT(hypot(Dual(INF, 0.0), Dual(1.0, 0.0)).d == 0.0);
    EXPECT(pow(Dual(0.0, 0.0), -1.0).d == 0.0); EXPECT(pow(Dual(0.0, 0.0), Dual(-1.0, 0.0)).d == 0.0);
    EXPECT(fma(Dual(INF, 0.0), Dual(2.0, 0.0), Dual(1.0, 0.0)).d == 0.0);
    { Dual q = Dual(1.0, 0.0) / Dual(0.0, 0.0); EXPECT(q.v == INF && q.d == 0.0); }
    { Dual q = 1.0 / Dual(0.0, 0.0); EXPECT(q.v == INF && q.d == 0.0); }
    { Dual q = Dual(0.0, 0.0) / 0.0; EXPECT(std::isnan(q.v) && q.d == 0.0); }
    { Dual q = Dual(1.0, 0.0); q /= Dual(0.0, 0.0); EXPECT(q.v == INF && q.d == 0.0); }
    { Dual q = Dual(1.0, 0.0); q /= 0.0; EXPECT(q.v == INF && q.d == 0.0); }
    { Dual q = Dual(INF, 0.0) * Dual(0.5, 0.0); EXPECT(q.v == INF && q.d == 0.0); }
    { Dual q = Dual(1e308, 0.0) * 10.0; EXPECT(q.v == INF && q.d == 0.0); q = q * Dual(0.5, 0.0); EXPECT(q.v == INF && q.d == 0.0); }
    { Dual q = 0.0 * Dual(INF, 0.0); EXPECT(std::isnan(q.v) && q.d == 0.0); }
    { Dual q = Dual(INF, 0.0); q *= Dual(2.0, 0.0); EXPECT(q.d == 0.0); q *= 0.5; EXPECT(q.d == 0.0); }
    /* ... but one active operand is enough to make the result active */
    { Dual q = Dual(1.0, 0.0) / Dual(2.0, 1.0); EXPECT(q.d == -0.25); }
    { Dual q = Dual(3.0, 0.0) * Dual(2.0, 1.0); EXPECT(q.d == 3.0); q = Dual(3.0, 1.0) * Dual(2.0, 0.0); EXPECT(q.d == 2.0); }
    { Dual q = Dual(3.0, 0.0); q *= Dual(2.0, 1.0); EXPECT(q.d == 3.0); q = Dual(3.0, 1.0); q *= Dual(2.0, 0.0); EXPECT(q.d == 2.0); }
    { Dual q = Dual(3.0, 0.0); q /= Dual(2.0, 1.0); EXPECT(q.d == -0.75); q = Dual(3.0, 1.0); q /= Dual(2.0, 0.0); EXPECT(q.d == 0.5); }
    EXPECT(atan2(Dual(1.0, 0.0), Dual(1.0, 1.0)).d == -0.5); EXPECT(atan2(Dual(1.0, 1.0), Dual(1.0, 0.0)).d == 0.5);
    EXPECT(hypot(Dual(3.0, 0.0), Dual(4.0, 1.0)).d == 0.8);  EXPECT(hypot(Dual(3.0, 1.0), Dual(4.0, 0.0)).d == 0.6);
    EXPECT(fma(Dual(3.0, 0.0), Dual(4.0, 0.0), Dual(1.0, 1.0)).d == 1.0);
    EXPECT(fma(Dual(3.0, 1.0), Dual(4.0, 0.0), Dual(1.0, 0.0)).d == 4.0);
    EXPECT(fma(Dual(3.0, 0.0), Dual(4.0, 1.0), Dual(1.0, 0.0)).d == 3.0);

    /* an active input at a singular point: the IEEE limit, not NaN and not 0 */
    EXPECT(sqrt(Dual(0.0, 1.0)).d == INF);   EXPECT(cbrt(Dual(0.0, 1.0)).d == INF);
    EXPECT(asin(Dual(1.0, 1.0)).d == INF);   EXPECT(acos(Dual(1.0, 1.0)).d == -INF);
    EXPECT(asin(Dual(-1.0, 1.0)).d == INF);  EXPECT(log(Dual(0.0, 1.0)).d == INF);
    EXPECT(acosh(Dual(1.0, 1.0)).d == INF);  EXPECT(atanh(Dual(1.0, 1.0)).d == INF);
    EXPECT(log1p(Dual(-1.0, 1.0)).d == INF); EXPECT(tanh(Dual(400.0, 1.0)).d == 0.0);

    /* pow at the corners */
    EXPECT(pow(Dual(0.0, 1.0), 0.0).d == 0.0);        EXPECT(pow(Dual(0.0, 1.0), 0.0).v == 1.0);
    EXPECT(pow(Dual(0.0, 1.0), Dual(0.0)).d == 0.0);  EXPECT(pow(Dual(0.0, 1.0), 0).d == 0.0);
    EXPECT(pow(Dual(0.0, 1.0), 0u).d == 0.0);         EXPECT(pow(Dual(2.0, 1.0), 0.0).d == 0.0);
    EXPECT(pow(Dual(0.0, 1.0), 1.0).d == 1.0);        EXPECT(pow(Dual(0.0, 1.0), 2.0).d == 0.0);
    EXPECT(pow(Dual(0.0, 1.0), 0.5).d == INF);        EXPECT(pow(Dual(0.0, 1.0), 2).d == 0.0);
    EXPECT(pow(Dual(-2.0, 1.0), 3).d == 12.0);        EXPECT(pow(Dual(-2.0, 1.0), 3).v == -8.0);
    EXPECT(pow(Dual(-2.0, 1.0), Dual(3.0, 0.0)).d == 12.0);
    EXPECT(std::isnan(pow(Dual(-2.0, 0.0), Dual(2.0, 1.0)).d)); /* active exponent, base <= 0: undefined, never dropped */
    EXPECT(std::isnan(pow(-2.0, Dual(2.0, 1.0)).d));
    EXPECT(std::isnan(pow(Dual(0.0, 0.0), Dual(2.0, 1.0)).d));
    EXPECT(pow(-2.0, Dual(2.0, 0.0)).d == 0.0);

    /* kinks: derivative 0 */
    EXPECT(fabs(Dual(0.0, 1.0)).d == 0.0);   EXPECT(fabs(Dual(-0.0, 1.0)).d == 0.0);
    EXPECT(!std::signbit(fabs(Dual(-0.0, 1.0)).v));
    EXPECT(fabs(Dual(-3.0, 2.0)).v == 3.0 && fabs(Dual(-3.0, 2.0)).d == -2.0);
    EXPECT(abs(Dual(-3.0, 2.0)).d == -2.0);  EXPECT(abs(Dual(3.0, 2.0)).d == 2.0);
    EXPECT(hypot(Dual(0.0, 1.0), Dual(0.0, 1.0)).d == 0.0);
    EXPECT(copysign(Dual(0.0, 2.0), Dual(-1.0, 5.0)).d == 0.0);
    { Dual c1 = copysign(Dual(3.5, 2.0), Dual(-1.0, 5.0)), c2 = copysign(Dual(-3.5, 2.0), 1.0), c3 = copysign(2.0, Dual(-1.0, 5.0));
      EXPECT(c1.v == -3.5 && c1.d == -2.0); EXPECT(c2.v == 3.5 && c2.d == -2.0); EXPECT(c3.v == -2.0 && c3.d == 0.0); }

    /* fmin / fmax / min / max: value bitwise std::, derivative of the argument that is returned */
    const double vals[] = {1.0, 2.0, -3.0, 0.0, -0.0, QNAN, INF, -INF};
    for(double a : vals) for(double b : vals)
    {
        Dual A(a, 5.0), B(b, 7.0);
        check_p("fmin", "special values", a, b, fmin(A, B).v, std::fmin(a, b));
        check_p("fmax", "special values", a, b, fmax(A, B).v, std::fmax(a, b));
        check_p("min", "special values", a, b, min(A, B).v, std::min(a, b));
        check_p("max", "special values", a, b, max(A, B).v, std::max(a, b));
        check_p("fmin(Dual, scalar)", "special values", a, b, fmin(A, b).v, std::fmin(a, b));
        check_p("fmax(scalar, Dual)", "special values", a, b, fmax(a, B).v, std::fmax(a, b));
        check_p("min(Dual, scalar)", "special values", a, b, min(A, b).v, std::min(a, b));
        check_p("max(scalar, Dual)", "special values", a, b, max(a, B).v, std::max(a, b));
    }
    EXPECT(fmin(Dual(1.0, 5.0), Dual(QNAN, 7.0)).d == 5.0); EXPECT(fmin(Dual(QNAN, 5.0), Dual(1.0, 7.0)).d == 7.0);
    EXPECT(fmax(Dual(1.0, 5.0), Dual(QNAN, 7.0)).d == 5.0); EXPECT(fmax(Dual(QNAN, 5.0), Dual(1.0, 7.0)).d == 7.0);
    EXPECT(fmin(Dual(1.0, 5.0), QNAN).d == 5.0);            EXPECT(fmax(QNAN, Dual(1.0, 7.0)).d == 7.0);
    EXPECT(min(Dual(1.0, 5.0), Dual(QNAN, 7.0)).d == 5.0);  EXPECT(std::isnan(min(Dual(QNAN, 5.0), Dual(1.0, 7.0)).v));
    EXPECT(min(Dual(QNAN, 5.0), Dual(1.0, 7.0)).d == 5.0);  EXPECT(max(Dual(QNAN, 5.0), Dual(1.0, 7.0)).d == 5.0);
    EXPECT(max(Dual(1.0, 5.0), Dual(QNAN, 7.0)).d == 5.0);
    EXPECT(fmin(Dual(2.0, 5.0), Dual(2.0, 7.0)).d == 5.0);  EXPECT(fmax(Dual(2.0, 5.0), Dual(2.0, 7.0)).d == 5.0); /* tie: first */
    EXPECT(min(Dual(2.0, 5.0), Dual(2.0, 7.0)).d == 5.0);   EXPECT(max(Dual(2.0, 5.0), Dual(2.0, 7.0)).d == 5.0);
    EXPECT(fmin(Dual(1.0, 5.0), Dual(2.0, 7.0)).d == 5.0);  EXPECT(fmin(Dual(2.0, 5.0), Dual(1.0, 7.0)).d == 7.0);
    EXPECT(fmax(Dual(1.0, 5.0), Dual(2.0, 7.0)).d == 7.0);  EXPECT(fmax(Dual(2.0, 5.0), Dual(1.0, 7.0)).d == 5.0);
    EXPECT(min(Dual(3.0, 5.0), 1).d == 0.0 && min(Dual(3.0, 5.0), 1).v == 1.0); EXPECT(max(2, Dual(3.0, 5.0)).d == 5.0);

    /* classification and comparisons look at the value only (the double code branches on the value) */
    EXPECT(isfinite(sqrt(Dual(0.0, 1.0))));  EXPECT(isfinite(Dual(1.0, INF)));   EXPECT(isfinite(Dual(1.0, QNAN)));
    EXPECT(!isfinite(Dual(INF, 0.0)));       EXPECT(!isfinite(Dual(QNAN, 0.0)));
    EXPECT(!isnan(Dual(1.0, QNAN)));         EXPECT(isnan(Dual(QNAN, 1.0)));
    EXPECT(!isinf(Dual(1.0, INF)));          EXPECT(isinf(Dual(-INF, 1.0)));
    EXPECT(isnormal(Dual(1.0, 0.0)));        EXPECT(!isnormal(Dual(0.0, 1.0)));
    EXPECT(signbit(Dual(-0.0, 1.0)));        EXPECT(!signbit(Dual(0.0, -1.0)));  EXPECT(signbit(Dual(-2.0, 1.0)));
    EXPECT(fpclassify(Dual(0.0, 1.0)) == FP_ZERO); EXPECT(fpclassify(Dual(1.0, 0.0)) == FP_NORMAL);
    EXPECT(Dual(1.0, 9.0) < Dual(2.0, 0.0)); EXPECT(Dual(2.0, 0.0) > 1);  EXPECT(1 < Dual(2.0, 0.0)); EXPECT(Dual(2.0, 1.0) == 2);
    EXPECT(2.0 == Dual(2.0, 1.0));           EXPECT(Dual(2.0, 1.0) != 3u); EXPECT(Dual(2.0, 1.0) <= 2L); EXPECT(Dual(2.0, 1.0) >= 2.0f);
    EXPECT(3 >= Dual(2.0, 1.0));             EXPECT(1 <= Dual(2.0, 1.0));  EXPECT(1 != Dual(2.0, 1.0)); EXPECT(3 > Dual(2.0, 1.0));
    EXPECT(!(Dual(QNAN, 0.0) == Dual(QNAN, 0.0))); EXPECT(Dual(QNAN, 0.0) != Dual(QNAN, 0.0));
    EXPECT(Dual(1.0, 1.0) <= Dual(1.0, 2.0)); EXPECT(Dual(1.0, 1.0) >= Dual(1.0, 2.0)); EXPECT(!(Dual(1.0, 1.0) < Dual(1.0, 2.0)));
    EXPECT(!(Dual(1.0, 1.0) > Dual(1.0, 2.0))); EXPECT(!(Dual(1.0, 1.0) != Dual(1.0, 2.0)));

    /* piecewise constant functions: value bitwise, derivative 0 */
    for(double x : {-2.5, -1.5, -0.5, -0.3, 0.0, 0.3, 0.5, 1.5, 2.5, 2.7, 1e15 + 0.5})
    {
        Dual X(x, 3.0);
        check_p("floor", "", x, 0, floor(X).v, std::floor(x));         EXPECT(floor(X).d == 0.0);
        check_p("ceil", "", x, 0, ceil(X).v, std::ceil(x));            EXPECT(ceil(X).d == 0.0);
        check_p("trunc", "", x, 0, trunc(X).v, std::trunc(x));         EXPECT(trunc(X).d == 0.0);
        check_p("round", "", x, 0, round(X).v, std::round(x));         EXPECT(round(X).d == 0.0);
        check_p("rint", "", x, 0, rint(X).v, std::rint(x));            EXPECT(rint(X).d == 0.0);
        check_p("nearbyint", "", x, 0, nearbyint(X).v, std::nearbyint(x)); EXPECT(nearbyint(X).d == 0.0);
        EXPECT(lround(X) == std::lround(x));   EXPECT(llround(X) == std::llround(x));
        EXPECT(lrint(X) == std::lrint(x));     EXPECT(llrint(X) == std::llrint(x));
        if(x != 0) {check_p("logb", "", x, 0, logb(X).v, std::logb(x)); EXPECT(logb(X).d == 0.0); EXPECT(ilogb(X) == std::ilogb(x));}
        Dual ip; Dual fr = modf(X, &ip); double ipd = 0, frd = std::modf(x, &ipd);
        check_p("modf fractional part", "", x, 0, fr.v, frd); check_p("modf integer part", "", x, 0, ip.v, ipd);
        EXPECT(fr.d == 3.0 && ip.d == 0.0);
        int e = 0, ed = 0; Dual m = frexp(X, &e); double md = std::frexp(x, &ed);
        check_p("frexp", "", x, 0, m.v, md); EXPECT(e == ed); EXPECT(m.d == std::ldexp(3.0, -ed));
    }
    /* fmod / remainder with non-finite results propagate NaN into the derivative */
    EXPECT(std::isnan(fmod(Dual(1.0, 1.0), Dual(0.0, 1.0)).d)); EXPECT(std::isnan(fmod(Dual(1.0, 1.0), 0.0).d));
    EXPECT(std::isnan(remainder(Dual(1.0, 1.0), Dual(0.0, 1.0)).d));
    { Dual fm = fmod(Dual(8.25, 3.0), Dual(2.5, 0.4)); EXPECT(std::fabs(fm.v - 0.75) < 1e-15 && std::fabs(fm.d - 1.8) < 1e-15); }
    { Dual rm = remainder(Dual(8.25, 3.0), Dual(2.5, 0.4)); EXPECT(std::fabs(rm.v - 0.75) < 1e-15 && std::fabs(rm.d - 1.8) < 1e-15); }
    { Dual rm = remainder(Dual(9.0, 3.0), Dual(2.5, 0.4)); EXPECT(std::fabs(rm.v + 1.0) < 1e-15 && std::fabs(rm.d - 1.4) < 1e-15); }
    { Dual fd0 = fdim(Dual(1.0, 3.0), Dual(2.0, 1.0)); EXPECT(fd0.v == 0.0 && fd0.d == 0.0); }

    /* self-aliasing compound assignments and tiny / huge denominators (no overflow through b * b) */
    { Dual s(3.0, 2.0); s /= s; EXPECT(s.v == 1.0 && s.d == 0.0); }
    { Dual s(3.0, 2.0); s *= s; EXPECT(s.v == 9.0 && s.d == 12.0); }
    { Dual s(3.0, 2.0); s += s; EXPECT(s.v == 6.0 && s.d == 4.0); }
    { Dual s(3.0, 2.0); s -= s; EXPECT(s.v == 0.0 && s.d == 0.0); }
    { Dual s = Dual(1e-170, 1.0) / Dual(1e-170); EXPECT(std::fabs(s.d / 1e170 - 1.0) < 1e-15); }
    { Dual r = 1e-200 / Dual(1e-170, 1.0); EXPECT(std::fabs(r.d / -1e140 - 1.0) < 1e-15); }
    { Dual r = Dual(1e200, 1.0) / Dual(1e200, 1.0); EXPECT(r.v == 1.0 && r.d == 0.0); }
    { Dual hy = hypot(Dual(3e200, 1.0), Dual(4e200, 0.0)); EXPECT(std::fabs(hy.v / 5e200 - 1.0) < 1e-15 && std::fabs(hy.d - 0.6) < 1e-15); }
    { Dual a = Dual(2.0, 1.0); a += 3; a -= 1.5f; a *= 2L; a /= 4u; EXPECT(a.v == 1.75 && a.d == 0.5); }
}

/* ------------------------------------------------------------------ construction and casts */
// Comparisons look at the value only, in all three overload forms, whatever the derivatives are; guards that test the
// activity of an operand; the dense Jacobian helper. (Found by the mutation pass of 2026-12-20: these lines of the
// header could be changed without any test noticing.)
static void test_comparisons_guards_jacobian()
{
    const double vals[4] = {-1.0, 0.0, 1.0, 2.0}, ders[3] = {-9.0, 0.0, 9.0};
    for(double av : vals) for(double bv : vals) for(double ad : ders) for(double bd : ders)
    {
        Dual a(av, ad), b(bv, bd);
        EXPECT((a == b) == (av == bv)); EXPECT((a != b) == (av != bv)); EXPECT((a < b) == (av < bv));
        EXPECT((a <= b) == (av <= bv)); EXPECT((a > b) == (av > bv));   EXPECT((a >= b) == (av >= bv));
        EXPECT((a == bv) == (av == bv)); EXPECT((a != bv) == (av != bv)); EXPECT((a < bv) == (av < bv));
        EXPECT((a <= bv) == (av <= bv)); EXPECT((a > bv) == (av > bv));   EXPECT((a >= bv) == (av >= bv));
        EXPECT((av == b) == (av == bv)); EXPECT((av != b) == (av != bv)); EXPECT((av < b) == (av < bv));
        EXPECT((av <= b) == (av <= bv)); EXPECT((av > b) == (av > bv));   EXPECT((av >= b) == (av >= bv));
    }
    /* an operand is inactive when its derivative is 0, not when its value is 0 */
    EXPECT((Dual(1.0, 0.0) / Dual(0.0, 1.0)).d != 0.0);
    EXPECT(atan2(Dual(0.0, 1.0), Dual(2.0, 0.0)).d == 0.5);
    EXPECT(atan2(Dual(2.0, 0.0), Dual(0.0, 1.0)).d == -0.5);
    EXPECT(pow(Dual(1e-200, 0.0), Dual(-2.0, 0.0)).d == 0.0);
    EXPECT(fabs(Dual(0.0, 3.0)).v == 0.0);
    /* fmin / fmax ignore an argument whose VALUE is NaN; a NaN derivative of the returned argument is returned */
    EXPECT(std::isnan(fmin(Dual(1.0, QNAN), Dual(2.0, 7.0)).d));
    EXPECT(std::isnan(fmax(Dual(3.0, QNAN), Dual(2.0, 7.0)).d));
    /* dual_jacobian: 3 inputs, 2 outputs, every entry different and nonzero */
    auto fn = [](const Dual *x, Dual *y) { y[0] = x[0] * x[1] + 2.0 * x[2]; y[1] = x[0] - 3.0 * x[1] + x[2] * x[2]; };
    const double x[3] = {2.0, 5.0, 7.0}, Jref[6] = {5.0, 2.0, 2.0, 1.0, -3.0, 14.0};
    double J[6] = {-1, -1, -1, -1, -1, -1}, y[2] = {-1, -1}, J2[6] = {-1, -1, -1, -1, -1, -1};
    cofactor::dual_jacobian(fn, x, 3, y, J, 2);
    for(int i = 0; i < 6; i++) {EXPECT(J[i] == Jref[i]);}
    EXPECT(y[0] == 24.0 && y[1] == 36.0);
    cofactor::dual_jacobian(fn, x, 3, nullptr, J2, 2);   /* the primal output is optional */
    for(int i = 0; i < 6; i++) {EXPECT(J2[i] == Jref[i]);}
}


static void test_casts()
{
    EXPECT(std::is_trivially_copyable<Dual>::value);
    { Dual a = 3; Dual b = 3u; Dual c = 3L; Dual d = (std::size_t)3; Dual e = 3.0f; Dual f = 3.0; Dual g = (long long)3; Dual h = 'a'; Dual k = true;
      EXPECT(a.v == 3 && b.v == 3 && c.v == 3 && d.v == 3 && e.v == 3 && f.v == 3 && g.v == 3 && h.v == 97 && k.v == 1);
      EXPECT(a.d == 0 && b.d == 0 && c.d == 0 && d.d == 0 && e.d == 0 && f.d == 0 && g.d == 0 && h.d == 0 && k.d == 0); }
    { Dual z; EXPECT(z.v == 0.0 && z.d == 0.0); Dual arr[2] = {0}; EXPECT(arr[0].v == 0.0 && arr[1].v == 0.0); }
    /* integer casts give the value, as (int)x does for a double */
    Dual x(3.7, 1.0);
    EXPECT((int)(x * 10.0) == 37);            EXPECT((int)floor(Dual(-2.5, 1.0)) == -3);
    EXPECT(static_cast<long>(Dual(1e10, 1.0)) == 10000000000L);
    EXPECT((unsigned)Dual(5.9, 1.0) == 5u);   EXPECT((std::size_t)Dual(5.9, 1.0) == 5u);
    EXPECT((int)Dual(-3.9, 1.0) == -3);       EXPECT((long long)Dual(-3.9, 1.0) == -3);
    EXPECT(static_cast<bool>(Dual(0.5, 0.0))); EXPECT(!static_cast<bool>(Dual(0.0, 1.0)));
    { int taken = 0; if(Dual(0.0, 1.0)) {taken = 1;} if(Dual(2.0, 0.0)) {taken += 2;} if(!Dual(0.0, 5.0)) {taken += 4;} EXPECT(taken == 6); }
    /* the value on purpose */
    EXPECT(cofactor::primal(x) == 3.7);       EXPECT(cofactor::derivative(x) == 1.0);
    EXPECT(cofactor::primal(2.5) == 2.5);     EXPECT(cofactor::derivative(2.5) == 0.0); EXPECT(cofactor::primal(2) == 2.0);
    /* the primal of + - * / is bitwise the double operation, with every operand combination */
    for(double a = 0.1; a < 100; a *= 1.137) for(double b = -9.0; b < 50; b += 0.7)
    {
        Dual A(a, 1.0), B(b, -1.0);
        EXPECT(same_bits((A + B).v, a + b) && same_bits((A + b).v, a + b) && same_bits((a + B).v, a + b));
        EXPECT(same_bits((A - B).v, a - b) && same_bits((A - b).v, a - b) && same_bits((a - B).v, a - b));
        EXPECT(same_bits((A * B).v, a * b) && same_bits((A * b).v, a * b) && same_bits((a * B).v, a * b));
        EXPECT(same_bits((A / B).v, a / b) && same_bits((A / b).v, a / b) && same_bits((a / B).v, a / b));
        Dual q = A; q += B; EXPECT(same_bits(q.v, a + b)); q = A; q -= B; EXPECT(same_bits(q.v, a - b));
        q = A; q *= B; EXPECT(same_bits(q.v, a * b));      q = A; q /= B; EXPECT(same_bits(q.v, a / b));
        q = A; q += b; EXPECT(same_bits(q.v, a + b));      q = A; q -= b; EXPECT(same_bits(q.v, a - b));
        q = A; q *= b; EXPECT(same_bits(q.v, a * b));      q = A; q /= b; EXPECT(same_bits(q.v, a / b));
    }
}

/* ------------------------------------------------------------------ DualComplex against std::complex<long double> */
static void test_complex()
{
    typedef std::complex<LD> C;
    const double P[4][4] = {{1.5, -0.5, 0.25, 2.0}, {-2.0, 3.0, 1.0, -1.0}, {0.3, 0.7, -0.9, 0.1}, {5.0, 0.0, 0.0, 2.5}};
    const double S[2][4] = {{1.0, 0.0, 0.0, 0.0}, {0.3, -1.1, 0.7, 2.0}};
    for(const auto &p : P) for(const auto &s : S)
    {
        DualComplex z1(Dual(p[0], s[0]), Dual(p[1], s[1])), z2(Dual(p[2], s[2]), Dual(p[3], s[3]));
        C a(p[0], p[1]), b(p[2], p[3]), da(s[0], s[1]), db(s[2], s[3]);
        struct { const char *name; DualComplex got; C val, der; } t[] = {
            {"complex +", z1 + z2, a + b, da + db},
            {"complex -", z1 - z2, a - b, da - db},
            {"complex *", z1 * z2, a * b, da * b + a * db},
            {"complex /", z1 / z2, a / b, (da - (a / b) * db) / b},
            {"complex exp", exp(z1), std::exp(a), std::exp(a) * da},
            {"complex conj", z1.conj(), std::conj(a), std::conj(da)},
            {"complex unary -", -z1, -a, -da},
            {"complex * Dual", z1 * Dual(p[2], s[2]), a * (LD)p[2], da * (LD)p[2] + a * (LD)s[2]},
            {"Dual * complex", Dual(p[2], s[2]) * z1, a * (LD)p[2], da * (LD)p[2] + a * (LD)s[2]},
        };
        for(const auto &e : t)
        {
            LD sv = std::abs(e.val), sd = std::abs(e.der);
            g_checks += 2;
            if(std::fabs(e.got.re.v - e.val.real()) > 32 * EPS * sv || std::fabs(e.got.im.v - e.val.imag()) > 32 * EPS * sv)
                {bad("%s: value (%.17g, %.17g), reference (%.17Lg, %.17Lg)", e.name, e.got.re.v, e.got.im.v, e.val.real(), e.val.imag());}
            if(std::fabs(e.got.re.d - e.der.real()) > 32 * EPS * sd || std::fabs(e.got.im.d - e.der.imag()) > 32 * EPS * sd)
                {bad("%s: derivative (%.17g, %.17g), reference (%.17Lg, %.17Lg)", e.name, e.got.re.d, e.got.im.d, e.der.real(), e.der.imag());}
        }
        Dual n = z1.norm(), ab = z1.abs();
        check_d("complex norm", "", p[0], p[1], n.d, 2 * ((LD)p[0] * s[0] + (LD)p[1] * s[1]), 16);
        check_d("complex abs", "", p[0], p[1], ab.d, ((LD)p[0] * s[0] + (LD)p[1] * s[1]) / hypotl(p[0], p[1]), 16);
        DualComplex c = z1; c *= z2; C cv = a * b, cd = da * b + a * db;
        g_checks++; if(std::fabs(c.re.d - cd.real()) > 32 * EPS * std::abs(cd) || std::fabs(c.im.v - cv.imag()) > 32 * EPS * std::abs(cv)) {bad("complex *=");}
        c = z1; c /= z2; cd = (da - (a / b) * db) / b;
        g_checks++; if(std::fabs(c.re.d - cd.real()) > 32 * EPS * std::abs(cd) || std::fabs(c.im.d - cd.imag()) > 32 * EPS * std::abs(cd)) {bad("complex /=");}
        c = z1; c += z2; EXPECT(c.re.d == s[0] + s[2] && c.im.d == s[1] + s[3]);
        c = z1; c -= z2; EXPECT(c.re.d == s[0] - s[2] && c.im.d == s[1] - s[3]);
        c = z1; c /= c; EXPECT(std::fabs(c.re.v - 1.0) < 4 * EPS && std::fabs(c.im.v) < 4 * EPS && std::fabs(c.re.d) < 8 * EPS && std::fabs(c.im.d) < 8 * EPS);
        c = z1; c *= c; C sq = a * a, dsq = 2.0L * a * da;
        g_checks++; if(std::fabs(c.re.v - sq.real()) > 32 * EPS * std::abs(sq) || std::fabs(c.im.d - dsq.imag()) > 32 * EPS * std::abs(dsq)) {bad("complex z *= z");}
    }
    DualComplex zc(std::complex<double>(1.0, 2.0)); EXPECT(zc.real().v == 1.0 && zc.imag().v == 2.0 && zc.real().d == 0.0);
    DualComplex zr(3.0); EXPECT(zr.real().v == 3.0 && zr.imag().v == 0.0);
}

/* ------------------------------------------------------------------ ordinary numerical code, included twice like a harness does */
namespace primal_ns {
#include "dual_retyped_kernel.h"
}
namespace dual_ns {
#define std cofactor_dual_std
#define double cofactor::Dual
#include "dual_retyped_kernel.h"
#undef double
#undef std
}
static void test_retyped()
{
    for(double x : {0.05, 0.3, 0.77, 1.4, 2.9, 3.999})
    {
        double p = primal_ns::table_kernel(x, 3, 7);
        Dual d = dual_ns::table_kernel(Dual(x, 1.0), 3, 7);
        check_p("re-typed kernel", "", x, 0, d.v, p);
        /* piecewise smooth: 4th-order central difference of the double code inside the table cell (h = 1e-4: truncation
           ~1e-13, round-off ~1e-12 relative), so 1e-9 separates a dropped or wrong term from noise */
        double h = 1e-4;
        double fdiff = (-primal_ns::table_kernel(x + 2 * h, 3, 7) + 8 * primal_ns::table_kernel(x + h, 3, 7)
                        - 8 * primal_ns::table_kernel(x - h, 3, 7) + primal_ns::table_kernel(x - 2 * h, 3, 7)) / (12 * h);
        g_checks++;
        if(!(std::fabs(d.d - fdiff) <= 1e-9 * std::fabs(fdiff))) {bad("re-typed kernel at %.17g: derivative %.17g, central differences %.17g", x, d.d, fdiff);}
    }
    EXPECT(dual_ns::int_helpers(3, 7) == primal_ns::int_helpers(3, 7));
}

int main()
{
    test_unary();
    test_binary();
    test_pow_and_fma();
    test_edges();
    test_comparisons_guards_jacobian();
    test_casts();
    test_complex();
    test_retyped();
    std::printf("test_dual: %ld checks, %d failure(s), long double epsilon %.3Le\n", g_checks, g_fail, (LD)LDBL_EPSILON);
    std::printf("%s\n", g_fail ? "FAILED" : "PASSED");
    return g_fail ? 1 : 0;
}
