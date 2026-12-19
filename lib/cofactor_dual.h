// Forward-mode dual numbers (Dual, DualComplex) for cofactor harnesses (C++14/17/20): the AD backend used where no Enzyme
// plugin is available (ad_backend = auto | dual, or -DCOFACTOR_DUAL_AD), e.g. macOS AppleClang, GCC, plain Clang.
//
// Usage in harness.cc (see cofactor_ad.h for the wrappers that work on both backends):
//   1. Type-generic / overloaded functions: evaluate f(Dual(x, 1.0)) and read .d.
//   2. Copied double code: include it a second time inside a namespace with `#define double cofactor::Dual` (and
//      `#define std cofactor_dual_std` if it calls std::sqrt etc.), then use cofactor::fwd_deriv / fwd_grad / fwd_jacobian.
//      Raw __enzyme_fwddiff / __enzyme_autodiff calls are NOT available on this backend (compile error with a message).
//
// What is guaranteed, and tested function by function in tests/test_dual.cc:
//   - Primal: every overloaded operation computes its value with the same IEEE-754 operation or the same libm call as the
//     double code, so the value is bitwise the double result, including NaN handling of fmin/fmax/min/max and the fused
//     fma. This needs the harness to be compiled without FMA contraction (-ffp-contract=off, which the CLI always passes).
//   - Derivative: the analytic derivative, accurate to a few ulp (stated per function in the test).
//   - Branches follow the primal: comparisons, isfinite/isnan/isinf/signbit and integer casts look at the value only.
// Conventions where the mathematics leaves a choice:
//   - An operation whose operands are all inactive (derivative exactly 0) has derivative exactly 0, also where the formula
//     would give 0 * inf or 0 / 0 (asin(1), log(0), atan2(0, 0), 1 / 0, exp(800) ...).
//   - At a kink the derivative of fabs, hypot(0, 0), copysign(0, y) is 0; fmin/fmax/min/max on a tie take the first
//     argument; floor, ceil, trunc, round, rint, nearbyint, logb have derivative 0 everywhere.
//   - An active input at a singularity gives the IEEE limit (sqrt(Dual(0, 1)).d = inf, asin(Dual(1, 1)).d = inf).
//   - pow(x, y) with an active exponent and x <= 0 gives a NaN derivative (d/dy is undefined over the reals).
// What does not work, by design, and fails at compile time:
//   - A cast of a Dual to float or double, e.g. (float)x in the copied code, would drop the derivative: static_assert.
//     Casts to integer types and to bool are allowed (their derivative is 0). In harness code use cofactor::primal(x).
//   - lgamma, tgamma (no digamma in <cmath>): static_assert. Any other function without an overload here: no match.
//   - long double, unions with double members, `float y = x`, `int k = x` without a cast.
// What compiles but is wrong, and cannot be detected here: memcpy / pointer casts between double[] and Dual[] (a Dual is
// two doubles), printf("%g", x) of a Dual. Such code needs the Enzyme backend (dual_ad = no in target.ini).
#ifndef COFACTOR_DUAL_H
#define COFACTOR_DUAL_H

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <type_traits>
#include <vector>

/* derivative `expr` of a unary operation on x, exactly 0 for an inactive x (see the conventions above) */
#define COFACTOR_DUAL_D1(x, expr) (((x).d == 0.0) ? 0.0 : (expr))
/* an overload that exists only to stop compilation with a readable message */
#define COFACTOR_DUAL_UNSUPPORTED(name, why)                                                                         \
    template <typename Unsupported = void> inline Dual name(const Dual &) {                                          \
        static_assert(!std::is_void<Unsupported>::value, "cofactor::Dual: " #name " is not supported by the Dual "   \
                      "backend (" why "). Use the Enzyme backend for this check (dual_ad = no in target.ini).");    \
        return Dual();                                                                                               \
    }

namespace cofactor {

struct Dual {
    double v;
    double d;

    constexpr Dual() : v(0.0), d(0.0) {}
    /* any arithmetic value is an inactive Dual (int, long, size_t, float, double, ...) */
    template <typename S, typename = typename std::enable_if<std::is_arithmetic<S>::value>::type>
    constexpr Dual(S val) : v(static_cast<double>(val)), d(0.0) {}
    constexpr Dual(double val, double der) : v(val), d(der) {}

    /* Explicit casts. To an integer type or bool: the value, as in the double code (table indices, (int)floor(x),
       if(x)); the derivative of the result is 0, which is exact. To float or double: refused, it would silently drop
       the derivative ((float)x * 2 would have derivative 0). */
    template <typename T, typename = typename std::enable_if<std::is_arithmetic<T>::value>::type>
    explicit constexpr operator T() const {
        static_assert(std::is_integral<T>::value,
                      "cofactor::Dual: a cast of a Dual to float/double would silently drop the derivative. In harness code "
                      "take the value on purpose with cofactor::primal(x) or x.v; copied code with such a cast needs the "
                      "Enzyme backend (dual_ad = no in target.ini).");
        return static_cast<T>(v);
    }

    constexpr Dual operator+() const { return *this; }
    constexpr Dual operator-() const { return Dual(-v, -d); }

    Dual &operator+=(const Dual &o) { v += o.v; d += o.d; return *this; }
    Dual &operator-=(const Dual &o) { v -= o.v; d -= o.d; return *this; }
    Dual &operator*=(const Dual &o) {
        double ov = o.v, od = o.d; /* safe under self-aliasing x *= x */
        d = (d == 0.0 && od == 0.0) ? 0.0 : d * ov + v * od;
        v *= ov;
        return *this;
    }
    Dual &operator/=(const Dual &o) {
        double ov = o.v, od = o.d; /* safe under self-aliasing x /= x */
        double q = v / ov;
        d = (d == 0.0 && od == 0.0) ? 0.0 : (d - q * od) / ov;
        v = q;
        return *this;
    }
    Dual &operator+=(double s) { v += s; return *this; }
    Dual &operator-=(double s) { v -= s; return *this; }
    Dual &operator*=(double s) { v *= s; d = (d == 0.0) ? 0.0 : d * s; return *this; }
    Dual &operator/=(double s) { v /= s; d = (d == 0.0) ? 0.0 : d / s; return *this; }
};

/* the value / the derivative, on purpose (harness code); also defined for plain arithmetic types */
constexpr inline double primal(const Dual &x) { return x.v; }
constexpr inline double derivative(const Dual &x) { return x.d; }
template <typename S, typename = typename std::enable_if<std::is_arithmetic<S>::value>::type>
constexpr inline double primal(S x) { return static_cast<double>(x); }
template <typename S, typename = typename std::enable_if<std::is_arithmetic<S>::value>::type>
constexpr inline double derivative(S) { return 0.0; }

constexpr inline Dual operator+(const Dual &a, const Dual &b) { return Dual(a.v + b.v, a.d + b.d); }
constexpr inline Dual operator-(const Dual &a, const Dual &b) { return Dual(a.v - b.v, a.d - b.d); }
constexpr inline Dual operator*(const Dual &a, const Dual &b) {
    return Dual(a.v * b.v, (a.d == 0.0 && b.d == 0.0) ? 0.0 : a.d * b.v + a.v * b.d);
}
constexpr inline Dual operator/(const Dual &a, const Dual &b) {
    /* primal is the plain IEEE division (bitwise what the double code computes); the derivative is written as
       (a' - q b') / b so that it neither overflows nor underflows through b*b */
    return Dual(a.v / b.v, (a.d == 0.0 && b.d == 0.0) ? 0.0 : (a.d - (a.v / b.v) * b.d) / b.v);
}

template <typename S, typename = typename std::enable_if<std::is_arithmetic<S>::value>::type>
constexpr inline Dual operator+(const Dual &a, S b) { return Dual(a.v + static_cast<double>(b), a.d); }
template <typename S, typename = typename std::enable_if<std::is_arithmetic<S>::value>::type>
constexpr inline Dual operator+(S a, const Dual &b) { return Dual(static_cast<double>(a) + b.v, b.d); }
template <typename S, typename = typename std::enable_if<std::is_arithmetic<S>::value>::type>
constexpr inline Dual operator-(const Dual &a, S b) { return Dual(a.v - static_cast<double>(b), a.d); }
template <typename S, typename = typename std::enable_if<std::is_arithmetic<S>::value>::type>
constexpr inline Dual operator-(S a, const Dual &b) { return Dual(static_cast<double>(a) - b.v, -b.d); }
template <typename S, typename = typename std::enable_if<std::is_arithmetic<S>::value>::type>
constexpr inline Dual operator*(const Dual &a, S b) { return Dual(a.v * static_cast<double>(b), COFACTOR_DUAL_D1(a, a.d * static_cast<double>(b))); }
template <typename S, typename = typename std::enable_if<std::is_arithmetic<S>::value>::type>
constexpr inline Dual operator*(S a, const Dual &b) { return Dual(static_cast<double>(a) * b.v, COFACTOR_DUAL_D1(b, static_cast<double>(a) * b.d)); }
template <typename S, typename = typename std::enable_if<std::is_arithmetic<S>::value>::type>
constexpr inline Dual operator/(const Dual &a, S b) { return Dual(a.v / static_cast<double>(b), COFACTOR_DUAL_D1(a, a.d / static_cast<double>(b))); }
template <typename S, typename = typename std::enable_if<std::is_arithmetic<S>::value>::type>
constexpr inline Dual operator/(S a, const Dual &b) {
    return Dual(static_cast<double>(a) / b.v, COFACTOR_DUAL_D1(b, -(static_cast<double>(a) / b.v) * b.d / b.v));
}

/* Comparisons follow IEEE-754 primal values (exact piecewise branch selection matching Enzyme primal execution). */
constexpr inline bool operator==(const Dual &a, const Dual &b) { return a.v == b.v; }
constexpr inline bool operator!=(const Dual &a, const Dual &b) { return a.v != b.v; }
constexpr inline bool operator<(const Dual &a, const Dual &b)  { return a.v < b.v; }
constexpr inline bool operator<=(const Dual &a, const Dual &b) { return a.v <= b.v; }
constexpr inline bool operator>(const Dual &a, const Dual &b)  { return a.v > b.v; }
constexpr inline bool operator>=(const Dual &a, const Dual &b) { return a.v >= b.v; }

template <typename S, typename = typename std::enable_if<std::is_arithmetic<S>::value>::type>
constexpr inline bool operator==(const Dual &a, S b) { return a.v == static_cast<double>(b); }
template <typename S, typename = typename std::enable_if<std::is_arithmetic<S>::value>::type>
constexpr inline bool operator==(S a, const Dual &b) { return static_cast<double>(a) == b.v; }
template <typename S, typename = typename std::enable_if<std::is_arithmetic<S>::value>::type>
constexpr inline bool operator!=(const Dual &a, S b) { return a.v != static_cast<double>(b); }
template <typename S, typename = typename std::enable_if<std::is_arithmetic<S>::value>::type>
constexpr inline bool operator!=(S a, const Dual &b) { return static_cast<double>(a) != b.v; }
template <typename S, typename = typename std::enable_if<std::is_arithmetic<S>::value>::type>
constexpr inline bool operator<(const Dual &a, S b)  { return a.v < static_cast<double>(b); }
template <typename S, typename = typename std::enable_if<std::is_arithmetic<S>::value>::type>
constexpr inline bool operator<(S a, const Dual &b)  { return static_cast<double>(a) < b.v; }
template <typename S, typename = typename std::enable_if<std::is_arithmetic<S>::value>::type>
constexpr inline bool operator<=(const Dual &a, S b) { return a.v <= static_cast<double>(b); }
template <typename S, typename = typename std::enable_if<std::is_arithmetic<S>::value>::type>
constexpr inline bool operator<=(S a, const Dual &b) { return static_cast<double>(a) <= b.v; }
template <typename S, typename = typename std::enable_if<std::is_arithmetic<S>::value>::type>
constexpr inline bool operator>(const Dual &a, S b)  { return a.v > static_cast<double>(b); }
template <typename S, typename = typename std::enable_if<std::is_arithmetic<S>::value>::type>
constexpr inline bool operator>(S a, const Dual &b)  { return static_cast<double>(a) > b.v; }
template <typename S, typename = typename std::enable_if<std::is_arithmetic<S>::value>::type>
constexpr inline bool operator>=(const Dual &a, S b) { return a.v >= static_cast<double>(b); }
template <typename S, typename = typename std::enable_if<std::is_arithmetic<S>::value>::type>
constexpr inline bool operator>=(S a, const Dual &b) { return static_cast<double>(a) >= b.v; }

/* Elementary math overloads (ADL-found in cofactor:: and imported below for unqualified calls). */
inline Dual fabs(const Dual &x)  { return (x.v < 0.0) ? -x : ((x.v > 0.0) ? x : Dual(std::fabs(x.v), 0.0)); }
inline Dual abs(const Dual &x)   { return fabs(x); }
inline Dual sqrt(const Dual &x)  { double s = std::sqrt(x.v); return Dual(s, COFACTOR_DUAL_D1(x, x.d / (2.0 * s))); }
inline Dual cbrt(const Dual &x)  { double c = std::cbrt(x.v); return Dual(c, COFACTOR_DUAL_D1(x, x.d / (3.0 * c * c))); }
inline Dual exp(const Dual &x)   { double e = std::exp(x.v); return Dual(e, COFACTOR_DUAL_D1(x, e * x.d)); }
inline Dual exp2(const Dual &x)  { double e = std::exp2(x.v); return Dual(e, COFACTOR_DUAL_D1(x, e * 0.69314718055994530942 * x.d)); }
inline Dual expm1(const Dual &x) { return Dual(std::expm1(x.v), COFACTOR_DUAL_D1(x, std::exp(x.v) * x.d)); }
inline Dual log(const Dual &x)   { return Dual(std::log(x.v), COFACTOR_DUAL_D1(x, x.d / x.v)); }
inline Dual log10(const Dual &x) { return Dual(std::log10(x.v), COFACTOR_DUAL_D1(x, x.d / (x.v * 2.30258509299404568402))); }
inline Dual log2(const Dual &x)  { return Dual(std::log2(x.v), COFACTOR_DUAL_D1(x, x.d / (x.v * 0.69314718055994530942))); }
inline Dual log1p(const Dual &x) { return Dual(std::log1p(x.v), COFACTOR_DUAL_D1(x, x.d / (1.0 + x.v))); }
inline Dual sin(const Dual &x)   { return Dual(std::sin(x.v), COFACTOR_DUAL_D1(x, std::cos(x.v) * x.d)); }
inline Dual cos(const Dual &x)   { return Dual(std::cos(x.v), COFACTOR_DUAL_D1(x, -std::sin(x.v) * x.d)); }
inline Dual tan(const Dual &x)   { double c = std::cos(x.v); return Dual(std::tan(x.v), COFACTOR_DUAL_D1(x, x.d / (c * c))); }
/* 1 - x^2 is formed as (1 - x)(1 + x): no cancellation near |x| = 1 */
inline Dual asin(const Dual &x)  { return Dual(std::asin(x.v), COFACTOR_DUAL_D1(x, x.d / std::sqrt((1.0 - x.v) * (1.0 + x.v)))); }
inline Dual acos(const Dual &x)  { return Dual(std::acos(x.v), COFACTOR_DUAL_D1(x, -x.d / std::sqrt((1.0 - x.v) * (1.0 + x.v)))); }
inline Dual atan(const Dual &x)  { return Dual(std::atan(x.v), COFACTOR_DUAL_D1(x, x.d / (1.0 + x.v * x.v))); }
inline Dual atan2(const Dual &y, const Dual &x) {
    double r2 = x.v * x.v + y.v * y.v;
    return Dual(std::atan2(y.v, x.v), (y.d == 0.0 && x.d == 0.0) ? 0.0 : (x.v * y.d - y.v * x.d) / r2);
}
template <typename S, typename = typename std::enable_if<std::is_arithmetic<S>::value>::type>
inline Dual atan2(const Dual &y, S x) { return atan2(y, Dual(x)); }
template <typename S, typename = typename std::enable_if<std::is_arithmetic<S>::value>::type>
inline Dual atan2(S y, const Dual &x) { return atan2(Dual(y), x); }
inline Dual sinh(const Dual &x)  { return Dual(std::sinh(x.v), COFACTOR_DUAL_D1(x, std::cosh(x.v) * x.d)); }
inline Dual cosh(const Dual &x)  { return Dual(std::cosh(x.v), COFACTOR_DUAL_D1(x, std::sinh(x.v) * x.d)); }
/* 1 / cosh^2 instead of 1 - tanh^2: no cancellation for large |x| (cosh^2 overflowing to inf gives the correct 0) */
inline Dual tanh(const Dual &x)  { double c = std::cosh(x.v); return Dual(std::tanh(x.v), COFACTOR_DUAL_D1(x, x.d / (c * c))); }
inline Dual asinh(const Dual &x) { return Dual(std::asinh(x.v), COFACTOR_DUAL_D1(x, x.d / std::hypot(1.0, x.v))); }
inline Dual acosh(const Dual &x) { return Dual(std::acosh(x.v), COFACTOR_DUAL_D1(x, x.d / std::sqrt((x.v - 1.0) * (x.v + 1.0)))); }
inline Dual atanh(const Dual &x) { return Dual(std::atanh(x.v), COFACTOR_DUAL_D1(x, x.d / ((1.0 - x.v) * (1.0 + x.v)))); }
inline Dual erf(const Dual &x)   { return Dual(std::erf(x.v), COFACTOR_DUAL_D1(x, 1.12837916709551257390 * std::exp(-x.v * x.v) * x.d)); }
inline Dual erfc(const Dual &x)  { return Dual(std::erfc(x.v), COFACTOR_DUAL_D1(x, -1.12837916709551257390 * std::exp(-x.v * x.v) * x.d)); }
COFACTOR_DUAL_UNSUPPORTED(lgamma, "its derivative needs the digamma function, which <cmath> does not have")
COFACTOR_DUAL_UNSUPPORTED(tgamma, "its derivative needs the digamma function, which <cmath> does not have")
/* piecewise constant: derivative 0 */
inline Dual floor(const Dual &x) { return Dual(std::floor(x.v), 0.0); }
inline Dual ceil(const Dual &x)  { return Dual(std::ceil(x.v), 0.0); }
inline Dual trunc(const Dual &x) { return Dual(std::trunc(x.v), 0.0); }
inline Dual round(const Dual &x) { return Dual(std::round(x.v), 0.0); }
inline Dual rint(const Dual &x)  { return Dual(std::rint(x.v), 0.0); }
inline Dual nearbyint(const Dual &x) { return Dual(std::nearbyint(x.v), 0.0); }
inline Dual logb(const Dual &x)  { return Dual(std::logb(x.v), 0.0); }
/* integer results: the value, like an integer cast */
inline long lround(const Dual &x) { return std::lround(x.v); }
inline long long llround(const Dual &x) { return std::llround(x.v); }
inline long lrint(const Dual &x) { return std::lrint(x.v); }
inline long long llrint(const Dual &x) { return std::llrint(x.v); }
inline int ilogb(const Dual &x) { return std::ilogb(x.v); }
/* exact scalings by a power of two: the derivative scales the same way */
inline Dual ldexp(const Dual &x, int n) { return Dual(std::ldexp(x.v, n), std::ldexp(x.d, n)); }
inline Dual scalbn(const Dual &x, int n) { return Dual(std::scalbn(x.v, n), std::scalbn(x.d, n)); }
inline Dual frexp(const Dual &x, int *e) { double m = std::frexp(x.v, e); return Dual(m, std::ldexp(x.d, -*e)); }
/* x = integer part + fractional part: the integer part is piecewise constant, the fractional part has slope 1 */
inline Dual modf(const Dual &x, Dual *ipart) { double ip = 0.0; double f = std::modf(x.v, &ip); *ipart = Dual(ip, 0.0); return Dual(f, x.d); }
inline Dual copysign(const Dual &x, const Dual &y) {
    double v = std::copysign(x.v, y.v);
    if (x.v == 0.0) { return Dual(v, 0.0); }
    double sx = std::signbit(x.v) ? -1.0 : 1.0;
    double sy = std::signbit(y.v) ? -1.0 : 1.0;
    return Dual(v, (sx * sy) * x.d);
}
template <typename S, typename = typename std::enable_if<std::is_arithmetic<S>::value>::type>
inline Dual copysign(const Dual &x, S y) { return copysign(x, Dual(y)); }
template <typename S, typename = typename std::enable_if<std::is_arithmetic<S>::value>::type>
inline Dual copysign(S x, const Dual &y) { return Dual(std::copysign(static_cast<double>(x), y.v), 0.0); }
inline Dual fmod(const Dual &x, const Dual &y) {
    double r = std::fmod(x.v, y.v);
    if (!std::isfinite(r)) { return Dual(r, std::numeric_limits<double>::quiet_NaN()); }
    double q = std::trunc(x.v / y.v);
    return Dual(r, x.d - q * y.d);
}
template <typename S, typename = typename std::enable_if<std::is_arithmetic<S>::value>::type>
inline Dual fmod(const Dual &x, S y) {
    double r = std::fmod(x.v, static_cast<double>(y));
    return Dual(r, std::isfinite(r) ? x.d : std::numeric_limits<double>::quiet_NaN());
}
template <typename S, typename = typename std::enable_if<std::is_arithmetic<S>::value>::type>
inline Dual fmod(S x, const Dual &y) { return fmod(Dual(x), y); }
/* x - n y with n = x / y rounded to nearest: n is piecewise constant */
inline Dual remainder(const Dual &x, const Dual &y) {
    double r = std::remainder(x.v, y.v);
    if (!std::isfinite(r)) { return Dual(r, std::numeric_limits<double>::quiet_NaN()); }
    double n = std::nearbyint((x.v - r) / y.v);
    return Dual(r, x.d - n * y.d);
}
template <typename S, typename = typename std::enable_if<std::is_arithmetic<S>::value>::type>
inline Dual remainder(const Dual &x, S y) { return remainder(x, Dual(y)); }
template <typename S, typename = typename std::enable_if<std::is_arithmetic<S>::value>::type>
inline Dual remainder(S x, const Dual &y) { return remainder(Dual(x), y); }
/* max(x - y, 0) */
inline Dual fdim(const Dual &x, const Dual &y) { return Dual(std::fdim(x.v, y.v), (x.v > y.v) ? x.d - y.d : 0.0); }
template <typename S, typename = typename std::enable_if<std::is_arithmetic<S>::value>::type>
inline Dual fdim(const Dual &x, S y) { return fdim(x, Dual(y)); }
template <typename S, typename = typename std::enable_if<std::is_arithmetic<S>::value>::type>
inline Dual fdim(S x, const Dual &y) { return fdim(Dual(x), y); }
/* the primal is the fused multiply-add of <cmath>, as in the double code (a.v * b.v + c.v would round twice) */
inline Dual fma(const Dual &a, const Dual &b, const Dual &c) {
    return Dual(std::fma(a.v, b.v, c.v), (a.d == 0.0 && b.d == 0.0 && c.d == 0.0) ? 0.0 : a.d * b.v + a.v * b.d + c.d);
}
inline Dual hypot(const Dual &a, const Dual &b) {
    double h = std::hypot(a.v, b.v);
    return Dual(h, (h == 0.0 || (a.d == 0.0 && b.d == 0.0)) ? 0.0 : (a.v / h) * a.d + (b.v / h) * b.d);
}
template <typename S, typename = typename std::enable_if<std::is_arithmetic<S>::value>::type>
inline Dual hypot(const Dual &a, S b) { return hypot(a, Dual(b)); }
template <typename S, typename = typename std::enable_if<std::is_arithmetic<S>::value>::type>
inline Dual hypot(S a, const Dual &b) { return hypot(Dual(a), b); }
inline Dual pow(const Dual &x, const Dual &y) {
    double p = std::pow(x.v, y.v);
    /* d(x^y)/dx = y x^(y-1); for y = 0 it is 0 for every x (pow(x, 0) = 1), also at x = 0 where the formula gives 0 * inf */
    double dx = (x.d == 0.0 || y.v == 0.0) ? 0.0 : y.v * std::pow(x.v, y.v - 1.0) * x.d;
    /* d(x^y)/dy = x^y log(x) is undefined over the reals for x <= 0: never silently drop y.d != 0 */
    double dy = (y.d == 0.0) ? 0.0 : ((x.v > 0.0) ? p * std::log(x.v) * y.d : std::numeric_limits<double>::quiet_NaN());
    return Dual(p, dx + dy);
}
/* constant exponent of any arithmetic type (int, long, unsigned, float, double): the primal is std::pow(double, S) as in
   the double code */
template <typename S, typename = typename std::enable_if<std::is_arithmetic<S>::value>::type>
inline Dual pow(const Dual &x, S y) {
    double p = std::pow(x.v, y);
    double yd = static_cast<double>(y);
    return Dual(p, (x.d == 0.0 || yd == 0.0) ? 0.0 : yd * std::pow(x.v, yd - 1.0) * x.d);
}
template <typename S, typename = typename std::enable_if<std::is_arithmetic<S>::value>::type>
inline Dual pow(S x, const Dual &y) {
    double xd = static_cast<double>(x);
    double p = std::pow(xd, y.v);
    double dy = (y.d == 0.0) ? 0.0 : ((xd > 0.0) ? p * std::log(xd) * y.d : std::numeric_limits<double>::quiet_NaN());
    return Dual(p, dy);
}
/* fmin / fmax: the value is std::fmin / std::fmax (a NaN argument is ignored, as in IEEE 754); the derivative is that of
   the argument returned; on a tie the first argument */
inline Dual fmin(const Dual &a, const Dual &b) {
    double v = std::fmin(a.v, b.v);
    if (std::isnan(a.v)) { return Dual(v, b.d); }
    if (std::isnan(b.v)) { return Dual(v, a.d); }
    return Dual(v, (a.v <= b.v) ? a.d : b.d);
}
inline Dual fmax(const Dual &a, const Dual &b) {
    double v = std::fmax(a.v, b.v);
    if (std::isnan(a.v)) { return Dual(v, b.d); }
    if (std::isnan(b.v)) { return Dual(v, a.d); }
    return Dual(v, (a.v >= b.v) ? a.d : b.d);
}
template <typename S, typename = typename std::enable_if<std::is_arithmetic<S>::value>::type>
inline Dual fmin(const Dual &a, S b) { return fmin(a, Dual(b)); }
template <typename S, typename = typename std::enable_if<std::is_arithmetic<S>::value>::type>
inline Dual fmin(S a, const Dual &b) { return fmin(Dual(a), b); }
template <typename S, typename = typename std::enable_if<std::is_arithmetic<S>::value>::type>
inline Dual fmax(const Dual &a, S b) { return fmax(a, Dual(b)); }
template <typename S, typename = typename std::enable_if<std::is_arithmetic<S>::value>::type>
inline Dual fmax(S a, const Dual &b) { return fmax(Dual(a), b); }
/* min / max: exactly std::min / std::max, i.e. (b < a) ? b : a and (a < b) ? b : a. With a NaN the FIRST argument is
   returned (unlike fmin / fmax). Constrained so std::min(int, int) inside a re-typed block resolves to std::min<int>. */
inline Dual min(const Dual &a, const Dual &b)  { return (b.v < a.v) ? b : a; }
template <typename S, typename = typename std::enable_if<std::is_arithmetic<S>::value>::type>
inline Dual min(const Dual &a, S b)            { return min(a, Dual(b)); }
template <typename S, typename = typename std::enable_if<std::is_arithmetic<S>::value>::type>
inline Dual min(S a, const Dual &b)            { return min(Dual(a), b); }
inline Dual max(const Dual &a, const Dual &b)  { return (a.v < b.v) ? b : a; }
template <typename S, typename = typename std::enable_if<std::is_arithmetic<S>::value>::type>
inline Dual max(const Dual &a, S b)            { return max(a, Dual(b)); }
template <typename S, typename = typename std::enable_if<std::is_arithmetic<S>::value>::type>
inline Dual max(S a, const Dual &b)            { return max(Dual(a), b); }
/* classification looks at the value only, so that code branching on it takes the same path as the double code */
inline bool isfinite(const Dual &x) { return std::isfinite(x.v); }
inline bool isnan(const Dual &x)    { return std::isnan(x.v); }
inline bool isinf(const Dual &x)    { return std::isinf(x.v); }
inline bool isnormal(const Dual &x) { return std::isnormal(x.v); }
inline bool signbit(const Dual &x)  { return std::signbit(x.v); }
inline int fpclassify(const Dual &x) { return std::fpclassify(x.v); }

/* Holomorphic / Wirtinger forward-mode complex dual numbers for spherical-harmonic / wave / FFT kernels. */
struct DualComplex {
    Dual re;
    Dual im;

    constexpr DualComplex() : re(), im() {}
    constexpr DualComplex(double r, double i = 0.0) : re(r), im(i) {}
    constexpr DualComplex(const Dual &r, const Dual &i = Dual()) : re(r), im(i) {}
    explicit DualComplex(const std::complex<double> &z) : re(z.real()), im(z.imag()) {}

    constexpr Dual real() const { return re; }
    constexpr Dual imag() const { return im; }
    constexpr DualComplex conj() const { return DualComplex(re, -im); }
    constexpr Dual norm() const { return re * re + im * im; }
    Dual abs() const { return hypot(re, im); }

    constexpr DualComplex operator-() const { return DualComplex(-re, -im); }
    DualComplex &operator+=(const DualComplex &o) { re += o.re; im += o.im; return *this; }
    DualComplex &operator-=(const DualComplex &o) { re -= o.re; im -= o.im; return *this; }
    DualComplex &operator*=(const DualComplex &o) {
        Dual ore = o.re, oim = o.im; /* safe under self-aliasing z *= z */
        Dual nr = re * ore - im * oim;
        Dual ni = re * oim + im * ore;
        re = nr; im = ni;
        return *this;
    }
    DualComplex &operator/=(const DualComplex &o) {
        Dual ore = o.re, oim = o.im; /* safe under self-aliasing z /= z */
        Dual d = ore * ore + oim * oim;
        Dual nr = (re * ore + im * oim) / d;
        Dual ni = (im * ore - re * oim) / d;
        re = nr; im = ni;
        return *this;
    }
};

constexpr inline DualComplex operator+(const DualComplex &a, const DualComplex &b) { return DualComplex(a.re + b.re, a.im + b.im); }
constexpr inline DualComplex operator-(const DualComplex &a, const DualComplex &b) { return DualComplex(a.re - b.re, a.im - b.im); }
constexpr inline DualComplex operator*(const DualComplex &a, const DualComplex &b) {
    return DualComplex(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re);
}
constexpr inline DualComplex operator*(const DualComplex &a, const Dual &s) { return DualComplex(a.re * s, a.im * s); }
constexpr inline DualComplex operator*(const Dual &s, const DualComplex &a) { return DualComplex(s * a.re, s * a.im); }
constexpr inline DualComplex operator/(const DualComplex &a, const DualComplex &b) {
    Dual d = b.re * b.re + b.im * b.im;
    return DualComplex((a.re * b.re + a.im * b.im) / d, (a.im * b.re - a.re * b.im) / d);
}
inline DualComplex exp(const DualComplex &z) {
    Dual er = exp(z.re);
    return DualComplex(er * cos(z.im), er * sin(z.im));
}

/* Dense Jacobian helper: fills J[m * n] (row-major m outputs x n inputs) via n seeded forward passes of F(const Dual*, Dual*). */
template <typename Fn>
inline void dual_jacobian(Fn &&fn, const double *x, int n, double *y_primal, double *J, int m) {
    std::vector<Dual> xd(n), yd(m);
    for (int j = 0; j < n; j++) { xd[j] = Dual(x[j], 0.0); }
    for (int col = 0; col < n; col++) {
        xd[col].d = 1.0;
        for (int row = 0; row < m; row++) { yd[row] = Dual(0.0, 0.0); }
        fn(xd.data(), yd.data());
        if (col == 0 && y_primal) {
            for (int row = 0; row < m; row++) { y_primal[row] = yd[row].v; }
        }
        for (int row = 0; row < m; row++) { J[row * n + col] = yd[row].d; }
        xd[col].d = 0.0;
    }
}

} // namespace cofactor

#undef COFACTOR_DUAL_D1
#undef COFACTOR_DUAL_UNSUPPORTED

/* Namespace alias for `#define std cofactor_dual_std` around extracted blocks that call `std::sqrt` etc. Both the <cmath>
   function and the Dual overload are visible under each name, so std::abs(i - j) on ints, std::sqrt(2.0) on a literal
   and std::sqrt(x) on a re-typed variable all resolve as in the double code. */
namespace cofactor_dual_std {
using namespace std;
using std::abs;
using cofactor::abs;
using std::acos;
using cofactor::acos;
using std::acosh;
using cofactor::acosh;
using std::asin;
using cofactor::asin;
using std::asinh;
using cofactor::asinh;
using std::atan;
using cofactor::atan;
using std::atan2;
using cofactor::atan2;
using std::atanh;
using cofactor::atanh;
using std::cbrt;
using cofactor::cbrt;
using std::ceil;
using cofactor::ceil;
using std::copysign;
using cofactor::copysign;
using std::cos;
using cofactor::cos;
using std::cosh;
using cofactor::cosh;
using std::erf;
using cofactor::erf;
using std::erfc;
using cofactor::erfc;
using std::exp;
using cofactor::exp;
using std::exp2;
using cofactor::exp2;
using std::expm1;
using cofactor::expm1;
using std::fabs;
using cofactor::fabs;
using std::fdim;
using cofactor::fdim;
using std::floor;
using cofactor::floor;
using std::fma;
using cofactor::fma;
using std::fmax;
using cofactor::fmax;
using std::fmin;
using cofactor::fmin;
using std::fmod;
using cofactor::fmod;
using std::fpclassify;
using cofactor::fpclassify;
using std::frexp;
using cofactor::frexp;
using std::hypot;
using cofactor::hypot;
using std::ilogb;
using cofactor::ilogb;
using std::isfinite;
using cofactor::isfinite;
using std::isinf;
using cofactor::isinf;
using std::isnan;
using cofactor::isnan;
using std::isnormal;
using cofactor::isnormal;
using std::ldexp;
using cofactor::ldexp;
using std::lgamma;
using cofactor::lgamma;
using std::llrint;
using cofactor::llrint;
using std::llround;
using cofactor::llround;
using std::log;
using cofactor::log;
using std::log10;
using cofactor::log10;
using std::log1p;
using cofactor::log1p;
using std::log2;
using cofactor::log2;
using std::logb;
using cofactor::logb;
using std::lrint;
using cofactor::lrint;
using std::lround;
using cofactor::lround;
using std::max;
using cofactor::max;
using std::min;
using cofactor::min;
using std::modf;
using cofactor::modf;
using std::nearbyint;
using cofactor::nearbyint;
using std::pow;
using cofactor::pow;
using std::remainder;
using cofactor::remainder;
using std::rint;
using cofactor::rint;
using std::round;
using cofactor::round;
using std::scalbn;
using cofactor::scalbn;
using std::signbit;
using cofactor::signbit;
using std::sin;
using cofactor::sin;
using std::sinh;
using cofactor::sinh;
using std::sqrt;
using cofactor::sqrt;
using std::tan;
using cofactor::tan;
using std::tanh;
using cofactor::tanh;
using std::tgamma;
using cofactor::tgamma;
using std::trunc;
using cofactor::trunc;
} // namespace cofactor_dual_std

/* Make unqualified math calls in extracted C/C++ kernels find Dual overloads alongside <cmath>. */
using cofactor::Dual;
using cofactor::DualComplex;
using cofactor::abs;
using cofactor::acos;
using cofactor::acosh;
using cofactor::asin;
using cofactor::asinh;
using cofactor::atan;
using cofactor::atan2;
using cofactor::atanh;
using cofactor::cbrt;
using cofactor::ceil;
using cofactor::copysign;
using cofactor::cos;
using cofactor::cosh;
using cofactor::erf;
using cofactor::erfc;
using cofactor::exp;
using cofactor::exp2;
using cofactor::expm1;
using cofactor::fabs;
using cofactor::fdim;
using cofactor::floor;
using cofactor::fma;
using cofactor::fmax;
using cofactor::fmin;
using cofactor::fmod;
using cofactor::fpclassify;
using cofactor::frexp;
using cofactor::hypot;
using cofactor::ilogb;
using cofactor::isfinite;
using cofactor::isinf;
using cofactor::isnan;
using cofactor::isnormal;
using cofactor::ldexp;
using cofactor::lgamma;
using cofactor::llrint;
using cofactor::llround;
using cofactor::log;
using cofactor::log10;
using cofactor::log1p;
using cofactor::log2;
using cofactor::logb;
using cofactor::lrint;
using cofactor::lround;
using cofactor::modf;
using cofactor::nearbyint;
using cofactor::pow;
using cofactor::remainder;
using cofactor::rint;
using cofactor::round;
using cofactor::scalbn;
using cofactor::signbit;
using cofactor::sin;
using cofactor::sinh;
using cofactor::sqrt;
using cofactor::tan;
using cofactor::tanh;
using cofactor::tgamma;
using cofactor::trunc;

#endif // COFACTOR_DUAL_H
