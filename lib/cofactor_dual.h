// Exact IEEE-754 forward-mode Dual and DualComplex automatic differentiation for cofactor harnesses (C++14/17/20).
// Enables 'cofactor run' out of the box on macOS AppleClang, GCC, and Clang workstations without the Enzyme LLVM plugin
// (ad_backend = auto | dual, or -DCOFACTOR_DUAL_AD), while preserving verbatim Enzyme builds on cluster toolchains.
//
// Two drop-in usage patterns in harness.cc:
//   1. Type-generic / overloaded functions: evaluate f(Dual(x, 1.0)) or f(DualVec...) directly and read .d.
//   2. Scalar double(double, ...) functions with COFACTOR_DUAL_AD:
//        - For single-input / multi-const scalar functions, cofactor_enzyme.h routes __enzyme_fwddiff<double>
//          when registered or called via Dual-templated kernels; or use cofactor::fwd_grad(...) directly.
#ifndef COFACTOR_DUAL_H
#define COFACTOR_DUAL_H

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <type_traits>
#include <vector>

namespace cofactor {

struct Dual {
    double v;
    double d;

    constexpr Dual() : v(0.0), d(0.0) {}
    constexpr Dual(double val) : v(val), d(0.0) {}
    constexpr Dual(int val) : v(static_cast<double>(val)), d(0.0) {}
    constexpr Dual(long val) : v(static_cast<double>(val)), d(0.0) {}
    constexpr Dual(float val) : v(static_cast<double>(val)), d(0.0) {}
    constexpr Dual(double val, double der) : v(val), d(der) {}

    explicit constexpr operator double() const { return v; }
    explicit constexpr operator float() const { return static_cast<float>(v); }
    explicit constexpr operator bool() const { return v != 0.0; }

    constexpr Dual operator+() const { return *this; }
    constexpr Dual operator-() const { return Dual(-v, -d); }

    Dual &operator+=(const Dual &o) { v += o.v; d += o.d; return *this; }
    Dual &operator-=(const Dual &o) { v -= o.v; d -= o.d; return *this; }
    Dual &operator*=(const Dual &o) {
        double ov = o.v, od = o.d; /* safe under self-aliasing x *= x */
        d = d * ov + v * od;
        v *= ov;
        return *this;
    }
    Dual &operator/=(const Dual &o) {
        double ov = o.v, od = o.d; /* safe under self-aliasing x /= x */
        double q = v / ov;
        d = (d - q * od) / ov;
        v = q;
        return *this;
    }
    Dual &operator+=(double s) { v += s; return *this; }
    Dual &operator-=(double s) { v -= s; return *this; }
    Dual &operator*=(double s) { v *= s; d *= s; return *this; }
    Dual &operator/=(double s) { v /= s; d /= s; return *this; }
};

constexpr inline Dual operator+(const Dual &a, const Dual &b) { return Dual(a.v + b.v, a.d + b.d); }
constexpr inline Dual operator-(const Dual &a, const Dual &b) { return Dual(a.v - b.v, a.d - b.d); }
constexpr inline Dual operator*(const Dual &a, const Dual &b) { return Dual(a.v * b.v, a.d * b.v + a.v * b.d); }
constexpr inline Dual operator/(const Dual &a, const Dual &b) {
    /* primal is the plain IEEE division (bitwise what the double code computes); the derivative is written as
       (a' - q b') / b so that it neither overflows nor underflows through b*b */
    return Dual(a.v / b.v, (a.d - (a.v / b.v) * b.d) / b.v);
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
constexpr inline Dual operator*(const Dual &a, S b) { double sb = static_cast<double>(b); return Dual(a.v * sb, a.d * sb); }
template <typename S, typename = typename std::enable_if<std::is_arithmetic<S>::value>::type>
constexpr inline Dual operator*(S a, const Dual &b) { double sa = static_cast<double>(a); return Dual(sa * b.v, sa * b.d); }
template <typename S, typename = typename std::enable_if<std::is_arithmetic<S>::value>::type>
constexpr inline Dual operator/(const Dual &a, S b) { return Dual(a.v / static_cast<double>(b), a.d / static_cast<double>(b)); }
template <typename S, typename = typename std::enable_if<std::is_arithmetic<S>::value>::type>
constexpr inline Dual operator/(S a, const Dual &b) {
    return Dual(static_cast<double>(a) / b.v, -(static_cast<double>(a) / b.v) * b.d / b.v);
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
inline Dual fabs(const Dual &x)  { return (x.v < 0.0) ? -x : ((x.v > 0.0) ? x : Dual(0.0, 0.0)); }
inline Dual abs(const Dual &x)   { return fabs(x); }
inline Dual sqrt(const Dual &x)  { double s = std::sqrt(x.v); return Dual(s, (x.d == 0.0) ? 0.0 : x.d / (2.0 * s)); }
inline Dual cbrt(const Dual &x)  { double c = std::cbrt(x.v); return Dual(c, (x.d == 0.0) ? 0.0 : x.d / (3.0 * c * c)); }
inline Dual exp(const Dual &x)   { double e = std::exp(x.v); return Dual(e, e * x.d); }
inline Dual exp2(const Dual &x)  { double e = std::exp2(x.v); return Dual(e, e * 0.69314718055994530942 * x.d); }
inline Dual expm1(const Dual &x) { return Dual(std::expm1(x.v), std::exp(x.v) * x.d); }
inline Dual log(const Dual &x)   { return Dual(std::log(x.v), x.d / x.v); }
inline Dual log10(const Dual &x) { return Dual(std::log10(x.v), x.d / (x.v * 2.30258509299404568402)); }
inline Dual log2(const Dual &x)  { return Dual(std::log2(x.v), x.d / (x.v * 0.69314718055994530942)); }
inline Dual log1p(const Dual &x) { return Dual(std::log1p(x.v), x.d / (1.0 + x.v)); }
inline Dual sin(const Dual &x)   { return Dual(std::sin(x.v), std::cos(x.v) * x.d); }
inline Dual cos(const Dual &x)   { return Dual(std::cos(x.v), -std::sin(x.v) * x.d); }
inline Dual tan(const Dual &x)   { double c = std::cos(x.v); return Dual(std::tan(x.v), x.d / (c * c)); }
inline Dual asin(const Dual &x)  { return Dual(std::asin(x.v), x.d / std::sqrt(1.0 - x.v * x.v)); }
inline Dual acos(const Dual &x)  { return Dual(std::acos(x.v), -x.d / std::sqrt(1.0 - x.v * x.v)); }
inline Dual atan(const Dual &x)  { return Dual(std::atan(x.v), x.d / (1.0 + x.v * x.v)); }
inline Dual atan2(const Dual &y, const Dual &x) {
    double r2 = x.v * x.v + y.v * y.v;
    return Dual(std::atan2(y.v, x.v), (x.v * y.d - y.v * x.d) / r2);
}
inline Dual atan2(const Dual &y, double x) { return atan2(y, Dual(x)); }
inline Dual atan2(double y, const Dual &x) { return atan2(Dual(y), x); }
inline Dual sinh(const Dual &x)  { return Dual(std::sinh(x.v), std::cosh(x.v) * x.d); }
inline Dual cosh(const Dual &x)  { return Dual(std::cosh(x.v), std::sinh(x.v) * x.d); }
inline Dual tanh(const Dual &x)  { double t = std::tanh(x.v); return Dual(t, (1.0 - t * t) * x.d); }
inline Dual erf(const Dual &x)   { return Dual(std::erf(x.v), 1.12837916709551257390 * std::exp(-x.v * x.v) * x.d); }
inline Dual erfc(const Dual &x)  { return Dual(std::erfc(x.v), -1.12837916709551257390 * std::exp(-x.v * x.v) * x.d); }
inline Dual floor(const Dual &x) { return Dual(std::floor(x.v), 0.0); }
inline Dual ceil(const Dual &x)  { return Dual(std::ceil(x.v), 0.0); }
inline Dual trunc(const Dual &x) { return Dual(std::trunc(x.v), 0.0); }
inline Dual round(const Dual &x) { return Dual(std::round(x.v), 0.0); }
inline Dual copysign(const Dual &x, const Dual &y) {
    double v = std::copysign(x.v, y.v);
    if (x.v == 0.0) { return Dual(v, 0.0); }
    double sx = std::signbit(x.v) ? -1.0 : 1.0;
    double sy = std::signbit(y.v) ? -1.0 : 1.0;
    return Dual(v, (sx * sy) * x.d);
}
inline Dual copysign(const Dual &x, double y) { return copysign(x, Dual(y)); }
inline Dual copysign(double x, const Dual &y) { return Dual(std::copysign(x, y.v), 0.0); }
inline Dual fmod(const Dual &x, const Dual &y) {
    double r = std::fmod(x.v, y.v);
    if (!std::isfinite(r)) { return Dual(r, std::numeric_limits<double>::quiet_NaN()); }
    double q = std::trunc(x.v / y.v);
    return Dual(r, x.d - q * y.d);
}
inline Dual fmod(const Dual &x, double y) {
    double r = std::fmod(x.v, y);
    return Dual(r, std::isfinite(r) ? x.d : std::numeric_limits<double>::quiet_NaN());
}
inline Dual fmod(double x, const Dual &y) { return fmod(Dual(x), y); }
inline Dual fma(const Dual &a, const Dual &b, const Dual &c) {
    return Dual(a.v * b.v + c.v, a.d * b.v + a.v * b.d + c.d);
}
inline Dual hypot(const Dual &a, const Dual &b) {
    double h = std::hypot(a.v, b.v);
    return Dual(h, (h == 0.0) ? 0.0 : (a.v / h) * a.d + (b.v / h) * b.d);
}
inline Dual hypot(const Dual &a, double b) { return hypot(a, Dual(b)); }
inline Dual hypot(double a, const Dual &b) { return hypot(Dual(a), b); }
inline Dual pow(const Dual &x, const Dual &y) {
    double p = std::pow(x.v, y.v);
    double dx = (x.d == 0.0) ? 0.0 : y.v * std::pow(x.v, y.v - 1.0) * x.d;
    /* d(x^y)/dy = x^y log(x) is undefined over the reals for x <= 0: never silently drop y.d != 0 */
    double dy = (y.d == 0.0) ? 0.0 : ((x.v > 0.0) ? p * std::log(x.v) * y.d : std::numeric_limits<double>::quiet_NaN());
    return Dual(p, dx + dy);
}
inline Dual pow(const Dual &x, double y) {
    double p = std::pow(x.v, y);
    return Dual(p, (x.d == 0.0) ? 0.0 : y * std::pow(x.v, y - 1.0) * x.d);
}
inline Dual pow(const Dual &x, int y) {
    double p = std::pow(x.v, y);
    return Dual(p, (x.d == 0.0 || y == 0) ? 0.0 : static_cast<double>(y) * std::pow(x.v, y - 1) * x.d);
}
inline Dual pow(double x, const Dual &y) {
    double p = std::pow(x, y.v);
    double dy = (y.d == 0.0) ? 0.0 : ((x > 0.0) ? p * std::log(x) * y.d : std::numeric_limits<double>::quiet_NaN());
    return Dual(p, dy);
}
inline Dual fmin(const Dual &a, const Dual &b) { return (a.v <= b.v) ? a : b; }
inline Dual fmin(const Dual &a, double b)      { return (a.v <= b) ? a : Dual(b); }
inline Dual fmin(double a, const Dual &b)      { return (a <= b.v) ? Dual(a) : b; }
inline Dual fmax(const Dual &a, const Dual &b) { return (a.v >= b.v) ? a : b; }
inline Dual fmax(const Dual &a, double b)      { return (a.v >= b) ? a : Dual(b); }
inline Dual fmax(double a, const Dual &b)      { return (a >= b.v) ? Dual(a) : b; }
/* Constrained so std::min(int, int) / std::max(int, int) inside a re-typed block resolves to std::min<int>, not Dual! */
inline Dual min(const Dual &a, const Dual &b)  { return fmin(a, b); }
template <typename S, typename = typename std::enable_if<std::is_arithmetic<S>::value>::type>
inline Dual min(const Dual &a, S b)            { return fmin(a, static_cast<double>(b)); }
template <typename S, typename = typename std::enable_if<std::is_arithmetic<S>::value>::type>
inline Dual min(S a, const Dual &b)            { return fmin(static_cast<double>(a), b); }
inline Dual max(const Dual &a, const Dual &b)  { return fmax(a, b); }
template <typename S, typename = typename std::enable_if<std::is_arithmetic<S>::value>::type>
inline Dual max(const Dual &a, S b)            { return fmax(a, static_cast<double>(b)); }
template <typename S, typename = typename std::enable_if<std::is_arithmetic<S>::value>::type>
inline Dual max(S a, const Dual &b)            { return fmax(static_cast<double>(a), b); }
inline bool isfinite(const Dual &x) { return std::isfinite(x.v) && std::isfinite(x.d); }
inline bool isnan(const Dual &x)    { return std::isnan(x.v) || std::isnan(x.d); }
inline bool isinf(const Dual &x)    { return std::isinf(x.v) || std::isinf(x.d); }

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

/* Namespace alias for `#define std cofactor_dual_std` around extracted blocks that call `std::sqrt` etc. */
namespace cofactor_dual_std {
using namespace std;
using cofactor::abs;
using cofactor::acos;
using cofactor::asin;
using cofactor::atan;
using cofactor::atan2;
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
using cofactor::floor;
using cofactor::fma;
using cofactor::fmax;
using cofactor::fmin;
using cofactor::fmod;
using cofactor::hypot;
using cofactor::isfinite;
using cofactor::isinf;
using cofactor::isnan;
using cofactor::log;
using cofactor::log10;
using cofactor::log1p;
using cofactor::log2;
using std::max;
using std::min;
using cofactor::max;
using cofactor::min;
using cofactor::pow;
using cofactor::round;
using cofactor::sin;
using cofactor::sinh;
using cofactor::sqrt;
using cofactor::tan;
using cofactor::tanh;
using cofactor::trunc;
} // namespace cofactor_dual_std

/* Make unqualified math calls in extracted C/C++ kernels find Dual overloads alongside <cmath>. */
using cofactor::Dual;
using cofactor::DualComplex;
using cofactor::abs;
using cofactor::acos;
using cofactor::asin;
using cofactor::atan;
using cofactor::atan2;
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
using cofactor::floor;
using cofactor::fma;
using cofactor::fmax;
using cofactor::fmin;
using cofactor::fmod;
using cofactor::hypot;
using cofactor::isfinite;
using cofactor::isinf;
using cofactor::isnan;
using cofactor::log;
using cofactor::log10;
using cofactor::log1p;
using cofactor::log2;
using cofactor::pow;
using cofactor::round;
using cofactor::sin;
using cofactor::sinh;
using cofactor::sqrt;
using cofactor::tan;
using cofactor::tanh;
using cofactor::trunc;

#endif // COFACTOR_DUAL_H
