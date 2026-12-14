// Unified AD wrapper for cofactor harnesses: one harness code path across Enzyme (forward + reverse) and Dual (forward).
//
// In a harness:
//   1. Include the extracted code in `primal_ns` (plain double) and, when `COFACTOR_DUAL_AD` is enabled, in `dual_ns`
//      using `COFACTOR_AD_BEGIN_DUAL_NS` / `COFACTOR_AD_END_DUAL_NS` (which re-types `double` -> `cofactor::Dual` and
//      aliases `std` -> `cofactor_dual_std`; under Enzyme builds `dual_ns` aliases `primal_ns` with zero duplication).
//   2. Differentiate with a single code path:
//        - `cofactor::fwd_deriv(fn_primal, fn_dual, x)` for `double(Scalar)`
//        - `cofactor::fwd_grad(fn_primal, fn_dual, x, n, grad)` for `Scalar(const Scalar*)`
//        - `cofactor::fwd_jacobian(fn_primal, fn_dual, x, n, J, m)` for `void(const Scalar*, Scalar*)`
//        - `cofactor::has_reverse_ad()` + `cofactor::rev_deriv(fn_primal, x)` (calling `not_run(row, ...)` when false)
#ifndef COFACTOR_AD_H
#define COFACTOR_AD_H

#include <cmath>
#include <type_traits>
#include <vector>
#include "cofactor_enzyme.h"

namespace cofactor {

#ifdef COFACTOR_DUAL_AD
using ADScalar = Dual;
#else
using ADScalar = double;
#endif

constexpr inline bool has_reverse_ad() {
#if defined(FWD_ONLY) || defined(COFACTOR_DUAL_AD)
    return false;
#else
    return true;
#endif
}

inline const char *no_reverse_reason() {
#ifdef COFACTOR_DUAL_AD
    return "Dual backend is forward-only; needs Enzyme reverse mode";
#else
    return "needs Enzyme reverse mode";
#endif
}

#ifndef COFACTOR_DUAL_AD
namespace detail {
template <typename Fn>
static double call_scalar_1(const void *fn, double x) { return (*static_cast<const Fn *>(fn))(x); }

template <typename Fn>
static double call_scalar_n(const void *fn, const double *x) { return (*static_cast<const Fn *>(fn))(x); }

template <typename Fn>
static void call_vec_mn(const void *fn, const double *x, double *y) { (*static_cast<const Fn *>(fn))(x, y); }
} // namespace detail
#endif

/* Scalar forward derivative df/dx at x: calls fn_dual(Dual(x, 1)).d under Dual AD, or Enzyme __enzyme_fwddiff on fn_primal. */
template <typename FnPrimal, typename FnDual>
inline double fwd_deriv(FnPrimal &&fn_primal, FnDual &&fn_dual, double x) {
#ifdef COFACTOR_DUAL_AD
    (void)fn_primal;
    return fn_dual(Dual(x, 1.0)).d;
#else
    (void)fn_dual;
    using Fn = typename std::remove_reference<FnPrimal>::type;
    const void *ctx = static_cast<const void *>(&fn_primal);
    return __enzyme_fwddiff<double>((void *)&detail::call_scalar_1<Fn>,
                                    enzyme_const, ctx, x, 1.0);
#endif
}

/* Single-function overload when a generic lambda / template `auto fn = [&](auto x) { ... };` works for both double and Dual. */
template <typename FnGeneric>
inline double fwd_deriv(FnGeneric &&fn, double x) {
    return fwd_deriv(fn, fn, x);
}

/* Scalar reverse derivative df/dx at x via Enzyme reverse mode (returns NAN if called when !has_reverse_ad()). */
template <typename FnPrimal>
inline double rev_deriv(FnPrimal &&fn_primal, double x) {
#if defined(FWD_ONLY) || defined(COFACTOR_DUAL_AD)
    (void)fn_primal; (void)x;
    return NAN;
#else
    using Fn = typename std::remove_reference<FnPrimal>::type;
    const void *ctx = static_cast<const void *>(&fn_primal);
    return __enzyme_autodiff<double>((void *)&detail::call_scalar_1<Fn>,
                                     enzyme_const, ctx, x);
#endif
}

/* Forward-mode gradient grad[0..n-1] = df/dx of a scalar function f(const Scalar x[n]). */
template <typename FnPrimal, typename FnDual>
inline void fwd_grad(FnPrimal &&fn_primal, FnDual &&fn_dual, const double *x, int n, double *grad) {
#ifdef COFACTOR_DUAL_AD
    (void)fn_primal;
    std::vector<Dual> xd(n);
    for (int j = 0; j < n; j++) { xd[j] = Dual(x[j], 0.0); }
    for (int col = 0; col < n; col++) {
        xd[col].d = 1.0;
        grad[col] = fn_dual(xd.data()).d;
        xd[col].d = 0.0;
    }
#else
    (void)fn_dual;
    using Fn = typename std::remove_reference<FnPrimal>::type;
    const void *ctx = static_cast<const void *>(&fn_primal);
    std::vector<double> dx(n, 0.0);
    for (int col = 0; col < n; col++) {
        dx[col] = 1.0;
        grad[col] = __enzyme_fwddiff<double>((void *)&detail::call_scalar_n<Fn>,
                                             enzyme_const, ctx, enzyme_dup, x, dx.data());
        dx[col] = 0.0;
    }
#endif
}

template <typename FnGeneric>
inline void fwd_grad(FnGeneric &&fn, const double *x, int n, double *grad) {
    fwd_grad(fn, fn, x, n, grad);
}

/* Dense m x n Jacobian J[row * n + col] = dy[row]/dx[col] of void f(const Scalar x[n], Scalar y[m]).
   If y_primal != nullptr, also writes the primal output y(x) into y_primal[0..m-1]. */
template <typename FnPrimal, typename FnDual>
inline void fwd_jacobian(FnPrimal &&fn_primal, FnDual &&fn_dual,
                         const double *x, int n, double *J, int m, double *y_primal = nullptr) {
#ifdef COFACTOR_DUAL_AD
    (void)fn_primal;
    dual_jacobian(fn_dual, x, n, y_primal, J, m);
#else
    (void)fn_dual;
    using Fn = typename std::remove_reference<FnPrimal>::type;
    const void *ctx = static_cast<const void *>(&fn_primal);
    std::vector<double> dx(n, 0.0), y(m, 0.0), dy(m, 0.0);
    for (int col = 0; col < n; col++) {
        dx[col] = 1.0;
        for (int row = 0; row < m; row++) { y[row] = 0.0; dy[row] = 0.0; }
        __enzyme_fwddiff<void>((void *)&detail::call_vec_mn<Fn>,
                               enzyme_const, ctx,
                               enzyme_dup, x, dx.data(),
                               enzyme_dup, y.data(), dy.data());
        if (col == 0 && y_primal) {
            for (int row = 0; row < m; row++) { y_primal[row] = y[row]; }
        }
        for (int row = 0; row < m; row++) { J[row * n + col] = dy[row]; }
        dx[col] = 0.0;
    }
#endif
}

template <typename FnGeneric>
inline void fwd_jacobian(FnGeneric &&fn, const double *x, int n, double *J, int m, double *y_primal = nullptr) {
    fwd_jacobian(fn, fn, x, n, J, m, y_primal);
}

} // namespace cofactor

#endif // COFACTOR_AD_H
