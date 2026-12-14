// Lightweight host-only Kokkos shim for cofactor Enzyme harnesses (C++17, zero external Kokkos link needed).
// Lets Enzyme differentiate extracted KOKKOS_INLINE_FUNCTION / KOKKOS_FUNCTION kernels and unmanaged 1D/2D Views on CPU.
#ifndef COFACTOR_KOKKOS_H
#define COFACTOR_KOKKOS_H
#include <algorithm>
#include <cmath>
#include <cstddef>

#ifndef KOKKOS_INLINE_FUNCTION
#define KOKKOS_INLINE_FUNCTION inline
#endif
#ifndef KOKKOS_FUNCTION
#define KOKKOS_FUNCTION inline
#endif
#ifndef KOKKOS_FORCEINLINE_FUNCTION
#define KOKKOS_FORCEINLINE_FUNCTION inline
#endif
#ifndef KOKKOS_LAMBDA
#define KOKKOS_LAMBDA [=]
#endif

namespace Kokkos {
using std::abs;
using std::cbrt;
using std::cos;
using std::exp;
using std::fabs;
using std::fma;
using std::fmax;
using std::fmin;
using std::hypot;
using std::isfinite;
using std::isnan;
using std::log;
using std::log10;
using std::max;
using std::min;
using std::pow;
using std::sin;
using std::sqrt;

template <typename T>
inline void atomic_add(T *dest, const T val) { *dest += val; }

template <typename T, typename U>
inline void atomic_add(T *dest, const U val) { *dest += static_cast<T>(val); }

template <typename T>
inline T atomic_fetch_add(T *dest, const T val) { T old = *dest; *dest += val; return old; }

template <typename T, typename U>
inline T atomic_fetch_add(T *dest, const U val) { T old = *dest; *dest += static_cast<T>(val); return old; }

template <typename T>
inline void atomic_max(T *dest, const T val) { if (val > *dest) *dest = val; }

template <typename T>
struct UnmanagedView1D {
    T *ptr;
    std::size_t n0;
    inline T &operator()(std::size_t i) const { return ptr[i]; }
    inline std::size_t extent(int) const { return n0; }
    inline T *data() const { return ptr; }
};
} // namespace Kokkos
#endif
