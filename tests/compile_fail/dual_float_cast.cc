// EXPECT-ERROR: a cast of a Dual to float/double would silently drop the derivative
// (float)x in copied code: y would be 2 x with derivative 0 instead of 2 (audit 2026-12-19, finding 7)
#include "cofactor_dual.h"
namespace dual_ns {
#define double cofactor::Dual
double f(double x) { float s = (float)x; return s * 2.0; }
#undef double
}
int main() { return (int)dual_ns::f(cofactor::Dual(3.7, 1.0)).d; }
