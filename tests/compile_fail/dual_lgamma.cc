// EXPECT-ERROR: lgamma is not supported by the Dual backend
// no derivative rule (digamma is not in <cmath>): must stop with a message, not with a silently wrong derivative
#include "cofactor_dual.h"
namespace dual_ns {
#define std cofactor_dual_std
#define double cofactor::Dual
double f(double x) { return std::lgamma(x); }
#undef double
#undef std
}
int main() { return (int)dual_ns::f(cofactor::Dual(3.7, 1.0)).d; }
