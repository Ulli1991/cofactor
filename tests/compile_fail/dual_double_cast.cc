// EXPECT-ERROR: a cast of a Dual to float/double would silently drop the derivative
// an explicit cast to double in harness code (outside the re-typed region) must use cofactor::primal(x) or .v
#include "cofactor_dual.h"
int main() { cofactor::Dual x(3.7, 1.0); double v = static_cast<double>(x); return (int)v; }
