// EXPECT-ERROR: error
// float y = x would drop the derivative: there is no implicit conversion from Dual to a floating-point type
#include "cofactor_dual.h"
int main() { cofactor::Dual x(3.7, 1.0); float y = x; return (int)y; }
