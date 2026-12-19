// EXPECT-ERROR: error
// int k = x needs an explicit cast under re-typing ((int)x works); an implicit conversion would make x > 0 ? x : 0 ambiguous
#include "cofactor_dual.h"
int main() { cofactor::Dual x(3.7, 1.0); int k = x; return k; }
