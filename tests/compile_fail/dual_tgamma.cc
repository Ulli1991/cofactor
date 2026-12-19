// EXPECT-ERROR: tgamma is not supported by the Dual backend
#include "cofactor_dual.h"
int main() { return (int)tgamma(cofactor::Dual(3.7, 1.0)).d; }
