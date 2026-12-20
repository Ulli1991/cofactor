// EXPECT-ERROR: __enzyme_fwddiff needs the Enzyme plugin
// a harness written for Enzyme only, compiled for the Dual backend: a readable error, not an undefined symbol at link time
#include "cofactor_enzyme.h"
static double f(double x) { return x * x; }
int main() { return (int)__enzyme_fwddiff<double>((void *)f, 3.0, 1.0); }
