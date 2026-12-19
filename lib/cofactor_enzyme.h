// cofactor: Enzyme entry points (forward and reverse mode) and activity markers; no GIZMO dependence.
// Under -DCOFACTOR_DUAL_AD (selected automatically by ad_backend = auto on AppleClang or when enzyme_plugin is absent),
// includes cofactor_dual.h so harnesses can differentiate with forward-mode dual numbers (through cofactor_ad.h).
#ifndef COFACTOR_ENZYME_H
#define COFACTOR_ENZYME_H
#ifdef COFACTOR_DUAL_AD
#include "cofactor_dual.h"
#endif
extern int enzyme_dup, enzyme_const, enzyme_dupnoneed, enzyme_out;
template <typename R, typename... A> R __enzyme_fwddiff(void *, A...);
template <typename R, typename... A> R __enzyme_autodiff(void *, A...);
#endif
