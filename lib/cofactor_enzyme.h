// cofactor: Enzyme entry points (forward and reverse mode) and activity markers; no GIZMO dependence.
// Under -DCOFACTOR_DUAL_AD (selected automatically by ad_backend = auto on AppleClang or when enzyme_plugin is absent),
// includes cofactor_dual.h so harnesses can differentiate with forward-mode dual numbers (through cofactor_ad.h).
#ifndef COFACTOR_ENZYME_H
#define COFACTOR_ENZYME_H
extern int enzyme_dup, enzyme_const, enzyme_dupnoneed, enzyme_out;
#ifdef COFACTOR_DUAL_AD
#include "cofactor_dual.h"
/* Without the Enzyme plugin nothing defines these: a harness that calls them would end in an undefined symbol at link
   time. Stop at compile time with the way out. */
template <typename R, typename... A> R __enzyme_fwddiff(void *, A...)
{
    static_assert(sizeof(R) == 0, "cofactor: __enzyme_fwddiff needs the Enzyme plugin; this harness is compiled for the Dual "
                                  "backend. Use cofactor::fwd_deriv / fwd_grad / fwd_jacobian (cofactor_ad.h), which work "
                                  "with both backends.");
    return R();
}
template <typename R, typename... A> R __enzyme_autodiff(void *, A...)
{
    static_assert(sizeof(R) == 0, "cofactor: __enzyme_autodiff (reverse mode) needs the Enzyme plugin; the Dual backend is "
                                  "forward-only. Use cofactor::rev_deriv under cofactor::has_reverse_ad() and declare the row "
                                  "with not_run() otherwise (cofactor_ad.h).");
    return R();
}
#else
template <typename R, typename... A> R __enzyme_fwddiff(void *, A...);
template <typename R, typename... A> R __enzyme_autodiff(void *, A...);
#endif
#endif
