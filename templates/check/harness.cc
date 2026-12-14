// cofactor check harness: calls the copied code (ext_*.h) and records checks; see docs/WRITING_A_CHECK.md.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include "cofactor_ad.h"       // cofactor::fwd_deriv, fwd_grad, fwd_jacobian, rev_deriv, has_reverse_ad
#include "cofactor_checks.h"   // rec(), not_run(), relerr(), exclude(), load_bars(), cofactor_report()
namespace primal_ns {
#include "ext_code.h"          // written by spec.py
}
#ifdef COFACTOR_DUAL_AD
namespace dual_ns {
#define std cofactor_dual_std
#define double cofactor::Dual
#include "ext_code.h"
#undef double
#undef std
}
namespace ad_ns = dual_ns;
#else
namespace ad_ns = primal_ns;
#endif
using primal_ns::my_function;

int main(int argc, char **argv)
{
    std::string cfg = (argc > 1) ? argv[1] : "default";
    if(!getenv("COFACTOR_BARS") || !load_bars(getenv("COFACTOR_BARS"), cfg)) {printf("cofactor: set COFACTOR_BARS\n"); return 4;}
    const bool have_rev = cofactor::has_reverse_ad();
    for(int i = 0; i < 1000; i++)
    {
        double x = 0.1 + i * 1e-3;
        char w[64]; snprintf(w, sizeof(w), "%s x=%g", cfg.c_str(), x);
        // row 0: the copied code reproduces what the original produces (here: just finite)
        double f = my_function(x);
        rec("0 copied code runs (1 = not finite)", std::isfinite(f) ? 0 : 1, w);
        // a derivative check: compare a hand-coded derivative, an identity or a booking with AD
        double d = cofactor::fwd_deriv(
            [](double u) { return primal_ns::my_function(u); },
            [](cofactor::ADScalar u) { return ad_ns::my_function(u); },
            x);
        // TODO: replace not_run(...) below with rec("(1) ...", fabs(hand_deriv(x) - d) / fmax(fabs(d), 1e-300), w);
        if(have_rev)
        {
            double r = cofactor::rev_deriv([](double u) { return primal_ns::my_function(u); }, x);
            rec("(2) Enzyme reverse = forward", fabs(r - d) / fmax(fabs(d), 1e-300), w);
        }
    }
    not_run("(1) TODO: hand derivative = Enzyme", "template placeholder: replace with real comparison");
    if(!have_rev)
    {
        not_run("(2) Enzyme reverse = forward", cofactor::no_reverse_reason());
    }
    return cofactor_report("TODO_check_name");
}
