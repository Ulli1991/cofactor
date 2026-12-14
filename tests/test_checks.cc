// Tests of lib/cofactor_checks.h (no Enzyme needed): bars, tags, NaN, missing rows, exclusions, exit codes.
// Build twice: g++ -std=c++14 -Ilib tests/test_checks.cc            (expects exit codes 0/1)
//              g++ -std=c++14 -Ilib -DFWD_ONLY tests/test_checks.cc (a passing run must give 2: incomplete)
#include <cmath>
#include <cstdio>
#include <string>
#include <unistd.h>
#include "cofactor_checks.h"

static int g_failures = 0;
static std::string bars_file(const char *content)
{
    std::string p = std::string("/tmp/cofactor_test_bars_") + std::to_string((long)getpid()) + ".txt";
    FILE *f = fopen(p.c_str(), "w"); fputs(content, f); fclose(f); return p;
}
static void reset() {g_stat.clear(); g_bars.clear(); g_notrun.clear();}
static void expect(const char *name, int got, int want)
{
    if(got != want) {printf("TEST FAIL: %s: got %d, want %d\n", name, got, want); g_failures++;}
    else {printf("TEST ok: %s\n", name);}
}
#ifdef FWD_ONLY
static const int PASS_CODE = 2;
#else
static const int PASS_CODE = 0;
#endif

int main()
{
    std::string b;

    reset(); b = bars_file("1e-12 (1)\n"); load_bars(b.c_str(), "cfg");
    rec("(1) check", 1e-14, "x"); expect("within bar", cofactor_report("t"), PASS_CODE);

    reset(); load_bars(b.c_str(), "cfg");
    rec("(1) check", 1e-6, "x"); expect("above bar", cofactor_report("t"), 1);

    reset(); load_bars(b.c_str(), "cfg");
    rec("(1) check", NAN, "x"); expect("NaN fails", cofactor_report("t"), 1);

    reset(); load_bars(b.c_str(), "cfg");
    rec("(1) check", NAN, "x"); rec("(1) check", 0.0, "y"); expect("NaN is not erased by a later finite record", cofactor_report("t"), 1);

    reset(); load_bars(b.c_str(), "cfg");
    not_run("(1) check", "needs reverse mode"); expect("not_run row: incomplete, never a pass", cofactor_report("t"), 2);

    reset(); load_bars(b.c_str(), "cfg");
    rec("(1) check", 0.0, "x"); not_run("(1) check", "needs reverse mode");
    expect("not_run wins over a record of the same row", cofactor_report("t"), 2);

    reset(); b = bars_file("1e-12 (1)\n1e-12 (2)\n"); load_bars(b.c_str(), "cfg");
    rec("(1) check", 1e-6, "x"); not_run("(2) check", "needs reverse mode");
    expect("a failing row beats not_run", cofactor_report("t"), 1);
    b = bars_file("1e-12 (1)\n");

    reset(); load_bars(b.c_str(), "cfg");
    rec("(9) other row", 1e-20, "x"); expect("bar without its row fails", cofactor_report("t"), 1);

    reset(); b = bars_file("1e-12 @psi (2) psi row\n"); load_bars(b.c_str(), "mfm_ded");
    expect("tagged bar ignored for other configs", cofactor_report("t"), PASS_CODE);

    reset(); load_bars(b.c_str(), "mfm_psi");
    expect("tagged bar required for matching config", cofactor_report("t"), 1);

    /* Whole-token @tag matching: @bug must NOT match nobug; @k1 must NOT match k10; multi-token @mfv_psi matches mfv_psi_nf */
    reset(); b = bars_file("1e-12 @bug (1) bug-only row\n1e-12 @k1 (2) k1-only row\n1e-12 @mfv_psi (3) mfv-psi row\n");
    load_bars(b.c_str(), "nobug");
    expect("@bug does not match nobug", cofactor_report("t"), PASS_CODE);

    reset(); load_bars(b.c_str(), "k10_3d");
    expect("@k1 does not match k10_3d", cofactor_report("t"), PASS_CODE);

    reset(); load_bars(b.c_str(), "mfv_ded_psi_nf");
    expect("@mfv_psi requires contiguous token sequence", cofactor_report("t"), PASS_CODE);

    reset(); load_bars(b.c_str(), "planted_bug");
    expect("@bug matches planted_bug", cofactor_report("t"), 1);

    reset(); load_bars(b.c_str(), "k1_3d");
    expect("@k1 matches k1_3d", cofactor_report("t"), 1);

    reset(); load_bars(b.c_str(), "mfv_psi_nf");
    expect("@mfv_psi matches mfv_psi_nf", cofactor_report("t"), 1);

    reset(); b = bars_file("1e-12 (1)\n"); load_bars(b.c_str(), "cfg");
    rec("(1) check", 0, "x"); rec("info: unbarred", 1e3, "x"); exclude("reached an abort path", "y");
    expect("unbarred rows and exclusions are not judged", cofactor_report("t"), PASS_CODE);

    /* Bounded exclusions: count bar on EXCLUDED:, fraction bar on EXCLUDED_FRACTION, and 100%-excluded guard */
    reset(); b = bars_file("1e-12 (1)\n2 EXCLUDED:\n"); load_bars(b.c_str(), "cfg");
    rec("(1) check", 0, "x");
    expect("exclusion count bar satisfied when zero exclusions", cofactor_report("t"), PASS_CODE);

    reset(); b = bars_file("1e-12 (1)\n2 EXCLUDED:\n"); load_bars(b.c_str(), "cfg");
    rec("(1) check", 0, "x"); exclude("abort path", "y1"); exclude("abort path", "y2");
    expect("exclusion count within bar passes", cofactor_report("t"), PASS_CODE);

    reset(); b = bars_file("1e-12 (1)\n2 EXCLUDED:\n"); load_bars(b.c_str(), "cfg");
    rec("(1) check", 0, "x"); exclude("abort path", "y1"); exclude("abort path", "y2"); exclude("abort path", "y3");
    expect("exclusion count above bar fails", cofactor_report("t"), 1);

    reset(); b = bars_file("1e-12 (1)\n2 EXCLUDED:\n"); load_bars(b.c_str(), "cfg");
    rec("(1) check", 0, "x"); exclude("abort path", "y1"); exclude("warn path", "y2"); exclude("other path", "y3");
    expect("total exclusion count across multiple reasons above bar fails", cofactor_report("t"), 1);

    reset(); b = bars_file("1e-12 (1)\n"); load_bars(b.c_str(), "cfg");
    exclude("all samples excluded", "y1"); exclude("all samples excluded", "y2");
    expect("100% excluded with barred row fails", cofactor_report("t"), 1);

    reset(); b = bars_file("1e-12 (1)\n0.25 EXCLUDED_FRACTION\n"); load_bars(b.c_str(), "cfg");
    for(int i = 0; i < 8; i++) { rec("(1) check", 0, "x"); }
    exclude("rare edge", "y1"); exclude("rare edge", "y2"); /* 2 / (8 + 2) = 0.20 <= 0.25 */
    expect("excluded fraction within bar passes", cofactor_report("t"), PASS_CODE);

    reset(); b = bars_file("1e-12 (1)\n0.25 EXCLUDED_FRACTION\n"); load_bars(b.c_str(), "cfg");
    rec("(1) check", 0, "x"); /* 9 / (1 + 9) = 0.90 > 0.25 */
    for(int i = 0; i < 9; i++) { exclude("nearly all samples excluded", "y"); }
    expect("excluded fraction above bar fails", cofactor_report("t"), 1);

    reset(); b = bars_file("1e-12 (1)\n0.25 EXCLUDED_FRACTION\n"); load_bars(b.c_str(), "cfg");
    for(int i = 0; i < 5; i++) { rec("(1) check", 0, "x"); } /* 0 / 5 = 0.0 <= 0.25 (even with zero exclude() calls) */
    expect("excluded fraction bar satisfied when zero exclusions", cofactor_report("t"), PASS_CODE);

    reset(); b = bars_file("1e-12 (1)\n1e-6 (1) long\n"); load_bars(b.c_str(), "cfg");
    rec("(1) long prefix row", 1e-8, "x"); rec("(1) short", 1e-14, "x");
    expect("longest matching prefix wins", cofactor_report("t"), PASS_CODE);

    double a[2] = {1, NAN}, c[2] = {1, 2};
    expect("relerr propagates NaN", std::isnan(relerr(a, c, 2)) ? 1 : 0, 1);
    double inf_a[2] = {100.0, INFINITY}, inf_b[2] = {1.0, INFINITY}, scale_s[2] = {1.0, 1.0};
    expect("relerr rejects Inf instead of returning 0", std::isnan(relerr(inf_a, inf_b, 2)) ? 1 : 0, 1);
    expect("relerr_s rejects Inf instead of returning 0", std::isnan(relerr_s(inf_a, inf_b, scale_s, 2)) ? 1 : 0, 1);
    reset(); b = bars_file("info: note line that is not a bar\n1e-12bad malformed number\n1e-12 (1)\n");
    load_bars(b.c_str(), "cfg");
    expect("load_bars ignores non-numeric info/malformed lines", (int)g_bars.size(), 1);
    double d[2] = {1, 2.000002};
    expect("relerr value", std::fabs(relerr(d, c, 2) - 1e-6) < 1e-12 ? 1 : 0, 1);

    printf("%s: %d failure(s)\n", g_failures ? "FAILED" : "PASSED", g_failures);
    return g_failures ? 1 : 0;
}
