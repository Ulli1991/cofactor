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
    const char *tmp = getenv("TMPDIR"); /* one file per process, removed at exit */
    std::string p = std::string(tmp && *tmp ? tmp : "/tmp") + "/cofactor_test_bars_" + std::to_string((long)getpid()) + ".txt";
    FILE *f = fopen(p.c_str(), "w"); fputs(content, f); fclose(f); return p;
}
static void reset() {g_stat.clear(); g_bars.clear(); g_info.clear(); g_notrun.clear(); g_bars_state = 0; g_order = 0;}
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

    reset(); b = bars_file("0 (0)\n1e-12 @psi (2) psi row\n"); load_bars(b.c_str(), "mfm_ded");
    rec("(0) base row", 0, "x"); expect("tagged bar ignored for other configs", cofactor_report("t"), PASS_CODE);

    reset(); load_bars(b.c_str(), "mfm_psi");
    rec("(0) base row", 0, "x"); expect("tagged bar required for matching config", cofactor_report("t"), 1);

    /* Whole-token @tag matching: @bug must NOT match nobug; @k1 must NOT match k10; multi-token @mfv_psi matches mfv_psi_nf */
    reset(); b = bars_file("0 (0)\n1e-12 @bug (1) bug-only row\n1e-12 @k1 (2) k1-only row\n1e-12 @mfv_psi (3) mfv-psi row\n");
    load_bars(b.c_str(), "nobug"); rec("(0) base row", 0, "x");
    expect("@bug does not match nobug", cofactor_report("t"), PASS_CODE);

    reset(); load_bars(b.c_str(), "k10_3d"); rec("(0) base row", 0, "x");
    expect("@k1 does not match k10_3d", cofactor_report("t"), PASS_CODE);

    reset(); load_bars(b.c_str(), "mfv_ded_psi_nf"); rec("(0) base row", 0, "x");
    expect("@mfv_psi requires contiguous token sequence", cofactor_report("t"), PASS_CODE);

    reset(); load_bars(b.c_str(), "planted_bug"); rec("(0) base row", 0, "x");
    expect("@bug matches planted_bug", cofactor_report("t"), 1);

    reset(); load_bars(b.c_str(), "k1_3d"); rec("(0) base row", 0, "x");
    expect("@k1 matches k1_3d", cofactor_report("t"), 1);

    reset(); load_bars(b.c_str(), "mfv_psi_nf"); rec("(0) base row", 0, "x");
    expect("@mfv_psi matches mfv_psi_nf", cofactor_report("t"), 1);

    reset(); b = bars_file("1e-12 (1)\ninfo info:\n"); load_bars(b.c_str(), "cfg");
    rec("(1) check", 0, "x"); rec("info: declared in bars.txt", 1e3, "x"); exclude("reached an abort path", "y");
    expect("declared info rows and exclusions are not judged", cofactor_report("t"), PASS_CODE);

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


    /* ---- the verdict cannot be switched off silently (audit 2026-12-19, finding 3) ---- */
    reset(); b = bars_file(""); 
    expect("empty bars file: load_bars refuses", load_bars(b.c_str(), "cfg") ? 1 : 0, 0);
    rec("(1) check", 1e-6, "x"); expect("empty bars file: no verdict, setup error 4", cofactor_report("t"), 4);

    reset(); b = bars_file("# only a comment\n\n");
    expect("bars file with comments only: load_bars refuses", load_bars(b.c_str(), "cfg") ? 1 : 0, 0);
    rec("(1) check", 0, "x"); expect("bars file with comments only: setup error 4", cofactor_report("t"), 4);

    reset(); expect("missing bars file: load_bars refuses", load_bars("/nonexistent/dir/bars.txt", "cfg") ? 1 : 0, 0);
    rec("(1) check", 0, "x"); expect("missing bars file: setup error 4", cofactor_report("t"), 4);

    reset(); rec("(1) check", 0, "x");
    expect("report without load_bars: setup error 4", cofactor_report("t"), 4);

    reset(); b = bars_file("1e-12 (1)\nle-14 (2) typo: letter l for digit 1\n");
    expect("unparsable bar line 'le-14': load_bars refuses", load_bars(b.c_str(), "cfg") ? 1 : 0, 0);
    rec("(1) check", 0, "x"); rec("(2) typo: letter l for digit 1", 5.0, "x");
    expect("unparsable bar line: setup error 4, never PASS", cofactor_report("t"), 4);

    reset(); b = bars_file("1e-12 (1)\n1e-12bad (2) glued number\n");
    expect("bar line with a glued number: load_bars refuses", load_bars(b.c_str(), "cfg") ? 1 : 0, 0);
    reset(); b = bars_file("1e-12 (1)\ninf (2) non-finite threshold\n");
    expect("non-finite threshold: load_bars refuses", load_bars(b.c_str(), "cfg") ? 1 : 0, 0);
    reset(); b = bars_file("1e-12 (1)\n-1e-12 (2) negative threshold\n");
    expect("negative threshold: load_bars refuses", load_bars(b.c_str(), "cfg") ? 1 : 0, 0);
    reset(); b = bars_file("1e-12 (1)\n1e-12\n");
    expect("bar without a row-name prefix: load_bars refuses", load_bars(b.c_str(), "cfg") ? 1 : 0, 0);
    reset(); b = bars_file("1e-12 (1) row\n1e-3 (1) row\n");
    expect("two bars for the same prefix: load_bars refuses", load_bars(b.c_str(), "cfg") ? 1 : 0, 0);
    reset(); b = bars_file("1e-12 (1) row\n1e-3 @bug (1) row\n");
    expect("tagged and untagged bar for the same prefix, both active: load_bars refuses", load_bars(b.c_str(), "planted_bug") ? 1 : 0, 0);
    reset(); expect("... and accepted for a config the tag does not match", load_bars(b.c_str(), "clean") ? 1 : 0, 1);

    setenv("COFACTOR_CONFIGS", "clean:planted_bug", 1);
    reset(); b = bars_file("1e-12 (1)\n1e-12 @bugged (2) tag typo\n");
    expect("@tag matching none of the check's configs: load_bars refuses", load_bars(b.c_str(), "planted_bug") ? 1 : 0, 0);
    rec("(1) check", 0, "x"); rec("(2) tag typo", 5.0, "x");
    expect("@tag matching no config: setup error 4, never PASS", cofactor_report("t"), 4);
    reset(); b = bars_file("1e-12 (1)\n1e-12 @bug (2) bug row\n");
    expect("@tag matching another config of the check is fine", load_bars(b.c_str(), "clean") ? 1 : 0, 1);
    unsetenv("COFACTOR_CONFIGS");

    reset(); b = bars_file("1e-12 (1)\n"); load_bars(b.c_str(), "cfg");
    rec("(1) check", 0, "x"); rec("(2) row nobody wrote a bar for", 5.0, "x");
    expect("a row without a bar fails", cofactor_report("t"), 1);

    reset(); b = bars_file("1e-12 (1)\ninfo (2) row\ninfo @other (3) row\n"); load_bars(b.c_str(), "cfg");
    rec("(1) check", 0, "x"); rec("(2) row declared informational", 5.0, "x");
    expect("a row declared 'info' in bars.txt is reported, not judged", cofactor_report("t"), PASS_CODE);
    reset(); load_bars(b.c_str(), "cfg");
    rec("(1) check", 0, "x"); rec("(3) row: info only for another config", 5.0, "x");
    expect("an 'info @tag' line does not cover other configs", cofactor_report("t"), 1);

    reset(); b = bars_file("1e-12 (1)\n"); load_bars(b.c_str(), "cfg");
    rec("(1) check", -3.0, "x");
    expect("a negative error value (forgotten fabs) fails", cofactor_report("t"), 1);
    reset(); load_bars(b.c_str(), "cfg");
    rec("(1) check", 0.0, "x"); rec("(1) check", -1e-30, "y"); rec("(1) check", 0.0, "z");
    expect("a negative error value is not erased by other records", cofactor_report("t"), 1);

    reset(); b = bars_file("1e-12 @psi (2) psi row\n"); load_bars(b.c_str(), "mfm_ded");
    expect("no row judged at all (no active bar, no row): never PASS", cofactor_report("t"), 1);
    reset(); b = bars_file("info (1)\n"); load_bars(b.c_str(), "cfg");
    expect("bars file with info lines only: load_bars refuses, setup error 4", cofactor_report("t"), 4);

    double a[2] = {1, NAN}, c[2] = {1, 2};
    expect("relerr propagates NaN", std::isnan(relerr(a, c, 2)) ? 1 : 0, 1);
    double inf_a[2] = {100.0, INFINITY}, inf_b[2] = {1.0, INFINITY}, scale_s[2] = {1.0, 1.0};
    expect("relerr rejects Inf instead of returning 0", std::isnan(relerr(inf_a, inf_b, 2)) ? 1 : 0, 1);
    expect("relerr_s rejects Inf instead of returning 0", std::isnan(relerr_s(inf_a, inf_b, scale_s, 2)) ? 1 : 0, 1);
    reset(); b = bars_file("info: a prose line that is not a comment\n1e-12 (1)\n");
    expect("a prose line outside a '#' comment is an error, not skipped", load_bars(b.c_str(), "cfg") ? 1 : 0, 0);
    reset(); b = bars_file("# info: a note\n\n   \t\n  1e-12\t(1)  \r\n");
    expect("comments, blank lines, leading/trailing blanks and CRLF are fine", load_bars(b.c_str(), "cfg") ? 1 : 0, 1);
    expect("... and the bar is loaded with its prefix trimmed", (g_bars.size() == 1 && g_bars[0].first == "(1)") ? 1 : 0, 1);
    /* rows are reported in the order they were first recorded (row 0 first), not sorted by name */
    reset(); b = bars_file("1 0 first\n1 (a) second\n"); load_bars(b.c_str(), "cfg");
    rec("0 first", 0, "x"); rec("(a) second", 0, "x"); rec("0 first", 0, "y");
    expect("row order is recording order", (g_stat["0 first"].order < g_stat["(a) second"].order) ? 1 : 0, 1);
    cofactor_report("t");
    double d[2] = {1, 2.000002};
    expect("relerr value", std::fabs(relerr(d, c, 2) - 1e-6) < 1e-12 ? 1 : 0, 1);

    remove(b.c_str());
    printf("%s: %d failure(s)\n", g_failures ? "FAILED" : "PASSED", g_failures);
    return g_failures ? 1 : 0;
}
