"""Tests of lib/extract.py: every failure rule, the manifest, variants. Run: python3 -m unittest discover tests"""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import extract  # noqa: E402

SRC = """\
#include <math.h>
/* start of constants */
static const double A = 2.0;
static const double B = 3.0;
/* end of constants */

double f(double x)
{
    const char *s = "a } brace in a string";
    /* a } brace in a comment */
    if(x > 0) {return A * x;}
    return B * x;
}

static inline int g(int n) {
    return n + 1;
}

#ifdef FEATURE
double h(double x)
{
    return x;
}
#endif
"""


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "src").mkdir()
        (self.root / "src" / "code.c").write_text(SRC)
        self.X = extract.Extractor(self.root / "src", self.root / "gen", self.root / "man")

    def tearDown(self):
        self.tmp.cleanup()

    def out(self, name):
        return (self.root / "gen" / name).read_text()


class TestBlock(Base):
    def test_block_ok(self):
        self.X.block("c.h", "code.c", "/* start of constants */", "/* end of constants */")
        t = self.out("c.h")
        self.assertIn("A = 2.0", t)
        self.assertNotIn("end of constants", t)

    def test_include_stop(self):
        self.X.block("c.h", "code.c", "/* start of constants */", "/* end of constants */", include_stop=True)
        self.assertIn("end of constants", self.out("c.h"))

    def test_missing_start_marker(self):
        with self.assertRaises(extract.ExtractError):
            self.X.block("c.h", "code.c", "no such marker", "/* end")

    def test_duplicate_start_marker(self):
        with self.assertRaises(extract.ExtractError):
            self.X.block("c.h", "code.c", "static const double", "/* end")

    def test_missing_stop_marker(self):
        with self.assertRaises(extract.ExtractError):
            self.X.block("c.h", "code.c", "/* start of constants */", "never appears")

    def test_missing_file(self):
        with self.assertRaises(extract.ExtractError):
            self.X.block("c.h", "nope.c", "a", "b")

    def test_start_after(self):
        self.X.block("r.h", "code.c", "    return n", "}", start_after="static inline int g(")
        self.assertIn("n + 1", self.out("r.h"))

    def test_start_after_still_needs_a_unique_marker(self):
        # "    return" occurs in g and in h after the start_after marker: ambiguous, so it must refuse
        with self.assertRaises(extract.ExtractError):
            self.X.block("r.h", "code.c", "    return", "}", start_after="static inline int g(")

    def test_preprocessor_repair_declared(self):
        self.X.block("h.h", "code.c", "#ifdef FEATURE", "    return x;", expect_closed=1)
        self.assertTrue(self.out("h.h").rstrip().endswith("#endif"))

    def test_preprocessor_repair_undeclared(self):
        with self.assertRaises(extract.ExtractError):
            self.X.block("h.h", "code.c", "#ifdef FEATURE", "    return x;")

    def test_cut_last_and_wrap(self):
        self.X.block("c.h", "code.c", "/* start of constants */", "/* end of constants */", cut_last="static const double B",
                     prefix="// pre\n", suffix="// post\n")
        t = self.out("c.h")
        self.assertTrue(t.startswith("// pre\n") and t.endswith("// post\n"))
        self.assertNotIn("B = 3.0", t)


class TestFunctions(Base):
    def test_function_braces_in_strings_and_comments(self):
        self.X.functions("f.h", [("code.c", r"^double f\(", "double f(double x)")])
        t = self.out("f.h")
        self.assertIn("return B * x;", t)
        self.assertTrue(t.rstrip().endswith("}"))
        self.assertNotIn("static inline int g", t)

    def test_function_brace_on_signature_line(self):
        self.X.functions("g.h", [("code.c", r"^static inline int g\(", "static int g2(int {arg})")])
        t = self.out("g.h")
        self.assertIn("static int g2(int n) {", t)
        self.assertIn("return n + 1;", t)

    def test_function_not_found(self):
        with self.assertRaises(extract.ExtractError):
            self.X.functions("x.h", [("code.c", r"^double nothere\(", "double nothere(void)")])

    def test_literal_lines(self):
        self.X.functions("m.h", ["#ifdef X", ("code.c", r"^double f\(", "double f(double x)"), "#endif"])
        t = self.out("m.h")
        self.assertTrue(t.startswith("#ifdef X") and "#endif" in t)

    def test_multiline_comments_digit_separators_and_multiline_sig(self):
        tricky = (
            "template <typename Spec>\n"
            "KOKKOS_INLINE_FUNCTION double pair_eval(\n"
            "    int idx)\n"
            "{\n"
            "    /* multi-line comment opening brace {\n"
            "       and unbalanced { 'quote' on next line */\n"
            "    long n = 1'000'000;\n"
            '    const char *raw = R"delim({ not a brace } " )delim";\n'
            "    return (double)(n + idx + (raw != nullptr));\n"
            "}\n"
            "int trailing(void) { return 0; }\n"
        )
        (self.root / "src" / "tricky.cc").write_text(tricky)
        self.X.functions("tricky.h", [("tricky.cc", r"^KOKKOS_INLINE_FUNCTION double pair_eval\(", "static double H_pair_eval(int {arg})")])
        t = self.out("tricky.h")
        self.assertIn("static double H_pair_eval(int idx)", t)
        self.assertIn("1'000'000", t)
        self.assertNotIn("int trailing", t)

    def test_indented_preprocessor_and_stray_else(self):
        pp = (
            "/* start */\n"
            "#  ifdef FEATURE_A\n"
            "int x = 1;\n"
            "/* mid */\n"
            "#else\n"
            "int x = 2;\n"
            "#  endif\n"
            "/* stop */\n"
        )
        (self.root / "src" / "pp.c").write_text(pp)
        self.X.block("pp_ok.h", "pp.c", "/* start */", "/* mid */", expect_closed=1)
        self.assertTrue(self.out("pp_ok.h").rstrip().endswith("#endif"))
        with self.assertRaises(extract.ExtractError):
            self.X.block("pp_bad_else.h", "pp.c", "/* mid */", "/* stop */", expect_dropped=1)


AMBIG = """\
#ifdef USE_NEW_FORCE
double force(double a, double b)
{
    return a - b;   /* NEW */
}
#else
double force(double a, double b)
{
    return a + b;   /* OLD */
}
#endif
#if 0
double dead(double x) { return 42 * x; }
#else
double alive(double x) { return 43 * x; }
#endif
#if 1
double alive1(double x) { return 44 * x; }
#else
double dead1(double x) { return 45 * x; }
#endif
/* double commented(double x) { return 1; }
double commented2(double x) { return 2; }
*/
#define DEFINE_K(name, expr) double name(double u) { return expr; }
DEFINE_K(kern, 1 - u)
template <typename T>
T tfun(T x) { return x * x; }
namespace N {
double g(double x)
{
#ifdef A
    if(x > 0) {
#else
    if(x >= 0) {
#endif
        x = 2 * x;
    }
    return x;
}
double h(double x) { return 3 * x; }
}
double multi(double x) { return x; } double second_on_line(double x) { return -x; }
double kr(x) double x; { return x; }
double unbalanced(double x)
{
#ifdef B
    if(x > 0) {
#endif
        x = 2 * x;
#ifdef B
    }
#endif
    return x;
}
double after_unbalanced(double x) { return 5 * x; }
double closes_in_arm(double x)
{
#ifdef C
    return x; }
#else
    return -x; }
#endif
__attribute__((always_inline)) static inline double attr(double x) noexcept(true)
{
    return 6 * x;
}
MY_DECL(hot) double two_groups(double x) { return 7 * x; }
"""


class TestFunctionAmbiguity(Base):
    """audit 2026-12-19, finding 4: function() must not copy a wrong block and report success"""

    def setUp(self):
        super().setUp()
        (self.root / "src" / "a.c").write_text(AMBIG)

    def fn(self, *item):
        self.X.functions("o.h", [("a.c",) + item])
        return self.out("o.h")

    def test_two_definitions_under_ifdef_else_need_nth(self):
        with self.assertRaises(extract.ExtractError) as c:
            self.fn(r"^double force\(", "double force(double a, double b)")
        msg = str(c.exception)
        self.assertIn("2 matches", msg)
        self.assertIn("USE_NEW_FORCE", msg)   # the message names the preprocessor arms
        self.assertIn("nth", msg)             # and how to choose
        self.assertIn("NEW", self.fn(r"^double force\(", "double force(double a, double b)", 0))
        old = self.fn(r"^double force\(", "double force(double a, double b)", 1)
        self.assertIn("OLD", old)
        self.assertNotIn("NEW", old)
        with self.assertRaises(extract.ExtractError):
            self.fn(r"^double force\(", "double force(double a, double b)", 2)

    def test_regex_without_a_name_matching_many_lines(self):
        with self.assertRaises(extract.ExtractError) as c:
            self.fn(r".*double", "double whatever(double a, double b)")
        self.assertIn("matches", str(c.exception))

    def test_function_in_if_0_is_refused(self):
        for rx, sig in ((r"^double dead\(", "double dead(double x)"), (r"^double dead1\(", "double dead1(double x)")):
            with self.assertRaises(extract.ExtractError) as c:
                self.fn(rx, sig)
            self.assertIn("never compiled", str(c.exception))
            self.assertIn("allow_inactive", str(c.exception))
        self.assertIn("42 * x", self.fn(r"^double dead\(", "double dead(double x)", {"allow_inactive": True}))
        # the live arms next to them are fine
        self.assertIn("43 * x", self.fn(r"^double alive\(", "double alive(double x)"))
        self.assertIn("44 * x", self.fn(r"^double alive1\(", "double alive1(double x)"))

    def test_match_inside_a_block_comment_is_not_code(self):
        with self.assertRaises(extract.ExtractError) as c:
            self.fn(r"^double commented2\(", "double commented2(double x)")
        self.assertIn("comment", str(c.exception))

    def test_macro_invocation_does_not_get_the_next_functions_body(self):
        with self.assertRaises(extract.ExtractError) as c:
            self.fn(r"^DEFINE_K\(kern", "double kern(double u)")
        msg = str(c.exception)
        self.assertIn("parenthesis groups", msg)
        self.assertIn("block()", msg)
        # an attribute or noexcept(...) group is part of one signature
        self.assertIn("6 * x", self.fn(r"^__attribute__\(\(always_inline\)\) static inline double attr\(", "static double attr(double x)"))
        # a macro with arguments in front of a real signature must be declared
        with self.assertRaises(extract.ExtractError):
            self.fn(r"^MY_DECL\(hot\) double two_groups\(", "double two_groups(double x)")
        self.assertIn("7 * x", self.fn(r"^MY_DECL\(hot\) double two_groups\(", "double two_groups(double x)", {"paren_groups": 2}))

    def test_brace_in_each_arm_of_an_ifdef_does_not_swallow_the_next_function(self):
        t = self.fn(r"^double g\(", "double g(double x)")
        self.assertIn("if(x >= 0) {", t)
        self.assertTrue(t.rstrip().endswith("return x;\n}"))
        self.assertNotIn("3 * x", t)          # the following function h
        self.assertEqual(extract.brace_depth_change(t.split("\n")), 1)  # one more '{' than '}' as text: one per arm

    def test_arms_with_different_brace_balance_are_refused(self):
        with self.assertRaises(extract.ExtractError) as c:
            self.fn(r"^double unbalanced\(", "double unbalanced(double x)")
        self.assertIn("brace depth", str(c.exception))
        self.assertIn("block()", str(c.exception))
        with self.assertRaises(extract.ExtractError) as c:
            self.fn(r"^double closes_in_arm\(", "double closes_in_arm(double x)")
        self.assertIn("#if", str(c.exception))

    def test_second_function_on_the_closing_line_is_not_copied(self):
        t = self.fn(r"^double multi\(", "double multi(double x)")
        self.assertEqual(t, "double multi(double x) { return x; }\n")

    def test_declaration_list_before_the_body_is_refused(self):
        with self.assertRaises(extract.ExtractError) as c:
            self.fn(r"^double kr\(", "double kr(double x)")
        self.assertIn("';'", str(c.exception))

    def test_output_of_plain_functions_is_byte_stable(self):
        # manifests of existing checks hash this text: the stricter parser must not change it
        self.assertEqual(self.fn(r"^double h\(", "double h(double x)"), "double h(double x) { return 3 * x; }\n")
        self.X.functions("f.h", [("code.c", r"^double f\(", "double f(double x)")])
        self.assertEqual(self.out("f.h"), 'double f(double x)\n{\n    const char *s = "a } brace in a string";\n'
                         "    /* a } brace in a comment */\n    if(x > 0) {return A * x;}\n    return B * x;\n}\n")


class TestVariantAndManifest(Base):
    def test_variant_ok(self):
        self.X.functions("f.h", [("code.c", r"^double f\(", "double f(double x)")])
        self.X.variant("f.h", "f_fixed.h", [("return B * x;", "return 4.0 * x;")])
        self.assertIn("return 4.0 * x;", self.out("f_fixed.h"))
        self.assertIn("return B * x;", self.out("f.h"))

    def test_variant_old_text_must_occur_once(self):
        self.X.functions("f.h", [("code.c", r"^double f\(", "double f(double x)")])
        with self.assertRaises(extract.ExtractError):
            self.X.variant("f.h", "v.h", [("x", "y")])
        with self.assertRaises(extract.ExtractError):
            self.X.variant("f.h", "v.h", [("not in the block", "y")])

    def test_manifest_created_unchanged_changed_accept(self):
        def run(accept=False, target=self.root / "man"):
            X = extract.Extractor(self.root / "src", self.root / "gen", target)
            X.block("c.h", "code.c", "/* start of constants */", "/* end of constants */")
            return X.finish(accept=accept)
        self.assertEqual(run(), 0)  # created
        self.assertEqual(run(), 0)  # unchanged
        p = self.root / "src" / "code.c"
        p.write_text(p.read_text().replace("A = 2.0", "A = 2.5"))
        self.assertEqual(run(), 3)  # target changed
        self.assertEqual(run(accept=True), 0)
        self.assertEqual(run(), 0)  # new manifest holds
        # Explicit manifest.txt file path (used inside .cofactor/checks/<name>/) works identically
        explicit_man = self.root / "check_dir" / "manifest.txt"
        self.assertEqual(run(target=explicit_man), 0)
        self.assertTrue(explicit_man.is_file())
        p.write_text(p.read_text().replace("A = 2.5", "A = 3.0"))
        self.assertEqual(run(target=explicit_man), 3)
        self.assertEqual(run(accept=True, target=explicit_man), 0)


if __name__ == "__main__":
    unittest.main()
