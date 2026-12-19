"""The verdict cannot be switched off silently (audit 2026-12-19, finding 3).
Unit tests of the results parser and of the expectation logic (no compiler), then end-to-end runs of copies of the
kepler_symplectic example with a damaged bars file, a damaged harness or a loosened bar: none may end as PASS / exit 0.
Run: python3 -m unittest discover tests"""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lib"))
import cofactor_cli as cli  # noqa: E402

ROWFMT = "%-92s n=%6d max_rel=%.3e  at %s | %s\n"
SUMMARY = "cofactor t: %d PASS, %d FAIL, %d NOT RUN, 0 rows without bar (counted as FAIL), 0 info rows (not judged), 0 records excluded, reverse mode run\n"


def results(rows, extra=""):
    """a results file as cofactor_report() prints it; rows: (name, value, verdict text)"""
    t = "".join(ROWFMT % (n, 6, v, "state=1 dt=0.20", verdict) for n, v, verdict in rows if not verdict.startswith("NOT RUN"))
    t += "".join("%-92s n=%6d max_rel=%9s  at  | %s\n" % (n, 0, "-", verdict) for n, v, verdict in rows if verdict.startswith("NOT RUN"))
    np = sum(1 for r in rows if r[2].startswith("PASS"))
    nf = sum(1 for r in rows if r[2].startswith("FAIL")) + extra.count("| FAIL")
    nn = sum(1 for r in rows if r[2].startswith("NOT RUN"))
    return t + extra + SUMMARY % (np, nf, nn)


class FakeTarget:
    """the three lookups judge() needs"""
    name = "proj/chk"

    def __init__(self, **kv):
        self.kv = kv


class TestParseAndJudge(unittest.TestCase):
    def setUp(self):
        self._tval = cli.tval
        cli.tval = lambda T, cfg, key, default="": T.kv.get(key, default)

    def tearDown(self):
        cli.tval = self._tval

    def judge(self, rc, text, backend="enzyme", fwd_only=False, **kv):
        return cli.judge(FakeTarget(**kv), "cfg", cli.RunResult(rc, cli.parse_results(text), backend=backend, fwd_only=fwd_only))

    def test_parse_rows_with_bars_in_names(self):
        text = results([("(g5) Newtonian at u = 1: |phi + 1|", 1e-16, "PASS (bar 1e-12)"),
                        ("(b) symplectic", 1.8, "FAIL (bar 1e-14)"),
                        ("(3) reverse", 0, "NOT RUN (needs Enzyme reverse mode)")],
                       "cofactor: BAR WITHOUT ROW: (z) (the check did not run) | FAIL\n")
        P = cli.parse_results(text)
        self.assertEqual([(r.name, r.kind) for r in P.rows],
                         [("(g5) Newtonian at u = 1: |phi + 1|", "pass"), ("(b) symplectic", "fail"), ("(3) reverse", "notrun")])
        self.assertEqual(P.other_failures, ["BAR WITHOUT ROW: (z) (the check did not run)"])
        self.assertEqual(P.counts, (1, 2, 1))

    def test_expect_pass(self):
        ok, _ = self.judge(0, results([("(a) x", 0, "PASS (bar 1e-14)")]))
        self.assertTrue(ok)
        ok, why = self.judge(1, results([("(a) x", 1, "FAIL (bar 1e-14)")]))
        self.assertFalse(ok)
        self.assertIn("(a) x", why)

    def test_expect_fail_named_rows(self):
        both = results([("0 fin", 0, "PASS (bar 1e-14)"), ("(b) sympl", 1.8, "FAIL (bar 1e-14)"), ("(c) L", 0.2, "FAIL (bar 1e-14)")])
        ok, why = self.judge(1, both, expect="FAIL", expect_fail_rows="(b)\n(c)")
        self.assertTrue(ok, why)
        # an expected-fail config that fails on another row is not "as expected"
        ok, why = self.judge(1, both, expect="FAIL", expect_fail_rows="(b)")
        self.assertFalse(ok)
        self.assertIn("(c) L", why)
        # ... nor one where a named row passes
        ok, why = self.judge(1, both, expect="FAIL", expect_fail_rows="(b)\n(c)\n(d)")
        self.assertFalse(ok)
        self.assertIn("(d)", why)
        # ... nor one that passes altogether
        ok, why = self.judge(0, results([("(b) sympl", 0, "PASS (bar 1e-14)")]), expect="FAIL", expect_fail_rows="(b)")
        self.assertFalse(ok)

    def test_expect_fail_is_not_satisfied_by_other_kinds_of_failure(self):
        # a bar without its row, or a row without a bar, is a failure of the check itself, never the expected one
        nobar = results([("(b) sympl", 1.8, "FAIL (no bar: add a bar, or an 'info <row-name prefix>' line, to bars.txt)")])
        ok, why = self.judge(1, nobar, expect="FAIL", expect_fail_rows="(b)")
        self.assertFalse(ok, why)
        missing = results([("(b) sympl", 1.8, "FAIL (bar 1e-14)")], "cofactor: BAR WITHOUT ROW: (c) (the check did not run) | FAIL\n")
        ok, why = self.judge(1, missing, expect="FAIL", expect_fail_rows="(b)")
        self.assertFalse(ok)
        self.assertIn("BAR WITHOUT ROW", why)
        # setup and extraction errors never satisfy expect = FAIL
        for rc in (3, 4):
            ok, why = self.judge(rc, "", expect="FAIL", expect_fail_rows="(b)")
            self.assertFalse(ok)

    def test_expect_fail_without_named_rows_still_works_but_says_so(self):
        ok, why = self.judge(1, results([("(b) sympl", 1.8, "FAIL (bar 1e-14)")]), expect="FAIL")
        self.assertTrue(ok)
        self.assertIn("expect_fail_rows", why)
        # but a failure that is no row above its bar does not count
        ok, why = self.judge(1, results([("(a) x", 0, "PASS (bar 1e-14)")], "cofactor: BAR WITHOUT ROW: (c) (the check did not run) | FAIL\n"), expect="FAIL")
        self.assertFalse(ok)

    def test_expect_fail_rows_need_expect_fail(self):
        with self.assertRaises(cli.Fail):
            self.judge(0, results([("(a) x", 0, "PASS (bar 1e-14)")]), expect="PASS", expect_fail_rows="(a)")

    # ---- rows that need reverse mode: the expected outcome depends on the backend (audit finding 5)
    COOL = [("0 copied code", 0, "PASS (bar 0e+00)"), ("(1) hand dLambda/dT = AD", 1e-16, "PASS (bar 1e-12)"),
            ("(3) AD reverse = forward on Lambda(T)", 0, "NOT RUN (Dual backend is forward-only; needs Enzyme reverse mode)")]

    def test_reverse_rows_on_a_forward_only_backend_incomplete_is_expected(self):
        ok, why = self.judge(2, results(self.COOL), backend="dual", reverse_rows="(3) AD reverse = forward")
        self.assertTrue(ok, why)
        self.assertIn("forward-only", why)
        self.assertIn("(3) AD reverse = forward", why)
        # the Enzyme forward-only fallback build counts as forward-only too
        ok, why = self.judge(2, results(self.COOL), backend="enzyme", fwd_only=True, reverse_rows="(3)")
        self.assertTrue(ok, why)

    def test_without_reverse_rows_incomplete_stays_unexpected(self):
        ok, why = self.judge(2, results(self.COOL), backend="dual")
        self.assertFalse(ok)
        self.assertIn("(3) AD reverse = forward", why)

    def test_only_the_declared_rows_may_be_not_run(self):
        rows = self.COOL + [("(1) TODO: hand derivative = AD", 0, "NOT RUN (template placeholder: replace with real comparison)")]
        ok, why = self.judge(2, results(rows), backend="dual", reverse_rows="(3)")
        self.assertFalse(ok)
        self.assertIn("(1) TODO", why)

    def test_reverse_rows_do_not_excuse_an_incomplete_run_with_reverse_mode(self):
        ok, why = self.judge(2, results(self.COOL), backend="enzyme", reverse_rows="(3)")
        self.assertFalse(ok)
        full = self.COOL[:2] + [("(3) AD reverse = forward on Lambda(T)", 1e-16, "PASS (bar 1e-12)")]
        ok, why = self.judge(0, results(full), backend="enzyme", reverse_rows="(3)")
        self.assertTrue(ok, why)

    def test_reverse_rows_that_name_no_row_are_reported(self):
        for backend in ("dual", "enzyme"):
            full = self.COOL[:2] + [("(3) AD reverse = forward on Lambda(T)", 1e-16, "PASS (bar 1e-12)")]
            ok, why = self.judge(0, results(full), backend=backend, reverse_rows="(9) no such row")
            self.assertFalse(ok)
            self.assertIn("(9) no such row", why)

    def test_a_failure_is_never_excused_by_reverse_rows(self):
        rows = [("(1) hand dLambda/dT = AD", 4.8, "FAIL (bar 1e-12)"), self.COOL[2]]
        ok, why = self.judge(1, results(rows), backend="dual", reverse_rows="(3)")
        self.assertFalse(ok)
        self.assertIn("(1) hand dLambda/dT", why)

    def test_expected_failure_together_with_reverse_rows(self):
        rows = [("(1) hand dLambda/dT = AD", 4.8, "FAIL (bar 1e-12)"), self.COOL[2]]
        ok, why = self.judge(1, results(rows), backend="dual", expect="FAIL", expect_fail_rows="(1)", reverse_rows="(3)")
        self.assertTrue(ok, why)
        self.assertIn("forward-only", why)
        # an expected-fail row that is itself a reverse-mode row cannot fail on a forward-only backend: INCOMPLETE is expected
        ok, why = self.judge(2, results(self.COOL), backend="dual", expect="FAIL", expect_fail_rows="(3)", reverse_rows="(3)")
        self.assertTrue(ok, why)
        ok, why = self.judge(2, results(self.COOL), backend="enzyme", expect="FAIL", expect_fail_rows="(3)", reverse_rows="(3)")
        self.assertFalse(ok)

    def test_harness_exit_code_must_agree_with_its_report(self):
        # exit 0 without a report, or with failing rows in the report, is no PASS
        self.assertEqual(cli.checked_exit_code(0, cli.parse_results("hello\n")), 4)
        self.assertEqual(cli.checked_exit_code(0, cli.parse_results(results([("(a) x", 1, "FAIL (bar 1e-14)")]))), 4)
        self.assertEqual(cli.checked_exit_code(0, cli.parse_results(results([]))), 4)
        self.assertEqual(cli.checked_exit_code(0, cli.parse_results(results([("(a) x", 0, "PASS (bar 1e-14)")]))), 0)
        self.assertEqual(cli.checked_exit_code(2, cli.parse_results(results([("(a) x", 0, "PASS (bar 1e-14)")]))), 4)
        self.assertEqual(cli.checked_exit_code(2, cli.parse_results(results([("(a) x", 0, "NOT RUN (r)")]))), 2)
        self.assertEqual(cli.checked_exit_code(1, cli.parse_results(results([("(a) x", 1, "FAIL (bar 1e-14)")]))), 1)
        self.assertEqual(cli.checked_exit_code(139, cli.parse_results("")), 4)


class EndToEnd(unittest.TestCase):
    """copies of examples/kepler_symplectic; its planted_bug config must FAIL on rows (b) and (c)"""
    CHK = ".cofactor/checks/symplectic"

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.proj = Path(self.tmp.name) / "kep"
        shutil.copytree(ROOT / "examples" / "kepler_symplectic", self.proj)
        self.env = dict(os.environ, COFACTOR_WORK=str(Path(self.tmp.name) / "work"))

    def tearDown(self):
        self.tmp.cleanup()

    def cofactor(self, *args):
        r = subprocess.run([sys.executable, str(ROOT / "bin" / "cofactor")] + list(args), stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, universal_newlines=True, env=self.env, cwd=str(self.proj))
        return r.returncode, r.stdout

    def bars(self):
        return self.proj / self.CHK / "bars.txt"

    def edit(self, path, old, new):
        t = path.read_text()
        self.assertIn(old, t)
        path.write_text(t.replace(old, new))

    def test_untouched_copy_is_as_expected(self):
        rc, out = self.cofactor("run", "symplectic")
        self.assertEqual(rc, 0, out)
        self.assertIn("2/2 configs as expected", out)
        self.assertRegex(out, r"bars sha256=[0-9a-f]{16}")

    def test_empty_bars_file(self):
        self.bars().write_text("")
        for cfg in ("clean", "planted_bug"):
            rc, out = self.cofactor("harness", "symplectic", "-c", cfg)
            self.assertEqual(rc, 4, out)
            self.assertIn("BARS ERROR", out)
            self.assertNotIn(": PASS", out)
        rc, out = self.cofactor("run", "symplectic")
        self.assertEqual(rc, 4, out)
        self.assertIn("0/2 configs as expected", out)

    def test_missing_bars_file(self):
        self.bars().unlink()
        rc, out = self.cofactor("harness", "symplectic", "-c", "planted_bug")
        self.assertEqual(rc, 4, out)
        self.assertIn("bars.txt", out)

    def test_bar_line_that_does_not_parse(self):
        self.edit(self.bars(), "1e-14 (b)", "le-14 (b)")
        self.edit(self.bars(), "1e-14 (c)", "le-14 (c)")
        rc, out = self.cofactor("harness", "symplectic", "-c", "planted_bug")
        self.assertEqual(rc, 4, out)
        self.assertIn("BARS ERROR", out)
        self.assertIn("le-14 (b)", out)
        rc, out = self.cofactor("run", "symplectic")
        self.assertNotEqual(rc, 0, out)
        self.assertIn("0/2 configs as expected", out)

    def test_tag_that_matches_no_config(self):
        self.edit(self.bars(), "1e-14 (b)", "1e-14 @bugged (b)")
        self.edit(self.bars(), "1e-14 (c)", "1e-14 @bugged (c)")
        rc, out = self.cofactor("harness", "symplectic", "-c", "planted_bug")
        self.assertEqual(rc, 4, out)
        self.assertIn("@bugged matches none of this check's configs", out)

    def test_row_without_bar(self):
        self.bars().write_text("".join(l for l in self.bars().read_text().splitlines(True) if "(c)" not in l))
        rc, out = self.cofactor("harness", "symplectic", "-c", "clean")
        self.assertEqual(rc, 1, out)
        self.assertIn("FAIL (no bar", out)
        # and the planted bug is then not "as expected" either: row (c) fails for the wrong reason
        rc, out = self.cofactor("run", "symplectic")
        self.assertNotEqual(rc, 0, out)
        self.assertIn("0/2 configs as expected", out)

    def test_negative_error_value(self):
        h = self.proj / self.CHK / "harness.cc"
        self.edit(h, "relerr(&MtJM[0][0], &J[0][0], 36), where", "-relerr(&MtJM[0][0], &J[0][0], 36) - 1e-3, where")
        rc, out = self.cofactor("harness", "symplectic", "-c", "clean")
        self.assertEqual(rc, 1, out)
        self.assertIn("negative error value", out)

    def test_expected_failure_on_other_rows_is_reported(self):
        t = self.proj / self.CHK / "target.ini"
        self.edit(t, "    (c) angular momentum conserved\n", "")
        rc, out = self.cofactor("run", "symplectic")
        self.assertNotEqual(rc, 0, out)
        self.assertIn("1/2 configs as expected", out)
        self.assertRegex(out, r"planted_bug\s+FAIL\s+<-- UNEXPECTED.*\(c\) angular momentum")

    def test_loosened_bar_after_a_failure_is_visible(self):
        rc, out = self.cofactor("harness", "symplectic", "-c", "planted_bug")
        self.assertEqual(rc, 1, out)
        self.assertNotIn("BARS CHANGED", out)
        self.bars().write_text(self.bars().read_text().replace("1e-14", "10"))
        rc, out = self.cofactor("harness", "symplectic", "-c", "planted_bug")
        self.assertIn("BARS CHANGED", out)
        self.assertIn("previous verdict FAIL", out)
        self.assertIn("+ 10 (b)", out)
        # the summary of 'run' carries the same warning on the config's line
        self.bars().write_text(self.bars().read_text().replace("10 ", "20 "))
        rc, out = self.cofactor("run", "symplectic", "-c", "planted_bug")
        self.assertNotEqual(rc, 0, out)   # planted_bug no longer fails: not as expected
        self.assertRegex(out, r"planted_bug\s+PASS.*bars changed")


def fma_flags():
    """compiler flags that make FMA instructions available on this machine, or None if it has none (then a compiler
    cannot contract a * b + c whatever its flags and the behavioural test would be vacuous)"""
    import platform
    m = platform.machine().lower()
    if m in ("arm64", "aarch64"):
        return ""                                   # FMA is part of the base instruction set
    if m in ("x86_64", "amd64"):
        try:
            if sys.platform == "darwin":
                feats = subprocess.run(["sysctl", "-n", "machdep.cpu.features"], stdout=subprocess.PIPE, universal_newlines=True).stdout
            else:
                feats = Path("/proc/cpuinfo").read_text()
        except OSError:
            return None
        return "-mfma" if " fma" in " " + feats.lower().replace("\t", " ") else None
    return None


class NoContraction(unittest.TestCase):
    """audit finding 8: nothing tested that harnesses are compiled without FMA contraction. A harness that evaluates
    a * b + c on values where the fused and the unfused result differ, compiled through the real CLI with FMA
    instructions enabled: the result must be the unfused one."""

    HARNESS = r"""
#include <cmath>
#include <cstdlib>
#include <string>
#include "cofactor_checks.h"
__attribute__((noinline)) static double mul_add(double a, double b, double c) { return a * b + c; }
int main(int argc, char **argv)
{
    std::string cfg = (argc > 1) ? argv[1] : "default";
    if(!getenv("COFACTOR_BARS") || !load_bars(getenv("COFACTOR_BARS"), cfg)) {return 4;}
    int separated = 0;
    for(int i = 1; i < 2000; i++)
    {
        volatile double a = 1.0 + i * 1e-3 / 3.0, b = 1.0 - i * 1e-3 / 7.0;
        volatile double c = -(a * b);
        volatile double prod = a * b;            /* rounded product, whatever the flags */
        double unfused = prod + c, fused = std::fma(a, b, c);
        if(fused != unfused) {separated++;}
        rec("(1) a * b + c is two rounded operations (1 = contracted into an FMA)", mul_add(a, b, c) == unfused ? 0 : 1, std::to_string(i));
    }
    rec("(2) control: fused and unfused differ on these inputs (1 = they do not)", separated > 1000 ? 0 : 1, "");
    return cofactor_report("fma");
}
"""

    def test_harness_is_compiled_without_fma_contraction(self):
        flags = fma_flags()
        if flags is None:
            self.skipTest("this CPU has no FMA instructions (or it could not be determined)")
        with tempfile.TemporaryDirectory() as d:
            c = Path(d) / "proj" / ".cofactor" / "checks" / "fma"
            c.mkdir(parents=True)
            (c.parent.parent / "project.ini").write_text("[project]\nname = proj\n")
            (c / "target.ini").write_text(f"[target]\nharness_optimize = -O2\nharness_flags = {flags}\n[config:default]\n")
            (c / "spec.py").write_text("import sys, extract\ndef spec(X, src):\n    X.literal('none.h', '\\n')\n"
                                       "if __name__ == '__main__':\n    extract.run(spec, sys.argv)\n")
            (c / "bars.txt").write_text("0 (1)\n0 (2)\n")
            (c / "harness.cc").write_text(self.HARNESS)
            env = dict(os.environ, COFACTOR_WORK=str(Path(d) / "work"))
            r = subprocess.run([sys.executable, str(ROOT / "bin" / "cofactor"), "harness", "fma", "-c", "default"], stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, universal_newlines=True, env=env, cwd=str(c.parent.parent.parent))
            self.assertEqual(r.returncode, 0, r.stdout)
            self.assertIn("2 PASS, 0 FAIL", r.stdout)


if __name__ == "__main__":
    unittest.main()
