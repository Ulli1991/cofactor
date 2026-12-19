"""Tests of lib/cofactor_cli.py pieces that need no compiler: placeholders, value inheritance, project discovery,
the batch guard. Run: python3 -m unittest discover tests"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import cofactor_cli as cli  # noqa: E402


class TestSubst(unittest.TestCase):
    def test_known_unknown_and_shell(self):
        ctx = {"a": "x", "b": "{a}/y", "words": "P Q=(1/3)"}
        self.assertEqual(cli.subst("{b}", ctx), "x/y")
        self.assertEqual(cli.subst("${HOME} {a}", ctx), "${HOME} x")
        self.assertEqual(cli.subst("{words:q}", ctx), "P 'Q=(1/3)'")
        with self.assertRaises(cli.Fail):
            cli.subst("{nope}", ctx)


class TestJobBanner(unittest.TestCase):
    def test_quotes_in_commit_message(self):
        import subprocess
        line = cli.job_banner("abc123 fix the build's flags; a \"quoted\" (x) $HOME", True, "/tmp/frozen dir")
        out = subprocess.run(["bash", "-c", line], stdout=subprocess.PIPE, universal_newlines=True)
        self.assertEqual(out.returncode, 0)
        self.assertEqual(out.stdout.strip(), "cofactor abc123 fix the build's flags; a \"quoted\" (x) $HOME + uncommitted changes (frozen copy /tmp/frozen dir)")


class TestConfigDefines(unittest.TestCase):
    def test_config_sh_lines(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "Config.sh"
            p.write_text("MAGNETIC\n# comment line\nEOS_GAMMA=(5.0/3.0)   % trailing comment\nGALSF_SFR_CRITERION = (64) # spaced eq\n\nKERNEL_FUNCTION=9 # x\n  HYDRO_MESHLESS_FINITE_MASS\n")
            self.assertEqual(cli.config_defines(p), ["MAGNETIC", "EOS_GAMMA=(5.0/3.0)", "GALSF_SFR_CRITERION=(64)", "KERNEL_FUNCTION=9", "HYDRO_MESHLESS_FINITE_MASS"])
            with self.assertRaises(cli.Fail):
                cli.config_defines(Path(d) / "missing.sh")

    def test_enzyme_failure_classifier(self):
        self.assertTrue(cli.is_enzyme_compile_error("Assertion failed in GradientUtils::unwrapM"))
        self.assertTrue(cli.is_enzyme_compile_error("Enzyme: attempting to differentiate function without definition"))
        self.assertFalse(cli.is_enzyme_compile_error("harness.cc:42:5: error: use of undeclared identifier 'foo'"))


class Project(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        r = Path(self.tmp.name)
        self.proj = r / "proj"
        c = self.proj / ".cofactor" / "checks" / "chk"
        c.mkdir(parents=True)
        (self.proj / ".cofactor" / "project.ini").write_text("[project]\nname = proj\n[defaults]\nstd = c++17\nharness_args = {cfg}\n[vars]\nv = project\n")
        (c / "target.ini").write_text("[target]\ndescription = d\n[vars]\nw = check\n[config:a]\ndefines = X=1\n[config:b]\nstd = c++20\nexpect = FAIL\n")
        (self.proj / "sub").mkdir()
        self.site = r / "site.ini"
        self.site.write_text("[toolchain]\nenzyme_plugin = /none\n[vars]\nv = site\n[batch]\nrequire_batch = yes\njob_env = COFACTOR_TEST_JOB\n[paths]\nwork = %s\n" % (r / "work"))
        self.old = (cli.START, os.environ.get("COFACTOR_SITE"), os.environ.pop("COFACTOR_TEST_JOB", None))
        os.environ["COFACTOR_SITE"] = str(self.site)
        cli.START = self.proj / "sub"

    def tearDown(self):
        cli.START = self.old[0]
        if self.old[1] is None:
            os.environ.pop("COFACTOR_SITE", None)
        else:
            os.environ["COFACTOR_SITE"] = self.old[1]
        self.tmp.cleanup()

    def test_project_found_from_subdirectory(self):
        self.assertEqual(cli.find_project(cli.START), self.proj.resolve())

    def test_target_and_inheritance(self):
        T = cli.load_target("chk")
        self.assertEqual(T.name, "proj/chk")
        self.assertEqual(cli.configs(T), ["a", "b"])
        self.assertEqual(cli.tval(T, "a", "std"), "c++17")   # project default
        self.assertEqual(cli.tval(T, "b", "std"), "c++20")   # config wins
        self.assertEqual(cli.tval(T, "b", "expect", "PASS"), "FAIL")
        S = cli.load_site()
        ctx = cli.context(S, T, "a", self.proj)
        self.assertEqual(ctx["v"], "site")                    # site vars override project vars
        self.assertEqual(ctx["w"], "check")
        self.assertEqual(ctx["defines"], "X=1")               # config keys are placeholders
        self.assertEqual(Path(ctx["project"]), self.proj.resolve())

    def test_default_src_is_project_root(self):
        T = cli.load_target("chk")
        self.assertEqual(cli.resolve_src(T, "a", None, True), self.proj.resolve())

    def test_batch_guard(self):
        S = cli.load_site()
        with self.assertRaises(cli.Fail):
            cli.require_batch(S, "build")
        os.environ["COFACTOR_TEST_JOB"] = "1"
        try:
            cli.require_batch(S, "build")
        finally:
            os.environ.pop("COFACTOR_TEST_JOB")

    def test_workdir_tagged_by_source(self):
        S = cli.load_site()
        T = cli.load_target("chk")
        a = cli.workdir(S, T, "a", self.proj / "x")
        b = cli.workdir(S, T, "a", self.proj / "y")
        self.assertNotEqual(a, b)

    def test_cofactor_work_overrides_the_site_work_directory(self):
        # a private work directory per run must be possible with any site file (the default /tmp/cofactor-work is shared)
        T = cli.load_target("chk")
        os.environ["COFACTOR_WORK"] = str(Path(self.tmp.name) / "private_work")
        try:
            S = cli.load_site()
            self.assertIn(Path(self.tmp.name).resolve() / "private_work", [p.resolve() for p in cli.workdir(S, T, "a", self.proj).parents])
        finally:
            os.environ.pop("COFACTOR_WORK")
        S = cli.load_site()
        self.assertIn((Path(self.tmp.name) / "work").resolve(), [p.resolve() for p in cli.workdir(S, T, "a", self.proj).parents])

    def test_ambiguous_function_is_an_extraction_error_exit_3(self):
        import contextlib
        import io
        c = self.proj / ".cofactor" / "checks" / "chk"
        (self.proj / "code.c").write_text("#ifdef NEW\ndouble f(double x) { return 2 * x; }\n#else\ndouble f(double x) { return x; }\n#endif\n")
        (c / "spec.py").write_text(
            "import sys, extract\n"
            "def spec(X, src):\n"
            "    X.functions('ext.h', [('code.c', r'^double f\\(', 'double f(double x)')])\n"
            "if __name__ == '__main__':\n"
            "    extract.run(spec, sys.argv)\n"
        )
        S = cli.load_site()
        T = cli.load_target("chk")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), self.assertRaises(cli.Fail) as ctx:
            cli.do_extract(S, T, "a", cli.resolve_src(T, "a", None, True))
        self.assertEqual(ctx.exception.code, 3)
        self.assertIn("EXTRACTION ERROR", buf.getvalue())
        self.assertIn("2 matches, need exactly 1", buf.getvalue())
        self.assertFalse((c / "manifest.txt").exists())   # nothing was accepted

    def test_no_fma_contraction_flag_is_last_on_the_compile_line(self):
        # audit finding 8: removing -ffp-contract=off from the compile line survived the whole test suite
        c = self.proj / ".cofactor" / "checks" / "chk"
        (c / "target.ini").write_text("[target]\nharness_optimize = -O3 -ffast-math\nharness_flags = -ffp-contract=fast -march=native\n[config:a]\n")
        S = cli.load_site()
        T = cli.load_target("chk")
        W = cli.workdir(S, T, "a", self.proj)
        cmd = cli.harness_compile_command(S, T, "a", W, cli.context(S, T, "a", self.proj), "dual")
        words = cmd.split()
        contract = [w for w in words if w.startswith("-ffp-contract") or w == "-ffast-math"]
        self.assertEqual(contract[-1], "-ffp-contract=off", cmd)       # the last setting wins in clang and gcc
        self.assertEqual(words.count("-ffp-contract=off"), 1, cmd)      # one flag, so that losing it cannot go unnoticed
        self.assertLess(words.index("-march=native"), len(words) - 1 - words[::-1].index("-ffp-contract=off"))
        self.assertIn("-DCOFACTOR_DUAL_AD", words)

    def test_ad_backend_auto_enzyme_dual(self):
        with tempfile.TemporaryDirectory() as d:
            fake_plugin = Path(d) / "ClangEnzyme.so"
            fake_plugin.write_text("stub")
            s_auto_missing = cli.ini("/dev/null")
            s_auto_missing.read_dict({"toolchain": {"clang": "g++", "ad_backend": "auto", "enzyme_plugin": "/no/such/plugin.so"}})
            self.assertEqual(cli.resolve_ad_backend(s_auto_missing)[0], "dual")

            s_auto_present = cli.ini("/dev/null")
            s_auto_present.read_dict({"toolchain": {"clang": "/bin/echo", "ad_backend": "auto", "enzyme_plugin": str(fake_plugin)}})
            self.assertEqual(cli.resolve_ad_backend(s_auto_present)[0], "enzyme")

            s_force_dual = cli.ini("/dev/null")
            s_force_dual.read_dict({"toolchain": {"clang": "/bin/echo", "ad_backend": "dual", "enzyme_plugin": str(fake_plugin)}})
            self.assertEqual(cli.resolve_ad_backend(s_force_dual)[0], "dual")

            s_force_enz_bad = cli.ini("/dev/null")
            s_force_enz_bad.read_dict({"toolchain": {"clang": "/bin/echo", "ad_backend": "enzyme", "enzyme_plugin": "/no/such/plugin.so"}})
            with self.assertRaises(cli.Fail):
                cli.resolve_ad_backend(s_force_enz_bad)

    def test_manifest_lives_in_cofactor_dir_and_survives_workdir_wipe(self):
        import shutil
        c = self.proj / ".cofactor" / "checks" / "chk"
        (self.proj / "code.c").write_text("/* start */\nint k = 1;\n/* stop */\n")
        (c / "spec.py").write_text(
            "import sys, extract\n"
            "def spec(X, src):\n"
            "    X.block('ext.h', 'code.c', '/* start */', '/* stop */')\n"
            "if __name__ == '__main__':\n"
            "    extract.run(spec, sys.argv)\n"
        )
        S = cli.load_site()
        T = cli.load_target("chk")
        src = cli.resolve_src(T, "a", None, True)
        cli.do_extract(S, T, "a", src)
        man_path = cli.manifest_path(S, T, "a", src)
        self.assertTrue(man_path.is_file())
        self.assertIn(self.proj.resolve() / ".cofactor", man_path.parents)
        # Wiping the transient work directory (e.g. /tmp/cofactor-work reboot) must NOT erase the manifest gate!
        shutil.rmtree(Path(S.get("paths", "work")), ignore_errors=True)
        (self.proj / "code.c").write_text("/* start */\nint k = 2;\n/* stop */\n")
        with self.assertRaises(cli.Fail) as ctx:
            cli.do_extract(S, T, "a", src)
        self.assertEqual(ctx.exception.code, 3)
        cli.do_extract(S, T, "a", src, accept=True)
        cli.do_extract(S, T, "a", src)
        # External -s SRC trees or extract_from=build configs do not share the in-tree manifest file
        ext_src = Path(self.tmp.name) / "external_src"
        ext_src.mkdir()
        self.assertNotEqual(cli.manifest_path(S, T, "a", ext_src), man_path)
        (c / "target.ini").write_text((c / "target.ini").read_text() + "\n[config:bld]\nextract_from = build\n")
        T2 = cli.load_target("chk")
        self.assertNotEqual(cli.manifest_path(S, T2, "bld", src), man_path)


if __name__ == "__main__":
    unittest.main()
