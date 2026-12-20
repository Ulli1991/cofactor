"""The first ten minutes, as a newcomer meets them (audit 2026-12-19, finding 6): the commands of the README and of
docs/USAGE.md are run verbatim, in a clean HOME with its own XDG_CONFIG_HOME, on whatever backend this machine has.
Nothing here touches the real ~/.config or the shared default work directory."""
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "lib"))
import cofactor_cli as cli  # noqa: E402


def code_blocks(md_text):
    """[(language, text)] of the fenced blocks of a markdown text"""
    return [(m.group(1), m.group(2)) for m in re.finditer(r"^```(\w*)\n(.*?)^```", md_text, re.S | re.M)]


def squeeze(line):
    """a results row without column padding and without its machine-dependent numbers at round-off level"""
    line = re.sub(r"\s+", " ", line.strip())
    line = re.sub(r"max_rel=\s*(\d\.\d+e-1[0-9])", "max_rel=<round-off>", line)
    return re.sub(r" at .*? \| ", " | ", line)


class Newcomer(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name) / "home"
        self.home.mkdir()
        self.env = {k: v for k, v in os.environ.items() if not k.startswith("COFACTOR_") and k != "SLURM_JOB_ID"}
        self.env.update(HOME=str(self.home), XDG_CONFIG_HOME=str(self.home / ".config"),
                        PATH=str(ROOT / "bin") + os.pathsep + os.environ["PATH"])
        self.work = Path(self.tmp.name) / "work"

    def tearDown(self):
        self.tmp.cleanup()

    def sh(self, script, cwd=None, work=True):
        env = dict(self.env)
        if work:
            env["COFACTOR_WORK"] = str(self.work)
        return subprocess.run(["bash", "-c", script], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True,
                              env=env, cwd=str(cwd or self.home))

    def dual_only(self):
        return "ad_backend: dual" in self.sh("cofactor check-env").stdout

    # ---------------- README quick start
    def quick_start(self):
        readme = (ROOT / "README.md").read_text()
        part = readme[readme.index("## Quick start"):]
        blocks = code_blocks(part)
        return part, blocks

    def test_readme_quick_start_runs_verbatim_in_a_clean_home(self):
        part, blocks = self.quick_start()
        cmds = blocks[0][1].replace("<cofactor>", str(ROOT))
        for line in cmds.strip().split("\n"):
            self.assertNotIn("site.example.ini", line, "the quick start must not need a site file on a workstation")
        r = self.sh("set -e\n" + cmds, cwd=ROOT)
        self.assertEqual(r.returncode, 0, r.stdout[-3000:])
        self.assertIn("2/2 configs as expected", r.stdout)
        self.assertFalse((self.home / ".config" / "cofactor" / "site.ini").exists())

    def test_readme_output_block_is_what_the_tool_prints(self):
        part, blocks = self.quick_start()
        shown = [l for l in blocks[1][1].strip().split("\n") if l.strip()]
        self.assertTrue(any("| FAIL" in l for l in shown) and any("| PASS" in l for l in shown), shown)
        r = self.sh("cofactor run examples/kepler_symplectic/symplectic", cwd=ROOT)
        real = {squeeze(l) for l in r.stdout.split("\n")}
        for l in shown:
            self.assertIn(squeeze(l), real, f"README shows a line the tool does not print:\n{l}")

    def test_cluster_site_file_instructions_work_in_a_clean_home(self):
        # every documented way of installing the site file must create its directory first
        for doc in ("README.md", "docs/INSTALL.md", "docs/USAGE.md"):
            for l in (ROOT / doc).read_text().split("\n"):
                if "site.example.ini" in l and re.search(r"\bcp\b", l):
                    cmd = l.strip().lstrip("$ ").split("#")[0]
                    cmd = re.sub(r"(<cofactor>|\bcofactor)/site\.example\.ini", str(ROOT / "site.example.ini"), cmd)
                    shutil.rmtree(self.home / ".config", ignore_errors=True)
                    r = self.sh(cmd)
                    self.assertEqual(r.returncode, 0, f"{doc}: {l}\n{r.stdout}")

    # ---------------- the unedited example site file
    def install_example_site(self, edit=None):
        d = self.home / ".config" / "cofactor"
        d.mkdir(parents=True)
        text = (ROOT / "site.example.ini").read_text()
        (d / "site.ini").write_text(edit(text) if edit else text)
        return d / "site.ini"

    def test_site_file_is_found_under_xdg_config_home(self):
        self.env["XDG_CONFIG_HOME"] = str(self.home / "xdg")
        d = self.home / "xdg" / "cofactor"
        d.mkdir(parents=True)
        (d / "site.ini").write_text("[toolchain]\nclang = c++\nad_backend = dual\n[batch]\nrequire_batch = no\n[paths]\nwork = /nonexistent\n")
        r = self.sh("cofactor check-env")
        self.assertIn(f"site file: {(d / 'site.ini').resolve()}", r.stdout)

    def test_unedited_site_file_is_a_setup_error_not_a_green_check_env(self):
        site = self.install_example_site()
        r = self.sh("cofactor check-env", work=False)
        self.assertEqual(r.returncode, 4, r.stdout)
        self.assertIn("/path/to/", r.stdout)
        self.assertIn("placeholder", r.stdout)
        self.assertIn(str(site), r.stdout)
        for cmd in ("run", "submit", "harness -c clean"):
            r = self.sh(f"cofactor {cmd} examples/kepler_symplectic/symplectic", cwd=ROOT, work=False)
            self.assertEqual(r.returncode, 4, r.stdout)
            self.assertNotIn("Traceback", r.stdout)
            self.assertIn("placeholder", r.stdout, cmd)

    def test_batch_only_site_says_what_to_do(self):
        site = self.install_example_site(lambda t: t.replace("enzyme_plugin = /path/to/Enzyme/build/Enzyme/ClangEnzyme-18.so\n", "")
                                         .replace("/path/to/scratch/cofactor_work", str(self.work)))
        r = self.sh("cofactor run examples/kepler_symplectic/symplectic", cwd=ROOT, work=False)
        self.assertEqual(r.returncode, 4, r.stdout)
        self.assertIn("cofactor submit examples/kepler_symplectic/symplectic", r.stdout)
        self.assertIn("require_batch = no", r.stdout)
        self.assertIn(str(site), r.stdout)

    def test_submit_without_a_batch_system_is_a_message_not_a_traceback(self):
        self.install_example_site(lambda t: t.replace("enzyme_plugin = /path/to/Enzyme/build/Enzyme/ClangEnzyme-18.so\n", "")
                                  .replace("/path/to/scratch/cofactor_work", str(self.work)).replace("submit = sbatch", "submit = no_such_batch_command_xyz"))
        r = self.sh("cofactor submit examples/kepler_symplectic/symplectic", cwd=ROOT, work=False)
        self.assertEqual(r.returncode, 4, r.stdout)
        self.assertNotIn("Traceback", r.stdout)
        self.assertIn("no_such_batch_command_xyz", r.stdout)
        self.assertIn("cofactor run", r.stdout)
        self.assertFalse(self.work.exists() and any(self.work.rglob("cofactor_*")), "nothing is copied when the job cannot be submitted")

    def test_unwritable_work_directory_is_a_message_not_a_traceback(self):
        blocker = Path(self.tmp.name) / "a_file"
        blocker.write_text("x")
        self.env["COFACTOR_WORK"] = str(blocker / "work")
        r = self.sh("cofactor run examples/kepler_symplectic/symplectic -c clean", cwd=ROOT, work=False)
        self.assertNotIn("Traceback", r.stdout)
        self.assertEqual(r.returncode, 4, r.stdout)
        self.assertIn("work directory", r.stdout)

    def test_check_env_recommends_a_smoke_test_that_passes_on_this_backend(self):
        r = self.sh("cofactor check-env")
        self.assertEqual(r.returncode, 0, r.stdout)
        m = re.search(r"smoke test: '(cofactor run [^']+)'", r.stdout)
        self.assertTrue(m, r.stdout)
        r2 = self.sh(m.group(1), cwd=ROOT)
        self.assertEqual(r2.returncode, 0, r2.stdout[-2000:])

    # ---------------- row names
    def test_rows_of_checks_that_run_on_the_dual_backend_do_not_claim_enzyme(self):
        for h in ("examples/c_cooling/.cofactor/checks/cooling", "examples/gizmo/.cofactor/checks/kernel", "templates/check",
                  "examples/kepler_symplectic/.cofactor/checks/symplectic", "examples/gizmo/.cofactor/checks/gravity_kernel"):
            text = (ROOT / h / "harness.cc").read_text()
            names = re.findall(r'(?:rec|not_run)\(\s*"([^"]*)"', text)
            self.assertTrue(names, h)
            for n in names:
                self.assertNotIn("Enzyme", n, f"{h}: the row is computed by whichever AD backend is in use")
            for l in (ROOT / h / "bars.txt").read_text().split("\n"):
                if l and not l.startswith("#"):
                    self.assertNotIn("Enzyme", l, h)

    # ---------------- docs/USAGE.md, sections 3 to 5, followed verbatim
    def test_usage_walkthrough_followed_verbatim(self):
        text = (ROOT / "docs" / "USAGE.md").read_text()
        text = text[text.index("## 3. Setting up your own project"):text.index("## 6.")]
        blocks = code_blocks(text)

        def one(lang, needle):
            hits = [b for l, b in blocks if l == lang and needle in b]
            self.assertEqual(len(hits), 1, f"USAGE.md: expected one {lang!r} block containing {needle!r}, found {len(hits)}")
            return hits[0]
        proj = Path(self.tmp.name) / "my_code"
        (proj / "src").mkdir(parents=True)
        (proj / "src" / "gravity.c").write_text(one("c", "soft_phi"))
        r = self.sh(one("", "cofactor init").replace("cd my_code\n", ""), cwd=proj)
        self.assertEqual(r.returncode, 0, r.stdout)
        chk = proj / ".cofactor" / "checks" / "softening"
        (chk / "spec.py").write_text(one("python", "def spec"))
        (chk / "harness.cc").write_text(one("cpp", "int main"))
        (chk / "bars.txt").write_text(one("", "<threshold>"))
        (chk / "target.ini").write_text(one("ini", "[target]"))
        r = self.sh(one("", "cofactor run softening"), cwd=proj)
        self.assertNotIn("Undefined symbols", r.stdout)
        self.assertEqual(r.returncode, 0, r.stdout[-3000:])
        expected = [l for l in one("", "configs as expected").strip().split("\n")]
        got = [re.sub(r"\s+", " ", l.strip()) for l in r.stdout.split("\n")]
        for l in expected:
            self.assertIn(re.sub(r"\s+", " ", l.strip()), got, f"USAGE.md promises a summary line the tool does not print:\n{l}\n{r.stdout[-1500:]}")
        # the results line quoted in section 5 is a real one
        quoted = [b for l, b in blocks if "max_rel=" in b]
        self.assertTrue(quoted)
        real = {squeeze(l) for l in r.stdout.split("\n")}
        for l in quoted[0].strip().split("\n"):
            self.assertIn(squeeze(l), real, l)


if __name__ == "__main__":
    unittest.main()
