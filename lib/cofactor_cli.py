"""cofactor: a framework for checking numerical code against itself with Enzyme automatic differentiation.

A project keeps its checks in a .cofactor/ directory at its root (like .clang-format / .clang-tidy):
    <project>/.cofactor/project.ini          project-wide defaults ([defaults]) and placeholders ([vars])
    <project>/.cofactor/checks/<name>/       one check: target.ini, spec.py, harness.cc, bars.txt
cofactor finds the project by walking up from the current directory (or -C DIR).

  cofactor init [-C DIR]                              create .cofactor/ in a project (with one template check)
  cofactor new NAME                                   add a check to the current project from the template
  cofactor check-env                                  site configuration and toolchain
  cofactor list                                       checks of the current project and the shipped examples
  cofactor extract CHECK [-s SRC] -c CFG [--accept]   copy the code under test (text only; allowed anywhere)
  cofactor build   CHECK [-s SRC] -c CFG              the check's build recipe (batch only)
  cofactor dump    CHECK [-s SRC] -c CFG              the check's dump recipe (batch only)
  cofactor harness CHECK [-s SRC] -c CFG              extract, compile and run the harness, report (batch only)
  cofactor run     CHECK [-s SRC] [-c CFG ...]        all steps for each config, summary (batch only)
  cofactor submit  CHECK [-s SRC] [-c CFG ...]        batch job running 'cofactor run' on frozen copies of cofactor and the check
  cofactor compare OLD NEW                            two results files, row by row

CHECK: a name in the current project, a directory with target.ini, a name in $COFACTOR_TARGETS (':'-separated), or a
shipped example (examples/<project>/<check>). SRC: the source tree under test; default: the project root (or the check's
default_src). Site configuration (machine, toolchain, batch system): $COFACTOR_SITE, ~/.config/cofactor/site.ini, or
<cofactor>/site.ini (template: site.example.ini). $COFACTOR_WORK overrides the work directory. Exit codes: 0 pass, 1 fail, 2 incomplete (reverse mode not built),
3 extraction error, 4 setup error.
"""
import argparse
import configparser
import difflib
import hashlib
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORD = {0: "PASS", 1: "FAIL", 2: "INCOMPLETE", 3: "EXTRACTION ERROR", 4: "SETUP ERROR"}


class Fail(Exception):
    def __init__(self, msg, code=4):
        super().__init__(msg)
        self.code = code


def ini(path):
    c = configparser.ConfigParser(interpolation=None)
    c.optionxform = str
    c.read(path)
    return c


def lines(v):
    return [l for l in (v or "").split("\n") if l.strip()]


# ---------------------------------------------------------------- site, project, checks
START = Path.cwd()


def find_project(start):
    """the nearest directory at or above start that holds .cofactor/"""
    p = Path(start).resolve()
    for d in [p] + list(p.parents):
        if (d / ".cofactor").is_dir():
            return d
    return None


def _work_override(S):
    """$COFACTOR_WORK replaces [paths] work of any site file: a private work directory for one run or one user"""
    w = os.environ.get("COFACTOR_WORK", "").strip()
    if w:
        if not S.has_section("paths"):
            S.add_section("paths")
        S.set("paths", "work", w)
    return S


def site_candidates():
    """where a site file is looked for, in order: $COFACTOR_SITE, $XDG_CONFIG_HOME/cofactor/site.ini (default
    ~/.config/cofactor/site.ini), <cofactor>/site.ini"""
    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    conf = Path(xdg) if xdg else Path.home() / ".config"
    return [os.environ.get("COFACTOR_SITE"), conf / "cofactor" / "site.ini", ROOT / "site.ini"]


def site_problems(S):
    """values of the site file that are still the placeholders of site.example.ini"""
    out = []
    for sec in S.sections():
        for key, val in S.items(sec):
            if "/path/to/" in val:
                out.append(f"[{sec}] {key} = {val.strip()}")
    return out


def require_edited_site(S):
    bad = site_problems(S)
    if bad:
        raise Fail(f"the site file {S.path} still contains placeholder paths of site.example.ini: {'; '.join(bad)}. Edit them "
                   f"(delete enzyme_plugin to use the Dual backend), or remove the file: on a workstation none is needed", 4)


def load_site():
    cands = site_candidates()
    for c in cands:
        if c and Path(c).is_file():
            S = ini(c)
            S.path = Path(c).resolve()
            return _work_override(S)
    # Workstation zero-config fallback when no site.ini exists: allow Dual-AD checks out of the box
    S = configparser.ConfigParser(interpolation=None)
    S.optionxform = str
    S.read_dict({
        "toolchain": {"clang": "clang++" if shutil.which("clang++") else "g++", "ad_backend": "auto"},
        "batch": {"require_batch": "no"},
        "paths": {"work": os.environ.get("COFACTOR_WORK", "/tmp/cofactor-work")},
    })
    S.path = Path("(workstation-auto)")
    return S


def check_sources():
    """(label, directory holding checks) in search order"""
    out = []
    P = find_project(START)
    if P is not None:
        out.append((P.name, P / ".cofactor" / "checks"))
    for x in os.environ.get("COFACTOR_TARGETS", "").split(":"):
        if x:
            out.append((x, Path(x)))
    ex = ROOT / "examples"
    if ex.is_dir():
        for proj in sorted(ex.iterdir()):
            if (proj / ".cofactor" / "checks").is_dir():
                out.append((f"examples/{proj.name}", proj / ".cofactor" / "checks"))
    return out


def all_targets():
    out = {}
    for label, base in check_sources():
        if base.is_dir():
            for t in sorted(base.rglob("target.ini")):
                rel = str(t.parent.relative_to(base))
                key = rel if label == (find_project(START).name if find_project(START) else None) else f"{label}/{rel}"
                out.setdefault(key, t.parent)
    return out


def load_target(name):
    d = Path(name)
    if not (d / "target.ini").is_file():
        d = all_targets().get(name)
        if d is None:
            raise Fail(f"unknown check {name!r}; 'cofactor list' shows the known ones")
    d = d.resolve()
    T = ini(d / "target.ini")
    T.dir = d
    T.name = d.name
    T.project = find_project(d)  # the project the check belongs to (None for a free-standing check directory)
    T.P = ini(T.project / ".cofactor" / "project.ini") if T.project and (T.project / ".cofactor" / "project.ini").is_file() else ini("/dev/null")
    if T.project is not None:
        T.name = f"{T.project.name}/{d.name}"
    return T


def configs(T):
    return [s.split(":", 1)[1] for s in T.sections() if s.startswith("config:")]


# ---------------------------------------------------------------- placeholders
PH = re.compile(r"(\$?)\{(\w+)(:q)?\}")


def context(S, T, cfg, src):
    W = workdir(S, T, cfg, src)
    ctx = {"cofactor": str(ROOT), "lib": str(ROOT / "lib"), "target": str(T.dir), "cfg": cfg, "work": str(W),
           "build": str(W / "build"), "dumprun": str(W / "dumprun"), "gen": str(W / "gen"), "src": str(src) if src else "",
           "plugin": os.path.expandvars(S.get("toolchain", "enzyme_plugin", fallback="")),
           "clang": S.get("toolchain", "clang", fallback="clang++")}
    ctx["project"] = str(T.project) if T.project else ""
    for sec in (T.P, T, S):  # project, then check, then this machine's site values; config keys below win over all
        if sec.has_section("vars"):
            ctx.update(dict(sec.items("vars")))
    if T.has_section(f"config:{cfg}"):
        ctx.update(dict(T.items(f"config:{cfg}")))
    return ctx


def subst(text, ctx, what="recipe"):
    """{key} -> value, {key:q} -> its words shell-quoted; ${...} left to the shell; any other {key} is an error"""
    for _ in range(4):  # values may contain placeholders
        def rep(m):
            if m.group(1):
                return m.group(0)
            k = m.group(2)
            if k not in ctx:
                raise Fail(f"{what}: unknown placeholder {{{k}}} (known: {', '.join(sorted(ctx))})")
            v = ctx[k]
            return " ".join(shlex.quote(w) for w in v.split()) if m.group(3) else v
        new = PH.sub(rep, text)
        if new == text:
            return new
        text = new
    return text


def tval(T, cfg, key, default=""):
    """config section, then the check's [target], then the project's [defaults]"""
    s = f"config:{cfg}"
    if T.has_option(s, key):
        return T.get(s, key)
    if T.has_option("target", key):
        return T.get("target", key)
    return T.P.get("defaults", key, fallback=default)


def workdir(S, T, cfg, src=None):
    """<work>/<check>/<source tree tag>/<config>: runs of the same check on different source trees never share files"""
    base = Path(os.path.expandvars(S.get("paths", "work"))) / T.name
    if src:
        import hashlib
        p = Path(src).resolve()
        base = base / f"{p.name}_{hashlib.sha1(str(p).encode()).hexdigest()[:6]}"
    return base / cfg


# ---------------------------------------------------------------- shell with the site prelude and a process-group timeout
def sh(S, script, log, timeout, cwd=None, harness=False):
    pre = lines(S.get("toolchain", "prelude", fallback=""))
    if harness:
        pre += lines(S.get("toolchain", "harness_prelude", fallback=""))
    body = "\n".join(pre) + "\nset -e\n" + script + "\n"  # site prelude (module systems) runs without -e/-u
    with open(log, "w") as f:
        p = subprocess.Popen(["bash", "-c", body], stdout=f, stderr=subprocess.STDOUT, cwd=cwd, start_new_session=True)
        try:
            return p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
            f.write(f"\ncofactor: TIMEOUT after {timeout} s, process group killed\n")
            return 124


def require_batch(S, what):
    if S.get("batch", "require_batch", fallback="no").lower() in ("yes", "true", "1"):
        if not os.environ.get(S.get("batch", "job_env", fallback="SLURM_JOB_ID")):
            raise Fail(f"'{what}' compiles or runs code, and the site file {S.path} allows that only inside a batch job "
                       f"(require_batch = yes). On a cluster: 'cofactor submit {' '.join(sys.argv[2:]) or '<check>'}'. On a "
                       f"workstation: set 'require_batch = no' in [batch] of the site file, or remove the site file", 4)


def tail(path, n=10):
    try:
        return "\n".join(Path(path).read_text().split("\n")[-n:])
    except OSError:
        return ""


def resolve_src(T, cfg, src, need):
    if src:
        return Path(src).resolve()
    d = tval(T, cfg, "default_src")
    if d:
        return Path(d.replace("{target}", str(T.dir)).replace("{project}", str(T.project or ""))).resolve()
    if T.project is not None:
        return T.project
    if need:
        raise Fail(f"check {T.name} is not inside a project: give the source tree with -s SRC")
    return None


def manifest_path(S, T, cfg, src):
    """Persistent extraction manifest path.
    - When extracting directly from the check's own project root (`extract_from == 'src'` and `src == T.project`),
      stores `<check_dir>/manifest.txt` inside `.cofactor/` so the 'target changed' gate can be committed and survives
      reboots or `/tmp` work-directory wipes.
    - When extracting from an external `-s SRC` tree (`src != T.project`), stores a source-tagged manifest inside
      `<project>/.cofactor/manifests/<check>_<srctag>.txt` (or `<check_dir>/.manifests/` for standalone checks).
    - When `extract_from == 'build'`, the extracted files depend on per-config build products (`Config.sh`, patches),
      so stores `<project>/.cofactor/manifests/<check>_<srctag>_<cfg>.txt` (surviving workdir wipes per config)."""
    import hashlib
    frm = tval(T, cfg, "extract_from", "src")
    p_src = Path(src).resolve() if src else None
    p_proj = T.project.resolve() if T.project is not None else None
    custom = tval(T, cfg, "manifest", "").strip()
    if custom:
        return Path(subst(custom, context(S, T, cfg, src), f"{T.name} manifest")).resolve()
    if frm == "src" and p_proj is not None and p_src == p_proj:
        return T.dir / "manifest.txt"
    tag = f"{p_src.name}_{hashlib.sha1(str(p_src).encode()).hexdigest()[:6]}" if p_src else "nosrc"
    man_root = (p_proj / ".cofactor" / "manifests") if p_proj is not None else (T.dir / ".manifests")
    suffix = f"_{cfg}" if frm == "build" else ""
    return man_root / f"{T.dir.name}_{tag}{suffix}.txt"


# ---------------------------------------------------------------- steps
def do_extract(S, T, cfg, src, accept=False):
    W = workdir(S, T, cfg, src)
    W.mkdir(parents=True, exist_ok=True)
    frm = tval(T, cfg, "extract_from", "src")
    base = W / "build" if frm == "build" else src
    if frm == "build" and not (W / "build").is_dir():
        raise Fail(f"{T.name} extracts from its build: run 'cofactor build' first")
    mp = manifest_path(S, T, cfg, src)
    cmd = [sys.executable, str(T.dir / tval(T, cfg, "spec", "spec.py")), str(base), str(W / "gen"), str(mp)]
    env = dict(os.environ, PYTHONPATH=str(ROOT / "lib") + os.pathsep + os.environ.get("PYTHONPATH", ""))
    r = subprocess.run(cmd + (["--accept"] if accept else []), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       universal_newlines=True, timeout=300, env=env)
    (W / "extract.log").write_text(r.stdout)
    print(r.stdout.rstrip())
    if r.returncode:
        raise Fail(f"extraction failed ({W / 'extract.log'})", 3)


def do_recipe(S, T, cfg, src, key, subdir, what):
    require_batch(S, what)
    recipe = tval(T, cfg, key)
    if not recipe.strip():
        print(f"{T.name} {cfg}: no {what} step")
        return
    W = workdir(S, T, cfg, src)
    d = W / subdir
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    script = subst(recipe, context(S, T, cfg, src), f"{T.name} {key}")
    t0 = time.time()
    rc = sh(S, script, W / f"{what}.log", timeout=int(tval(T, cfg, f"{key}_timeout", "3600")), cwd=d)
    print(f"{what} {cfg}: exit {rc} ({time.time() - t0:.0f} s), log {W / (what + '.log')}")
    if rc:
        print(tail(W / f"{what}.log", 12))
        raise Fail(f"{what} of {cfg} failed", 4)
    out = tval(T, cfg, f"{key}_output")
    if out and not (d / subst(out, context(S, T, cfg, src))).exists():
        raise Fail(f"{what} of {cfg}: expected output {out} missing", 4)


def config_defines(path):
    """macro definitions from a Config.sh-style file: one NAME or NAME=VALUE per line, '#' and '%' start comments"""
    p = Path(path)
    if not p.is_file():
        raise Fail(f"defines_from: {p} not found", 4)
    out = []
    for raw in p.read_text().split("\n"):
        l = re.split(r"[#%]", raw, 1)[0].strip()
        if not l:
            continue
        m = re.match(r"^(?:export\s+)?([A-Za-z_]\w*)(?:\s*=\s*(.+))?$", l)
        if m:
            out.append(f"{m.group(1)}={m.group(2).strip()}" if m.group(2) is not None else m.group(1))
        else:
            out.append(l.split()[0])
    return out


_ENZYME_ERR_HINTS = (
    "Enzyme", "ClangEnzyme", "LLVMEnzyme", "GradientUtils", "TypeAnalysis",
    "attempting to differentiate", "No create nofree", "cannot find shadow",
)


def is_enzyme_compile_error(log_text):
    """Return True only when compile.log points to an Enzyme plugin / AD failure rather than broken C++ syntax."""
    return any(tok in log_text for tok in _ENZYME_ERR_HINTS)


def enzyme_plugin_flags(S, plugin_path):
    """Support explicit toolchain.enzyme_flags or auto-select -fplugin / -fpass-plugin for ClangEnzyme vs LLVMEnzyme."""
    custom = S.get("toolchain", "enzyme_flags", fallback="").strip()
    if custom:
        return custom.replace("{plugin}", shlex.quote(str(plugin_path)))
    qp = shlex.quote(str(plugin_path))
    name = Path(plugin_path).name
    if name.startswith("LLVMEnzyme"):
        return f"-fpass-plugin={qp}"
    return f"-fplugin={qp}"


def is_apple_clang(compiler):
    """Return True if `compiler` resolves to macOS AppleClang (which rejects -fplugin / -enzyme-loose-types)."""
    first = shlex.split(compiler)[0] if compiler.strip() else "clang++"
    try:
        r = subprocess.run([first, "--version"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           universal_newlines=True, timeout=10)
        return "Apple clang" in (r.stdout or "") or "Apple LLVM" in (r.stdout or "")
    except OSError:
        return False


def resolve_ad_backend(S, T=None, cfg=None):
    """Return ('enzyme' | 'dual', reason). Priority: target/config ad_backend, then site toolchain.ad_backend ('auto')."""
    mode = (tval(T, cfg, "ad_backend", "") if (T is not None and cfg is not None) else "").strip().lower()
    if not mode:
        mode = S.get("toolchain", "ad_backend", fallback="auto").strip().lower() or "auto"
    if mode not in ("auto", "enzyme", "dual"):
        raise Fail(f"unknown ad_backend {mode!r} (expected auto, enzyme, or dual)", 4)
    plugin_raw = os.path.expandvars(S.get("toolchain", "enzyme_plugin", fallback="")).strip()
    plugin_ok = bool(plugin_raw) and Path(plugin_raw).is_file()
    clang_bin = S.get("toolchain", "clang", fallback="clang++")
    custom_ef = S.get("toolchain", "enzyme_flags", fallback="").strip()
    apple = is_apple_clang(clang_bin) and not custom_ef
    if mode == "dual":
        return "dual", "ad_backend=dual"
    if mode == "enzyme":
        if not plugin_ok and not custom_ef:
            raise Fail(f"ad_backend=enzyme requires a valid toolchain.enzyme_plugin (got {plugin_raw or '(unset)'!r})", 4)
        if apple:
            raise Fail(f"ad_backend=enzyme is not supported by AppleClang ({clang_bin}); install upstream LLVM/Clang + Enzyme or use ad_backend=auto/dual", 4)
        return "enzyme", f"enzyme ({plugin_raw})"
    # mode == 'auto'
    if plugin_ok and not apple:
        return "enzyme", f"auto -> enzyme ({plugin_raw})"
    why = "AppleClang host compiler" if apple else "enzyme_plugin not configured/found"
    if T is not None and cfg is not None:
        sup = tval(T, cfg, "dual_ad", "").strip().lower()
        if sup in ("no", "false", "0"):
            raise Fail(f"check {T.name} ({cfg}) requires the Enzyme plugin (dual_ad=no), and {why}", 4)
    return "dual", f"auto -> dual ({why})"


# ---------------------------------------------------------------- results, verdict, expectation
ROW_RE = re.compile(r"^(.*?)\s+n=\s*(\d+)\s+max_rel=\s*(\S+)\s+at (.*)$")
SUMMARY_RE = re.compile(r"^cofactor .*: (\d+) PASS, (\d+) FAIL, (\d+) NOT RUN\b")


class Row:
    """one row of a results file; kind: pass, fail (above its bar), fail_other (no bar, exclusion bound), notrun, info, other"""

    def __init__(self, name, n, value, verdict):
        self.name, self.n, self.value, self.verdict = name, n, value, verdict
        if verdict.startswith("PASS") or verdict.startswith("excluded (PASS"):
            self.kind = "pass"
        elif verdict.startswith("FAIL (bar"):
            self.kind = "fail"
        elif verdict.startswith("FAIL") or verdict.startswith("excluded (FAIL"):
            self.kind = "fail_other"
        elif verdict.startswith("NOT RUN"):
            self.kind = "notrun"
        elif verdict.startswith("info"):
            self.kind = "info"
        else:
            self.kind = "other"


class Parsed:
    def __init__(self, rows, other_failures, counts, lines):
        self.rows, self.other_failures, self.counts, self.lines = rows, other_failures, counts, lines


def parse_results(text):
    """what cofactor_report() printed: the rows, failures that belong to no row (BAR WITHOUT ROW, ...), the summary counts
    (PASS, FAIL, NOT RUN; None without a summary line) and the lines worth showing on the console"""
    rows, other, counts, show = [], [], None, []
    for l in text.split("\n"):
        m = ROW_RE.match(l)
        if m and " | " in m.group(4):
            rows.append(Row(m.group(1).strip(), int(m.group(2)), m.group(3), m.group(4).rsplit(" | ", 1)[1].strip()))
            show.append(l)
        elif l.startswith("cofactor"):
            show.append(l)
            ms = SUMMARY_RE.match(l)
            if ms:
                counts = tuple(int(x) for x in ms.groups())
            elif l.startswith("cofactor: ") and l.rstrip().endswith("| FAIL"):
                other.append(l[len("cofactor: "):].rsplit(" | ", 1)[0].strip())
    return Parsed(rows, other, counts, show)


def checked_exit_code(rc, P):
    """the harness exit code, accepted only if its own report agrees: 0 needs a summary with >= 1 PASS, 0 FAIL and 0 NOT RUN;
    2 needs a NOT RUN row; anything else that is not 1 is a setup error. A harness that returns 0 without calling
    cofactor_report(), or whose report lists failures, can therefore never count as PASS."""
    if rc not in (0, 1, 2) or P.counts is None:
        return 4
    npass, nfail, nnot = P.counts
    if rc == 0 and (npass == 0 or nfail or nnot or any(r.kind in ("fail", "fail_other", "notrun") for r in P.rows) or P.other_failures):
        return 4
    if rc == 2 and not any(r.kind == "notrun" for r in P.rows):
        return 4  # never allow an unexpected exit 2 (e.g. setup/dump failure) to impersonate INCOMPLETE
    return rc


class RunResult:
    def __init__(self, rc, parsed=None, backend="", fwd_only=False, bars_note=""):
        self.rc, self.P, self.backend, self.fwd_only, self.bars_note = rc, parsed or parse_results(""), backend, fwd_only, bars_note


def _names(rows, limit=4):
    names = [r if isinstance(r, str) else r.name for r in rows]
    return "; ".join(names[:limit]) + (f"; ... ({len(names) - limit} more)" if len(names) > limit else "")


def judge(T, cfg, res):
    """Is the outcome of one config the expected one? Returns (as_expected, text for the summary line).
    expect = PASS (default) | FAIL | INCOMPLETE. With expect = FAIL, expect_fail_rows (one row-name prefix per line) names
    the rows that must fail against their bars: exactly these must fail, and nothing else may be wrong. A setup or
    extraction error, a row without a bar or a bar without its row never satisfies an expected failure.

    reverse_rows (one row-name prefix per line) names the rows that need reverse-mode AD. On a backend with reverse mode
    they are rows like any other. On a forward-only backend (Dual, or the forward-only Enzyme fallback build) the expected
    outcome changes in exactly one way: these rows, and no others, are NOT RUN. A config that expects PASS is then expected
    to end INCOMPLETE; a config that expects FAIL must still fail on its expect_fail_rows that are not reverse rows.
    Nothing is excused beyond that: a failing row, a NOT RUN row that is not declared, a declared row that matches no row
    of the results are all unexpected."""
    exp = tval(T, cfg, "expect", "PASS").strip().upper() or "PASS"
    if exp not in ("PASS", "FAIL", "INCOMPLETE"):
        raise Fail(f"{T.name} {cfg}: unknown expect = {exp!r} (PASS, FAIL or INCOMPLETE)", 4)
    want = [l.strip() for l in lines(tval(T, cfg, "expect_fail_rows"))]
    if want and exp != "FAIL":
        raise Fail(f"{T.name} {cfg}: expect_fail_rows needs expect = FAIL (it is {exp})", 4)
    rev = [l.strip() for l in lines(tval(T, cfg, "reverse_rows"))]
    word = WORD.get(res.rc, f"exit {res.rc}")
    rows = res.P.rows
    failing = [r for r in rows if r.kind == "fail"]
    notrun = [r for r in rows if r.kind == "notrun"]
    wrong = [r.name + " (" + r.verdict.split(":")[0].rstrip(")") + ")" for r in rows if r.kind == "fail_other"] + list(res.P.other_failures)
    is_rev = lambda name: any(name.startswith(w) for w in rev)
    fwd_only = res.backend == "dual" or res.fwd_only
    fwd_note = ""
    if rev and res.rc in (0, 1, 2):
        unmatched = [w for w in rev if not any(r.name.startswith(w) for r in rows)]
        if unmatched:
            return False, f"reverse_rows names no row of the results: {_names(unmatched)}"
        if fwd_only:
            ran = [r for r in rows if is_rev(r.name) and r.kind != "notrun"]
            undeclared = [r for r in notrun if not is_rev(r.name)]
            if ran:
                return False, f"declared in reverse_rows but run on a forward-only backend: {_names(ran)}"
            if undeclared:
                return False, f"not run, and not declared in reverse_rows: {_names(undeclared)}"
            fwd_note = (f"forward-only backend ({'Dual' if res.backend == 'dual' else 'Enzyme forward-only build'}): "
                        f"not run, needs reverse mode: {_names([r for r in notrun])}")
            want = [w for w in want if not is_rev(w) and not any(v.startswith(w) for v in rev)] if exp == "FAIL" else want
            if exp == "PASS" or (exp == "FAIL" and not want and tval(T, cfg, "expect_fail_rows").strip()):
                # every expected failure is a reverse row: nothing that can fail here, INCOMPLETE is the expected outcome
                if res.rc == 2:
                    return True, f"expected on a {fwd_note}"
                detail = ": " + _names([r.name for r in failing] + wrong) if res.rc == 1 else ""
                return False, f"expected INCOMPLETE on a forward-only backend (reverse_rows not run), got {word}{detail}"
    join = lambda text: text + (f"; {fwd_note}" if fwd_note else "")
    if exp == "FAIL":
        if res.rc != 1:
            return False, f"expected FAIL{' on ' + _names(want) if want else ''}, got {word}"
        if not want:
            if not failing:
                return False, f"expected a row to fail against its bar; the failures are of another kind: {_names(wrong)}"
            return True, join("expected; any failing row is accepted: name the rows with expect_fail_rows")
        missing = [w for w in want if not any(r.name.startswith(w) for r in failing)]
        extra = [r.name for r in failing if not any(r.name.startswith(w) for w in want)] + wrong
        if not fwd_note and notrun:
            extra += [r.name + " (NOT RUN)" for r in notrun]
        if missing or extra:
            parts = ([f"expected to fail but did not: {_names(missing)}"] if missing else []) + \
                    ([f"fails besides the expected rows: {_names(extra)}"] if extra else [])
            return False, "; ".join(parts)
        return True, join(f"expected: fails on {_names(want)}")
    if word == exp:
        return True, ""
    detail = ""
    if res.rc == 1:
        detail = ": " + _names([r.name for r in failing] + wrong)
    elif res.rc == 2:
        detail = ": not run: " + _names(notrun)
        if notrun and not rev:
            detail += " (rows that need reverse mode can be declared with reverse_rows)" if any("reverse" in r.verdict for r in notrun) else ""
    return False, f"expected {exp}{detail}"


def bars_fingerprint(bars):
    return hashlib.sha256(Path(bars).read_bytes()).hexdigest()[:16]


def _bar_lines(text):
    return [" ".join(l.split()) for l in text.split("\n") if l.strip() and not l.strip().startswith("#")]


def bars_history(W, bars):
    """(sha256 of bars.txt now, note): the note is non-empty when a previous run of the same check, source tree and config
    in this work directory used a different bars file. The previous verdict and the changed lines are shown: a bar
    loosened after a failure must be visible (docs/WRITING_A_CHECK.md, rule 3)."""
    sha = bars_fingerprint(bars)
    prev_sha, prev_verdict = None, "unknown"
    old = W / "results.txt"
    if old.is_file():
        for l in old.read_text(errors="replace").split("\n"):
            m = re.match(r"^cofactor: bars sha256=([0-9a-f]+)", l)
            if m:
                prev_sha = m.group(1)
            m = re.match(r"^cofactor: verdict (.+)$", l)
            if m:
                prev_verdict = m.group(1).strip()
    if prev_sha is None or prev_sha == sha:
        return sha, "", ""
    last = W / "bars_last.txt"
    diff = []
    if last.is_file():
        diff = [d for d in difflib.unified_diff(_bar_lines(last.read_text(errors="replace")), _bar_lines(Path(bars).read_text(errors="replace")),
                                                lineterm="", n=0) if not d.startswith(("---", "+++", "@@"))]
    text = (f"cofactor: BARS CHANGED since the previous run of this check and config (previous verdict {prev_verdict}; "
            f"bars sha256 {prev_sha} -> {sha})\n" + "".join(f"cofactor:   {d[0]} {d[1:]}\n" for d in diff) +
            ("cofactor:   (only comments or spacing changed)\n" if last.is_file() and not diff else "") +
            "cofactor: a bar loosened after a failure is not a pass: bars are set before results and a change needs a written reason")
    return sha, f"bars changed since previous run (was {prev_verdict})", text


def harness_compile_command(S, T, cfg, W, ctx, backend):
    """The compiler command line of a harness. -ffp-contract=off comes after harness_optimize and harness_flags: the last
    setting wins, so no flag of the check or the project (-ffast-math, -ffp-contract=fast, -march=native with a compiler
    whose default is to contract) can switch FMA contraction back on. Without it a * b + c in the copied code and in the
    Dual copy would no longer be the two rounded operations of an uncontracted build."""
    dl = [d for l in lines(tval(T, cfg, "defines")) for d in l.split()]
    df = tval(T, cfg, "defines_from")
    if df.strip():  # the code's own config file (e.g. GIZMO/AREPO/GADGET Config.sh): the copied code sees the build's macros
        dl = config_defines(subst(df, ctx, f"{T.name} defines_from")) + dl
    if backend == "dual" and "COFACTOR_DUAL_AD" not in dl:
        dl.append("COFACTOR_DUAL_AD")
    defs = " ".join(shlex.quote(f"-D{d}") for d in dl)
    flags = subst(tval(T, cfg, "harness_flags"), ctx, f"{T.name} harness_flags")
    opt = tval(T, cfg, "harness_optimize", "-O2")
    sysroot_flag = ""
    if sys.platform == "darwin" and "-isysroot" not in flags:
        sr = subprocess.run(["xcrun", "--show-sdk-path"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, universal_newlines=True)
        if sr.returncode == 0 and sr.stdout.strip():
            sysroot_flag = f"-isysroot {shlex.quote(sr.stdout.strip())} "
    if backend == "enzyme":
        pflags = enzyme_plugin_flags(S, ctx["plugin"])
        ad_flags = f"{pflags} -mllvm -enzyme-loose-types=1 -mllvm -enzyme-globals-default-inactive=1 "
    else:
        ad_flags = ""
    return (f"{ctx['clang']} -std={tval(T, cfg, 'std', 'c++14')} {opt} {sysroot_flag}{ad_flags}"
            f"-Wno-unused-variable -Wno-unused-but-set-variable -Wno-unknown-pragmas -Wno-deprecated-declarations "
            f"{defs} -I{shlex.quote(str(W / 'gen'))} -I{shlex.quote(str(ROOT / 'lib'))} -I{shlex.quote(str(T.dir))} "
            f"{shlex.quote(str(T.dir / tval(T, cfg, 'harness', 'harness.cc')))} "
            f"{flags} -ffp-contract=off -o {shlex.quote(str(W / 'harness_bin'))}")


def do_harness(S, T, cfg, src, accept=False):
    return run_harness(S, T, cfg, src, accept).rc


def run_harness(S, T, cfg, src, accept=False):
    require_batch(S, "harness")
    W = workdir(S, T, cfg, src)
    bars = T.dir / tval(T, cfg, "bars", "bars.txt")
    if not bars.is_file():
        raise Fail(f"bars file {bars} missing: without bars nothing can be judged (write it before the first run)", 4)
    do_extract(S, T, cfg, src, accept)
    ctx = context(S, T, cfg, src)
    backend, backend_why = resolve_ad_backend(S, T, cfg)
    base = harness_compile_command(S, T, cfg, W, ctx, backend)
    rc = sh(S, base, W / "compile.log", timeout=1800, harness=True)
    fwd = False
    if rc:
        log_txt = (W / "compile.log").read_text(errors="replace") if (W / "compile.log").is_file() else ""
        if backend != "enzyme" or (not is_enzyme_compile_error(log_txt) and tval(T, cfg, "allow_fwd_fallback", "enzyme") != "always"):
            print(tail(W / "compile.log", 15))
            if backend == "dual" and ("__enzyme_fwddiff" in log_txt or "__enzyme_autodiff" in log_txt):
                raise Fail(f"harness compile of {cfg} failed under Dual AD ({backend_why}): harness.cc calls __enzyme_fwddiff / "
                           f"__enzyme_autodiff directly, which only exist with the Enzyme plugin. Use cofactor::fwd_deriv / "
                           f"fwd_grad / fwd_jacobian of cofactor_ad.h (docs/USAGE.md section 4.2), which work with both "
                           f"backends, or configure Clang + Enzyme (see {W / 'compile.log'})", 4)
            raise Fail(f"harness compile of {cfg} failed (C++/toolchain error; see {W / 'compile.log'})", 4)
        print(f"compile {cfg}: Enzyme reverse-mode failed (exit {rc}, {W / 'compile.log'}); retrying forward-only: reverse rows will be REVERSE SKIPPED")
        rc = sh(S, base + " -DFWD_ONLY", W / "compile_fwd.log", timeout=1800, harness=True)
        fwd = True
        if rc:
            print(tail(W / "compile_fwd.log", 15))
            raise Fail(f"harness compile of {cfg} failed", 4)
    args = subst(tval(T, cfg, "harness_args", "{cfg}"), ctx, f"{T.name} harness_args")
    sha, bars_note, bars_text = bars_history(W, bars)
    env = f"COFACTOR_BARS={shlex.quote(str(bars))} COFACTOR_CONFIGS={shlex.quote(':'.join(configs(T)))}"
    rc = sh(S, f"{env} {shlex.quote(str(W / 'harness_bin'))} {args}", W / "results.txt",
            timeout=int(tval(T, cfg, "harness_timeout", "3600")), harness=True)
    res_text = Path(W / "results.txt").read_text(errors="replace")
    P = parse_results(res_text)
    rc_raw, rc = rc, checked_exit_code(rc, P)
    print("\n".join(P.lines) if P.lines else tail(W / "results.txt"))
    if rc == 4 and rc_raw in (0, 2):
        print(f"cofactor: harness exit code {rc_raw} ({WORD[rc_raw]}) is not backed by its report (no summary line, no judged "
              f"row, or failing / missing rows): no verdict")
    if bars_text:
        print(bars_text)
    with open(W / "results.txt", "a") as f:  # the bars that produced this verdict, for the next run to compare with
        f.write(f"cofactor: bars sha256={sha} ({bars})\ncofactor: verdict {WORD.get(rc, rc)}\n")
    shutil.copyfile(bars, W / "bars_last.txt")
    mode_note = " (Dual AD)" if backend == "dual" else (" (forward-only build)" if fwd else "")
    print(f"harness {cfg}: {WORD.get(rc, f'exit {rc}')}{mode_note}, bars sha256={sha}, results {W / 'results.txt'}")
    return RunResult(rc, P, backend, fwd, bars_note)


def do_run(S, T, cfgs, src, accept=False):
    require_batch(S, "run")
    res = {}
    for cfg in cfgs:
        print(f"===== {T.name} / {cfg}")
        try:
            s = resolve_src(T, cfg, src, need=True)
            do_recipe(S, T, cfg, s, "build", "build", "build")
            do_recipe(S, T, cfg, s, "dump", "dumprun", "dump")
            res[cfg] = run_harness(S, T, cfg, s, accept)
        except Fail as e:
            print(f"cofactor: {e}")
            res[cfg] = RunResult(e.code)
    print("===== summary")
    bad, fwd_incomplete = [], []
    for cfg, r in res.items():
        try:
            ok, why = judge(T, cfg, r)
        except Fail as e:
            ok, why, r.rc = False, str(e), e.code
        if not ok:
            bad.append(cfg)
        elif r.rc == 2 and (tval(T, cfg, "expect", "PASS").strip().upper() or "PASS") != "INCOMPLETE":
            fwd_incomplete.append(cfg)
        note = (f"   ({why})" if why else "") if ok else f"   <-- UNEXPECTED: {why}"
        if r.bars_note:
            note += f"   [{r.bars_note}]"
        print(f"  {T.name} {cfg:24s} {WORD.get(r.rc, r.rc)}{note}")
    print(f"cofactor run {T.name}: {len(res) - len(bad)}/{len(res)} configs as expected")
    if bad:
        return max(res[c].rc for c in bad) or 1
    if fwd_incomplete:
        # as expected is not the same as verified: the exit code stays 2 so that no script reads this run as a pass
        print(f"cofactor run {T.name}: INCOMPLETE (exit 2): {len(fwd_incomplete)} config(s) have rows that need reverse-mode AD, "
              f"which this backend does not have; everything that can run here came out as expected. Run with Clang + Enzyme "
              f"for the full check.")
        return 2
    return 0


def job_banner(commit, dirty, frozen):
    """the job script's first line: which cofactor runs, shell-quoted (commit messages may contain quotes)"""
    return "echo " + shlex.quote(f"cofactor {commit}{' + uncommitted changes' if dirty else ''} (frozen copy {frozen})")


def do_submit(S, T, cfgs, src, accept=False):
    submit = S.get("batch", "submit", fallback="sbatch").split()
    if not submit or shutil.which(submit[0]) is None:
        raise Fail(f"the batch submit command {(submit or ['(empty)'])[0]!r} ([batch] submit of {S.path}) is not installed here: "
                   f"nothing was submitted. On a machine without a batch system use 'cofactor run {' '.join(sys.argv[2:])}'", 4)
    base = Path(os.path.expandvars(S.get("paths", "work"))) / T.name
    base.mkdir(parents=True, exist_ok=True)
    stamp = f"{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}"
    # the job runs frozen copies: later edits of cofactor or of the project's .cofactor/ cannot reach a queued job
    frozen = base / f"cofactor_{stamp}"
    shutil.copytree(ROOT, frozen, ignore=shutil.ignore_patterns(".git", "__pycache__", "site.ini"))
    if T.project is not None:
        fp = base / f"frozen_{stamp}" / T.project.name  # keeps the project's name: same work and manifest directories as unfrozen runs
        shutil.copytree(T.project / ".cofactor", fp / ".cofactor", ignore=shutil.ignore_patterns("__pycache__"))
        tdir = fp / T.dir.relative_to(T.project)
    else:
        tdir = base / f"frozen_{stamp}" / T.dir.name
        shutil.copytree(T.dir, tdir, ignore=shutil.ignore_patterns("__pycache__"))
    job = base / f"job_{stamp}.sh"
    src = resolve_src(T, cfgs[0], src, need=True)
    cmd = [sys.executable, str(frozen / "bin" / "cofactor"), "run", str(tdir), "-s", str(src)]
    for c in cfgs:
        cmd += ["-c", c]
    if accept:
        cmd.append("--accept")
    hdr = "\n".join(lines(S.get("batch", "header", fallback="")))
    commit = subprocess.run(["git", "-C", str(ROOT), "log", "--oneline", "-1"], stdout=subprocess.PIPE, universal_newlines=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--short"], stdout=subprocess.PIPE, universal_newlines=True).stdout.strip()
    job.write_text(f"#!/bin/bash\n#SBATCH -J cof_{T.name.replace('/', '_')}\n#SBATCH -o {base}/job_{stamp}_%j.out\n{hdr}\n"
                   f"{job_banner(commit, bool(dirty), frozen)}\n"
                   f"export COFACTOR_SITE={shlex.quote(str(S.path))}\n{' '.join(shlex.quote(x) for x in cmd)}\n")
    r = subprocess.run(submit + [str(job)], stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, universal_newlines=True)
    print(r.stdout.strip())
    print(f"job script {job}; output {base}/job_{stamp}_<jobid>.out")
    return r.returncode


def do_check_env(S):
    print(f"site file: {S.path}")
    plugin_str = os.path.expandvars(S.get("toolchain", "enzyme_plugin", fallback="")).strip()
    plugin = Path(plugin_str) if plugin_str else None
    p_found = bool(plugin and plugin.is_file())
    backend, backend_why = resolve_ad_backend(S)
    print(f"enzyme plugin: {plugin if plugin else '(unset)'} {'found' if p_found else 'MISSING'}")
    print(f"ad_backend: {backend} ({backend_why}); dual header: {ROOT / 'lib' / 'cofactor_dual.h'}")
    work = Path(os.path.expandvars(S.get("paths", "work", fallback="")))
    print(f"work directory: {work} {'exists' if work.is_dir() else '(created on first use)'}")
    rb = S.get("batch", "require_batch", fallback="no")
    print(f"require_batch: {rb}; inside a batch job now: {bool(os.environ.get(S.get('batch', 'job_env', fallback='SLURM_JOB_ID')))}")
    P = find_project(START)
    print(f"project: {P if P else '(none: not inside a directory tree with .cofactor/)'}")
    print(f"checks: {', '.join(all_targets())}")
    batch = rb.lower() in ("yes", "true", "1")
    verb = "submit" if batch else "run"
    if backend == "dual":
        print(f"smoke test: 'cofactor {verb} examples/kepler_symplectic/symplectic' (forward mode only: 2/2 configs as expected, exit 0)")
        print("            examples/c_cooling/cooling has a reverse-mode row: on this backend it ends INCOMPLETE as expected, exit 2")
    else:
        print(f"smoke test: 'cofactor {verb} examples/c_cooling/cooling' (2/2 configs as expected, exit 0)")
    bad = site_problems(S)
    if bad:
        print(f"cofactor: SITE FILE NOT EDITED: {S.path} still contains placeholder paths of site.example.ini:")
        for b in bad:
            print(f"    {b}")
        print("    edit them (delete enzyme_plugin to use the Dual backend), or remove the file: on a workstation none is needed")
        return 4
    return 0 if (p_found or backend == "dual") else 4


def do_list():
    P = find_project(START)
    print(f"project: {P if P else '(none)'}")
    for name, d in all_targets().items():
        T = load_target(str(d))
        print(f"{name}: {T.get('target', 'description', fallback='')}")
        print(f"    configs: {', '.join(configs(T))}")
    return 0


def do_init(where):
    d = Path(where).resolve() / ".cofactor"
    if d.exists():
        raise Fail(f"{d} exists")
    (d / "checks").mkdir(parents=True)
    shutil.copy(ROOT / "templates" / "project.ini", d / "project.ini")
    shutil.copytree(ROOT / "templates" / "check", d / "checks" / "example")
    print(f"created {d}: project.ini and checks/example (docs/WRITING_A_CHECK.md); commit it with the project")
    return 0


def do_new(name):
    P = find_project(START)
    if P is None:
        raise Fail("not inside a project with .cofactor/: run 'cofactor init' at the project root first")
    d = P / ".cofactor" / "checks" / name
    if d.exists():
        raise Fail(f"{d} exists")
    shutil.copytree(ROOT / "templates" / "check", d)
    print(f"created {d}: edit target.ini, spec.py, harness.cc, bars.txt (docs/WRITING_A_CHECK.md)")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="cofactor", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")
    p = sub.add_parser("init")
    p.add_argument("-C", dest="where", default=".", help="project root (default: current directory)")
    p = sub.add_parser("new")
    p.add_argument("name")
    sub.add_parser("check-env")
    sub.add_parser("list")
    for c in ("extract", "build", "dump", "harness", "run", "submit"):
        p = sub.add_parser(c)
        p.add_argument("target")
        p.add_argument("-s", "--src", help="source tree of the code under test (default: the target's default_src)")
        p.add_argument("-c", "--config", action="append", help="config (repeatable; run/submit default: all)")
        p.add_argument("--accept", action="store_true", help="accept a changed extraction (rewrite the manifest)")
    p = sub.add_parser("compare")
    p.add_argument("old")
    p.add_argument("new")
    a = ap.parse_args(argv)
    try:
        if a.cmd is None:
            ap.print_help()
            return 0
        if a.cmd == "list":
            return do_list()
        if a.cmd == "init":
            return do_init(a.where)
        if a.cmd == "new":
            return do_new(a.name)
        if a.cmd == "compare":
            return subprocess.call([sys.executable, str(ROOT / "tools" / "compare_results.py"), a.old, a.new])
        S = load_site()
        if a.cmd == "check-env":
            return do_check_env(S)
        require_edited_site(S)
        T = load_target(a.target)
        cfgs = a.config or configs(T)
        bad = [c for c in cfgs if c not in configs(T)]
        if bad:
            raise Fail(f"unknown config(s) {bad}; target {T.name} has {configs(T)}")
        if a.cmd in ("extract", "build", "dump", "harness") and len(cfgs) != 1:
            raise Fail(f"'{a.cmd}' takes exactly one -c CONFIG")
        if a.cmd == "submit":
            resolve_src(T, cfgs[0], a.src, need=True)
            return do_submit(S, T, cfgs, a.src, a.accept)
        if a.cmd == "run":
            return do_run(S, T, cfgs, a.src, a.accept)
        src = resolve_src(T, cfgs[0], a.src, need=True)
        if a.cmd == "extract":
            do_extract(S, T, cfgs[0], src, a.accept)
        elif a.cmd == "build":
            do_recipe(S, T, cfgs[0], src, "build", "build", "build")
        elif a.cmd == "dump":
            do_recipe(S, T, cfgs[0], src, "dump", "dumprun", "dump")
        elif a.cmd == "harness":
            return do_harness(S, T, cfgs[0], src, a.accept)
        return 0
    except Fail as e:
        print(f"cofactor: {e}")
        return e.code
    except OSError as e:
        # a path that cannot be created, read or written (work directory, frozen copy, job script): a setup error
        work = ""
        try:
            work = os.path.expandvars(load_site().get("paths", "work", fallback=""))
        except Exception:
            pass
        hint = ""
        if work and str(getattr(e, "filename", "") or "").startswith(work.rstrip("/")):
            hint = f" (inside the work directory {work}: set [paths] work in the site file, or COFACTOR_WORK, to a directory you can write)"
        print(f"cofactor: setup error: {e.__class__.__name__}: {e.strerror or e}: {getattr(e, 'filename', '') or ''}{hint}")
        return 4
