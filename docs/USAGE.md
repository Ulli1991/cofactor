# Using cofactor

This guide goes from a first run to your own checks. Installation (clang + Enzyme) is in [INSTALL.md](INSTALL.md);
background on what to check in large simulation codes is in [HYDRO_CODES.md](HYDRO_CODES.md).

## 1. The idea in one paragraph

Numerical codes contain many hand-written mathematical claims: "this is the derivative of that", "this force belongs to
that potential", "this adjoint is the transpose of that operator", "this booking equals the energy change". cofactor
checks such claims on the **real code**: it copies the functions verbatim from your source tree, compiles them together
with a small harness under clang with the Enzyme plugin, and compares what the code claims with what automatic
differentiation of the same code gives. Every comparison is a *row* with a worst-case value and a pass threshold (*bar*)
that you write down before the first run.

The typical use: you add a physical process, write down its equations, discretise and implement them, and check with
cofactor that the implementation is that discretisation. No test problem with a known solution is needed: the extracted
functions run on chosen inputs (or on states dumped from a short real run). This complements physical tests, it does not
replace them: those tell you whether the discretisation gives the right physics; cofactor tells you whether the code is
the discretisation you meant, and points to the term and input where it is not.

## 2. First run

```
export PATH=<cofactor>/bin:$PATH
cofactor check-env           # compiler, AD backend (Enzyme or Dual), visible checks, the smoke test for this machine
cofactor list                # checks of the current project and the shipped examples
cofactor run examples/kepler_symplectic/symplectic
```

On a laptop or workstation no site file is needed: cofactor uses the host compiler and, without an Enzyme plugin, the
forward-mode Dual backend. Expected summary:

```
===== summary
  kepler_symplectic/symplectic clean                    PASS
  kepler_symplectic/symplectic planted_bug              FAIL   (expected: fails on (b) symplectic Jacobian; (c) angular momentum conserved)
cofactor run kepler_symplectic/symplectic: 2/2 configs as expected
```

`planted_bug` compiles a deliberately wrong step and is *expected* to fail on exactly these rows (`expect = FAIL` and
`expect_fail_rows` in its config), so "2/2 as expected" means the tool both passes correct code and catches the wrong one.

`examples/c_cooling/cooling` is the smallest check with a reverse-mode row. With Enzyme it gives `clean PASS`,
`planted_bug FAIL`. On the Dual backend that row cannot run: the summary says `INCOMPLETE (expected on a forward-only
backend ...)` and the exit code is 2.

On a cluster, or to use Enzyme, describe the machine in a site file (section 7) and, where compute steps must run in
jobs (`require_batch = yes`), submit instead of run:

    mkdir -p ~/.config/cofactor && cp <cofactor>/site.example.ini ~/.config/cofactor/site.ini   # then edit every path in it
    cofactor submit examples/c_cooling/cooling

## 3. Setting up your own project

cofactor keeps a project's checks next to its code, like `.clang-format`:

```
my_code/
  src/gravity.c
  .cofactor/
    project.ini
    checks/
      softening/
        target.ini   spec.py   harness.cc   bars.txt
```

```
cd my_code
cofactor init                 # creates .cofactor/project.ini and checks/example
cofactor new softening        # adds .cofactor/checks/softening from the template
```

Inside the project, commands need no paths: the source tree defaults to the project root (the directory holding
`.cofactor/`). Commit `.cofactor/` with your code.

## 4. Writing a check, step by step

Example: `src/gravity.c` has a softened potential and the force that should be its derivative. The whole example can be
followed as written, with or without Enzyme.

```c
#include <math.h>

/* Plummer-softened potential of a unit mass, u = r/h */
double soft_phi(double u)
{
    return -1.0 / sqrt(u * u + 1.0);
}

/* the force factor (1/u) dphi/du, hand-coded */
double soft_force(double u)
{
#ifdef PLANTED_BUG
    return 1.0 / (u * u + 1.0);                           /* wrong power: the check has to catch this */
#else
    return 1.0 / ((u * u + 1.0) * sqrt(u * u + 1.0));
#endif
}
```

### 4.1 `spec.py`: what to copy

```python
import sys
import extract

def spec(X, src):
    X.functions("ext_gravity.h", [
        ("src/gravity.c", r"^double soft_phi\(",   "double soft_phi(double u)"),
        ("src/gravity.c", r"^double soft_force\(", "double soft_force(double u)"),
    ])

if __name__ == "__main__":
    extract.run(spec, sys.argv)
```

- `X.functions(out, [(file, signature_regex, new_signature), ...])` copies whole functions; the body is verbatim, only
  the signature line is replaced (use it to drop attributes such as `static inline` prefixes or GPU macros, or to change
  how global arrays are passed). `{arg}` in the new signature keeps the name of a single `int` argument. The regex
  must match exactly one line of code. If the function is defined several times (typically under `#ifdef X` and
  `#else`), extraction stops and lists the matches with their preprocessor arms; choose one with a fourth element,
  `(file, regex, new_signature, 1)` or `(..., {"nth": 1})`. cofactor does not evaluate `#if` conditions, so make the
  choice follow the config yourself (the spec receives the source directory and can read the build's config file). A
  match inside `#if 0` is refused (`{"allow_inactive": True}` overrides). A macro invocation such as `DEFINE_K(kern, ...)`
  is not a signature: use `X.block` for macro-generated functions.
- `X.block(out, file, start_marker, stop_marker, ...)` copies lines from a unique start marker up to a stop marker:
  constants, tables, a block of a loop body. Options: `include_stop`, `start_after` (search after another unique marker),
  `expect_dropped`/`expect_closed` (preprocessor `#if/#endif` repairs you expect when a block starts or ends inside an
  `#if`), `cut_last`, `prefix`, `suffix`.
- `X.variant(src_out, new_out, [(old, new), ...])` makes a what-if copy of an extracted block with exact-once text
  replacements: a control arm with one term corrected, or instrumentation such as an iteration counter.
- `X.literal(out, text)` writes a fixed file.

Extraction stops with exit 3 if a marker is missing or not unique, a function's braces do not balance or balance
differently in the arms of an `#if` inside its body, or a preprocessor repair differs from what you declared. Each block is hashed into a manifest; when the source changes later, the run
stops with "target changed: <block>" until you look at the change and rerun with `--accept`.

### 4.2 `harness.cc`: what to check

```cpp
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include "cofactor_ad.h"       // cofactor::fwd_deriv, rev_deriv, has_reverse_ad: the same calls for Enzyme and Dual
#include "cofactor_checks.h"   // rec(), not_run(), load_bars(), cofactor_report()
namespace primal_ns {
#include "ext_gravity.h"       // the copied code, as it is
}
#ifdef COFACTOR_DUAL_AD        // no Enzyme: a second copy with double re-typed to a dual number
namespace dual_ns {
#define double cofactor::Dual
#include "ext_gravity.h"
#undef double
}
namespace ad_ns = dual_ns;
#else
namespace ad_ns = primal_ns;
#endif

int main(int argc, char **argv)
{
    std::string cfg = (argc > 1) ? argv[1] : "default";
    if(!getenv("COFACTOR_BARS") || !load_bars(getenv("COFACTOR_BARS"), cfg)) {return 4;}
    for(int i = 0; i < 4000; i++)
    {
        double u = 3.0 * (i + 0.5) / 4000;
        char w[64]; snprintf(w, sizeof(w), "%s u=%.6f", cfg.c_str(), u);
        rec("0 copied code runs (1 = not finite)", std::isfinite(primal_ns::soft_phi(u)) && std::isfinite(primal_ns::soft_force(u)) ? 0 : 1, w);
        double dphi = cofactor::fwd_deriv(                                   /* d phi / du by AD */
            [](double x) { return primal_ns::soft_phi(x); },
            [](cofactor::ADScalar x) { return ad_ns::soft_phi(x); },
            u);
        double hand = primal_ns::soft_force(u), ref = dphi / u;
        rec("(1) force = (1/u) dphi/du", fabs(hand - ref) / fabs(ref), w);
    }
    return cofactor_report("my_code/softening");
}
```

- `cofactor::fwd_deriv(f_double, f_ad, x)` gives df/dx with either backend: Enzyme differentiates the first function,
  the Dual backend evaluates the second on a dual number. `fwd_grad` and `fwd_jacobian` do the same for several inputs
  and outputs (`lib/cofactor_ad.h`). Code that uses `std::` functions adds `#define std cofactor_dual_std` around the
  second include, as `templates/check/harness.cc` does.
- Reverse mode exists only with Enzyme. Guard it and declare the row where it cannot run, and name the row in
  `reverse_rows` of `target.ini` (section 4.4):

      if(cofactor::has_reverse_ad()) {rec("(2) AD reverse = forward", fabs(cofactor::rev_deriv(f, u) - dphi) / fabs(dphi), w);}
      ...
      if(!cofactor::has_reverse_ad()) {not_run("(2) AD reverse = forward", cofactor::no_reverse_reason());}

- Calling `__enzyme_fwddiff<double>((void *)f, x, dx, enzyme_const, c1, ...)` or `__enzyme_autodiff` directly is possible
  in a check that only ever runs with Enzyme; on the Dual backend such a harness stops at compile time with a message.
- `rec(name, error, where)` keeps the worst error per row name and where it happened. `relerr`/`relerr_s` give relative
  errors of vectors; NaN always counts as the worst value. `exclude(reason, where)` counts a record you could not check.
- If Enzyme cannot compile reverse mode for your function, cofactor rebuilds with `-DFWD_ONLY`: `has_reverse_ad()` is
  then false, and the report says so (exit 2, incomplete).
- Start with a "row 0" that shows the copied code behaves like the original: bitwise equality with outputs dumped from a
  real run (section 6) is the strong form. For checks on synthetic inputs, make the copied code see what the real build
  sees: `defines_from = {src}/Config.sh` (the code's macros) and `harness_optimize` (its optimisation flags); otherwise
  a macro or flag difference between harness and build goes unnoticed.

### 4.3 `bars.txt`: pass thresholds, written before the first run

```
# <threshold> [@config-tag] <row-name prefix>
0 0 copied code runs
1e-13 (1) force = (1/u) dphi/du
```

The longest matching prefix wins. A bar with `@tag` applies only to configs whose name matches `tag` on whole
`_`-separated tokens (or the full config name), and then its row must exist; a tag that matches no config of the check
is an error. The verdict cannot be switched off by accident:

- a bar whose row never appears is a failure (the check silently did not run);
- a row without a bar is a failure (`FAIL (no bar ...)`). A row that is deliberately only reported gets a line
  `info [@tag] <row-name prefix>` and is printed as `info (not judged)`;
- a line that is neither a bar, an `info` line, a `#` comment nor blank (for example `le-14 (1) ...` with a letter l)
  stops the run with `BARS ERROR` (exit 4), and so does a missing or empty bars file;
- a NaN or negative error value fails its row; a run in which no row was judged fails.

Do not loosen a bar after seeing results. Every run prints the sha256 of `bars.txt` and stores it with the results; if
the file differs from the previous run of the same check and config, the run prints `BARS CHANGED`, the previous
verdict and the changed lines. Write the reason for a change into `bars.txt` as a comment.

### 4.4 `target.ini`: steps and configs

```ini
[target]
description = softened gravity: force vs potential
spec = spec.py
harness = harness.cc
bars = bars.txt
harness_args = {cfg}

[config:default]
defines =

[config:planted_bug]
defines = PLANTED_BUG
expect = FAIL
expect_fail_rows =
    (1) force = (1/u) dphi/du
```

Each `[config:NAME]` is one compile-and-run; `defines` become `-D` flags for the harness and the copied code. Add
`expect = FAIL` for a config that must be caught, and name the rows that have to fail with `expect_fail_rows` (one
row-name prefix per indented line): the config is then "as expected" only if exactly these rows fail against their
bars. A check with rows that need reverse-mode AD names them with `reverse_rows`: on the Dual backend these rows are
`NOT RUN` and the run is reported as INCOMPLETE, as expected, with exit code 2. Section 8 lists every key.

### 4.5 Run it

```
cofactor extract softening -c default    # text only: see what gets copied (allowed anywhere)
cofactor run softening                   # all configs; or: cofactor submit softening
```

```
===== summary
  my_code/softening default                  PASS
  my_code/softening planted_bug              FAIL   (expected: fails on (1) force = (1/u) dphi/du)
cofactor run my_code/softening: 2/2 configs as expected
```

## 5. Reading the results

Each config writes `<work>/<project>/<check>/<source-tag>/<config>/` with `gen/` (the copied code), `extract.log`,
`compile.log`, `results.txt` and the manifest. `results.txt` has one line per row:

```
(1) force = (1/u) dphi/du                                                                    n=  4000 max_rel=2.162e+00  at planted_bug u=2.999625 | FAIL (bar 1e-13)
```

`n` is how often the row was evaluated, `max_rel` the worst value, `at` where it occurred (rerun exactly that input to
investigate), then the verdict. The last line summarises PASS/FAIL counts, exclusions and whether reverse mode ran.

Exit codes: 0 pass, 1 fail, 2 incomplete (a row was declared `NOT RUN`, typically a reverse-mode row on a forward-only
backend), 3 extraction error, 4 setup error (site file, bars file, compiler, work directory).
`cofactor compare OLD NEW` compares two results files row by row (useful after porting or refactoring a harness).

A failing row is a candidate, not yet a bug. First rule out the harness: does row 0 hold? Did the extraction copy the
right block? Does the check use the same inputs as the code (a missed overwrite elsewhere in the code is a classic)?
For a fix, a control arm with `X.variant` shows whether the suspected term is the whole story.

## 6. Checks on states from a real run

For routines whose inputs are hard to synthesise (a hydro face, a feedback event), dump the states from a real run:

1. Add a test-only dump hook to the code (a compile flag such as `TEST_..._DUMP_STATES` that writes the input and output
   structs at the call site). Keep it as `hook.patch` in the check, or commit the flag to the code.
2. In `target.ini`, a `build` recipe makes an isolated build copy with the hook, a `dump` recipe runs it, and
   `extract_from = build` copies the code from that build:

```ini
[target]
extract_from = build
build =
    rsync -a --exclude .git {src}/ {build}/
    cd {build} && patch -p1 < {target}/hook.patch && make -j {make_jobs}
dump =
    {mpirun} {build}/mycode {target}/run.params
dump_output = output/state_dump.bin
harness_flags = -I{build}/include
harness_args = {dumprun}/output/state_dump.bin {cfg}
```

3. Build without FMA contraction (`-ffp-contract=off`) so the harness reproduces the code bit for bit, and make row 0
   compare the harness with the dumped outputs before any derivative row counts.

`examples/gizmo/.cofactor/checks/mhd_face` is a complete example (GIZMO's MHD face, using `adapters/gizmo/build.sh`).

## 7. Site configuration (`~/.config/cofactor/site.ini`)

| section | key | meaning |
|---|---|---|
| `[toolchain]` | `prelude` | shell lines before every step (module loads, environment) |
| | `harness_prelude` | extra lines before compiling and running a harness (e.g. `module load clang/18`) |
| | `clang`, `enzyme_plugin` | compiler and `ClangEnzyme-<N>.so` |
| `[vars]` | any | machine placeholders for recipes (`make_jobs`, `mpirun`, `mpi_cflags`, ...); override project values |
| `[batch]` | `require_batch` | `yes`: compute steps only inside a batch job; use `cofactor submit` |
| | `job_env`, `submit`, `header` | batch variable that marks a job, submit command, job-script header lines |
| `[paths]` | `work` | where builds, dumps, extractions and results go |

The environment variable `COFACTOR_WORK` overrides `[paths] work` (and the built-in default `/tmp/cofactor-work`, which
is shared between users and concurrent runs): set it to give one run or one user a private work directory.

`cofactor submit` writes a job that runs frozen copies of cofactor and of the check, so editing either while the job
waits in the queue does not change what runs.

## 8. Reference

**CLI**: `init [-C DIR]`, `new NAME`, `check-env`, `list`, `extract|build|dump|harness CHECK -c CFG [-s SRC] [--accept]`,
`run|submit CHECK [-c CFG ...] [-s SRC] [--accept]`, `compare OLD NEW`. CHECK is a check name in the current project, a
directory containing `target.ini`, a name under `$COFACTOR_TARGETS`, or a shipped example (`examples/<project>/<check>`).

**`target.ini` keys** (in `[target]`, overridable per `[config:NAME]`; defaults from the project's `[defaults]`):
`description`, `spec`, `harness`, `bars`, `std` (C++ standard of the harness, default `c++14`), `extract_from`
(`src`|`build`), `default_src`, `build`, `build_timeout`, `build_output`, `dump`, `dump_timeout`, `dump_output`,
`harness_flags`, `harness_args`, `harness_timeout`, `defines`, `defines_from` (a Config.sh-style file, e.g.
`{build}/Config.sh`: its `NAME` / `NAME=VALUE` lines become `-D` flags, so the copied code sees the build's macros),
`harness_optimize` (default `-O2`; set it to the build's optimisation flags; `-ffp-contract=off` is always added),
`expect` (`PASS`|`FAIL`|`INCOMPLETE`), `expect_fail_rows` (with `expect = FAIL`: the row-name prefixes that must fail,
one per line; anything else that fails is unexpected), `reverse_rows` (the row-name prefixes of rows that need
reverse-mode AD, one per line; on a forward-only backend exactly these rows are `NOT RUN`, the expected outcome of a
config that expects `PASS` is `INCOMPLETE`, and `cofactor run` exits 2); `[vars]` adds placeholders.

**Placeholders** in recipes, `harness_flags`, `harness_args`: `{src}` `{build}` `{dumprun}` `{gen}` `{work}` `{target}`
`{project}` `{cfg}` `{cofactor}` `{lib}` `{plugin}` `{clang}`, every `[vars]` key (project < check < site), every key of
the config section; `{name:q}` gives the value's words shell-quoted. `${VAR}` is left to the shell; any other unknown
`{name}` is an error.

**`project.ini`**: `[project] name`, `[defaults]` (keys every check inherits), `[vars]`.

## 9. Troubleshooting

| symptom | cause and fix |
|---|---|
| `EXTRACTION ERROR: ... 0 matches` / `2 matches` | the marker moved or is not unique: pick a more specific marker |
| `EXTRACTION ERROR: ... N matches, need exactly 1 ([nth=0] line ...: inside '#ifdef X' ...)` | the function is defined more than once: make the regex specific or pick one with `nth` (section 4.1) |
| `EXTRACTION ERROR: ... parenthesis groups between the matched line and the body` | the regex matched a macro invocation, not a signature (the next function's body would be copied): match the real signature, or use `X.block` |
| `EXTRACTION ERROR: ... arms of the #if ... change the brace depth differently` | the end of the function depends on a macro: extract it with `X.block` and explicit markers |
| `target changed: <block>` | the source changed since the last run: review the change, rerun with `--accept` |
| `preprocessor repair ... spec expects ...` | the block starts or ends inside an `#if`: set `expect_dropped`/`expect_closed` |
| `full build failed ... retrying forward-only` | Enzyme could not build reverse mode; rows under `#ifndef FWD_ONLY` are skipped, exit 2 |
| harness compile error in copied code | missing types or macros: provide them in the harness before including `ext_*.h` (keep it minimal and say so in a comment), or use an adapter (`adapters/gizmo`, `adapters/arepo`) |
| `call to 'pow' is ambiguous` | another library overloads `pow`: write `std::pow(x, (double)n)` in the harness |
| `BARS ERROR: bars.txt:<n>: not a bar line` | a line of `bars.txt` is neither a bar, an `info` line nor a `#` comment (typo in the number, prose without `#`): fix the line; nothing is judged until then (exit 4) |
| `FAIL (no bar ...)` | the harness records a row that `bars.txt` does not cover: add a bar, or `info <row-name prefix>` if the row is only reported |
| `BARS CHANGED since the previous run` | `bars.txt` differs from the last run of this check and config; the previous verdict and the changed lines are shown. Not an error, but a loosened bar needs a written reason |
| `<-- UNEXPECTED: fails besides the expected rows` | a config with `expect = FAIL` fails on rows not named in `expect_fail_rows` |
| `INCOMPLETE   (expected on a forward-only backend ...)`, exit 2 | the rows named in `reverse_rows` need reverse-mode AD, which the Dual backend does not have. Everything else came out as expected; the full check needs Clang + Enzyme |
| `<-- UNEXPECTED: not run, and not declared in reverse_rows` | a row is `NOT RUN` for another reason than a missing reverse mode (a `not_run()` placeholder, a skipped branch): make it run, or, if it needs reverse mode, name it in `reverse_rows` |
| `'run' compiles or runs code, and the site file ... allows that only inside a batch job` | the site file sets `require_batch = yes`: use `cofactor submit` on a cluster; on a workstation set it to `no` or remove the site file |
| `the site file ... still contains placeholder paths` | `site.example.ini` was copied but not edited: edit every `/path/to/...`, or remove the file (none is needed on a workstation) |
| `__enzyme_fwddiff needs the Enzyme plugin` | the harness calls Enzyme directly but is compiled for the Dual backend: use `cofactor::fwd_deriv` and friends (section 4.2) |
| a row fails by exactly 1.0 or 2.0 | often a scale problem (dividing by something that is ~0, e.g. a vanishing momentum); check the magnitudes before suspecting the code |
