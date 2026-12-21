# cofactor

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25493424.svg)](https://doi.org/10.5281/zenodo.25493424)

cofactor runs pieces of a numerical C/C++ code on chosen inputs and compares what the code claims about itself with
automatic differentiation (AD) of the same code: a hand-coded Jacobian against the derivative of the function it
belongs to, a pair flux against its mirror image, a booked energy change against the gradient of the energy function.

A PASS means: the code satisfies the identities and derivative relations you declared, at the inputs tried, to
round-off. It does not show that the code is the discretisation you intended, and it says nothing about accuracy. In an
audit of this tool, integrators with wrong coefficients passed every row of the shipped examples; the first example
below now ships such a case on purpose.

## What a run gives

`cofactor run examples/euler1d/claims` checks a 280-line finite-volume Euler solver, first as written and then once for
each of eight planted bugs. Each entry is the largest relative deviation over all inputs of the row. The bar is 1e-12
for every row and was fixed before the first run.

| row | clean code | with the planted bug of that kind | the planted bug |
|---|---|---|---|
| (1a) hand-coded flux Jacobian = AD | 6.5e-14 | 2.0e-8 | one coefficient wrong in the eighth digit |
| (2a) pair flux antisymmetric | 0 | 5.2e+3 | one-sided signal speed |
| (2b) step conserves mass, momentum, energy | 2.4e-17 | 4.0e-3 | the same bug |
| (3) consistency F(U,U) = f(U) | 3.5e-15 | 4.0e-1 | adiabatic index typed as 1.4 |
| (4) Galilean invariance of the step (AD) | 2.3e-16 | 2.6e-1 | signal speed in the lab frame |
| (5) booked energy change = dE/dU . dU (AD) | 2.1e-16 | 7.0e-1 | factor 1/2 missing |
| (6) hand-coded Newton Jacobian = AD | 6.4e-16 | 2.2e+2 | chain-rule factor missing |
| (7a) adjoint identity <Dq, g> = <q, D^T g> | 2.6e-16 | 5.1e-1 | wrong spacing in the last cell |
| (7b) hand-coded adjoint = transposed AD Jacobian | 0 | 9.6e-1 | the same bug |
| all rows | pass | pass | predictor advances by dt instead of dt/2 |

Each planted bug fails the rows of its kind and no others. The bug in the last line passes all rows: it lowers the
order of accuracy from 2.15 to 1.00, and no declared identity states what the predictor should be. A convergence test
finds it at once. Of the other planted bugs, a convergence test with the standard settings (adiabatic index 1.4,
fixed mesh) finds none: the measured order is 2.149 with and without each of them. Measured on 2026-12-20 with the
dual-number backend on one laptop. The full tables, the scripts and the conditions are in
[examples/euler1d](examples/euler1d/README.md).

![largest relative deviation of every row, sorted, for the example and for the GIZMO gravity kernels](docs/figures/rows.png)

Every point is one row of a report: 110 rows of the example above and 93 rows of the check of GIZMO's softened-gravity
kernels, before and after the fixes listed under "Bugs found in production code". Rows that are exactly zero are drawn
at 1e-17. The data are in `docs/figures/rows.tsv`, the script is `docs/figures/make_rows_figure.py`.

## Bugs found in production code

All four are in the softened-gravity and SPH kernels of [GIZMO](https://github.com/pfhopkins/gizmo)
(`src/mesh/kernel.h`) and were found by the shipped check `examples/gizmo/gravity_kernel`. The values in the table were
reproduced on 2026-12-20 with the dual backend on `kernel.h` of the public commit `ee64090f3`, the last one before
the fixes.

| bug | row that caught it | value (bar 1e-12) | reference | state |
|---|---|---|---|---|
| Wendland C6 kernel: softened potential four times too large, so the kernel radius was four times the requested softening | (g1) force = (1/u) dphi/du; (g5) potential at the kernel edge | 0.75; 3.0 | [issue 178](https://github.com/pfhopkins/gizmo/issues/178) | confirmed and fixed by the maintainer, [`7cbf4f99d`](https://github.com/pfhopkins/gizmo/commit/7cbf4f99dd8d5af6a2bf4b5e6bc1b0cc3753d553) |
| Kernels 4 and 5: the SPH kernel bodies were swapped against the gravity kernels | (g4) Poisson equation of force and SPH kernel | 0.24; 0.32 | [issue 179](https://github.com/pfhopkins/gizmo/issues/179), item 1 | confirmed and fixed, [`97ae895d0`](https://github.com/pfhopkins/gizmo/commit/97ae895d0d7e01ca9dd01382ce92c7e2f7e0df6d) |
| Cubic spline gravity: decimal constants truncated to 12 digits | (g1) force = (1/u) dphi/du; (g5) values at the kernel edge | 3.0e-12; 1.0e-12 | [issue 179](https://github.com/pfhopkins/gizmo/issues/179), item 2 | confirmed and fixed, [`2f0a3e160`](https://github.com/pfhopkins/gizmo/commit/2f0a3e160216f9f38f29342452a42c31f5e04adf) |
| Kernel 8: wrong constant in the outer branch of the tidal term | (g2) tidal term = -(1/u) d(force)/du; (g5); (g6) continuity at the joint | 4.8; 4.8; 1.5 | [pull request 285](https://github.com/pfhopkins/gizmo/pull/285) | open on 2026-12-20 |

Notes that belong to this table:

- The third entry is physically negligible, as the report itself says. It is listed because it is an error of 3e-12,
  which a finite-difference check cannot resolve.
- The first, second and fourth are errors of order one. A finite-difference check of a few lines finds them as well.
  What the tool contributed is that the check existed for all nine kernels.
- The kernel 8 bug was found by running the shipped example unchanged. Until then the example listed kernel 8 as
  expected to pass.
- With a single bar of 1e-12, 8 of the 93 rows stay above it after the fixes, at 3e-12 to 7e-10, all close to the
  kernel edge u = 1 (row (g3) for six kernels, rows (g1) and (g2) for kernel 9). These are rounding and not bugs: the
  hand-coded side alone, without AD, already exceeds 1e-12 there. The example therefore carries one bar per kernel,
  taken from a computed bound on the rounding error (`error_estimate.cc` next to the harness). With these bars the
  check reports 9 of 9 configs as expected on GIZMO cfb162cdf, with kernel 8 as an expected failure until the fix
  is merged upstream.
- Two other shipped GIZMO checks (`stella_cloud_wind_fb`, `mhd_face`) are not listed. There is no public record that
  they found a bug.

## What it cannot do

- It checks the code against itself. If the flux and its hand-coded Jacobian are both derived from the same wrong
  formula, the row passes.
- It checks the inputs you give it. AD follows the branch that was taken, so a clamp, a table edge or a limiter switch
  that the inputs do not reach is not tested.
- The code under test is a text copy of your functions, compiled as C++ inside a harness with macros and flags that
  you set. It is not the production binary. C code is compiled as C++. A harness that reproduces dumped states of a
  real run bit for bit closes that gap; of the shipped examples only `mhd_face` does that.
- It does not replace convergence tests or physical test problems.

## When finite differences are enough

Measured in the same example (`examples/euler1d/studies`), on the flux Jacobian of 2000 states:

- A central difference with a tuned step agrees with the hand-coded Jacobian to 2.8e-10 in the maximum norm, a forward
  difference to 7.9e-8, AD with dual numbers to 7.2e-16. The planted bugs above, except the smallest, are errors
  between 4e-3 and 5e+3, far above all three floors, and four of the rows that catch them use no derivative at all.
  A finite-difference check can include the original file directly and needs no extraction and no second compile.
- The smallest one (2.0e-8 in one coefficient) is invisible to forward differences. Central differences see it on
  states with Mach number above 0.1, a factor 70 above their floor. They do not see it at lower Mach number, where the
  affected entry is small against the round-off of the difference quotient. AD sees it at every state, a factor 2.4e6
  above its floor.
- Forward-mode AD is not faster than finite differences. A full Jacobian of one time step with 1536 inputs took 85 ms
  by forward differences (1537 evaluations), 160 ms by central differences (3072 evaluations) and 174 ms by dual
  numbers (1536 passes). Reverse mode computes the gradient of one scalar output in one sweep instead of one pass per
  input. That needs Enzyme and was not measured for this release.

AD is the better reference where an error is below about 1e-10 relative, where it sits in a small entry, or where no
single step size suits all inputs. Elsewhere a finite-difference check of twenty lines does the job.

## Install

```
pip install git+https://github.com/Ulli1991/cofactor        # or, in a checkout: pip install .
cofactor check-env
cofactor run examples/euler1d/claims
```

pip installs the Python driver, the C++ headers, the check templates and the examples. It does not install a compiler
and it does not install Enzyme. You need:

- Python 3.8 or newer (tested: 3.9 from a checkout, 3.14 installed), and `bash`;
- a C++ compiler with C++17 support on the PATH, `clang++` or `g++`. Without a site file the driver calls `clang++`
  if it exists and `g++` otherwise. The shipped examples compile as C++14; `lib/cofactor_kokkos.h` needs C++17. This is enough for forward-mode checks: without Enzyme, cofactor differentiates with dual numbers
  (`lib/cofactor_dual.h`). Tested for this release: Apple clang 17 on an Intel Mac;
- for reverse-mode rows and for code that does not survive the re-typing to dual numbers: clang with the
  [Enzyme](https://enzyme.mit.edu) plugin of the same LLVM version, see [docs/INSTALL.md](docs/INSTALL.md). No
  Enzyme build was run for this release.

## Quick start

From a checkout, with nothing installed (`<cofactor>` is the directory of the clone):

```
export PATH=<cofactor>/bin:$PATH
cofactor check-env
cofactor run examples/kepler_symplectic/symplectic
cofactor run examples/euler1d/claims
```

The first run is the smallest example, a softened two-body kick-drift-kick step with one planted bug. It takes a few
seconds and ends with `2/2 configs as expected`. Its rows (a) to (c) for the planted bug, from `results.txt`:

```
(a) conservative force: a(r) = -dPhi/dr (AD)                                                 n=     6 max_rel=1.321e-16  at state=2 dt=0.05 | PASS (bar 1e-14)
(b) symplectic Jacobian: M^T J M = J (AD 6x6 phase-space map)                                n=     6 max_rel=1.821e+00  at state=1 dt=0.20 | FAIL (bar 1e-14)
(c) angular momentum conserved: r1 x v1 = r0 x v0                                            n=     6 max_rel=2.146e-01  at state=1 dt=0.20 | FAIL (bar 1e-14)
```

The round-off digits of row (a) depend on the machine. The second run is the example of the table at the top and ends
with `10/10 configs as expected`.

A site file is optional on a workstation. A cluster with modules, an Enzyme plugin and a batch system is described
once in a site file, see [docs/INSTALL.md](docs/INSTALL.md); `cofactor submit` then replaces `cofactor run`.

## A check in your own code

Like `.clang-format`, a project keeps its checks in a `.cofactor/` directory:

```
my_code/
  src/...
  .cofactor/
    project.ini                 shared defaults and placeholders
    checks/
      flux_jacobian/
        target.ini              steps (build, dump, extract, harness) and configs
        spec.py                 what to copy from the source, by unique text markers
        harness.cc              calls the copied code, records check rows
        bars.txt                pass thresholds, fixed before the first run
```

`cofactor init` at the project root, `cofactor new <check>`, edit the four files, `cofactor run <check>`.
A run has these steps:

1. **build** and **dump** (optional recipes): an isolated build of the code with a test-only hook that writes raw
   states from a real run.
2. **extract**: `spec.py` copies blocks or functions as text. A block is copied unchanged. For a function you type
   the signature that replaces the original one. A missing or duplicated block marker, or a copied text that differs
   from the previous run, stops the run (exit 3) until you rerun with `--accept`.
3. **harness**: compiled with `-ffp-contract=off`, with Enzyme or with dual numbers. Rows that the build cannot
   evaluate are declared with `not_run()` and reported as `NOT RUN`.
4. **report**: every row with its worst value and the input where it occurred, PASS or FAIL against `bars.txt`.
   Exit 0 pass, 1 fail, 2 incomplete, 3 extraction error, 4 setup error.

On clusters, compute steps can be restricted to batch jobs (`require_batch` in the site file). `cofactor submit` writes
and submits the job.

## Without Enzyme: the dual backend

Where no Enzyme plugin is configured, or the compiler is AppleClang, the harness includes the copied code a second
time with `double` re-typed to `cofactor::Dual`. Limits:

- forward mode only. A check declares the rows that need reverse mode with `reverse_rows` in its `target.ini`. Such
  a row is `NOT RUN`, and the run is then INCOMPLETE (exit 2), never PASS. INCOMPLETE counts as expected for a config
  whose only missing rows are the declared ones;
- a `(float)` or `(double)` cast of a re-typed value is a compile error, because it would drop the derivative
  without a trace. Integer casts are allowed;
- the differentiated code is a second compile of the copied text. `examples/euler1d` compares its values with the
  double code bit for bit in row 0; the other examples do not;
- code with unions or `long double` does not compile after the re-typing, and `memcpy` between a `double` array and a
  re-typed array compiles and gives wrong values. Such a check sets `dual_ad = no` and needs Enzyme.

## Examples

Status on the dual backend, Apple clang 17, 2026-12-20, unless stated otherwise.

| example | what it checks | status |
|---|---|---|
| `examples/euler1d/claims` | one row for each kind of claim on a 1D Euler solver, eight planted bugs, one forward-only config | 10/10 configs as expected |
| `examples/kepler_symplectic/symplectic` | softened two-body kick-drift-kick step: force from potential, symplectic Jacobian, angular momentum | clean PASS, planted bug FAIL |
| `examples/c_cooling/cooling` | hand-coded derivative and Newton Jacobian of a tabulated cooling function | planted bug FAIL; clean INCOMPLETE on a forward-only backend, as expected, because one row needs reverse mode (2 of 2 configs as expected, exit code 2) |
| `examples/gizmo/gravity_kernel` | GIZMO `kernel_gravity`: force, tidal term and dphi/dh against AD of the potential, Poisson, continuity | needs a GIZMO tree (`-s <tree>`); found the bugs below; see the note under the table there |
| `examples/gizmo/kernel` | GIZMO SPH kernels: `dwk` against AD | needs a GIZMO tree; all 27 configs INCOMPLETE without reverse mode (run of 2026-12-19) |
| `examples/gizmo/stella_cloud_wind_fb` | feedback deposition kernels of a GIZMO development branch | needs that branch; the harness re-types the calling code; not run for this release |
| `examples/gizmo/mhd_face` | MHD face flux on states dumped from a run, bitwise replay | needs a cluster, a GIZMO build and Enzyme; not run for this release |

## Documentation

- [docs/USAGE.md](docs/USAGE.md): first run, setting up a project, writing a check, reading results, configuration
- [docs/INSTALL.md](docs/INSTALL.md): installation, clang and Enzyme, site configuration
- [docs/WRITING_A_CHECK.md](docs/WRITING_A_CHECK.md): the four files and the rules
- [docs/HYDRO_CODES.md](docs/HYDRO_CODES.md): use with large hydrodynamics codes

## Tests

`bash tests/run_tests.sh` runs cofactor's own regression tests (extractor, manifest, command line, report library).
They need no Enzyme and passed on 2026-12-20 on the machine named above.

## Status and citation

Version 0.1.0, first public release, see [CHANGELOG.md](CHANGELOG.md). The Enzyme path was last used with clang/LLVM
18.1.8 and Enzyme `b1d93d0b` on Linux with Slurm; no log of those runs is part of this repository. To cite cofactor,
use [CITATION.cff](CITATION.cff).

## License

BSD 3-Clause, see [LICENSE](LICENSE). Enzyme and LLVM are separate projects under their own licenses. cofactor only
loads the Enzyme plugin.
