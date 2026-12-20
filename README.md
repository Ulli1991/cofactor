# cofactor

**cofactor is a linter for physics implementations: it checks the real code against the mathematics it is meant to
implement, using automatic differentiation.**

The intended use: you want to add a physical process to your code. You write down its equations, discretise them and
implement them. cofactor then checks directly whether the implementation is correct with respect to that discretisation:
is the force the derivative of the potential, the Jacobian of the implicit solver the derivative of its residual, the
adjoint the exact transpose of the operator, the booked energy change the change of the energy function along the code's
own rates, the flux invariant under a Galilean boost? It takes the code under test verbatim (never re-typed), runs it on
synthetic inputs or on states dumped from a real run, and compares what the code claims with
[Enzyme](https://enzyme.mit.edu) applied to the same code. Unlike a static linter it runs the code.

What it does not do: decide whether the equations describe the physics well, or how accurate the discretisation is. That
still needs physical tests and convergence studies. cofactor makes sure the code is the discretisation you wrote down.

No test problem is needed. cofactor runs the extracted functions on chosen inputs (or on states dumped from a short real
run, which only supplies inputs), not a simulation with a known answer such as a shock tube or a collapse. A direct test
tells you whether the discretised physics gives the right result; cofactor tells you whether the code is the
discretisation you meant, and it does so earlier and more precisely (which term, which line, which input), without
designing a test problem. Use both: check process A with cofactor while implementing it, then run the physical tests.

For now it is aimed at the GADGET/GIZMO/AREPO code family (GIZMO, GADGET-4, OpenGadget3, AREPO), where such pieces are
numerous and usually tested only end to end. The core is general: it works on any C/C++ code that clang compiles, and
wider coverage is possible.

![cofactor workflow and how a bug shows up](docs/figures/workflow.png)

Like `.clang-format` or `.clang-tidy`, a project keeps its own small setup in a `.cofactor/` directory; cofactor is the tool
that runs it.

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

## Quick start & walkthrough: catching a subtle non-symplectic integrator bug

```
export PATH=<cofactor>/bin:$PATH
cofactor check-env                                           # which compiler, which AD backend, which checks
cofactor run examples/kepler_symplectic/symplectic
```

On a laptop or workstation nothing else is needed: without a site file cofactor uses the host compiler and, where no
Enzyme plugin is configured, the forward-mode Dual backend (see below). A cluster with modules, an Enzyme plugin and a
batch system is described once in a site file; then `cofactor submit ...` replaces `cofactor run ...`:

    mkdir -p ~/.config/cofactor && cp <cofactor>/site.example.ini ~/.config/cofactor/site.ini    # then edit every path in it

In [`examples/kepler_symplectic/integrator.h`](examples/kepler_symplectic/integrator.h), a softened 2-body kick-drift-kick (`kdk_step`) routine claims three exact discretisation identities:
1. **Conservative force:** $\mathbf{a}(\mathbf{r}) = -\nabla \Phi(\mathbf{r})$ for Plummer-softened gravity.
2. **Symplectic phase-space map:** $M^T J M = J$ to round-off, where $M = \partial(\mathbf{r}_1, \mathbf{v}_1)/\partial(\mathbf{r}_0, \mathbf{v}_0)$ is differentiated directly through `kdk_step` by AD.
3. **Angular momentum:** $\mathbf{r}_1 \times \mathbf{v}_1 = \mathbf{r}_0 \times \mathbf{v}_0$ to round-off (central force).

Under `planted_bug`, the closing kick evaluates gravity at the predicted position $\mathbf{r}_0 + \Delta t\,\mathbf{v}_0$ instead of $\mathbf{r}_1$ (the $\tfrac{1}{2}\Delta t^2\,\mathbf{a}_0$ is missing). The scheme stays second-order accurate, so a convergence test passes (measured order 2.00 for both the clean and the bugged step), whereas `cofactor` shows the broken identities on a single call:

```
0 finite primal step                                                                         n=     6 max_rel=0.000e+00  at state=0 dt=0.05 | PASS (bar 1e-14)
(a) conservative force: a(r) = -dPhi/dr (AD)                                                 n=     6 max_rel=1.321e-16  at state=2 dt=0.05 | PASS (bar 1e-14)
(b) symplectic Jacobian: M^T J M = J (AD 6x6 phase-space map)                                n=     6 max_rel=1.821e+00  at state=1 dt=0.20 | FAIL (bar 1e-14)
(c) angular momentum conserved: r1 x v1 = r0 x v0                                            n=     6 max_rel=2.146e-01  at state=1 dt=0.20 | FAIL (bar 1e-14)
===== summary
  kepler_symplectic/symplectic clean                    PASS
  kepler_symplectic/symplectic planted_bug              FAIL   (expected: fails on (b) symplectic Jacobian; (c) angular momentum conserved)
cofactor run kepler_symplectic/symplectic: 2/2 configs as expected
```

(The rows are those of `planted_bug`; the round-off digits of row (a) depend on the machine.)

Expected summary across both configurations: `clean` **PASS**, `planted_bug` **FAIL** (and `examples/c_cooling/cooling` provides a minimal plain-C Newton Jacobian check).

For your own code: `cofactor init` at the project root, `cofactor new <check>`, edit the four files, `cofactor run <check>`. For C++17/20 Kokkos kernels (`KOKKOS_INLINE_FUNCTION`, `Kokkos::min/max/sqrt`), include [`lib/cofactor_kokkos.h`](lib/cofactor_kokkos.h) in `harness.cc` to differentiate host-side kernels without linking Kokkos.

## Without Enzyme: the Dual backend
Where no Enzyme plugin is configured (or the compiler is AppleClang), `ad_backend = auto` falls back to forward-mode dual
numbers ([`lib/cofactor_dual.h`](lib/cofactor_dual.h)): the harness includes the copied code a second time with `double`
re-typed to `cofactor::Dual`. This is a convenience for laptops and has limits that the Enzyme build does not have:
- the differentiated code is a re-typed second compile of the copied text, not the binary that is checked in row 0. For
  every operation the header overloads, the primal value is bitwise that of the double code and the derivative agrees
  with an independent reference to a few ulp; `tests/test_dual.cc` checks both, operation by operation. Nothing compares
  the primal of the Dual copy with the double copy at run time;
- forward mode only: rows that need reverse mode are declared `not_run(...)`, print `NOT RUN` and make the run
  INCOMPLETE (exit 2), never PASS. A check names these rows in `reverse_rows`; the summary then reports the config as
  `INCOMPLETE (expected on a forward-only backend ...)` and anything else that is missing or failing as unexpected;
- code that does not survive the re-typing does not compile: unions with `double` members, `long double`, a cast to
  `float` (it would drop the derivative), `lgamma`/`tgamma`, and any function the header does not overload. Integer
  casts such as `(int)(x * n)` for table lookups work;
- two things compile and are wrong: `memcpy` or pointer casts between `double` arrays and re-typed arrays (a `Dual` is two
  doubles), and `printf("%g", x)` of a re-typed value. Checks on such code set `dual_ad = no` and need Enzyme.

Results meant for a paper or a pull request should come from the Enzyme build.

## What a run does
1. **build** (optional recipe): an isolated build copy, e.g. with a test-only hook that dumps raw states from a real run;
2. **dump** (optional recipe): the run that writes those states;
3. **extract**: `spec.py` copies functions/blocks verbatim. A missing or duplicated marker, an unbalanced function, or a
   block that changed since the last run stops here (exit 3) until reviewed (`--accept`);
4. **harness**: compiled with clang + Enzyme (`-ffp-contract=off`); row 0 shows the harness reproduces the code, then the
   derivative/identity rows; if Enzyme's reverse mode fails to compile, the forward-only build runs and the report says
   `REVERSE SKIPPED`; rows the build cannot evaluate are declared with `not_run()` and reported as `NOT RUN`;
5. **report**: every row with its worst value and where it occurred, PASS/FAIL against `bars.txt`, exclusions counted.
   Exit 0 pass, 1 fail, 2 incomplete, 3 extraction error, 4 setup error.

On clusters, compute steps can be restricted to batch jobs (`require_batch` in the site file); `cofactor submit` writes and
submits the job, which runs frozen copies of cofactor and of the check.

## Documentation
- [docs/USAGE.md](docs/USAGE.md): **how to use it**: first run, setting up a project, writing a check step by step,
  reading results, checks on states from real runs, configuration reference, troubleshooting
- [docs/INSTALL.md](docs/INSTALL.md): clang + Enzyme, site configuration, smoke test
- [docs/WRITING_A_CHECK.md](docs/WRITING_A_CHECK.md): the four files, the rules, kinds of checks, Enzyme tips
- [docs/HYDRO_CODES.md](docs/HYDRO_CODES.md): using cofactor with large hydro codes (GIZMO, AREPO, ...) and what for

## Examples
| project | check | shows |
|---|---|---|
| `examples/kepler_symplectic` | `symplectic` | softened 2-body KDK integrator: $\mathbf{a} = -\nabla\Phi$, 6x6 symplectic Jacobian $M^T J M = J$, angular momentum conservation, and a planted second-order but non-symplectic kick bug |
| `examples/c_cooling` | `cooling` | minimal plain-C check: hand `dLambda/dT` and implicit Newton `dR/dT` vs Enzyme |
| `examples/gizmo` | `kernel` / `gravity_kernel` | real GIZMO SPH & gravity kernels (`mesh/kernel.h`): `dwk`, force/tidal/`dphi_dh`, Poisson consistency across all kernel shapes x dimensions |
| `examples/gizmo` | `stella_cloud_wind_fb` | Stella molecular-cloud wind/SN coupling (`mechanical_fb_functions.h` + `mechanical_fb_cell_energy.h`): balanced mass-kernel shares, 32-slot metal & Type-Ia conservation, AD energy-rate & cold-ejecta invariance (`clean` PASS, double-dilution `planted_bug` FAIL) |
| `examples/gizmo` | `mhd_face` | a large code end to end: hook, no-FMA build, dump run, bitwise replay of the MHD face, adjoints, energy bookings, Galilean invariance |

The GIZMO setup is run against a GIZMO source tree: `cofactor run examples/gizmo/kernel -s <gizmo>`.

## Tests
cofactor's own regression tests (extractor rules, manifest, CLI, check/report library incl. NaN, missing rows, exit codes)
need no Enzyme: `bash tests/run_tests.sh`. They run on every push (GitHub Actions).

## Status
Early. Tested with clang/LLVM 18.1.8 and Enzyme `b1d93d0b` on Linux with Slurm. C/C++ code; Fortran via flang untested.

## License
BSD 3-Clause, see [LICENSE](LICENSE). Enzyme and LLVM are separate projects under their own licenses; cofactor only loads the Enzyme plugin.
