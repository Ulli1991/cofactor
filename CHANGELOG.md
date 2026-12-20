# Changelog

## 0.1.0 (not yet released)

First public release.

- Command-line driver `cofactor`: `init`, `new`, `list`, `check-env`, `run`, `submit`, `extract`, `compare`.
- Extraction of blocks and functions from C/C++ sources by text markers, with a manifest that stops a run when the
  copied text changes.
- Report library for harnesses: rows, bars fixed in `bars.txt`, rows declared as not run, exit codes for pass, fail,
  incomplete, extraction error and setup error.
- Two AD backends: Enzyme (clang plugin, forward and reverse mode) and dual numbers (`lib/cofactor_dual.h`, forward
  mode only, any C++17 compiler).
- Installable with pip (`pyproject.toml`). The package holds the driver, the headers, the templates and the examples.
  It does not install a compiler or Enzyme.
- Lead example `examples/euler1d`: a 1D finite-volume Euler solver with one row for each kind of claim, eight planted
  bugs, and three measurements (convergence order, finite differences against AD, cost of a full Jacobian).
- Further examples: `kepler_symplectic`, `c_cooling`, and four checks of GIZMO sources.
- Figure `docs/figures/rows.png`, drawn from result rows by a script in the repository.

Known limits of this release:

- Tested for this release only with the dual backend (Apple clang 17, x86_64). The Enzyme path was not run.
- `examples/c_cooling` reports INCOMPLETE on the dual backend, as its `target.ini` now expects for a forward-only
  backend, because one row needs reverse mode. `cofactor run` then exits with code 2.
- `examples/gizmo/mhd_face` and `examples/gizmo/stella_cloud_wind_fb` need sources and a cluster setup that are not
  part of this repository and were not run for this release.
