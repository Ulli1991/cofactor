# euler1d: one check for each kind of claim

`euler1d.h` is a small finite-volume solver for the 1D Euler equations, about 280 lines of plain C++: limited slopes of
the primitive variables, a half-step predictor that uses a hand-coded flux Jacobian, a Rusanov flux evaluated in the
frame of a moving face, an implicit cooling term solved by Newton iteration, and a gradient operator with a hand-coded
adjoint. It is second order on smooth flow (measured below). The check in `.cofactor/checks/claims` has one or two rows
for each kind of claim cofactor can check, and one planted bug for each kind.

```
cofactor run examples/euler1d/claims        # the check: clean code and every planted bug
bash examples/euler1d/run_all.sh            # from a checkout: the check and the three measurements below
```

The check took 25 s and 45 s in two timed runs, the measurements alone 35 s, and `run_all.sh` 110 s in one run on
the busy machine. Nearly all of it is compile time: ten configs at about 3 s each, and ten small programs for the
measurements.

All numbers on this page were measured on 2026-12-20 on one laptop (Intel Core i9-9980HK, Apple clang 17, `-O2
-ffp-contract=off`) with the dual-number backend. Nothing here was run with Enzyme.

## The rows

| row | claim | how it is checked | clean code |
|---|---|---|---|
| 0 | the AD copy computes the same values as the double code | bitwise comparison, 2040 records | 0 |
| (1a) | hand-coded flux Jacobian = dF/dU | forward-mode AD of `euler_flux`, every entry relative to itself, 2000 states | 6.5e-14 |
| (1b) | hand-coded (dU/dW) dW | forward-mode AD of `prim_to_cons`, 2000 states | 4.4e-16 |
| (2a) | pair flux antisymmetric, F(i,j,n) = -F(j,i,-n) | both calls, 2000 pairs | 0 |
| (2b) | a step conserves mass, momentum, energy | sum over a periodic mesh of 24 cells, 40 meshes | 2.4e-17 |
| (3) | consistency, F(U,U,n) = n (f(U) - w U) | against `euler_flux`, 2000 states | 3.5e-15 |
| (4) | Galilean invariance of the step | AD derivative with respect to the boost velocity, 40 meshes | 2.3e-16 |
| (5) | booked thermal energy change = (de/dU) . dU | AD gradient of `thermal_energy` along the step's own dU, 960 cells | 2.1e-16 |
| (6) | hand-coded Newton Jacobian dR/de of the implicit cooling step | forward-mode AD of the residual, 2000 inputs | 6.4e-16 |
| (7a) | adjoint identity, <D q, g> = <q, D^T g> | both sides, 20 meshes of 48 cells | 2.6e-16 |
| (7b) | hand-coded adjoint D^T | transpose of the forward-mode AD Jacobian of D | 0 |
| (7c) | hand-coded adjoint D^T | reverse-mode gradient of <g, D q> | not run (needs reverse mode) |

The last column is the largest relative deviation over all records. Every bar is 1e-12 (row 0: exactly 0). The bars were
written into `bars.txt` before the first run and have not been changed. The inputs are pseudo-random with a fixed
seed: density and pressure over six decades, Mach number from 1e-3 to 10. A PASS is a statement about these inputs.

## The planted bugs

Each config compiles one `#ifdef BUG_...` block of `euler1d.h`.

| config | the bug | rows that fail | value | what the convergence test shows |
|---|---|---|---|---|
| `jacobian_eighth_digit` | one Jacobian coefficient is 0.49999999 instead of 0.5 | (1a) | 2.0e-8 | order 2.15, errors equal to the clean code in all five digits printed |
| `one_sided_signal_speed` | signal speed of the cell itself, not the larger one of the pair | (2a), (2b) | 5.2e+3, 4.0e-3 | order 2.15; in a shock tube the total mass changes by 2.3e-3 |
| `hardcoded_gamma` | adiabatic index typed as 1.4 in the face flux | (3) | 4.0e-1 | order 2.15 with gamma = 1.4; no convergence with gamma = 5/3 |
| `lab_frame_signal_speed` | gas velocity in the lab frame, not relative to the face | (4) | 2.6e-1 | identical on a fixed mesh; order 2.03 on a moving mesh |
| `booking_kinetic_term` | factor 1/2 missing in the booked kinetic term | (5) | 7.0e-1 | no effect, the booking is a diagnostic |
| `newton_jacobian` | chain-rule factor missing in dR/de | (6) | 2.2e+2 | same error and order 1.00; 2584 Newton iterations instead of 1536 |
| `adjoint_boundary` | wrong spacing in the last cell of D^T | (7a), (7b) | 5.1e-1, 9.6e-1 | not part of the time step |
| `undetected_predictor` | predictor advances by dt instead of dt/2 | none | | order 1.00 instead of 2.15 |
| `reverse_on_fallback` | none | none, (7c) is NOT RUN | | |

Every planted bug fails the rows of its own kind and no others. `undetected_predictor` passes all rows, and the run
expects that: no row states what the predictor should be. A check of declared identities cannot see a scheme that is
wrong but consistent with itself. The convergence test sees it at once.

`reverse_on_fallback` forces the forward-only dual backend, declares row (7c) as not run and expects the verdict
INCOMPLETE. It shows how a forward-only build reports a row that needs reverse mode. The Enzyme path of row (7c) was
not run for this release.

Expected summary: `10/10 configs as expected`, exit code 0.

## Measurement 1: what a convergence test sees

`studies/convergence.cc` runs an isentropic simple wave (exact solution, t = 0.2, before the shock forms) on 32 to 1024
cells and measures the L1 error of the density. The entries are the measured order between 512 and 1024 cells.

| code | gamma = 1.4, fixed mesh | gamma = 5/3, fixed mesh | gamma = 1.4, mesh velocity 1 |
|---|---|---|---|
| clean | 2.149 | 2.144 | 2.152 |
| `jacobian_eighth_digit` | 2.149 | 2.144 | 2.152 |
| `one_sided_signal_speed` | 2.149 | 2.143 | 2.152 |
| `hardcoded_gamma` | 2.149 | -0.002 | 2.152 |
| `lab_frame_signal_speed` | 2.149 | 2.144 | 2.031 |
| `undetected_predictor` | 0.998 | 0.998 | 1.270 |

`jacobian_eighth_digit` and `one_sided_signal_speed` leave the order unchanged to 0.001 in every column, and
`lab_frame_signal_speed` stays second order. `booking_kinetic_term`, `newton_jacobian` and `adjoint_boundary` do not
change the solution of this test at all. `hardcoded_gamma` is caught only if the test uses an adiabatic index other
than 1.4. The bug that no cofactor row sees is the one this test catches in every column. The two kinds of test cover
different errors.

## Measurement 2: finite differences against AD

`studies/fd_floor.cc` asks whether a finite-difference check could have found `jacobian_eighth_digit`, a relative error
of 2.0e-8 in one coefficient. It computes the flux Jacobian of 2000 states by forward and central differences with
relative steps from 1e-1 to 1e-13 and compares with the clean and with the bugged hand-coded Jacobian. The floor is
the smallest deviation that any step reaches on the clean code. A check needs a tolerance above its floor.

| measure | forward differences, floor | central differences, floor | AD, clean code | AD, bugged code |
|---|---|---|---|---|
| every entry relative to itself, all states | 6.9e-4 | 2.3e-6 | 8.5e-15 | 2.0e-8 |
| maximum norm, all states | 7.9e-8 | 2.8e-10 | 7.2e-16 | 2.0e-8 |
| maximum norm, Mach 0.01 to 0.1 | 3.4e-8 | 1.2e-10 | 2.6e-16 | 8.7e-11 |

What this shows, and what it does not:

- Forward differences do not see the bug in any measure or at any step. The bugged and the clean Jacobian give the same
  deviation to three digits.
- Central differences do not see it over the whole sample when every entry is compared relative to itself. The
  affected entry is proportional to the square of the velocity, and at low Mach number the round-off of the difference
  quotient is larger than the entry's error.
- Central differences do see it in the maximum norm on states with Mach number above 0.1, with the step tuned to 1e-5
  or 1e-6: the bugged Jacobian then deviates by 2.0e-8 against a floor of 2.8e-10, a factor 70. Entry by entry they
  see it on states with Mach number between 0.1 and 1, by a factor 21. So a well-tuned central-difference check with
  a tolerance near 1e-9 would have found this bug on those states.
- AD separates the bugged from the clean code by a factor 2.4e6 in the entry-by-entry measure, with no step size to
  choose.

A central difference with a tuned step reaches about 1e-10 on this function. AD is needed for errors below that, or
for errors in entries that are small against the others. For larger errors a finite-difference check is enough.

## Measurement 3: cost of a full Jacobian

`studies/jacobian_cost.cc` computes the Jacobian of one time step, 3 N outputs with respect to 3 N inputs.

| cells | inputs | one step | forward differences | central differences | forward-mode AD (dual numbers) |
|---|---|---|---|---|---|
| 8 | 24 | 0.66 us | 25 evaluations, 0.020 ms | 48 evaluations, 0.037 ms | 24 passes, 0.044 ms |
| 64 | 192 | 5.2 us | 193 evaluations, 1.01 ms | 384 evaluations, 1.92 ms | 192 passes, 2.02 ms |
| 512 | 1536 | 46 us | 1537 evaluations, 85 ms | 3072 evaluations, 160 ms | 1536 passes, 174 ms |

Forward-mode AD with dual numbers is not faster than finite differences here. It needs one pass per input, as forward
differences need one evaluation per input, and each pass costs about twice an evaluation of the step. Its time is 2.0
to 2.2 times that of forward differences and 1.0 to 1.2 times that of central differences at every size. The time of
all three grows with the square of the number of cells.

What the dual numbers buy at that cost is accuracy without a step size. The script also prints how far each
finite-difference Jacobian is from the AD Jacobian (maximum norm). With the fixed relative steps of the timing (1e-7
forward, 1e-5 central) the deviation is 2e-7 and 6e-10 at 8 cells and grows to 5e-4 and 5e-2 at 512 cells. With the
best step for each size it is 7e-8 and 3e-10 at 8 cells and 5e-6 and 5e-8 at 512 cells. The best step moves with the
resolution, from 1e-8 to 1e-9 (forward) and from 1e-6 to 1e-8 (central).

Reverse mode would change the count, not the accuracy: the gradient of one scalar output (for example the booked
thermal energy of a step) with respect to all inputs takes one reverse sweep instead of one pass per input. That was
not measured. This machine has no Enzyme, and the dual backend has no reverse mode. Enzyme's forward mode on compiled
code was not measured either. The speed argument for AD rests on these two, and this example does not demonstrate it.

## Files

    euler1d.h                              the solver, with the planted bugs under #ifdef
    .cofactor/checks/claims/spec.py        copies the solver core as one block, nothing is typed again
    .cofactor/checks/claims/harness.cc     the rows
    .cofactor/checks/claims/bars.txt       the bars
    .cofactor/checks/claims/target.ini     the configs and what each must give
    studies/convergence.cc                 measurement 1
    studies/fd_floor.cc                    measurement 2
    studies/jacobian_cost.cc               measurement 3
    studies/run_studies.sh                 compiles and runs the three
    run_all.sh                             the check, then the measurements
