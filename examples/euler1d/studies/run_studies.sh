#!/usr/bin/env bash
# The three measurements that go with examples/euler1d: what a convergence test sees of each planted bug, what a
# finite-difference check sees of the smallest one, and what a full Jacobian costs by finite differences and by
# forward-mode AD. Needs a C++14 compiler ($CXX, default c++); nothing else. Prints to stdout; 35 s on a laptop, mostly compile time.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
lib="${COFACTOR_LIB:-$here/../../../lib}"
cxx="${CXX:-c++}"
tmp="$(mktemp -d "${TMPDIR:-/tmp}/euler1d_studies.XXXXXX")"
trap 'rm -rf "$tmp"' EXIT
flags="-std=c++14 -O2 -ffp-contract=off"

echo "== 1. convergence: L1 error of the density for an isentropic simple wave (exact solution), shock-tube conservation, implicit cooling"
for cfg in clean:CLEAN jacobian_eighth_digit:BUG_JACOBIAN_EIGHTH_DIGIT one_sided_signal_speed:BUG_ONE_SIDED_SIGNAL_SPEED \
           hardcoded_gamma:BUG_HARDCODED_GAMMA lab_frame_signal_speed:BUG_LAB_FRAME_SIGNAL_SPEED \
           booking_kinetic_term:BUG_BOOKING_KINETIC_TERM newton_jacobian:BUG_NEWTON_JACOBIAN \
           undetected_predictor:BUG_PREDICTOR_FULL_STEP; do
    name="${cfg%%:*}"; macro="${cfg##*:}"
    $cxx $flags "-D$macro" "$here/convergence.cc" -o "$tmp/convergence_$name"
    "$tmp/convergence_$name" "$name"
done
echo "   (adjoint_boundary is not listed: the gradient operator is not part of the time step)"

echo
echo "== 2. finite differences against AD on the hand-coded flux Jacobian (planted bug: jacobian_eighth_digit)"
$cxx $flags "-I$lib" "$here/fd_floor.cc" -o "$tmp/fd_floor"
"$tmp/fd_floor"

echo
echo "== 3. cost of the full Jacobian of one time step: finite differences against forward-mode AD (dual numbers)"
$cxx $flags "-I$lib" "$here/jacobian_cost.cc" -o "$tmp/jacobian_cost"
"$tmp/jacobian_cost"
