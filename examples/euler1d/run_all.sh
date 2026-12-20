#!/usr/bin/env bash
# examples/euler1d in one command: the cofactor check (clean code and every planted bug), then the three measurements
# in studies/. Works from a checkout (uses ../../bin/cofactor) or with an installed cofactor on PATH.
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
if [ -x "$here/../../bin/cofactor" ]; then cof="$here/../../bin/cofactor"; else cof="cofactor"; fi
"$cof" run "$here/.cofactor/checks/claims"
rc=$?
echo
bash "$here/studies/run_studies.sh" || rc=$?
exit $rc
