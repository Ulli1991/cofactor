"""Copy GravParams, grav_potential, grav_accel, and kdk_step verbatim from integrator.h."""
import sys
import extract


def spec(X, B):
    X.block("ext_types.h", "integrator.h", "#include <cmath>", "struct GravParams", include_stop=True)
    X.functions("ext_integrator.h", [
        '#include "ext_types.h"',
        ("integrator.h", r"^static double grav_potential\(", "static double grav_potential(const double r[3], const GravParams *p)"),
        ("integrator.h", r"^static void grav_accel\(", "static void grav_accel(const double r[3], const double v[3], const GravParams *p, double a[3])"),
        ("integrator.h", r"^static void kdk_step\(", "static void kdk_step(const double r0[3], const double v0[3], double dt, const GravParams *p, double r1[3], double v1[3])"),
    ])


if __name__ == "__main__":
    extract.run(spec, sys.argv)
