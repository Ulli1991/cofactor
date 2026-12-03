// Real physics routine under test: softened gravitational 2-body kick-drift-kick (velocity-Verlet) step.
// Claims:
//   (1) Force is conservative: F(r) = -grad Phi(r) for Plummer-softened potential Phi(r) = -G M / sqrt(|r|^2 + eps^2).
//   (2) Time-step map z -> z' is symplectic: M^T J M = J to machine precision, where M = d(r', v')/d(r, v).
//   (3) Acceleration is invariant under a Galilean boost (r, v) -> (r + u*t, v + u).
#include <cmath>

struct GravParams { double mu; double eps2; };

static double grav_potential(const double r[3], const GravParams *p)
{
    double r2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2] + p->eps2;
    return -p->mu / std::sqrt(r2);
}

static void grav_accel(const double r[3], const double v[3], const GravParams *p, double a[3])
{
    (void)v;
    double r2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2] + p->eps2;
    double inv_r3 = p->mu / (r2 * std::sqrt(r2));
    for(int k = 0; k < 3; k++) { a[k] = -inv_r3 * r[k]; }
}

static void kdk_step(const double r0[3], const double v0[3], double dt, const GravParams *p, double r1[3], double v1[3])
{
    double a0[3], vm[3], a1[3];
    grav_accel(r0, v0, p, a0);
    for(int k = 0; k < 3; k++)
    {
        vm[k] = v0[k] + 0.5 * dt * a0[k];
        r1[k] = r0[k] + dt * vm[k];
    }
#ifdef PLANT_NONSYMPLECTIC_BUG
    /* subtle bug: closing kick mistakenly re-evaluates acceleration at midpoint r0 + 0.5*dt*v0 instead of r1
       (still 2nd-order accurate in position for smooth orbits, so a naive short trajectory test misses it,
       but breaks symplecticity M^T J M = J at O(dt^2) -> secular energy drift over 10^4 orbits!) */
    double r_mid[3] = {r0[0] + 0.5 * dt * v0[0], r0[1] + 0.5 * dt * v0[1], r0[2] + 0.5 * dt * v0[2]};
    grav_accel(r_mid, vm, p, a1);
#else
    grav_accel(r1, vm, p, a1);
#endif
    for(int k = 0; k < 3; k++) { v1[k] = vm[k] + 0.5 * dt * a1[k]; }
}
