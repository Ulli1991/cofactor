// cofactor harness for examples/kepler_symplectic:
//   (a) Conservative force: hand acceleration a(r) == -nabla Phi(r) via Enzyme.
//   (b) Symplecticity: phase-space Jacobian M = d(r1, v1)/d(r0, v0) satisfies M^T J M == J.
//   (c) Galilean invariance: d a(r + u*t, v + u) / du |_{u=0} == 0 at fixed relative separation.
#include <cmath>
#include <cstdio>
#include <cstring>
#include "cofactor_checks.h"
#include "cofactor_enzyme.h"
namespace primal_ns {
#include "ext_integrator.h"
}
#ifdef COFACTOR_DUAL_AD
namespace dual_ns {
#define std cofactor_dual_std
#define double cofactor::Dual
#include "ext_integrator.h"
#undef double
#undef std
}
#endif
using primal_ns::GravParams;
using primal_ns::grav_accel;
using primal_ns::grav_potential;
using primal_ns::kdk_step;

static void step_6d(const double z0[6], double dt, const GravParams *p, double z1[6])
{
    kdk_step(z0, z0 + 3, dt, p, z1, z1 + 3);
}

static void boosted_accel(const double r[3], const double v[3], const double u[3], const GravParams *p, double a[3])
{
    double vb[3] = {v[0] + u[0], v[1] + u[1], v[2] + u[2]};
    grav_accel(r, vb, p, a);
}

int main(int argc, char **argv)
{
    const char *cfg = (argc > 1) ? argv[1] : "clean";
    if(!getenv("COFACTOR_BARS") || !load_bars(getenv("COFACTOR_BARS"), cfg)) { return 4; }

    GravParams p = {1.327, 0.04};
    const double states[3][6] = {
        {1.0,  0.2, -0.3, -0.1,  0.9,  0.15},
        {0.18, -0.1, 0.05, 1.4,  0.8, -0.6},
        {2.5, -1.7,  0.9,  0.3, -0.4,  0.2},
    };
    const double dts[2] = {0.05, 0.2};

    for(int s = 0; s < 3; s++)
    {
        for(int ti = 0; ti < 2; ti++)
        {
            const double *z0 = states[s];
            double dt = dts[ti], z1[6];
            char where[64]; std::snprintf(where, sizeof(where), "state=%d dt=%.2f", s, dt);
            step_6d(z0, dt, &p, z1);
            bool ok_fin = true;
            for(int q = 0; q < 6; q++) { ok_fin = ok_fin && std::isfinite(z1[q]); }
            rec("0 finite primal step", ok_fin ? 0.0 : NAN, where);

            /* (a) F = -grad Phi */
            double a_code[3], a_ad[3];
            grav_accel(z0, z0 + 3, &p, a_code);
#ifdef COFACTOR_DUAL_AD
        dual_ns::GravParams dp = {Dual(p.mu), Dual(p.eps2)};
        for(int k = 0; k < 3; k++)
        {
            Dual rz[3] = {Dual(z0[0]), Dual(z0[1]), Dual(z0[2])}; rz[k].d = 1.0;
            double dphi = dual_ns::grav_potential(rz, &dp).d;
            a_ad[k] = -dphi;
        }
#else
        for(int k = 0; k < 3; k++)
        {
            double dr[3] = {0, 0, 0}; dr[k] = 1.0;
            double dphi = __enzyme_fwddiff<double>((void *)grav_potential, enzyme_dup, z0, dr, enzyme_const, &p);
            a_ad[k] = -dphi;
        }
#endif
            rec("(a) conservative force: a(r) = -dPhi/dr (Enzyme)", relerr(a_code, a_ad, 3), where);

            /* (b) Symplectic condition M^T J M = J on the 6x6 Jacobian M = dz1/dz0 */
            double M[6][6];
            for(int col = 0; col < 6; col++)
            {
#ifdef COFACTOR_DUAL_AD
                Dual rz[6], yz[6];
                for(int q = 0; q < 6; q++) { rz[q] = Dual(z0[q], (q == col) ? 1.0 : 0.0); }
                dual_ns::kdk_step(rz, rz + 3, Dual(dt), &dp, yz, yz + 3);
                for(int row = 0; row < 6; row++) { M[row][col] = yz[row].d; }
#else
                double dz0[6] = {0}, y[6] = {0}, dy[6] = {0};
                dz0[col] = 1.0;
                __enzyme_fwddiff<void>((void *)step_6d, enzyme_dup, z0, dz0, enzyme_const, dt, enzyme_const, &p, enzyme_dup, y, dy);
                for(int row = 0; row < 6; row++) { M[row][col] = dy[row]; }
#endif
            }
            double J[6][6] = {{0}}, MtJM[6][6] = {{0}};
            for(int k = 0; k < 3; k++) { J[k][3 + k] = 1.0; J[3 + k][k] = -1.0; }
            for(int i = 0; i < 6; i++)
                for(int j = 0; j < 6; j++)
                    for(int a = 0; a < 6; a++)
                        for(int b = 0; b < 6; b++)
                            MtJM[i][j] += M[a][i] * J[a][b] * M[b][j];
            rec("(b) symplectic Jacobian: M^T J M = J (Enzyme 6x6 phase-space map)", relerr(&MtJM[0][0], &J[0][0], 36), where);

            /* (c) Galilean boost invariance da/du = 0 */
            double max_boost_sens = 0.0;
            for(int k = 0; k < 3; k++)
            {
#ifdef COFACTOR_DUAL_AD
                Dual rz[3] = {Dual(z0[0]), Dual(z0[1]), Dual(z0[2])};
                Dual vz[3] = {Dual(z0[3]), Dual(z0[4]), Dual(z0[5])};
                vz[k].d = 1.0;
                Dual az[3];
                dual_ns::grav_accel(rz, vz, &dp, az);
                for(int d = 0; d < 3; d++) { max_boost_sens = std::fmax(max_boost_sens, std::fabs(az[d].d)); }
#else
                double u0[3] = {0, 0, 0}, du[3] = {0, 0, 0}, a0[3] = {0}, da[3] = {0};
                du[k] = 1.0;
                __enzyme_fwddiff<void>((void *)boosted_accel, enzyme_const, z0, enzyme_const, z0 + 3, enzyme_dup, u0, du, enzyme_const, &p, enzyme_dup, a0, da);
                for(int d = 0; d < 3; d++) { max_boost_sens = std::fmax(max_boost_sens, std::fabs(da[d])); }
#endif
            }
            rec("(c) Galilean boost invariance: da/du = 0 (Enzyme)", max_boost_sens, where);
        }
    }
    return cofactor_report(cfg);
}
