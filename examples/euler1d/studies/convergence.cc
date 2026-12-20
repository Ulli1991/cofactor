// Convergence study for examples/euler1d: what a convergence test sees of each planted bug.
// Compile once per bug with -DBUG_... (run_studies.sh does that). Includes the solver header directly.
//
// Part 1 (hydro): an isentropic simple wave, exact until the shock forms. rho0 = 1 + 0.1 sin(2 pi x), p = rho^gamma,
// u = 2 (c - c_ref) / (gamma - 1). Everything is constant along dx/dt = u + c, so the exact state at (x, t) follows
// from one scalar equation. Error: L1 norm of the cell-averaged density at t = 0.2 against the exact cell averages.
// Part 2 (shocks): two Sod shock tubes on the periodic mesh, relative change of total mass and energy.
// Part 3 (implicit cooling): backward Euler over t = 1 against a reference with 2^18 explicit RK4 steps.
//
// usage: convergence <label> [verbose]
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "../euler1d.h"

static const double AMP = 0.1, T_END = 0.2;

static void wave_state(double x0, double gamma, double W[3], double *lambda, double *dlambda)
{
    double two_pi = 2.0 * M_PI, rho = 1.0 + AMP * std::sin(two_pi * x0), drho = AMP * two_pi * std::cos(two_pi * x0);
    double c = std::sqrt(gamma) * std::pow(rho, 0.5 * (gamma - 1.0)), dc = 0.5 * (gamma - 1.0) * c / rho * drho;
    W[0] = rho;
    W[1] = 2.0 * (c - std::sqrt(gamma)) / (gamma - 1.0);
    W[2] = std::pow(rho, gamma);
    *lambda = W[1] + c;
    *dlambda = (gamma + 1.0) / (gamma - 1.0) * dc;
}

static void exact_state(double x, double t, double gamma, double U[3])
{
    double W[3], lam, dlam, x0 = x;
    for(int it = 0; it < 100; it++) /* Newton for x0 + lambda(x0) t = x */
    {
        wave_state(x0, gamma, W, &lam, &dlam);
        double step = (x0 + lam * t - x) / (1.0 + dlam * t);
        x0 -= step;
        if(std::fabs(step) < 1e-15) {break;}
    }
    wave_state(x0, gamma, W, &lam, &dlam);
    prim_to_cons(W, gamma, U);
}

static void cell_average(double xl, double dx, double t, double gamma, double U[3])
{
    static const double node[4] = {-0.8611363115940526, -0.3399810435848563, 0.3399810435848563, 0.8611363115940526};
    static const double wgt[4] = {0.3478548451374538, 0.6521451548625461, 0.6521451548625461, 0.3478548451374538};
    U[0] = U[1] = U[2] = 0.0;
    for(int q = 0; q < 4; q++)
    {
        double Uq[3];
        exact_state(xl + 0.5 * dx * (1.0 + node[q]), t, gamma, Uq);
        for(int k = 0; k < 3; k++) {U[k] += 0.5 * wgt[q] * Uq[k];}
    }
}

static double run_wave(int n, double gamma, double w, double *mass_drift)
{
    std::vector<double> U(3 * n), U1(3 * n), work(6 * n);
    double dx = 1.0 / n, t = 0.0, mass0 = 0.0, mass1 = 0.0, err = 0.0;
    for(int i = 0; i < n; i++) {cell_average(i * dx, dx, 0.0, gamma, &U[3 * i]); mass0 += U[3 * i];}
    while(t < T_END)
    {
        double dt = euler1d_max_dt(U.data(), n, dx, w, gamma, 0.4);
        if(t + dt > T_END) {dt = T_END - t;}
        euler1d_step(U.data(), n, dx, dt, w, gamma, U1.data(), work.data());
        U.swap(U1);
        t += dt;
    }
    for(int i = 0; i < n; i++)
    {
        double Ue[3];
        cell_average(i * dx + w * T_END, dx, T_END, gamma, Ue); /* the mesh has moved by w t */
        err += std::fabs(U[3 * i] - Ue[0]) * dx;
        mass1 += U[3 * i];
    }
    *mass_drift = std::fabs(mass1 - mass0) / mass0;
    return err;
}

/* two shock tubes on the periodic mesh (Sod states, jumps at x = 0.25 and 0.75), t = 0.1 */
static void run_shock(int n, double gamma, double w, double drift[2])
{
    std::vector<double> U(3 * n), U1(3 * n), work(6 * n);
    double dx = 1.0 / n, t = 0.0, sum0[2] = {0.0, 0.0}, sum1[2] = {0.0, 0.0};
    for(int i = 0; i < n; i++)
    {
        double x = (i + 0.5) * dx;
        double W[3] = {1.0, 0.0, 1.0};
        if(x < 0.25 || x >= 0.75) {W[0] = 0.125; W[2] = 0.1;}
        prim_to_cons(W, gamma, &U[3 * i]);
        sum0[0] += U[3 * i]; sum0[1] += U[3 * i + 2];
    }
    while(t < 0.1)
    {
        double dt = euler1d_max_dt(U.data(), n, dx, w, gamma, 0.4);
        if(t + dt > 0.1) {dt = 0.1 - t;}
        euler1d_step(U.data(), n, dx, dt, w, gamma, U1.data(), work.data());
        U.swap(U1);
        t += dt;
    }
    for(int i = 0; i < n; i++) {sum1[0] += U[3 * i]; sum1[1] += U[3 * i + 2];}
    for(int k = 0; k < 2; k++) {drift[k] = std::fabs(sum1[k] - sum0[k]) / sum0[k];}
}

static double cool_reference(double e, double rho, double gamma, double kc, double Teq)
{
    const int n = 1 << 18;
    double h = 1.0 / n;
    for(int i = 0; i < n; i++)
    {
        double k1 = -cool_rate(e, rho, gamma, kc, Teq), k2 = -cool_rate(e + 0.5 * h * k1, rho, gamma, kc, Teq);
        double k3 = -cool_rate(e + 0.5 * h * k2, rho, gamma, kc, Teq), k4 = -cool_rate(e + h * k3, rho, gamma, kc, Teq);
        e += h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
    }
    return e;
}

int main(int argc, char **argv)
{
    const char *label = (argc > 1) ? argv[1] : "clean";
    const int verbose = (argc > 2);
    const double settings[3][2] = {{1.4, 0.0}, {5.0 / 3.0, 0.0}, {1.4, 1.0}}; /* (gamma, mesh velocity) */
    for(int s = 0; s < 3; s++)
    {
        double gamma = settings[s][0], w = settings[s][1], err[6], drift[6];
        for(int l = 0; l < 6; l++) {err[l] = run_wave(32 << l, gamma, w, &drift[l]);}
        if(verbose)
            for(int l = 0; l < 6; l++) {std::printf("#   wave gamma=%.4f w=%g cells=%4d L1=%.4e mass drift=%.2e\n", gamma, w, 32 << l, err[l], drift[l]);}
        std::printf("%-24s wave    gamma=%.4f w=%g  L1(256)=%.4e L1(512)=%.4e L1(1024)=%.4e  order(256-512)=%6.3f order(512-1024)=%6.3f\n",
                    label, gamma, w, err[3], err[4], err[5], std::log2(err[3] / err[4]), std::log2(err[4] / err[5]));
    }
    double d[2];
    run_shock(256, 1.4, 0.0, d);
    std::printf("%-24s shocks  gamma=1.4000 w=0  256 cells: relative change of total mass %.2e, of total energy %.2e\n", label, d[0], d[1]);
    {
        const double gamma = 5.0 / 3.0, rho = 1.0, kc = 2.0, Teq = 0.2, e_start = 1.0;
        double ref = cool_reference(e_start, rho, gamma, kc, Teq), err[2];
        long iters = 0;
        for(int l = 0; l < 2; l++)
        {
            int n = 256 << l;
            double e = e_start;
            iters = 0;
            for(int i = 0; i < n; i++) {int it; e = cool_implicit(e, rho, 1.0 / n, gamma, kc, Teq, &it); iters += it;}
            err[l] = std::fabs(e - ref);
        }
        std::printf("%-24s cooling backward Euler to t=1: error(256 steps)=%.4e error(512 steps)=%.4e order=%6.3f  Newton iterations for 512 steps: %ld\n",
                    label, err[0], err[1], std::log2(err[0] / err[1]), iters);
    }
    return 0;
}
