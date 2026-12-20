// cofactor harness for examples/euler1d. One row (or two) for each kind of claim:
//   (1) hand-coded derivative = AD            (2) antisymmetry of the pair flux, hence conservation
//   (3) consistency F(U,U) = f(U)             (4) Galilean invariance of the step
//   (5) booked energy change = dE/dU . dU     (6) hand-coded Newton Jacobian of an implicit source term
//   (7) hand-coded adjoint of a linear operator
// The solver text (ext_euler1d.h) is the block copied from euler1d.h by spec.py. The harness only calls it.
// Inputs are pseudo-random with a fixed seed: a PASS is a statement about these inputs, not about all inputs.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "cofactor_ad.h"
#include "cofactor_checks.h"
namespace primal_ns {
#include "ext_euler1d.h"
}
#ifdef COFACTOR_DUAL_AD
namespace dual_ns {
#define std cofactor_dual_std
#define double cofactor::Dual
#include "ext_euler1d.h"
#undef double
#undef std
}
namespace ad_ns = dual_ns;
#else
namespace ad_ns = primal_ns;
#endif

/* The same function body twice: once on double with the copied code, once on the AD scalar with the AD copy.
   Inside the body: S is the scalar type, c:: the namespace of the code, in / out / x the arguments. */
#define VEC_FN(...) \
    [&](const double *in, double *out) { typedef double S; namespace c = primal_ns; (void)sizeof(S); __VA_ARGS__ }, \
    [&](const cofactor::ADScalar *in, cofactor::ADScalar *out) { typedef cofactor::ADScalar S; namespace c = ad_ns; (void)sizeof(S); __VA_ARGS__ }
#define GRAD_FN(...) \
    [&](const double *in) -> double { typedef double S; namespace c = primal_ns; (void)sizeof(S); __VA_ARGS__ }, \
    [&](const cofactor::ADScalar *in) -> cofactor::ADScalar { typedef cofactor::ADScalar S; namespace c = ad_ns; (void)sizeof(S); __VA_ARGS__ }
#define SCALAR_FN(...) \
    [&](double x) -> double { typedef double S; namespace c = primal_ns; (void)sizeof(S); __VA_ARGS__ }, \
    [&](cofactor::ADScalar x) -> cofactor::ADScalar { typedef cofactor::ADScalar S; namespace c = ad_ns; (void)sizeof(S); __VA_ARGS__ }

/* fixed-seed generator (xorshift64*), uniform in [0,1) */
static unsigned long long g_seed = 0x9E3779B97F4A7C15ULL;
static double uni()
{
    g_seed ^= g_seed >> 12; g_seed ^= g_seed << 25; g_seed ^= g_seed >> 27;
    return (double)((g_seed * 0x2545F4914F6CDD1DULL) >> 11) / 9007199254740992.0;
}
static double logu(double lo, double hi) {return lo * std::pow(hi / lo, uni());}
static double sym(double a) {return a * (2.0 * uni() - 1.0);}
static bool same_bits(const double *a, const double *b, int n) {return std::memcmp(a, b, n * sizeof(double)) == 0;}

/* a gas state with density and pressure over six decades and Mach number between 1e-3 and 10, either sign */
static void random_state(double gamma, double U[3], double *mach)
{
    double W[3];
    W[0] = logu(1e-3, 1e3);
    W[2] = logu(1e-3, 1e3);
    *mach = logu(1e-3, 1e1);
    W[1] = (uni() < 0.5 ? -1.0 : 1.0) * (*mach) * std::sqrt(gamma * W[2] / W[0]);
    primal_ns::prim_to_cons(W, gamma, U);
}

int main(int argc, char **argv)
{
    std::string cfg = (argc > 1) ? argv[1] : "clean";
    if(!getenv("COFACTOR_BARS") || !load_bars(getenv("COFACTOR_BARS"), cfg)) {return 4;}
    const double gammas[2] = {5.0 / 3.0, 1.4};
    const char *row0 = "0 AD copy returns the same values as the double code (bitwise; 1 = not)";
    char where[160];

    /* ------------------------------------------------ (1) hand-coded derivatives against AD, 2000 states */
    for(int s = 0; s < 2000; s++)
    {
        double gamma = gammas[s % 2], U[3], mach;
        random_state(gamma, U, &mach);
        std::snprintf(where, sizeof(where), "state %d gamma=%.4f Mach=%.3e", s, gamma, mach);
        double A[3][3], J[9], F[3], Fad[3];
        primal_ns::euler_flux(U, gamma, F);
        primal_ns::euler_flux_jacobian(U, gamma, A);
        cofactor::fwd_jacobian(VEC_FN(c::euler_flux(in, S(gamma), out);), U, 3, J, 3, Fad);
        rec(row0, same_bits(F, Fad, 3) ? 0.0 : 1.0, where);
        double e = 0.0;
        for(int k = 0; k < 3; k++)
            for(int l = 0; l < 3; l++)
            {
                double ref = J[3 * k + l], d = std::fabs(A[k][l] - ref);
                e = std::fmax(e, (ref != 0.0) ? d / std::fabs(ref) : d); /* AD returns exact zeros for the entries that vanish */
                if(!std::isfinite(d)) {e = NAN;}
            }
        rec("(1a) hand flux Jacobian = AD of euler_flux, entry by entry", e, where);

        double W[3], dW[3], dU[3], JW[9], dUad[3];
        primal_ns::cons_to_prim(U, gamma, W);
        for(int k = 0; k < 3; k++) {dW[k] = sym(1.0) * std::fabs(W[k]);}
        primal_ns::prim_slope_to_cons(W, dW, gamma, dU);
        cofactor::fwd_jacobian(VEC_FN(c::prim_to_cons(in, S(gamma), out);), W, 3, JW, 3);
        double scale[3];
        for(int k = 0; k < 3; k++)
        {
            dUad[k] = 0.0; scale[k] = 0.0;
            for(int l = 0; l < 3; l++) {dUad[k] += JW[3 * k + l] * dW[l]; scale[k] += std::fabs(JW[3 * k + l] * dW[l]);}
        }
        e = 0.0;
        for(int k = 0; k < 3; k++) {e = std::fmax(e, std::fabs(dU[k] - dUad[k]) / scale[k]);}
        rec("(1b) hand (dU/dW) dW = AD of prim_to_cons", e, where);

        /* ---------------------------------------------- (2a), (3): the pair flux on the same states */
        double Uj[3], machj, Fij[3], Fji[3], Fii[3], fl[3], ref[3];
        random_state(gamma, Uj, &machj);
        double ci = primal_ns::sound_speed(U, gamma);
        double w = U[1] / U[0] + sym(3.0) * ci; /* face velocity within 3 sound speeds of the gas */
        double n = (s % 4 < 2) ? 1.0 : -1.0;
        primal_ns::pair_flux(U, Uj, n, w, gamma, Fij);
        primal_ns::pair_flux(Uj, U, -n, w, gamma, Fji);
        double d = 0.0, m = 0.0;
        for(int k = 0; k < 3; k++) {d = std::fmax(d, std::fabs(Fij[k] + Fji[k])); m = std::fmax(m, std::fabs(Fij[k]));}
        rec("(2a) pair flux antisymmetric: F(i,j,n) = -F(j,i,-n)", std::isfinite(d) ? d / m : NAN, where);

        primal_ns::pair_flux(U, U, n, w, gamma, Fii);
        primal_ns::euler_flux(U, gamma, fl);
        e = 0.0;
        for(int k = 0; k < 3; k++)
        {
            ref[k] = n * (fl[k] - w * U[k]);
            /* scale: the two terms of the reference, so that their cancellation at w = u does not inflate the error */
            e = std::fmax(e, std::fabs(Fii[k] - ref[k]) / (std::fabs(fl[k]) + std::fabs(w * U[k])));
        }
        rec("(3) consistency: F(U,U,n) = n (f(U) - w U)", e, where);
    }

    /* ------------------------------------------------ (2b), (4), (5): the full step on 40 periodic meshes of 24 cells */
    for(int t = 0; t < 40; t++)
    {
        const int N = 24;
        double gamma = gammas[t % 2], U[3 * N], U1[3 * N], work[6 * N];
        double u0 = (t % 4 < 2) ? 0.0 : sym(5.0), phase = uni();
        for(int i = 0; i < N; i++)
        {
            double xi = 2.0 * M_PI * ((i + 0.5) / N + phase);
            double W[3] = {1.0 + 0.3 * std::sin(xi) + sym(0.2), u0 + 0.5 * std::cos(xi) + sym(0.3), 1.0 + 0.3 * std::sin(2.0 * xi) + sym(0.2)};
            primal_ns::prim_to_cons(W, gamma, U + 3 * i);
        }
        double dx = 1.0 / N, w = u0 + sym(1.0);
        double dt = primal_ns::euler1d_max_dt(U, N, dx, w, gamma, 0.4);
        std::snprintf(where, sizeof(where), "mesh %d gamma=%.4f u0=%.3f w=%.3f", t, gamma, u0, w);
        primal_ns::euler1d_step(U, N, dx, dt, w, gamma, U1, work);

        /* (2b) the sums over the periodic mesh do not change */
        double e = 0.0;
        for(int k = 0; k < 3; k++)
        {
            double sum = 0.0, mag = 0.0;
            for(int i = 0; i < N; i++) {sum += U1[3 * i + k] - U[3 * i + k]; mag += std::fabs(U[3 * i + k]);}
            if(k == 1) {mag = 0.0; for(int i = 0; i < N; i++) {mag += U[3 * i] * primal_ns::sound_speed(U + 3 * i, gamma) + std::fabs(U[3 * i + 1]);}}
            e = std::fmax(e, std::fabs(sum) / mag);
            if(!std::isfinite(sum)) {e = NAN;}
        }
        rec("(2b) step conserves mass, momentum, energy (sum over the periodic mesh)", e, where);

        /* (4) g(V) = boost(-V) step(boost(V) U, mesh velocity w + V); invariance means dg/dV = 0 */
        double V0 = 0.0, dgdV[3 * N], g0[3 * N];
        cofactor::fwd_jacobian(
            VEC_FN(
                S Ub[3 * N], Ub1[3 * N], wk[6 * N];
                for(int i = 0; i < N; i++) {S Ui[3] = {S(U[3 * i]), S(U[3 * i + 1]), S(U[3 * i + 2])}; c::boost(Ui, in[0], Ub + 3 * i);}
                c::euler1d_step(Ub, N, S(dx), S(dt), S(w) + in[0], S(gamma), Ub1, wk);
                for(int i = 0; i < N; i++) {c::boost(Ub1 + 3 * i, -in[0], out + 3 * i);}
            ),
            &V0, 1, dgdV, 3 * N, g0);
        rec(row0, same_bits(g0, U1, 3 * N) ? 0.0 : 1.0, where);
        double rho_m = 0.0, c_m = 0.0, E_m = 0.0;
        for(int i = 0; i < N; i++) {rho_m += U[3 * i] / N; c_m += primal_ns::sound_speed(U + 3 * i, gamma) / N; E_m += U[3 * i + 2] / N;}
        const double sc[3] = {rho_m / c_m, rho_m, E_m / c_m}; /* natural size of dU/dV for each component */
        e = 0.0;
        for(int i = 0; i < 3 * N; i++) {e = std::fmax(e, std::fabs(dgdV[i]) / sc[i % 3]); if(!std::isfinite(dgdV[i])) {e = NAN;}}
        rec("(4) Galilean invariance: d(step seen from a boosted frame)/dV = 0 (AD)", e, where);

        /* (5) the booked thermal energy change of each cell against the AD gradient of thermal_energy along the step's own dU */
        for(int i = 0; i < N; i++)
        {
            double dU[3], grad[3], lin = 0.0, mag = 0.0;
            for(int k = 0; k < 3; k++) {dU[k] = U1[3 * i + k] - U[3 * i + k];}
            double booked = primal_ns::thermal_energy_change(U + 3 * i, dU);
            cofactor::fwd_grad(GRAD_FN(return c::thermal_energy(in);), U + 3 * i, 3, grad);
            for(int k = 0; k < 3; k++) {lin += grad[k] * dU[k]; mag += std::fabs(grad[k] * dU[k]);}
            rec("(5) booked thermal energy change = (d e_th/dU) . dU (AD)", std::fabs(booked - lin) / mag, where);
        }
    }

    /* ------------------------------------------------ (6) Newton Jacobian of the implicit cooling step, 2000 inputs */
    for(int s = 0; s < 2000; s++)
    {
        double gamma = gammas[s % 2], rho = logu(1e-2, 1e2), e1 = logu(1e-2, 1e2), e0 = e1 * logu(0.5, 2.0);
        double dt = logu(1e-3, 1e1), kc = logu(1e-2, 1e2), Teq = logu(1e-1, 1e1);
        std::snprintf(where, sizeof(where), "input %d rho=%.3e e1=%.3e dt=%.3e kc=%.3e", s, rho, e1, dt, kc);
        double hand = primal_ns::cool_residual_de(e1, rho, dt, gamma, kc);
        double ad = cofactor::fwd_deriv(SCALAR_FN(return c::cool_residual(x, S(e0), S(rho), S(dt), S(gamma), S(kc), S(Teq));), e1);
        rec("(6) hand Newton Jacobian dR/de = AD of the residual", std::fabs(hand - ad) / std::fabs(ad), where);
    }

    /* ------------------------------------------------ (7) gradient operator and its hand-coded adjoint, 20 meshes of 48 cells */
    const bool want_reverse = cfg.find("reverse") != std::string::npos;
    const char *row7c = "(7c) hand adjoint = reverse-mode gradient of <g, D q>";
    for(int t = 0; t < 20; t++)
    {
        const int N = 48;
        double x[N], q[N], g[N], Dq[N], Dtg[N], J[N * N];
        x[0] = 0.0;
        for(int i = 1; i < N; i++) {x[i] = x[i - 1] + logu(0.1, 10.0);} /* spacing over two decades */
        for(int i = 0; i < N; i++) {q[i] = sym(1.0); g[i] = sym(1.0);}
        std::snprintf(where, sizeof(where), "mesh %d", t);
        primal_ns::gradient_op(q, x, N, Dq);
        primal_ns::gradient_op_adjoint(g, x, N, Dtg);
        double lhs = 0.0, rhs = 0.0, mag = 0.0;
        for(int i = 0; i < N; i++) {lhs += Dq[i] * g[i]; rhs += q[i] * Dtg[i]; mag += std::fabs(Dq[i] * g[i]);}
        rec("(7a) adjoint identity: <D q, g> = <q, D^T g>", std::fabs(lhs - rhs) / mag, where);

        /* J[r * N + col] = d(D q)_r / d q_col by forward-mode AD; D^T applied to the unit vector e_r must give row r of J */
        cofactor::fwd_jacobian(VEC_FN(S xs[N]; for(int i = 0; i < N; i++) {xs[i] = S(x[i]);} c::gradient_op(in, xs, N, out);), q, N, J, N);
        double d = 0.0, m = 0.0;
        for(int r = 0; r < N; r++)
        {
            double er[N] = {0.0}, col[N];
            er[r] = 1.0;
            primal_ns::gradient_op_adjoint(er, x, N, col);
            for(int k = 0; k < N; k++) {d = std::fmax(d, std::fabs(col[k] - J[r * N + k])); m = std::fmax(m, std::fabs(J[r * N + k]));}
        }
        rec("(7b) hand adjoint = transpose of the AD Jacobian of D", d / m, where);

        if(want_reverse && cofactor::has_reverse_ad())
        {
            /* one reverse sweep per component of q; the Enzyme build of this row was not run for release 0.1.0 */
            d = 0.0; m = 0.0;
            for(int k = 0; k < N; k++)
            {
                double r = cofactor::rev_deriv([&](double tt) {
                    double qq[N], gg[N], acc = 0.0;
                    for(int i = 0; i < N; i++) {qq[i] = q[i];}
                    qq[k] += tt;
                    primal_ns::gradient_op(qq, x, N, gg);
                    for(int i = 0; i < N; i++) {acc += g[i] * gg[i];}
                    return acc;
                }, 0.0);
                d = std::fmax(d, std::fabs(r - Dtg[k])); m = std::fmax(m, std::fabs(Dtg[k]));
            }
            rec(row7c, d / m, where);
        }
    }
    if(want_reverse && !cofactor::has_reverse_ad()) {not_run(row7c, cofactor::no_reverse_reason());}
    return cofactor_report("euler1d/claims " + cfg);
}
