// Cost of a full Jacobian of one time step of examples/euler1d, d(U1)/d(U) with 3 N inputs and 3 N outputs:
// forward differences (3 N + 1 evaluations of the step), central differences (6 N evaluations) and forward-mode AD
// with dual numbers (3 N passes, each carrying one derivative). Wall-clock time is the smallest of several repeats.
// Also printed: how far each finite-difference Jacobian is from the AD Jacobian (maximum norm), for the timed steps
// (forward 1e-7, central 1e-5) and, in a second table, for relative steps from 1e-4 to 1e-10.
//
// compile: c++ -std=c++14 -O2 -ffp-contract=off -I<cofactor>/lib jacobian_cost.cc
#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>
#include "cofactor_dual.h"
namespace primal_ns {
#include "../euler1d.h"
}
#undef EULER1D_H
namespace dual_ns {
#define std cofactor_dual_std
#define double cofactor::Dual
#include "../euler1d.h"
#undef double
#undef std
}

static double now()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main()
{
    const double gamma = 1.4, w = 0.3;
    enum { NSTEP = 7 };
    static double dev_f[16][NSTEP], dev_c[16][NSTEP];
    int cells[16], row = 0;
    std::printf("%6s %7s | %10s | %8s %10s %9s | %8s %10s %9s | %8s %10s | %10s %10s\n", "cells", "inputs", "step [us]",
                "fwd evals", "time [ms]", "dev", "cen evals", "time [ms]", "dev", "AD passes", "time [ms]", "AD/forward", "AD/central");
    for(int N = 8; N <= 512; N *= 2)
    {
        const int n = 3 * N;
        std::vector<double> U(n), U1(n), Up(n), Um(n), Fp(n), Fm(n), work(6 * N), Jf(n * n), Jc(n * n), Ja(n * n);
        for(int i = 0; i < N; i++)
        {
            double x = 2.0 * M_PI * (i + 0.5) / N + 0.1; /* the offset keeps equal neighbours, where the limiter has a kink, out of the state */
            double W[3] = {1.0 + 0.3 * std::sin(x), 0.5 * std::cos(x), 1.0 + 0.3 * std::sin(2.0 * x)};
            primal_ns::prim_to_cons(W, gamma, &U[3 * i]);
        }
        const double dx = 1.0 / N, dt = primal_ns::euler1d_max_dt(U.data(), N, dx, w, gamma, 0.4);
        const int reps = (N <= 64) ? 20 : 5;

        /* one evaluation of the step */
        double t_step = 1e300;
        for(int r = 0; r < reps; r++)
        {
            int calls = 200000 / N + 1;
            double t0 = now();
            for(int q = 0; q < calls; q++) {primal_ns::euler1d_step(U.data(), N, dx, dt, w, gamma, U1.data(), work.data()); U[0] += 0.0 * U1[0];}
            t_step = std::fmin(t_step, (now() - t0) / calls);
        }

        long ev_f = 0, ev_c = 0, ev_a = 0;
        double t_f = 1e300, t_c = 1e300, t_a = 1e300;
        for(int r = 0; r < reps; r++)
        {
            /* forward differences, relative step 1e-7 */
            ev_f = 0;
            double t0 = now();
            primal_ns::euler1d_step(U.data(), N, dx, dt, w, gamma, U1.data(), work.data()); ev_f++;
            Up = U;
            for(int l = 0; l < n; l++)
            {
                double h = 1e-7 * std::fmax(std::fabs(U[l]), 1.0);
                Up[l] = U[l] + h;
                primal_ns::euler1d_step(Up.data(), N, dx, dt, w, gamma, Fp.data(), work.data()); ev_f++;
                double step = Up[l] - U[l];
                for(int k = 0; k < n; k++) {Jf[k * n + l] = (Fp[k] - U1[k]) / step;}
                Up[l] = U[l];
            }
            t_f = std::fmin(t_f, now() - t0);

            /* central differences, relative step 1e-5 */
            ev_c = 0;
            t0 = now();
            Up = U; Um = U;
            for(int l = 0; l < n; l++)
            {
                double h = 1e-5 * std::fmax(std::fabs(U[l]), 1.0);
                Up[l] = U[l] + h; Um[l] = U[l] - h;
                primal_ns::euler1d_step(Up.data(), N, dx, dt, w, gamma, Fp.data(), work.data()); ev_c++;
                primal_ns::euler1d_step(Um.data(), N, dx, dt, w, gamma, Fm.data(), work.data()); ev_c++;
                double step = Up[l] - Um[l];
                for(int k = 0; k < n; k++) {Jc[k * n + l] = (Fp[k] - Fm[k]) / step;}
                Up[l] = U[l]; Um[l] = U[l];
            }
            t_c = std::fmin(t_c, now() - t0);

            /* dual numbers: one pass per input */
            ev_a = 0;
            std::vector<cofactor::Dual> Ud(n), U1d(n), workd(6 * N);
            t0 = now();
            for(int l = 0; l < n; l++) {Ud[l] = cofactor::Dual(U[l], 0.0);}
            for(int l = 0; l < n; l++)
            {
                Ud[l].d = 1.0;
                dual_ns::euler1d_step(Ud.data(), N, cofactor::Dual(dx), cofactor::Dual(dt), cofactor::Dual(w), cofactor::Dual(gamma), U1d.data(), workd.data()); ev_a++;
                for(int k = 0; k < n; k++) {Ja[k * n + l] = U1d[k].d;}
                Ud[l].d = 0.0;
            }
            t_a = std::fmin(t_a, now() - t0);
        }
        double mx = 0.0, df = 0.0, dc = 0.0;
        for(int q = 0; q < n * n; q++)
        {
            mx = std::fmax(mx, std::fabs(Ja[q]));
            df = std::fmax(df, std::fabs(Jf[q] - Ja[q]));
            dc = std::fmax(dc, std::fabs(Jc[q] - Ja[q]));
        }
        std::printf("%6d %7d | %10.2f | %8ld %10.3f %9.1e | %8ld %10.3f %9.1e | %8ld %10.3f | %10.2f %10.2f\n", N, n, 1e6 * t_step,
                    ev_f, 1e3 * t_f, df / mx, ev_c, 1e3 * t_c, dc / mx, ev_a, 1e3 * t_a, t_a / t_f, t_a / t_c);

        /* the same deviations for other step sizes (not timed) */
        for(int ih = 0; ih < NSTEP; ih++)
        {
            double hrel = std::pow(10.0, -(ih + 4)), d_f = 0.0, d_c = 0.0;
            Up = U; Um = U;
            for(int l = 0; l < n; l++)
            {
                double h = hrel * std::fmax(std::fabs(U[l]), 1.0);
                Up[l] = U[l] + h; Um[l] = U[l] - h;
                primal_ns::euler1d_step(Up.data(), N, dx, dt, w, gamma, Fp.data(), work.data());
                primal_ns::euler1d_step(Um.data(), N, dx, dt, w, gamma, Fm.data(), work.data());
                for(int k = 0; k < n; k++)
                {
                    d_f = std::fmax(d_f, std::fabs((Fp[k] - U1[k]) / (Up[l] - U[l]) - Ja[k * n + l]));
                    d_c = std::fmax(d_c, std::fabs((Fp[k] - Fm[k]) / (Up[l] - Um[l]) - Ja[k * n + l]));
                }
                Up[l] = U[l]; Um[l] = U[l];
            }
            dev_f[row][ih] = d_f / mx;
            dev_c[row][ih] = d_c / mx;
        }
        cells[row++] = N;
    }
    std::printf("\ndeviation of the finite-difference Jacobian from the AD Jacobian (maximum norm) against the relative step\n");
    for(int f = 0; f < 2; f++)
    {
        std::printf("  %-8s %6s", f ? "central" : "forward", "cells");
        for(int ih = 0; ih < NSTEP; ih++) {std::printf(" %9.0e", std::pow(10.0, -(ih + 4)));}
        std::printf("\n");
        for(int r = 0; r < row; r++)
        {
            std::printf("  %-8s %6d", "", cells[r]);
            for(int ih = 0; ih < NSTEP; ih++) {std::printf(" %9.1e", f ? dev_c[r][ih] : dev_f[r][ih]);}
            std::printf("\n");
        }
    }
    return 0;
}
