// Finite differences against forward-mode AD on the hand-coded flux Jacobian of examples/euler1d.
// Question: can a finite-difference check see the planted bug BUG_JACOBIAN_EIGHTH_DIGIT (one coefficient of the
// Jacobian wrong by a relative 2e-8)?
//
// For 2000 states from the same distribution as the cofactor check (density and pressure over six decades, Mach number
// 1e-3 to 10) the Jacobian of euler_flux is computed by forward and central differences with relative steps
// h = 1e-1 ... 1e-13 and by dual numbers. Each is compared with the clean and with the bugged hand-coded Jacobian in
// two measures: entry by entry (every entry relative to itself, as in row (1a) of the check) and in the maximum norm
// (largest difference relative to the largest entry). The worst state decides, as it would in a check.
//
// compile: c++ -std=c++14 -O2 -ffp-contract=off -I<cofactor>/lib fd_floor.cc
#include <cmath>
#include <cstdio>
#include "cofactor_dual.h"
namespace clean_ns {
#include "../euler1d.h"
}
#undef EULER1D_H
#define BUG_JACOBIAN_EIGHTH_DIGIT
namespace bug_ns {
#include "../euler1d.h"
}
#undef EULER1D_H
#undef BUG_JACOBIAN_EIGHTH_DIGIT
namespace dual_ns {
#define std cofactor_dual_std
#define double cofactor::Dual
#include "../euler1d.h"
#undef double
#undef std
}

static unsigned long long g_seed = 0x2545F4914F6CDD1DULL;
static double uni()
{
    g_seed ^= g_seed >> 12; g_seed ^= g_seed << 25; g_seed ^= g_seed >> 27;
    return (double)((g_seed * 0x2545F4914F6CDD1DULL) >> 11) / 9007199254740992.0;
}
static double logu(double lo, double hi) {return lo * std::pow(hi / lo, uni());}

/* deviation of a Jacobian J from the hand-coded A, with the AD Jacobian R as the scale: [0] entry by entry, [1] maximum norm */
static void deviation(const double J[9], const double A[3][3], const double R[9], double dev[2])
{
    double e = 0.0, d = 0.0, m = 0.0;
    for(int k = 0; k < 3; k++)
        for(int l = 0; l < 3; l++)
        {
            double diff = std::fabs(J[3 * k + l] - A[k][l]), ref = std::fabs(R[3 * k + l]);
            e = std::fmax(e, ref > 0.0 ? diff / ref : diff);
            d = std::fmax(d, diff);
            m = std::fmax(m, ref);
        }
    dev[0] = e;
    dev[1] = d / m;
}

int main()
{
    enum { NH = 13, NB = 4 };
    const char *bin_name[NB + 1] = {"1e-3 .. 1e-2", "1e-2 .. 1e-1", "1e-1 .. 1", "1 .. 10", "all states"};
    /* [bin][step][forward, central][clean, bugged][entry, maxnorm] */
    static double fd[NB + 1][NH][2][2][2], ad[NB + 1][2][2];
    long evals[3] = {0, 0, 0}; /* function evaluations: forward differences, central differences, dual passes */
    for(int s = 0; s < 2000; s++)
    {
        double gamma = (s % 2) ? 1.4 : 5.0 / 3.0, W[3], U[3];
        W[0] = logu(1e-3, 1e3);
        W[2] = logu(1e-3, 1e3);
        double mach = logu(1e-3, 1e1), c = std::sqrt(gamma * W[2] / W[0]);
        W[1] = (uni() < 0.5 ? -1.0 : 1.0) * mach * c;
        clean_ns::prim_to_cons(W, gamma, U);
        int bin = (mach < 1e-2) ? 0 : (mach < 1e-1) ? 1 : (mach < 1.0) ? 2 : 3;
        const double scale[3] = {U[0], std::fmax(std::fabs(U[1]), U[0] * c), U[2]}; /* size of a step in each variable */

        double Ac[3][3], Ab[3][3], R[9], dev[2];
        clean_ns::euler_flux_jacobian(U, gamma, Ac);
        bug_ns::euler_flux_jacobian(U, gamma, Ab);
        for(int l = 0; l < 3; l++) /* dual numbers: one pass per input */
        {
            cofactor::Dual Ud[3] = {U[0], U[1], U[2]}, Fd[3];
            Ud[l].d = 1.0;
            dual_ns::euler_flux(Ud, cofactor::Dual(gamma), Fd);
            evals[2]++;
            for(int k = 0; k < 3; k++) {R[3 * k + l] = Fd[k].d;}
        }
        for(int v = 0; v < 2; v++)
        {
            deviation(R, v ? Ab : Ac, R, dev);
            for(int m = 0; m < 2; m++) {ad[bin][v][m] = std::fmax(ad[bin][v][m], dev[m]); ad[NB][v][m] = std::fmax(ad[NB][v][m], dev[m]);}
        }
        for(int ih = 0; ih < NH; ih++)
        {
            double h = std::pow(10.0, -(ih + 1)), Jf[9], Jc[9], F0[3];
            clean_ns::euler_flux(U, gamma, F0);
            if(ih == 0) {evals[0]++;}
            for(int l = 0; l < 3; l++)
            {
                double Up[3] = {U[0], U[1], U[2]}, Um[3] = {U[0], U[1], U[2]}, Fp[3], Fm[3];
                Up[l] += h * scale[l];
                Um[l] -= h * scale[l];
                double step_p = Up[l] - U[l], step_c = Up[l] - Um[l]; /* the step actually taken in floating point */
                clean_ns::euler_flux(Up, gamma, Fp);
                clean_ns::euler_flux(Um, gamma, Fm);
                if(ih == 0) {evals[0]++; evals[1] += 2;}
                for(int k = 0; k < 3; k++) {Jf[3 * k + l] = (Fp[k] - F0[k]) / step_p; Jc[3 * k + l] = (Fp[k] - Fm[k]) / step_c;}
            }
            for(int v = 0; v < 2; v++)
                for(int f = 0; f < 2; f++)
                {
                    deviation(f ? Jc : Jf, v ? Ab : Ac, R, dev);
                    for(int m = 0; m < 2; m++)
                    {
                        fd[bin][ih][f][v][m] = std::fmax(fd[bin][ih][f][v][m], dev[m]);
                        fd[NB][ih][f][v][m] = std::fmax(fd[NB][ih][f][v][m], dev[m]);
                    }
                }
        }
    }
    const char *mname[2] = {"entry by entry", "maximum norm"};
    for(int m = 0; m < 2; m++)
    {
        std::printf("\nall 2000 states, %s: worst deviation of the hand-coded Jacobian from the reference\n", mname[m]);
        std::printf("  %-10s %14s %14s %14s %14s\n", "rel. step", "forward,clean", "forward,bug", "central,clean", "central,bug");
        for(int ih = 0; ih < NH; ih++)
            std::printf("  %-10.0e %14.3e %14.3e %14.3e %14.3e\n", std::pow(10.0, -(ih + 1)),
                        fd[NB][ih][0][0][m], fd[NB][ih][0][1][m], fd[NB][ih][1][0][m], fd[NB][ih][1][1][m]);
        std::printf("  %-10s %14.3e %14.3e   (dual numbers, no step)\n", "AD", ad[NB][0][m], ad[NB][1][m]);
    }
    /* floor: the smallest deviation any step reaches on the clean code. A check needs a tolerance above its floor.
       ratio: largest (deviation with the bug) / (deviation without) over all steps; near 1 means the bug is not seen. */
    for(int m = 0; m < 2; m++)
    {
        std::printf("\nby Mach number, %s\n", mname[m]);
        std::printf("  %-14s %12s %12s %10s | %12s %10s | %12s %10s\n", "Mach", "AD clean", "AD bug", "ratio",
                    "central floor", "ratio", "forward floor", "ratio");
        for(int b = 0; b <= NB; b++)
        {
            double floor_[2] = {1e300, 1e300}, ratio[2] = {0.0, 0.0};
            for(int f = 0; f < 2; f++)
                for(int ih = 0; ih < NH; ih++)
                {
                    floor_[f] = std::fmin(floor_[f], fd[b][ih][f][0][m]);
                    ratio[f] = std::fmax(ratio[f], fd[b][ih][f][1][m] / fd[b][ih][f][0][m]);
                }
            std::printf("  %-14s %12.3e %12.3e %10.1e | %12.3e %10.2f | %12.3e %10.2f\n", bin_name[b], ad[b][0][m], ad[b][1][m],
                        ad[b][1][m] / ad[b][0][m], floor_[1], ratio[1], floor_[0], ratio[0]);
        }
    }
    std::printf("\nfunction evaluations per Jacobian (3 inputs): forward differences %ld, central differences %ld, dual passes %ld\n",
                evals[0] / 2000, evals[1] / 2000, evals[2] / 2000);
    return 0;
}
