// cofactor check gizmo/stella_cloud_wind_fb:
// Verifies the real Stella small-molecular-cloud mechanical feedback & continuous thermal stellar-wind coupling
// extracted verbatim from GIZMO (gku_stella_dev: mesh/kernel.h + galaxy_sf/mechanical_fb_{types,cell_energy,functions}.h):
//   0: finite primal three-pass deposit (mode -2 weights, mode -1 balanced norms, mode 0/1 coupling + host scatter);
//  (1) exact mass, 32-slot individual metal + origin-tracer mass, and Type-Ia Chandrasekhar in-place conversion;
//  (2) balanced mass-kernel shares q = w (r - mean(w r)) / sum|q|: net gas momentum = 0 and booked wind momentum exact;
//  (3) total gas energy closure sum_j (m_f u_f + KE_f - m_0 u_0 - KE_0) = 1/2 M_ej v_ej^2 in the star's rest frame;
//  (4) AD energy-rate identity: d(E_gas_total)/d(v_ej) == M_ej v_ej (Enzyme or IEEE-754 Dual AD);
//  (5) AD cold-ejecta invariance: d(E_gas_total - E_0)/d(u_0) == 0 (catches the double-dilution bug -dm * u_0!);
//  (6) AD Galilean boost invariance: d(v_f - u_boost)/d(u_boost) == 0 and d(u_f)/d(u_boost) == 0.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include "cofactor_checks.h"
#include "cofactor_enzyme.h"
#include "cofactor_kokkos.h"

namespace Kokkos {
inline void abort(const char *msg) { std::fprintf(stderr, "Kokkos::abort: %s\n", msg); std::abort(); }
} // namespace Kokkos

#define DMAX(a, b) (((a) > (b)) ? (a) : (b))
#define DMIN(a, b) (((a) < (b)) ? (a) : (b))
#define MIN_REAL_NUMBER 1.0e-37
#define MAX_REAL_NUMBER 1.0e+37
#define AREA_WEIGHTED_SUM_ELEMENTS 12

template <typename T>
struct Vec3 {
    T data[3];
    inline T &operator[](int k) { return data[k]; }
    inline const T &operator[](int k) const { return data[k]; }
};

static inline int wakeup_flag_from_timebin(short int b) { return (int)b + 1; }

#include "ext_kernel_defs.h"

/* Instantiate the verbatim GIZMO Stella cloud kernels over double (primal / Enzyme) and Dual (COFACTOR_DUAL_AD). */
#define INSTANTIATE_STELLA_MECHFB(NS, REAL)                                                                             \
namespace NS {                                                                                                          \
typedef REAL MyDouble;                                                                                                  \
typedef REAL MyFloat;                                                                                                   \
struct NlrCommonScalars { REAL cf_atime, cf_a2inv, cf_a3inv; };                                                         \
struct particle_data {                                                                                                  \
    int Type;                                                                                                           \
    short int TimeBin;                                                                                                  \
    REAL Mass, KernelRadius;                                                                                            \
    REAL Pos[3], Vel[3], dp[3];                                                                                         \
    REAL Metallicity[NUM_METAL_SPECIES];                                                                                \
};                                                                                                                      \
struct gas_cell_data {                                                                                                  \
    REAL Density, InternalEnergy, InternalEnergyPred;                                                                   \
    REAL VelPred[3];                                                                                                    \
};                                                                                                                      \
}

namespace primal_ns {
typedef double MyDouble;
typedef double MyFloat;
struct NlrCommonScalars { double cf_atime, cf_a2inv, cf_a3inv; };
struct particle_data {
    int Type;
    short int TimeBin;
    double Mass, KernelRadius;
    double Pos[3], Vel[3], dp[3];
    double Metallicity[NUM_METAL_SPECIES];
};
struct gas_cell_data {
    double Density, InternalEnergy, InternalEnergyPred;
    double VelPred[3];
};
#include "ext_kernel_fun.h"
#include "ext_mechfb_types.h"
#ifdef PLANT_DOUBLE_DILUTION_BUG
#include "ext_mechfb_energy_bug.h"
#else
#include "ext_mechfb_energy_clean.h"
#endif
#include "ext_mechfb_structs.h"
#include "ext_mechfb_kernels.h"

/* Complete Stella 3-pass coupling (-2 -> -1 -> loop_iteration) + host scatter (mechanical_fb.cc:230-303). */
static void run_stella_deposit(
    int loop_iteration, /* 1 = continuous thermal stellar wind / AGB; 0 = SN / Type Ia */
    int n_gas,
    MechFBLocalIn loc,
    const MechFBCallScalars &sc,
    particle_data *P,
    gas_cell_data *CellP,
    MechFBOut *out_final,
    MechFBGasDelta *gd)
{
    std::memset(gd, 0, sizeof(MechFBGasDelta) * (std::size_t)n_gas);
    for(int k = 0; k < AREA_WEIGHTED_SUM_ELEMENTS; k++) { loc.Area_weighted_sum[k] = 0.0; }

    /* Pass -2: kernel weights & weighted mean direction */
    MechFBSourceMode m_m2{};
    mechanical_fb_per_source_setup(loc, -2, sc, m_m2);
    MechFBOut out_m2{};
    for(int j = 0; j < n_gas; j++) {
        Vec3<double> dp = {{loc.Pos[0] - P[j].Pos[0], loc.Pos[1] - P[j].Pos[1], loc.Pos[2] - P[j].Pos[2]}};
        double r2 = dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2];
        mechanical_fb_pair_kernel(loc, m_m2, -2, j, P, CellP, sc, gd, nullptr, n_gas, n_gas, dp, r2, out_m2);
    }
    for(int k = 0; k < 7; k++) { loc.Area_weighted_sum[k] = out_m2.Area_weighted_sum[k]; }

    /* Pass -1: balanced direction norms |w (r - m)| and relative-velocity moments */
    MechFBSourceMode m_m1{};
    mechanical_fb_per_source_setup(loc, -1, sc, m_m1);
    MechFBOut out_m1{};
    for(int j = 0; j < n_gas; j++) {
        Vec3<double> dp = {{loc.Pos[0] - P[j].Pos[0], loc.Pos[1] - P[j].Pos[1], loc.Pos[2] - P[j].Pos[2]}};
        double r2 = dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2];
        mechanical_fb_pair_kernel(loc, m_m1, -1, j, P, CellP, sc, gd, nullptr, n_gas, n_gas, dp, r2, out_m1);
    }
    for(int k = 7; k < AREA_WEIGHTED_SUM_ELEMENTS; k++) { loc.Area_weighted_sum[k] = out_m1.Area_weighted_sum[k]; }

    /* Pass >= 0: actual mass, metal, momentum & thermal residual coupling */
    MechFBSourceMode m_0{};
    mechanical_fb_per_source_setup(loc, loop_iteration, sc, m_0);
    std::memset(out_final, 0, sizeof(MechFBOut));
    for(int j = 0; j < n_gas; j++) {
        Vec3<double> dp = {{loc.Pos[0] - P[j].Pos[0], loc.Pos[1] - P[j].Pos[1], loc.Pos[2] - P[j].Pos[2]}};
        double r2 = dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2];
        mechanical_fb_pair_kernel(loc, m_0, loop_iteration, j, P, CellP, sc, gd, nullptr, n_gas, n_gas, dp, r2, *out_final);
    }

    /* Host scatter (verbatim Stella arm from mechanical_fb.cc:230-303) */
    for(int j = 0; j < n_gas; j++) {
        if(gd[j].N_injected <= 0) { continue; }
        double m0 = P[j].Mass, dm = gd[j].m_injected, mf = m0 + dm;
        for(int k = 0; k < NUM_METAL_SPECIES; k++) {
            P[j].Metallicity[k] = (m0 / mf) * P[j].Metallicity[k] + (1.0 / mf) * gd[j].Z_injected[k];
        }
        P[j].Mass = mf;
        CellP[j].InternalEnergy *= m0 / mf;
        CellP[j].InternalEnergyPred *= m0 / mf;
        double dTE = gd[j].TE_injected;
        {
            double p0_2 = 0, pf_2 = 0;
            for(int k = 0; k < 3; k++) {
                double p0_k = m0 * P[j].Vel[k] / sc.common.cf_atime;
                double pf_k = p0_k + gd[j].p_injected[k];
                p0_2 += p0_k * p0_k;
                pf_2 += pf_k * pf_k;
            }
            dTE += gd[j].KE_injected - (pf_2 / (2.0 * mf) - p0_2 / (2.0 * m0));
        }
        if(mechfb_cell_takes_deposit(dTE, dm)) {
            double dU = mechfb_cell_dU(m0, mf, dm, CellP[j].InternalEnergy, &dTE);
            CellP[j].InternalEnergyPred = mechfb_cell_u_pred_after(CellP[j].InternalEnergyPred, dU, dTE, m0, mf);
            CellP[j].InternalEnergy += dU;
        }
        double dKE = gd[j].KE_injected;
        if(dKE != 0 || gd[j].p_injected[0] != 0 || gd[j].p_injected[1] != 0 || gd[j].p_injected[2] != 0) {
            for(int k = 0; k < 3; k++) {
                double dv = (-dm / mf) * P[j].Vel[k] + (1.0 / mf) * gd[j].p_injected[k] * sc.common.cf_atime;
                P[j].Vel[k] += dv;
                CellP[j].VelPred[k] += dv;
                P[j].dp[k] += gd[j].p_injected[k] * sc.common.cf_atime;
            }
        }
    }
}
} // namespace primal_ns

#ifdef COFACTOR_DUAL_AD
namespace dual_ns {
#define double cofactor::Dual
typedef double MyDouble;
typedef double MyFloat;
struct NlrCommonScalars { double cf_atime, cf_a2inv, cf_a3inv; };
struct particle_data {
    int Type;
    short int TimeBin;
    double Mass, KernelRadius;
    double Pos[3], Vel[3], dp[3];
    double Metallicity[NUM_METAL_SPECIES];
};
struct gas_cell_data {
    double Density, InternalEnergy, InternalEnergyPred;
    double VelPred[3];
};
#include "ext_kernel_fun.h"
#include "ext_mechfb_types.h"
#ifdef PLANT_DOUBLE_DILUTION_BUG
#include "ext_mechfb_energy_bug.h"
#else
#include "ext_mechfb_energy_clean.h"
#endif
#include "ext_mechfb_structs.h"
#include "ext_mechfb_kernels.h"

static void run_stella_deposit(
    int loop_iteration,
    int n_gas,
    MechFBLocalIn loc,
    const MechFBCallScalars &sc,
    particle_data *P,
    gas_cell_data *CellP,
    MechFBOut *out_final,
    MechFBGasDelta *gd)
{
    for(int j = 0; j < n_gas; j++) { gd[j] = MechFBGasDelta{}; }
    for(int k = 0; k < AREA_WEIGHTED_SUM_ELEMENTS; k++) { loc.Area_weighted_sum[k] = 0.0; }

    MechFBSourceMode m_m2{};
    mechanical_fb_per_source_setup(loc, -2, sc, m_m2);
    MechFBOut out_m2{};
    for(int j = 0; j < n_gas; j++) {
        Vec3<double> dp = {{loc.Pos[0] - P[j].Pos[0], loc.Pos[1] - P[j].Pos[1], loc.Pos[2] - P[j].Pos[2]}};
        double r2 = dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2];
        mechanical_fb_pair_kernel(loc, m_m2, -2, j, P, CellP, sc, gd, nullptr, n_gas, n_gas, dp, r2, out_m2);
    }
    for(int k = 0; k < 7; k++) { loc.Area_weighted_sum[k] = out_m2.Area_weighted_sum[k]; }

    MechFBSourceMode m_m1{};
    mechanical_fb_per_source_setup(loc, -1, sc, m_m1);
    MechFBOut out_m1{};
    for(int j = 0; j < n_gas; j++) {
        Vec3<double> dp = {{loc.Pos[0] - P[j].Pos[0], loc.Pos[1] - P[j].Pos[1], loc.Pos[2] - P[j].Pos[2]}};
        double r2 = dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2];
        mechanical_fb_pair_kernel(loc, m_m1, -1, j, P, CellP, sc, gd, nullptr, n_gas, n_gas, dp, r2, out_m1);
    }
    for(int k = 7; k < AREA_WEIGHTED_SUM_ELEMENTS; k++) { loc.Area_weighted_sum[k] = out_m1.Area_weighted_sum[k]; }

    MechFBSourceMode m_0{};
    mechanical_fb_per_source_setup(loc, loop_iteration, sc, m_0);
    *out_final = MechFBOut{};
    for(int j = 0; j < n_gas; j++) {
        Vec3<double> dp = {{loc.Pos[0] - P[j].Pos[0], loc.Pos[1] - P[j].Pos[1], loc.Pos[2] - P[j].Pos[2]}};
        double r2 = dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2];
        mechanical_fb_pair_kernel(loc, m_0, loop_iteration, j, P, CellP, sc, gd, nullptr, n_gas, n_gas, dp, r2, *out_final);
    }

    for(int j = 0; j < n_gas; j++) {
        if(gd[j].N_injected <= 0) { continue; }
        double m0 = P[j].Mass, dm = gd[j].m_injected, mf = m0 + dm;
        for(int k = 0; k < NUM_METAL_SPECIES; k++) {
            P[j].Metallicity[k] = (m0 / mf) * P[j].Metallicity[k] + (1.0 / mf) * gd[j].Z_injected[k];
        }
        P[j].Mass = mf;
        CellP[j].InternalEnergy *= m0 / mf;
        CellP[j].InternalEnergyPred *= m0 / mf;
        double dTE = gd[j].TE_injected;
        {
            double p0_2 = 0, pf_2 = 0;
            for(int k = 0; k < 3; k++) {
                double p0_k = m0 * P[j].Vel[k] / sc.common.cf_atime;
                double pf_k = p0_k + gd[j].p_injected[k];
                p0_2 += p0_k * p0_k;
                pf_2 += pf_k * pf_k;
            }
            dTE += gd[j].KE_injected - (pf_2 / (2.0 * mf) - p0_2 / (2.0 * m0));
        }
        if(mechfb_cell_takes_deposit(dTE, dm)) {
            double dU = mechfb_cell_dU(m0, mf, dm, CellP[j].InternalEnergy, &dTE);
            CellP[j].InternalEnergyPred = mechfb_cell_u_pred_after(CellP[j].InternalEnergyPred, dU, dTE, m0, mf);
            CellP[j].InternalEnergy += dU;
        }
        double dKE = gd[j].KE_injected;
        if(dKE != 0 || gd[j].p_injected[0] != 0 || gd[j].p_injected[1] != 0 || gd[j].p_injected[2] != 0) {
            for(int k = 0; k < 3; k++) {
                double dv = (-dm / mf) * P[j].Vel[k] + (1.0 / mf) * gd[j].p_injected[k] * sc.common.cf_atime;
                P[j].Vel[k] += dv;
                CellP[j].VelPred[k] += dv;
                P[j].dp[k] += gd[j].p_injected[k] * sc.common.cf_atime;
            }
        }
    }
}
#undef double
} // namespace dual_ns
#endif

/* Asymmetric 6-cell Stella molecular-cloud neighborhood (n_H ~ 10^2-10^4 cm^-3, T ~ 20-8000 K, turbulent shear). */
static constexpr int NGAS = 6;

struct CloudSetup {
    double pos[NGAS][3];
    double vel[NGAS][3];
    double mass[NGAS];
    double rho[NGAS];
    double hsml[NGAS];
    double u_init[NGAS];
};

static CloudSetup make_stella_cloud()
{
    CloudSetup c = {
        {
            { 0.14,  0.05, -0.08},
            {-0.21,  0.11,  0.06},
            { 0.07, -0.24,  0.12},
            {-0.09, -0.15, -0.19},
            { 0.29, -0.06,  0.17},
            {-0.18,  0.22, -0.11},
        },
        {
            { 2.4, -1.3,  0.8},
            {-3.1,  1.9, -1.2},
            { 0.9,  3.4, -2.1},
            {-1.7, -2.6,  1.5},
            { 4.2, -0.7,  2.8},
            {-2.3,  1.1, -3.0},
        },
        {0.085, 0.120, 0.095, 0.150, 0.110, 0.075}, /* Msun (Stella small cloud mass resolution ~ 0.1 Msun) */
        {120.0, 480.0, 210.0, 950.0, 160.0, 340.0},
        {0.32,  0.25,  0.29,  0.21,  0.31,  0.27},
        {18.5,   4.2,  11.0,   2.8,  45.0,   9.6},  /* (km/s)^2: spans cold molecular (20 K) to warm HII cavity */
    };
    return c;
}

static primal_ns::MechFBCallScalars make_scalars_primal()
{
    primal_ns::MechFBCallScalars sc{};
    sc.common = {1.0, 1.0, 1.0};      /* physical isolated Stella molecular cloud (cf_atime = 1) */
    sc.unit_length_in_kpc = 1.0e-3;   /* 1 pc */
    sc.unit_density_in_NHcgs = 29.9;
    sc.unit_energy_in_cgs = 1.989e43; /* 1 Msun * (1 km/s)^2 */
    sc.unit_mass_in_solar = 1.0;      /* 1 Msun */
    sc.unit_vel_in_kms = 1.0;         /* 1 km/s */
    sc.SolarAbundances0 = 0.014;
    return sc;
}

#ifndef COFACTOR_DUAL_AD
/* Enzyme scalar wrappers for forward/reverse differentiation on non-macOS Enzyme builds. */
static double enzyme_total_energy_of_vej(double v_ej, int loop_iter, double m_ej, double u_scale)
{
    CloudSetup cl = make_stella_cloud();
    primal_ns::MechFBCallScalars sc = make_scalars_primal();
    primal_ns::particle_data P[NGAS]{};
    primal_ns::gas_cell_data CellP[NGAS]{};
    for(int j = 0; j < NGAS; j++) {
        P[j].Type = 0; P[j].Mass = cl.mass[j]; P[j].KernelRadius = cl.hsml[j];
        for(int k = 0; k < 3; k++) { P[j].Pos[k] = cl.pos[j][k]; P[j].Vel[k] = cl.vel[j][k]; }
        for(int k = 0; k < NUM_METAL_SPECIES; k++) { P[j].Metallicity[k] = 0.014 * (1.0 + 0.02 * k) / NUM_METAL_SPECIES; }
        CellP[j].Density = cl.rho[j];
        CellP[j].InternalEnergy = CellP[j].InternalEnergyPred = cl.u_init[j] * u_scale;
    }
    primal_ns::MechFBLocalIn loc{};
    loc.Pos = {{0.02, -0.03, 0.01}};
    loc.Vel = {{0.0, 0.0, 0.0}};
    loc.Msne = m_ej;
    loc.KernelRadius = 0.55;
    loc.V_i = 0.01;
    loc.SNe_v_ejecta = v_ej;
    loc.TimeBin = 8;
    for(int k = 0; k < NUM_METAL_SPECIES; k++) { loc.yields[k] = 0.02 * (k + 1) / NUM_METAL_SPECIES; }
    primal_ns::MechFBOut out{};
    primal_ns::MechFBGasDelta gd[NGAS]{};
    primal_ns::run_stella_deposit(loop_iter, NGAS, loc, sc, P, CellP, &out, gd);
    double Etot = 0.0;
    for(int j = 0; j < NGAS; j++) {
        double v2 = P[j].Vel[0] * P[j].Vel[0] + P[j].Vel[1] * P[j].Vel[1] + P[j].Vel[2] * P[j].Vel[2];
        Etot += P[j].Mass * CellP[j].InternalEnergy + 0.5 * P[j].Mass * v2;
    }
    return Etot;
}

static double enzyme_net_gain_of_uscale(double u_scale, int loop_iter, double m_ej, double v_ej)
{
    CloudSetup cl = make_stella_cloud();
    double E0 = 0.0;
    for(int j = 0; j < NGAS; j++) {
        double v2 = cl.vel[j][0] * cl.vel[j][0] + cl.vel[j][1] * cl.vel[j][1] + cl.vel[j][2] * cl.vel[j][2];
        E0 += cl.mass[j] * (cl.u_init[j] * u_scale) + 0.5 * cl.mass[j] * v2;
    }
    return enzyme_total_energy_of_vej(v_ej, loop_iter, m_ej, u_scale) - E0;
}

static void enzyme_boosted_state(const double u_boost[3], int loop_iter, double m_ej, double v_ej, double out_vec[4 * NGAS])
{
    CloudSetup cl = make_stella_cloud();
    primal_ns::MechFBCallScalars sc = make_scalars_primal();
    primal_ns::particle_data P[NGAS]{};
    primal_ns::gas_cell_data CellP[NGAS]{};
    for(int j = 0; j < NGAS; j++) {
        P[j].Type = 0; P[j].Mass = cl.mass[j]; P[j].KernelRadius = cl.hsml[j];
        for(int k = 0; k < 3; k++) { P[j].Pos[k] = cl.pos[j][k]; P[j].Vel[k] = cl.vel[j][k] + u_boost[k]; }
        CellP[j].Density = cl.rho[j];
        CellP[j].InternalEnergy = CellP[j].InternalEnergyPred = cl.u_init[j];
    }
    primal_ns::MechFBLocalIn loc{};
    loc.Pos = {{0.02, -0.03, 0.01}};
    loc.Vel = {{1.5 + u_boost[0], -0.8 + u_boost[1], 0.4 + u_boost[2]}};
    loc.Msne = m_ej;
    loc.KernelRadius = 0.55;
    loc.V_i = 0.01;
    loc.SNe_v_ejecta = v_ej;
    loc.TimeBin = 8;
    primal_ns::MechFBOut out{};
    primal_ns::MechFBGasDelta gd[NGAS]{};
    primal_ns::run_stella_deposit(loop_iter, NGAS, loc, sc, P, CellP, &out, gd);
    for(int j = 0; j < NGAS; j++) {
        for(int k = 0; k < 3; k++) { out_vec[4 * j + k] = P[j].Vel[k] - u_boost[k]; }
        out_vec[4 * j + 3] = CellP[j].InternalEnergy;
    }
}
#endif

int main(int argc, char **argv)
{
    std::string cfg = (argc > 1) ? argv[1] : "clean";
    if(!getenv("COFACTOR_BARS") || !load_bars(getenv("COFACTOR_BARS"), cfg)) {
        std::printf("cofactor: set COFACTOR_BARS to the bar file\n");
        return 4;
    }

    struct EventCase {
        const char *label;
        int loop_iter;
        double m_ej;      /* Msun */
        double v_ej;      /* km/s */
        double m_ia_conv; /* Msun (Type Ia Chandrasekhar companion/ambient conversion) */
    };
    const EventCase cases[4] = {
        {"OB_wind_fast",  1, 0.018, 1850.0, 0.0},
        {"AGB_wind_slow", 1, 0.065,   30.0, 0.0},
        {"II_SN_1e51",    0, 0.140, 2680.0, 0.0},
        {"Ia_SN_MCh",     0, 0.090, 3340.0, 0.050},
    };

    CloudSetup cl = make_stella_cloud();
    primal_ns::MechFBCallScalars sc = make_scalars_primal();

    for(const auto &ev : cases)
    {
        char where[96];
        std::snprintf(where, sizeof(where), "%s/%s(Mej=%.3f,vej=%.0f)", cfg.c_str(), ev.label, ev.m_ej, ev.v_ej);

        primal_ns::particle_data P[NGAS]{};
        primal_ns::gas_cell_data CellP[NGAS]{};
        double M0_tot = 0.0, E0_star_frame = 0.0, Z0_tot[NUM_METAL_SPECIES] = {0};
        const double v_star[3] = {1.5, -0.8, 0.4};

        for(int j = 0; j < NGAS; j++) {
            P[j].Type = 0;
            P[j].Mass = cl.mass[j];
            P[j].KernelRadius = cl.hsml[j];
            for(int k = 0; k < 3; k++) { P[j].Pos[k] = cl.pos[j][k]; P[j].Vel[k] = cl.vel[j][k]; }
            for(int k = 0; k < NUM_METAL_SPECIES; k++) {
                P[j].Metallicity[k] = 0.014 * (1.0 + 0.03 * k + 0.1 * j) / NUM_METAL_SPECIES;
                Z0_tot[k] += P[j].Mass * P[j].Metallicity[k];
            }
            CellP[j].Density = cl.rho[j];
            CellP[j].InternalEnergy = CellP[j].InternalEnergyPred = cl.u_init[j];
            M0_tot += P[j].Mass;
            double dv2 = 0.0;
            for(int k = 0; k < 3; k++) { double dv = P[j].Vel[k] - v_star[k]; dv2 += dv * dv; }
            E0_star_frame += P[j].Mass * CellP[j].InternalEnergy + 0.5 * P[j].Mass * dv2;
        }

        primal_ns::MechFBLocalIn loc{};
        loc.Pos = {{0.02, -0.03, 0.01}};
        loc.Vel = {{v_star[0], v_star[1], v_star[2]}};
        loc.Msne = ev.m_ej;
        loc.KernelRadius = 0.55;
        loc.V_i = 0.01;
        loc.SNe_v_ejecta = ev.v_ej;
        loc.TimeBin = 8;
        loc.IaConvertMass = ev.m_ia_conv;
        for(int k = 0; k < NUM_METAL_SPECIES; k++) {
            loc.yields[k] = 0.025 * (1.0 + 0.05 * k) / NUM_METAL_SPECIES;
        }

        primal_ns::MechFBOut out{};
        primal_ns::MechFBGasDelta gd[NGAS]{};
        primal_ns::run_stella_deposit(ev.loop_iter, NGAS, loc, sc, P, CellP, &out, gd);

        /* Row 0: finite state & u_pred == u */
        bool ok_fin = std::isfinite(out.M_coupled);
        for(int j = 0; j < NGAS; j++) {
            ok_fin = ok_fin && std::isfinite(P[j].Mass) && P[j].Mass > 0.0
                     && std::isfinite(CellP[j].InternalEnergy) && CellP[j].InternalEnergy > 0.0
                     && std::fabs(CellP[j].InternalEnergyPred - CellP[j].InternalEnergy) <= 1e-14 * CellP[j].InternalEnergy;
        }
        rec("0 finite deposit & positive-definite mass/energy", ok_fin ? 0.0 : 1.0, where);

        /* Row (1): exact mass, 32-slot metal & Type-Ia conversion conservation */
        double Mf_tot = 0.0, Zf_tot[NUM_METAL_SPECIES] = {0}, M_ia_tot = 0.0;
        for(int j = 0; j < NGAS; j++) {
            Mf_tot += P[j].Mass;
            M_ia_tot += gd[j].M_ia_conv;
            for(int k = 0; k < NUM_METAL_SPECIES; k++) {
                Zf_tot[k] += P[j].Mass * P[j].Metallicity[k];
            }
        }
        double mass_err = std::fabs((Mf_tot - M0_tot) - ev.m_ej) / (M0_tot + ev.m_ej);
        double mcoup_err = std::fabs(out.M_coupled - ev.m_ej) / ev.m_ej;
        double ia_err = (ev.m_ia_conv > 0) ? std::fabs(M_ia_tot - ev.m_ia_conv) / ev.m_ia_conv : 0.0;
        double z_err = 0.0;
        for(int k = 0; k < NUM_METAL_SPECIES; k++) {
            double expected_zk = Z0_tot[k] + ev.m_ej * loc.yields[k];
            for(int j = 0; j < NGAS; j++) { expected_zk += gd[j].Z_ia_conv[k]; }
            z_err = std::fmax(z_err, std::fabs(Zf_tot[k] - expected_zk) / std::fmax(expected_zk, 1e-30));
        }
        rec("(1) mass, 32-slot metal & Type-Ia conversion conservation",
            std::fmax(std::fmax(mass_err, mcoup_err), std::fmax(ia_err, z_err)), where);

        /* Row (2): balanced mass-kernel shares: net momentum in star frame = 0, and wind sum|dp| = M_ej * v_ej */
        if(ev.loop_iter == 1) {
            double p_net[3] = {0, 0, 0}, p_abs_sum = 0.0;
            for(int j = 0; j < NGAS; j++) {
                double dp_star[3], dp2 = 0.0;
                for(int k = 0; k < 3; k++) {
                    /* subtract the momentum advected by the added mass carrying v_star */
                    dp_star[k] = gd[j].p_injected[k] - gd[j].m_injected * v_star[k];
                    p_net[k] += dp_star[k];
                    dp2 += dp_star[k] * dp_star[k];
                }
                p_abs_sum += std::sqrt(dp2);
            }
            double p_book = ev.m_ej * ev.v_ej;
            double net_err = std::sqrt(p_net[0] * p_net[0] + p_net[1] * p_net[1] + p_net[2] * p_net[2]) / p_book;
            double recoil_err = std::sqrt(out.p_to_gas[0] * out.p_to_gas[0] + out.p_to_gas[1] * out.p_to_gas[1] + out.p_to_gas[2] * out.p_to_gas[2]) / p_book;
            double pabs_err = std::fabs(p_abs_sum - p_book) / p_book;
            rec("(2) balanced mass-kernel shares: net gas momentum = 0 and booked p_coupled exact",
                std::fmax(std::fmax(net_err, recoil_err), pabs_err), where);
        }

        /* Row (3): Stella wind/SN energy closure in the star's rest frame */
        double Ef_star_frame = 0.0;
        for(int j = 0; j < NGAS; j++) {
            double dv2 = 0.0;
            for(int k = 0; k < 3; k++) { double dv = P[j].Vel[k] - v_star[k]; dv2 += dv * dv; }
            Ef_star_frame += P[j].Mass * CellP[j].InternalEnergy + 0.5 * P[j].Mass * dv2;
        }
        double E_ej = 0.5 * ev.m_ej * ev.v_ej * ev.v_ej;
        double e_scale = std::fmax(E_ej, E0_star_frame);
        rec("(3) Stella wind/SN energy closure: sum(m_f u_f + KE_f - m_0 u_0 - KE_0) = E_ej",
            std::fabs((Ef_star_frame - E0_star_frame) - E_ej) / e_scale, where);

        /* Row (4): AD energy-rate identity d(E_gas_total)/d(v_ej) == M_ej * v_ej */
        double dE_dvej_exact = ev.m_ej * ev.v_ej;
#ifdef COFACTOR_DUAL_AD
        double dE_dvej_ad = 0.0;
        {
            dual_ns::MechFBCallScalars dsc{};
            dsc.common = {Dual(1.0), Dual(1.0), Dual(1.0)};
            dsc.unit_length_in_kpc = Dual(1.0e-3);
            dsc.unit_density_in_NHcgs = Dual(29.9);
            dsc.unit_energy_in_cgs = Dual(1.989e43);
            dsc.unit_mass_in_solar = Dual(1.0);
            dsc.unit_vel_in_kms = Dual(1.0);
            dsc.SolarAbundances0 = Dual(0.014);
            dual_ns::particle_data dP[NGAS]{};
            dual_ns::gas_cell_data dC[NGAS]{};
            for(int j = 0; j < NGAS; j++) {
                dP[j].Type = 0; dP[j].Mass = Dual(cl.mass[j]); dP[j].KernelRadius = Dual(cl.hsml[j]);
                for(int k = 0; k < 3; k++) { dP[j].Pos[k] = Dual(cl.pos[j][k]); dP[j].Vel[k] = Dual(cl.vel[j][k]); }
                for(int k = 0; k < NUM_METAL_SPECIES; k++) { dP[j].Metallicity[k] = Dual(0.014 / NUM_METAL_SPECIES); }
                dC[j].Density = Dual(cl.rho[j]);
                dC[j].InternalEnergy = dC[j].InternalEnergyPred = Dual(cl.u_init[j]);
            }
            dual_ns::MechFBLocalIn dloc{};
            dloc.Pos = {{Dual(0.02), Dual(-0.03), Dual(0.01)}};
            dloc.Vel = {{Dual(0.0), Dual(0.0), Dual(0.0)}};
            dloc.Msne = Dual(ev.m_ej);
            dloc.KernelRadius = Dual(0.55);
            dloc.V_i = Dual(0.01);
            dloc.SNe_v_ejecta = Dual(ev.v_ej, 1.0); /* seed d/dv_ej = 1 */
            dloc.TimeBin = 8;
            dual_ns::MechFBOut dout{};
            dual_ns::MechFBGasDelta dgd[NGAS]{};
            dual_ns::run_stella_deposit(ev.loop_iter, NGAS, dloc, dsc, dP, dC, &dout, dgd);
            Dual Etot = Dual(0.0);
            for(int j = 0; j < NGAS; j++) {
                Dual v2 = dP[j].Vel[0] * dP[j].Vel[0] + dP[j].Vel[1] * dP[j].Vel[1] + dP[j].Vel[2] * dP[j].Vel[2];
                Etot += dP[j].Mass * dC[j].InternalEnergy + 0.5 * dP[j].Mass * v2;
            }
            dE_dvej_ad = Etot.d;
        }
#else
        double dE_dvej_ad = __enzyme_fwddiff<double>((void *)enzyme_total_energy_of_vej,
            ev.v_ej, 1.0, enzyme_const, ev.loop_iter, enzyme_const, ev.m_ej, enzyme_const, 1.0);
#endif
        rec("(4) AD energy-rate identity: d(E_gas_total)/d(v_ej) = M_ej v_ej (Enzyme / Dual AD)",
            std::fabs(dE_dvej_ad - dE_dvej_exact) / std::fmax(dE_dvej_exact, 1e-30), where);

        /* Row (5): AD cold-ejecta invariance d(E_gas_total - E_0)/d(u_0) == 0
           Under PLANT_DOUBLE_DILUTION_BUG, E_gas_total - E_0 = E_ej - sum_j dm_j u_0j, so d/d(u_scale) = -sum_j dm_j u_0j != 0! */
        double u0_scale_ref = 0.0;
        for(int j = 0; j < NGAS; j++) { u0_scale_ref += ev.m_ej * cl.u_init[j]; }
#ifdef COFACTOR_DUAL_AD
        double dGain_du_ad = 0.0;
        {
            dual_ns::MechFBCallScalars dsc{};
            dsc.common = {Dual(1.0), Dual(1.0), Dual(1.0)};
            dsc.unit_length_in_kpc = Dual(1.0e-3);
            dsc.unit_density_in_NHcgs = Dual(29.9);
            dsc.unit_energy_in_cgs = Dual(1.989e43);
            dsc.unit_mass_in_solar = Dual(1.0);
            dsc.unit_vel_in_kms = Dual(1.0);
            dsc.SolarAbundances0 = Dual(0.014);
            dual_ns::particle_data dP[NGAS]{};
            dual_ns::gas_cell_data dC[NGAS]{};
            Dual u_scale(1.0, 1.0); /* seed d/du_scale = 1 */
            Dual E0_d = Dual(0.0);
            for(int j = 0; j < NGAS; j++) {
                dP[j].Type = 0; dP[j].Mass = Dual(cl.mass[j]); dP[j].KernelRadius = Dual(cl.hsml[j]);
                for(int k = 0; k < 3; k++) { dP[j].Pos[k] = Dual(cl.pos[j][k]); dP[j].Vel[k] = Dual(cl.vel[j][k]); }
                dC[j].Density = Dual(cl.rho[j]);
                dC[j].InternalEnergy = dC[j].InternalEnergyPred = cl.u_init[j] * u_scale;
                Dual v2 = dP[j].Vel[0] * dP[j].Vel[0] + dP[j].Vel[1] * dP[j].Vel[1] + dP[j].Vel[2] * dP[j].Vel[2];
                E0_d += dP[j].Mass * dC[j].InternalEnergy + 0.5 * dP[j].Mass * v2;
            }
            dual_ns::MechFBLocalIn dloc{};
            dloc.Pos = {{Dual(0.02), Dual(-0.03), Dual(0.01)}};
            dloc.Vel = {{Dual(0.0), Dual(0.0), Dual(0.0)}};
            dloc.Msne = Dual(ev.m_ej);
            dloc.KernelRadius = Dual(0.55);
            dloc.V_i = Dual(0.01);
            dloc.SNe_v_ejecta = Dual(ev.v_ej);
            dloc.TimeBin = 8;
            dual_ns::MechFBOut dout{};
            dual_ns::MechFBGasDelta dgd[NGAS]{};
            dual_ns::run_stella_deposit(ev.loop_iter, NGAS, dloc, dsc, dP, dC, &dout, dgd);
            Dual Ef_d = Dual(0.0);
            for(int j = 0; j < NGAS; j++) {
                Dual v2 = dP[j].Vel[0] * dP[j].Vel[0] + dP[j].Vel[1] * dP[j].Vel[1] + dP[j].Vel[2] * dP[j].Vel[2];
                Ef_d += dP[j].Mass * dC[j].InternalEnergy + 0.5 * dP[j].Mass * v2;
            }
            dGain_du_ad = (Ef_d - E0_d).d;
        }
#else
        double dGain_du_ad = __enzyme_fwddiff<double>((void *)enzyme_net_gain_of_uscale,
            1.0, 1.0, enzyme_const, ev.loop_iter, enzyme_const, ev.m_ej, enzyme_const, ev.v_ej);
#endif
        rec("(5) AD cold-ejecta invariance: d(E_gas_total - E_0)/d(u_0) = 0 (no ambient-u creation/loss)",
            std::fabs(dGain_du_ad) / std::fmax(u0_scale_ref, 1e-30), where);

        /* Row (6): AD Galilean boost invariance across simultaneous star + gas velocity boost u_boost */
        double max_boost_err = 0.0;
        for(int axis = 0; axis < 3; axis++) {
#ifdef COFACTOR_DUAL_AD
            dual_ns::MechFBCallScalars dsc{};
            dsc.common = {Dual(1.0), Dual(1.0), Dual(1.0)};
            dsc.unit_length_in_kpc = Dual(1.0e-3);
            dsc.unit_density_in_NHcgs = Dual(29.9);
            dsc.unit_energy_in_cgs = Dual(1.989e43);
            dsc.unit_mass_in_solar = Dual(1.0);
            dsc.unit_vel_in_kms = Dual(1.0);
            dsc.SolarAbundances0 = Dual(0.014);
            Dual ub[3] = {Dual(0.0), Dual(0.0), Dual(0.0)};
            ub[axis].d = 1.0;
            dual_ns::particle_data dP[NGAS]{};
            dual_ns::gas_cell_data dC[NGAS]{};
            for(int j = 0; j < NGAS; j++) {
                dP[j].Type = 0; dP[j].Mass = Dual(cl.mass[j]); dP[j].KernelRadius = Dual(cl.hsml[j]);
                for(int k = 0; k < 3; k++) { dP[j].Pos[k] = Dual(cl.pos[j][k]); dP[j].Vel[k] = Dual(cl.vel[j][k]) + ub[k]; }
                dC[j].Density = Dual(cl.rho[j]);
                dC[j].InternalEnergy = dC[j].InternalEnergyPred = Dual(cl.u_init[j]);
            }
            dual_ns::MechFBLocalIn dloc{};
            dloc.Pos = {{Dual(0.02), Dual(-0.03), Dual(0.01)}};
            dloc.Vel = {{Dual(v_star[0]) + ub[0], Dual(v_star[1]) + ub[1], Dual(v_star[2]) + ub[2]}};
            dloc.Msne = Dual(ev.m_ej);
            dloc.KernelRadius = Dual(0.55);
            dloc.V_i = Dual(0.01);
            dloc.SNe_v_ejecta = Dual(ev.v_ej);
            dloc.TimeBin = 8;
            dual_ns::MechFBOut dout{};
            dual_ns::MechFBGasDelta dgd[NGAS]{};
            dual_ns::run_stella_deposit(ev.loop_iter, NGAS, dloc, dsc, dP, dC, &dout, dgd);
            for(int j = 0; j < NGAS; j++) {
                for(int k = 0; k < 3; k++) {
                    Dual v_rel = dP[j].Vel[k] - ub[k];
                    max_boost_err = std::fmax(max_boost_err, std::fabs(v_rel.d) / std::fmax(ev.v_ej, 1.0));
                }
                max_boost_err = std::fmax(max_boost_err, std::fabs(dC[j].InternalEnergy.d) / std::fmax(dC[j].InternalEnergy.v, 1.0));
            }
#else
            double u0[3] = {0, 0, 0}, du[3] = {0, 0, 0}, y0[4 * NGAS] = {0}, dy[4 * NGAS] = {0};
            du[axis] = 1.0;
            __enzyme_fwddiff<void>((void *)enzyme_boosted_state, enzyme_dup, u0, du,
                enzyme_const, ev.loop_iter, enzyme_const, ev.m_ej, enzyme_const, ev.v_ej, enzyme_dup, y0, dy);
            for(int j = 0; j < NGAS; j++) {
                for(int k = 0; k < 3; k++) {
                    max_boost_err = std::fmax(max_boost_err, std::fabs(dy[4 * j + k]) / std::fmax(ev.v_ej, 1.0));
                }
                max_boost_err = std::fmax(max_boost_err, std::fabs(dy[4 * j + 3]) / std::fmax(std::fabs(y0[4 * j + 3]), 1.0));
            }
#endif
        }
        rec("(6) AD Galilean boost invariance: d(v_f - u, u_f)/d(u) = 0 across star+cloud boost", max_boost_err, where);
    }

    return cofactor_report("gizmo/stella_cloud_wind_fb");
}
