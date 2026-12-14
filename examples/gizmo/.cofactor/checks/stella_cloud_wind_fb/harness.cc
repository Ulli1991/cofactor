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
#include "cofactor_ad.h"
#include "cofactor_checks.h"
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
#undef double
} // namespace dual_ns
namespace ad_ns = dual_ns;
#else
namespace ad_ns = primal_ns;
#endif

/* Complete Stella 3-pass coupling (-2 -> -1 -> loop_iteration) + host scatter (mechanical_fb.cc:230-303),
   parameterised over namespace traits so primal_ns and ad_ns share a single implementation. */
template <typename Real, typename LocalIn, typename CallScalars, typename PData, typename CData, typename Out, typename GasDelta, typename PairSetup, typename PairKernel, typename TakesDep, typename CellDU, typename CellUPred>
static void run_stella_deposit_impl(
    int loop_iteration, /* 1 = continuous thermal stellar wind / AGB; 0 = SN / Type Ia */
    int n_gas,
    LocalIn loc,
    const CallScalars &sc,
    PData *P,
    CData *CellP,
    Out *out_final,
    GasDelta *gd,
    PairSetup setup_fn,
    PairKernel pair_fn,
    TakesDep takes_fn,
    CellDU du_fn,
    CellUPred upred_fn)
{
    for(int j = 0; j < n_gas; j++) { gd[j] = GasDelta{}; }
    for(int k = 0; k < AREA_WEIGHTED_SUM_ELEMENTS; k++) { loc.Area_weighted_sum[k] = Real(0.0); }

    /* Pass -2: kernel weights & weighted mean direction */
    decltype(auto) m_m2 = typename std::decay<decltype(loc)>::type{};
    (void)m_m2;
    auto run_pass = [&](int mode, Out &out_p) {
        using SourceMode = typename std::conditional<std::is_same<Real, double>::value,
                                                     primal_ns::MechFBSourceMode,
                                                     ad_ns::MechFBSourceMode>::type;
        SourceMode sm{};
        setup_fn(loc, mode, sc, sm);
        for(int j = 0; j < n_gas; j++) {
            Vec3<Real> dp = {{loc.Pos[0] - P[j].Pos[0], loc.Pos[1] - P[j].Pos[1], loc.Pos[2] - P[j].Pos[2]}};
            Real r2 = dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2];
            pair_fn(loc, sm, mode, j, P, CellP, sc, gd, nullptr, n_gas, n_gas, dp, r2, out_p);
        }
    };

    Out out_m2{};
    run_pass(-2, out_m2);
    for(int k = 0; k < 7; k++) { loc.Area_weighted_sum[k] = out_m2.Area_weighted_sum[k]; }

    /* Pass -1: balanced direction norms |w (r - m)| and relative-velocity moments */
    Out out_m1{};
    run_pass(-1, out_m1);
    for(int k = 7; k < AREA_WEIGHTED_SUM_ELEMENTS; k++) { loc.Area_weighted_sum[k] = out_m1.Area_weighted_sum[k]; }

    /* Pass >= 0: actual mass, metal, momentum & thermal residual coupling */
    *out_final = Out{};
    run_pass(loop_iteration, *out_final);

    /* Host scatter (verbatim Stella arm from mechanical_fb.cc:230-303) */
    for(int j = 0; j < n_gas; j++) {
        if(gd[j].N_injected <= 0) { continue; }
        Real m0 = P[j].Mass, dm = gd[j].m_injected, mf = m0 + dm;
        for(int k = 0; k < NUM_METAL_SPECIES; k++) {
            P[j].Metallicity[k] = (m0 / mf) * P[j].Metallicity[k] + (1.0 / mf) * gd[j].Z_injected[k];
        }
        P[j].Mass = mf;
        CellP[j].InternalEnergy *= m0 / mf;
        CellP[j].InternalEnergyPred *= m0 / mf;
        Real dTE = gd[j].TE_injected;
        {
            Real p0_2 = Real(0.0), pf_2 = Real(0.0);
            for(int k = 0; k < 3; k++) {
                Real p0_k = m0 * P[j].Vel[k] / sc.common.cf_atime;
                Real pf_k = p0_k + gd[j].p_injected[k];
                p0_2 += p0_k * p0_k;
                pf_2 += pf_k * pf_k;
            }
            dTE += gd[j].KE_injected - (pf_2 / (2.0 * mf) - p0_2 / (2.0 * m0));
        }
        if(takes_fn(dTE, dm)) {
            Real dU = du_fn(m0, mf, dm, CellP[j].InternalEnergy, &dTE);
            CellP[j].InternalEnergyPred = upred_fn(CellP[j].InternalEnergyPred, dU, dTE, m0, mf);
            CellP[j].InternalEnergy += dU;
        }
        Real dKE = gd[j].KE_injected;
        if(dKE != 0 || gd[j].p_injected[0] != 0 || gd[j].p_injected[1] != 0 || gd[j].p_injected[2] != 0) {
            for(int k = 0; k < 3; k++) {
                Real dv = (-dm / mf) * P[j].Vel[k] + (1.0 / mf) * gd[j].p_injected[k] * sc.common.cf_atime;
                P[j].Vel[k] += dv;
                CellP[j].VelPred[k] += dv;
                P[j].dp[k] += gd[j].p_injected[k] * sc.common.cf_atime;
            }
        }
    }
}

struct PrimalBackend {
    using Real = double;
    using CallScalars = primal_ns::MechFBCallScalars;
    using LocalIn = primal_ns::MechFBLocalIn;
    using PData = primal_ns::particle_data;
    using CData = primal_ns::gas_cell_data;
    using Out = primal_ns::MechFBOut;
    using GasDelta = primal_ns::MechFBGasDelta;
    static void deposit(int loop_iter, int n_gas, LocalIn loc, const CallScalars &sc, PData *P, CData *C, Out *out, GasDelta *gd) {
        run_stella_deposit_impl<Real>(loop_iter, n_gas, loc, sc, P, C, out, gd,
            primal_ns::mechanical_fb_per_source_setup,
            [](const auto &l, const auto &sm, int m, int j, auto *p, auto *c, const auto &s, auto *g, std::nullptr_t, int ng, int ng2, const auto &dp, auto r2, auto &o) {
                primal_ns::mechanical_fb_pair_kernel(l, sm, m, j, p, c, s, g, nullptr, ng, ng2, dp, r2, o);
            },
            primal_ns::mechfb_cell_takes_deposit,
            primal_ns::mechfb_cell_dU,
            primal_ns::mechfb_cell_u_pred_after);
    }
};

struct ADBackend {
    using Real = cofactor::ADScalar;
    using CallScalars = ad_ns::MechFBCallScalars;
    using LocalIn = ad_ns::MechFBLocalIn;
    using PData = ad_ns::particle_data;
    using CData = ad_ns::gas_cell_data;
    using Out = ad_ns::MechFBOut;
    using GasDelta = ad_ns::MechFBGasDelta;
    static void deposit(int loop_iter, int n_gas, LocalIn loc, const CallScalars &sc, PData *P, CData *C, Out *out, GasDelta *gd) {
        run_stella_deposit_impl<Real>(loop_iter, n_gas, loc, sc, P, C, out, gd,
            ad_ns::mechanical_fb_per_source_setup,
            [](const auto &l, const auto &sm, int m, int j, auto *p, auto *c, const auto &s, auto *g, std::nullptr_t, int ng, int ng2, const auto &dp, auto r2, auto &o) {
                ad_ns::mechanical_fb_pair_kernel(l, sm, m, j, p, c, s, g, nullptr, ng, ng2, dp, r2, o);
            },
            ad_ns::mechfb_cell_takes_deposit,
            ad_ns::mechfb_cell_dU,
            ad_ns::mechfb_cell_u_pred_after);
    }
};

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

template <typename Backend>
static typename Backend::CallScalars make_scalars()
{
    using R = typename Backend::Real;
    typename Backend::CallScalars sc{};
    sc.common = {R(1.0), R(1.0), R(1.0)}; /* physical isolated Stella molecular cloud (cf_atime = 1) */
    sc.unit_length_in_kpc = R(1.0e-3);    /* 1 pc */
    sc.unit_density_in_NHcgs = R(29.9);
    sc.unit_energy_in_cgs = R(1.989e43);  /* 1 Msun * (1 km/s)^2 */
    sc.unit_mass_in_solar = R(1.0);       /* 1 Msun */
    sc.unit_vel_in_kms = R(1.0);          /* 1 km/s */
    sc.SolarAbundances0 = R(0.014);
    return sc;
}

template <typename Backend>
static typename Backend::Real eval_total_energy(
    const CloudSetup &cl, int loop_iter, double m_ej,
    typename Backend::Real v_ej, typename Backend::Real u_scale)
{
    using R = typename Backend::Real;
    auto sc = make_scalars<Backend>();
    typename Backend::PData P[NGAS]{};
    typename Backend::CData CellP[NGAS]{};
    for(int j = 0; j < NGAS; j++) {
        P[j].Type = 0; P[j].Mass = R(cl.mass[j]); P[j].KernelRadius = R(cl.hsml[j]);
        for(int k = 0; k < 3; k++) { P[j].Pos[k] = R(cl.pos[j][k]); P[j].Vel[k] = R(cl.vel[j][k]); }
        for(int k = 0; k < NUM_METAL_SPECIES; k++) { P[j].Metallicity[k] = R(0.014 * (1.0 + 0.02 * k) / NUM_METAL_SPECIES); }
        CellP[j].Density = R(cl.rho[j]);
        CellP[j].InternalEnergy = CellP[j].InternalEnergyPred = cl.u_init[j] * u_scale;
    }
    typename Backend::LocalIn loc{};
    loc.Pos = {{R(0.02), R(-0.03), R(0.01)}};
    loc.Vel = {{R(0.0), R(0.0), R(0.0)}};
    loc.Msne = R(m_ej);
    loc.KernelRadius = R(0.55);
    loc.V_i = R(0.01);
    loc.SNe_v_ejecta = v_ej;
    loc.TimeBin = 8;
    for(int k = 0; k < NUM_METAL_SPECIES; k++) { loc.yields[k] = R(0.02 * (k + 1) / NUM_METAL_SPECIES); }
    typename Backend::Out out{};
    typename Backend::GasDelta gd[NGAS]{};
    Backend::deposit(loop_iter, NGAS, loc, sc, P, CellP, &out, gd);
    R Etot = R(0.0);
    for(int j = 0; j < NGAS; j++) {
        R v2 = P[j].Vel[0] * P[j].Vel[0] + P[j].Vel[1] * P[j].Vel[1] + P[j].Vel[2] * P[j].Vel[2];
        Etot += P[j].Mass * CellP[j].InternalEnergy + 0.5 * P[j].Mass * v2;
    }
    return Etot;
}

template <typename Backend>
static typename Backend::Real eval_net_gain(
    const CloudSetup &cl, int loop_iter, double m_ej, double v_ej,
    typename Backend::Real u_scale)
{
    using R = typename Backend::Real;
    R E0 = R(0.0);
    for(int j = 0; j < NGAS; j++) {
        double v2 = cl.vel[j][0] * cl.vel[j][0] + cl.vel[j][1] * cl.vel[j][1] + cl.vel[j][2] * cl.vel[j][2];
        E0 += cl.mass[j] * (cl.u_init[j] * u_scale) + 0.5 * cl.mass[j] * v2;
    }
    return eval_total_energy<Backend>(cl, loop_iter, m_ej, R(v_ej), u_scale) - E0;
}

template <typename Backend>
static void eval_boosted_state(
    const CloudSetup &cl, const double v_star[3], int loop_iter, double m_ej, double v_ej,
    const typename Backend::Real *u_boost, typename Backend::Real *out_vec)
{
    using R = typename Backend::Real;
    auto sc = make_scalars<Backend>();
    typename Backend::PData P[NGAS]{};
    typename Backend::CData CellP[NGAS]{};
    for(int j = 0; j < NGAS; j++) {
        P[j].Type = 0; P[j].Mass = R(cl.mass[j]); P[j].KernelRadius = R(cl.hsml[j]);
        for(int k = 0; k < 3; k++) { P[j].Pos[k] = R(cl.pos[j][k]); P[j].Vel[k] = R(cl.vel[j][k]) + u_boost[k]; }
        CellP[j].Density = R(cl.rho[j]);
        CellP[j].InternalEnergy = CellP[j].InternalEnergyPred = R(cl.u_init[j]);
    }
    typename Backend::LocalIn loc{};
    loc.Pos = {{R(0.02), R(-0.03), R(0.01)}};
    loc.Vel = {{R(v_star[0]) + u_boost[0], R(v_star[1]) + u_boost[1], R(v_star[2]) + u_boost[2]}};
    loc.Msne = R(m_ej);
    loc.KernelRadius = R(0.55);
    loc.V_i = R(0.01);
    loc.SNe_v_ejecta = R(v_ej);
    loc.TimeBin = 8;
    typename Backend::Out out{};
    typename Backend::GasDelta gd[NGAS]{};
    Backend::deposit(loop_iter, NGAS, loc, sc, P, CellP, &out, gd);
    for(int j = 0; j < NGAS; j++) {
        for(int k = 0; k < 3; k++) { out_vec[4 * j + k] = P[j].Vel[k] - u_boost[k]; }
        out_vec[4 * j + 3] = CellP[j].InternalEnergy;
    }
}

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
    auto sc = make_scalars<PrimalBackend>();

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
        PrimalBackend::deposit(ev.loop_iter, NGAS, loc, sc, P, CellP, &out, gd);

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
        double dE_dvej_ad = cofactor::fwd_deriv(
            [&](double v) { return eval_total_energy<PrimalBackend>(cl, ev.loop_iter, ev.m_ej, v, 1.0); },
            [&](cofactor::ADScalar v) { return eval_total_energy<ADBackend>(cl, ev.loop_iter, ev.m_ej, v, cofactor::ADScalar(1.0)); },
            ev.v_ej);
        rec("(4) AD energy-rate identity: d(E_gas_total)/d(v_ej) = M_ej v_ej (Enzyme / Dual AD)",
            std::fabs(dE_dvej_ad - dE_dvej_exact) / std::fmax(dE_dvej_exact, 1e-30), where);

        /* Row (5): AD cold-ejecta invariance d(E_gas_total - E_0)/d(u_0) == 0 */
        double u0_scale_ref = 0.0;
        for(int j = 0; j < NGAS; j++) { u0_scale_ref += ev.m_ej * cl.u_init[j]; }
        double dGain_du_ad = cofactor::fwd_deriv(
            [&](double us) { return eval_net_gain<PrimalBackend>(cl, ev.loop_iter, ev.m_ej, ev.v_ej, us); },
            [&](cofactor::ADScalar us) { return eval_net_gain<ADBackend>(cl, ev.loop_iter, ev.m_ej, ev.v_ej, us); },
            1.0);
        rec("(5) AD cold-ejecta invariance: d(E_gas_total - E_0)/d(u_0) = 0 (no ambient-u creation/loss)",
            std::fabs(dGain_du_ad) / std::fmax(u0_scale_ref, 1e-30), where);

        /* Row (6): AD Galilean boost invariance across simultaneous star + gas velocity boost u_boost */
        const double u0[3] = {0.0, 0.0, 0.0};
        double y0[4 * NGAS] = {0}, J_boost[4 * NGAS][3] = {{0}};
        cofactor::fwd_jacobian(
            [&](const double *ub, double *out_v) {
                eval_boosted_state<PrimalBackend>(cl, v_star, ev.loop_iter, ev.m_ej, ev.v_ej, ub, out_v);
            },
            [&](const cofactor::ADScalar *ub, cofactor::ADScalar *out_v) {
                eval_boosted_state<ADBackend>(cl, v_star, ev.loop_iter, ev.m_ej, ev.v_ej, ub, out_v);
            },
            u0, 3, &J_boost[0][0], 4 * NGAS, y0);
        double max_boost_err = 0.0;
        for(int axis = 0; axis < 3; axis++) {
            for(int j = 0; j < NGAS; j++) {
                for(int k = 0; k < 3; k++) {
                    max_boost_err = std::fmax(max_boost_err, std::fabs(J_boost[4 * j + k][axis]) / std::fmax(ev.v_ej, 1.0));
                }
                max_boost_err = std::fmax(max_boost_err, std::fabs(J_boost[4 * j + 3][axis]) / std::fmax(std::fabs(y0[4 * j + 3]), 1.0));
            }
        }
        rec("(6) AD Galilean boost invariance: d(v_f - u, u_f)/d(u) = 0 across star+cloud boost", max_boost_err, where);
    }

    return cofactor_report("gizmo/stella_cloud_wind_fb");
}
