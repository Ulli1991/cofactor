/* euler1d.h: a small finite-volume solver for the 1D Euler equations of an ideal gas.
 *
 * Second order in space and time (MUSCL-Hancock): limited slopes of the primitive variables, a half-step predictor
 * that uses the hand-coded flux Jacobian, a Rusanov flux evaluated in the frame of the face. The mesh is periodic
 * and translates with one uniform velocity w (w = 0 is a fixed mesh). An implicit cooling term and a gradient
 * operator with its hand-coded adjoint complete the set of hand-written pieces.
 *
 * State of a cell: U = (rho, m, E) = (mass density, momentum density, total energy density).
 *
 * The blocks under "#ifdef BUG_..." are planted bugs for the cofactor example in .cofactor/checks/claims. Each one
 * breaks one kind of claim, except BUG_PREDICTOR_FULL_STEP, which breaks the accuracy of the scheme and no claim.
 * Without any BUG_ macro the code is the clean solver.
 */
#ifndef EULER1D_H
#define EULER1D_H
#include <cmath>

/* EULER1D_CORE_BEGIN */

/* ---------------------------------------------------------------- equation of state and frame changes */
static inline double thermal_energy(const double U[3])
{
    return U[2] - 0.5 * U[1] * U[1] / U[0];
}

static inline double pressure(const double U[3], double gamma)
{
    return (gamma - 1.0) * thermal_energy(U);
}

static inline double sound_speed(const double U[3], double gamma)
{
    return std::sqrt(gamma * pressure(U, gamma) / U[0]);
}

static inline void cons_to_prim(const double U[3], double gamma, double W[3]) /* W = (rho, u, p) */
{
    W[0] = U[0];
    W[1] = U[1] / U[0];
    W[2] = pressure(U, gamma);
}

static inline void prim_to_cons(const double W[3], double gamma, double U[3])
{
    U[0] = W[0];
    U[1] = W[0] * W[1];
    U[2] = W[2] / (gamma - 1.0) + 0.5 * W[0] * W[1] * W[1];
}

/* hand-coded (dU/dW) dW: the conserved slope that belongs to a primitive slope */
static inline void prim_slope_to_cons(const double W[3], const double dW[3], double gamma, double dU[3])
{
    dU[0] = dW[0];
    dU[1] = W[1] * dW[0] + W[0] * dW[1];
    dU[2] = dW[2] / (gamma - 1.0) + 0.5 * W[1] * W[1] * dW[0] + W[0] * W[1] * dW[1];
}

/* the same gas seen from a frame in which every velocity is larger by V */
static inline void boost(const double U[3], double V, double Ub[3])
{
    Ub[0] = U[0];
    Ub[1] = U[1] + U[0] * V;
    Ub[2] = U[2] + V * U[1] + 0.5 * U[0] * V * V;
}

/* ---------------------------------------------------------------- physical flux and its hand-coded Jacobian */
static inline void euler_flux(const double U[3], double gamma, double F[3])
{
    double u = U[1] / U[0];
    double p = pressure(U, gamma);
    F[0] = U[1];
    F[1] = U[1] * u + p;
    F[2] = (U[2] + p) * u;
}

/* A[k][l] = dF_k / dU_l, derived by hand */
static inline void euler_flux_jacobian(const double U[3], double gamma, double A[3][3])
{
    double u = U[1] / U[0];
    double H = (U[2] + pressure(U, gamma)) / U[0];
    double gm1 = gamma - 1.0;
#ifdef BUG_JACOBIAN_EIGHTH_DIGIT
    double c10 = 0.49999999 * (gamma - 3.0); /* planted: 0.49999999 for 0.5, a relative error of 2e-8 in one coefficient */
#else
    double c10 = 0.5 * (gamma - 3.0);
#endif
    A[0][0] = 0.0;
    A[0][1] = 1.0;
    A[0][2] = 0.0;
    A[1][0] = c10 * u * u;
    A[1][1] = (3.0 - gamma) * u;
    A[1][2] = gm1;
    A[2][0] = u * (0.5 * gm1 * u * u - H);
    A[2][1] = H - gm1 * u * u;
    A[2][2] = gamma * u;
}

/* ---------------------------------------------------------------- booked thermal energy */
/* change of the thermal energy density that belongs to a change dU of the conserved state: (d e_th / dU) . dU */
static inline double thermal_energy_change(const double U[3], const double dU[3])
{
    double u = U[1] / U[0];
#ifdef BUG_BOOKING_KINETIC_TERM
    return dU[2] - u * dU[1] + u * u * dU[0]; /* planted: the factor 1/2 of the kinetic term is missing */
#else
    return dU[2] - u * dU[1] + 0.5 * u * u * dU[0];
#endif
}

/* ---------------------------------------------------------------- interface flux for a pair of cells */
/* Flux of (mass, momentum, energy) that leaves cell i through its face towards cell j. n = +1 if j lies to the right
   of i, n = -1 if it lies to the left; w is the velocity of the face. The flux is evaluated in the frame of the face
   and transformed back. Claimed: pair_flux(Ui, Uj, n) = -pair_flux(Uj, Ui, -n), and pair_flux(U, U, n) = n (f(U) - w U). */
static inline void pair_flux(const double Ui[3], const double Uj[3], double n, double w, double gamma, double F[3])
{
    double Vi[3], Vj[3], fi[3], fj[3], G[3];
    boost(Ui, -w, Vi);
    boost(Uj, -w, Vj);
    Vi[1] *= n; /* momentum along the normal that points from i to j */
    Vj[1] *= n;
#ifdef BUG_HARDCODED_GAMMA
    euler_flux(Vi, 1.4, fi); /* planted: adiabatic index typed as a number instead of the parameter */
    euler_flux(Vj, 1.4, fj);
#else
    euler_flux(Vi, gamma, fi);
    euler_flux(Vj, gamma, fj);
#endif
    double si = std::fabs(Vi[1] / Vi[0]) + sound_speed(Vi, gamma);
    double sj = std::fabs(Vj[1] / Vj[0]) + sound_speed(Vj, gamma);
#ifdef BUG_LAB_FRAME_SIGNAL_SPEED
    si = std::fabs(Ui[1] / Ui[0]) + sound_speed(Vi, gamma); /* planted: gas velocity in the lab frame, not relative to the face */
    sj = std::fabs(Uj[1] / Uj[0]) + sound_speed(Vj, gamma);
#endif
    double s = std::fmax(si, sj);
#ifdef BUG_ONE_SIDED_SIGNAL_SPEED
    s = si; /* planted: signal speed of the cell itself instead of the larger one of the pair */
#endif
    for(int k = 0; k < 3; k++) {G[k] = 0.5 * (fi[k] + fj[k]) - 0.5 * s * (Vj[k] - Vi[k]);}
    F[0] = G[0];
    F[1] = n * G[1] + w * G[0];
    F[2] = G[2] + w * n * G[1] + 0.5 * w * w * G[0];
}

/* ---------------------------------------------------------------- one time step */
static inline double limited_slope(double a, double b) /* van Leer: harmonic mean of the one-sided differences */
{
    if(a * b <= 0.0) {return 0.0;}
    return 2.0 * a * b / (a + b);
}

/* largest stable time step for the Courant number cfl */
static inline double euler1d_max_dt(const double *U, int n, double dx, double w, double gamma, double cfl)
{
    double smax = 0.0;
    for(int i = 0; i < n; i++)
    {
        double s = std::fabs(U[3 * i + 1] / U[3 * i] - w) + sound_speed(U + 3 * i, gamma);
        if(s > smax) {smax = s;}
    }
    return cfl * dx / smax;
}

/* One step of length dt for n cells of width dx on a periodic mesh that moves with velocity w.
   U, U1: 3 n values (rho, m, E per cell); work: 6 n values of scratch space.
   Returns the booked change of the total thermal energy, sum over cells of dx * thermal_energy_change. */
static inline double euler1d_step(const double *U, int n, double dx, double dt, double w, double gamma, double *U1, double *work)
{
    double *UL = work, *UR = work + 3 * n; /* states at the left and right face of each cell at the half step */
    for(int i = 0; i < n; i++)
    {
        int im = (i + n - 1) % n, ip = (i + 1) % n;
        double Wm[3], W0[3], Wp[3], dW[3], V[3], dV[3], VL[3], VR[3], A[3][3];
        cons_to_prim(U + 3 * im, gamma, Wm);
        cons_to_prim(U + 3 * i, gamma, W0);
        cons_to_prim(U + 3 * ip, gamma, Wp);
        for(int k = 0; k < 3; k++) {dW[k] = limited_slope(W0[k] - Wm[k], Wp[k] - W0[k]);}
        W0[1] -= w; /* the predictor is done in the frame of the mesh */
        prim_to_cons(W0, gamma, V);
        prim_slope_to_cons(W0, dW, gamma, dV);
        euler_flux_jacobian(V, gamma, A);
        for(int k = 0; k < 3; k++)
        {
            double adv = A[k][0] * dV[0] + A[k][1] * dV[1] + A[k][2] * dV[2];
#ifdef BUG_PREDICTOR_FULL_STEP
            adv *= 2.0; /* planted: the predictor advances by dt instead of dt/2. No claim checked by cofactor covers this. */
#endif
            VL[k] = V[k] - 0.5 * dV[k] - 0.5 * (dt / dx) * adv;
            VR[k] = V[k] + 0.5 * dV[k] - 0.5 * (dt / dx) * adv;
        }
        boost(VL, w, UL + 3 * i);
        boost(VR, w, UR + 3 * i);
    }
    double heat = 0.0;
    for(int i = 0; i < n; i++)
    {
        int im = (i + n - 1) % n, ip = (i + 1) % n;
        double Fp[3], Fm[3], dU[3];
        pair_flux(UR + 3 * i, UL + 3 * ip, 1.0, w, gamma, Fp);  /* through the right face, towards cell i+1 */
        pair_flux(UL + 3 * i, UR + 3 * im, -1.0, w, gamma, Fm); /* through the left face, towards cell i-1 */
        for(int k = 0; k < 3; k++)
        {
            dU[k] = -(dt / dx) * (Fp[k] + Fm[k]);
            U1[3 * i + k] = U[3 * i + k] + dU[k];
        }
        heat += dx * thermal_energy_change(U + 3 * i, dU);
    }
    return heat;
}

/* ---------------------------------------------------------------- implicit cooling (backward Euler, Newton) */
/* d e / dt = -cool_rate, with e the thermal energy density and T = (gamma - 1) e / rho */
static inline double cool_rate(double e, double rho, double gamma, double kc, double Teq)
{
    double T = (gamma - 1.0) * e / rho;
    return kc * rho * rho * (T * std::sqrt(T) - Teq * std::sqrt(Teq));
}

static inline double cool_residual(double e1, double e0, double rho, double dt, double gamma, double kc, double Teq)
{
    return e1 - e0 + dt * cool_rate(e1, rho, gamma, kc, Teq);
}

/* hand-coded d(cool_residual)/d(e1) for the Newton iteration */
static inline double cool_residual_de(double e1, double rho, double dt, double gamma, double kc)
{
    double T = (gamma - 1.0) * e1 / rho;
#ifdef BUG_NEWTON_JACOBIAN
    return 1.0 + dt * kc * rho * rho * 1.5 * std::sqrt(T); /* planted: the factor dT/de = (gamma - 1) / rho is missing */
#else
    return 1.0 + dt * kc * rho * rho * 1.5 * std::sqrt(T) * (gamma - 1.0) / rho;
#endif
}

static inline double cool_implicit(double e0, double rho, double dt, double gamma, double kc, double Teq, int *iterations)
{
    double e1 = e0;
    int it = 0;
    while(it < 200)
    {
        double de = -cool_residual(e1, e0, rho, dt, gamma, kc, Teq) / cool_residual_de(e1, rho, dt, gamma, kc);
        e1 += de;
        it++;
        if(std::fabs(de) <= 1e-14 * std::fabs(e1)) {break;}
    }
    if(iterations) {*iterations = it;}
    return e1;
}

/* ---------------------------------------------------------------- gradient operator and its adjoint */
/* g = D q: central differences at the cell centres x[0..n-1] (any spacing), one-sided in the first and last cell */
static inline void gradient_op(const double *q, const double *x, int n, double *g)
{
    g[0] = (q[1] - q[0]) / (x[1] - x[0]);
    for(int i = 1; i < n - 1; i++) {g[i] = (q[i + 1] - q[i - 1]) / (x[i + 1] - x[i - 1]);}
    g[n - 1] = (q[n - 1] - q[n - 2]) / (x[n - 1] - x[n - 2]);
}

/* q = D^T g, written by hand */
static inline void gradient_op_adjoint(const double *g, const double *x, int n, double *q)
{
    for(int i = 0; i < n; i++) {q[i] = 0.0;}
    double c = g[0] / (x[1] - x[0]);
    q[1] += c;
    q[0] -= c;
    for(int i = 1; i < n - 1; i++)
    {
        c = g[i] / (x[i + 1] - x[i - 1]);
        q[i + 1] += c;
        q[i - 1] -= c;
    }
#ifdef BUG_ADJOINT_BOUNDARY
    c = g[n - 1] / (x[n - 1] - x[n - 3]); /* planted: the last cell uses the spacing of the interior stencil */
#else
    c = g[n - 1] / (x[n - 1] - x[n - 2]);
#endif
    q[n - 1] += c;
    q[n - 2] -= c;
}

/* EULER1D_CORE_END */

#endif /* EULER1D_H */
