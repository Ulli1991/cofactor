"""stella_cloud_wind_fb: Stella small-molecular-cloud mechanical feedback & continuous thermal wind kernel,
copied verbatim from GIZMO (gku_stella_dev: src/mesh/kernel.h + src/galaxy_sf/mechanical_fb_{types,cell_energy,functions}.h).
Also builds a planted-bug variant representing the historical Stella double-dilution merge regression (17de80522),
where mechfb_pair_u_after_mass diluted u in the pair kernel on top of the host dilution, losing dm * u_0 of energy.

usage: python3 spec.py <gizmo_source> <out_dir> <manifest_dir> [--accept]"""
import sys
import extract


def spec(X, B):
    prefix = "src/" if (B / "src/galaxy_sf/mechanical_fb_functions.h").is_file() else ""
    K = prefix + "mesh/kernel.h"
    T = prefix + "galaxy_sf/mechanical_fb_types.h"
    E = prefix + "galaxy_sf/mechanical_fb_cell_energy.h"
    F = prefix + "galaxy_sf/mechanical_fb_functions.h"

    # 1. SPH/MFM kernel definitions and functions (mesh/kernel.h)
    X.block("ext_kernel_defs.h", K, "#if !defined(KERNEL_FUNCTION)", "#ifdef HYDRO_PARTITION_UNITY_IMPROVE_FD")
    X.functions("ext_kernel_fun.h", [
        (K, r"^(GIZMO_GPU_FUNCTION )?static inline void kernel_hinv\(",
         "static inline void kernel_hinv(double h, double *hinv, double *hinv3, double *hinv4)"),
        (K, r"^(GIZMO_GPU_FUNCTION )?static inline void kernel_main\(",
         "static inline void kernel_main(double u, double hinv3, double hinv4, double *wk, double *dwk, int mode)"),
    ])

    # 2. Per-gas delta accumulator struct (galaxy_sf/mechanical_fb_types.h)
    X.block("ext_mechfb_types.h", T, "#ifdef GALSF_FB_MECHANICAL", "#endif /* GALSF_FB_MECHANICAL */", include_stop=True)

    # 3. Stella cell-energy book & host update helpers (galaxy_sf/mechanical_fb_cell_energy.h), plus planted-bug variant
    X.functions("ext_mechfb_energy_clean.h", [
        (E, r"^KOKKOS_INLINE_FUNCTION int mechfb_retain_thermal\(",
         "KOKKOS_INLINE_FUNCTION int mechfb_retain_thermal(int loop_iteration)"),
        (E, r"^KOKKOS_INLINE_FUNCTION double mechfb_pair_residual_heat\(",
         "KOKKOS_INLINE_FUNCTION double mechfb_pair_residual_heat(int retain_thermal_flag, double pnorm, double U_thermal_residual_tocouple)"),
        (E, r"^KOKKOS_INLINE_FUNCTION double mechfb_pair_u_after_mass\(",
         "KOKKOS_INLINE_FUNCTION double mechfb_pair_u_after_mass(double u, double m0, double mf)"),
        (E, r"^KOKKOS_INLINE_FUNCTION double mechfb_pair_TE_injected\(",
         "KOKKOS_INLINE_FUNCTION double mechfb_pair_TE_injected(double m0, double mf, double u0, double u)"),
        (E, r"^KOKKOS_INLINE_FUNCTION int mechfb_cell_takes_deposit\(",
         "KOKKOS_INLINE_FUNCTION int mechfb_cell_takes_deposit(double dTE, double dm)"),
        (E, r"^KOKKOS_INLINE_FUNCTION double mechfb_cell_dU\(",
         "KOKKOS_INLINE_FUNCTION double mechfb_cell_dU(double m0, double mf, double dm, double u, double *dTE)"),
        (E, r"^KOKKOS_INLINE_FUNCTION double mechfb_cell_u_pred_after\(",
         "KOKKOS_INLINE_FUNCTION double mechfb_cell_u_pred_after(double u_pred, double dU, double dTE, double m0, double mf)"),
    ])
    X.variant(
        "ext_mechfb_energy_clean.h",
        "ext_mechfb_energy_bug.h",
        [(
            "#if !(defined(GALSF_RESOLVEDISM) && defined(GALSF_RESOLVEDISM_STELLAR_TABLES))",
            "#if 1 /* PLANTED BUG: pair-kernel dilution active on the Stella arm -> double dilution (-dm * u0) */",
        )],
    )

    # 4. Per-source setup, balanced mass-kernel share vector, and pair kernel (galaxy_sf/mechanical_fb_functions.h)
    X.block("ext_mechfb_structs.h", F, "#if defined(GALSF_FB_MECHANICAL_HEALPIX_WEIGHTS)", "/* Host-side helpers for the MechFBSpec")
    X.block("ext_mechfb_kernels.h", F, "/* share wk of the cell along its direction less the weighted mean direction",
            "#endif /* GALSF_FB_MECHANICAL */", expect_dropped=1)


if __name__ == "__main__":
    extract.run(spec, sys.argv)
