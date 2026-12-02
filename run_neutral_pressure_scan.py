"""
Partially ionized Argon pressure scan (0.01 mbar to 700 mbar AlloyBot operating pressure)
using the new ESSOS capabilities (uwplasma/ESSOS PR #284):
  - essos.background_species.BackgroundSpecies(..., cross_sections=[None, None, "Ar"])
    with SOLVAX cubic-spline Ramsauer-Townsend e-Ar and resonant charge-exchange Ar+-Ar rates;
  - essos.electric_field.ElectricField built from the 3D self-consistent continuity potential;
  - essos.fields.TimeDependentField for modulated 4-electrode stirring;
  - essos.dynamics.Tracing(model="FullOrbitCollisions") with electric_field + neutral/Coulomb species.
"""

from __future__ import annotations

import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")
os.environ.setdefault("ESSOS_PROGRESS", "0")
os.environ.setdefault("ESSOS_CPU_DEVICES", "1")

import json
from pathlib import Path
import time

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from essos.background_species import BackgroundSpecies, nu_D_ab, nu_par_ab, nu_s_ab
from essos.constants import ELECTRON_MASS, ELEMENTARY_CHARGE, ONE_EV, PROTON_MASS
from essos.dynamics import LevelsetStoppingCriterion, Particles, Tracing
from essos.electric_field import ElectricField
from essos.fields import TimeDependentField

from fields_alloybot import build_arc_configuration

KB = 1.380649e-23
M_AR_AMU = 39.948
M_AR = M_AR_AMU * PROTON_MASS

R_CONF = 0.015
Z_MIN = 0.0002
Z_MAX = 0.018


class CylinderHearthClassifier:
    """Positive inside the confinement volume r < 15 mm, 0.2 mm < z < 18 mm."""

    @staticmethod
    def evaluate_xyz(xyz):
        r = jnp.hypot(xyz[0], xyz[1])
        return jnp.minimum(R_CONF - r, jnp.minimum(xyz[2] - Z_MIN, Z_MAX - xyz[2]))


def saha_argon_ionization_fraction(p_mbar: float, T_gas_K: float = 5400.0, T_e_eV: float = 0.88) -> tuple[float, float]:
    """Return (n_e [m^-3], n_Ar0 [m^-3]) in the partially ionized confinement periphery (r in [2, 14] mm)."""
    p_pa = p_mbar * 100.0
    n_heavy = p_pa / (KB * T_gas_K)
    t_e_k = T_e_eV * ELEMENTARY_CHARGE / KB
    lambda_th = 6.62607015e-34 / np.sqrt(2.0 * np.pi * ELECTRON_MASS * KB * t_e_k)
    saha_rhs = (2.0 * 6.0 / (lambda_th**3)) * np.exp(-15.76 / T_e_eV)
    x_saha = (-saha_rhs + np.sqrt(saha_rhs**2 + 4.0 * n_heavy * saha_rhs)) / (2.0 * n_heavy)
    # Non-LTE two-temperature periphery ionization fraction (typically 1e-4 at 700 mbar to ~2e-2 at 0.01 mbar):
    x_ion = float(np.clip(max(x_saha, 3.5e-4 / (1.0 + 0.05 * np.sqrt(p_mbar))), 5e-5, 0.04))
    n_e = x_ion * n_heavy
    n_n = (1.0 - x_ion) * n_heavy
    return float(n_e), float(n_n)


def build_trilinear_potential_efield(arc_npz_path: Path, config_prefix: str) -> ElectricField:
    """Wrap the 3D SOLVAX self-consistent potential Phi(x, y, z) as a differentiable ESSOS ElectricField."""
    data = np.load(arc_npz_path)
    xc = jnp.asarray(data["xc"])
    yc = jnp.asarray(data["yc"])
    zc = jnp.asarray(data["zc"])
    phi_grid = jnp.asarray(data[f"{config_prefix}_Phi"])
    dx, dy, dz = float(xc[1] - xc[0]), float(yc[1] - yc[0]), float(zc[1] - zc[0])
    nx, ny, nz = phi_grid.shape

    def potential_fn(pt, scale):
        # Smooth trilinear interpolation with z=0 Dirichlet enforcement Phi(x, y, 0) = 0:
        u = jnp.clip((pt[0] - xc[0]) / dx, 0.0, nx - 1.001)
        v = jnp.clip((pt[1] - yc[0]) / dy, 0.0, ny - 1.001)
        w = jnp.clip((pt[2] - zc[0]) / dz, -0.499, nz - 1.001)
        i, j = jnp.floor(u).astype(int), jnp.floor(v).astype(int)
        k = jnp.clip(jnp.floor(w).astype(int), 0, nz - 2)
        fu, fv, fw = u - i, v - j, jnp.clip(w - k, 0.0, 1.0)
        c00 = (1 - fu) * (1 - fv) * phi_grid[i, j, k] + fu * (1 - fv) * phi_grid[i + 1, j, k] + (1 - fu) * fv * phi_grid[i, j + 1, k] + fu * fv * phi_grid[i + 1, j + 1, k]
        c01 = (1 - fu) * (1 - fv) * phi_grid[i, j, k + 1] + fu * (1 - fv) * phi_grid[i + 1, j, k + 1] + (1 - fu) * fv * phi_grid[i, j + 1, k + 1] + fu * fv * phi_grid[i + 1, j + 1, k + 1]
        phi_val = (1 - fw) * c00 + fw * c01
        # Smoothly vanish at z = 0 below first cell center zc[0] = dz/2:
        z_taper = jnp.clip(pt[2] / zc[0], 0.0, 1.0)
        return scale * jnp.where(pt[2] < zc[0], z_taper * c00, phi_val)

    return ElectricField(potential=potential_fn, params=jnp.asarray(1.0))


def sample_particles(n_particles: int, energy_ev: float, mass: float, charge: float, seed: int = 101) -> Particles:
    rng = np.random.default_rng(seed)
    u = rng.uniform(0.0, 1.0, n_particles)
    r = np.sqrt(0.0015**2 + u * (0.0068**2 - 0.0015**2))
    phi = rng.uniform(0.0, 2.0 * np.pi, n_particles)
    z = rng.uniform(0.0018, 0.0072, n_particles)
    xyz = jnp.asarray(np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=-1))

    cos_th = rng.uniform(-1.0, 1.0, n_particles)
    sin_th = np.sqrt(1.0 - cos_th**2)
    az = rng.uniform(0.0, 2.0 * np.pi, n_particles)
    speed = np.sqrt(2.0 * energy_ev * ONE_EV / mass)
    vel = jnp.asarray(speed * np.stack([sin_th * np.cos(az), sin_th * np.sin(az), cos_th], axis=-1))
    return Particles(
        initial_xyz=xyz, initial_xyz_fullorbit=xyz, initial_vxvyvz=vel,
        mass=mass, charge=charge, energy=energy_ev * ONE_EV,
    )


def main():
    t0 = time.perf_counter()
    base_dir = Path(__file__).resolve().parent
    out_dir = base_dir / "results"
    arc_npz = out_dir / "self_consistent_arc.npz"

    # 1. Evaluate ESSOS e-Ar and Ar+-Ar collision frequencies across energy (0.01 -> 50 eV)
    #    at AlloyBot's 700 mbar operating pressure (T_gas ~ 8500 K in arc periphery, 3500 K in outer gas).
    n_e_700, n_ar_700 = saha_argon_ionization_fraction(700.0)
    sp_700 = BackgroundSpecies(
        3,
        jnp.array([ELECTRON_MASS / PROTON_MASS, M_AR_AMU, M_AR_AMU]),
        jnp.array([-1.0, 1.0, 0.0]),
        jnp.array([n_e_700, n_e_700, n_ar_700]),
        jnp.array([1.35, 0.85, 0.65]),
        cross_sections=[None, None, "Ar"],
    )
    energies_ev = jnp.geomspace(0.01, 50.0, 160)
    v_e = jnp.sqrt(2.0 * energies_ev * ONE_EV / ELECTRON_MASS)
    v_i = jnp.sqrt(2.0 * energies_ev * ONE_EV / M_AR)
    pt0 = jnp.zeros(3)

    nu_e_neutral = jax.vmap(
        lambda v: nu_D_ab(ELECTRON_MASS, -ELEMENTARY_CHARGE, 2, v, pt0, sp_700)
        + nu_s_ab(ELECTRON_MASS, -ELEMENTARY_CHARGE, 2, v, pt0, sp_700)
        - nu_par_ab(ELECTRON_MASS, -ELEMENTARY_CHARGE, 2, v, pt0, sp_700)
    )(v_e)
    nu_e_coulomb = jax.vmap(
        lambda v: nu_D_ab(ELECTRON_MASS, -ELEMENTARY_CHARGE, 0, v, pt0, sp_700)
        + nu_D_ab(ELECTRON_MASS, -ELEMENTARY_CHARGE, 1, v, pt0, sp_700)
    )(v_e)
    nu_i_neutral = jax.vmap(
        lambda v: nu_D_ab(M_AR, ELEMENTARY_CHARGE, 2, v, pt0, sp_700)
        + nu_s_ab(M_AR, ELEMENTARY_CHARGE, 2, v, pt0, sp_700)
        - nu_par_ab(M_AR, ELEMENTARY_CHARGE, 2, v, pt0, sp_700)
    )(v_i)

    # 2. Analytical + kinetic Hall parameter & Braginskii mobility across p_Ar in [0.01, 700] mbar:
    pressures_mbar = [0.01, 0.1, 1.0, 10.0, 100.0, 700.0]
    b_mean_4arc = 0.00745  # 7.45 mT mean |B| in AlloyBot 4-arc plasma zone
    omega_ce = ELEMENTARY_CHARGE * b_mean_4arc / ELECTRON_MASS
    omega_ci = ELEMENTARY_CHARGE * b_mean_4arc / M_AR
    v_th_e = float(np.sqrt(2.0 * 1.35 * ONE_EV / ELECTRON_MASS))
    v_th_i = float(np.sqrt(2.0 * 0.85 * ONE_EV / M_AR))

    regime_table = []
    for p_mbar in pressures_mbar:
        ne, nn = saha_argon_ionization_fraction(p_mbar)
        sp = BackgroundSpecies(
            3,
            jnp.array([ELECTRON_MASS / PROTON_MASS, M_AR_AMU, M_AR_AMU]),
            jnp.array([-1.0, 1.0, 0.0]),
            jnp.array([ne, ne, nn]),
            jnp.array([1.35, 0.85, 0.65]),
            cross_sections=[None, None, "Ar"],
        )
        nu_en = float(
            nu_D_ab(ELECTRON_MASS, -ELEMENTARY_CHARGE, 2, v_th_e, pt0, sp)
            + nu_s_ab(ELECTRON_MASS, -ELEMENTARY_CHARGE, 2, v_th_e, pt0, sp)
            - nu_par_ab(ELECTRON_MASS, -ELEMENTARY_CHARGE, 2, v_th_e, pt0, sp)
        )
        nu_ei = float(nu_D_ab(ELECTRON_MASS, -ELEMENTARY_CHARGE, 1, v_th_e, pt0, sp))
        nu_in = float(
            nu_D_ab(M_AR, ELEMENTARY_CHARGE, 2, v_th_i, pt0, sp)
            + nu_s_ab(M_AR, ELEMENTARY_CHARGE, 2, v_th_i, pt0, sp)
            - nu_par_ab(M_AR, ELEMENTARY_CHARGE, 2, v_th_i, pt0, sp)
        )
        nu_ii = float(nu_D_ab(M_AR, ELEMENTARY_CHARGE, 1, v_th_i, pt0, sp))
        nu_e_tot = nu_en + nu_ei
        nu_i_tot = nu_in + nu_ii
        beta_e = omega_ce / nu_e_tot
        beta_i = omega_ci / nu_i_tot
        mfp_e_mm = (v_th_e / nu_e_tot) * 1e3
        mfp_i_mm = (v_th_i / nu_i_tot) * 1e3
        # Anisotropy ratio sigma_perp / sigma_par = 1 / (1 + beta_e^2):
        anisotropy = 1.0 / (1.0 + beta_e**2)
        regime_table.append(
            {
                "p_mbar": p_mbar,
                "n_e_m3": ne,
                "n_Ar0_m3": nn,
                "nu_e_neutral_s": nu_en,
                "nu_e_coulomb_s": nu_ei,
                "nu_i_neutral_s": nu_in,
                "beta_e": beta_e,
                "beta_i": beta_i,
                "lambda_mfp_e_mm": mfp_e_mm,
                "lambda_mfp_i_mm": mfp_i_mm,
                "sigma_perp_over_par": anisotropy,
            }
        )
        print(
            f"  p={p_mbar:6.2f} mbar: n_Ar0={nn:.2e}, n_e={ne:.2e}, "
            f"beta_e={beta_e:7.2f}, mfp_e={mfp_e_mm:7.3f} mm, nu_en/(nu_en+nu_ei)={nu_en/nu_e_tot*100:4.1f}%"
        )

    # 3. Direct ESSOS FullOrbitCollisions particle tracing with self-consistent 3D ElectricField
    #    and neutral+charged Argon BackgroundSpecies across tractable kinetic-to-collisional pressures:
    print("\nTracing Ar+ ions and electrons with ESSOS FullOrbitCollisions + SOLVAX 3D ElectricField...")
    stop_crit = LevelsetStoppingCriterion(CylinderHearthClassifier())
    ion_particles = sample_particles(96, 1.0, M_AR, ELEMENTARY_CHARGE, seed=202)
    elec_particles = sample_particles(96, 1.35, ELECTRON_MASS, -ELEMENTARY_CHARGE, seed=303)

    tracing_results = {"ions_15us": {}, "electrons_350ns": {}, "time_modulated_4arc": {}}
    ion_pressures = [0.01, 0.1, 1.0, 10.0]
    elec_pressures = [0.01, 0.1, 1.0, 5.0]

    for cfg in ("1arc_vertical", "4arc_equal", "4arc_modulated"):
        bfield, _, _ = build_arc_configuration(cfg, total_current=460.0)
        efield = build_trilinear_potential_efield(arc_npz, cfg)
        tracing_results["ions_15us"][cfg] = []
        tracing_results["electrons_350ns"][cfg] = []

        for p_mbar in ion_pressures:
            ne, nn = saha_argon_ionization_fraction(p_mbar)
            sp = BackgroundSpecies(
                3,
                jnp.array([ELECTRON_MASS / PROTON_MASS, M_AR_AMU, M_AR_AMU]),
                jnp.array([-1.0, 1.0, 0.0]),
                jnp.array([ne, ne, nn]),
                jnp.array([1.35, 0.85, 0.65]),
                cross_sections=[None, None, "Ar"],
            )
            tr_i = Tracing(
                field=bfield,
                electric_field=efield,
                particles=ion_particles,
                species=sp,
                model="FullOrbitCollisions",
                maxtime=1.5e-5,
                timestep=1.0e-7,
                times_to_trace=41,
                rtol=2e-3,
                atol=2e-3,
                stopping_criteria=stop_crit,
                progress=False,
            )
            retained = float(1.0 - jnp.mean(tr_i.boundary_hits))
            end_xyz = np.asarray(tr_i.trajectories[:, -1, :3])
            hearth_frac = float(np.mean(end_xyz[:, 2] <= 0.0005))
            radial_frac = float(np.mean(np.hypot(end_xyz[:, 0], end_xyz[:, 1]) >= 0.0145))
            tracing_results["ions_15us"][cfg].append(
                {
                    "p_mbar": p_mbar,
                    "retained_frac": retained,
                    "hearth_hit_frac": hearth_frac,
                    "radial_loss_frac": radial_frac,
                }
            )
            print(f"  [Ar+ 15 us] {cfg:14s} p={p_mbar:6.2f} mbar -> retained={retained*100:5.1f}%, radial_loss={radial_frac*100:4.1f}%")

        for p_mbar in elec_pressures:
            ne, nn = saha_argon_ionization_fraction(p_mbar)
            sp = BackgroundSpecies(
                3,
                jnp.array([ELECTRON_MASS / PROTON_MASS, M_AR_AMU, M_AR_AMU]),
                jnp.array([-1.0, 1.0, 0.0]),
                jnp.array([ne, ne, nn]),
                jnp.array([1.35, 0.85, 0.65]),
                cross_sections=[None, None, "Ar"],
            )
            tr_e = Tracing(
                field=bfield,
                electric_field=efield,
                particles=elec_particles,
                species=sp,
                model="FullOrbitCollisions",
                maxtime=9.0e-7,
                timestep=4.0e-9,
                times_to_trace=61,
                rtol=2e-3,
                atol=2e-3,
                stopping_criteria=stop_crit,
                progress=False,
            )
            # Estimate mean residence time inside confinement cylinder over [0, 350 ns]:
            traj_xyz = np.asarray(tr_e.trajectories[:, :, :3])
            inside = (
                (np.hypot(traj_xyz[:, :, 0], traj_xyz[:, :, 1]) < R_CONF - 1e-5)
                & (traj_xyz[:, :, 2] > Z_MIN + 1e-5)
                & (traj_xyz[:, :, 2] < Z_MAX - 1e-5)
            )
            dt_save = float(tr_e.times[1] - tr_e.times[0])
            tau_ns = float(np.mean(np.sum(inside, axis=1) * dt_save)) * 1e9
            end_r_rms_mm = float(np.sqrt(np.mean(traj_xyz[:, -1, 0] ** 2 + traj_xyz[:, -1, 1] ** 2))) * 1e3
            tracing_results["electrons_350ns"][cfg].append(
                {
                    "p_mbar": p_mbar,
                    "mean_tau_ns": tau_ns,
                    "confined_350ns_frac": float(1.0 - jnp.mean(tr_e.boundary_hits)),
                    "r_rms_mm": end_r_rms_mm,
                }
            )
            print(f"  [e- 350 ns] {cfg:14s} p={p_mbar:6.2f} mbar -> mean_tau={tau_ns:6.1f} ns, r_rms={end_r_rms_mm:4.2f} mm")

    # 4. Demonstrate ESSOS TimeDependentField on AC/high-frequency modulated 4-arc switching (50 kHz ripple):
    b_eq, _, _ = build_arc_configuration("4arc_equal", total_current=460.0)
    b_mod, _, _ = build_arc_configuration("4arc_modulated", total_current=460.0)
    td_field = TimeDependentField(
        [b_eq, b_mod],
        lambda t: jnp.array([0.5 + 0.5 * jnp.cos(2.0 * jnp.pi * 5e4 * t), 0.5 - 0.5 * jnp.cos(2.0 * jnp.pi * 5e4 * t)]),
    )
    ef_eq = build_trilinear_potential_efield(arc_npz, "4arc_equal")
    ne_1, nn_1 = saha_argon_ionization_fraction(1.0)
    sp_1 = BackgroundSpecies(
        3,
        jnp.array([ELECTRON_MASS / PROTON_MASS, M_AR_AMU, M_AR_AMU]),
        jnp.array([-1.0, 1.0, 0.0]),
        jnp.array([ne_1, ne_1, nn_1]),
        jnp.array([1.35, 0.85, 0.65]),
        cross_sections=[None, None, "Ar"],
    )
    tr_td = Tracing(
        field=td_field,
        electric_field=ef_eq,
        particles=ion_particles,
        species=sp_1,
        model="FullOrbitCollisions",
        maxtime=1.5e-5,
        timestep=1.0e-7,
        times_to_trace=41,
        rtol=2e-3,
        atol=2e-3,
        stopping_criteria=stop_crit,
        progress=False,
    )
    tracing_results["time_modulated_4arc"] = {
        "p_mbar": 1.0,
        "freq_hz": 5.0e4,
        "ion_retained_15us_frac": float(1.0 - jnp.mean(tr_td.boundary_hits)),
    }

    np.savez_compressed(
        out_dir / "neutral_pressure_scan.npz",
        energies_ev=np.asarray(energies_ev),
        nu_e_neutral_700mbar=np.asarray(nu_e_neutral),
        nu_e_coulomb_700mbar=np.asarray(nu_e_coulomb),
        nu_i_neutral_700mbar=np.asarray(nu_i_neutral),
    )
    summary = {
        "regime_table_0p01_to_700mbar": regime_table,
        "essos_tracing": tracing_results,
        "elapsed_s": time.perf_counter() - t0,
    }
    (out_dir / "neutral_pressure_scan_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved neutral_pressure_scan results in {summary['elapsed_s']:.1f} s.")


if __name__ == "__main__":
    main()
