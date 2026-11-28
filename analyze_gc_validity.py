"""
Rigorous analysis of Guiding-Center (GC) validity in AlloyBot's 4-current arc-melting
geometry vs. simpler arc arrangements.

Computes:
  1. Spatial adiabaticity parameter maps:
       eps_B = rho_L |grad|B|| / |B|,  eps_kappa = rho_L |kappa|,  eps_GC = max(eps_B, eps_kappa)
     and chamber volume fractions where GC is valid (eps_GC < 0.1), marginal (0.1-0.3), or invalid (>= 0.3).
  2. Exact phase-matched showcase orbits (using essos.dynamics.gc_to_fullorbit) comparing
     full gyro-helix + instantaneous guiding center vs. ESSOS GuidingCenterMu, plus mu(t)/mu_0.
  3. Statistical ensemble error (N = 256 matched pairs) vs. initial radius r_0 and eps_GC:
     orbit divergence |X_GC(t) - X_FO(t)|, confinement-time correlation, and non-adiabatic |dmu/mu_0|.
"""
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")
os.environ.setdefault("ESSOS_PROGRESS", "0")

import json
import time
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax import jit, vmap
import numpy as np
import diffrax
from diffrax import diffeqsolve, ODETerm, SaveAt, Tsit5, PIDController, Event

from essos.dynamics import Particles, GuidingCenterMu, gc_to_fullorbit
from essos.constants import ELEMENTARY_CHARGE

from fields_alloybot import build_arc_configuration

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RES_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RES_DIR, exist_ok=True)

ELECTRON_MASS = 9.1093837015e-31
ELECTRON_CHARGE = -ELEMENTARY_CHARGE
AR_ION_MASS = 39.948 * 1.66053906660e-27
AR_ION_CHARGE = ELEMENTARY_CHARGE

R_CONF = 0.015
Z_MIN = 0.0002
Z_MAX = 0.018

CONFIGS = ["1arc_vertical", "2arc_tilted", "4arc_equal", "4arc_modulated", "4arc_cusp"]


def confinement_levelset(t, y, args, **kwargs):
    x, y_pos, z = y[0], y[1], y[2]
    r = jnp.hypot(x, y_pos)
    return jnp.minimum(R_CONF - r, jnp.minimum(z - Z_MIN, Z_MAX - z))


def compute_adiabaticity_field(bfield, points, mass, charge, speed):
    """Return (eps_B, eps_kappa, eps_GC, rho_L, |B|) at an array of 3D points."""
    def single(p):
        _, _, AbsB, dAbsB, _, kappa, _ = bfield.gc_quantities(p)
        AbsB_safe = jnp.maximum(AbsB, 1e-12)
        rho_L = mass * speed / (jnp.abs(charge) * AbsB_safe)
        eps_B = rho_L * jnp.linalg.norm(dAbsB) / AbsB_safe
        eps_k = rho_L * jnp.linalg.norm(kappa)
        eps_gc = jnp.maximum(eps_B, eps_k)
        return eps_B, eps_k, eps_gc, rho_L, AbsB

    return vmap(single)(jnp.asarray(points, dtype=jnp.float64))


def trace_pair_no_stop_or_stop(bfield, efield, X0, vpar0, total_speed, charge, mass,
                               maxtime, n_times, stop_at_wall=True, phase_angle=0.0):
    """
    Trace exact phase-matched (GC-mu, FullOrbit) pairs starting from guiding center X0.
    FullOrbit starts at x_FO(0) = X0 + b x v_perp / Omega via ESSOS gc_to_fullorbit.
    """
    X0 = jnp.asarray(X0, dtype=jnp.float64)
    vpar0 = jnp.asarray(vpar0, dtype=jnp.float64)
    x_fo0, v_fo0 = gc_to_fullorbit(
        bfield, X0, vpar0, total_speed, mass, charge, phase_angle_full_orbit=phase_angle
    )
    B0 = vmap(bfield.AbsB)(X0)
    vperp0_sq = jnp.maximum(total_speed**2 - vpar0**2, 0.0)
    mu0 = 0.5 * mass * vperp0_sq / jnp.maximum(B0, 1e-12)

    particles = Particles(
        initial_xyz=X0,
        initial_vparallel_over_v=vpar0 / total_speed,
        charge=charge,
        mass=mass,
        energy=0.5 * mass * total_speed**2,
        initial_xyz_fullorbit=x_fo0,
        initial_vxvyvz=v_fo0,
    )

    times = jnp.linspace(0.0, maxtime, n_times)
    gc_args = (bfield, particles, efield)

    def gc_rhs(t, y, _args):
        return GuidingCenterMu(t, y, gc_args)

    q_over_m = charge / mass

    def fo_rhs(t, y, _args):
        x, v = y[:3], y[3:]
        return jnp.concatenate([v, q_over_m * (efield.E(x) + jnp.cross(v, bfield.B(x)))])

    ev = Event(confinement_levelset) if stop_at_wall else None
    saveat = SaveAt(subs=[diffrax.SubSaveAt(ts=times), diffrax.SubSaveAt(t1=True)])
    ctrl = PIDController(rtol=1e-7, atol=1e-9)

    @jit
    def solve_gc(y0):
        sol = diffeqsolve(
            ODETerm(gc_rhs), Tsit5(), t0=0.0, t1=maxtime, dt0=maxtime / 2000.0,
            y0=y0, saveat=saveat, stepsize_controller=ctrl, event=ev, max_steps=60_000, throw=False,
        )
        return sol.ys[0], sol.ts[1][-1], sol.event_mask if ev is not None else jnp.array(False)

    @jit
    def solve_fo(y0):
        sol = diffeqsolve(
            ODETerm(fo_rhs), Tsit5(), t0=0.0, t1=maxtime, dt0=maxtime / 4000.0,
            y0=y0, saveat=saveat, stepsize_controller=ctrl, event=ev, max_steps=300_000, throw=False,
        )
        return sol.ys[0], sol.ts[1][-1], sol.event_mask if ev is not None else jnp.array(False)

    y0_gc = jnp.concatenate([X0, vpar0[:, None], mu0[:, None]], axis=-1)
    y0_fo = jnp.concatenate([x_fo0, v_fo0], axis=-1)

    st_gc, t_end_gc, hit_gc = vmap(solve_gc)(y0_gc)
    st_fo, t_end_fo, hit_fo = vmap(solve_fo)(y0_fo)

    # Compute instantaneous guiding center X_FO(t) = x_FO - b x v / Omega and exact mu(t)
    def inst_gc_and_mu(st):
        x, v = st[:3], st[3:]
        B = bfield.B(x)
        Bmag = jnp.maximum(jnp.linalg.norm(B), 1e-12)
        bhat = B / Bmag
        vpar = jnp.dot(v, bhat)
        vperp = v - vpar * bhat
        omega = charge * Bmag / mass
        # Since gc_to_fullorbit sets x_fo = X + b x vperp / omega, X = x_fo - b x vperp / omega
        X_inst = x - jnp.cross(bhat, vperp) / omega
        mu_inst = 0.5 * mass * jnp.dot(vperp, vperp) / Bmag
        return X_inst, mu_inst, Bmag

    X_fo_inst, mu_fo, B_fo = vmap(vmap(inst_gc_and_mu))(st_fo)
    return {
        "times": np.asarray(times),
        "X_gc": np.asarray(st_gc[:, :, :3]),
        "mu_gc": np.asarray(st_gc[:, :, 4]),
        "t_end_gc": np.asarray(t_end_gc),
        "hit_gc": np.asarray(hit_gc),
        "x_fo": np.asarray(st_fo[:, :, :3]),
        "v_fo": np.asarray(st_fo[:, :, 3:]),
        "X_fo": np.asarray(X_fo_inst),
        "mu_fo": np.asarray(mu_fo),
        "mu0": np.asarray(mu0),
        "B_fo": np.asarray(B_fo),
        "t_end_fo": np.asarray(t_end_fo),
        "hit_fo": np.asarray(hit_fo),
    }


def main():
    t0 = time.time()
    E_e_J = 1.5 * ELEMENTARY_CHARGE
    v_e = float(np.sqrt(2.0 * E_e_J / ELECTRON_MASS))
    E_i_J = 1.0 * ELEMENTARY_CHARGE
    v_i = float(np.sqrt(2.0 * E_i_J / AR_ION_MASS))

    # Analytical 1-arc benchmark: eps_GC = 2*pi*m*v / (mu0 * e * I)
    eps_1arc_analytic = 2 * np.pi * ELECTRON_MASS * v_e / (4 * np.pi * 1e-7 * ELEMENTARY_CHARGE * 460.0)
    print(f"Analytical 1-Arc Z-pinch adiabaticity parameter (1.5 eV e-, 460 A): eps_GC = {eps_1arc_analytic:.4f}")

    # 1. Volume-averaged adiabaticity statistics in the plasma core (r <= 12 mm, z in [1, 10] mm)
    xs = np.linspace(-0.012, 0.012, 31)
    ys = np.linspace(-0.012, 0.012, 31)
    zs = np.linspace(0.001, 0.010, 13)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    mask = (X**2 + Y**2) <= 0.012**2
    vol_pts = np.stack([X[mask], Y[mask], Z[mask]], axis=-1)

    summary = {
        "analytic_1arc_eps_e": float(eps_1arc_analytic),
        "volume_adiabaticity": {},
        "ensemble_comparison": {},
        "showcase_metrics": {},
    }

    print("\n=== 1. Spatial Adiabaticity Volume Fractions (r <= 12 mm, z in [1, 10] mm) ===")
    for cfg in CONFIGS:
        bf, _, _ = build_arc_configuration(cfg, total_current=460.0, bulk_voltage=0.0)
        epsB_e, epsk_e, eps_e, rho_e, Bmag = compute_adiabaticity_field(bf, vol_pts, ELECTRON_MASS, ELECTRON_CHARGE, v_e)
        _, _, eps_i, rho_i, _ = compute_adiabaticity_field(bf, vol_pts, AR_ION_MASS, AR_ION_CHARGE, v_i)
        eps_e = np.where(np.isfinite(eps_e), eps_e, np.inf)
        eps_i = np.where(np.isfinite(eps_i), eps_i, np.inf)
        f_valid = float(np.mean(eps_e < 0.1))
        f_marg = float(np.mean((eps_e >= 0.1) & (eps_e < 0.3)))
        f_invalid = float(np.mean(eps_e >= 0.3))
        med_e = float(np.median(eps_e))
        p90_e = float(np.percentile(eps_e, 90))
        med_i = float(np.median(eps_i))
        summary["volume_adiabaticity"][cfg] = {
            "e_median_eps_GC": med_e,
            "e_p90_eps_GC": p90_e,
            "e_frac_valid_lt_0p1": f_valid,
            "e_frac_marginal_0p1_0p3": f_marg,
            "e_frac_invalid_ge_0p3": f_invalid,
            "ion_median_eps_GC": med_i,
            "ion_frac_valid_lt_0p1": float(np.mean(eps_i < 0.1)),
        }
        print(
            f"  [{cfg:15s}] e- median eps_GC={med_e:5.3f} (p90={p90_e:6.3f}) | "
            f"valid(<0.1)={f_valid*100:5.1f}%, marginal={f_marg*100:4.1f}%, invalid(>=0.3)={f_invalid*100:5.1f}% | "
            f"Ar+ median eps_GC={med_i:6.1f}"
        )

    # 2. Statistical ensemble GC vs Full-Orbit comparison (N = 256 matched pairs, B-only and B+E)
    print("\n=== 2. Matched Ensemble GC vs. Full-Orbit Error Analysis (N = 256) ===")
    rng = np.random.default_rng(123)
    N_ens = 256
    # Sample uniformly across r in [1.5, 11.0] mm to span both inner well and outer sheath
    r_s = np.sqrt(0.0015**2 + rng.uniform(0, 1, N_ens) * (0.011**2 - 0.0015**2))
    phi_s = rng.uniform(0, 2 * np.pi, N_ens)
    z_s = rng.uniform(0.002, 0.008, N_ens)
    X0_ens = np.stack([r_s * np.cos(phi_s), r_s * np.sin(phi_s), z_s], axis=-1)
    vpar_ens = v_e * rng.uniform(-0.85, 0.85, N_ens)

    ens_arrays = {}
    for cfg in ["1arc_vertical", "2arc_tilted", "4arc_equal", "4arc_modulated"]:
        bf_0, ef_0, _ = build_arc_configuration(cfg, total_current=460.0, bulk_voltage=0.0)
        bf_E, ef_E, _ = build_arc_configuration(cfg, total_current=460.0, bulk_voltage=4.0)
        _, _, eps0_arr, _, _ = compute_adiabaticity_field(bf_0, X0_ens, ELECTRON_MASS, ELECTRON_CHARGE, v_e)
        eps0_arr = np.asarray(eps0_arr)

        res_B = trace_pair_no_stop_or_stop(bf_0, ef_0, X0_ens, vpar_ens, v_e, ELECTRON_CHARGE, ELECTRON_MASS,
                                           maxtime=6.0e-7, n_times=120, stop_at_wall=True)
        res_BE = trace_pair_no_stop_or_stop(bf_E, ef_E, X0_ens, vpar_ens, v_e, ELECTRON_CHARGE, ELECTRON_MASS,
                                            maxtime=6.0e-7, n_times=120, stop_at_wall=True)

        # Evaluate divergence at t = 40 ns (index 8) where most particles are still alive, and overall lifetime error
        def calc_stats(res):
            t_gc = res["t_end_gc"]
            t_fo = res["t_end_fo"]
            rel_tau_err = np.abs(t_gc - t_fo) / np.maximum(t_fo, 1e-12)
            corr = float(np.corrcoef(t_gc, t_fo)[0, 1]) if np.std(t_gc) > 0 and np.std(t_fo) > 0 else 0.0
            # Max |mu(t) - mu0| / mu0 while alive
            mu_ratio = res["mu_fo"] / np.maximum(res["mu0"][:, None], 1e-30)
            alive = np.all(np.isfinite(res["x_fo"]), axis=-1) & (res["times"][None, :] <= t_fo[:, None])
            dmu_max = np.array([
                float(np.max(np.abs(mu_ratio[i, alive[i]] - 1.0))) if np.any(alive[i]) else 0.0
                for i in range(N_ens)
            ])
            # Position error |X_GC - X_FO| at t = 40 ns for particles alive in both
            k40 = 8
            both_alive_40 = (t_gc > res["times"][k40]) & (t_fo > res["times"][k40]) & np.all(np.isfinite(res["X_gc"][:, k40]), axis=-1) & np.all(np.isfinite(res["X_fo"][:, k40]), axis=-1)
            pos_err_40 = np.linalg.norm(res["X_gc"][both_alive_40, k40] - res["X_fo"][both_alive_40, k40], axis=-1) * 1e3  # mm
            return {
                "mean_tau_gc_ns": float(np.mean(t_gc) * 1e9),
                "mean_tau_fo_ns": float(np.mean(t_fo) * 1e9),
                "tau_bias_pct": float((np.mean(t_gc) - np.mean(t_fo)) / np.mean(t_fo) * 100.0),
                "median_rel_tau_err": float(np.median(rel_tau_err)),
                "tau_corr_r": corr,
                "median_pos_err_40ns_mm": float(np.median(pos_err_40)) if len(pos_err_40) > 0 else float("nan"),
                "median_max_dmu": float(np.median(dmu_max)),
            }, t_gc, t_fo, dmu_max

        st_B, tgc_B, tfo_B, dmu_B = calc_stats(res_B)
        st_BE, tgc_BE, tfo_BE, dmu_BE = calc_stats(res_BE)
        summary["ensemble_comparison"][cfg] = {"B_only": st_B, "B_plus_E": st_BE}
        ens_arrays[f"{cfg}_r0"] = r_s * 1e3
        ens_arrays[f"{cfg}_eps0"] = eps0_arr
        ens_arrays[f"{cfg}_tgc_B"] = tgc_B * 1e9
        ens_arrays[f"{cfg}_tfo_B"] = tfo_B * 1e9
        ens_arrays[f"{cfg}_dmu_B"] = dmu_B
        ens_arrays[f"{cfg}_tgc_BE"] = tgc_BE * 1e9
        ens_arrays[f"{cfg}_tfo_BE"] = tfo_BE * 1e9
        ens_arrays[f"{cfg}_dmu_BE"] = dmu_BE

        print(
            f"  [{cfg:15s}] B-only: tau_GC={st_B['mean_tau_gc_ns']:5.1f} vs FO={st_B['mean_tau_fo_ns']:5.1f} ns "
            f"(bias={st_B['tau_bias_pct']:+5.1f}%, r={st_B['tau_corr_r']:.2f}, err@40ns={st_B['median_pos_err_40ns_mm']:.2f} mm, max|dmu/mu|={st_B['median_max_dmu']:.2f}) | "
            f"B+E: tau_GC={st_BE['mean_tau_gc_ns']:5.1f} vs FO={st_BE['mean_tau_fo_ns']:5.1f} ns (r={st_BE['tau_corr_r']:.2f})"
        )

    # 3. Showcase single-orbit pairs for high-res movie (Movie 4: GC vs Full-Orbit!)
    print("\n=== 3. Computing High-Res Showcase Orbit Pairs (for Figure 6 & Movie 4) ===")
    showcase_specs = [
        ("1arc_good", "1arc_vertical", np.array([[0.0055, 0.0, 0.0060]]), np.array([0.35 * v_e]), 0.0),
        ("4arc_outer", "4arc_equal", np.array([[0.0095, 0.0, 0.0060]]), np.array([0.35 * v_e]), 0.0),
        ("4arc_inner_null", "4arc_equal", np.array([[0.0032, 0.0012, 0.0055]]), np.array([0.35 * v_e]), 0.0),
        ("4arc_mod_inner", "4arc_modulated", np.array([[0.0032, 0.0012, 0.0055]]), np.array([0.35 * v_e]), 0.0),
    ]
    showcase_data = {}
    for label, cfg, X0_p, vpar_p, V_b in showcase_specs:
        bf, ef, _ = build_arc_configuration(cfg, total_current=460.0, bulk_voltage=V_b)
        _, _, eps_p, rho_p, B_p = compute_adiabaticity_field(bf, X0_p, ELECTRON_MASS, ELECTRON_CHARGE, v_e)
        res = trace_pair_no_stop_or_stop(
            bf, ef, X0_p, vpar_p, v_e, ELECTRON_CHARGE, ELECTRON_MASS,
            maxtime=2.2e-7, n_times=440, stop_at_wall=True,
        )
        # Measure max mu jump and position divergence
        alive = np.all(np.isfinite(res["x_fo"][0]), axis=-1) & (res["times"] <= res["t_end_fo"][0])
        mu_norm = res["mu_fo"][0] / res["mu0"][0]
        max_dmu = float(np.max(np.abs(mu_norm[alive] - 1.0))) if np.any(alive) else 0.0
        both = alive & (res["times"] <= res["t_end_gc"][0]) & np.all(np.isfinite(res["X_gc"][0]), axis=-1)
        pos_diff = np.linalg.norm(res["X_gc"][0, both] - res["X_fo"][0, both], axis=-1) * 1e3
        max_err_mm = float(np.max(pos_diff)) if len(pos_diff) > 0 else 0.0
        summary["showcase_metrics"][label] = {
            "cfg": cfg,
            "eps_GC_0": float(eps_p[0]),
            "rho_L0_mm": float(rho_p[0] * 1e3),
            "B0_mT": float(B_p[0] * 1e3),
            "t_end_gc_ns": float(res["t_end_gc"][0] * 1e9),
            "t_end_fo_ns": float(res["t_end_fo"][0] * 1e9),
            "max_rel_dmu": max_dmu,
            "max_pos_err_mm": max_err_mm,
        }
        print(
            f"  [{label:16s}] B0={float(B_p[0]*1e3):5.2f} mT, eps_GC(0)={float(eps_p[0]):5.3f} | "
            f"t_GC={float(res['t_end_gc'][0]*1e9):5.1f} ns vs t_FO={float(res['t_end_fo'][0]*1e9):5.1f} ns | "
            f"max|dmu/mu0|={max_dmu:5.2f}, max|X_GC-X_FO|={max_err_mm:5.2f} mm"
        )
        for k in ("times", "X_gc", "x_fo", "X_fo", "mu_fo", "mu0", "B_fo", "t_end_gc", "t_end_fo"):
            showcase_data[f"{label}_{k}"] = res[k]

    with open(os.path.join(RES_DIR, "gc_validity_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    np.savez_compressed(os.path.join(RES_DIR, "gc_validity_data.npz"), **ens_arrays, **showcase_data)
    print(f"\nSaved GC validity analysis to {RES_DIR} in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
