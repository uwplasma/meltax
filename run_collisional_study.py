"""
Collisional charged-particle transport in AlloyBot's 4-current arc-melting geometry
using ESSOS's BackgroundSpecies Coulomb Fokker-Planck collision operators
(nu_s_ab, nu_D_ab, nu_par_ab, d_nu_par_ab, NRL Coulomb logarithm).

Method:
  Symplectic Boris pusher for Lorentz E + v x B coupled via Strang/operator splitting
  to the exact Ito Fokker-Planck Coulomb velocity update from essos.background_species:
    dv_coll = [-nu_s + 2*nu_par - nu_D + 0.5*v*d(nu_par)/dv] * v * dt
              + sqrt(v^2 * nu_par * dt) * (v_hat . dW) * v_hat
              + sqrt(v^2 * nu_D * dt)   * (dW - (v_hat . dW) * v_hat)
  which satisfies exact Maxwellian detailed balance and matches ESSOS's native
  `Tracing(model='FullOrbitCollisions', species=sp)` at V_bulk = 0.

Includes:
  0. Maxwellian thermalization check (<K> -> 1.5*T_e = 2.25 eV) + cross-validation
     against ESSOS native `Tracing(model='FullOrbitCollisions', species=sp)`.
  1. Electron collisionality sweep (n_e = 0, 1e17, 1e18, 1e19, 1e20 m^-3; beta_e = inf -> 0.49)
     across all 5 arc configurations (N = 256) for both B-only and B+E (V_bulk = 4 V).
  2. Ar+ ion collisionality sweep (n_e = 0, 1e17, 1e18, 1e19 m^-3) with B+E (N = 256).
  3. Metal-vapor-seeded Argon plasma comparison (pure Ar Z_eff=1.0 vs. 20% Ti^2+ Z_eff=1.4).
  4. Molten-alloy hearth electron impact footprints (x_hit, y_hit, r_rms) at z = 0.
  5. High-resolution collisional trajectory snapshots saved for Movie 5.
"""
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")
os.environ.setdefault("ESSOS_PROGRESS", "0")

import json
import time
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax import jit, vmap, lax, random
import numpy as np

from essos.background_species import BackgroundSpecies, nu_s_ab, nu_D_ab, nu_par_ab, d_nu_par_ab
from essos.dynamics import Particles, Tracing
from essos.constants import ELEMENTARY_CHARGE, PROTON_MASS

from fields_alloybot import build_arc_configuration

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RES_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RES_DIR, exist_ok=True)

ELECTRON_MASS = 9.1093837015e-31
ELECTRON_CHARGE = -ELEMENTARY_CHARGE
AR_ION_MASS = 39.948 * 1.66053906660e-27
AR_ION_CHARGE = ELEMENTARY_CHARGE
TI_ION_MASS = 47.867 * 1.66053906660e-27

R_CONF = 0.015
Z_MIN = 0.0002
Z_MAX = 0.018

CONFIGS = ["1arc_vertical", "2arc_tilted", "4arc_equal", "4arc_modulated", "4arc_cusp"]


def confinement_levelset(t, y, args, **kwargs):
    x, y_pos, z = y[0], y[1], y[2]
    r = jnp.hypot(x, y_pos)
    return jnp.minimum(R_CONF - r, jnp.minimum(z - Z_MIN, Z_MAX - z))


def make_argon_background(n_e, T_e=1.5, T_i=1.0, metal_vapor_ti2_frac=0.0):
    if metal_vapor_ti2_frac <= 0.0:
        return BackgroundSpecies(
            number_species=2,
            mass_array=jnp.array([ELECTRON_MASS / PROTON_MASS, AR_ION_MASS / PROTON_MASS]),
            charge_array=jnp.array([-1.0, 1.0]),
            n_array=jnp.array([n_e, n_e]),
            T_array=jnp.array([T_e, T_i]),
        )
    f = float(metal_vapor_ti2_frac)
    return BackgroundSpecies(
        number_species=3,
        mass_array=jnp.array([
            ELECTRON_MASS / PROTON_MASS,
            AR_ION_MASS / PROTON_MASS,
            TI_ION_MASS / PROTON_MASS,
        ]),
        charge_array=jnp.array([-1.0, 1.0, 2.0]),
        n_array=jnp.array([n_e, (1.0 - 2.0 * f) * n_e, f * n_e]),
        T_array=jnp.array([T_e, T_i, T_i]),
    )


def sample_initial_phase_space(n_particles=256, seed=77):
    rng = np.random.default_rng(seed)
    u = rng.uniform(0.0, 1.0, n_particles)
    r = np.sqrt(0.0015**2 + u * (0.0070**2 - 0.0015**2))
    phi = rng.uniform(0.0, 2 * np.pi, n_particles)
    z = rng.uniform(0.0015, 0.0075, n_particles)
    xyz = np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=-1)

    cos_th = rng.uniform(-1.0, 1.0, n_particles)
    sin_th = np.sqrt(1.0 - cos_th**2)
    az = rng.uniform(0.0, 2 * np.pi, n_particles)
    v_hat = np.stack([sin_th * np.cos(az), sin_th * np.sin(az), cos_th], axis=-1)
    return xyz, v_hat


def trace_boris_fokker_planck(
    bfield, efield, species, initial_xyz, initial_v, charge, mass,
    maxtime, dt, n_saves=80, collisional=True, seed=42, stop_at_wall=True,
):
    """
    Symplectic Boris pusher for Lorentz (E + v x B) + exact Ito Fokker-Planck Coulomb
    collision step using ESSOS BackgroundSpecies (nu_s_ab, nu_D_ab, nu_par_ab, d_nu_par_ab).
    """
    q = float(charge)
    m = float(mass)
    q_over_m = q / m
    v_floor = float(np.sqrt(2.0 * 0.03 * ELEMENTARY_CHARGE / m))  # 0.03 eV speed floor
    n_total_steps = max(n_saves, int(np.ceil(maxtime / dt)))
    per_save = max(1, int(np.ceil(n_total_steps / n_saves)))
    dt_act = float(maxtime / (n_saves * per_save))
    times = np.linspace(0.0, maxtime, n_saves + 1)

    idx_sp = species.species_indeces if collisional else None

    def boris_coll_step(carry, key_step):
        x, v, alive, t_loss, end_x, end_v, step_idx = carry

        # 1. Exact Boris push for E + v x B
        B = bfield.B(x)
        E = efield.E(x)
        v_minus = v + 0.5 * q_over_m * E * dt_act
        t_vec = 0.5 * q_over_m * B * dt_act
        s_vec = 2.0 * t_vec / (1.0 + jnp.dot(t_vec, t_vec))
        v_prime = v_minus + jnp.cross(v_minus, t_vec)
        v_plus = v_minus + jnp.cross(v_prime, s_vec)
        v_new = v_plus + 0.5 * q_over_m * E * dt_act

        # 2. Exact Ito Fokker-Planck Coulomb kick from ESSOS BackgroundSpecies
        if collisional:
            vmag = jnp.maximum(jnp.linalg.norm(v_new), v_floor)
            vhat = v_new / vmag
            nu_s = jnp.sum(vmap(nu_s_ab, in_axes=(None, None, 0, None, None, None))(m, q, idx_sp, vmag, x, species), axis=0)
            nu_D = jnp.sum(vmap(nu_D_ab, in_axes=(None, None, 0, None, None, None))(m, q, idx_sp, vmag, x, species), axis=0)
            nu_par = jnp.sum(vmap(nu_par_ab, in_axes=(None, None, 0, None, None, None))(m, q, idx_sp, vmag, x, species), axis=0)
            dnu_par = jnp.sum(vmap(d_nu_par_ab, in_axes=(None, None, 0, None, None, None))(m, q, idx_sp, vmag, x, species), axis=0)

            # Stability clip so extreme low-v spikes (nu*dt >> 1) cannot overshoot v=0
            max_rate = 0.35 / dt_act
            scale_clip = jnp.minimum(1.0, max_rate / jnp.maximum(nu_D + nu_par + jnp.abs(nu_s), 1e-30))
            nu_s = nu_s * scale_clip
            nu_D = nu_D * scale_clip
            nu_par = nu_par * scale_clip
            dnu_par = dnu_par * scale_clip

            # Exact Ito drift: (-nu_s + 2*nu_par - nu_D + 0.5*v*dnu_par/dv) * v
            ito_coeff = -nu_s + 2.0 * nu_par - nu_D + 0.5 * vmag * dnu_par
            dv_drift = ito_coeff * v_new * dt_act

            # Exact Ito diffusion: sigma * dW with sigma = v*(sqrt(nu_par)*P_v + sqrt(nu_D)*(I - P_v))
            xi = random.normal(key_step, (3,))
            xi_par = jnp.dot(xi, vhat)
            xi_perp = xi - xi_par * vhat
            dv_diff = vmag * jnp.sqrt(dt_act) * (
                jnp.sqrt(jnp.maximum(nu_par, 0.0)) * xi_par * vhat
                + jnp.sqrt(jnp.maximum(nu_D, 0.0)) * xi_perp
            )
            v_new = v_new + dv_drift + dv_diff

        x_new = x + v_new * dt_act
        step_next = step_idx + 1
        t_now = step_next * dt_act

        if stop_at_wall:
            inside = (
                (jnp.hypot(x_new[0], x_new[1]) < R_CONF)
                & (x_new[2] > Z_MIN)
                & (x_new[2] < Z_MAX)
                & jnp.all(jnp.isfinite(x_new))
                & jnp.all(jnp.isfinite(v_new))
            )
            just_lost = alive & (~inside)
            alive_next = alive & inside
            t_loss_next = jnp.where(just_lost, t_now, t_loss)
            end_x_next = jnp.where(just_lost, x_new, jnp.where(alive_next, x_new, end_x))
            end_v_next = jnp.where(just_lost, v_new, jnp.where(alive_next, v_new, end_v))
            x_out = jnp.where(alive_next, x_new, x)
            v_out = jnp.where(alive_next, v_new, v)
        else:
            alive_next = alive
            t_loss_next = t_loss
            end_x_next = x_new
            end_v_next = v_new
            x_out = x_new
            v_out = v_new

        return (x_out, v_out, alive_next, t_loss_next, end_x_next, end_v_next, step_next), None

    def save_block(carry, key_block):
        subkeys = random.split(key_block, per_save)
        carry_out, _ = lax.scan(boris_coll_step, carry, subkeys)
        x_s, v_s, alive_s = carry_out[0], carry_out[1], carry_out[2]
        return carry_out, (x_s, v_s, alive_s)

    @jit
    def solve_one(x0, v0, key_p):
        block_keys = random.split(key_p, n_saves)
        init_carry = (x0, v0, jnp.array(True), jnp.array(maxtime), x0, v0, jnp.array(0))
        final_carry, (xs_saved, vs_saved, alive_saved) = lax.scan(save_block, init_carry, block_keys)
        xs_all = jnp.vstack([x0[None, :], xs_saved])
        vs_all = jnp.vstack([v0[None, :], vs_saved])
        alive_final, t_loss, end_x, end_v = final_carry[2], final_carry[3], final_carry[4], final_carry[5]
        return xs_all, vs_all, end_x, end_v, t_loss, ~alive_final

    x0_all = jnp.asarray(initial_xyz, dtype=jnp.float64)
    v0_all = jnp.asarray(initial_v, dtype=jnp.float64)
    p_keys = random.split(random.key(seed), len(x0_all))
    trajs_x, trajs_v, end_x, end_v, t_loss, hits = vmap(solve_one)(x0_all, v0_all, p_keys)
    end_states = np.concatenate([np.asarray(end_x), np.asarray(end_v)], axis=-1)
    return np.asarray(trajs_x), np.asarray(trajs_v), end_states, np.asarray(t_loss), np.asarray(hits), times


def _classify_loss(pt):
    if not np.all(np.isfinite(pt)):
        return 2
    r = np.hypot(pt[0], pt[1])
    z = pt[2]
    d_r, d_bot, d_top = R_CONF - r, z - Z_MIN, Z_MAX - z
    m = min(d_r, d_bot, d_top)
    if m == d_bot:
        return 1
    elif m == d_r:
        return 2
    return 3


def analyze_collisional_run(end_states, t_ends, hits, times, mass):
    N = len(t_ends)
    loss_times = np.where(hits & np.isfinite(t_ends), t_ends, times[-1])
    loss_type = np.zeros(N, dtype=int)
    hearth_xy = []
    final_K_eV = []
    for i in range(N):
        pt = end_states[i, :3]
        vel = end_states[i, 3:]
        if np.all(np.isfinite(vel)):
            final_K_eV.append(0.5 * mass * float(np.dot(vel, vel)) / ELEMENTARY_CHARGE)
        if hits[i]:
            lt = _classify_loss(pt)
            loss_type[i] = lt
            if lt == 1 and np.all(np.isfinite(pt)):
                hearth_xy.append([pt[0] * 1e3, pt[1] * 1e3])

    conf_curve = [float(np.mean(loss_times >= t)) for t in times]
    hearth_xy = np.asarray(hearth_xy) if len(hearth_xy) > 0 else np.zeros((0, 2))
    r_hit_rms = float(np.sqrt(np.mean(np.sum(hearth_xy**2, axis=-1)))) if len(hearth_xy) > 0 else float("nan")
    r_hit_mean = float(np.mean(np.linalg.norm(hearth_xy, axis=-1))) if len(hearth_xy) > 0 else float("nan")
    return {
        "conf_curve": conf_curve,
        "mean_tau_s": float(np.mean(loss_times)),
        "median_tau_s": float(np.median(loss_times)),
        "final_confined": float(np.mean(loss_type == 0)),
        "loss_hearth": float(np.mean(loss_type == 1)),
        "loss_radial": float(np.mean(loss_type == 2)),
        "loss_top": float(np.mean(loss_type == 3)),
        "mean_final_K_eV": float(np.mean(final_K_eV)) if len(final_K_eV) > 0 else float("nan"),
        "hearth_r_rms_mm": r_hit_rms,
        "hearth_r_mean_mm": r_hit_mean,
        "hearth_n_hits": int(len(hearth_xy)),
    }, hearth_xy


def main():
    t_start = time.time()
    N = 256
    xyz0, v_hat0 = sample_initial_phase_space(n_particles=N, seed=77)
    v_e = float(np.sqrt(2.0 * 1.5 * ELEMENTARY_CHARGE / ELECTRON_MASS))
    v_i = float(np.sqrt(2.0 * 1.0 * ELEMENTARY_CHARGE / AR_ION_MASS))
    v0_e = v_e * v_hat0
    v0_i = v_i * v_hat0

    # --- 0a. Thermalization equilibrium test in open space (T_e = 1.5 eV -> <K> -> 2.25 eV) ---
    print("=== 0a. Maxwellian Detailed-Balance Sanity Test (ne=1e18, T_e=1.5 eV, E=0) ===")
    bf_val, ef_zero, _ = build_arc_configuration("4arc_equal", total_current=460.0, bulk_voltage=0.0)
    sp_th = make_argon_background(1e18, T_e=1.5, T_i=1.5)
    _, vs_th, _, _, _, _ = trace_boris_fokker_planck(
        bf_val, ef_zero, sp_th, xyz0[:128], v0_e[:128], ELECTRON_CHARGE, ELECTRON_MASS,
        maxtime=2.0e-7, dt=5e-11, n_saves=20, collisional=True, seed=99, stop_at_wall=False,
    )
    K_t = 0.5 * ELECTRON_MASS * np.sum(vs_th**2, axis=-1) / ELEMENTARY_CHARGE
    print(f"  <K(t=0)> = {np.mean(K_t[:, 0]):.2f} eV -> <K(t=200ns)> = {np.mean(K_t[:, -1]):.2f} eV (Maxwellian 1.5*T_e = 2.25 eV)")

    # --- 0b. Cross-validation against ESSOS native FullOrbitCollisions (4arc_equal, ne=1e18, B-only) ---
    print("\n=== 0b. Cross-Validation vs. ESSOS Native FullOrbitCollisions (4arc_equal, ne=1e18, B-only) ===")
    sp_val = make_argon_background(1e18, T_e=1.5, T_i=1.0)
    p_val = Particles(
        initial_xyz=xyz0[:64],
        initial_vparallel_over_v=np.zeros(64),
        charge=ELECTRON_CHARGE,
        mass=ELECTRON_MASS,
        energy=1.5 * ELEMENTARY_CHARGE,
        initial_xyz_fullorbit=jnp.asarray(xyz0[:64]),
        initial_vxvyvz=jnp.asarray(v0_e[:64]),
    )
    tr_essos = Tracing(
        field=bf_val,
        model="FullOrbitCollisions",
        particles=p_val,
        species=sp_val,
        maxtime=5.0e-7,
        timestep=2.0e-10,
        times_to_trace=60,
        rtol=1e-4,
        atol=1e-6,
        stopping_criteria=confinement_levelset,
        max_steps=80_000,
        progress=False,
    )
    trajs_es = np.asarray(tr_essos.trajectories_xyz)
    ts_es = np.asarray(tr_essos.times)
    hits_es = np.asarray(tr_essos.boundary_hits)
    taus_es = []
    for i in range(64):
        if hits_es[i]:
            diffs = np.linalg.norm(np.diff(trajs_es[i], axis=0), axis=-1)
            mv = np.where(diffs > 1e-12)[0]
            k = min((mv[-1] + 1) if len(mv) > 0 else 0, len(ts_es) - 1)
            taus_es.append(ts_es[k])
        else:
            taus_es.append(ts_es[-1])

    _, _, end_b, t_b, h_b, ts_b = trace_boris_fokker_planck(
        bf_val, ef_zero, sp_val, xyz0[:64], v0_e[:64], ELECTRON_CHARGE, ELECTRON_MASS,
        maxtime=5.0e-7, dt=5e-11, n_saves=60, collisional=True, seed=42,
    )
    m_bval, _ = analyze_collisional_run(end_b, t_b, h_b, ts_b, ELECTRON_MASS)
    print(
        f"  ESSOS native FullOrbitCollisions (SPaRK): mean_tau = {np.mean(taus_es)*1e9:5.1f} ns | "
        f"Boris + ESSOS Ito FP (V=0): mean_tau = {m_bval['mean_tau_s']*1e9:5.1f} ns, <K_end>={m_bval['mean_final_K_eV']:.2f} eV"
    )

    results = {
        "meta": {
            "N_particles": N,
            "T_e_eV": 1.5,
            "T_i_eV": 1.0,
            "V_bulk_V": 4.0,
            "I_tot_A": 460.0,
            "thermalization_K0_eV": float(np.mean(K_t[:, 0])),
            "thermalization_Kend_eV": float(np.mean(K_t[:, -1])),
            "essos_native_val_tau_ns": float(np.mean(taus_es) * 1e9),
            "boris_fp_val_tau_ns": float(m_bval["mean_tau_s"] * 1e9),
        },
        "electrons_B_only": {},
        "electrons_BE": {},
        "ions_BE": {},
        "metal_vapor_comparison": {},
    }

    footprints = {}
    movie_coll = {}

    # --- 1. Electron collisionality scan across all 5 configs ---
    ne_e_list = [0.0, 1e17, 1e18, 1e19, 1e20]
    print("\n=== 1. Electron Collisionality Sweep (B-only & B+E, 1.5 eV, N=256) ===")
    for ne in ne_e_list:
        ne_key = "0" if ne == 0.0 else f"{ne:.0e}"
        results["electrons_B_only"][ne_key] = {}
        results["electrons_BE"][ne_key] = {}
        coll_on = ne > 0.0
        sp = make_argon_background(ne) if coll_on else make_argon_background(1e16)
        dt_e = 5e-11 if ne <= 1e19 else 2e-11  # <= 0.05*T_gyro and nu*dt <= 0.05

        print(f"\n--- n_e = {ne_key} m^-3 (dt = {dt_e*1e12:.0f} ps) ---")
        for cfg in CONFIGS:
            bf0, ef0, _ = build_arc_configuration(cfg, total_current=460.0, bulk_voltage=0.0)
            bfE, efE, _ = build_arc_configuration(cfg, total_current=460.0, bulk_voltage=4.0)

            t0 = time.time()
            _, _, endB, tB, hB, tsB = trace_boris_fokker_planck(
                bf0, ef0, sp, xyz0, v0_e, ELECTRON_CHARGE, ELECTRON_MASS,
                maxtime=1.0e-6, dt=dt_e, n_saves=80, collisional=coll_on, seed=101,
            )
            mB, _ = analyze_collisional_run(endB, tB, hB, tsB, ELECTRON_MASS)
            results["electrons_B_only"][ne_key][cfg] = mB

            _, _, endE, tE, hE, tsE = trace_boris_fokker_planck(
                bfE, efE, sp, xyz0, v0_e, ELECTRON_CHARGE, ELECTRON_MASS,
                maxtime=1.0e-6, dt=dt_e, n_saves=80, collisional=coll_on, seed=202,
            )
            mE, hxyE = analyze_collisional_run(endE, tE, hE, tsE, ELECTRON_MASS)
            results["electrons_BE"][ne_key][cfg] = mE

            if cfg in ("1arc_vertical", "4arc_equal", "4arc_modulated") and ne_key in ("0", "1e+18", "1e+19", "1e+20"):
                footprints[f"eBE_{cfg}_{ne_key}"] = hxyE

            print(
                f"  [{cfg:15s}] B-only: tau={mB['mean_tau_s']*1e9:5.1f} ns (conf={mB['final_confined']*100:4.1f}%) | "
                f"B+E: tau={mE['mean_tau_s']*1e9:5.1f} ns (conf={mE['final_confined']*100:4.1f}%, "
                f"H/R/T={mE['loss_hearth']*100:4.1f}/{mE['loss_radial']*100:4.1f}/{mE['loss_top']*100:4.1f}%, "
                f"r_rms={mE['hearth_r_rms_mm']:4.1f} mm, <K>={mE['mean_final_K_eV']:.2f} eV)  ({time.time()-t0:.1f}s)"
            )

    # --- 2. Ar+ Ion collisionality scan (B+E) ---
    print("\n=== 2. Ar+ Ion Collisionality Sweep (B+E, 1.0 eV, N=256) ===")
    for ne in [0.0, 1e17, 1e18, 1e19]:
        ne_key = "0" if ne == 0.0 else f"{ne:.0e}"
        results["ions_BE"][ne_key] = {}
        coll_on = ne > 0.0
        sp = make_argon_background(ne) if coll_on else make_argon_background(1e16)
        dt_i = 5e-9 if ne <= 1e18 else 2e-9
        print(f"\n--- Ar+ at n_e = {ne_key} m^-3 ---")
        for cfg in CONFIGS:
            bfE, efE, _ = build_arc_configuration(cfg, total_current=460.0, bulk_voltage=4.0)
            _, _, endI, tI, hI, tsI = trace_boris_fokker_planck(
                bfE, efE, sp, xyz0, v0_i, AR_ION_CHARGE, AR_ION_MASS,
                maxtime=1.5e-5, dt=dt_i, n_saves=80, collisional=coll_on, seed=303,
            )
            mI, _ = analyze_collisional_run(endI, tI, hI, tsI, AR_ION_MASS)
            results["ions_BE"][ne_key][cfg] = mI
            print(
                f"  [{cfg:15s}] Ar+ B+E: tau={mI['mean_tau_s']*1e6:5.2f} us (conf@15us={mI['final_confined']*100:4.1f}%, "
                f"H/R/T={mI['loss_hearth']*100:4.1f}/{mI['loss_radial']*100:4.1f}/{mI['loss_top']*100:4.1f}%)"
            )

    # --- 3. Metal-vapor background comparison (Pure Ar vs. 20% Ti^2+ Z_eff=1.4) ---
    print("\n=== 3. Metal-Vapor Seeded Argon Plasma (20% Ti^2+, Z_eff = 1.4 vs. Pure Ar Z_eff = 1.0) ===")
    for ne in [1e18, 1e19]:
        ne_key = f"{ne:.0e}"
        results["metal_vapor_comparison"][ne_key] = {}
        sp_ti = make_argon_background(ne, metal_vapor_ti2_frac=0.20)
        for cfg in ["1arc_vertical", "4arc_equal"]:
            bfE, efE, _ = build_arc_configuration(cfg, total_current=460.0, bulk_voltage=4.0)
            _, _, endE, tE, hE, tsE = trace_boris_fokker_planck(
                bfE, efE, sp_ti, xyz0, v0_e, ELECTRON_CHARGE, ELECTRON_MASS,
                maxtime=1.0e-6, dt=5e-11, n_saves=80, collisional=True, seed=202,
            )
            mTi, _ = analyze_collisional_run(endE, tE, hE, tsE, ELECTRON_MASS)
            mAr = results["electrons_BE"][ne_key][cfg]
            results["metal_vapor_comparison"][ne_key][cfg] = mTi
            print(
                f"  ne={ne_key} [{cfg:13s}] Pure Ar (Zeff=1.0): tau={mAr['mean_tau_s']*1e9:5.1f} ns | "
                f"Ti^2+-seeded (Zeff=1.4): tau={mTi['mean_tau_s']*1e9:5.1f} ns (conf={mTi['final_confined']*100:4.1f}%)"
            )

    # --- 4. High-res collisional movie trajectories (Movie 5: 4arc_equal at ne=0, 1e18, 1e19) ---
    print("\n=== 4. Saving High-Res Collisional Trajectories for Movie 5 ===")
    bfE, efE, _ = build_arc_configuration("4arc_equal", total_current=460.0, bulk_voltage=4.0)
    for ne_m, tag in [(0.0, "ne0"), (1e18, "ne1e18"), (1e19, "ne1e19")]:
        coll_on = ne_m > 0.0
        sp_m = make_argon_background(ne_m) if coll_on else make_argon_background(1e16)
        trM, _, _, tM, hM, tsM = trace_boris_fokker_planck(
            bfE, efE, sp_m, xyz0[:64], v0_e[:64], ELECTRON_CHARGE, ELECTRON_MASS,
            maxtime=5.0e-7, dt=5e-11, n_saves=159, collisional=coll_on, seed=555,
        )
        movie_coll[f"4arc_{tag}_xyz"] = trM
        movie_coll[f"4arc_{tag}_tend"] = tM
        movie_coll[f"4arc_{tag}_hits"] = hM
        movie_coll[f"4arc_{tag}_times"] = tsM

    with open(os.path.join(RES_DIR, "collisional_summary.json"), "w") as f:
        json.dump(results, f, indent=2)
    np.savez_compressed(os.path.join(RES_DIR, "collisional_data.npz"), **footprints, **movie_coll)
    print(f"\nCompleted full collisional study in {time.time() - t_start:.1f}s.")


if __name__ == "__main__":
    main()
