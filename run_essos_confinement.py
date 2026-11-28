"""
Validated ESSOS charged-particle trajectory and plasma confinement study for AlloyBot's
4-current arc-melting design vs. simpler 1-arc, 2-arc, modulated 4-arc, and alternating cusp designs.

Physics audit & validation:
  - Uses ESSOS `Tracing(model='GuidingCenterAdaptative')` for B-only (where kinetic energy
    and magnetic moment mu are both exact invariants).
  - Uses ESSOS `GuidingCenterMu` (5-state: x, y, z, v_par, mu) via Diffrax for B + E so that
    magnetic moment mu = m v_perp^2 / (2 B) stays strictly constant while total Hamiltonian
    H = 0.5*m*v_par^2 + mu*B + q*Phi is conserved even when E_parallel != 0.
  - Uses ESSOS `Tracing(model='FullOrbitAdaptative')` for exact Lorentz B-only trajectories.
  - Uses exact Full-Orbit Lorentz (E + v x B) via Diffrax on ESSOS field/electric_field objects
    for both electrons (1.5 eV) and Ar+ ions (1.0 eV).
  - Verifies Hamiltonian energy conservation |dH/H| and measures non-adiabatic mu-scattering
    along full-orbit trajectories near the magnetic null.
  - Performs parameter sweeps over total current I_tot, bulk voltage V_bulk, and 4-arc tilt angle.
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

from essos.dynamics import Particles, Tracing, GuidingCenterMu
from essos.electric_field import Electric_field_zero
from essos.constants import ELEMENTARY_CHARGE

from fields_alloybot import build_arc_configuration

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT_DIR, exist_ok=True)

ELECTRON_MASS = 9.1093837015e-31
ELECTRON_CHARGE = -ELEMENTARY_CHARGE
AR_ION_MASS = 39.948 * 1.66053906660e-27
AR_ION_CHARGE = ELEMENTARY_CHARGE
MU0 = 4.0 * np.pi * 1e-7

# Confinement domain (basic copper crucible cavity above molten button)
R_CONF = 0.015    # 15 mm radial wall
Z_MIN = 0.0002    # 0.2 mm above molten alloy / copper hearth
Z_MAX = 0.018     # 18 mm top of arc zone

CONFIGS = [
    "1arc_vertical",
    "2arc_tilted",
    "4arc_equal",
    "4arc_modulated",
    "4arc_cusp",
]


def confinement_levelset(t, y, args, **kwargs):
    """Positive inside the confinement cylinder (r < R_CONF, Z_MIN < z < Z_MAX); <= 0 outside."""
    x, y_pos, z = y[0], y[1], y[2]
    r = jnp.hypot(x, y_pos)
    d_r = R_CONF - r
    d_z_bot = z - Z_MIN
    d_z_top = Z_MAX - z
    return jnp.minimum(d_r, jnp.minimum(d_z_bot, d_z_top))


def sample_initial_phase_space(n_particles=512, seed=42):
    """Uniformly sample initial positions in central plasma zone and isotropic 3D velocity directions."""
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


def compute_vpar_and_mu(bfield, xyz0, v0, mass):
    """Project exact 3D initial velocities v0 onto local B(xyz0) to get matched (vpar0, mu0)."""
    B0 = np.asarray(vmap(bfield.B)(jnp.asarray(xyz0)))
    Bmag = np.linalg.norm(B0, axis=-1)
    bhat = B0 / np.maximum(Bmag[:, None], 1e-15)
    vpar0 = np.sum(v0 * bhat, axis=-1)
    v2 = np.sum(v0**2, axis=-1)
    vperp2 = np.maximum(v2 - vpar0**2, 0.0)
    mu0 = 0.5 * mass * vperp2 / np.maximum(Bmag, 1e-12)
    vpar_over_v = np.clip(vpar0 / np.sqrt(v2), -1.0, 1.0)
    return vpar0, mu0, vpar_over_v


def _classify_loss(pt):
    if not np.all(np.isfinite(pt)):
        return 2
    r = np.hypot(pt[0], pt[1])
    z = pt[2]
    d_r = R_CONF - r
    d_bot = z - Z_MIN
    d_top = Z_MAX - z
    m = min(d_r, d_bot, d_top)
    if m == d_bot:
        return 1  # hearth
    elif m == d_r:
        return 2  # radial
    else:
        return 3  # top


def analyze_trajectories(trajs_xyz, times, hit_mask=None, end_pts=None):
    """Compute confinement curve, mean/median confinement time, and loss-channel fractions."""
    trajs = np.asarray(trajs_xyz)
    times = np.asarray(times)
    N, T, _ = trajs.shape
    r = np.hypot(trajs[..., 0], trajs[..., 1])
    z = trajs[..., 2]
    inside = (r < R_CONF - 1e-6) & (z > Z_MIN + 1e-6) & (z < Z_MAX - 1e-6) & np.all(np.isfinite(trajs), axis=-1)

    if hit_mask is not None:
        hit_mask = np.asarray(hit_mask, dtype=bool)
    else:
        hit_mask = ~inside[:, -1]

    loss_times = np.full(N, times[-1], dtype=np.float64)
    loss_type = np.zeros(N, dtype=int)  # 0=confined, 1=hearth, 2=radial, 3=top

    for i in range(N):
        out_idx = np.where(~inside[i])[0]
        if len(out_idx) > 0:
            k = out_idx[0]
            loss_times[i] = times[k]
            if end_pts is not None and np.all(np.isfinite(end_pts[i])):
                pt = end_pts[i]
            elif np.all(np.isfinite(trajs[i, k])):
                pt = trajs[i, k]
            elif k > 0 and np.all(np.isfinite(trajs[i, k - 1])):
                pt = trajs[i, k - 1]
            else:
                pt = trajs[i, 0]
            loss_type[i] = _classify_loss(pt)
        elif hit_mask[i]:
            diffs = np.linalg.norm(np.diff(trajs[i], axis=0), axis=-1)
            moving = np.where(diffs > 1e-12)[0]
            k = (moving[-1] + 1) if len(moving) > 0 else 0
            k = min(k, T - 1)
            loss_times[i] = times[k]
            pt = end_pts[i] if (end_pts is not None and np.all(np.isfinite(end_pts[i]))) else trajs[i, k]
            loss_type[i] = _classify_loss(pt)

    conf_curve = np.array([np.mean(loss_times >= t) for t in times])
    final_confined = float(np.mean(loss_type == 0))
    return {
        "conf_curve": conf_curve.tolist(),
        "mean_tau_s": float(np.mean(loss_times)),
        "median_tau_s": float(np.median(loss_times)),
        "final_confined": final_confined,
        "loss_hearth": float(np.mean(loss_type == 1)),
        "loss_radial": float(np.mean(loss_type == 2)),
        "loss_top": float(np.mean(loss_type == 3)),
    }


def trace_gc_mu(bfield, efield, particles, xyz0, vpar0, mu0, maxtime, n_times=100, rtol=1e-6, atol=1e-8):
    """
    Trace ESSOS's 5-state GuidingCenterMu (x, y, z, vpar, mu) where mu is strictly conserved
    and total Hamiltonian H = 0.5*m*vpar^2 + mu*|B| + q*Phi is conserved even for E_par != 0.
    """
    times = jnp.linspace(0.0, maxtime, n_times)
    args = (bfield, particles, efield)

    def rhs(t, y, _args):
        return GuidingCenterMu(t, y, args)

    def stop_cond(t, y, _args, **kwargs):
        return confinement_levelset(t, y, _args)

    term = ODETerm(rhs)
    solver = Tsit5()
    stepsize_controller = PIDController(rtol=rtol, atol=atol)
    saveat = SaveAt(subs=[diffrax.SubSaveAt(ts=times), diffrax.SubSaveAt(t1=True)])
    event = Event(stop_cond)

    @jit
    def solve_one(y0):
        sol = diffeqsolve(
            term,
            solver,
            t0=0.0,
            t1=maxtime,
            dt0=maxtime / 2000.0,
            y0=y0,
            saveat=saveat,
            stepsize_controller=stepsize_controller,
            event=event,
            max_steps=40_000,
            throw=False,
        )
        return sol.ys[0], sol.ys[1][-1], sol.event_mask

    y0_all = jnp.concatenate([jnp.asarray(xyz0), jnp.asarray(vpar0)[:, None], jnp.asarray(mu0)[:, None]], axis=-1)
    states, end_states, event_mask = vmap(solve_one)(y0_all)
    states_np = np.asarray(states)
    end_np = np.asarray(end_states)

    # Energy conservation check: H = 0.5*m*vpar^2 + mu*|B| + q*Phi
    def H_gc(st):
        x = st[:3]
        vp = st[3]
        mu = st[4]
        return 0.5 * particles.mass * vp**2 + mu * bfield.AbsB(x) + particles.charge * efield.Phi(x)

    H0 = np.asarray(vmap(H_gc)(y0_all))
    Hend = np.asarray(vmap(H_gc)(end_states))
    finite = np.isfinite(Hend) & np.all(np.isfinite(end_np), axis=-1)
    # Normalize by initial kinetic energy (eV scale)
    rel_dH = np.abs(Hend[finite] - H0[finite]) / particles.energy
    med_dH = float(np.median(rel_dH)) if len(rel_dH) > 0 else float("nan")
    p95_dH = float(np.percentile(rel_dH, 95)) if len(rel_dH) > 0 else float("nan")

    return states_np[:, :, :3], np.asarray(times), np.asarray(event_mask), end_np[:, :3], med_dH, p95_dH


def trace_full_orbit_EB(bfield, efield, initial_xyz, initial_v, charge, mass, maxtime, n_times=100, rtol=1e-6, atol=1e-8):
    """
    Full-orbit Lorentz trajectory integration with E + v x B using Diffrax Tsit5 on ESSOS fields.
    Also verifies Hamiltonian conservation H = 0.5*m*v^2 + q*Phi and non-adiabatic mu-variation.
    """
    q_over_m = charge / mass
    times = jnp.linspace(0.0, maxtime, n_times)

    def rhs(t, y, args):
        x = y[:3]
        v = y[3:]
        B = bfield.B(x)
        E = efield.E(x)
        a = q_over_m * (E + jnp.cross(v, B))
        return jnp.concatenate([v, a])

    def stop_cond(t, y, args, **kwargs):
        return confinement_levelset(t, y, args)

    term = ODETerm(rhs)
    solver = Tsit5()
    stepsize_controller = PIDController(rtol=rtol, atol=atol)
    saveat = SaveAt(subs=[diffrax.SubSaveAt(ts=times), diffrax.SubSaveAt(t1=True)])
    event = Event(stop_cond)

    @jit
    def solve_one(y0):
        sol = diffeqsolve(
            term,
            solver,
            t0=0.0,
            t1=maxtime,
            dt0=maxtime / 2000.0,
            y0=y0,
            saveat=saveat,
            stepsize_controller=stepsize_controller,
            event=event,
            max_steps=200_000,
            throw=False,
        )
        return sol.ys[0], sol.ys[1][-1], sol.event_mask

    y0_all = jnp.concatenate([jnp.asarray(initial_xyz), jnp.asarray(initial_v)], axis=-1)
    states, end_states, event_mask = vmap(solve_one)(y0_all)
    states_np = np.asarray(states)
    end_np = np.asarray(end_states)

    # Energy conservation check: H = 0.5*m*v^2 + q*Phi
    def H_fo(st):
        x = st[:3]
        v = st[3:]
        return 0.5 * mass * jnp.dot(v, v) + charge * efield.Phi(x)

    K0 = 0.5 * mass * np.sum(initial_v**2, axis=-1)
    H0 = np.asarray(vmap(H_fo)(y0_all))
    Hend = np.asarray(vmap(H_fo)(end_states))
    finite = np.isfinite(Hend)
    rel_dH = np.abs(Hend[finite] - H0[finite]) / K0[finite]
    med_dH = float(np.median(rel_dH)) if len(rel_dH) > 0 else float("nan")
    p95_dH = float(np.percentile(rel_dH, 95)) if len(rel_dH) > 0 else float("nan")

    # Non-adiabatic magnetic moment change |mu_end - mu_0| / mu_0
    def mu_fo(st):
        x = st[:3]
        v = st[3:]
        B = bfield.B(x)
        Bmag = jnp.linalg.norm(B)
        vpar = jnp.dot(v, B) / jnp.maximum(Bmag, 1e-15)
        vperp2 = jnp.maximum(jnp.dot(v, v) - vpar**2, 0.0)
        return 0.5 * mass * vperp2 / jnp.maximum(Bmag, 1e-12)

    mu0 = np.asarray(vmap(mu_fo)(y0_all))
    mu_end = np.asarray(vmap(mu_fo)(end_states))
    valid_mu = finite & (mu0 > 1e-30) & np.isfinite(mu_end)
    med_dmu = float(np.median(np.abs(mu_end[valid_mu] - mu0[valid_mu]) / mu0[valid_mu])) if np.any(valid_mu) else float("nan")

    return states_np[:, :, :3], np.asarray(times), np.asarray(event_mask), end_np[:, :3], med_dH, p95_dH, med_dmu


def compute_field_and_mhd_metrics(bfield, efield, meta):
    """Compute field strength, magnetic pressure, Maecker pinch pressure, and Larmor ratios."""
    xs = np.linspace(-0.012, 0.012, 25)
    ys = np.linspace(-0.012, 0.012, 25)
    zs = np.linspace(0.001, 0.010, 10)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    mask = (X**2 + Y**2) <= 0.012**2
    pts = jnp.asarray(np.stack([X[mask], Y[mask], Z[mask]], axis=-1))
    B_mag = np.linalg.norm(np.asarray(vmap(bfield.B)(pts)), axis=-1)
    E_mag = np.linalg.norm(np.asarray(vmap(efield.E)(pts)), axis=-1)
    P_B = B_mag**2 / (2.0 * MU0)  # Magnetic pressure (Pa)

    # Peak single-arc Maecker pinch pressure P_M = mu0 * I_arc^2 / (4 * pi^2 * a_arc^2)
    I_peak_arc = max(abs(c) for c in meta["electrode_currents"])
    a_arc = 0.0015
    P_maecker_arc = MU0 * I_peak_arc**2 / (4.0 * np.pi**2 * a_arc**2)

    B_mean = float(np.mean(B_mag))
    v_e = np.sqrt(2.0 * 1.5 * ELEMENTARY_CHARGE / ELECTRON_MASS)
    v_i = np.sqrt(2.0 * 1.0 * ELEMENTARY_CHARGE / AR_ION_MASS)
    rho_Le = ELECTRON_MASS * v_e / (ELEMENTARY_CHARGE * B_mean)
    rho_Li = AR_ION_MASS * v_i / (ELEMENTARY_CHARGE * B_mean)
    omega_ce = ELEMENTARY_CHARGE * B_mean / ELECTRON_MASS

    return {
        "B_mean_mT": B_mean * 1e3,
        "B_max_mT": float(np.max(B_mag) * 1e3),
        "B_center_4mm_mT": float(bfield.AbsB(jnp.array([0.0, 0.0, 0.004])) * 1e3),
        "E_mean_Vm": float(np.mean(E_mag)),
        "P_B_mean_Pa": float(np.mean(P_B)),
        "P_B_max_Pa": float(np.max(P_B)),
        "P_maecker_peak_arc_Pa": float(P_maecker_arc),
        "rho_Le_mm": float(rho_Le * 1e3),
        "rho_Li_mm": float(rho_Li * 1e3),
        "omega_ce_rad_s": float(omega_ce),
    }


def main():
    t_start = time.time()
    n_particles = 512
    xyz0, v_hat0 = sample_initial_phase_space(n_particles=n_particles, seed=42)

    E_e_eV = 1.5
    E_e_J = E_e_eV * ELEMENTARY_CHARGE
    v_e = np.sqrt(2.0 * E_e_J / ELECTRON_MASS)
    tau_free_e = R_CONF / v_e

    E_i_eV = 1.0
    E_i_J = E_i_eV * ELEMENTARY_CHARGE
    v_i = np.sqrt(2.0 * E_i_J / AR_ION_MASS)
    tau_free_i = R_CONF / v_i

    print(f"N = {n_particles} particles (matched phase-space across GC and Full-Orbit)")
    print(f"Electron (1.5 eV): v = {v_e:.3e} m/s, tau_0 = {tau_free_e*1e9:.2f} ns")
    print(f"Ar+ ion  (1.0 eV): v = {v_i:.3e} m/s, tau_0 = {tau_free_i*1e6:.2f} us")
    print("=" * 105)

    all_results = {
        "meta": {
            "n_particles": n_particles,
            "E_e_eV": E_e_eV,
            "tau_free_e_s": float(tau_free_e),
            "E_i_eV": E_i_eV,
            "tau_free_i_s": float(tau_free_i),
            "R_CONF_m": R_CONF,
            "Z_MIN_m": Z_MIN,
            "Z_MAX_m": Z_MAX,
        },
        "field_metrics": {},
        "essos_gc_B_only": {},
        "essos_gc_mu_BE": {},
        "essos_fullorbit_B_only": {},
        "fullorbit_BE_electrons": {},
        "fullorbit_BE_ions": {},
        "sweeps": {
            "current_A": {},
            "voltage_V": {},
            "tilt_deg": {},
        },
    }

    movie_trajs = {}

    for cfg in CONFIGS:
        print(f"\n>>> Configuration: {cfg}")
        bfield, efield, meta = build_arc_configuration(cfg, total_current=460.0, bulk_voltage=4.0)
        fm = compute_field_and_mhd_metrics(bfield, efield, meta)
        all_results["field_metrics"][cfg] = fm
        print(
            f"  [Fields & MHD] |B|_mean={fm['B_mean_mT']:5.2f} mT, |B|_max={fm['B_max_mT']:5.2f} mT, "
            f"B(0,0,4mm)={fm['B_center_4mm_mT']:4.2f} mT | rho_Le={fm['rho_Le_mm']:.2f} mm, rho_Li={fm['rho_Li_mm']:.0f} mm | "
            f"P_Maecker(1 arc)={fm['P_maecker_peak_arc_Pa']:.0f} Pa"
        )

        v0_e = v_e * v_hat0
        v0_i = v_i * v_hat0
        vpar0_e, mu0_e, vpar_over_v_e = compute_vpar_and_mu(bfield, xyz0, v0_e, ELECTRON_MASS)

        particles_e = Particles(
            initial_xyz=xyz0,
            initial_vparallel_over_v=vpar_over_v_e,
            charge=ELECTRON_CHARGE,
            mass=ELECTRON_MASS,
            energy=E_e_J,
            initial_xyz_fullorbit=jnp.asarray(xyz0),
            initial_vxvyvz=jnp.asarray(v0_e),
        )

        # 1. ESSOS Native GuidingCenterAdaptative (B-only, exact E_k = const & mu = const)
        t0 = time.time()
        tr_gc_B = Tracing(
            field=bfield,
            electric_field=Electric_field_zero(),
            model="GuidingCenterAdaptative",
            particles=particles_e,
            maxtime=1.0e-6,
            times_to_trace=100,
            rtol=1e-6,
            atol=1e-8,
            solver=Tsit5(),
            stopping_criteria=confinement_levelset,
            max_steps=40_000,
            progress=False,
        )
        m_gc_B = analyze_trajectories(tr_gc_B.trajectories_xyz, tr_gc_B.times, tr_gc_B.boundary_hits)
        all_results["essos_gc_B_only"][cfg] = m_gc_B
        print(
            f"  [ESSOS GC B-only  ] conf@1us={m_gc_B['final_confined']*100:5.1f}% | "
            f"mean_tau={m_gc_B['mean_tau_s']*1e9:6.1f} ns ({m_gc_B['mean_tau_s']/tau_free_e:4.1f}x) | "
            f"loss(H/R/T)={m_gc_B['loss_hearth']*100:4.1f}/{m_gc_B['loss_radial']*100:4.1f}/{m_gc_B['loss_top']*100:4.1f}%  ({time.time()-t0:.1f}s)"
        )

        # 2. ESSOS GuidingCenterMu (5-state, mu=const, Hamiltonian-conserving with E_par != 0)
        t0 = time.time()
        tr_gcm, t_gcm, hits_gcm, ends_gcm, med_dH_gc, p95_dH_gc = trace_gc_mu(
            bfield, efield, particles_e, xyz0, vpar0_e, mu0_e, maxtime=1.0e-6, n_times=100
        )
        m_gc_BE = analyze_trajectories(tr_gcm, t_gcm, hits_gcm, end_pts=ends_gcm)
        m_gc_BE["median_rel_dH"] = med_dH_gc
        m_gc_BE["p95_rel_dH"] = p95_dH_gc
        all_results["essos_gc_mu_BE"][cfg] = m_gc_BE
        print(
            f"  [ESSOS GC-mu B+E  ] conf@1us={m_gc_BE['final_confined']*100:5.1f}% | "
            f"mean_tau={m_gc_BE['mean_tau_s']*1e9:6.1f} ns ({m_gc_BE['mean_tau_s']/tau_free_e:4.1f}x) | "
            f"loss(H/R/T)={m_gc_BE['loss_hearth']*100:4.1f}/{m_gc_BE['loss_radial']*100:4.1f}/{m_gc_BE['loss_top']*100:4.1f}% | "
            f"med|dH/K0|={med_dH_gc:.1e}  ({time.time()-t0:.1f}s)"
        )

        # 3. ESSOS Native FullOrbitAdaptative (Exact Lorentz v x B, no E)
        t0 = time.time()
        tr_fo_B = Tracing(
            field=bfield,
            model="FullOrbitAdaptative",
            particles=particles_e,
            maxtime=1.0e-6,
            times_to_trace=100,
            rtol=1e-6,
            atol=1e-8,
            solver=Tsit5(),
            stopping_criteria=confinement_levelset,
            max_steps=200_000,
            progress=False,
        )
        m_fo_B = analyze_trajectories(tr_fo_B.trajectories_xyz, tr_fo_B.times, tr_fo_B.boundary_hits)
        all_results["essos_fullorbit_B_only"][cfg] = m_fo_B
        print(
            f"  [ESSOS FO B-only  ] conf@1us={m_fo_B['final_confined']*100:5.1f}% | "
            f"mean_tau={m_fo_B['mean_tau_s']*1e9:6.1f} ns ({m_fo_B['mean_tau_s']/tau_free_e:4.1f}x) | "
            f"loss(H/R/T)={m_fo_B['loss_hearth']*100:4.1f}/{m_fo_B['loss_radial']*100:4.1f}/{m_fo_B['loss_top']*100:4.1f}%  ({time.time()-t0:.1f}s)"
        )

        # 4. Exact Full-Orbit Lorentz (B + E, electrons 1.5 eV)
        t0 = time.time()
        tr_fo_BE, t_fo_BE, hits_fo_BE, ends_fo_BE, med_dH_e, p95_dH_e, med_dmu_e = trace_full_orbit_EB(
            bfield, efield, xyz0, v0_e, ELECTRON_CHARGE, ELECTRON_MASS, maxtime=1.0e-6, n_times=100
        )
        m_fo_BE = analyze_trajectories(tr_fo_BE, t_fo_BE, hits_fo_BE, end_pts=ends_fo_BE)
        m_fo_BE["median_rel_dH"] = med_dH_e
        m_fo_BE["p95_rel_dH"] = p95_dH_e
        m_fo_BE["median_rel_dmu"] = med_dmu_e
        all_results["fullorbit_BE_electrons"][cfg] = m_fo_BE
        print(
            f"  [FullOrbit B+E e- ] conf@1us={m_fo_BE['final_confined']*100:5.1f}% | "
            f"mean_tau={m_fo_BE['mean_tau_s']*1e9:6.1f} ns ({m_fo_BE['mean_tau_s']/tau_free_e:4.1f}x) | "
            f"loss(H/R/T)={m_fo_BE['loss_hearth']*100:4.1f}/{m_fo_BE['loss_radial']*100:4.1f}/{m_fo_BE['loss_top']*100:4.1f}% | "
            f"med|dH/K0|={med_dH_e:.1e}, med|dmu/mu|={med_dmu_e:.2f}  ({time.time()-t0:.1f}s)"
        )

        # 5. Exact Full-Orbit Lorentz (B + E, Ar+ ions 1.0 eV)
        t0 = time.time()
        tr_i_BE, t_i_BE, hits_i_BE, ends_i_BE, med_dH_i, p95_dH_i, _ = trace_full_orbit_EB(
            bfield, efield, xyz0, v0_i, AR_ION_CHARGE, AR_ION_MASS, maxtime=1.5e-5, n_times=100
        )
        m_i_BE = analyze_trajectories(tr_i_BE, t_i_BE, hits_i_BE, end_pts=ends_i_BE)
        m_i_BE["median_rel_dH"] = med_dH_i
        m_i_BE["p95_rel_dH"] = p95_dH_i
        all_results["fullorbit_BE_ions"][cfg] = m_i_BE
        print(
            f"  [FullOrbit B+E Ar+] conf@15us={m_i_BE['final_confined']*100:5.1f}% | "
            f"mean_tau={m_i_BE['mean_tau_s']*1e6:6.2f} us ({m_i_BE['mean_tau_s']/tau_free_i:4.2f}x) | "
            f"loss(H/R/T)={m_i_BE['loss_hearth']*100:4.1f}/{m_i_BE['loss_radial']*100:4.1f}/{m_i_BE['loss_top']*100:4.1f}% | "
            f"med|dH/K0|={med_dH_i:.1e}  ({time.time()-t0:.1f}s)"
        )

        # Save smooth high-res trajectories (64 particles, 200 frames) for movies!
        tr_mov_eB, t_mov_eB, _, _, _, _, _ = trace_full_orbit_EB(
            bfield, build_arc_configuration(cfg, total_current=460.0, bulk_voltage=0.0)[1],
            xyz0[:64], v0_e[:64], ELECTRON_CHARGE, ELECTRON_MASS, maxtime=3.5e-7, n_times=180
        )
        tr_mov_eBE, t_mov_eBE, _, _, _, _, _ = trace_full_orbit_EB(
            bfield, efield, xyz0[:64], v0_e[:64], ELECTRON_CHARGE, ELECTRON_MASS, maxtime=3.5e-7, n_times=180
        )
        tr_mov_iBE, t_mov_iBE, _, _, _, _, _ = trace_full_orbit_EB(
            bfield, efield, xyz0[:64], v0_i[:64], AR_ION_CHARGE, AR_ION_MASS, maxtime=1.5e-5, n_times=180
        )
        movie_trajs[cfg] = {
            "e_B": tr_mov_eB,
            "e_BE": tr_mov_eBE,
            "i_BE": tr_mov_iBE,
        }

    # --- Parameter Sweeps (256 particles for fast, clean curves) ---
    print("\n" + "=" * 105)
    print(">>> Running parameter sweeps (current, bulk voltage, 4-arc tilt angle)...")
    xyz_s, v_hat_s = xyz0[:256], v_hat0[:256]
    v0_es = v_e * v_hat_s
    v0_is = v_i * v_hat_s

    # Sweep 1: Total Current I_tot (1-arc vs 2-arc vs 4-arc equal, B-only Full-Orbit electrons)
    for I_tot in [100.0, 230.0, 460.0, 920.0, 1840.0]:
        row = {}
        for cfg in ["1arc_vertical", "2arc_tilted", "4arc_equal", "4arc_modulated"]:
            bf, ef0, _ = build_arc_configuration(cfg, total_current=I_tot, bulk_voltage=0.0)
            tr, ts, hits, ends, _, _, dmu = trace_full_orbit_EB(
                bf, ef0, xyz_s, v0_es, ELECTRON_CHARGE, ELECTRON_MASS, maxtime=1.0e-6, n_times=80
            )
            m = analyze_trajectories(tr, ts, hits, end_pts=ends)
            row[cfg] = {"mean_tau_ns": m["mean_tau_s"] * 1e9, "final_confined": m["final_confined"], "median_rel_dmu": dmu}
        all_results["sweeps"]["current_A"][str(int(I_tot))] = row
        print(
            f"  I={I_tot:6.0f} A (FO B-only e-): 1arc={row['1arc_vertical']['mean_tau_ns']:5.1f} ns | "
            f"2arc={row['2arc_tilted']['mean_tau_ns']:5.1f} ns | "
            f"4arc={row['4arc_equal']['mean_tau_ns']:5.1f} ns (dmu={row['4arc_equal']['median_rel_dmu']:.2f}) | "
            f"4arc_mod={row['4arc_modulated']['mean_tau_ns']:5.1f} ns"
        )

    # Sweep 2: Bulk Voltage V_bulk (0, 0.5, 1.5, 4.0, 10.0 V) for Full-Orbit e- and Ar+
    for V_b in [0.0, 0.5, 1.5, 4.0, 10.0]:
        row = {}
        for cfg in ["1arc_vertical", "2arc_tilted", "4arc_equal"]:
            bf, ef, _ = build_arc_configuration(cfg, total_current=460.0, bulk_voltage=V_b)
            tre, tse, he, ee, _, _, _ = trace_full_orbit_EB(
                bf, ef, xyz_s, v0_es, ELECTRON_CHARGE, ELECTRON_MASS, maxtime=1.0e-6, n_times=80
            )
            me = analyze_trajectories(tre, tse, he, end_pts=ee)
            tri, tsi, hi, ei, _, _, _ = trace_full_orbit_EB(
                bf, ef, xyz_s, v0_is, AR_ION_CHARGE, AR_ION_MASS, maxtime=1.5e-5, n_times=80
            )
            mi = analyze_trajectories(tri, tsi, hi, end_pts=ei)
            row[cfg] = {
                "e_mean_tau_ns": me["mean_tau_s"] * 1e9,
                "e_loss_hearth": me["loss_hearth"],
                "i_mean_tau_us": mi["mean_tau_s"] * 1e6,
                "i_conf_15us": mi["final_confined"],
            }
        all_results["sweeps"]["voltage_V"][str(V_b)] = row
        print(
            f"  V_bulk={V_b:4.1f} V: e- tau(1/2/4)={row['1arc_vertical']['e_mean_tau_ns']:5.1f}/{row['2arc_tilted']['e_mean_tau_ns']:5.1f}/{row['4arc_equal']['e_mean_tau_ns']:5.1f} ns | "
            f"Ar+ conf@15us(1/2/4)={row['1arc_vertical']['i_conf_15us']*100:4.1f}/{row['2arc_tilted']['i_conf_15us']*100:4.1f}/{row['4arc_equal']['i_conf_15us']*100:4.1f}%"
        )

    # Sweep 3: 4-Arc Electrode Tilt Angle (15, 22, 32, 45, 55 deg)
    for tilt in [15.0, 22.0, 32.0, 45.0, 55.0]:
        bf_B, ef_0, _ = build_arc_configuration("4arc_equal", total_current=460.0, bulk_voltage=0.0, tilt_deg=tilt)
        bf_BE, ef_BE, _ = build_arc_configuration("4arc_equal", total_current=460.0, bulk_voltage=4.0, tilt_deg=tilt)
        trB, tsB, hB, eB, _, _, _ = trace_full_orbit_EB(
            bf_B, ef_0, xyz_s, v0_es, ELECTRON_CHARGE, ELECTRON_MASS, maxtime=1.0e-6, n_times=80
        )
        mB = analyze_trajectories(trB, tsB, hB, end_pts=eB)
        trBE, tsBE, hBE, eBE, _, _, _ = trace_full_orbit_EB(
            bf_BE, ef_BE, xyz_s, v0_es, ELECTRON_CHARGE, ELECTRON_MASS, maxtime=1.0e-6, n_times=80
        )
        mBE = analyze_trajectories(trBE, tsBE, hBE, end_pts=eBE)
        tri, tsi, hi, ei, _, _, _ = trace_full_orbit_EB(
            bf_BE, ef_BE, xyz_s, v0_is, AR_ION_CHARGE, AR_ION_MASS, maxtime=1.5e-5, n_times=80
        )
        mi = analyze_trajectories(tri, tsi, hi, end_pts=ei)
        all_results["sweeps"]["tilt_deg"][str(int(tilt))] = {
            "e_B_mean_tau_ns": mB["mean_tau_s"] * 1e9,
            "e_BE_mean_tau_ns": mBE["mean_tau_s"] * 1e9,
            "e_BE_loss_hearth": mBE["loss_hearth"],
            "i_BE_conf_15us": mi["final_confined"],
            "i_BE_mean_tau_us": mi["mean_tau_s"] * 1e6,
        }
        print(
            f"  Tilt={tilt:4.0f} deg (4-arc): e-(B)={mB['mean_tau_s']*1e9:5.1f} ns | "
            f"e-(B+E)={mBE['mean_tau_s']*1e9:5.1f} ns (hearth={mBE['loss_hearth']*100:4.1f}%) | "
            f"Ar+ conf@15us={mi['final_confined']*100:4.1f}%"
        )

    with open(os.path.join(OUT_DIR, "confinement_summary.json"), "w") as f:
        json.dump(all_results, f, indent=2)

    np.savez_compressed(
        os.path.join(OUT_DIR, "movie_trajectories.npz"),
        **{f"{cfg}_{k}": v for cfg, d in movie_trajs.items() for k, v in d.items()},
    )
    print(f"\nCompleted full validated suite in {time.time() - t_start:.1f}s.")


if __name__ == "__main__":
    main()
