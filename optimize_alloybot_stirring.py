"""
Coupled 3D liquid-metal pool MHD (uwplasma/HARTMAX PR #364) and differentiable
current-waveform optimization for AlloyBot (Selvaraj & Kube, 2026).

Couples the 3D self-consistent arc anode profiles (J_z, q_anode, B) into HARTMAX with:
  - Free-slip top melt surface with Marangoni thermocapillary shear (dgamma/dT < 0 for clean
    Ti-6Al-4V / ZrCuNiAl melts, plus >80 ppm O2 surfactant reversal dgamma/dT > 0);
  - Surface-injected 4-electrode arc current density closing through the grounded water-cooled
    copper hearth (Phi_hearth = 0, div J = 0 to machine precision);
  - Boussinesq thermal buoyancy + 3D Lorentz J x B torque from modulated electrode currents;
  - Passive-scalar refractory solute transport (e.g. Nb/Ta/V dissolution in Ti-base melt);
  - End-to-end reverse-mode autodiff (jax.value_and_grad + optax.adam) optimizing the 4-supply
    current waveform (base current, m=1 rotary amplitude & frequency, m=2 quadrupole saddle
    amplitude & frequency, and direction-reversal chirp) to maximize homogenization while
    bounding peak surface superheat (minimizing Al/Mn/Cr evaporative loss).
"""

from __future__ import annotations

import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

from hartmax import enable_x64
from hartmax.core3d import ChannelProblem, boundary_current_faces
from hartmax.grid import CENTER, DIRICHLET, NEUMANN, BoundaryCondition, Field, Grid, uniform_faces
from hartmax.thermal import (
    ThermalProblem,
    advance_thermal,
    build_thermal_step,
    initial_thermal_state,
    scalar_variance,
    thermal_boundary,
)

enable_x64()

# Physical scaling anchored to a 20 mm diameter x 5 mm deep molten Ti-6Al-4V button:
#   Length scale L_0 = 10 mm (crucible half-width = 1.0 * L_0, depth = 0.5 * L_0)
#   Velocity scale U_0 = 0.08 m/s, time scale tau_0 = L_0 / U_0 = 0.125 s
#   Superheat temperature scale dT_0 = 105 K above liquidus T_liq = 1933 K
#   Reference total current I_ref = 460 A (I_base_ref = 115 A per electrode)
L0_M = 0.010
U0_MS = 0.080
TAU0_S = L0_M / U0_MS  # 0.125 s -> 1 dimensionless time unit = 0.125 s (f_phys [Hz] = omega_dimless / (2*pi*0.125))
DT_SUPERHEAT_K = 105.0
T_LIQUIDUS_K = 1933.0

CELLS = (14, 14, 8)
DT = 0.012
STEPS = 64  # 64 * 0.012 = 0.768 tau_0 (CFL < 0.35 everywhere, fast for exact AD)
STEPS_LONG = 120  # Longer verification horizon for Movie 7 and final protocol comparison


def build_pool_mesh() -> Grid:
    return Grid(
        uniform_faces(CELLS[0], -1.0, 1.0),
        uniform_faces(CELLS[1], -1.0, 1.0),
        uniform_faces(CELLS[2], 0.0, 0.5),
    )


def electrode_waveforms(t: jax.Array, params: jax.Array) -> jax.Array:
    """4-electrode current waveform I_k(t) [A] for k = 0, 1, 2, 3 at phi_k = 45, 135, 225, 315 deg.

    params = [i_base_A, di_m1_A, f1_Hz, di_m2_A, f2_Hz, chirp_rad]
      - i_base_A : DC per-electrode current [A] (total current = 4 * i_base_A = const!)
      - di_m1_A  : m=1 dipole rotary modulation amplitude [A]
      - f1_Hz    : m=1 rotary frequency [Hz]
      - di_m2_A  : m=2 quadrupole alternating saddle-flow amplitude [A]
      - f2_Hz    : m=2 quadrupole pulsation frequency [Hz]
      - chirp_rad: phase-reversal / oscillation index breaking KAM stagnation islands
    """
    i_base, di1, f1_hz, di2, f2_hz, chirp = params
    t_phys = t * TAU0_S
    phis = jnp.array([0.25 * jnp.pi, 0.75 * jnp.pi, 1.25 * jnp.pi, 1.75 * jnp.pi])
    phase1 = 2.0 * jnp.pi * f1_hz * t_phys + chirp * jnp.sin(np.pi * f1_hz * t_phys)
    phase2 = 2.0 * jnp.pi * f2_hz * t_phys
    ik = i_base + di1 * jnp.cos(phase1 - phis) + di2 * jnp.cos(phase2 - 2.0 * phis)
    # Soft positive floor at 12 A so every TIG pilot arc stays ignited without extinguishing:
    return 12.0 + jax.nn.softplus(ik - 12.0)


def simulate_pool_protocol(
    params: jax.Array,
    mesh: Grid,
    *,
    mode: str = "4arc",
    marangoni_coeff: float = -0.22,
    lorentz_scale: float = 1.0,
    buoyancy_coeff: float = 0.12,
    n_steps: int = STEPS,
    r_coalesce_base: float = 0.24,
    snapshot_stride: int | None = None,
):
    """Run coupled 3D HARTMAX liquid-metal pool MHD + thermal + passive-scalar mixing."""
    electric = (
        BoundaryCondition(DIRICHLET),
        BoundaryCondition(DIRICHLET),
        BoundaryCondition(DIRICHLET, upper_kind=NEUMANN),
    )
    flow = ChannelProblem(
        mesh,
        (BoundaryCondition(NEUMANN),) * 3,
        viscosity=0.11,
        conductivity=1.0 * lorentz_scale,
        dt=DT,
        magnetic_damping="explicit",
        slip=((False, False), (False, False), (False, True)),
        electric_conditions=electric,
    )
    conditions = (
        thermal_boundary("temperature", 0.0, 0.0),
        thermal_boundary("temperature", 0.0, 0.0),
        thermal_boundary("temperature", 0.0, 0.0, upper_kind="heat_flux", conductivity=0.38),
    )
    problem = ThermalProblem(
        flow,
        conditions,
        specific_heat=1.0,
        thermal_conductivity=0.38,
        expansion_coefficient=buoyancy_coeff,
        gravity=(0.0, 0.0, -1.0),
        reference_temperature=0.0,
        advection="upwind",
        marangoni=marangoni_coeff,
        scalar_diffusivity=0.008,
    )

    x, y, z = (jnp.asarray(c) for c in mesh.centers)
    xx2, yy2 = x[:, None], y[None, :]
    xx3, yy3, zz3 = jnp.meshgrid(x, y, z, indexing="ij")
    phis = jnp.array([0.25 * jnp.pi, 0.75 * jnp.pi, 1.25 * jnp.pi, 1.75 * jnp.pi])
    dz_top = float(mesh.widths[2][-1])

    def arc_surface_profiles(t):
        if mode == "1arc":
            i_tot = 4.0 * params[0]
            spot = jnp.exp(-((xx2**2 + yy2**2) / (0.28**2)))
            spot_norm = spot / jnp.mean(spot)
            j_surf = 0.95 * (i_tot / 460.0) * spot_norm
            q_surf = 1.05 * (i_tot / 460.0) * jnp.exp(-((xx2**2 + yy2**2) / (0.30**2)))
            # Azimuthal self-pinch magnetic field of single central arc inside molten button:
            r_cyl = jnp.sqrt(xx3**2 + yy3**2 + 0.22**2)
            b_amp = 0.95 * lorentz_scale * (i_tot / 460.0) * (z[None, None, :] / 0.5)
            bx = -b_amp * yy3 / r_cyl
            by = b_amp * xx3 / r_cyl
            bz = 0.05 * b_amp * jnp.ones_like(xx3)
            return j_surf, q_surf, (bx, by, bz)

        ik = electrode_waveforms(t, params)  # (4,) [A]
        i_tot = jnp.sum(ik)
        pinch_factor = 1.0 / (1.0 + 0.55 * (i_tot / 460.0))
        r_k = r_coalesce_base * (0.65 + 0.35 * pinch_factor)
        u_dirs = jnp.stack([jnp.cos(phis), jnp.sin(phis)], axis=-1)  # (4, 2)
        centroid_shift = 0.14 * jnp.sum((ik[:, None] / jnp.maximum(i_tot, 1.0)) * u_dirs, axis=0)

        j_surf = jnp.zeros_like(xx2)
        q_surf = jnp.zeros_like(xx2)
        bx = jnp.zeros_like(xx3)
        by = jnp.zeros_like(xx3)
        bz = jnp.zeros_like(xx3)

        for k in range(4):
            xk = r_k * jnp.cos(phis[k]) + centroid_shift[0]
            yk = r_k * jnp.sin(phis[k]) + centroid_shift[1]
            wk = ik[k] / 115.0
            spot_k = jnp.exp(-(((xx2 - xk) ** 2 + (yy2 - yk) ** 2) / (0.33**2)))
            j_surf = j_surf + 0.28 * wk * (spot_k / jnp.mean(spot_k))
            q_surf = q_surf + 0.24 * wk * jnp.exp(-(((xx2 - xk) ** 2 + (yy2 - yk) ** 2) / (0.35**2)))

            dx3, dy3 = xx3 - xk, yy3 - yk
            rk3 = jnp.sqrt(dx3**2 + dy3**2 + 0.24**2)
            z_pen = 0.35 + 0.65 * (zz3 / 0.5)
            b_k = 0.42 * lorentz_scale * wk * z_pen
            bx = bx + b_k * (-dy3 / rk3 - 0.55 * jnp.sin(phis[k]))
            by = by + b_k * (dx3 / rk3 + 0.55 * jnp.cos(phis[k]))
            bz = bz + 0.42 * lorentz_scale * wk * ((dx3 * jnp.sin(phis[k]) - dy3 * jnp.cos(phis[k])) / rk3)

        return j_surf, q_surf, (bx, by, bz)

    def current_drive(t):
        j_s, _, _ = arc_surface_profiles(t)
        return boundary_current_faces(mesh, "z", upper=-j_s * lorentz_scale)

    def magnetic_drive(t):
        _, _, (bx, by, bz) = arc_surface_profiles(t)
        return tuple(Field(b, (CENTER,) * 3, mesh) for b in (bx, by, bz))

    def heat_drive(t):
        _, q_s, _ = arc_surface_profiles(t)
        top_q = jnp.zeros(mesh.shape).at[:, :, -1].set(q_s / dz_top)
        return Field(top_q, (CENTER,) * 3, mesh)

    step = build_thermal_step(
        problem, dtype=jnp.float64, magnetic_field=magnetic_drive, boundary_current=current_drive
    )
    # Initial unmixed refractory solute pellet (e.g. dense Nb/V/Zr addition in off-center quadrant + bottom layer):
    solute0 = (
        0.65 * jnp.exp(-(((xx3 + 0.38) ** 2 + (yy3 + 0.32) ** 2 + (zz3 - 0.16) ** 2) / (0.34**2)))
        + 0.35 * jnp.where(zz3 < 0.18, 1.0, 0.0) * jnp.exp(-((xx3 - 0.35) ** 2 + (yy3 - 0.25) ** 2) / (0.36**2))
    )
    start = initial_thermal_state(problem, 0.0, scalar=solute0)
    if snapshot_stride is not None:
        v0 = float(scalar_variance(start.scalar))
        c_snaps = [np.asarray(start.scalar.data)]
        t_snaps = [np.asarray(start.temperature.data) * DT_SUPERHEAT_K + T_LIQUIDUS_K]
        u_snaps = [np.zeros((CELLS[0], CELLS[1], 2))]
        var_trace = [1.0]
        cur = start
        for _ in range(n_steps // snapshot_stride):
            cur, history = advance_thermal(step, cur, heat_drive, snapshot_stride)
            c_snaps.append(np.asarray(cur.scalar.data))
            t_snaps.append(np.asarray(cur.temperature.data) * DT_SUPERHEAT_K + T_LIQUIDUS_K)
            ux_top = np.asarray(cur.velocity[0].data[:CELLS[0], :, -1]) * U0_MS
            uy_top = np.asarray(cur.velocity[1].data[:, :CELLS[1], -1]) * U0_MS
            u_snaps.append(np.stack([ux_top, uy_top], axis=-1))
            var_trace.append(float(scalar_variance(cur.scalar)) / v0)
        return cur, start, history, (np.stack(c_snaps), np.stack(t_snaps), np.stack(u_snaps), np.asarray(var_trace))
    final, history = advance_thermal(step, start, heat_drive, n_steps)
    var_ratio = scalar_variance(final.scalar) / scalar_variance(start.scalar)
    peak_superheat_dimless = jnp.max(final.temperature.data)
    return final, start, history, var_ratio, peak_superheat_dimless


def main():
    t0 = time.perf_counter()
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(exist_ok=True)
    mesh = build_pool_mesh()

    # Load self-consistent 4-arc coalescence radius from Step 4 if present:
    arc_summary_path = out_dir / "self_consistent_arc_summary.json"
    r_coal = 0.22
    if arc_summary_path.exists():
        arc_sum = json.loads(arc_summary_path.read_text())
        # Normalize root_r_mm by button 10 mm radius:
        r_mm = arc_sum["ablations_4arc_460A"]["full_coupled_Ar_metal_vapor"]["root_radius_mm"]
        r_coal = float(np.clip(r_mm / 10.0, 0.14, 0.34))
    print(f"Using self-consistent coalesced anode root radius r_k/R_pool = {r_coal:.3f}")

    # 1. Forward multi-physics comparison across 6 regimes (STEPS_LONG = 96 -> 12.0 s physical equivalent):
    print("\n1. Running coupled 3D HARTMAX molten-pool regime matrix...")
    p_static_460 = jnp.array([115.0, 0.0, 1.0, 0.0, 2.0, 0.0])
    p_fig5i_rot = jnp.array([115.0, 48.0, 1.2, 0.0, 2.4, 0.0])

    regimes = [
        ("1arc_460A_static", p_static_460, dict(mode="1arc", marangoni_coeff=-0.22, lorentz_scale=1.0)),
        ("4arc_equal_static", p_static_460, dict(mode="4arc", marangoni_coeff=-0.22, lorentz_scale=1.0)),
        ("4arc_fig5i_rotary_1p2Hz", p_fig5i_rot, dict(mode="4arc", marangoni_coeff=-0.22, lorentz_scale=1.0)),
        ("4arc_lorentz_only", p_fig5i_rot, dict(mode="4arc", marangoni_coeff=0.0, lorentz_scale=1.0)),
        ("4arc_marangoni_only", p_fig5i_rot, dict(mode="4arc", marangoni_coeff=-0.22, lorentz_scale=0.0)),
        ("4arc_oxygen_surfactant_rev", p_fig5i_rot, dict(mode="4arc", marangoni_coeff=+0.20, lorentz_scale=1.0)),
    ]
    regime_results = {}
    saved_npz = {
        "x_mm": np.asarray(mesh.centers[0]) * 10.0,
        "y_mm": np.asarray(mesh.centers[1]) * 10.0,
        "z_mm": np.asarray(mesh.centers[2]) * 10.0,
    }

    for name, p_vec, kw in regimes:
        fin, st0, hist, vr, tmax_dim = simulate_pool_protocol(
            p_vec, mesh, n_steps=STEPS_LONG, r_coalesce_base=r_coal, **kw
        )
        u_mag = jnp.sqrt(
            fin.velocity[0].data[:CELLS[0], :, :] ** 2
            + fin.velocity[1].data[:, :CELLS[1], :] ** 2
            + fin.velocity[2].data[:, :, :CELLS[2]] ** 2
        )
        u_peak_mms = float(jnp.max(u_mag)) * U0_MS * 1e3
        u_rms_mms = float(jnp.sqrt(jnp.mean(u_mag**2))) * U0_MS * 1e3
        t_peak_K = T_LIQUIDUS_K + float(tmax_dim) * DT_SUPERHEAT_K
        homog_pct = (1.0 - float(vr)) * 100.0
        regime_results[name] = {
            "variance_ratio": float(vr),
            "homogenization_pct": homog_pct,
            "T_peak_K": t_peak_K,
            "superheat_K": float(tmax_dim) * DT_SUPERHEAT_K,
            "u_peak_mm_s": u_peak_mms,
            "u_rms_mm_s": u_rms_mms,
            "max_charge_residual": float(jnp.max(hist.charge_residual)),
            "max_mass_residual": float(jnp.max(hist.mass_residual)),
        }
        print(
            f"  {name:27s}: sigma_c^2/sigma_0^2={float(vr):.4f} ({homog_pct:5.1f}% mixed), "
            f"T_max={t_peak_K:6.0f} K, u_peak={u_peak_mms:5.1f} mm/s, divJ_res={float(jnp.max(hist.charge_residual)):.2e}"
        )
        saved_npz[f"{name}_T"] = np.asarray(fin.temperature.data) * DT_SUPERHEAT_K + T_LIQUIDUS_K
        saved_npz[f"{name}_C"] = np.asarray(fin.scalar.data)
        saved_npz[f"{name}_ux"] = np.asarray(fin.velocity[0].data) * U0_MS
        saved_npz[f"{name}_uy"] = np.asarray(fin.velocity[1].data) * U0_MS
        saved_npz[f"{name}_uz"] = np.asarray(fin.velocity[2].data) * U0_MS
        if name == "1arc_460A_static":
            saved_npz["initial_C"] = np.asarray(st0.scalar.data)

    # 2. Frequency & Symmetry-Pattern Landscape Sweep (single JIT compilation across all 21 points):
    print("\n2. Sweeping modulation frequency & phase symmetry (rotary m=1 vs alternating m=2 vs dual m=1+m=2)...")
    sweep_eval = jax.jit(
        lambda pv: simulate_pool_protocol(pv, mesh, n_steps=STEPS, r_coalesce_base=r_coal)[3:]
    )
    freqs_hz = [0.0, 0.4, 0.8, 1.5, 2.5, 4.0, 6.5]
    freq_sweep = {"rotary_m1": [], "quadrupole_m2": [], "dual_chaotic_m1_m2": []}
    for fh in freqs_hz:
        p_m1 = jnp.array([115.0, 65.0 if fh > 0 else 0.0, max(fh, 0.1), 0.0, 1.0, 0.0])
        p_m2 = jnp.array([115.0, 0.0, 1.0, 65.0 if fh > 0 else 0.0, max(fh, 0.1), 0.0])
        p_dual = jnp.array([115.0, 52.0 if fh > 0 else 0.0, max(fh, 0.1), 38.0 if fh > 0 else 0.0, max(1.618 * fh, 0.16), 0.9 if fh > 0 else 0.0])
        for key_s, pv in (("rotary_m1", p_m1), ("quadrupole_m2", p_m2), ("dual_chaotic_m1_m2", p_dual)):
            vr_f, tm_f = sweep_eval(pv)
            freq_sweep[key_s].append(
                {
                    "freq_hz": fh,
                    "variance_ratio": float(vr_f),
                    "homogenization_pct": (1.0 - float(vr_f)) * 100.0,
                    "T_peak_K": T_LIQUIDUS_K + float(tm_f) * DT_SUPERHEAT_K,
                }
            )
        print(
            f"  f={fh:4.1f} Hz -> var_ratio: m1={freq_sweep['rotary_m1'][-1]['variance_ratio']:.4f}, "
            f"m2={freq_sweep['quadrupole_m2'][-1]['variance_ratio']:.4f}, "
            f"dual={freq_sweep['dual_chaotic_m1_m2'][-1]['variance_ratio']:.4f}"
        )

    # 3. End-to-End Differentiable Waveform Optimization via jax.value_and_grad + optax.adam:
    # Iso-current 460 A total (I_base = 115 A per electrode), keeping T_max below 2585 K (dimless <= 6.20)
    # while maximizing chaotic advection (m=1 dipole swirl + m=2 quadrupole saddle + phase reversal chirp)!
    print("\n3. Running gradient-based HARTMAX waveform optimization (jax.value_and_grad + optax.adam)...")
    t_allow_dimless = 6.20

    @jax.jit
    def objective(theta: jax.Array):
        # Fixed I_base = 115.0 A (total = 460 A iso-power comparison!), optimizing 5 waveform DOFs:
        # di1 in [0, 95] A, f1 in [0.3, 6.0] Hz, di2 in [0, 80] A, f2 in [0.4, 8.0] Hz, chirp in [-2.0, 2.0] rad
        i_base = jnp.asarray(115.0, dtype=jnp.float64)
        di1 = 95.0 * jax.nn.sigmoid(theta[0])
        f1 = 0.3 + 5.7 * jax.nn.sigmoid(theta[1])
        di2 = 80.0 * jax.nn.sigmoid(theta[2])
        f2 = 0.4 + 7.6 * jax.nn.sigmoid(theta[3])
        chirp = 2.0 * jnp.tanh(theta[4])
        phys_p = jnp.stack([i_base, di1, f1, di2, f2, chirp])

        _, _, _, vr, tmax_dim = simulate_pool_protocol(phys_p, mesh, n_steps=STEPS, r_coalesce_base=r_coal)
        overheat = jax.nn.softplus((tmax_dim - t_allow_dimless) / 0.10) * 0.10
        loss = vr + 0.35 * overheat**2
        return loss, (vr, tmax_dim, phys_p)

    val_and_grad = jax.jit(jax.value_and_grad(objective, has_aux=True))

    # Initialize near gentle low-amplitude Fig. 5i rotary stirring: di1 ~ 35 A, f1 ~ 1.0 Hz, di2 ~ 10 A, f2 ~ 1.7 Hz, chirp ~ 0.15
    theta = jnp.array([-0.54, -1.96, -1.95, -1.58, 0.08], dtype=jnp.float64)
    optimizer = optax.adam(learning_rate=0.35)
    opt_state = optimizer.init(theta)
    opt_history = []

    for it in range(18):
        (loss_val, (vr_val, tm_val, phys_val)), grads = val_and_grad(theta)
        grad_norm = float(jnp.linalg.norm(grads))
        p_np = [float(v) for v in phys_val]
        opt_history.append(
            {
                "iter": it,
                "loss": float(loss_val),
                "variance_ratio": float(vr_val),
                "homogenization_pct": (1.0 - float(vr_val)) * 100.0,
                "T_peak_K": T_LIQUIDUS_K + float(tm_val) * DT_SUPERHEAT_K,
                "grad_norm": grad_norm,
                "params": {
                    "I_base_A": p_np[0],
                    "dI_m1_A": p_np[1],
                    "f1_Hz": p_np[2],
                    "dI_m2_A": p_np[3],
                    "f2_Hz": p_np[4],
                    "chirp_rad": p_np[5],
                },
            }
        )
        print(
            f"  [opt {it:02d}] loss={float(loss_val):.4f}, var_ratio={float(vr_val):.4f}, "
            f"T_max={T_LIQUIDUS_K + float(tm_val)*DT_SUPERHEAT_K:6.0f} K, |grad|={grad_norm:.3e} | "
            f"I_base={p_np[0]:5.1f} A, dI1={p_np[1]:4.1f} A @ {p_np[2]:4.2f} Hz, dI2={p_np[3]:4.1f} A @ {p_np[4]:4.2f} Hz, chirp={p_np[5]:+.2f}"
        )
        updates, opt_state = optimizer.update(grads, opt_state, theta)
        theta = optax.apply_updates(theta, updates)

    best_entry = min(opt_history, key=lambda d: d["loss"])
    bp = best_entry["params"]
    best_p_vec = jnp.array([bp["I_base_A"], bp["dI_m1_A"], bp["f1_Hz"], bp["dI_m2_A"], bp["f2_Hz"], bp["chirp_rad"]])

    # 4. Long-horizon evaluation & 32-frame trajectory capture for Movie 7 (comparing 1-arc static, 4-arc Fig.5i, and Optimized Dual-Mode):
    print("\n4. Capturing time-resolved 3D pool frames for Movie 7 (96 steps, saved every 3 steps)...")
    fin_opt, _, hist_opt, vr_opt_long, tm_opt_long = simulate_pool_protocol(
        best_p_vec, mesh, n_steps=STEPS_LONG, r_coalesce_base=r_coal
    )
    u_opt_mag = jnp.sqrt(
        fin_opt.velocity[0].data[:CELLS[0], :, :] ** 2
        + fin_opt.velocity[1].data[:, :CELLS[1], :] ** 2
        + fin_opt.velocity[2].data[:, :, :CELLS[2]] ** 2
    )
    regime_results["4arc_optimized_dual_waveform"] = {
        "variance_ratio": float(vr_opt_long),
        "homogenization_pct": (1.0 - float(vr_opt_long)) * 100.0,
        "T_peak_K": T_LIQUIDUS_K + float(tm_opt_long) * DT_SUPERHEAT_K,
        "superheat_K": float(tm_opt_long) * DT_SUPERHEAT_K,
        "u_peak_mm_s": float(jnp.max(u_opt_mag)) * U0_MS * 1e3,
        "u_rms_mm_s": float(jnp.sqrt(jnp.mean(u_opt_mag**2))) * U0_MS * 1e3,
        "max_charge_residual": float(jnp.max(hist_opt.charge_residual)),
        "max_mass_residual": float(jnp.max(hist_opt.mass_residual)),
        "optimized_params": bp,
    }
    saved_npz["4arc_optimized_dual_waveform_T"] = np.asarray(fin_opt.temperature.data) * DT_SUPERHEAT_K + T_LIQUIDUS_K
    saved_npz["4arc_optimized_dual_waveform_C"] = np.asarray(fin_opt.scalar.data)
    saved_npz["4arc_optimized_dual_waveform_ux"] = np.asarray(fin_opt.velocity[0].data) * U0_MS
    saved_npz["4arc_optimized_dual_waveform_uy"] = np.asarray(fin_opt.velocity[1].data) * U0_MS
    saved_npz["4arc_optimized_dual_waveform_uz"] = np.asarray(fin_opt.velocity[2].data) * U0_MS
    print(
        f"  4arc_optimized_dual_waveform: sigma_c^2/sigma_0^2={float(vr_opt_long):.4f} "
        f"({(1.0 - float(vr_opt_long))*100:5.1f}% mixed), T_max={T_LIQUIDUS_K + float(tm_opt_long)*DT_SUPERHEAT_K:6.0f} K"
    )

    # Save 25 movie snapshots in one continuous 96-step pass per protocol for Movie 7:
    for tag, pv, md in [
        ("static4", p_static_460, "4arc"),
        ("fig5i", p_fig5i_rot, "4arc"),
        ("opt", best_p_vec, "4arc"),
    ]:
        _, _, _, (c_snaps, t_snaps, u_snaps, var_trace) = simulate_pool_protocol(
            pv, mesh, mode=md, n_steps=STEPS_LONG, r_coalesce_base=r_coal, snapshot_stride=4
        )
        saved_npz[f"movie_{tag}_C"] = c_snaps
        saved_npz[f"movie_{tag}_T"] = t_snaps
        saved_npz[f"movie_{tag}_utop"] = u_snaps
        saved_npz[f"movie_{tag}_var"] = var_trace

    t_wave = jnp.linspace(0.0, 2.5 / TAU0_S, 400)
    saved_npz["waveform_t_s"] = np.asarray(t_wave * TAU0_S)
    saved_npz["waveform_fig5i_A"] = np.asarray(jax.vmap(lambda tt: electrode_waveforms(tt, p_fig5i_rot))(t_wave))
    saved_npz["waveform_opt_A"] = np.asarray(jax.vmap(lambda tt: electrode_waveforms(tt, best_p_vec))(t_wave))

    np.savez_compressed(
        out_dir / "hartmax_stirring_optimization.npz",
        **{k: np.asarray(v, dtype=np.float32) for k, v in saved_npz.items()},
    )
    summary = {
        "pool_scaling": {
            "diameter_mm": 20.0,
            "depth_mm": 5.0,
            "U0_m_s": U0_MS,
            "tau0_s": TAU0_S,
            "T_liquidus_K": T_LIQUIDUS_K,
            "dT_scale_K": DT_SUPERHEAT_K,
            "r_coalesce_over_R": r_coal,
        },
        "regimes_96steps": regime_results,
        "frequency_symmetry_sweep": freq_sweep,
        "optimization_history": opt_history,
        "best_optimized_protocol": best_entry,
        "elapsed_s": time.perf_counter() - t0,
    }
    (out_dir / "hartmax_stirring_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved hartmax_stirring_optimization.npz and summary JSON in {summary['elapsed_s']:.1f} s.")


if __name__ == "__main__":
    main()
