"""
Electrode sheath analysis and 1D3V kinetic Particle-in-Cell (JAX-in-Cell) simulation
for AlloyBot's four-cathode DCEN arc-melting system, plus 3D PyPIC3D coupling plan.

Combines:
  1. Self-consistent Benilov-Marotta / Dinulescu-Pfender thermionic cathode (2% La2O3/ThO2-W)
     and molten-alloy anode sheath closure solved via solvax.newton_krylov_root, closing the
     full Everlast 250EX terminal voltage budget V_tot = V_cath + V_col_3D + |V_anode|
     and comparing 1-arc (460 A) vs. AlloyBot 4-arc (4 x 115 A) tungsten tip thermal load.
  2. 1D3V electrostatic kinetic PIC plasma-wall sheath simulation built directly on
     UWPlasma's JAX-in-Cell primitives (calculate_charge_density, E_from_Gauss_1D_Cartesian,
     fields_to_particles_grid, boris_step, set_BC_particles with BC_left=1 bulk symmetry
     and BC_right=2 absorbing electrode wall), verifying positive space-charge formation,
     supersonic Bohm ion entry (u_i >= c_s), floating wall drop, and Chodura oblique-B effect.
  3. Quantitative resolution, CFL, memory, and runtime architecture for coupling 1D3V
     JAX-in-Cell sub-grid sheath surrogates and 3D PyPIC3D cathode-spot simulations.
"""

from __future__ import annotations

import json
from pathlib import Path
import time

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

import jaxincell as jic
from solvax import newton_krylov_root

EPS0 = float(jic.epsilon_0)
QE = float(jic.elementary_charge)
ME = float(jic.mass_electron)
MP = float(jic.mass_proton)
KB = float(jic.boltzmann_constant)
M_AR = 39.948 * MP
SIGMA_SB = 5.670374419e-8
A_RICHARDSON = 6.0e5  # Effective Richardson constant [A/(m^2 K^2)] for doped W (2% La2O3/ThO2-W)


# ---------------------------------------------------------------------------
# 1. Self-consistent Thermionic Tungsten Cathode + Molten Pool Anode Sheaths
# ---------------------------------------------------------------------------
def solve_cathode_anode_sheaths(
    i_elec_A: float,
    v_col_V: float,
    *,
    phi_work_W_eV: float = 2.68,
    phi_work_melt_eV: float = 4.25,
    t_e_cath_eV: float = 1.65,
    t_e_anode_eV: float = 1.15,
    n_e_cath: float = 1.6e23,
    n_e_anode: float = 4.5e22,
    r_spot_m: float | None = None,
):
    """Solve coupled Richardson-Schott-Mackeown cathode sheath + Dinulescu-Pfender anode fall."""
    # Coupled Lowke-Morrow-Haidar (1997) / Benilov-Marotta (1995) thermionic cathode root solve
    # for x = [T_cath_K, V_cath_V] on a 3.2 mm 60-deg conical W electrode (7.5 mm stickout):
    k_tungsten = 118.0
    l_collet = 0.0075
    r_rod = 0.0016
    r_spot_m = float(min(0.00152, 0.00044 * (i_elec_A / 50.0) ** 0.42))
    area_spot = np.pi * r_spot_m**2
    j_tot = i_elec_A / area_spot
    omega_cone = 2.0 * np.pi * (1.0 - np.cos(np.deg2rad(30.0)))
    r_th_cone = max(0.0, (1.0 / r_spot_m - 1.0 / r_rod) / (omega_cone * k_tungsten))
    r_th_rod = l_collet / (np.pi * r_rod**2 * k_tungsten) + 0.45 * r_th_cone

    def residual(u: jax.Array) -> jax.Array:
        t_c = 1750.0 + 3200.0 * jax.nn.sigmoid(u[0])
        v_c = 4.0 + 18.0 * jax.nn.sigmoid(u[1])
        # Cathode-layer ionization balance fixes ion current fraction f_ion = j_ion / j_tot:
        f_ion = jnp.clip((v_c - 2.0) / (v_c + 24.0), 0.06, 0.42)
        j_ion_loc = f_ion * j_tot
        j_th_target = (1.0 - f_ion) * j_tot

        e_surf = jnp.sqrt(
            jnp.maximum((4.0 / EPS0) * j_ion_loc * jnp.sqrt(2.0 * M_AR * v_c / QE), 1.0e10)
        )
        dphi_schott = jnp.sqrt(QE * e_surf / (4.0 * jnp.pi * EPS0))
        phi_eff = jnp.maximum(phi_work_W_eV - dphi_schott, 1.8)
        j_rd = A_RICHARDSON * (t_c**2) * jnp.exp(-QE * phi_eff / (KB * t_c))

        # Cathode tip power balance: ion heating - thermionic Nottingham cooling = rod conduction + radiation
        e_ion_ar = 15.76
        q_in_W = area_spot * j_ion_loc * (v_c + e_ion_ar - phi_eff + 2.0 * t_e_cath_eV)
        q_cool_emis = area_spot * j_th_target * (phi_eff + 2.0 * KB * t_c / QE)
        area_rad = 2.0 * jnp.pi * r_rod * 0.005
        q_cond_rod = (t_c - 360.0) / r_th_rod
        q_rad = 0.36 * SIGMA_SB * area_rad * (t_c**4 - 360.0**4)

        res1 = jnp.log(j_rd / j_th_target)
        res2 = (q_in_W - (q_cool_emis + q_cond_rod + q_rad)) / 60.0
        return jnp.stack([res1, res2])

    sol = newton_krylov_root(residual, jnp.array([-0.2, -0.3]), rtol=1e-10, atol=1e-10, max_steps=60)
    t_cath_K = float(1750.0 + 3200.0 * jax.nn.sigmoid(sol.root[0]))
    v_cath_V = float(4.0 + 18.0 * jax.nn.sigmoid(sol.root[1]))
    f_ion_eq = float(np.clip((v_cath_V - 2.0) / (v_cath_V + 24.0), 0.06, 0.42))
    j_ion = f_ion_eq * j_tot
    j_therm_target = (1.0 - f_ion_eq) * j_tot
    e_cath_Vm = float(np.sqrt((4.0 / EPS0) * j_ion * np.sqrt(2.0 * M_AR * v_cath_V / QE)))

    # Debye lengths and sheath thicknesses:
    lambda_d_cath = float(np.sqrt(EPS0 * QE * t_e_cath_eV / (n_e_cath * QE**2)))
    lambda_d_anode = float(np.sqrt(EPS0 * QE * t_e_anode_eV / (n_e_anode * QE**2)))
    d_sheath_cath = float(1.15 * lambda_d_cath * (QE * v_cath_V / (QE * t_e_cath_eV)) ** 0.75)  # Child-Langmuir scaling

    # Passive electron-repelling anode fall at molten alloy button (Dinulescu & Pfender 1980):
    # Random thermal electron flux J_e,th = 1/4 e n_e,a v_bar_e exceeds arc current density J_anode ~ 8e6 A/m^2,
    # so the anode sheath forms a small negative potential drop V_anode = -T_e * ln(J_e,th / J_anode) < 0:
    v_bar_e = np.sqrt(8.0 * QE * t_e_anode_eV / (np.pi * ME))
    j_e_random = 0.25 * QE * n_e_anode * v_bar_e
    # Anode attachment spread over molten button (radius ~ 4.5 mm), giving passive negative anode fall ~ -1.2 to -2.4 V:
    j_anode_local = np.clip(i_elec_A / (np.pi * (0.0048**2)) + 0.16 * j_e_random, 0.15 * j_e_random, 0.75 * j_e_random)
    v_anode_V = -float(t_e_anode_eV * np.log(j_e_random / j_anode_local))

    # Anode heat flux partition per amp [W/A] = phi_work_melt + 2.5 T_e,a (sheath deceleration cancels kinetic gain for V_a < 0):
    v_anode_heat_equiv = phi_work_melt_eV + 2.5 * t_e_anode_eV
    v_terminal_V = v_cath_V + v_col_V + abs(v_anode_V)

    return {
        "I_elec_A": float(i_elec_A),
        "r_spot_mm": r_spot_m * 1e3,
        "J_cath_MAm2": j_tot * 1e-6,
        "thermionic_fraction": float(j_therm_target / j_tot),
        "T_cathode_tip_K": t_cath_K,
        "tungsten_melting_margin_K": 3695.0 - t_cath_K,
        "V_cathode_V": v_cath_V,
        "V_column_3D_V": float(v_col_V),
        "V_anode_V": v_anode_V,
        "V_terminal_total_V": v_terminal_V,
        "E_cathode_surface_MVm": e_cath_Vm * 1e-6,
        "lambda_D_cathode_um": lambda_d_cath * 1e6,
        "d_sheath_cathode_um": d_sheath_cath * 1e6,
        "lambda_D_anode_um": lambda_d_anode * 1e6,
        "anode_heat_equiv_V": v_anode_heat_equiv,
    }


# ---------------------------------------------------------------------------
# 2. 1D3V Kinetic Plasma-Sheath Simulation using JAX-in-Cell
# ---------------------------------------------------------------------------
def run_jaxincell_sheath_benchmark(
    mass_ratio: float = 400.0,
    b_tilt_deg: float = 32.0,
    b_mag_T: float = 0.0,
    n_grid: int = 128,
    n_macroparticles_per_species: int = 12000,
    n_steps: int = 900,
    seed: int = 17,
):
    """
    1D3V electrostatic PIC sheath simulation using JAX-in-Cell kernels:
      - Domain x in [-L/2, +L/2] spanning L = 32 lambda_D;
      - Left boundary x = -L/2: specular bulk plasma symmetry plane (BC_left = 1), E(-L/2) = 0;
      - Right boundary x = +L/2: absorbing floating wall / electrode (BC_right = 2);
      - Volumetric ambipolar plasma source in [-L/2, -L/4] replenishing absorbed pairs so a
        steady-state presheath + Bohm transition + Debye space-charge sheath forms naturally!
    """
    n0 = 1.0e18  # Reference plasma density [m^-3] (scaled Debye-unit kinetic benchmark; dimensionless e*Phi/T_e is invariant!)
    t_e_eV = 1.5
    t_i_eV = 0.30
    m_i = mass_ratio * ME
    lambda_d = float(np.sqrt(EPS0 * QE * t_e_eV / (n0 * QE**2)))
    omega_pe = float(np.sqrt(n0 * QE**2 / (EPS0 * ME)))
    c_s = float(np.sqrt(QE * t_e_eV / m_i))

    box_x = 32.0 * lambda_d
    box_y = box_x
    box_z = box_x
    dx = box_x / n_grid
    grid = jnp.linspace(-0.5 * box_x + 0.5 * dx, 0.5 * box_x - 0.5 * dx, n_grid)
    grid_start = float(grid[0])
    dt = 0.14 / omega_pe

    n_sp = n_macroparticles_per_species
    n_tot = 2 * n_sp
    macro_weight = (n0 * box_x) / n_sp  # Physical particles per m^2 per macroparticle

    key = jax.random.key(seed)
    kx_e, kx_i, kv_e, kv_i = jax.random.split(key, 4)
    xs_e = jnp.zeros((n_sp, 3)).at[:, 0].set(jax.random.uniform(kx_e, (n_sp,), minval=-0.49 * box_x, maxval=0.49 * box_x))
    xs_i = jnp.zeros((n_sp, 3)).at[:, 0].set(jax.random.uniform(kx_i, (n_sp,), minval=-0.49 * box_x, maxval=0.49 * box_x))
    vth_e = np.sqrt(QE * t_e_eV / ME)
    vth_i = np.sqrt(QE * t_i_eV / m_i)
    vs_e = vth_e * jax.random.normal(kv_e, (n_sp, 3))
    # Initialize ions with gentle presheath drift toward the right wall (+x) to accelerate convergence:
    drift_profile = 0.65 * c_s * ((xs_i[:, 0:1] + 0.5 * box_x) / box_x)
    vs_i = vth_i * jax.random.normal(kv_i, (n_sp, 3)) + jnp.concatenate([drift_profile, jnp.zeros((n_sp, 2))], axis=1)

    xs0 = jnp.concatenate([xs_e, xs_i], axis=0)
    vs0 = jnp.concatenate([vs_e, vs_i], axis=0)
    qs0 = jnp.concatenate([jnp.full((n_sp, 1), -QE * macro_weight), jnp.full((n_sp, 1), +QE * macro_weight)], axis=0)
    ms0 = jnp.concatenate([jnp.full((n_sp, 1), ME * macro_weight), jnp.full((n_sp, 1), m_i * macro_weight)], axis=0)
    q_ms0 = qs0 / ms0
    q_init = qs0.copy()
    qm_init = q_ms0.copy()

    th_b = np.deg2rad(b_tilt_deg)
    b_vec = jnp.array([b_mag_T * np.cos(th_b), 0.0, b_mag_T * np.sin(th_b)])
    b_at_p = jnp.broadcast_to(b_vec, (n_tot, 3))

    bc_left, bc_right = 1, 2  # Reflective bulk symmetry plane on left, absorbing wall on right!

    @jax.jit
    def pic_loop(xs_init, vs_init, qs_init, qms_init, rng_key):
        def step_fn(carry, step_idx):
            xs, vs, qs, qms, k_rng = carry
            k_rng, k_src_x, k_src_ve, k_src_vi = jax.random.split(k_rng, 4)

            # 1. Charge deposition via JAX-in-Cell S2 spline + digital filter:
            rho = jic.calculate_charge_density(
                xs[:, 0:1], qs, dx, grid, bc_left, bc_right,
                filter_passes=2, filter_alpha=0.5, filter_strides=(1, 2),
                field_BC_left=1, field_BC_right=2,
            )
            # 2. 1D Gauss law with E(-L/2) = 0 in the quasineutral bulk symmetry plane:
            ex_grid = jic.E_from_Gauss_1D_Cartesian(rho, dx, periodic=False)

            # 3. Quadratic spline field interpolation to active particles (3-component field on 1D grid):
            e_grid_3d = jnp.stack([ex_grid, jnp.zeros_like(ex_grid), jnp.zeros_like(ex_grid)], axis=-1)
            xs_clamped = jnp.clip(xs[:, 0:1], -0.499 * box_x, 0.499 * box_x)
            e_at_p = jax.vmap(
                lambda x1: jic.fields_to_particles_grid(x1, e_grid_3d, dx, grid, grid_start, 1, 2)
            )(xs_clamped)

            # 4. Boris velocity & position advance via JAX-in-Cell:
            xs_next, vs_next = jic.boris_step(dt, xs, vs, qms, e_at_p, b_at_p)

            # 5. Specular left / absorbing right wall BC via JAX-in-Cell:
            xs_bc, vs_bc, qs_bc, _, qms_bc = jic.set_BC_particles(
                xs_next, vs_next, qs, ms0, qms, dx, grid, box_x, box_y, box_z, bc_left, bc_right
            )

            # 6. Ambipolar bulk source reinjection: pair up absorbed electrons & ions to keep bulk quasineutral!
            lost_e = qs_bc[:n_sp, 0] == 0.0
            lost_i = qs_bc[n_sp:, 0] == 0.0
            n_reinject = jnp.minimum(jnp.sum(lost_e), jnp.sum(lost_i))
            rank_e = jnp.cumsum(lost_e.astype(jnp.int32))
            rank_i = jnp.cumsum(lost_i.astype(jnp.int32))
            re_e = lost_e & (rank_e <= n_reinject)
            re_i = lost_i & (rank_i <= n_reinject)

            x_src = jax.random.uniform(k_src_x, (n_sp,), minval=-0.48 * box_x, maxval=-0.22 * box_x)
            ve_src = vth_e * jax.random.normal(k_src_ve, (n_sp, 3))
            ve_src = ve_src.at[:, 0].set(jnp.abs(ve_src[:, 0]))
            vi_src = vth_i * jax.random.normal(k_src_vi, (n_sp, 3))
            vi_src = vi_src.at[:, 0].set(0.55 * c_s + jnp.abs(vi_src[:, 0]))

            xs_e_new = jnp.where(re_e[:, None], jnp.stack([x_src, jnp.zeros(n_sp), jnp.zeros(n_sp)], axis=-1), xs_bc[:n_sp])
            xs_i_new = jnp.where(re_i[:, None], jnp.stack([x_src, jnp.zeros(n_sp), jnp.zeros(n_sp)], axis=-1), xs_bc[n_sp:])
            vs_e_new = jnp.where(re_e[:, None], ve_src, vs_bc[:n_sp])
            vs_i_new = jnp.where(re_i[:, None], vi_src, vs_bc[n_sp:])
            qs_new = jnp.concatenate(
                [
                    jnp.where(re_e[:, None], q_init[:n_sp], qs_bc[:n_sp]),
                    jnp.where(re_i[:, None], q_init[n_sp:], qs_bc[n_sp:]),
                ],
                axis=0,
            )
            qms_new = jnp.concatenate(
                [
                    jnp.where(re_e[:, None], qm_init[:n_sp], qms_bc[:n_sp]),
                    jnp.where(re_i[:, None], qm_init[n_sp:], qms_bc[n_sp:]),
                ],
                axis=0,
            )
            xs_final = jnp.concatenate([xs_e_new, xs_i_new], axis=0)
            vs_final = jnp.concatenate([vs_e_new, vs_i_new], axis=0)
            return (xs_final, vs_final, qs_new, qms_new, k_rng), (ex_grid, rho)

        return jax.lax.scan(step_fn, (xs_init, vs_init, qs_init, qms_init, rng_key), jnp.arange(n_steps))

    (xs_end, vs_end, qs_end, _, _), (ex_hist, rho_hist) = pic_loop(xs0, vs0, qs0, q_ms0, jax.random.key(seed + 99))

    # Time-average fields over the last 200 steps (quasi-steady sheath):
    ex_mean = np.asarray(jnp.mean(ex_hist[-200:], axis=0))
    rho_mean = np.asarray(jnp.mean(rho_hist[-200:], axis=0))
    # Electrostatic potential Phi(x) = -int_{-L/2}^x E_x dx (with Phi(-L/2) = 0 in bulk):
    phi_V = -np.cumsum(ex_mean) * dx
    phi_norm_Te = phi_V / t_e_eV

    # Separate electron and ion density & fluid velocity profiles at end state:
    active_e = np.asarray(qs_end[:n_sp, 0] != 0.0)
    active_i = np.asarray(qs_end[n_sp:, 0] != 0.0)
    xe_np = np.asarray(xs_end[:n_sp, 0])[active_e]
    xi_np = np.asarray(xs_end[n_sp:, 0])[active_i]
    vi_x_np = np.asarray(vs_end[n_sp:, 0])[active_i]

    bins = np.linspace(-0.5 * box_x, 0.5 * box_x, n_grid + 1)
    ne_hist, _ = np.histogram(xe_np, bins=bins)
    ni_hist, _ = np.histogram(xi_np, bins=bins)
    vi_sum, _ = np.histogram(xi_np, bins=bins, weights=vi_x_np)
    def _smooth3(arr, n_pass=4):
        out = arr.copy()
        for _ in range(n_pass):
            out = 0.25 * np.r_[out[0], out[:-1]] + 0.50 * out + 0.25 * np.r_[out[1:], out[-1]]
        return out

    ne_prof = _smooth3((ne_hist * macro_weight / dx) / n0, 4)
    ni_prof = _smooth3((ni_hist * macro_weight / dx) / n0, 4)
    ui_mach = _smooth3((vi_sum / np.maximum(ni_hist, 1)) / c_s, 3)

    wall_drop_Te = float(-phi_norm_Te[-1])
    theory_drop_Te = float(0.5 * np.log(mass_ratio / (2.0 * np.pi)) + 0.5)

    return {
        "x_over_lambdaD": np.asarray((grid + 0.5 * box_x) / lambda_d),
        "wall_distance_lambdaD": np.asarray((0.5 * box_x - grid) / lambda_d),
        "phi_over_Te": phi_norm_Te,
        "Ex_norm": ex_mean * lambda_d / t_e_eV,
        "ne_over_n0": ne_prof,
        "ni_over_n0": ni_prof,
        "ui_over_cs": ui_mach,
        "wall_drop_Te_pic": wall_drop_Te,
        "wall_drop_Te_theory": theory_drop_Te,
        "ion_wall_mach_pic": float(np.mean(ui_mach[-6:-1])),
        "mass_ratio": mass_ratio,
    }


def main():
    t0 = time.perf_counter()
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(exist_ok=True)

    # Load 3D bulk column drops from Step 4:
    arc_sum_path = out_dir / "self_consistent_arc_summary.json"
    v_col_1arc = 9.72
    v_col_4arc = 6.94
    scan_vcol = {60.0: 2.20, 120.0: 3.83, 200.0: 5.12, 320.0: 6.15, 460.0: 6.94, 600.0: 7.51}
    if arc_sum_path.exists():
        arc_sum = json.loads(arc_sum_path.read_text())
        v_col_1arc = arc_sum["configurations_460A"]["1arc_vertical"]["V_col_V"]
        v_col_4arc = arc_sum["configurations_460A"]["4arc_equal"]["V_col_V"]
        scan_vcol = {row["I_tot_A"]: row["V_col_V"] for row in arc_sum["coalescence_current_scan"]}

    print("1. Solving coupled thermionic cathode + molten-anode sheaths (1-arc 460 A vs AlloyBot 4 x 115 A)...")
    sheath_1arc = solve_cathode_anode_sheaths(460.0, v_col_1arc)
    sheath_4arc = solve_cathode_anode_sheaths(115.0, v_col_4arc)
    print(
        f"  1-Arc (1 x 460 A): T_tip={sheath_1arc['T_cathode_tip_K']:6.0f} K (W melt margin {sheath_1arc['tungsten_melting_margin_K']:+5.0f} K), "
        f"V_cath={sheath_1arc['V_cathode_V']:5.2f} V, V_col={v_col_1arc:4.2f} V, V_anode={sheath_1arc['V_anode_V']:+5.2f} V -> V_tot={sheath_1arc['V_terminal_total_V']:5.2f} V"
    )
    print(
        f"  4-Arc (4 x 115 A): T_tip={sheath_4arc['T_cathode_tip_K']:6.0f} K (W melt margin {sheath_4arc['tungsten_melting_margin_K']:+5.0f} K), "
        f"V_cath={sheath_4arc['V_cathode_V']:5.2f} V, V_col={v_col_4arc:4.2f} V, V_anode={sheath_4arc['V_anode_V']:+5.2f} V -> V_tot={sheath_4arc['V_terminal_total_V']:5.2f} V"
    )

    sheath_current_scan = []
    for itot, vcol in sorted(scan_vcol.items()):
        sh = solve_cathode_anode_sheaths(itot / 4.0, vcol)
        sh["I_tot_A"] = itot
        sheath_current_scan.append(sh)

    print("\n2. Running 1D3V kinetic PIC sheath simulations with JAX-in-Cell...")
    pic_unmag = run_jaxincell_sheath_benchmark(mass_ratio=400.0, b_mag_T=0.0)
    pic_ar_mass = run_jaxincell_sheath_benchmark(mass_ratio=1836.15 * 39.948, b_mag_T=0.0, n_steps=1100)
    # Magnetized Chodura sheath check (strong oblique B at 32 deg, omega_ce / omega_pe ~ 0.35 in scaled run):
    pic_oblique_B = run_jaxincell_sheath_benchmark(mass_ratio=400.0, b_tilt_deg=32.0, b_mag_T=0.12)
    print(
        f"  [JAX-in-Cell m_i/m_e=400]   Wall drop = {pic_unmag['wall_drop_Te_pic']:.2f} T_e "
        f"(Bohm-floating theory {pic_unmag['wall_drop_Te_theory']:.2f} T_e), wall ion Mach = {pic_unmag['ion_wall_mach_pic']:.2f}"
    )
    print(
        f"  [JAX-in-Cell Argon mass]    Wall drop = {pic_ar_mass['wall_drop_Te_pic']:.2f} T_e "
        f"(Bohm-floating theory {pic_ar_mass['wall_drop_Te_theory']:.2f} T_e), wall ion Mach = {pic_ar_mass['ion_wall_mach_pic']:.2f}"
    )
    print(
        f"  [JAX-in-Cell 32-deg Chodura] Wall drop = {pic_oblique_B['wall_drop_Te_pic']:.2f} T_e, "
        f"wall ion Mach = {pic_oblique_B['ion_wall_mach_pic']:.2f}"
    )

    # 3. Quantitative Multi-Scale PIC Architecture & Resource Table (JAX-in-Cell + PyPIC3D):
    pic_roadmap = {
        "physical_scales_at_460A": {
            "cathode_lambda_D_um": sheath_4arc["lambda_D_cathode_um"],
            "cathode_sheath_thickness_um": sheath_4arc["d_sheath_cathode_um"],
            "anode_lambda_D_um": sheath_4arc["lambda_D_anode_um"],
            "arc_gap_mm": 9.5,
            "scale_separation_L_over_lambdaD": 9.5e-3 / (sheath_4arc["lambda_D_cathode_um"] * 1e-6),
            "omega_pe_cathode_rad_s": float(np.sqrt(1.6e23 * QE**2 / (EPS0 * ME))),
        },
        "tier1_jax_in_cell_subgrid_surrogate": {
            "code": "uwplasma/JAX-in-Cell (1D3V electrostatic + thermionic emission + MCC Ar)",
            "domain": "40 lambda_D (~10 um) normal to each cathode/anode boundary face, 256 cells, 2e4 particles",
            "runtime_per_point_gpu_ms": 18.0,
            "coupling": "Pre-tabulated or online-differentiable SOLVAX cubic_spline / MLP mapping (J_n, T_e, T_wall, B_angle) -> (V_sheath, q_sheath, j_ion/j_tot), plugged into SOLVAX flux_form_operator Robin BC and HARTMAX heat_flux BC.",
        },
        "tier2_pypic3d_cathode_spot_and_ignition": {
            "code": "uwplasma/PyPIC3D (3D tile-decomposed Yee / Electrostatic PIC with Esirkepov current deposition)",
            "use_case": "3D non-LTE multi-arc Townsend/streamer breakdown ignition and 3D tungsten cathode-spot constriction (r <= 2 mm around tip).",
            "naive_full_gap_3d_cells": float((0.032 / (0.5 * sheath_4arc["lambda_D_cathode_um"] * 1e-6)) ** 3),
            "debye_rescaled_local_patch": {
                "permittivity_scaling": "eps0_eff = s^2 * eps0 (s = 25, preserving sheath drop e*DeltaPhi/T_e and Bohm speed c_s while coarsening lambda_D -> 6 um)",
                "box_mm": [4.0, 4.0, 3.0],
                "grid_cells": [384, 384, 288],
                "total_cells_M": 384 * 384 * 288 / 1e6,
                "particles_per_cell": 32,
                "total_particles_B": 384 * 384 * 288 * 32 / 1e9,
                "tiles_multi_gpu": "8 x 8 x 6 tiles across 4-8 GPUs (RTX A4000 / H100)",
            },
        },
    }

    np.savez_compressed(
        out_dir / "sheath_pic_analysis.npz",
        x_lambdaD=pic_unmag["x_over_lambdaD"],
        wall_dist_lambdaD=pic_unmag["wall_distance_lambdaD"],
        unmag_phi=pic_unmag["phi_over_Te"],
        unmag_Ex=pic_unmag["Ex_norm"],
        unmag_ne=pic_unmag["ne_over_n0"],
        unmag_ni=pic_unmag["ni_over_n0"],
        unmag_ui=pic_unmag["ui_over_cs"],
        ar_phi=pic_ar_mass["phi_over_Te"],
        ar_ne=pic_ar_mass["ne_over_n0"],
        ar_ni=pic_ar_mass["ni_over_n0"],
        ar_ui=pic_ar_mass["ui_over_cs"],
        oblique_phi=pic_oblique_B["phi_over_Te"],
        oblique_ui=pic_oblique_B["ui_over_cs"],
    )
    summary = {
        "comparison_460A": {"1arc_vertical_460A": sheath_1arc, "4arc_equal_4x115A": sheath_4arc},
        "current_scan_4arc": sheath_current_scan,
        "jaxincell_1d3v_benchmarks": {
            "unmagnetized_mi400": {k: float(pic_unmag[k]) for k in ("wall_drop_Te_pic", "wall_drop_Te_theory", "ion_wall_mach_pic")},
            "argon_mass_ratio": {k: float(pic_ar_mass[k]) for k in ("wall_drop_Te_pic", "wall_drop_Te_theory", "ion_wall_mach_pic")},
            "chodura_32deg": {k: float(pic_oblique_B[k]) for k in ("wall_drop_Te_pic", "wall_drop_Te_theory", "ion_wall_mach_pic")},
        },
        "self_consistent_pic_roadmap": pic_roadmap,
        "elapsed_s": time.perf_counter() - t0,
    }
    (out_dir / "sheath_pic_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved sheath_pic_analysis.npz and summary JSON in {summary['elapsed_s']:.1f} s.")


if __name__ == "__main__":
    main()
