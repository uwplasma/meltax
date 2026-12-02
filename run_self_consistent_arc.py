"""
JAX-native 3D self-consistent arc current continuity, Elenbaas-Heller conductivity,
and mutual J x B pinch coalescence for AlloyBot (Selvaraj & Kube, 2026).

Solves on a 3D Cartesian grid above the molten alloy pool / grounded copper hearth (z = 0):
  1. Variable-conductivity current continuity:  -div(sigma(T) grad(Phi)) = S_I(x)
     via solvax.flux_form_operator (PCG preconditioned by solvax.fast_diagonal, implicit AD),
     with grounded anode Phi(x, y, z=0) = 0 and insulating lateral/top Argon boundaries.
  2. Distributed 3D plasma self-magnetic field ("arc bootstrap/pinch field"):
     -laplacian(A_plasma) = mu_0 * J  via solvax.fast_diagonal,  B = curl(A_plasma) + B_ext,
     yielding the 3D Lorentz force density  f_L = J x B.
  3. Nonlinear Elenbaas-Heller thermal-conductance equilibrium + column pinch deflection:
     Murphy & Arundell (1994) / Devoto (1973) Argon + metal-vapor conductivity sigma(T) and
     Cram (1985) / Menart & Malik (2002) radiative loss Q_rad(T) interpolated via solvax.cubic_spline,
     accelerated to steady state with solvax.anderson_mixing.
"""

from __future__ import annotations

from functools import partial
import json
from pathlib import Path
import time

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from solvax import (
    aitken_fixed_point,
    cubic_spline,
    cubic_spline_evaluate,
    fast_diagonal,
    flux_form_operator,
)
from fields_alloybot import _segment_B

MU0 = 4.0e-7 * np.pi
KB = 1.380649e-23
QE = 1.602176634e-19
M_AR = 39.948 * 1.6605390666e-27

# ---------------------------------------------------------------------------
# 1. Literature Argon + metal-vapor transport splines (SOLVAX cubic_spline)
# ---------------------------------------------------------------------------
# Temperature knots [K] from warm Ar gas (1000 K) to peak TIG arc core (24000 K).
_T_KNOTS = jnp.array(
    [1000.0, 2500.0, 4000.0, 5500.0, 7000.0, 8500.0, 10000.0, 12000.0, 14000.0, 16500.0, 19500.0, 24000.0]
)
# Electrical conductivity sigma(T) [S/m] at ~0.7-1.0 bar Ar + 0.5% Ti/Al vapor
# (Devoto 1973 Phys. Fluids 16, 616; Murphy & Arundell 1994 Plasma Chem. Plasma Process. 14, 451;
#  Murphy 2010 J. Phys. D 43, 434001 for low-T metal-vapor Saha ionization shoulder).
_LOG_SIGMA_AR_MV = jnp.log(
    jnp.array([0.08, 0.85, 14.0, 135.0, 540.0, 1550.0, 3150.0, 5350.0, 7450.0, 9450.0, 11200.0, 12900.0])
)
_LOG_SIGMA_PURE_AR = jnp.log(
    jnp.array([0.05, 0.12, 0.90, 12.0, 145.0, 1080.0, 2850.0, 5250.0, 7400.0, 9420.0, 11180.0, 12890.0])
)
# Optically thin net radiative emission Q_rad(T) [W/m^3] at 0.7 bar Ar (Menart & Malik 2002; Cram 1985).
_LOG_QRAD = jnp.log(
    jnp.array([1.0e2, 5.0e3, 8.0e4, 1.2e6, 1.8e7, 1.4e8, 6.2e8, 2.3e9, 5.8e9, 1.25e10, 2.3e10, 4.0e10])
)

_SPLINE_SIGMA_MV = cubic_spline(_T_KNOTS, _LOG_SIGMA_MV := _LOG_SIGMA_AR_MV, bc="not-a-knot")
_SPLINE_SIGMA_AR = cubic_spline(_T_KNOTS, _LOG_SIGMA_PURE_AR, bc="not-a-knot")
_SPLINE_QRAD = cubic_spline(_T_KNOTS, _LOG_QRAD, bc="not-a-knot")


def sigma_of_T(T: jax.Array, metal_vapor: bool = True) -> jax.Array:
    """Electrical conductivity sigma(T) [S/m] interpolated with solvax.cubic_spline (8 S/m ambient floor, <0.08% of core)."""
    Tc = jnp.clip(T, _T_KNOTS[0], _T_KNOTS[-1])
    sp = _SPLINE_SIGMA_MV if metal_vapor else _SPLINE_SIGMA_AR
    return jnp.maximum(jnp.exp(cubic_spline_evaluate(sp, Tc)), 8.0)


def qrad_of_T(T: jax.Array) -> jax.Array:
    """Volumetric radiative emission loss Q_rad(T) [W/m^3] via solvax.cubic_spline."""
    Tc = jnp.clip(T, _T_KNOTS[0], _T_KNOTS[-1])
    return jnp.exp(cubic_spline_evaluate(_SPLINE_QRAD, Tc))


# ---------------------------------------------------------------------------
# 2. 3D Grid & SOLVAX Operators
# ---------------------------------------------------------------------------
NX, NY, NZ = 44, 44, 28
LX, LY, LZ = 0.032, 0.032, 0.0112  # [-16, 16] mm x [-16, 16] mm x [0, 11.2] mm
DX, DY, DZ = LX / NX, LY / NY, LZ / NZ
DV = DX * DY * DZ

XC = -0.5 * LX + (jnp.arange(NX) + 0.5) * DX
YC = -0.5 * LY + (jnp.arange(NY) + 0.5) * DY
ZC = (jnp.arange(NZ) + 0.5) * DZ
XX, YY, ZZ = jnp.meshgrid(XC, YC, ZC, indexing="ij")
PTS_GRID = jnp.stack([XX, YY, ZZ], axis=-1)

WIDTHS_3D = (np.full(NX, DX), np.full(NY, DY), np.full(NZ, DZ))
# Grounded molten alloy / copper hearth at z = 0 ("dirichlet" -> Phi = 0), insulating gas elsewhere.
PHI_KINDS = ("neumann", "neumann", ("dirichlet", "neumann"))

# Vector potential Poisson solvers: -laplacian(A) = mu_0 * J
# Conducting ground plane at z = 0: tangential E = 0 -> A_x(z=0) = A_y(z=0) = 0 (Dirichlet),
# normal B_z(z=0) = 0 & div(A)=0 -> dA_z/dz(z=0) = 0 (Neumann).
_POISSON_AX_AY = fast_diagonal(WIDTHS_3D, ("dirichlet", "dirichlet", ("dirichlet", "dirichlet")), shift=0.0, coefficient=1.0)
_POISSON_AZ = fast_diagonal(WIDTHS_3D, ("dirichlet", "dirichlet", ("neumann", "dirichlet")), shift=0.0, coefficient=1.0)


def _cell_grad(f: jax.Array, z0_dirichlet: bool = False) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Second-order cell-centered gradient (df/dx, df/dy, df/dz)."""
    fx = (jnp.pad(f[1:, :, :], ((0, 1), (0, 0), (0, 0)), mode="edge")
          - jnp.pad(f[:-1, :, :], ((1, 0), (0, 0), (0, 0)), mode="edge")) / (2.0 * DX)
    fy = (jnp.pad(f[:, 1:, :], ((0, 0), (0, 1), (0, 0)), mode="edge")
          - jnp.pad(f[:, :-1, :], ((0, 0), (1, 0), (0, 0)), mode="edge")) / (2.0 * DY)
    if z0_dirichlet:
        # Ghost value at z = -dz/2 is -f[:, :, 0] so f(z=0) = 0 identically.
        f_lo = jnp.concatenate([-f[:, :, :1], f[:, :, :-1]], axis=2)
    else:
        f_lo = jnp.concatenate([f[:, :, :1], f[:, :, :-1]], axis=2)
    f_hi = jnp.concatenate([f[:, :, 1:], f[:, :, -1:]], axis=2)
    fz = (f_hi - f_lo) / (2.0 * DZ)
    return fx, fy, fz


def build_electrode_geometry(
    config_name: str,
    electrode_currents: jax.Array,
    tilt_deg: float = 32.0,
    r_att0: float = 0.0034,
    d_arc: float = 0.0095,
    L_shaft: float = 0.10,
    L_return: float = 0.10,
):
    """Return cathode tip positions, unperturbed anode roots, and external shaft+hearth segments."""
    theta = jnp.deg2rad(tilt_deg)
    if config_name == "1arc_vertical":
        phis = jnp.array([0.0])
        tips = jnp.array([[0.0, 0.0, d_arc * jnp.cos(theta)]])
        roots0 = jnp.array([[0.0, 0.0]])
        u_axes = jnp.array([[0.0, 0.0, 1.0]])
    elif config_name == "2arc_tilted":
        phis = jnp.array([0.0, jnp.pi])
        u_rad = jnp.stack([jnp.cos(phis), jnp.sin(phis)], axis=-1)
        roots0 = r_att0 * u_rad
        u_axes = jnp.stack([jnp.sin(theta) * jnp.cos(phis), jnp.sin(theta) * jnp.sin(phis), jnp.full(2, jnp.cos(theta))], axis=-1)
        tips = jnp.concatenate([roots0, jnp.zeros((2, 1))], axis=-1) + d_arc * u_axes
    else:
        phis = jnp.array([jnp.pi / 4 + k * jnp.pi / 2 for k in range(4)])
        u_rad = jnp.stack([jnp.cos(phis), jnp.sin(phis)], axis=-1)
        roots0 = r_att0 * u_rad
        u_axes = jnp.stack([jnp.sin(theta) * jnp.cos(phis), jnp.sin(theta) * jnp.sin(phis), jnp.full(4, jnp.cos(theta))], axis=-1)
        tips = jnp.concatenate([roots0, jnp.zeros((4, 1))], axis=-1) + d_arc * u_axes

    # External solid conductors: tungsten cathode shafts (above z_tip) + shared copper hearth return (below z = 0).
    tops = tips + L_shaft * u_axes
    i_net = jnp.sum(electrode_currents)
    seg_starts = jnp.concatenate([jnp.array([[0.0, 0.0, -L_return]]), tips], axis=0)
    seg_ends = jnp.concatenate([jnp.array([[0.0, 0.0, 0.0]]), tops], axis=0)
    seg_curr = jnp.concatenate([jnp.array([i_net]), electrode_currents], axis=0)
    seg_rad = jnp.full(seg_curr.shape, 0.0020)
    return tips, roots0, seg_starts, seg_ends, seg_curr, seg_rad


def compute_external_B(seg_starts: jax.Array, seg_ends: jax.Array, seg_curr: jax.Array, seg_rad: jax.Array) -> jax.Array:
    """Evaluate external tungsten-shaft + hearth-return Biot-Savart field on the 3D grid."""
    flat_pts = PTS_GRID.reshape((-1, 3))

    def b_at_point(p):
        bs = jax.vmap(_segment_B, in_axes=(None, 0, 0, 0, 0))(p, seg_starts, seg_ends, seg_curr, seg_rad)
        return jnp.sum(bs, axis=0)

    return jax.vmap(b_at_point)(flat_pts).reshape((NX, NY, NZ, 3))


def solve_current_and_self_B(
    sigma: jax.Array,
    tips: jax.Array,
    electrode_currents: jax.Array,
    b_ext: jax.Array,
    r_cath: float = 0.0022,
):
    """Solve -div(sigma grad Phi) = S_I with SOLVAX and compute J, Phi, B_plasma, B_tot, f_L."""
    # Cathode-spot current sinks placed in the hot thermionic arc root beneath each tungsten tip:
    s_total = jnp.zeros((NX, NY, NZ))
    spot_sigma = jnp.zeros((NX, NY, NZ))
    for k in range(tips.shape[0]):
        z_spot = tips[k, 2] - 0.0014
        dist2 = (XX - tips[k, 0]) ** 2 + (YY - tips[k, 1]) ** 2 + ((ZZ - z_spot) / 0.90) ** 2
        wk = jnp.exp(-0.5 * dist2 / (r_cath**2)) * jnp.where(ZZ <= tips[k, 2], 1.0, 0.0)
        wk = wk / (jnp.sum(wk) * DV)
        s_total = s_total - electrode_currents[k] * wk
        spot_sigma = jnp.maximum(spot_sigma, 9800.0 * jnp.exp(-0.5 * dist2 / ((1.15 * r_cath) ** 2)))

    sigma_eff = jnp.maximum(sigma, spot_sigma)
    op = flux_form_operator(WIDTHS_3D, PHI_KINDS, sigma_eff, shift=0.0, coefficient=1.0)
    phi, info = op.solve(DV * s_total, rtol=1e-7, max_steps=900)

    dphidx, dphidy, dphidz = _cell_grad(phi, z0_dirichlet=True)
    jx = -sigma_eff * dphidx
    jy = -sigma_eff * dphidy
    jz = -sigma_eff * dphidz
    j_vec = jnp.stack([jx, jy, jz], axis=-1)

    # Exact anode surface normal current density J_z(x, y, z=0) [A/m^2] from boundary face conductance:
    jz_anode = -sigma_eff[:, :, 0] * phi[:, :, 0] / (0.5 * DZ)

    # 3D distributed plasma self-magnetic field via vector Poisson -laplacian(A) = mu_0 * J:
    ax = _POISSON_AX_AY.solve(MU0 * jx)
    ay = _POISSON_AX_AY.solve(MU0 * jy)
    az = _POISSON_AZ.solve(MU0 * jz)

    _, daxy, daxz = _cell_grad(ax, z0_dirichlet=True)
    dayx, _, dayz = _cell_grad(ay, z0_dirichlet=True)
    dazx, dazy, _ = _cell_grad(az, z0_dirichlet=False)
    b_plasma = jnp.stack([dazy - dayz, daxz - dazx, dayx - daxy], axis=-1)
    b_tot = b_plasma + b_ext
    f_lorentz = jnp.cross(j_vec, b_tot)
    return phi, j_vec, jz_anode, b_plasma, b_tot, f_lorentz, info


@partial(
    jax.jit,
    static_argnames=("config_name", "enable_pinch", "enable_ohmic_bootstrap", "metal_vapor", "n_iter"),
)
def solve_self_consistent_arc(
    config_name: str,
    electrode_currents: jax.Array,
    *,
    tilt_deg: float = 32.0,
    r_att0: float = 0.0034,
    d_arc: float = 0.0095,
    enable_pinch: bool = True,
    enable_ohmic_bootstrap: bool = True,
    metal_vapor: bool = True,
    n_iter: int = 14,
):
    """Solve coupled 3D (T, sigma(T), Phi, J, B, anode-root pinch deflection) equilibrium."""
    electrode_currents = jnp.asarray(electrode_currents, dtype=jnp.float64)
    n_elec = electrode_currents.shape[0]
    tips, roots0, seg_s, seg_e, seg_i, seg_r = build_electrode_geometry(
        config_name, electrode_currents, tilt_deg=tilt_deg, r_att0=r_att0, d_arc=d_arc
    )
    b_ext = compute_external_B(seg_s, seg_e, seg_i, seg_r)
    z_tip = tips[0, 2]

    # Thermal operator for Elenbaas-Heller enthalpy diffusion + Maecker jet axial convection loss:
    # -k_eff * laplacian(T) + h_conv * T = rhs, with T_bg = 1200 K ambient/crucible gas boundary.
    k_eff = 2.6  # Effective arc thermal + turbulent/ambipolar conductivity [W/(m K)] (Tanaka & Lowke 2007)
    h_vol = 2.2e5  # Volumetric Maecker-jet enthalpy sweep rate rho * c_p * u_jet / L_arc [W/(m^3 K)]
    t_bg = 1200.0
    thermal_solver = fast_diagonal(
        WIDTHS_3D, ("neumann", "neumann", ("neumann", "neumann")), shift=h_vol, coefficient=k_eff
    )

    def build_guide_temperature(roots_xy: jax.Array) -> jax.Array:
        """Cathode-jet enthalpy core along deflected column centerlines R_k(z)."""
        s_z = jnp.clip(ZZ / z_tip, 0.0, 1.0)
        t_guide = jnp.full((NX, NY, NZ), t_bg)
        for k in range(n_elec):
            ik = jnp.abs(electrode_currents[k])
            # Parabolic beam bending pinned at cathode tip (s_z=1), maximal at anode root (s_z=0):
            bend = 1.0 - s_z**1.5
            xk = tips[k, 0] * s_z + (roots0[k, 0] * (1.0 - s_z) + (roots_xy[k, 0] - roots0[k, 0]) * bend)
            yk = tips[k, 1] * s_z + (roots0[k, 1] * (1.0 - s_z) + (roots_xy[k, 1] - roots0[k, 1]) * bend)
            # Column radius broadens gently from 1.35 mm at cathode tip to 2.25 mm near molten pool:
            rk_col = 0.00135 + 0.00090 * (1.0 - s_z)
            r2 = (XX - xk) ** 2 + (YY - yk) ** 2
            # Peak cathode-spot / jet temperature scales weakly with current (Hsu et al. 1983: ~15-19 kK at 100-460 A)
            t_core_k = 8800.0 + 3400.0 * jnp.log1p(ik / 35.0)
            t_guide = t_guide + t_core_k * jnp.exp(-0.5 * r2 / (rk_col**2))
        return jnp.clip(t_guide, t_bg, 22500.0)

    # State vector packs flattened T (NX*NY*NZ) + anode root coordinates roots_xy (n_elec*2).
    t_init = build_guide_temperature(roots0)

    def fixed_point_map(state_vec: jax.Array) -> jax.Array:
        t_field = state_vec[: NX * NY * NZ].reshape((NX, NY, NZ))
        roots_xy = state_vec[NX * NY * NZ :].reshape((n_elec, 2))

        t_guide = build_guide_temperature(roots_xy)
        sigma = sigma_of_T(t_field if enable_ohmic_bootstrap else t_guide, metal_vapor=metal_vapor)
        phi, j_vec, _, _, _, f_lorentz, _ = solve_current_and_self_B(sigma, tips, electrode_currents, b_ext)

        if enable_ohmic_bootstrap:
            q_joule = jnp.sum(j_vec**2, axis=-1) / jnp.maximum(sigma, 1e-3)
            # Couple Elenbaas-Heller Ohmic heating + cathode-jet enthalpy core - radiative cooling:
            rhs_t = h_vol * t_guide + 0.38 * jnp.minimum(q_joule, 3.5e10) - 0.35 * qrad_of_T(t_field)
            t_next = jnp.clip(thermal_solver.solve(rhs_t), t_bg, 23000.0)
        else:
            t_next = t_guide

        if enable_pinch and n_elec > 1:
            # Integrate lateral J x B force in each column's Voronoi/Gaussian tube and balance
            # against Maecker cathode-jet momentum stiffness + gas pressure stiffness:
            s_z = jnp.clip(ZZ / z_tip, 0.0, 1.0)
            bend = 1.0 - s_z**1.5
            new_roots = []
            for k in range(n_elec):
                ik = jnp.abs(electrode_currents[k])
                xk = tips[k, 0] * s_z + roots0[k, 0] * (1.0 - s_z) + (roots_xy[k, 0] - roots0[k, 0]) * bend
                yk = tips[k, 1] * s_z + roots0[k, 1] * (1.0 - s_z) + (roots_xy[k, 1] - roots0[k, 1]) * bend
                mask_k = jnp.exp(-0.5 * ((XX - xk) ** 2 + (YY - yk) ** 2) / (0.0032**2))
                f_lat_x = jnp.sum(f_lorentz[:, :, :, 0] * mask_k) * DV
                f_lat_y = jnp.sum(f_lorentz[:, :, :, 1] * mask_k) * DV
                # Restoring stiffness: aerodynamic/buoyant stiffness K_0 + Maecker cathode-jet momentum flux,
                # regularized by central stagnation-dome back-pressure so converging plumes coalesce without crossing:
                k_stiff = 0.38 + (1.35e-7 * ik**2) / d_arc
                disp_raw = jnp.array([f_lat_x, f_lat_y]) / k_stiff
                max_coalesce = 0.72 * jnp.maximum(jnp.linalg.norm(roots0[k]), 1e-4)
                disp = disp_raw / (1.0 + jnp.linalg.norm(disp_raw) / max_coalesce)
                new_roots.append(roots0[k] + disp)
            roots_next = jnp.stack(new_roots, axis=0)
        else:
            roots_next = roots0

        return jnp.concatenate([t_next.ravel(), roots_next.ravel()])

    state0 = jnp.concatenate([t_init.ravel(), roots0.ravel()])
    fp_sol = aitken_fixed_point(
        fixed_point_map, state0, rtol=2e-5, atol=2e-3, max_steps=n_iter, min_relaxation=0.15, max_relaxation=0.95
    )
    t_eq = fp_sol.x[: NX * NY * NZ].reshape((NX, NY, NZ))
    roots_eq = fp_sol.x[NX * NY * NZ :].reshape((n_elec, 2))
    sigma_eq = sigma_of_T(t_eq if enable_ohmic_bootstrap else build_guide_temperature(roots_eq), metal_vapor=metal_vapor)
    phi, j_vec, jz_anode, b_plasma, b_tot, f_lorentz, solve_info = solve_current_and_self_B(
        sigma_eq, tips, electrode_currents, b_ext
    )

    # Diagnostics:
    # 1. Effective current-weighted anode root radius r_att_eff = int r |J_z(z=0)| dA / int |J_z(z=0)| dA:
    rr_2d = jnp.hypot(XX[:, :, 0], YY[:, :, 0])
    abs_jz = jnp.abs(jz_anode)
    i_anode = jnp.sum(-jz_anode) * DX * DY
    r_att_eff = jnp.sum(rr_2d * abs_jz) / jnp.maximum(jnp.sum(abs_jz), 1e-12)
    # 2. Central plasma-bridge current fraction (fraction of anode current landing inside r < 3.0 mm):
    core_fraction = jnp.sum(jnp.where(rr_2d <= 0.0030, abs_jz, 0.0)) / jnp.maximum(jnp.sum(abs_jz), 1e-12)
    # 3. Bulk plasma column voltage drop V_col = -min(Phi) [V] (cathode tip potential relative to z=0 anode):
    v_col = -jnp.min(phi)
    # 4. Anode heat flux q_anode(x, y) [W/m^2]: electron condensation/work-function + anode fall (~6.2 V * |J_z|)
    #    plus conductive + radiative plasma heat transfer to the molten button (Tanaka & Lowke 2007):
    v_anode_equiv = 6.2  # [V] work function (~4.3 eV) + thermal 5/2 k_B T_e/e (~2.2 V) - anode fall (~0.3 V)
    q_cond_anode = k_eff * (t_eq[:, :, 0] - 1950.0) / (0.5 * DZ)
    q_rad_anode = 0.22 * jnp.sum(qrad_of_T(t_eq), axis=2) * DZ * jnp.exp(-0.5 * (rr_2d / 0.008) ** 2)
    q_anode = v_anode_equiv * abs_jz + jnp.maximum(q_cond_anode, 0.0) + q_rad_anode

    return {
        "T": t_eq,
        "sigma": sigma_eq,
        "Phi": phi,
        "J": j_vec,
        "Jz_anode": jz_anode,
        "q_anode": q_anode,
        "B_plasma": b_plasma,
        "B_tot": b_tot,
        "f_lorentz": f_lorentz,
        "roots_eq": roots_eq,
        "roots0": roots0,
        "tips": tips,
        "I_anode": i_anode,
        "r_att_eff": r_att_eff,
        "core_fraction": core_fraction,
        "V_col": v_col,
        "T_max": jnp.max(t_eq),
        "T_axis_mid": t_eq[NX // 2, NY // 2, NZ // 3],
        "sigma_axis_mid": sigma_eq[NX // 2, NY // 2, NZ // 3],
        "q_anode_max": jnp.max(q_anode),
        "Jz_anode_max": jnp.max(abs_jz),
        "pcg_iters": solve_info.iterations,
        "fp_iters": fp_sol.iterations,
        "fp_residual": fp_sol.residual_norm,
    }


def main():
    t0 = time.perf_counter()
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(exist_ok=True)

    print("1. Solving 3D self-consistent arc continuity + pinch across configurations (460 A)...")
    configs = {
        "1arc_vertical": jnp.array([460.0]),
        "2arc_tilted": jnp.array([230.0, 230.0]),
        "4arc_equal": jnp.array([115.0, 115.0, 115.0, 115.0]),
        "4arc_modulated": 460.0 * jnp.array([20.0, 50.0, 40.0, 30.0]) / 140.0,
    }
    config_results = {}
    saved_arrays = {
        "xc": np.asarray(XC),
        "yc": np.asarray(YC),
        "zc": np.asarray(ZC),
    }

    for name, curr in configs.items():
        res = solve_self_consistent_arc(name, curr)
        config_results[name] = {
            "I_total_A": float(jnp.sum(curr)),
            "I_anode_integrated_A": float(res["I_anode"]),
            "V_col_V": float(res["V_col"]),
            "T_max_K": float(res["T_max"]),
            "T_axis_mid_K": float(res["T_axis_mid"]),
            "sigma_axis_mid_Sm": float(res["sigma_axis_mid"]),
            "r_att_eff_mm": float(res["r_att_eff"]) * 1e3,
            "core_current_fraction": float(res["core_fraction"]),
            "Jz_anode_max_MAm2": float(res["Jz_anode_max"]) * 1e-6,
            "q_anode_max_MWm2": float(res["q_anode_max"]) * 1e-6,
            "roots_eq_mm": (np.asarray(res["roots_eq"]) * 1e3).tolist(),
            "pcg_iters": int(res["pcg_iters"]),
            "fp_iters": int(res["fp_iters"]),
        }
        print(
            f"  {name:15s}: I_anode={res['I_anode']:6.2f} A, V_col={res['V_col']:5.2f} V, "
            f"T_max={res['T_max']:7.0f} K, r_att_eff={res['r_att_eff']*1e3:4.2f} mm, "
            f"core_frac={res['core_fraction']*100:4.1f}%, q_max={res['q_anode_max']*1e-6:5.1f} MW/m^2"
        )
        for key in ("T", "sigma", "Phi", "J", "Jz_anode", "q_anode", "B_plasma", "B_tot", "f_lorentz", "roots_eq", "tips"):
            saved_arrays[f"{name}_{key}"] = np.asarray(res[key])

    print("\n2. Mechanism ablation on AlloyBot 4arc_equal (4 x 115 A)...")
    ablations = {}
    for label, p_flag, o_flag, mv_flag in [
        ("unperturbed_guide", False, False, True),
        ("ohmic_bootstrap_only", False, True, True),
        ("jxb_pinch_only", True, False, True),
        ("full_coupled_pure_Ar", True, True, False),
        ("full_coupled_Ar_metal_vapor", True, True, True),
    ]:
        r_ab = solve_self_consistent_arc(
            "4arc_equal",
            jnp.array([115.0, 115.0, 115.0, 115.0]),
            enable_pinch=p_flag,
            enable_ohmic_bootstrap=o_flag,
            metal_vapor=mv_flag,
        )
        ablations[label] = {
            "r_att_eff_mm": float(r_ab["r_att_eff"]) * 1e3,
            "root_radius_mm": float(jnp.mean(jnp.linalg.norm(r_ab["roots_eq"], axis=-1))) * 1e3,
            "core_current_fraction": float(r_ab["core_fraction"]),
            "T_axis_mid_K": float(r_ab["T_axis_mid"]),
            "sigma_axis_mid_Sm": float(r_ab["sigma_axis_mid"]),
            "V_col_V": float(r_ab["V_col"]),
            "q_anode_max_MWm2": float(r_ab["q_anode_max"]) * 1e-6,
        }
        print(
            f"  {label:28s}: root_r={ablations[label]['root_radius_mm']:4.2f} mm, "
            f"r_eff={ablations[label]['r_att_eff_mm']:4.2f} mm, core={ablations[label]['core_current_fraction']*100:4.1f}%, "
            f"T_axis={ablations[label]['T_axis_mid_K']:6.0f} K, V_col={ablations[label]['V_col_V']:4.2f} V"
        )

    print("\n3. Coalescence scan across total current I_tot in [60, 600] A (AlloyBot 4-arc)...")
    currents_tot = [60.0, 120.0, 200.0, 320.0, 460.0, 600.0]
    coalescence_scan = []
    scan_frames_T = []
    scan_frames_Jz = []
    scan_frames_B = []
    scan_roots = []
    for itot in currents_tot:
        res_c = solve_self_consistent_arc("4arc_equal", jnp.full(4, itot / 4.0))
        root_r = float(jnp.mean(jnp.linalg.norm(res_c["roots_eq"], axis=-1))) * 1e3
        coalescence_scan.append(
            {
                "I_tot_A": itot,
                "I_per_elec_A": itot / 4.0,
                "root_radius_mm": root_r,
                "r_att_eff_mm": float(res_c["r_att_eff"]) * 1e3,
                "core_current_fraction": float(res_c["core_fraction"]),
                "V_col_V": float(res_c["V_col"]),
                "T_max_K": float(res_c["T_max"]),
                "T_axis_mid_K": float(res_c["T_axis_mid"]),
                "q_anode_max_MWm2": float(res_c["q_anode_max"]) * 1e-6,
            }
        )
        scan_frames_T.append(np.asarray(res_c["T"][:, :, NZ // 3]))
        scan_frames_Jz.append(np.asarray(-res_c["Jz_anode"]))
        scan_frames_B.append(np.asarray(res_c["B_tot"][:, :, NZ // 3, :]))
        scan_roots.append(np.asarray(res_c["roots_eq"]))
        print(
            f"  I_tot={itot:5.0f} A -> root_r={root_r:4.2f} mm, r_eff={res_c['r_att_eff']*1e3:4.2f} mm, "
            f"core={res_c['core_fraction']*100:4.1f}%, V_col={res_c['V_col']:4.2f} V, T_axis={res_c['T_axis_mid']:6.0f} K"
        )

    saved_arrays["scan_I_tot"] = np.asarray(currents_tot)
    saved_arrays["scan_T_mid"] = np.stack(scan_frames_T)
    saved_arrays["scan_Jz_anode"] = np.stack(scan_frames_Jz)
    saved_arrays["scan_B_mid"] = np.stack(scan_frames_B)
    saved_arrays["scan_roots"] = np.stack(scan_roots)

    print("\n4. Verifying implicit JAX differentiability (jax.grad through SOLVAX flux_form_operator)...")
    res_eq = solve_self_consistent_arc("4arc_equal", jnp.full(4, 115.0))
    sigma_fixed = jax.lax.stop_gradient(res_eq["sigma"])
    tips_eq, _, seg_s, seg_e, _, seg_r = build_electrode_geometry("4arc_equal", jnp.full(4, 115.0))

    def anode_centroid_x(i_vec: jax.Array) -> jax.Array:
        seg_curr = jnp.concatenate([jnp.array([jnp.sum(i_vec)]), i_vec], axis=0)
        b_e = compute_external_B(seg_s, seg_e, seg_curr, seg_r)
        _, _, jz_a, _, _, _, _ = solve_current_and_self_B(sigma_fixed, tips_eq, i_vec, b_e)
        w = jnp.abs(jz_a)
        return jnp.sum(XX[:, :, 0] * w) / jnp.sum(w)

    i0 = jnp.array([115.0, 115.0, 115.0, 115.0])
    grad_cx = jax.grad(anode_centroid_x)(i0)
    eps = 0.5
    fd_0 = float((anode_centroid_x(i0.at[0].add(eps)) - anode_centroid_x(i0.at[0].add(-eps))) / (2.0 * eps))
    rel_err = abs(float(grad_cx[0]) - fd_0) / max(abs(fd_0), 1e-15)
    print(f"  d(x_centroid)/dI_1 = {float(grad_cx[0])*1e6:+.4f} um/A (FD: {fd_0*1e6:+.4f} um/A, rel_err={rel_err:.2e})")

    print("\n5. Generating 24-phase rotary coalescence cycle for Movie 6 (using exact C4 quarter-period symmetry)...")
    base_phases = np.linspace(0.0, 0.5 * np.pi, 6, endpoint=False)
    phis_elec = jnp.array([jnp.pi / 4 + k * jnp.pi / 2 for k in range(4)])
    q_Jz, q_T, q_B, q_roots = [], [], [], []
    for ph in base_phases:
        i_phase = 115.0 + 55.0 * jnp.cos(ph - phis_elec)
        r_ph = solve_self_consistent_arc("4arc_modulated", i_phase, n_iter=12)
        q_Jz.append(np.asarray(-r_ph["Jz_anode"]))
        q_T.append(np.asarray(r_ph["T"][:, :, NZ // 3]))
        q_B.append(np.asarray(r_ph["B_tot"][:, :, NZ // 3, :]))
        q_roots.append(np.asarray(r_ph["roots_eq"]))

    rot_Jz, rot_T_mid, rot_B_mid, rot_roots = [], [], [], []
    for quarter in range(4):
        c90, s90 = np.cos(0.5 * np.pi * quarter), np.sin(0.5 * np.pi * quarter)
        rot2 = np.array([[c90, -s90], [s90, c90]])
        for m in range(6):
            # Counter-clockwise 90-deg spatial rotation on (x, y) grid of shape (NX, NY, ...):
            jz_r = np.rot90(q_Jz[m], k=-quarter, axes=(0, 1))
            t_r = np.rot90(q_T[m], k=-quarter, axes=(0, 1))
            b_raw = np.rot90(q_B[m], k=-quarter, axes=(0, 1))
            bx_r = c90 * b_raw[..., 0] - s90 * b_raw[..., 1]
            by_r = s90 * b_raw[..., 0] + c90 * b_raw[..., 1]
            b_r = np.stack([bx_r, by_r, b_raw[..., 2]], axis=-1)
            roots_r = np.roll(q_roots[m] @ rot2.T, shift=quarter, axis=0)
            rot_Jz.append(jz_r)
            rot_T_mid.append(t_r)
            rot_B_mid.append(b_r)
            rot_roots.append(roots_r)
    phases = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)

    saved_arrays["rot_phases"] = phases
    saved_arrays["rot_Jz_anode"] = np.stack(rot_Jz)
    saved_arrays["rot_T_mid"] = np.stack(rot_T_mid)
    saved_arrays["rot_B_mid"] = np.stack(rot_B_mid)
    saved_arrays["rot_roots"] = np.stack(rot_roots)

    np.savez_compressed(
        out_dir / "self_consistent_arc.npz",
        **{k: np.asarray(v, dtype=np.float32) for k, v in saved_arrays.items()},
    )
    summary = {
        "grid": {"nx": NX, "ny": NY, "nz": NZ, "lx_mm": LX * 1e3, "ly_mm": LY * 1e3, "lz_mm": LZ * 1e3},
        "configurations_460A": config_results,
        "ablations_4arc_460A": ablations,
        "coalescence_current_scan": coalescence_scan,
        "implicit_autodiff_check": {
            "d_xcentroid_dI_um_per_A": [float(g) * 1e6 for g in grad_cx],
            "fd_elem0_um_per_A": fd_0 * 1e6,
            "relative_error": rel_err,
        },
        "elapsed_s": time.perf_counter() - t0,
    }
    (out_dir / "self_consistent_arc_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved self_consistent_arc.npz and summary JSON in {summary['elapsed_s']:.1f} s.")


if __name__ == "__main__":
    main()
