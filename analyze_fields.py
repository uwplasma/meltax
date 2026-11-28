"""
Analyze and visualize the 3D magnetic and electric fields of AlloyBot's 4-current
arc-melting arrangement vs. simpler 1-arc, 2-arc, modulated 4-arc, and alternating cusp designs.
"""
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")
os.environ.setdefault("ESSOS_PROGRESS", "0")

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax import vmap, jacfwd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from fields_alloybot import build_arc_configuration

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT_DIR, exist_ok=True)

CONFIGS = [
    ("1arc_vertical", "1-Arc Vertical\n(460 A, $C_\\infty$)"),
    ("2arc_tilted", "2-Arc Tilted\n(2×230 A, $C_{2v}$)"),
    ("4arc_equal", "AlloyBot 4-Arc Equal\n(4×115 A, $C_{4v}$)"),
    ("4arc_modulated", "AlloyBot 4-Arc Modulated\n(Fig. 5i stirring, 460 A)"),
    ("4arc_cusp", "4-Arc Alternating Cusp\n(±115 A, $D_{2d}$)"),
]


def check_physics(bfield, efield, meta):
    """Verify field magnitudes, div(B), Phi(z=0)=0, and magnetic well metrics."""
    # Check Phi on hearth plane z=0
    pts_z0 = jnp.array([[0.0, 0.0, 0.0], [0.005, 0.005, 0.0], [-0.01, 0.003, 0.0]])
    phi_z0 = vmap(efield.Phi)(pts_z0)
    max_phi_z0 = float(jnp.max(jnp.abs(phi_z0)))

    # Check div(B) away from current cores
    pts_div = jnp.array([[0.008, 0.0, 0.004], [0.0, 0.008, 0.006], [0.012, 0.012, 0.010]])
    def div_B(p):
        J = jacfwd(bfield.B)(p)
        return jnp.trace(J)
    divs = vmap(div_B)(pts_div)
    Bs = vmap(bfield.B)(pts_div)
    rel_div = float(jnp.max(jnp.abs(divs) / (jnp.linalg.norm(Bs, axis=-1) / 0.01 + 1e-12)))

    # Sample |B| and |E| in the plasma volume r <= 12 mm, z in [1, 10] mm
    xs = np.linspace(-0.012, 0.012, 25)
    ys = np.linspace(-0.012, 0.012, 25)
    zs = np.linspace(0.001, 0.010, 10)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    mask = (X**2 + Y**2) <= 0.012**2
    pts = jnp.asarray(np.stack([X[mask], Y[mask], Z[mask]], axis=-1))
    B_vals = np.asarray(vmap(bfield.B)(pts))
    B_mag = np.linalg.norm(B_vals, axis=-1)
    E_vals = np.asarray(vmap(efield.E)(pts))
    E_mag = np.linalg.norm(E_vals, axis=-1)

    # Central axis (x=0, y=0, z=4mm) vs perimeter ring (r=7mm, z=4mm)
    B_center = float(bfield.AbsB(jnp.array([0.0, 0.0, 0.004])))
    angles = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    ring_pts = jnp.asarray(np.stack([0.007 * np.cos(angles), 0.007 * np.sin(angles), np.full_like(angles, 0.004)], axis=-1))
    B_ring = np.asarray(vmap(bfield.AbsB)(ring_pts))
    B_ring_mean = float(np.mean(B_ring))
    B_ring_min = float(np.min(B_ring))
    B_ring_max = float(np.max(B_ring))

    # Check gc_quantities works without NaN
    gc_q = bfield.gc_quantities(jnp.array([0.004, 0.002, 0.004]))
    gc_ok = all(bool(jnp.all(jnp.isfinite(q))) for q in gc_q)

    print(
        f"[{meta['name']:15s}] "
        f"|B|_mean={np.mean(B_mag)*1e3:5.2f} mT, |B|_max={np.max(B_mag)*1e3:5.2f} mT | "
        f"B(0,0,4mm)={B_center*1e3:5.2f} mT, B_ring(7mm)=[{B_ring_min*1e3:4.2f}, {B_ring_mean*1e3:4.2f}, {B_ring_max*1e3:4.2f}] mT | "
        f"|E|_mean={np.mean(E_mag):6.1f} V/m | max|Phi(z=0)|={max_phi_z0:.1e}, rel_divB={rel_div:.1e}, gc_ok={gc_ok}"
    )
    return {
        "B_mean_mT": float(np.mean(B_mag) * 1e3),
        "B_max_mT": float(np.max(B_mag) * 1e3),
        "B_center_mT": B_center * 1e3,
        "B_ring_min_mT": B_ring_min * 1e3,
        "B_ring_mean_mT": B_ring_mean * 1e3,
        "B_ring_max_mT": B_ring_max * 1e3,
        "E_mean_Vm": float(np.mean(E_mag)),
    }


def make_field_plots():
    # --- Figure 1: |B| and B-field streamlines in XY (z=4 mm) and XZ (y=0) ---
    fig, axes = plt.subplots(2, 5, figsize=(21, 8.5), constrained_layout=True)

    # XY grid at z = 4 mm
    nxy = 81
    lim_xy = 0.016  # +-16 mm
    gx = np.linspace(-lim_xy, lim_xy, nxy)
    gy = np.linspace(-lim_xy, lim_xy, nxy)
    XX, YY = np.meshgrid(gx, gy, indexing="xy")
    pts_xy = jnp.asarray(np.stack([XX, YY, np.full_like(XX, 0.004)], axis=-1).reshape(-1, 3))

    # XZ grid at y = 0
    nxz = 81
    gz = np.linspace(0.0002, 0.018, nxz)
    XXz, ZZz = np.meshgrid(gx, gz, indexing="xy")
    pts_xz = jnp.asarray(np.stack([XXz, np.zeros_like(XXz), ZZz], axis=-1).reshape(-1, 3))

    stats = {}
    for col, (cfg, title) in enumerate(CONFIGS):
        bfield, efield, meta = build_arc_configuration(cfg, total_current=460.0, bulk_voltage=4.0)
        stats[cfg] = check_physics(bfield, efield, meta)

        # XY plane
        B_xy = np.asarray(vmap(bfield.B)(pts_xy)).reshape(nxy, nxy, 3) * 1e3  # mT
        Bmag_xy = np.linalg.norm(B_xy, axis=-1)

        ax = axes[0, col]
        im = ax.pcolormesh(XX * 1e3, YY * 1e3, Bmag_xy, shading="auto", cmap="inferno", vmin=0, vmax=25)
        ax.streamplot(gx * 1e3, gy * 1e3, B_xy[..., 0], B_xy[..., 1], color="cyan", density=1.1, linewidth=0.75, arrowsize=0.8)
        # Mark electrode tips projected to XY
        tips = meta["tips"] * 1e3
        ax.scatter(tips[:, 0], tips[:, 1], c="white", edgecolors="black", s=45, zorder=5, label="Electrode tip")
        # Mark molten button radius (10 mm)
        circ = plt.Circle((0, 0), 10.0, fill=False, ls="--", color="lime", lw=1.0, alpha=0.8)
        ax.add_patch(circ)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_aspect("equal")
        ax.set_xlim(-16, 16); ax.set_ylim(-16, 16)
        ax.set_xlabel("x (mm)")
        if col == 0:
            ax.set_ylabel("y (mm)  [z = 4 mm midplane]")

        # XZ plane
        B_xz = np.asarray(vmap(bfield.B)(pts_xz)).reshape(nxz, nxz, 3) * 1e3  # mT
        Bmag_xz = np.linalg.norm(B_xz, axis=-1)
        ax2 = axes[1, col]
        im2 = ax2.pcolormesh(XXz * 1e3, ZZz * 1e3, Bmag_xz, shading="auto", cmap="inferno", vmin=0, vmax=25)
        # Plot in-plane B_x, B_z streamlines where non-zero
        if np.max(np.hypot(B_xz[..., 0], B_xz[..., 2])) > 1e-3:
            ax2.streamplot(gx * 1e3, gz * 1e3, B_xz[..., 0], B_xz[..., 2], color="cyan", density=0.9, linewidth=0.75, arrowsize=0.8)
        else:
            ax2.text(0, 14, "Purely azimuthal $B_\\phi$\n($B_x = B_z = 0$)", color="cyan", ha="center", va="center", fontsize=9)
        ax2.axhline(0.2, color="orange", lw=2.0)
        ax2.set_aspect("equal")
        ax2.set_xlim(-16, 16); ax2.set_ylim(0, 18)
        ax2.set_xlabel("x (mm)")
        if col == 0:
            ax2.set_ylabel("z (mm)  [y = 0 slice]")

    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.85, pad=0.015)
    cbar.set_label("|B| (mT)", fontsize=11)
    fig.suptitle("Magnetic Field Topology ($I_{\\mathrm{tot}} = 460\\,\\mathrm{A}$): AlloyBot 4-Arc vs. Simpler Arrangements", fontsize=14, fontweight="bold")
    fig.savefig(os.path.join(OUT_DIR, "fig1_magnetic_fields.png"), dpi=160)
    plt.close(fig)

    # --- Figure 2: Electric Potential Phi, |E|, and Radial Magnetic Well Profiles ---
    fig2, axes2 = plt.subplots(2, 5, figsize=(21, 8.2), constrained_layout=True)

    for col, (cfg, title) in enumerate(CONFIGS):
        bfield, efield, meta = build_arc_configuration(cfg, total_current=460.0, bulk_voltage=4.0)
        Phi_xz = np.asarray(vmap(efield.Phi)(pts_xz)).reshape(nxz, nxz)
        E_xz = np.asarray(vmap(efield.E)(pts_xz)).reshape(nxz, nxz, 3)
        ax = axes2[0, col]
        imE = ax.pcolormesh(XXz * 1e3, ZZz * 1e3, Phi_xz, shading="auto", cmap="RdBu_r", vmin=-4.5, vmax=4.5)
        ax.streamplot(gx * 1e3, gz * 1e3, E_xz[..., 0], E_xz[..., 2], color="black", density=0.85, linewidth=0.7, arrowsize=0.8)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_aspect("equal")
        ax.set_xlim(-16, 16); ax.set_ylim(0, 18)
        ax.set_xlabel("x (mm)")
        if col == 0:
            ax.set_ylabel("z (mm)  [Electrostatic $\\Phi$ & $\\mathbf{E}$]")

        # Bottom row: radial profile of |B(r)| along phi=0 and phi=45 deg at z=4 mm and z=7 mm
        axp = axes2[1, col]
        rs = np.linspace(0.0, 0.016, 160)
        for z_mm, ls in [(3.0, "-"), (6.0, "--")]:
            for phi_deg, clr in [(0.0, "tab:blue"), (45.0, "tab:red")]:
                phi_r = np.deg2rad(phi_deg)
                pts_r = jnp.asarray(np.stack([rs * np.cos(phi_r), rs * np.sin(phi_r), np.full_like(rs, z_mm * 1e-3)], axis=-1))
                Br = np.asarray(vmap(bfield.AbsB)(pts_r)) * 1e3
                axp.plot(rs * 1e3, Br, ls=ls, color=clr, lw=1.6, label=f"z={z_mm:.0f}mm, $\\phi$={phi_deg:.0f}°")
        axp.set_xlim(0, 16); axp.set_ylim(0, 35)
        axp.set_xlabel("Radius r (mm)")
        axp.grid(alpha=0.3)
        if col == 0:
            axp.set_ylabel("|B(r)| (mT)")
        if col == 2:
            axp.legend(fontsize=7.5, loc="upper right")

    cbar2 = fig2.colorbar(imE, ax=axes2[0, :].tolist(), shrink=0.9, pad=0.015)
    cbar2.set_label("Electrostatic Potential $\\Phi$ (V)", fontsize=11)
    fig2.suptitle("Electrostatic Field ($V_{\\mathrm{bulk}} = 4\\,\\mathrm{V}$) & Radial Magnetic Well Profiles $|B(r)|$", fontsize=14, fontweight="bold")
    fig2.savefig(os.path.join(OUT_DIR, "fig2_electric_and_wells.png"), dpi=160)
    plt.close(fig2)
    print("Saved field plots to", OUT_DIR)


if __name__ == "__main__":
    make_field_plots()
