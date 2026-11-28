"""
Generate all 5 publication-quality figures for the AlloyBot ESSOS confinement study.
"""
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

import json
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax import vmap
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from fields_alloybot import build_arc_configuration

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RES_DIR = os.path.join(BASE_DIR, "results")
FIG_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})

CONFIGS = [
    ("1arc_vertical", "1-Arc Vertical\n(460 A, $C_\\infty$)", "#1f77b4", "-"),
    ("2arc_tilted", "2-Arc Tilted\n(2×230 A, $C_{2v}$)", "#ff7f0e", "--"),
    ("4arc_equal", "AlloyBot 4-Arc Equal\n(4×115 A, $C_{4v}$)", "#2ca02c", "-"),
    ("4arc_modulated", "AlloyBot 4-Arc Mod.\n(Fig. 5i stirring)", "#d62728", "-."),
    ("4arc_cusp", "4-Arc Alt. Cusp\n(±115 A, $D_{2d}$)", "#9467bd", ":"),
]


def make_field_figures():
    nxy = 91
    lim_xy = 0.016
    gx = np.linspace(-lim_xy, lim_xy, nxy)
    gy = np.linspace(-lim_xy, lim_xy, nxy)
    XX, YY = np.meshgrid(gx, gy, indexing="xy")
    pts_xy = jnp.asarray(np.stack([XX, YY, np.full_like(XX, 0.004)], axis=-1).reshape(-1, 3))

    nxz = 91
    gz = np.linspace(0.0002, 0.018, nxz)
    XXz, ZZz = np.meshgrid(gx, gz, indexing="xy")
    pts_xz = jnp.asarray(np.stack([XXz, np.zeros_like(XXz), ZZz], axis=-1).reshape(-1, 3))

    # --- Fig 1: Magnetic field topology ---
    fig, axes = plt.subplots(2, 5, figsize=(21, 8.6), constrained_layout=True)
    for col, (cfg, title, _, _) in enumerate(CONFIGS):
        bfield, efield, meta = build_arc_configuration(cfg, total_current=460.0, bulk_voltage=4.0)

        B_xy = np.asarray(vmap(bfield.B)(pts_xy)).reshape(nxy, nxy, 3) * 1e3
        Bmag_xy = np.linalg.norm(B_xy, axis=-1)
        ax = axes[0, col]
        im = ax.pcolormesh(XX * 1e3, YY * 1e3, Bmag_xy, shading="auto", cmap="inferno", vmin=0, vmax=25)
        ax.streamplot(gx * 1e3, gy * 1e3, B_xy[..., 0], B_xy[..., 1], color="#5ef2ff", density=1.1, linewidth=0.75, arrowsize=0.8)
        tips = meta["tips"] * 1e3
        ax.scatter(tips[:, 0], tips[:, 1], c="white", edgecolors="black", s=50, zorder=6, lw=1.0)
        ax.add_patch(plt.Circle((0, 0), 10.0, fill=False, ls="--", color="#7CFC00", lw=1.1, alpha=0.85))
        ax.set_title(title, fontweight="bold")
        ax.set_aspect("equal")
        ax.set_xlim(-16, 16); ax.set_ylim(-16, 16)
        ax.set_xlabel("$x$ (mm)")
        if col == 0:
            ax.set_ylabel("$y$ (mm)  [$z = 4$ mm midplane]")
        if col == 2:
            ax.annotate("Min-$B$ star well", xy=(0, 0), xytext=(-14.8, 12.8),
                        color="white", fontsize=8.5, fontweight="bold",
                        arrowprops=dict(arrowstyle="->", color="white", lw=1.0))

        B_xz = np.asarray(vmap(bfield.B)(pts_xz)).reshape(nxz, nxz, 3) * 1e3
        Bmag_xz = np.linalg.norm(B_xz, axis=-1)
        ax2 = axes[1, col]
        ax2.pcolormesh(XXz * 1e3, ZZz * 1e3, Bmag_xz, shading="auto", cmap="inferno", vmin=0, vmax=25)
        if np.max(np.hypot(B_xz[..., 0], B_xz[..., 2])) > 1e-3:
            ax2.streamplot(gx * 1e3, gz * 1e3, B_xz[..., 0], B_xz[..., 2], color="#5ef2ff", density=0.95, linewidth=0.75, arrowsize=0.8)
        else:
            ax2.text(0, 14.5, "Purely azimuthal $B_\\phi$\n($B_x = B_z = 0$ on $y=0$)",
                     color="#5ef2ff", ha="center", va="center", fontsize=8.5,
                     bbox=dict(boxstyle="round,pad=0.25", fc="black", alpha=0.45, ec="none"))
        ax2.axhline(0.25, color="#ffaa00", lw=2.5)
        ax2.set_aspect("equal")
        ax2.set_xlim(-16, 16); ax2.set_ylim(0, 18)
        ax2.set_xlabel("$x$ (mm)")
        if col == 0:
            ax2.set_ylabel("$z$ (mm)  [$y = 0$ slice]")

    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.85, pad=0.012)
    cbar.set_label("Magnetic Field Magnitude $|\\mathbf{B}|$ (mT)", fontsize=11)
    fig.suptitle("3D Magnetic Field Topology ($I_{\\mathrm{tot}} = 460\\,\\mathrm{A}$): AlloyBot 4-Current Design vs. Simpler Arc Geometries",
                 fontsize=14, fontweight="bold")
    fig.savefig(os.path.join(FIG_DIR, "fig1_magnetic_fields.png"), dpi=180)
    plt.close(fig)

    # --- Fig 2: Electrostatic potential + radial magnetic well profiles ---
    fig2, axes2 = plt.subplots(2, 5, figsize=(21, 8.4), constrained_layout=True)
    for col, (cfg, title, _, _) in enumerate(CONFIGS):
        bfield, efield, _ = build_arc_configuration(cfg, total_current=460.0, bulk_voltage=4.0)
        Phi_xz = np.asarray(vmap(efield.Phi)(pts_xz)).reshape(nxz, nxz)
        E_xz = np.asarray(vmap(efield.E)(pts_xz)).reshape(nxz, nxz, 3)

        ax = axes2[0, col]
        imE = ax.pcolormesh(XXz * 1e3, ZZz * 1e3, Phi_xz, shading="auto", cmap="RdBu_r", vmin=-4.5, vmax=4.5)
        ax.streamplot(gx * 1e3, gz * 1e3, E_xz[..., 0], E_xz[..., 2], color="#222222", density=0.85, linewidth=0.7, arrowsize=0.8)
        ax.axhline(0.25, color="#b85d00", lw=2.2)
        ax.set_title(title, fontweight="bold")
        ax.set_aspect("equal")
        ax.set_xlim(-16, 16); ax.set_ylim(0, 18)
        ax.set_xlabel("$x$ (mm)")
        if col == 0:
            ax.set_ylabel("$z$ (mm)  [$\\Phi$ & $\\mathbf{E}$ on $y=0$]")

        axp = axes2[1, col]
        rs = np.linspace(0.0, 0.016, 180)
        for z_mm, ls in [(3.0, "-"), (6.0, "--")]:
            for phi_deg, clr in [(0.0, "#1f77b4"), (45.0, "#d62728")]:
                phi_r = np.deg2rad(phi_deg)
                pts_r = jnp.asarray(np.stack([rs * np.cos(phi_r), rs * np.sin(phi_r), np.full_like(rs, z_mm * 1e-3)], axis=-1))
                Br = np.asarray(vmap(bfield.AbsB)(pts_r)) * 1e3
                axp.plot(rs * 1e3, Br, ls=ls, color=clr, lw=1.8, label=f"$z={z_mm:.0f}$ mm, $\\phi={phi_deg:.0f}^\\circ$")
        axp.set_xlim(0, 16); axp.set_ylim(0, 34)
        axp.set_xlabel("Radius $r$ (mm)")
        axp.grid(alpha=0.3)
        if col == 0:
            axp.set_ylabel("$|\\mathbf{B}(r)|$ (mT)")
        if col == 2:
            axp.legend(fontsize=7.8, loc="upper right", framealpha=0.92)

    cbar2 = fig2.colorbar(imE, ax=axes2[0, :].tolist(), shrink=0.9, pad=0.012)
    cbar2.set_label("Electrostatic Potential $\\Phi$ (V)  [$\\Phi(z=0)=0$]", fontsize=11)
    fig2.suptitle("Electrostatic Potential ($V_{\\mathrm{bulk}} = 4\\,\\mathrm{V}$) and Radial Magnetic Well Profiles $|\\mathbf{B}(r)|$",
                  fontsize=14, fontweight="bold")
    fig2.savefig(os.path.join(FIG_DIR, "fig2_electric_and_wells.png"), dpi=180)
    plt.close(fig2)


def make_confinement_and_sweep_figures():
    with open(os.path.join(RES_DIR, "confinement_summary.json")) as f:
        data = json.load(f)
    trajs = np.load(os.path.join(RES_DIR, "movie_trajectories.npz"))

    tau0_e = data["meta"]["tau_free_e_s"]

    # --- Fig 3: Confinement curves, normalized tau, loss channels ---
    fig = plt.figure(figsize=(21, 10.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 5, height_ratios=[1.12, 1.0])

    models = [
        ("essos_gc_B_only", "ESSOS Guiding-Center\n(B only, $e^-$ 1.5 eV)", np.linspace(0, 1.0, 100), "Time ($\\mu$s)"),
        ("essos_gc_mu_BE", "ESSOS Guiding-Center ($\\mu$-const)\n(B + E, $e^-$ 1.5 eV)", np.linspace(0, 1.0, 100), "Time ($\\mu$s)"),
        ("essos_fullorbit_B_only", "ESSOS Full-Orbit Lorentz\n(B only, $e^-$ 1.5 eV)", np.linspace(0, 1.0, 100), "Time ($\\mu$s)"),
        ("fullorbit_BE_electrons", "Full-Orbit Lorentz\n(B + E, $e^-$ 1.5 eV)", np.linspace(0, 1.0, 100), "Time ($\\mu$s)"),
        ("fullorbit_BE_ions", "Full-Orbit Lorentz\n(B + E, $\\mathrm{Ar}^+$ 1.0 eV)", np.linspace(0, 15.0, 100), "Time ($\\mu$s)"),
    ]

    for col, (mkey, mtitle, t_grid, xlabel) in enumerate(models):
        ax = fig.add_subplot(gs[0, col])
        for cfg, label, color, ls in CONFIGS:
            curve = np.array(data[mkey][cfg]["conf_curve"]) * 100.0
            ax.plot(t_grid, curve, color=color, ls=ls, lw=2.3, label=label.replace("\n", " "))
        ax.set_title(mtitle, fontweight="bold")
        ax.set_xlabel(xlabel)
        ax.set_ylim(-2, 105)
        ax.grid(alpha=0.3)
        if col == 0:
            ax.set_ylabel("Confined Fraction (%)")
        if col == 2:
            ax.legend(fontsize=7.8, loc="upper right", framealpha=0.94)

    ax_bar = fig.add_subplot(gs[1, :3])
    short_labels = ["1-Arc\nVertical", "2-Arc\nTilted", "AlloyBot\n4-Arc Equal", "AlloyBot\n4-Arc Mod.", "4-Arc\nAlt. Cusp"]
    x = np.arange(len(CONFIGS))
    width = 0.19
    bar_models = [
        ("essos_gc_B_only", "ESSOS GC (B only)", "#4c72b0"),
        ("essos_gc_mu_BE", "ESSOS GC-$\\mu$ (B + E)", "#55a868"),
        ("essos_fullorbit_B_only", "ESSOS Full-Orbit (B only)", "#c44e52"),
        ("fullorbit_BE_electrons", "Full-Orbit (B + E)", "#8172b2"),
    ]
    for idx, (mkey, mlabel, clr) in enumerate(bar_models):
        vals = [data[mkey][cfg]["mean_tau_s"] / tau0_e for cfg, *_ in CONFIGS]
        bars = ax_bar.bar(x + (idx - 1.5) * width, vals, width, label=mlabel, color=clr, edgecolor="black", lw=0.6)
        for b, v in zip(bars, vals):
            ax_bar.text(b.get_x() + b.get_width() / 2, v + 0.25, f"{v:.1f}×", ha="center", va="bottom", fontsize=7.8)
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(short_labels, fontsize=10, fontweight="bold")
    ax_bar.set_ylabel("Mean Confinement Time $\\bar{\\tau} / \\tau_0$\n($\\tau_0 = 20.65\\,\\mathrm{ns}$ free-streaming)")
    ax_bar.set_title("Normalized Electron Confinement Time Across All Models ($N = 512$, 1.5 eV $e^-$)", fontweight="bold")
    ax_bar.grid(axis="y", alpha=0.3)
    ax_bar.legend(fontsize=8.8, ncol=2, loc="upper right")

    ax_loss = fig.add_subplot(gs[1, 3:])
    mkey = "fullorbit_BE_ions"
    conf_f = np.array([data[mkey][cfg]["final_confined"] * 100 for cfg, *_ in CONFIGS])
    hearth_f = np.array([data[mkey][cfg]["loss_hearth"] * 100 for cfg, *_ in CONFIGS])
    rad_f = np.array([data[mkey][cfg]["loss_radial"] * 100 for cfg, *_ in CONFIGS])
    top_f = np.array([data[mkey][cfg]["loss_top"] * 100 for cfg, *_ in CONFIGS])
    ax_loss.bar(x, conf_f, 0.55, label="Confined @ 15 $\\mu$s", color="#2ca02c", edgecolor="black", lw=0.6)
    ax_loss.bar(x, hearth_f, 0.55, bottom=conf_f, label="Lost to Hearth ($z \\leq 0.2$ mm)", color="#ff7f0e", edgecolor="black", lw=0.6)
    ax_loss.bar(x, rad_f, 0.55, bottom=conf_f + hearth_f, label="Lost Radially ($r \\geq 15$ mm)", color="#d62728", edgecolor="black", lw=0.6)
    ax_loss.bar(x, top_f, 0.55, bottom=conf_f + hearth_f + rad_f, label="Lost to Top ($z \\geq 18$ mm)", color="#7f7f7f", edgecolor="black", lw=0.6)
    ax_loss.set_xticks(x)
    ax_loss.set_xticklabels(short_labels, fontsize=9, fontweight="bold")
    ax_loss.set_ylabel("Ion Fate (%)")
    ax_loss.set_ylim(0, 112)
    ax_loss.set_title("$\\mathrm{Ar}^+$ Ion Fate Breakdown (Full-Orbit B + E, 1.0 eV)", fontweight="bold")
    ax_loss.legend(fontsize=7.8, loc="upper right", framealpha=0.92, ncol=2)
    ax_loss.grid(axis="y", alpha=0.3)

    fig.suptitle("ESSOS Plasma Confinement Analysis ($I_{\\mathrm{tot}} = 460\\,\\mathrm{A}$, $V_{\\mathrm{bulk}} = 4\\,\\mathrm{V}$, $N = 512$)",
                 fontsize=14, fontweight="bold")
    fig.savefig(os.path.join(FIG_DIR, "fig3_confinement_comparison.png"), dpi=180)
    plt.close(fig)

    # --- Fig 4: Parameter sweeps (Current, Bulk Voltage, 4-Arc Tilt Angle) ---
    fig4, axes4 = plt.subplots(1, 3, figsize=(18.5, 5.4), constrained_layout=True)

    # (a) Current scaling
    ax = axes4[0]
    sw_I = data["sweeps"]["current_A"]
    Is = sorted(float(k) for k in sw_I.keys())
    for cfg, lbl, clr, ls in [
        ("1arc_vertical", "1-Arc Vertical", "#1f77b4", "-"),
        ("2arc_tilted", "2-Arc Tilted", "#ff7f0e", "--"),
        ("4arc_equal", "AlloyBot 4-Arc Equal", "#2ca02c", "-"),
        ("4arc_modulated", "AlloyBot 4-Arc Mod.", "#d62728", "-."),
    ]:
        taus = [sw_I[str(int(I))][cfg]["mean_tau_ns"] for I in Is]
        ax.plot(Is, taus, marker="o", ms=6, lw=2.2, color=clr, ls=ls, label=lbl)
    ax.axvline(460, color="gray", ls=":", lw=1.3)
    ax.text(490, ax.get_ylim()[0] + 0.08 * (ax.get_ylim()[1] - ax.get_ylim()[0]), "AlloyBot\n(4×115 A)", fontsize=8.5, color="#444444")
    ax.set_xscale("log")
    ax.set_xlabel("Total Current $I_{\\mathrm{tot}}$ (A)")
    ax.set_ylabel("Mean Electron Confinement Time $\\bar{\\tau}$ (ns)")
    ax.set_title("(a) Magnetization Scaling (Full-Orbit B-only $e^-$)", fontweight="bold")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="upper left", framealpha=0.92)

    # (b) Voltage scaling (e- tau and Ar+ retention)
    ax = axes4[1]
    sw_V = data["sweeps"]["voltage_V"]
    Vs = sorted(float(k) for k in sw_V.keys())
    ax_r = ax.twinx()
    for cfg, lbl, clr in [
        ("1arc_vertical", "1-Arc Vertical", "#1f77b4"),
        ("2arc_tilted", "2-Arc Tilted", "#ff7f0e"),
        ("4arc_equal", "AlloyBot 4-Arc", "#2ca02c"),
    ]:
        e_taus = [sw_V[str(V)][cfg]["e_mean_tau_ns"] for V in Vs]
        i_conf = [sw_V[str(V)][cfg]["i_conf_15us"] * 100 for V in Vs]
        ax.plot(Vs, e_taus, marker="o", ms=5.5, lw=2.0, color=clr, ls="-", label=f"{lbl} ($e^-$ $\\bar\\tau$)")
        ax_r.plot(Vs, i_conf, marker="s", ms=5.5, lw=1.8, color=clr, ls="--", alpha=0.85, label=f"{lbl} ($\\mathrm{{Ar}}^+$ %)")
    ax.set_xlabel("Bulk Plasma Potential Drop $V_{\\mathrm{bulk}}$ (V)")
    ax.set_ylabel("Electron Mean $\\bar{\\tau}$ (ns)  [solid]", color="#222222")
    ax_r.set_ylabel("$\\mathrm{Ar}^+$ Confined @ 15 $\\mu$s (%)  [dashed]", color="#444444")
    ax.set_title("(b) Electrostatic Field Scaling ($I_{\\mathrm{tot}} = 460$ A)", fontweight="bold")
    ax.grid(alpha=0.3)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="center right", framealpha=0.92)

    # (c) 4-Arc tilt angle sweep
    ax = axes4[2]
    sw_T = data["sweeps"]["tilt_deg"]
    tilts = sorted(float(k) for k in sw_T.keys())
    ax_tr = ax.twinx()
    l_eB = ax.plot(tilts, [sw_T[str(int(t))]["e_B_mean_tau_ns"] for t in tilts],
                   marker="o", ms=6, lw=2.2, color="#1f77b4", label="$e^-$ $\\bar{\\tau}$ (B only)")
    l_eBE = ax.plot(tilts, [sw_T[str(int(t))]["e_BE_mean_tau_ns"] for t in tilts],
                    marker="^", ms=6, lw=2.2, color="#8172b2", label="$e^-$ $\\bar{\\tau}$ (B + E)")
    l_i = ax_tr.plot(tilts, [sw_T[str(int(t))]["i_BE_conf_15us"] * 100 for t in tilts],
                     marker="s", ms=6, lw=2.2, color="#2ca02c", ls="--", label="$\\mathrm{Ar}^+$ conf @ 15 $\\mu$s")
    ax.axvline(32.0, color="#d62728", ls=":", lw=1.6)
    ax.text(33.2, ax.get_ylim()[0] + 0.12 * (ax.get_ylim()[1] - ax.get_ylim()[0]),
            "AlloyBot\n($\\theta \\approx 32^\\circ$)", color="#d62728", fontsize=8.8, fontweight="bold")
    ax.set_xlabel("Electrode Tilt Angle from Vertical $\\theta$ (deg)")
    ax.set_ylabel("Electron Mean $\\bar{\\tau}$ (ns)  [solid]")
    ax_tr.set_ylabel("$\\mathrm{Ar}^+$ Confined @ 15 $\\mu$s (%)  [dashed]", color="#2ca02c")
    ax.set_title("(c) 4-Arc Geometry Optimization vs. Tilt Angle", fontweight="bold")
    ax.grid(alpha=0.3)
    lines = l_eB + l_eBE + l_i
    ax.legend(lines, [l.get_label() for l in lines], fontsize=8.2, loc="upper right", framealpha=0.92)

    fig4.suptitle("Physical Scaling & Design Optimization (Exact Full-Orbit Lorentz Trajectories)", fontsize=14, fontweight="bold")
    fig4.savefig(os.path.join(FIG_DIR, "fig4_parameter_sweeps.png"), dpi=180)
    plt.close(fig4)

    # --- Fig 5: 3D trajectories (Electrons B-only + Ar+ ions B+E) ---
    fig5 = plt.figure(figsize=(21.5, 9.4))
    row_specs = [
        ("e_B", "Electrons (1.5 eV, Full-Orbit B-only, 350 ns)", "viridis"),
        ("i_BE", "$\\mathrm{Ar}^+$ Ions (1.0 eV, Full-Orbit B + E, 15 $\\mu$s)", "plasma"),
    ]
    for row, (key_s, row_lbl, cmap_name) in enumerate(row_specs):
        for col, (cfg, title, _, _) in enumerate(CONFIGS):
            ax = fig5.add_subplot(2, 5, row * 5 + col + 1, projection="3d")
            _, _, meta = build_arc_configuration(cfg, total_current=460.0, bulk_voltage=4.0)

            th = np.linspace(0, 2 * np.pi, 64)
            ax.plot(15 * np.cos(th), 15 * np.sin(th), np.zeros_like(th), color="#8b4513", lw=1.4, ls="--", alpha=0.65)
            ax.plot(10 * np.cos(th), 10 * np.sin(th), np.zeros_like(th), color="#e67e22", lw=2.0, alpha=0.9)

            for s, e in zip(meta["starts"], meta["ends"]):
                if s[2] < -0.001:
                    continue
                s_mm, e_mm = s * 1e3, e * 1e3
                if e_mm[2] > 20.0:
                    frac = (20.0 - s_mm[2]) / max(e_mm[2] - s_mm[2], 1e-9)
                    e_mm = s_mm + frac * (e_mm - s_mm)
                    ax.plot([s_mm[0], e_mm[0]], [s_mm[1], e_mm[1]], [s_mm[2], e_mm[2]], color="#444444", lw=3.0)
                elif e_mm[2] > 0.5:
                    ax.plot([s_mm[0], e_mm[0]], [s_mm[1], e_mm[1]], [s_mm[2], e_mm[2]], color="#f1c40f", lw=2.0, alpha=0.85)

            tr_arr = trajs[f"{cfg}_{key_s}"] * 1e3
            cmap = plt.get_cmap(cmap_name)(np.linspace(0.08, 0.92, 12))
            for i in range(12):
                pts = tr_arr[i]
                valid = np.all(np.isfinite(pts), axis=-1) & (np.hypot(pts[:, 0], pts[:, 1]) <= 15.5) & (pts[:, 2] >= 0.0) & (pts[:, 2] <= 18.5)
                p_v = pts[valid]
                if len(p_v) > 1:
                    ax.plot(p_v[:, 0], p_v[:, 1], p_v[:, 2], color=cmap[i], lw=1.05, alpha=0.85)

            if row == 0:
                ax.set_title(title, fontsize=10.5, fontweight="bold")
            ax.set_xlim(-15, 15); ax.set_ylim(-15, 15); ax.set_zlim(0, 18)
            ax.set_xlabel("$x$ (mm)", fontsize=8); ax.set_ylabel("$y$ (mm)", fontsize=8); ax.set_zlabel("$z$ (mm)", fontsize=8)
            ax.view_init(elev=24, azim=35)

    fig5.text(0.012, 0.72, row_specs[0][1], rotation=90, va="center", ha="center", fontsize=10.5, fontweight="bold")
    fig5.text(0.012, 0.27, row_specs[1][1], rotation=90, va="center", ha="center", fontsize=10.5, fontweight="bold")
    fig5.suptitle("Representative 3D Charged-Particle Trajectories Across Arc-Melting Geometries", fontsize=14, fontweight="bold", y=0.98)
    fig5.subplots_adjust(left=0.04, right=0.99, bottom=0.04, top=0.92, wspace=0.08, hspace=0.10)
    fig5.savefig(os.path.join(FIG_DIR, "fig5_3d_trajectories.png"), dpi=170)
    plt.close(fig5)
    print("Saved all 5 polished figures to", FIG_DIR)


if __name__ == "__main__":
    make_field_figures()
    make_confinement_and_sweep_figures()
