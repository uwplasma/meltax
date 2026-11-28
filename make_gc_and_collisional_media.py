"""
Generate publication figures and compressed MP4 + GIF animations for:
  - Figure 6: Guiding-Center validity maps (eps_GC), showcase orbit divergence & mu(t),
              and N=256 ensemble GC-vs-FullOrbit error statistics.
  - Figure 7: Collisional transport across 4 orders of magnitude in n_e (Hall parameter beta_e),
              metal-vapor Z_eff impact, and molten-alloy hearth heating footprints.
  - Movie 4:  Side-by-side 3D + mu(t)/mu_0 live comparison of exact Full-Orbit vs. ESSOS Guiding-Center
              (1-Arc Vertical vs. AlloyBot 4-Arc Outer Sheath vs. AlloyBot 4-Arc Inner Well Null).
  - Movie 5:  Collisional electron transport in AlloyBot 4-Arc across n_e = 0, 1e18, 1e19 m^-3.
"""
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

import json
import shutil
import subprocess
import tempfile
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax import vmap
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from essos.constants import ELEMENTARY_CHARGE
from fields_alloybot import build_arc_configuration
from analyze_gc_validity import compute_adiabaticity_field

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RES_DIR = os.path.join(BASE_DIR, "results")
FIG_DIR = os.path.join(BASE_DIR, "figures")
MOV_DIR = os.path.join(BASE_DIR, "movies")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(MOV_DIR, exist_ok=True)

ELECTRON_MASS = 9.1093837015e-31
ELECTRON_CHARGE = -ELEMENTARY_CHARGE

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})


def encode_mp4_and_gif(frame_pattern, mp4_path, gif_path, fps=18, gif_width=860, max_colors=64):
    subprocess.run([
        "ffmpeg", "-y", "-framerate", str(fps), "-i", frame_pattern,
        "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "24", "-preset", "medium",
        "-movflags", "+faststart", mp4_path,
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    palette = os.path.join(os.path.dirname(frame_pattern), "palette.png")
    vf_scale = f"fps={min(fps, 12)},scale={gif_width}:-1:flags=lanczos"
    subprocess.run([
        "ffmpeg", "-y", "-framerate", str(fps), "-i", frame_pattern,
        "-vf", f"{vf_scale},palettegen=max_colors={max_colors}:stats_mode=diff", palette,
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run([
        "ffmpeg", "-y", "-framerate", str(fps), "-i", frame_pattern, "-i", palette,
        "-lavfi", f"{vf_scale} [x]; [x][1:v] paletteuse=dither=bayer:bayer_scale=3",
        gif_path,
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"  Encoded {os.path.basename(mp4_path)} ({os.path.getsize(mp4_path)/1024:.0f} KB) & "
          f"{os.path.basename(gif_path)} ({os.path.getsize(gif_path)/1024:.0f} KB)")


def _draw_electrodes_3d(ax, meta):
    th = np.linspace(0, 2 * np.pi, 64)
    ax.plot(15 * np.cos(th), 15 * np.sin(th), np.zeros_like(th), color="#8b4513", lw=1.2, ls="--", alpha=0.55)
    ax.plot(10 * np.cos(th), 10 * np.sin(th), np.zeros_like(th), color="#e67e22", lw=1.8, alpha=0.85)
    for s, e in zip(meta["starts"], meta["ends"]):
        if s[2] < -0.001:
            continue
        s_mm, e_mm = s * 1e3, e * 1e3
        if e_mm[2] > 20.0:
            frac = (20.0 - s_mm[2]) / max(e_mm[2] - s_mm[2], 1e-9)
            e_mm = s_mm + frac * (e_mm - s_mm)
            ax.plot([s_mm[0], e_mm[0]], [s_mm[1], e_mm[1]], [s_mm[2], e_mm[2]], color="#444444", lw=2.8)
        elif e_mm[2] > 0.5:
            ax.plot([s_mm[0], e_mm[0]], [s_mm[1], e_mm[1]], [s_mm[2], e_mm[2]], color="#f1c40f", lw=1.8, alpha=0.8)


def make_figure6_gc_validity():
    print("Generating Figure 6: Guiding-Center Validity Analysis...")
    with open(os.path.join(RES_DIR, "gc_validity_summary.json")) as f:
        summ = json.load(f)
    arr = np.load(os.path.join(RES_DIR, "gc_validity_data.npz"))

    v_e = float(np.sqrt(2.0 * 1.5 * ELEMENTARY_CHARGE / ELECTRON_MASS))
    nxy = 91
    gx = np.linspace(-0.015, 0.015, nxy)
    XX, YY = np.meshgrid(gx, gx, indexing="xy")
    pts_xy = jnp.asarray(np.stack([XX, YY, np.full_like(XX, 0.004)], axis=-1).reshape(-1, 3))

    fig = plt.figure(figsize=(20.5, 10.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.05, 1.0])

    # Top row: spatial maps of eps_GC = max(rho_L |grad B|/B, rho_L |kappa|) at z = 4 mm
    top_cfgs = [
        ("1arc_vertical", "1-Arc Vertical ($C_\\infty$)\n$\\epsilon_{\\mathrm{GC}} \\approx 0.045$ outside core"),
        ("2arc_tilted", "2-Arc Tilted ($C_{2v}$)\nCentral X-point breakdown"),
        ("4arc_equal", "AlloyBot 4-Arc Equal ($C_{4v}$)\nStar-well non-adiabatic zone"),
        ("4arc_modulated", "AlloyBot 4-Arc Modulated\nLifted null shrinks breakdown"),
    ]
    im_last = None
    for col, (cfg, title) in enumerate(top_cfgs):
        bf, _, meta = build_arc_configuration(cfg, total_current=460.0, bulk_voltage=0.0)
        _, _, eps_gc, _, _ = compute_adiabaticity_field(bf, pts_xy, ELECTRON_MASS, ELECTRON_CHARGE, v_e)
        eps_map = np.asarray(eps_gc).reshape(nxy, nxy)
        ax = fig.add_subplot(gs[0, col])
        im_last = ax.pcolormesh(XX * 1e3, YY * 1e3, np.clip(eps_map, 0.02, 5.0),
                                shading="auto", cmap="magma_r", norm=LogNorm(vmin=0.02, vmax=3.0))
        cs = ax.contour(XX * 1e3, YY * 1e3, eps_map, levels=[0.1, 0.3], colors=["#00ff88", "#00d4ff"], linewidths=[1.5, 1.7])
        ax.clabel(cs, fmt={0.1: "0.1", 0.3: "0.3"}, fontsize=8, inline=True)
        tips = meta["tips"] * 1e3
        ax.scatter(tips[:, 0], tips[:, 1], c="white", edgecolors="black", s=45, zorder=6)
        va = summ["volume_adiabaticity"][cfg]
        ax.text(0.03, 0.04,
                f"Valid (<0.1): {va['e_frac_valid_lt_0p1']*100:.0f}%\nInvalid ($\\geq$0.3): {va['e_frac_invalid_ge_0p3']*100:.0f}%",
                transform=ax.transAxes, fontsize=8.2, color="white", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", fc="black", alpha=0.68, ec="none"))
        ax.set_title(title, fontweight="bold")
        ax.set_aspect("equal")
        ax.set_xlim(-15, 15); ax.set_ylim(-15, 15)
        ax.set_xlabel("$x$ (mm)")
        if col == 0:
            ax.set_ylabel("$y$ (mm)  [$z = 4$ mm, 1.5 eV $e^-$]")

    cbar = fig.colorbar(im_last, ax=[fig.axes[i] for i in range(4)], shrink=0.88, pad=0.012)
    cbar.set_label("Adiabaticity Parameter $\\epsilon_{\\mathrm{GC}} = \\max(\\rho_L|\\nabla B|/B,\\; \\rho_L|\\kappa|)$", fontsize=10)

    # Bottom-left (cols 0-1): Showcase mu(t)/mu_0 evolution along Full-Orbit vs. GC constant 1.0
    ax_mu = fig.add_subplot(gs[1, :2])
    showcase_plot = [
        ("1arc_good", "1-Arc Vertical ($r_0=5.5$ mm, $\\epsilon_0=0.045$)", "#1f77b4", "-"),
        ("4arc_outer", "AlloyBot 4-Arc Outer Sheath ($r_0=9.5$ mm, $\\epsilon_0=0.07$)", "#2ca02c", "--"),
        ("4arc_inner_null", "AlloyBot 4-Arc Inner Well ($r_0=3.4$ mm, $\\epsilon_0=1.7$)", "#d62728", "-"),
        ("4arc_mod_inner", "AlloyBot 4-Arc Mod. Inner ($r_0=3.4$ mm, $\\epsilon_0=0.20$)", "#ff7f0e", "-."),
    ]
    ax_mu.axhline(1.0, color="black", ls=":", lw=1.4, label="Guiding-Center Invariant ($\\mu/\\mu_0 = 1$)")
    for key, lbl, clr, ls in showcase_plot:
        ts = arr[f"{key}_times"] * 1e9
        t_end = float(arr[f"{key}_t_end_fo"][0] * 1e9)
        mu_n = arr[f"{key}_mu_fo"][0] / arr[f"{key}_mu0"][0]
        ok = (ts <= t_end) & np.isfinite(mu_n)
        ax_mu.plot(ts[ok], np.clip(mu_n[ok], 0.0, 5.5), color=clr, ls=ls, lw=1.9, label=lbl)
    ax_mu.set_xlim(0, 220); ax_mu.set_ylim(0, 5.2)
    ax_mu.set_xlabel("Time (ns)")
    ax_mu.set_ylabel("Normalized Magnetic Moment $\\mu(t) / \\mu_0$")
    ax_mu.set_title("Exact Full-Orbit Magnetic Moment Evolution: Adiabatic Invariance vs. Null-Crossing Chaos", fontweight="bold")
    ax_mu.grid(alpha=0.3)
    ax_mu.legend(loc="upper right", framealpha=0.93, fontsize=8.3)

    # Bottom-right (cols 2-3): Ensemble scatter of tau_GC vs tau_FO (B-only) for 1-Arc vs 4-Arc
    ax_sc = fig.add_subplot(gs[1, 2:])
    ax_sc.plot([0, 600], [0, 600], "k--", lw=1.2, alpha=0.65, label="Exact agreement ($\\tau_{\\mathrm{GC}} = \\tau_{\\mathrm{FO}}$)")
    for cfg, lbl, clr, mk in [
        ("1arc_vertical", "1-Arc Vertical ($r = {:.2f}$)".format(summ["ensemble_comparison"]["1arc_vertical"]["B_only"]["tau_corr_r"]), "#1f77b4", "o"),
        ("4arc_equal", "AlloyBot 4-Arc Equal ($r = {:.2f}$)".format(summ["ensemble_comparison"]["4arc_equal"]["B_only"]["tau_corr_r"]), "#d62728", "^"),
        ("4arc_modulated", "AlloyBot 4-Arc Mod. ($r = {:.2f}$)".format(summ["ensemble_comparison"]["4arc_modulated"]["B_only"]["tau_corr_r"]), "#2ca02c", "s"),
    ]:
        tfo = arr[f"{cfg}_tfo_B"]
        tgc = arr[f"{cfg}_tgc_B"]
        ax_sc.scatter(tfo, tgc, c=clr, marker=mk, s=18, alpha=0.55, edgecolors="none", label=lbl)
    ax_sc.set_xlim(0, 615); ax_sc.set_ylim(0, 615)
    ax_sc.set_xlabel("Exact Full-Orbit Confinement Time $\\tau_{\\mathrm{FO}}$ (ns)")
    ax_sc.set_ylabel("ESSOS Guiding-Center Confinement Time $\\tau_{\\mathrm{GC}}$ (ns)")
    ax_sc.set_title("Per-Particle Lifetime Accuracy ($N = 256$ Matched Pairs, 1.5 eV $e^-$, B-only)", fontweight="bold")
    ax_sc.grid(alpha=0.3)
    ax_sc.legend(loc="lower right", framealpha=0.93)

    fig.suptitle("Is Guiding-Center Theory Valid Here? Spatial Adiabaticity, $\\mu$-Breaking, and Orbit-Level Accuracy",
                 fontsize=14, fontweight="bold")
    fig.savefig(os.path.join(FIG_DIR, "fig6_gc_validity.png"), dpi=180)
    plt.close(fig)
    print("  Saved fig6_gc_validity.png")


def make_figure7_collisional():
    print("Generating Figure 7: Collisional Transport & Hearth Heating Footprints...")
    with open(os.path.join(RES_DIR, "collisional_summary.json")) as f:
        cdata = json.load(f)
    carr = np.load(os.path.join(RES_DIR, "collisional_data.npz"))

    fig = plt.figure(figsize=(20.5, 10.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.05, 1.0])

    cfgs = [
        ("1arc_vertical", "1-Arc Vertical", "#1f77b4", "-"),
        ("2arc_tilted", "2-Arc Tilted", "#ff7f0e", "--"),
        ("4arc_equal", "AlloyBot 4-Arc Equal", "#2ca02c", "-"),
        ("4arc_modulated", "AlloyBot 4-Arc Mod.", "#d62728", "-."),
        ("4arc_cusp", "4-Arc Alt. Cusp", "#9467bd", ":"),
    ]
    ne_keys = ["0", "1e+17", "1e+18", "1e+19", "1e+20"]
    x_pos = np.arange(len(ne_keys))
    x_lbls = ["0\n($\\beta_e=\\infty$)", "$10^{17}$\n($\\beta_e\\approx330$)", "$10^{18}$\n($\\beta_e\\approx37$)",
              "$10^{19}$\n($\\beta_e\\approx4.2$)", "$10^{20}$\n($\\beta_e\\approx0.5$)"]

    # Panel (a): Electrons B-only vs n_e
    ax1 = fig.add_subplot(gs[0, 0])
    for cfg, lbl, clr, ls in cfgs:
        vals = [cdata["electrons_B_only"][k][cfg]["mean_tau_s"] * 1e9 for k in ne_keys]
        ax1.plot(x_pos, vals, marker="o", ms=5.5, lw=2.1, color=clr, ls=ls, label=lbl)
    ax1.set_xticks(x_pos); ax1.set_xticklabels(x_lbls, fontsize=8)
    ax1.set_ylim(45, 335)
    ax1.set_xlabel("Background Density $n_e$ (m$^{-3}$)")
    ax1.set_ylabel("Mean Electron $\\bar{\\tau}$ (ns)")
    ax1.set_title("(a) Collisional $e^-$ Confinement (B-only)", fontweight="bold")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=7.6, loc="upper right", framealpha=0.94)

    # Panel (b): Electrons B+E vs n_e
    ax2 = fig.add_subplot(gs[0, 1])
    for cfg, lbl, clr, ls in cfgs:
        vals = [cdata["electrons_BE"][k][cfg]["mean_tau_s"] * 1e9 for k in ne_keys]
        ax2.plot(x_pos, vals, marker="o", ms=5.5, lw=2.1, color=clr, ls=ls, label=lbl)
    ax2.set_xticks(x_pos); ax2.set_xticklabels(x_lbls, fontsize=8)
    ax2.set_xlabel("Background Density $n_e$ (m$^{-3}$)")
    ax2.set_ylabel("Mean Electron $\\bar{\\tau}$ (ns)")
    ax2.set_title("(b) Collisional $e^-$ Confinement (B + E, 4 V)", fontweight="bold")
    ax2.grid(alpha=0.3)

    # Panel (c): Ar+ Ions B+E vs n_e
    ax3 = fig.add_subplot(gs[0, 2])
    ne_i_keys = ["0", "1e+17", "1e+18", "1e+19"]
    xi = np.arange(len(ne_i_keys))
    xi_lbls = ["0", "$10^{17}$", "$10^{18}$", "$10^{19}$"]
    for cfg, lbl, clr, ls in cfgs:
        vals = [cdata["ions_BE"][k][cfg]["final_confined"] * 100.0 for k in ne_i_keys]
        ax3.plot(xi, vals, marker="s", ms=5.5, lw=2.1, color=clr, ls=ls, label=lbl)
    ax3.set_xticks(xi); ax3.set_xticklabels(xi_lbls)
    ax3.set_xlabel("Background Density $n_e$ (m$^{-3}$)")
    ax3.set_ylabel("$\\mathrm{Ar}^+$ Retained @ 15 $\\mu$s (%)")
    ax3.set_title("(c) Collisional $\\mathrm{Ar}^+$ Ion Retention (B + E)", fontweight="bold")
    ax3.grid(alpha=0.3)

    # Panel (d): Metal-vapor Z_eff impact (Pure Ar vs 20% Ti^2+)
    ax4 = fig.add_subplot(gs[0, 3])
    labels_mv = ["1-Arc\n$10^{18}$", "4-Arc\n$10^{18}$", "1-Arc\n$10^{19}$", "4-Arc\n$10^{19}$"]
    pure_vals = [
        cdata["electrons_BE"]["1e+18"]["1arc_vertical"]["mean_tau_s"] * 1e9,
        cdata["electrons_BE"]["1e+18"]["4arc_equal"]["mean_tau_s"] * 1e9,
        cdata["electrons_BE"]["1e+19"]["1arc_vertical"]["mean_tau_s"] * 1e9,
        cdata["electrons_BE"]["1e+19"]["4arc_equal"]["mean_tau_s"] * 1e9,
    ]
    ti_vals = [
        cdata["metal_vapor_comparison"]["1e+18"]["1arc_vertical"]["mean_tau_s"] * 1e9,
        cdata["metal_vapor_comparison"]["1e+18"]["4arc_equal"]["mean_tau_s"] * 1e9,
        cdata["metal_vapor_comparison"]["1e+19"]["1arc_vertical"]["mean_tau_s"] * 1e9,
        cdata["metal_vapor_comparison"]["1e+19"]["4arc_equal"]["mean_tau_s"] * 1e9,
    ]
    xm = np.arange(4)
    w = 0.35
    b1 = ax4.bar(xm - w / 2, pure_vals, w, label="Pure Ar ($Z_{\\mathrm{eff}}=1.0$)", color="#4c72b0", edgecolor="black", lw=0.6)
    b2 = ax4.bar(xm + w / 2, ti_vals, w, label="20% $\\mathrm{Ti}^{2+}$ Vapor ($Z_{\\mathrm{eff}}=1.4$)", color="#dd8452", edgecolor="black", lw=0.6)
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax4.text(b.get_x() + b.get_width() / 2, h + 6, f"{h:.0f}", ha="center", va="bottom", fontsize=7.8)
    ax4.set_xticks(xm); ax4.set_xticklabels(labels_mv, fontsize=8.5)
    ax4.set_ylim(0, 182)
    ax4.set_ylabel("Mean Electron $\\bar{\\tau}$ (ns)")
    ax4.set_title("(d) Metal-Vapor ($\\mathrm{Ti}^{2+}$) Collisionality Effect", fontweight="bold")
    ax4.grid(axis="y", alpha=0.3)
    ax4.legend(fontsize=7.8, loc="upper right", framealpha=0.94)

    # Bottom row: Molten-alloy hearth electron deposition footprints (x_hit, y_hit) at z = 0
    fp_specs = [
        ("1arc_vertical", "0", "1-Arc Vertical (Collisionless)\nConcentrated ring footprint"),
        ("4arc_equal", "0", "AlloyBot 4-Arc (Collisionless)\n4-lobed distributed footprint"),
        ("1arc_vertical", "1e+19", "1-Arc Vertical ($n_e=10^{19}\\,\\mathrm{m}^{-3}$)\nCollisional spread"),
        ("4arc_equal", "1e+19", "AlloyBot 4-Arc ($n_e=10^{19}\\,\\mathrm{m}^{-3}$)\nBroad uniform pool heating"),
    ]
    for col, (cfg, nk, title) in enumerate(fp_specs):
        ax = fig.add_subplot(gs[1, col])
        hxy = carr[f"eBE_{cfg}_{nk}"]
        ax.add_patch(plt.Circle((0, 0), 15.0, fill=False, ls="--", color="#8b4513", lw=1.2, label="Crucible rim"))
        ax.add_patch(plt.Circle((0, 0), 10.0, fill=True, fc="#fff3e0", ec="#e67e22", lw=1.6, zorder=1, label="Molten button"))
        if len(hxy) > 0:
            r_rms = float(np.sqrt(np.mean(np.sum(hxy**2, axis=-1))))
            ax.scatter(hxy[:, 0], hxy[:, 1], s=26, c="#c0392b", alpha=0.72, edgecolors="white", lw=0.4, zorder=4)
            ax.text(0.04, 0.05, f"$N_{{\\mathrm{{hit}}}}={len(hxy)}$\n$r_{{\\mathrm{{rms}}}}={r_rms:.1f}$ mm",
                    transform=ax.transAxes, fontsize=8.8, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", alpha=0.88, ec="#cccccc"))
        _, _, meta = build_arc_configuration(cfg, total_current=460.0, bulk_voltage=4.0)
        tips = meta["tips"] * 1e3
        ax.scatter(tips[:, 0], tips[:, 1], marker="^", s=55, c="#1f77b4", edgecolors="black", lw=0.8, zorder=5)
        ax.set_aspect("equal")
        ax.set_xlim(-16, 16); ax.set_ylim(-16, 16)
        ax.set_xlabel("$x_{\\mathrm{hit}}$ (mm)")
        if col == 0:
            ax.set_ylabel("$y_{\\mathrm{hit}}$ (mm)  [Hearth $z = 0$]")
        ax.set_title(title, fontweight="bold")

    fig.suptitle("Collisional Transport with ESSOS Background Species ($e^- + \\mathrm{Ar}^+$ / $\\mathrm{Ti}^{2+}$) and Molten-Pool Heating Footprints",
                 fontsize=14, fontweight="bold")
    fig.savefig(os.path.join(FIG_DIR, "fig7_collisional_transport.png"), dpi=180)
    plt.close(fig)
    print("  Saved fig7_collisional_transport.png")


def make_movie4_gc_vs_fullorbit():
    print("Rendering Movie 4: Orbit-by-Orbit Comparison (ESSOS Guiding-Center vs. Exact Full-Orbit)...")
    arr = np.load(os.path.join(RES_DIR, "gc_validity_data.npz"))
    specs = [
        ("1arc_good", "1arc_vertical", "1-Arc Vertical ($r_0=5.5$ mm)\n$\\epsilon_{\\mathrm{GC}} = 0.045$ — GC Valid"),
        ("4arc_outer", "4arc_equal", "AlloyBot 4-Arc Outer Sheath ($r_0=9.5$ mm)\n$\\epsilon_{\\mathrm{GC}} = 0.07$ — GC Locally Valid"),
        ("4arc_inner_null", "4arc_equal", "AlloyBot 4-Arc Inner Well ($r_0=3.4$ mm)\n$\\epsilon_{\\mathrm{GC}} = 1.7$ — GC Breaks Down"),
    ]
    metas = {lbl: build_arc_configuration(cfg, total_current=460.0, bulk_voltage=0.0)[2] for lbl, cfg, _ in specs}
    times_ns = arr["1arc_good_times"] * 1e9  # 440 pts over 220 ns
    frame_indices = np.linspace(4, 439, 96, dtype=int)

    tmp = tempfile.mkdtemp(prefix="mov4_")
    try:
        for f_idx, t_i in enumerate(frame_indices):
            fig = plt.figure(figsize=(14.0, 7.2), dpi=110)
            fig.patch.set_facecolor("white")
            gs = fig.add_gridspec(2, 3, height_ratios=[1.85, 1.0])
            az = 32.0 + 0.45 * f_idx

            for col, (lbl, cfg, title) in enumerate(specs):
                ax = fig.add_subplot(gs[0, col], projection="3d")
                _draw_electrodes_3d(ax, metas[lbl])

                x_fo = arr[f"{lbl}_x_fo"][0] * 1e3
                X_fo = arr[f"{lbl}_X_fo"][0] * 1e3
                X_gc = arr[f"{lbl}_X_gc"][0] * 1e3
                t_fo_end = float(arr[f"{lbl}_t_end_fo"][0] * 1e9)
                t_gc_end = float(arr[f"{lbl}_t_end_gc"][0] * 1e9)
                mu_norm = arr[f"{lbl}_mu_fo"][0] / arr[f"{lbl}_mu0"][0]

                k_fo = np.searchsorted(times_ns, min(times_ns[t_i], t_fo_end))
                k_gc = np.searchsorted(times_ns, min(times_ns[t_i], t_gc_end))

                # Full-orbit gyro-helix (cyan/blue)
                seg_fo = x_fo[:k_fo + 1]
                ok_fo = np.all(np.isfinite(seg_fo), axis=-1) & (np.hypot(seg_fo[:, 0], seg_fo[:, 1]) <= 15.5) & (seg_fo[:, 2] >= 0.0) & (seg_fo[:, 2] <= 18.5)
                p_fo = seg_fo[ok_fo]
                if len(p_fo) > 1:
                    ax.plot(p_fo[:, 0], p_fo[:, 1], p_fo[:, 2], color="#1f77b4", lw=1.0, alpha=0.65, label="Full-Orbit helix")
                    ax.scatter([p_fo[-1, 0]], [p_fo[-1, 1]], [p_fo[-1, 2]], c="#1f77b4", s=32, edgecolors="black", lw=0.5, zorder=9)

                # ESSOS Guiding-Center trajectory (crimson)
                seg_gc = X_gc[:k_gc + 1]
                ok_gc = np.all(np.isfinite(seg_gc), axis=-1) & (np.hypot(seg_gc[:, 0], seg_gc[:, 1]) <= 15.5) & (seg_gc[:, 2] >= 0.0) & (seg_gc[:, 2] <= 18.5)
                p_gc = seg_gc[ok_gc]
                if len(p_gc) > 1:
                    ax.plot(p_gc[:, 0], p_gc[:, 1], p_gc[:, 2], color="#d62728", lw=2.2, alpha=0.95, label="ESSOS Guiding-Center")
                    ax.scatter([p_gc[-1, 0]], [p_gc[-1, 1]], [p_gc[-1, 2]], c="#d62728", s=40, marker="D", edgecolors="black", lw=0.5, zorder=10)

                ax.set_title(title, fontsize=10, fontweight="bold")
                ax.set_xlim(-15, 15); ax.set_ylim(-15, 15); ax.set_zlim(0, 18)
                ax.set_xlabel("$x$ (mm)", fontsize=8); ax.set_ylabel("$y$ (mm)", fontsize=8); ax.set_zlabel("$z$ (mm)", fontsize=8)
                ax.view_init(elev=25, azim=az)
                if col == 0:
                    ax.legend(loc="upper left", fontsize=7.8, framealpha=0.9)

                # Bottom panel: live mu(t)/mu_0 + position error |X_GC - X_FO|
                ax2 = fig.add_subplot(gs[1, col])
                ax2.axhline(1.0, color="#d62728", ls="--", lw=1.3, label="GC ($\\mu/\\mu_0 = 1$)")
                ok_m = (np.arange(len(times_ns)) <= k_fo) & np.isfinite(mu_norm)
                ax2.plot(times_ns[ok_m], np.clip(mu_norm[ok_m], 0, 5.0), color="#1f77b4", lw=1.8, label="Full-Orbit $\\mu(t)/\\mu_0$")
                # Show current |X_GC - X_FO|
                if k_fo < len(X_fo) and k_gc < len(X_gc) and np.all(np.isfinite(X_fo[k_fo])) and np.all(np.isfinite(X_gc[k_gc])):
                    err_mm = float(np.linalg.norm(X_gc[min(k_fo, k_gc)] - X_fo[min(k_fo, k_gc)]))
                else:
                    err_mm = float("nan")
                status = f"$|\\mathbf{{X}}_{{\\mathrm{{GC}}}} - \\mathbf{{X}}_{{\\mathrm{{FO}}}}| = {err_mm:.2f}$ mm" if np.isfinite(err_mm) else "Orbit lost"
                ax2.text(0.03, 0.84, status, transform=ax2.transAxes, fontsize=8.5, fontweight="bold",
                         bbox=dict(boxstyle="round,pad=0.2", fc="#f8f9fa", ec="#cccccc"))
                ax2.set_xlim(0, 220); ax2.set_ylim(0, 4.2)
                ax2.set_xlabel("Time (ns)", fontsize=8.5)
                if col == 0:
                    ax2.set_ylabel("$\\mu(t) / \\mu_0$", fontsize=9)
                    ax2.legend(loc="lower right", fontsize=7.5)
                ax2.grid(alpha=0.3)

            fig.suptitle(f"ESSOS Guiding-Center (Red) vs. Exact Full-Orbit (Blue)   |   t = {times_ns[t_i]:5.1f} ns",
                         fontsize=13, fontweight="bold", y=0.985)
            fig.tight_layout(rect=[0, 0, 1, 0.94])
            fig.savefig(os.path.join(tmp, f"frame_{f_idx:04d}.png"))
            plt.close(fig)

        encode_mp4_and_gif(
            os.path.join(tmp, "frame_%04d.png"),
            os.path.join(MOV_DIR, "movie4_gc_vs_fullorbit.mp4"),
            os.path.join(MOV_DIR, "movie4_gc_vs_fullorbit.gif"),
            fps=18, gif_width=880, max_colors=64,
        )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def make_movie5_collisional():
    print("Rendering Movie 5: Collisional Electron Transport in AlloyBot 4-Arc (n_e = 0 vs 1e18 vs 1e19)...")
    carr = np.load(os.path.join(RES_DIR, "collisional_data.npz"))
    _, _, meta = build_arc_configuration("4arc_equal", total_current=460.0, bulk_voltage=4.0)

    panels = [
        ("ne0", "Collisionless ($n_e = 0$)\n$\\beta_e = \\infty$, Ballistic + Drift", "#1f77b4"),
        ("ne1e18", "Magnetized Collisional ($n_e = 10^{18}\\,\\mathrm{m}^{-3}$)\n$\\beta_e \\approx 37$, $\\lambda_{\\mathrm{mfp}} \\approx 22$ mm", "#2ca02c"),
        ("ne1e19", "Diffusive Regime ($n_e = 10^{19}\\,\\mathrm{m}^{-3}$)\n$\\beta_e \\approx 4.2$, $\\lambda_{\\mathrm{mfp}} \\approx 2.5$ mm", "#d62728"),
    ]
    times_ns = carr["4arc_ne0_times"] * 1e9  # 160 pts over 500 ns
    frame_indices = np.linspace(0, 159, 84, dtype=int)
    n_show = 28
    trail = 10

    tmp = tempfile.mkdtemp(prefix="mov5_")
    try:
        for f_idx, t_i in enumerate(frame_indices):
            fig = plt.figure(figsize=(13.6, 4.9), dpi=110)
            fig.patch.set_facecolor("white")
            az = 30.0 + 0.5 * f_idx
            for col, (tag, title, clr) in enumerate(panels):
                ax = fig.add_subplot(1, 3, col + 1, projection="3d")
                _draw_electrodes_3d(ax, meta)
                pts = carr[f"4arc_{tag}_xyz"] * 1e3  # (64, 160, 3)
                t_ends = carr[f"4arc_{tag}_tend"] * 1e9
                hits = carr[f"4arc_{tag}_hits"]
                t_now = times_ns[t_i]
                alive = (~hits) | (t_ends > t_now)
                conf_pct = 100.0 * np.mean(alive)

                t0 = max(0, t_i - trail)
                for p in range(n_show):
                    if not alive[p]:
                        continue
                    seg = pts[p, t0:t_i + 1, :]
                    ok = np.all(np.isfinite(seg), axis=-1) & (np.hypot(seg[:, 0], seg[:, 1]) <= 15.2) & (seg[:, 2] >= 0.0) & (seg[:, 2] <= 18.2)
                    seg_v = seg[ok]
                    if len(seg_v) > 1:
                        ax.plot(seg_v[:, 0], seg_v[:, 1], seg_v[:, 2], color=clr, lw=1.0, alpha=0.55)
                cur = pts[:n_show, t_i, :]
                live_s = alive[:n_show] & np.all(np.isfinite(cur), axis=-1)
                if np.any(live_s):
                    ax.scatter(cur[live_s, 0], cur[live_s, 1], cur[live_s, 2],
                               c=clr, edgecolors="black", lw=0.4, s=26, zorder=8)

                ax.set_title(f"{title}\nConfined: {conf_pct:4.0f}%", fontsize=9.8, fontweight="bold")
                ax.set_xlim(-15, 15); ax.set_ylim(-15, 15); ax.set_zlim(0, 18)
                ax.set_xlabel("$x$ (mm)", fontsize=8); ax.set_ylabel("$y$ (mm)", fontsize=8); ax.set_zlabel("$z$ (mm)", fontsize=8)
                ax.view_init(elev=23, azim=az)

            fig.suptitle(f"AlloyBot 4-Arc Electron Transport with ESSOS Argon Background Collisions (B + E)   |   t = {times_ns[t_i]:5.1f} ns",
                         fontsize=12.2, fontweight="bold", y=0.98)
            fig.tight_layout(rect=[0, 0, 1, 0.93])
            fig.savefig(os.path.join(tmp, f"frame_{f_idx:04d}.png"))
            plt.close(fig)

        encode_mp4_and_gif(
            os.path.join(tmp, "frame_%04d.png"),
            os.path.join(MOV_DIR, "movie5_collisional_transport.mp4"),
            os.path.join(MOV_DIR, "movie5_collisional_transport.gif"),
            fps=18, gif_width=860, max_colors=64,
        )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    make_figure6_gc_validity()
    make_figure7_collisional()
    make_movie4_gc_vs_fullorbit()
    make_movie5_collisional()
