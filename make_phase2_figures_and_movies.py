"""
Generate publication-quality Figures 8-12 and compressed MP4 + GIF Animations (Movies 6-7)
for the self-consistent 3D arc continuity, ESSOS neutral-Argon pressure scan, HARTMAX 3D
molten-pool MHD, differentiable waveform optimization, and JAX-in-Cell / PyPIC3D sheath study.
"""

from __future__ import annotations

import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

import json
from pathlib import Path
import subprocess
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
RES_DIR = BASE_DIR / "results"
FIG_DIR = BASE_DIR / "figures"
MOV_DIR = BASE_DIR / "movies"
FIG_DIR.mkdir(exist_ok=True)
MOV_DIR.mkdir(exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    }
)


def encode_mp4_and_gif(frame_pattern: str, mp4_path: Path, gif_path: Path, fps: int = 12, gif_width: int = 840):
    subprocess.run(
        [
            "ffmpeg", "-y", "-framerate", str(fps), "-i", frame_pattern,
            "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "24", "-preset", "medium",
            "-movflags", "+faststart", str(mp4_path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    palette = Path(frame_pattern).parent / "palette.png"
    vf_scale = f"fps={min(fps, 12)},scale={gif_width}:-1:flags=lanczos"
    subprocess.run(
        [
            "ffmpeg", "-y", "-framerate", str(fps), "-i", frame_pattern,
            "-vf", f"{vf_scale},palettegen=max_colors=64:stats_mode=diff", str(palette),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-framerate", str(fps), "-i", frame_pattern, "-i", str(palette),
            "-lavfi", f"{vf_scale} [x]; [x][1:v] paletteuse=dither=bayer:bayer_scale=3",
            str(gif_path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    print(f"  Encoded {mp4_path.name} ({mp4_path.stat().st_size/1024:.0f} KB) & {gif_path.name} ({gif_path.stat().st_size/1024:.0f} KB)")


def make_fig8_self_consistent_arc():
    arc = np.load(RES_DIR / "self_consistent_arc.npz")
    summary = json.loads((RES_DIR / "self_consistent_arc_summary.json").read_text())
    xc = arc["xc"] * 1e3
    yc = arc["yc"] * 1e3
    zc = arc["zc"] * 1e3

    fig, axes = plt.subplots(2, 3, figsize=(14.6, 8.6), constrained_layout=True)

    # Top row: Anode current density |J_z(x, y, z=0)| [MA/m^2] + midplane B streamlines for 1-arc, 4-arc equal, 4-arc modulated
    for idx, (cfg, title) in enumerate(
        [
            ("1arc_vertical", "(a) 1-Arc Vertical (460 A)\nConcentrated Anode Root"),
            ("4arc_equal", "(b) AlloyBot 4-Arc Equal (4×115 A)\nCoalesced Central Plasma Bridge"),
            ("4arc_modulated", "(c) AlloyBot 4-Arc Modulated\nShifted Coalescence & Swirl B"),
        ]
    ):
        ax = axes[0, idx]
        jz_ma = np.abs(arc[f"{cfg}_Jz_anode"]).T * 1e-6
        b_mid = arc[f"{cfg}_B_tot"][:, :, len(zc) // 3, :] * 1e3
        im = ax.pcolormesh(xc, yc, jz_ma, shading="auto", cmap="inferno", vmin=0.0, vmax=6.0)
        ax.streamplot(
            xc, yc, b_mid[:, :, 0].T, b_mid[:, :, 1].T,
            color="#6cf0ff", density=0.95, linewidth=0.75, arrowsize=0.8,
        )
        tips = arc[f"{cfg}_tips"] * 1e3
        roots = arc[f"{cfg}_roots_eq"] * 1e3
        ax.scatter(tips[:, 0], tips[:, 1], c="white", edgecolors="black", s=52, marker="^", zorder=6, label="Cathode tips")
        ax.scatter(roots[:, 0], roots[:, 1], c="#00ff88", edgecolors="black", s=44, marker="o", zorder=7, label="Pinched roots")
        ax.add_patch(plt.Circle((0, 0), 10.0, fill=False, ls="--", color="lime", lw=1.1, alpha=0.8))
        ax.set_aspect("equal")
        ax.set_xlim(-15.5, 15.5)
        ax.set_ylim(-15.5, 15.5)
        ax.set_xlabel("$x$ (mm)")
        if idx == 0:
            ax.set_ylabel("$y$ (mm)")
            ax.legend(loc="lower left", framealpha=0.85, fontsize=7.8)
        ax.set_title(title, fontweight="bold")
        fig.colorbar(im, ax=ax, shrink=0.84, label=r"$|J_z(z=0)|$ ($\mathrm{MA/m^2}$)")

    # Bottom-left (d): Vertical diagonal slice (x = y) of T(r_diag, z) and J streamlines in 4arc_equal
    ax_d = axes[1, 0]
    diag_idx = np.arange(len(xc))
    r_diag = xc * np.sqrt(2.0)
    t_diag = arc["4arc_equal_T"][diag_idx, diag_idx, :].T * 1e-3  # kK
    phi_diag = arc["4arc_equal_Phi"][diag_idx, diag_idx, :].T
    im_d = ax_d.pcolormesh(r_diag, zc, t_diag, shading="auto", cmap="magma", vmin=1.2, vmax=12.5)
    cs = ax_d.contour(r_diag, zc, phi_diag, levels=[-6.5, -5.0, -3.5, -2.0, -0.8], colors="cyan", linewidths=0.9, linestyles="--")
    ax_d.clabel(cs, fmt="%.1f V", fontsize=7.5)
    ax_d.set_xlim(-16.0, 16.0)
    ax_d.set_ylim(0.0, 11.0)
    ax_d.set_xlabel("Diagonal coordinate $r_{[110]}$ (mm)")
    ax_d.set_ylabel("Height above molten pool $z$ (mm)")
    ax_d.set_title("(d) Diagonal Plasma $T$ & Equipotentials $\\Phi$\n(SOLVAX 3D Continuity)", fontweight="bold")
    fig.colorbar(im_d, ax=ax_d, shrink=0.84, label="Plasma $T$ ($10^3$ K)")

    # Bottom-middle (e): Coalescence & bulk voltage scan vs total current I_tot
    ax_e = axes[1, 1]
    scan = summary["coalescence_current_scan"]
    i_arr = [r["I_tot_A"] for r in scan]
    root_arr = [r["root_radius_mm"] for r in scan]
    core_arr = [r["core_current_fraction"] * 100.0 for r in scan]
    vcol_arr = [r["V_col_V"] for r in scan]
    ax_e.plot(i_arr, root_arr, "o-", color="#1f77b4", lw=2.1, label="Pinched root radius $r_{\\mathrm{root}}$ (mm)")
    ax_e.axhline(3.40, color="#1f77b4", ls=":", lw=1.1, alpha=0.7, label="Unpinched geometric root (3.40 mm)")
    ax_e.plot(i_arr, vcol_arr, "s--", color="#d62728", lw=1.9, label="Bulk column drop $V_{\\mathrm{col}}$ (V)")
    ax_e.set_xlabel("Total 4-electrode current $I_{\\mathrm{tot}}$ (A)")
    ax_e.set_ylabel("Radius (mm) / Column voltage (V)")
    ax_e2 = ax_e.twinx()
    ax_e2.plot(i_arr, core_arr, "^-.", color="#2ca02c", lw=1.8, label="Central bridge current (<3 mm, %)")
    ax_e2.set_ylabel("Central core current share (%)", color="#2ca02c")
    ax_e.axvline(460.0, color="0.4", ls="--", lw=1.0)
    ax_e.grid(True, alpha=0.28)
    lines1, labels1 = ax_e.get_legend_handles_labels()
    lines2, labels2 = ax_e2.get_legend_handles_labels()
    ax_e.legend(lines1 + lines2, labels1 + labels2, loc="center right", fontsize=7.5, framealpha=0.9)
    ax_e.set_title("(e) Mutual Ampère Pinch Coalescence\nvs. Total Arc Current", fontweight="bold")

    # Bottom-right (f): Mechanism ablation bar chart
    ax_f = axes[1, 2]
    ab = summary["ablations_4arc_460A"]
    keys = ["unperturbed_guide", "jxb_pinch_only", "ohmic_bootstrap_only", "full_coupled_Ar_metal_vapor"]
    names = ["Unperturbed\nGuide", "$\\mathbf{J}\\times\\mathbf{B}$ Pinch\nOnly", "Ohmic $\\sigma(T)$\nOnly", "Coupled Pinch +\nOhmic Bootstrap"]
    r_vals = [ab[k]["root_radius_mm"] for k in keys]
    t_vals = [ab[k]["T_axis_mid_K"] * 1e-3 for k in keys]
    x_pos = np.arange(len(keys))
    w = 0.36
    ax_f.bar(x_pos - w / 2, r_vals, width=w, color="#2b6cb0", label="Anode root $r_{\\mathrm{root}}$ (mm)")
    ax_f_r = ax_f.twinx()
    ax_f_r.bar(x_pos + w / 2, t_vals, width=w, color="#dd6b20", alpha=0.88, label="Central bridge $T_{\\mathrm{axis}}$ ($10^3$ K)")
    ax_f.set_xticks(x_pos)
    ax_f.set_xticklabels(names, fontsize=8.0)
    ax_f.set_ylabel("Anode root radius (mm)", color="#2b6cb0")
    ax_f_r.set_ylabel("Central bridge $T_{\\mathrm{axis}}$ ($10^3$ K)", color="#dd6b20")
    ax_f.set_ylim(0, 4.2)
    ax_f_r.set_ylim(0, 10.5)
    ax_f.grid(True, axis="y", alpha=0.25)
    h1, l1 = ax_f.get_legend_handles_labels()
    h2, l2 = ax_f_r.get_legend_handles_labels()
    ax_f.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.6, framealpha=0.9)
    ax_f.set_title("(f) Synergy of $\\mathbf{J}\\times\\mathbf{B}$ Pinch &\nOhmic Conductance Bootstrap", fontweight="bold")

    out = FIG_DIR / "fig8_self_consistent_arc.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  Wrote {out.name} ({out.stat().st_size/1024:.0f} KB)")


def make_fig9_neutral_pressure_scan():
    npz = np.load(RES_DIR / "neutral_pressure_scan.npz")
    summary = json.loads((RES_DIR / "neutral_pressure_scan_summary.json").read_text())
    reg = summary["regime_table_0p01_to_700mbar"]
    tr = summary["essos_tracing"]

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2), constrained_layout=True)

    # (a) Collision frequency spectrum at 700 mbar (Ramsauer-Townsend minimum + Coulomb + ion-neutral CX)
    ax = axes[0, 0]
    e_ev = npz["energies_ev"]
    ax.loglog(e_ev, npz["nu_e_neutral_700mbar"], color="#1f77b4", lw=2.1, label=r"$e^-\text{--}\mathrm{Ar}^0$ momentum transfer (Phelps spline)")
    ax.loglog(e_ev, npz["nu_e_coulomb_700mbar"], "--", color="#d62728", lw=1.8, label=r"$e^-\text{--}(\mathrm{Ar}^+, e^-)$ Coulomb")
    ax.loglog(e_ev, npz["nu_i_neutral_700mbar"], "-.", color="#2ca02c", lw=1.9, label=r"$\mathrm{Ar}^+\text{--}\mathrm{Ar}^0$ elastic + charge exchange")
    ax.axvline(0.23, color="0.35", ls=":", lw=1.2, label="0.23 eV Ramsauer–Townsend minimum")
    ax.set_xlabel("Particle kinetic energy (eV)")
    ax.set_ylabel(r"Collision frequency $\nu$ ($\mathrm{s^{-1}}$) at 700 mbar")
    ax.set_title("(a) ESSOS Partially Ionized Collision Spectrum\n(AlloyBot 700 mbar Periphery)", fontweight="bold")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower right", fontsize=7.8, framealpha=0.9)

    # (b) Hall parameter beta_e, beta_i and electron mean free path across p_Ar in [0.01, 700] mbar
    ax = axes[0, 1]
    p_arr = [r["p_mbar"] for r in reg]
    beta_e = [r["beta_e"] for r in reg]
    beta_i = [r["beta_i"] for r in reg]
    mfp_e = [r["lambda_mfp_e_mm"] for r in reg]
    ax.loglog(p_arr, beta_e, "o-", color="#1f77b4", lw=2.1, label=r"Electron Hall $\beta_e = \omega_{ce}/\nu_e$")
    ax.loglog(p_arr, mfp_e, "s--", color="#ff7f0e", lw=1.9, label=r"Electron $\lambda_{\mathrm{mfp},e}$ (mm)")
    ax.loglog(p_arr, beta_i, "^:", color="#2ca02c", lw=1.7, label=r"Ion Hall $\beta_i = \omega_{ci}/\nu_i$")
    ax.axhline(1.0, color="black", ls="--", lw=1.0, alpha=0.7, label=r"Magnetization threshold $\beta_e = 1$ (~1.3 mbar)")
    ax.axvline(700.0, color="#9467bd", ls="-.", lw=1.4, label="AlloyBot operating pressure (700 mbar)")
    ax.set_xlabel("Chamber Argon pressure $p_{\\mathrm{Ar}}$ (mbar)")
    ax.set_ylabel(r"Hall parameter $\beta$ / Mean free path (mm)")
    ax.set_title("(b) Magnetized-to-MHD Regime Transition\nAcross 5 Decades of Argon Pressure", fontweight="bold")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower left", fontsize=7.6, framealpha=0.9)

    # (c) Ar+ 15 us retention across kinetic-to-collisional pressures (0.01 - 1.0 mbar) in SOLVAX 3D ElectricField
    ax = axes[1, 0]
    styles = [("1arc_vertical", "1-Arc Vertical", "#1f77b4", "o--"), ("4arc_equal", "AlloyBot 4-Arc Equal", "#2ca02c", "s-"), ("4arc_modulated", "AlloyBot 4-Arc Modulated", "#d62728", "^-.")]
    for cfg, lbl, col, st in styles:
        rows = [r for r in tr["ions_15us"][cfg] if r["p_mbar"] <= 1.5]
        ax.semilogx([r["p_mbar"] for r in rows], [r["retained_frac"] * 100.0 for r in rows], st, color=col, lw=2.1, label=lbl)
    ax.set_xlabel("Chamber Argon pressure $p_{\\mathrm{Ar}}$ (mbar)")
    ax.set_ylabel(r"$\mathrm{Ar}^+$ retained in plasma zone at 15 $\mu$s (%)")
    ax.set_ylim(0, 106)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower right", fontsize=8.0)
    ax.set_title("(c) Collisional Neutral-Drag Ion Trapping\nin 3D Continuity Electric Field", fontweight="bold")

    # (d) Braginskii/Townsend parallel vs cross-field electron diffusivity & conductivity isotropy across 0.01-700 mbar
    ax = axes[1, 1]
    v_th_e2 = 2.0 * 0.88 * 1.602176634e-19 / 9.1093837015e-31
    d_par = [v_th_e2 / (3.0 * (r["nu_e_neutral_s"] + r["nu_e_coulomb_s"])) for r in reg]
    d_perp = [dp * r["sigma_perp_over_par"] for dp, r in zip(d_par, reg)]
    ax.loglog(p_arr, d_par, "o--", color="#1f77b4", lw=2.0, label=r"Parallel diffusivity $D_{\parallel,e}$ ($\mathrm{m^2/s}$)")
    ax.loglog(p_arr, d_perp, "s-", color="#2ca02c", lw=2.1, label=r"Cross-field diffusivity $D_{\perp,e}$ ($\mathrm{m^2/s}$)")
    ax2 = ax.twinx()
    ax2.semilogx(p_arr, [r["sigma_perp_over_par"] for r in reg], "d:", color="#6b46c1", lw=1.9, label=r"$\sigma_\perp / \sigma_\parallel = (1+\beta_e^2)^{-1}$")
    ax2.set_ylabel(r"Cross-field conductivity ratio $\sigma_\perp / \sigma_\parallel$", color="#6b46c1")
    ax.axvline(1.3, color="0.4", ls="--", lw=1.0)
    ax.set_xlabel("Chamber Argon pressure $p_{\\mathrm{Ar}}$ (mbar)")
    ax.set_ylabel(r"Electron diffusivity $D_e$ ($\mathrm{m^2/s}$)")
    ax.grid(True, which="both", alpha=0.25)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="center left", fontsize=7.5, framealpha=0.9)
    ax.set_title("(d) Cross-Field Diffusivity Suppression &\nIsotropic MHD Onset Above 2 mbar", fontweight="bold")

    out = FIG_DIR / "fig9_essos_neutral_pressure_scan.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  Wrote {out.name} ({out.stat().st_size/1024:.0f} KB)")


def make_fig10_hartmax_crucible_mhd():
    npz = np.load(RES_DIR / "hartmax_stirring_optimization.npz")
    summary = json.loads((RES_DIR / "hartmax_stirring_summary.json").read_text())
    reg = summary["regimes_96steps"]
    x_mm = npz["x_mm"]
    y_mm = npz["y_mm"]
    z_mm = npz["z_mm"]
    ny_mid = len(y_mm) // 2

    cases = [
        ("1arc_460A_static", "1-Arc Static (460 A)"),
        ("4arc_equal_static", "4-Arc Equal Static"),
        ("4arc_fig5i_rotary_1p2Hz", "4-Arc Rotary (Fig. 5i)"),
        ("4arc_oxygen_surfactant_rev", "4-Arc High-O$_2$ ($\\gamma_T > 0$)"),
        ("4arc_optimized_dual_waveform", "4-Arc JAX-Optimized"),
    ]

    fig, axes = plt.subplots(2, 5, figsize=(19.2, 7.6), constrained_layout=True)
    for col, (key, label) in enumerate(cases):
        t3d = npz[f"{key}_T"]
        c3d = npz[f"{key}_C"]
        ux = npz[f"{key}_ux"][: len(x_mm), :, :] * 1e3  # mm/s
        uy = npz[f"{key}_uy"][:, : len(y_mm), :] * 1e3
        uz = npz[f"{key}_uz"][:, :, : len(z_mm)] * 1e3
        r_info = reg[key]

        # Row 0: Top free-slip melt surface temperature + velocity streamlines
        ax0 = axes[0, col]
        im0 = ax0.pcolormesh(x_mm, y_mm, t3d[:, :, -1].T, shading="auto", cmap="inferno", vmin=1940, vmax=2730)
        if np.max(np.hypot(ux[:, :, -1], uy[:, :, -1])) > 0.2:
            ax0.streamplot(
                x_mm, y_mm, ux[:, :, -1].T, uy[:, :, -1].T,
                color="#7df9ff", density=0.85, linewidth=0.8, arrowsize=0.8,
            )
        ax0.set_aspect("equal")
        ax0.set_title(f"{label}\n$T_{{\\max}}={r_info['T_peak_K']:.0f}$ K, $u_{{\\max}}={r_info['u_peak_mm_s']:.0f}$ mm/s", fontweight="bold", fontsize=9.6)
        ax0.set_xlabel("$x$ (mm)")
        if col == 0:
            ax0.set_ylabel("Top melt surface $y$ (mm)")
        if col == 4:
            fig.colorbar(im0, ax=ax0, shrink=0.82, label="Surface $T$ (K)")

        # Row 1: Vertical cross-section y = 0 solute concentration + (u_x, u_z) poloidal flow
        ax1 = axes[1, col]
        im1 = ax1.pcolormesh(x_mm, z_mm, c3d[:, ny_mid, :].T, shading="auto", cmap="viridis", vmin=0.0, vmax=0.45)
        ax1.quiver(
            x_mm[::2], z_mm, ux[::2, ny_mid, :].T, uz[::2, ny_mid, :].T,
            color="white", scale=450, width=0.006, alpha=0.88,
        )
        ax1.set_xlabel("$x$ (mm)")
        if col == 0:
            ax1.set_ylabel("Pool depth $z$ (mm)")
        ax1.set_title(f"Mixed: {r_info['homogenization_pct']:.1f}% ($\\sigma_c^2/\\sigma_0^2={r_info['variance_ratio']:.3f}$)", fontsize=9.3)
        if col == 4:
            fig.colorbar(im1, ax=ax1, shrink=0.82, label="Solute concentration $c$")

    out = FIG_DIR / "fig10_hartmax_crucible_mhd.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  Wrote {out.name} ({out.stat().st_size/1024:.0f} KB)")


def make_fig11_waveform_optimization():
    npz = np.load(RES_DIR / "hartmax_stirring_optimization.npz")
    summary = json.loads((RES_DIR / "hartmax_stirring_summary.json").read_text())
    fs = summary["frequency_symmetry_sweep"]
    hist = summary["optimization_history"]
    reg = summary["regimes_96steps"]

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.2), constrained_layout=True)

    # (a) Frequency & mode-symmetry scan
    ax = axes[0, 0]
    for k, lbl, col, mk in [
        ("rotary_m1", "$m=1$ Dipole Rotary ($\\Delta\\phi=90^\\circ$, Fig. 5i type)", "#1f77b4", "o-"),
        ("quadrupole_m2", "$m=2$ Quadrupole Saddle ($\\Delta\\phi=180^\\circ$)", "#ff7f0e", "s--"),
        ("dual_chaotic_m1_m2", "Dual $m=1 + m=2$ + Reversal Chirp", "#2ca02c", "^-"),
    ]:
        rows = fs[k]
        ax.plot([r["freq_hz"] for r in rows], [r["variance_ratio"] for r in rows], mk, color=col, lw=2.0, label=lbl)
    ax.set_xlabel("Primary modulation frequency $f_1$ (Hz)")
    ax.set_ylabel(r"Residual solute variance $\sigma_c^2(T_{\mathrm{end}}) / \sigma_c^2(0)$")
    ax.set_title("(a) Frequency & Phase-Symmetry Landscape\nin 3D HARTMAX Crucible Pool", fontweight="bold")
    ax.grid(True, alpha=0.28)
    ax.legend(fontsize=8.0)

    # (b) Gradient-based Adam optimization history (jax.value_and_grad through HARTMAX)
    ax = axes[0, 1]
    iters = [h["iter"] for h in hist]
    vrs = [h["variance_ratio"] for h in hist]
    tpeaks = [h["T_peak_K"] for h in hist]
    ax.plot(iters, vrs, "o-", color="#2ca02c", lw=2.1, label=r"Variance ratio $\sigma_c^2/\sigma_0^2$")
    ax.set_xlabel("JAX autodiff + Adam iteration")
    ax.set_ylabel(r"Solute variance ratio $\sigma_c^2/\sigma_0^2$", color="#2ca02c")
    ax2 = ax.twinx()
    ax2.plot(iters, tpeaks, "s--", color="#d62728", lw=1.8, label=r"Peak melt $T_{\max}$ (K)")
    ax2.axhline(1933.0 + 6.20 * 105.0, color="#d62728", ls=":", lw=1.1, alpha=0.75, label="Superheat penalty threshold (2584 K)")
    ax2.set_ylim(2510, 2605)
    ax2.set_ylabel("Peak surface temperature $T_{\\max}$ (K)", color="#d62728")
    ax.grid(True, alpha=0.28)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.8, framealpha=0.9)
    ax.set_title("(b) Differentiable MHD Optimization Trajectory\n(Exact Reverse-Mode AD Through HARTMAX)", fontweight="bold")

    # (c) Programmed 4-electrode current waveforms I_1(t)..I_4(t)
    ax = axes[1, 0]
    t_s = npz["waveform_t_s"]
    w_opt = npz["waveform_opt_A"]
    colors_e = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]
    for k in range(4):
        ax.plot(t_s, w_opt[:, k], color=colors_e[k], lw=1.7, label=f"Electrode {k+1} ($\\phi={45+90*k}^\\circ$)")
    ax.plot(t_s, np.mean(w_opt, axis=1), "k--", lw=1.2, alpha=0.75, label="Per-electrode mean $I_{\\mathrm{tot}}/4$")
    ax.set_xlabel("Time $t$ (s)")
    ax.set_ylabel("Programmed DCEN supply current $I_k(t)$ (A)")
    ax.set_title("(c) JAX-Optimized 4-Channel Everlast 250EX\nStirring Waveform Recipe", fontweight="bold")
    ax.grid(True, alpha=0.28)
    ax.legend(loc="upper right", ncol=2, fontsize=7.5, framealpha=0.9)

    # (d) Multi-physics Pareto trade-off: Homogenization (%) vs Peak Superheat above Liquidus (K)
    ax = axes[1, 1]
    pts = [
        ("1arc_460A_static", "1-Arc 460 A Static\n(Severe Al boil risk)", "#d62728", "X", 115),
        ("4arc_lorentz_only", "4-Arc Lorentz Only", "#8c564b", "d", 80),
        ("4arc_marangoni_only", "4-Arc Marangoni Only", "#9467bd", "v", 80),
        ("4arc_oxygen_surfactant_rev", "4-Arc High-O$_2$ ($\\gamma_T>0$)", "#ff7f0e", "P", 95),
        ("4arc_equal_static", "4-Arc Equal Static", "#1f77b4", "s", 95),
        ("4arc_fig5i_rotary_1p2Hz", "4-Arc Fig. 5i Rotary", "#17becf", "o", 105),
        ("4arc_optimized_dual_waveform", "4-Arc JAX-Optimized\nChirped Rotary", "#2ca02c", "*", 185),
    ]
    for key, lbl, col, mk, sz in pts:
        r = reg[key]
        ax.scatter(r["T_peak_K"] - 1933.0, r["homogenization_pct"], c=col, marker=mk, s=sz, edgecolors="black", lw=0.8, zorder=5, label=lbl)
    ax.axvline(2792.0 - 1933.0, color="#d62728", ls="--", lw=1.2, alpha=0.75, label="Pure Al 1-atm boiling superheat (859 K)")
    ax.set_xlabel("Peak melt superheat $T_{\\max} - T_{\\mathrm{liq}}$ (K)")
    ax.set_ylabel("Solute homogenization $1 - \\sigma_c^2/\\sigma_0^2$ (%)")
    ax.set_title("(d) AlloyBot Mixing vs. Superheat Trade-Off\nAcross Physics Regimes", fontweight="bold")
    ax.grid(True, alpha=0.28)
    ax.legend(loc="upper left", fontsize=7.5, framealpha=0.92)

    out = FIG_DIR / "fig11_waveform_optimization.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  Wrote {out.name} ({out.stat().st_size/1024:.0f} KB)")


def make_fig12_sheath_pic_analysis():
    npz = np.load(RES_DIR / "sheath_pic_analysis.npz")
    summary = json.loads((RES_DIR / "sheath_pic_summary.json").read_text())
    scan = summary["current_scan_4arc"]
    comp = summary["comparison_460A"]

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.2), constrained_layout=True)

    # (a) Full terminal voltage budget V_tot = V_cath + V_col_3D + |V_anode| across I_tot
    ax = axes[0, 0]
    i_tot = [r["I_tot_A"] for r in scan]
    vc = [r["V_cathode_V"] for r in scan]
    vcol = [r["V_column_3D_V"] for r in scan]
    va = [abs(r["V_anode_V"]) for r in scan]
    vtot = [r["V_terminal_total_V"] for r in scan]
    ax.stackplot(
        i_tot, vc, vcol, va,
        labels=["Cathode sheath $V_{\\mathrm{cath}}$", "3D plasma column $V_{\\mathrm{col}}$", "Anode sheath $|V_{\\mathrm{anode}}|$"],
        colors=["#2b6cb0", "#ed8936", "#48bb78"], alpha=0.82,
    )
    ax.plot(i_tot, vtot, "ko-", lw=2.0, label="Total supply voltage $V_{\\mathrm{tot}}$")
    ax.axhspan(14.5, 19.5, color="gray", alpha=0.18, label="Typical TIG supply window (14.5–19.5 V)")
    ax.set_xlabel("Total 4-electrode current $I_{\\mathrm{tot}}$ (A)")
    ax.set_ylabel("Voltage drop (V)")
    ax.set_ylim(0, 23)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", fontsize=7.6, framealpha=0.9)
    ax.set_title("(a) Self-Consistent Electrode-to-Hearth\nVoltage Budget Across Current", fontweight="bold")

    # (b) Tungsten cathode tip temperature: 1-arc (460 A) vs AlloyBot 4-arc (4 x 115 A), doped La2O3-W vs pure W
    ax = axes[0, 1]
    t_tips = [r["T_cathode_tip_K"] for r in scan]
    # Pure tungsten (phi_W = 4.54 eV vs 2.68 eV doped La2O3-W): Richardson exponent scales T_tip by ~4.54/2.68
    from run_sheath_analysis import solve_cathode_anode_sheaths
    t_pure_4arc = [solve_cathode_anode_sheaths(r["I_tot_A"] / 4.0, r["V_column_3D_V"], phi_work_W_eV=4.54)["T_cathode_tip_K"] for r in scan]
    t_pure_1arc_460 = solve_cathode_anode_sheaths(460.0, comp["1arc_vertical_460A"]["V_column_3D_V"], phi_work_W_eV=4.54)["T_cathode_tip_K"]
    ax.plot(i_tot, t_tips, "o-", color="#2ca02c", lw=2.1, label="4-Arc 2% La$_2$O$_3$–W ($\\phi=2.68$ eV)")
    ax.plot(i_tot, t_pure_4arc, "s--", color="#1f77b4", lw=1.9, label="4-Arc Pure W ($\\phi=4.54$ eV)")
    t_1arc_460 = comp["1arc_vertical_460A"]["T_cathode_tip_K"]
    ax.scatter([460.0], [t_1arc_460], c="#2ca02c", edgecolors="black", marker="D", s=95, zorder=6, label=f"1-Arc 460 A La$_2$O$_3$–W ({t_1arc_460:.0f} K)")
    ax.scatter([460.0], [t_pure_1arc_460], c="#d62728", edgecolors="black", marker="X", s=135, zorder=7, label=f"1-Arc 460 A Pure W ({t_pure_1arc_460:.0f} K, melts!)")
    ax.axhline(3695.0, color="#d62728", ls=":", lw=1.6, label="Tungsten melting point (3695 K)")
    ax.set_xlabel("Total furnace current $I_{\\mathrm{tot}}$ (A)")
    ax.set_ylabel("Cathode tip temperature $T_{\\mathrm{tip}}$ (K)")
    ax.set_title("(b) Thermionic Cathode Thermal Load:\nDoped W & 4-Way Splitting Prevent W Spitting", fontweight="bold")
    ax.grid(True, alpha=0.28)
    ax.legend(loc="center right", fontsize=7.3, framealpha=0.9)

    # (c) 1D3V JAX-in-Cell electrostatic PIC sheath density & potential profiles
    ax = axes[1, 0]
    wd = npz["wall_dist_lambdaD"]
    ax.plot(wd, npz["ar_ni"], color="#1f77b4", lw=2.0, label=r"Ion density $n_i / n_0$ ($\mathrm{Ar}^+$)")
    ax.plot(wd, npz["ar_ne"], "--", color="#d62728", lw=2.0, label=r"Electron density $n_e / n_0$")
    ax2 = ax.twinx()
    ax2.plot(wd, npz["ar_phi"], "-.", color="#2ca02c", lw=2.0, label=r"Potential $e\Phi / k_B T_e$ (Ar)")
    ax2.plot(wd, npz["oblique_phi"], ":", color="#9467bd", lw=1.8, label=r"Chodura $32^\circ$ oblique-$B$ $e\Phi/k_B T_e$")
    ax.invert_xaxis()
    ax.set_xlabel(r"Distance from absorbing electrode $(L/2 - x) / \lambda_D$")
    ax.set_ylabel(r"Normalized density $n / n_0$")
    ax2.set_ylabel(r"Normalized potential $e\Phi / k_B T_e$", color="#2ca02c")
    ax.grid(True, alpha=0.25)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=7.5, framealpha=0.9)
    ax.set_title("(c) 1D3V JAX-in-Cell Kinetic Sheath:\nSpace-Charge Separation & Potential Fall", fontweight="bold")

    # (d) Supersonic Bohm ion acceleration u_i / c_s into electrode wall
    ax = axes[1, 1]
    ax.plot(wd, npz["unmag_ui"], color="#1f77b4", lw=2.0, label=r"Unmagnetized $m_i/m_e=400$ ($u_{i,x}/c_s$)")
    ax.plot(wd, npz["ar_ui"], "--", color="#2ca02c", lw=2.1, label=r"Argon mass $m_{\mathrm{Ar}}/m_e=73{,}350$ ($u_{i,x}/c_s$)")
    ax.plot(wd, npz["oblique_ui"], "-.", color="#9467bd", lw=1.9, label=r"$32^\circ$ Oblique-$B$ Chodura sheath ($u_{i,x}/c_s$)")
    ax.axhline(1.0, color="black", ls=":", lw=1.3, label=r"Sonic Bohm criterion $M = u_{i,x}/c_s = 1$")
    ax.invert_xaxis()
    ax.set_xlabel(r"Distance from absorbing electrode $(L/2 - x) / \lambda_D$")
    ax.set_ylabel(r"Ion normal Mach number $M_i = u_{i,x} / c_s$")
    ax.set_title("(d) Kinetic Verification of Bohm Criterion\nin Presheath-to-Sheath Transition", fontweight="bold")
    ax.grid(True, alpha=0.28)
    ax.legend(loc="upper left", fontsize=7.8, framealpha=0.9)

    out = FIG_DIR / "fig12_sheath_pic_analysis.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  Wrote {out.name} ({out.stat().st_size/1024:.0f} KB)")


def make_movie6_arc_coalescence():
    arc = np.load(RES_DIR / "self_consistent_arc.npz")
    xc = arc["xc"] * 1e3
    yc = arc["yc"] * 1e3
    tips = arc["4arc_equal_tips"] * 1e3

    # Combine 12 interpolated current-ramp frames (60 -> 600 A) + 24 rotary stirring frames = 36 smooth frames!
    scan_i = arc["scan_I_tot"]
    scan_t = arc["scan_T_mid"] * 1e-3
    scan_jz = arc["scan_Jz_anode"] * 1e-6
    scan_b = arc["scan_B_mid"] * 1e3
    scan_r = arc["scan_roots"] * 1e3

    rot_t = arc["rot_T_mid"] * 1e-3
    rot_jz = arc["rot_Jz_anode"] * 1e-6
    rot_b = arc["rot_B_mid"] * 1e3
    rot_r = arc["rot_roots"] * 1e3
    rot_ph = arc["rot_phases"]

    with tempfile.TemporaryDirectory() as tmp:
        frame_idx = 0
        # Part 1: 12 frames ramping 60 A -> 600 A
        s_interp = np.linspace(0, len(scan_i) - 1, 12)
        for s_val in s_interp:
            k0 = int(np.floor(s_val))
            k1 = min(k0 + 1, len(scan_i) - 1)
            w = s_val - k0
            itot = (1 - w) * scan_i[k0] + w * scan_i[k1]
            tm = (1 - w) * scan_t[k0] + w * scan_t[k1]
            jzm = (1 - w) * scan_jz[k0] + w * scan_jz[k1]
            bm = (1 - w) * scan_b[k0] + w * scan_b[k1]
            rm = (1 - w) * scan_r[k0] + w * scan_r[k1]

            fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10.2, 4.7), constrained_layout=True)
            im0 = ax0.pcolormesh(xc, yc, tm.T, shading="auto", cmap="magma", vmin=1.2, vmax=12.5)
            ax0.streamplot(xc, yc, bm[:, :, 0].T, bm[:, :, 1].T, color="#6cf0ff", density=0.85, linewidth=0.75)
            ax0.scatter(tips[:, 0], tips[:, 1], c="white", edgecolors="black", s=48, marker="^")
            ax0.scatter(rm[:, 0], rm[:, 1], c="#00ff88", edgecolors="black", s=42)
            ax0.set_aspect("equal"); ax0.set_xlim(-15.5, 15.5); ax0.set_ylim(-15.5, 15.5)
            ax0.set_title(f"Midplane Plasma $T$ & Self-$\\mathbf{{B}}$ (Ramp $I_{{\\mathrm{{tot}}}}={itot:.0f}$ A)")
            ax0.set_xlabel("$x$ (mm)"); ax0.set_ylabel("$y$ (mm)")
            fig.colorbar(im0, ax=ax0, shrink=0.82, label="$T$ ($10^3$ K)")

            im1 = ax1.pcolormesh(xc, yc, jzm.T, shading="auto", cmap="inferno", vmin=0.0, vmax=3.5)
            ax1.add_patch(plt.Circle((0, 0), 10.0, fill=False, ls="--", color="lime", lw=1.1))
            ax1.scatter(rm[:, 0], rm[:, 1], c="#00ff88", edgecolors="black", s=42, label=f"$r_{{\\mathrm{{root}}}}={np.mean(np.hypot(rm[:,0], rm[:,1])):.2f}$ mm")
            ax1.set_aspect("equal"); ax1.set_xlim(-15.5, 15.5); ax1.set_ylim(-15.5, 15.5)
            ax1.set_title("Anode Current Footprint $|J_z(x, y, 0)|$")
            ax1.set_xlabel("$x$ (mm)"); ax1.legend(loc="upper right", fontsize=8.0)
            fig.colorbar(im1, ax=ax1, shrink=0.82, label="$|J_z|$ ($\\mathrm{MA/m^2}$)")
            fig.savefig(Path(tmp) / f"frame_{frame_idx:03d}.png", dpi=110)
            plt.close(fig)
            frame_idx += 1

        # Part 2: 24 frames rotary stirring at 460 A
        for m in range(len(rot_ph)):
            deg = np.rad2deg(rot_ph[m])
            fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10.2, 4.7), constrained_layout=True)
            im0 = ax0.pcolormesh(xc, yc, rot_t[m].T, shading="auto", cmap="magma", vmin=1.2, vmax=12.5)
            ax0.streamplot(xc, yc, rot_b[m, :, :, 0].T, rot_b[m, :, :, 1].T, color="#6cf0ff", density=0.85, linewidth=0.75)
            ax0.scatter(tips[:, 0], tips[:, 1], c="white", edgecolors="black", s=48, marker="^")
            ax0.scatter(rot_r[m, :, 0], rot_r[m, :, 1], c="#00ff88", edgecolors="black", s=42)
            ax0.set_aspect("equal"); ax0.set_xlim(-15.5, 15.5); ax0.set_ylim(-15.5, 15.5)
            ax0.set_title(f"Rotary Stirring Mode (460 A, Phase $\\psi={deg:.0f}^\\circ$)")
            ax0.set_xlabel("$x$ (mm)"); ax0.set_ylabel("$y$ (mm)")
            fig.colorbar(im0, ax=ax0, shrink=0.82, label="$T$ ($10^3$ K)")

            im1 = ax1.pcolormesh(xc, yc, rot_jz[m].T, shading="auto", cmap="inferno", vmin=0.0, vmax=3.5)
            ax1.add_patch(plt.Circle((0, 0), 10.0, fill=False, ls="--", color="lime", lw=1.1))
            ax1.scatter(rot_r[m, :, 0], rot_r[m, :, 1], c="#00ff88", edgecolors="black", s=42)
            ax1.set_aspect("equal"); ax1.set_xlim(-15.5, 15.5); ax1.set_ylim(-15.5, 15.5)
            ax1.set_title("Orbiting Coalesced Anode Current $|J_z|$")
            ax1.set_xlabel("$x$ (mm)")
            fig.colorbar(im1, ax=ax1, shrink=0.82, label="$|J_z|$ ($\\mathrm{MA/m^2}$)")
            fig.savefig(Path(tmp) / f"frame_{frame_idx:03d}.png", dpi=110)
            plt.close(fig)
            frame_idx += 1

        encode_mp4_and_gif(
            str(Path(tmp) / "frame_%03d.png"),
            MOV_DIR / "movie6_arc_pinch_coalescence.mp4",
            MOV_DIR / "movie6_arc_pinch_coalescence.gif",
            fps=10,
        )


def make_movie7_hartmax_pool_mixing():
    npz = np.load(RES_DIR / "hartmax_stirring_optimization.npz")
    x_mm = npz["x_mm"]
    y_mm = npz["y_mm"]
    z_mm = npz["z_mm"]
    ny_mid = len(y_mm) // 2

    n_frames = npz["movie_opt_C"].shape[0]
    t_axis = np.linspace(0.0, 120 * 0.012 * 0.125, n_frames)

    with tempfile.TemporaryDirectory() as tmp:
        for f in range(n_frames):
            fig = plt.figure(figsize=(12.4, 6.2), constrained_layout=True)
            gs = fig.add_gridspec(2, 4, width_ratios=[1.0, 1.0, 1.0, 1.15])

            for col, (tag, title) in enumerate(
                [
                    ("static4", "4-Arc Static (4×115 A)"),
                    ("fig5i", "Fig. 5i Rotary ($m=1$)"),
                    ("opt", "JAX-Optimized Dual ($m=1+2$)"),
                ]
            ):
                c_f = npz[f"movie_{tag}_C"][f]
                t_f = npz[f"movie_{tag}_T"][f]
                u_f = npz[f"movie_{tag}_utop"][f] * 1e3

                ax_top = fig.add_subplot(gs[0, col])
                ax_top.pcolormesh(x_mm, y_mm, t_f[:, :, -1].T, shading="auto", cmap="inferno", vmin=1933, vmax=2650)
                if np.max(np.hypot(u_f[..., 0], u_f[..., 1])) > 0.5:
                    ax_top.quiver(x_mm[::2], y_mm[::2], u_f[::2, ::2, 0].T, u_f[::2, ::2, 1].T, color="#7df9ff", scale=420)
                ax_top.set_aspect("equal")
                ax_top.set_title(f"{title}\nSurface $T$ & Flow", fontsize=9.2, fontweight="bold")
                if col == 0:
                    ax_top.set_ylabel("$y$ (mm)")

                ax_bot = fig.add_subplot(gs[1, col])
                ax_bot.pcolormesh(x_mm, z_mm, c_f[:, ny_mid, :].T, shading="auto", cmap="viridis", vmin=0.0, vmax=0.50)
                ax_bot.set_title(f"Vertical Solute Slice ($\\sigma_c^2/\\sigma_0^2={npz[f'movie_{tag}_var'][f]:.3f}$)", fontsize=8.8)
                ax_bot.set_xlabel("$x$ (mm)")
                if col == 0:
                    ax_bot.set_ylabel("Depth $z$ (mm)")

            ax_curve = fig.add_subplot(gs[:, 3])
            for tag, lbl, col_l, ls in [
                ("static4", "4-Arc Static", "#1f77b4", "--"),
                ("fig5i", "Fig. 5i Rotary", "#ff7f0e", "-."),
                ("opt", "JAX-Optimized", "#2ca02c", "-"),
            ]:
                v_arr = npz[f"movie_{tag}_var"]
                ax_curve.plot(t_axis, v_arr, ls=ls, color=col_l, lw=1.3, alpha=0.35)
                ax_curve.plot(t_axis[: f + 1], v_arr[: f + 1], ls=ls, color=col_l, lw=2.4, label=lbl)
                ax_curve.scatter([t_axis[f]], [v_arr[f]], color=col_l, s=36, zorder=5)
            ax_curve.set_xlim(0, t_axis[-1])
            ax_curve.set_ylim(0.20, 1.03)
            ax_curve.set_xlabel("Stirring time (s, scaled)")
            ax_curve.set_ylabel(r"Solute variance $\sigma_c^2(t) / \sigma_c^2(0)$")
            ax_curve.set_title("3D HARTMAX Solute Homogenization", fontweight="bold")
            ax_curve.grid(True, alpha=0.28)
            ax_curve.legend(loc="upper right", fontsize=8.2)

            fig.savefig(Path(tmp) / f"frame_{f:03d}.png", dpi=105)
            plt.close(fig)

        encode_mp4_and_gif(
            str(Path(tmp) / "frame_%03d.png"),
            MOV_DIR / "movie7_hartmax_pool_mixing.mp4",
            MOV_DIR / "movie7_hartmax_pool_mixing.gif",
            fps=8,
        )


def main():
    print("Generating Phase 2 figures (Figs. 8-12) and compressed animations (Movies 6-7)...")
    make_fig8_self_consistent_arc()
    make_fig9_neutral_pressure_scan()
    make_fig10_hartmax_crucible_mhd()
    make_fig11_waveform_optimization()
    make_fig12_sheath_pic_analysis()
    make_movie6_arc_coalescence()
    make_movie7_hartmax_pool_mixing()
    print("All Phase 2 figures and movies generated cleanly.")


if __name__ == "__main__":
    main()
