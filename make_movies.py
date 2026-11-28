"""
Generate compressed MP4 and GitHub-embeddable GIF animations of:
  1. 3D electron trajectories (1-Arc Vertical vs. AlloyBot 4-Arc Equal vs. 4-Arc Cusp, B-only)
  2. 3D + top-down Ar+ ion electrostatic trapping (1-Arc Vertical vs. AlloyBot 4-Arc Equal, B+E)
  3. Rotating time-modulated 4-arc magnetic field (AlloyBot Fig. 5i clockwise MHD stirring wave)
"""
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

import subprocess
import tempfile
import shutil
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax import vmap
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from fields_alloybot import build_arc_configuration, ArcMagneticField

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RES_DIR = os.path.join(BASE_DIR, "results")
MOV_DIR = os.path.join(BASE_DIR, "movies")
os.makedirs(MOV_DIR, exist_ok=True)


def encode_mp4_and_gif(frame_pattern, mp4_path, gif_path, fps=20, gif_width=900):
    """Encode PNG frames to compact H.264 MP4 and optimized palette-based GIF via ffmpeg."""
    subprocess.run([
        "ffmpeg", "-y", "-framerate", str(fps), "-i", frame_pattern,
        "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "24", "-preset", "medium",
        "-movflags", "+faststart", mp4_path,
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    palette = os.path.join(os.path.dirname(frame_pattern), "palette.png")
    vf_scale = f"fps={min(fps, 15)},scale={gif_width}:-1:flags=lanczos"
    subprocess.run([
        "ffmpeg", "-y", "-framerate", str(fps), "-i", frame_pattern,
        "-vf", f"{vf_scale},palettegen=max_colors=128:stats_mode=diff", palette,
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run([
        "ffmpeg", "-y", "-framerate", str(fps), "-i", frame_pattern, "-i", palette,
        "-lavfi", f"{vf_scale} [x]; [x][1:v] paletteuse=dither=bayer:bayer_scale=3",
        gif_path,
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    mp4_kb = os.path.getsize(mp4_path) / 1024
    gif_kb = os.path.getsize(gif_path) / 1024
    print(f"  Encoded {os.path.basename(mp4_path)} ({mp4_kb:.0f} KB) & {os.path.basename(gif_path)} ({gif_kb:.0f} KB)")


def _draw_electrodes_3d(ax, meta):
    th = np.linspace(0, 2 * np.pi, 64)
    ax.plot(15 * np.cos(th), 15 * np.sin(th), np.zeros_like(th), color="#8b4513", lw=1.3, ls="--", alpha=0.6)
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
            ax.plot([s_mm[0], e_mm[0]], [s_mm[1], e_mm[1]], [s_mm[2], e_mm[2]], color="#f1c40f", lw=2.2, alpha=0.85)


def make_movie1_electrons(trajs):
    print("Rendering Movie 1: 3D Electron Orbits (1-Arc vs. AlloyBot 4-Arc vs. 4-Arc Cusp)...")
    cfgs = [
        ("1arc_vertical", "1-Arc Vertical (460 A)", "#1f77b4"),
        ("4arc_equal", "AlloyBot 4-Arc (4×115 A)", "#2ca02c"),
        ("4arc_cusp", "4-Arc Alt. Cusp (±115 A)", "#9467bd"),
    ]
    metas = {c: build_arc_configuration(c, total_current=460.0, bulk_voltage=0.0)[2] for c, _, _ in cfgs}
    arrs = {c: trajs[f"{c}_e_B"] * 1e3 for c, _, _ in cfgs}  # (64, 180, 3) mm
    times_ns = np.linspace(0, 350.0, 180)
    frame_indices = np.linspace(0, 179, 90, dtype=int)
    n_show = 28
    trail = 10

    tmp = tempfile.mkdtemp(prefix="mov1_")
    try:
        for f_idx, t_i in enumerate(frame_indices):
            fig = plt.figure(figsize=(13.5, 4.8), dpi=110)
            fig.patch.set_facecolor("white")
            az = 30.0 + 0.5 * f_idx
            for col, (cfg, title, clr) in enumerate(cfgs):
                ax = fig.add_subplot(1, 3, col + 1, projection="3d")
                _draw_electrodes_3d(ax, metas[cfg])
                pts = arrs[cfg]  # (64, 180, 3)
                # Compute live confined fraction across all 64 particles
                cur = pts[:, t_i, :]
                alive = (
                    np.all(np.isfinite(cur), axis=-1)
                    & (np.hypot(cur[:, 0], cur[:, 1]) < 14.95)
                    & (cur[:, 2] > 0.25)
                    & (cur[:, 2] < 17.95)
                )
                conf_pct = 100.0 * np.mean(alive)

                t0 = max(0, t_i - trail)
                for p in range(n_show):
                    seg = pts[p, t0:t_i + 1, :]
                    ok = np.all(np.isfinite(seg), axis=-1) & (np.hypot(seg[:, 0], seg[:, 1]) <= 15.2) & (seg[:, 2] >= 0.0) & (seg[:, 2] <= 18.2)
                    seg_v = seg[ok]
                    if len(seg_v) > 1:
                        ax.plot(seg_v[:, 0], seg_v[:, 1], seg_v[:, 2], color=clr, lw=1.1, alpha=0.55)
                live_show = alive[:n_show]
                if np.any(live_show):
                    ax.scatter(cur[:n_show][live_show, 0], cur[:n_show][live_show, 1], cur[:n_show][live_show, 2],
                               c=clr, edgecolors="black", lw=0.4, s=26, zorder=8)
                ax.set_title(f"{title}\nConfined: {conf_pct:4.0f}%", fontsize=10.5, fontweight="bold")
                ax.set_xlim(-15, 15); ax.set_ylim(-15, 15); ax.set_zlim(0, 18)
                ax.set_xlabel("$x$ (mm)", fontsize=8); ax.set_ylabel("$y$ (mm)", fontsize=8); ax.set_zlabel("$z$ (mm)", fontsize=8)
                ax.view_init(elev=23, azim=az)

            fig.suptitle(f"Full-Orbit 1.5 eV Electron Confinement (B-only)   |   t = {times_ns[t_i]:5.1f} ns",
                         fontsize=12.5, fontweight="bold", y=0.98)
            fig.tight_layout(rect=[0, 0, 1, 0.93])
            fig.savefig(os.path.join(tmp, f"frame_{f_idx:04d}.png"))
            plt.close(fig)

        encode_mp4_and_gif(
            os.path.join(tmp, "frame_%04d.png"),
            os.path.join(MOV_DIR, "movie1_electron_orbits.mp4"),
            os.path.join(MOV_DIR, "movie1_electron_orbits.gif"),
            fps=18, gif_width=920,
        )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def make_movie2_ions(trajs):
    print("Rendering Movie 2: Ar+ Ion Electrostatic Trapping (1-Arc vs. AlloyBot 4-Arc, B+E)...")
    cfgs = [
        ("1arc_vertical", "1-Arc Vertical (460 A, 4 V)", "#1f77b4"),
        ("4arc_equal", "AlloyBot 4-Arc Equal (4×115 A, 4 V)", "#2ca02c"),
    ]
    metas = {c: build_arc_configuration(c, total_current=460.0, bulk_voltage=4.0)[2] for c, _, _ in cfgs}
    arrs = {c: trajs[f"{c}_i_BE"] * 1e3 for c, _, _ in cfgs}
    times_us = np.linspace(0, 15.0, 180)
    frame_indices = np.linspace(0, 179, 90, dtype=int)
    n_show = 40
    trail = 14

    tmp = tempfile.mkdtemp(prefix="mov2_")
    try:
        for f_idx, t_i in enumerate(frame_indices):
            fig = plt.figure(figsize=(11.5, 5.2), dpi=110)
            fig.patch.set_facecolor("white")
            az = 35.0 + 0.4 * f_idx
            for col, (cfg, title, clr) in enumerate(cfgs):
                ax = fig.add_subplot(1, 2, col + 1, projection="3d")
                _draw_electrodes_3d(ax, metas[cfg])
                pts = arrs[cfg]
                cur = pts[:, t_i, :]
                alive = (
                    np.all(np.isfinite(cur), axis=-1)
                    & (np.hypot(cur[:, 0], cur[:, 1]) < 14.95)
                    & (cur[:, 2] > 0.25)
                    & (cur[:, 2] < 17.95)
                )
                conf_pct = 100.0 * np.mean(alive)

                t0 = max(0, t_i - trail)
                for p in range(n_show):
                    seg = pts[p, t0:t_i + 1, :]
                    ok = np.all(np.isfinite(seg), axis=-1) & (np.hypot(seg[:, 0], seg[:, 1]) <= 15.2) & (seg[:, 2] >= 0.0) & (seg[:, 2] <= 18.2)
                    seg_v = seg[ok]
                    if len(seg_v) > 1:
                        ax.plot(seg_v[:, 0], seg_v[:, 1], seg_v[:, 2], color=clr, lw=1.0, alpha=0.5)
                live_show = alive[:n_show]
                if np.any(live_show):
                    ax.scatter(cur[:n_show][live_show, 0], cur[:n_show][live_show, 1], cur[:n_show][live_show, 2],
                               c="#ff5500", edgecolors="black", lw=0.4, s=30, zorder=8)
                ax.set_title(f"{title}\n$\\mathrm{{Ar}}^+$ Retained: {conf_pct:4.0f}%", fontsize=11, fontweight="bold")
                ax.set_xlim(-15, 15); ax.set_ylim(-15, 15); ax.set_zlim(0, 18)
                ax.set_xlabel("$x$ (mm)", fontsize=8.5); ax.set_ylabel("$y$ (mm)", fontsize=8.5); ax.set_zlabel("$z$ (mm)", fontsize=8.5)
                ax.view_init(elev=25, azim=az)

            fig.suptitle(f"Full-Orbit 1.0 eV $\\mathrm{{Ar}}^+$ Ion Confinement (B + E)   |   t = {times_us[t_i]:4.2f} $\\mu$s",
                         fontsize=12.5, fontweight="bold", y=0.98)
            fig.tight_layout(rect=[0, 0, 1, 0.93])
            fig.savefig(os.path.join(tmp, f"frame_{f_idx:04d}.png"))
            plt.close(fig)

        encode_mp4_and_gif(
            os.path.join(tmp, "frame_%04d.png"),
            os.path.join(MOV_DIR, "movie2_ion_trapping.mp4"),
            os.path.join(MOV_DIR, "movie2_ion_trapping.gif"),
            fps=18, gif_width=880,
        )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def make_movie3_modulated_stirring():
    print("Rendering Movie 3: AlloyBot Fig. 5i Time-Modulated Rotating Current MHD Stirring Field...")
    nxy = 75
    lim = 0.015
    gx = np.linspace(-lim, lim, nxy)
    gy = np.linspace(-lim, lim, nxy)
    XX, YY = np.meshgrid(gx, gy, indexing="xy")
    pts_xy = jnp.asarray(np.stack([XX, YY, np.full_like(XX, 0.004)], axis=-1).reshape(-1, 3))

    theta = np.deg2rad(32.0)
    phis = [np.pi / 4 + k * np.pi / 2 for k in range(4)]
    r_att, d_arc, L_shaft, L_ret = 0.003, 0.0095, 0.10, 0.10
    a_arc, a_cond = 0.0015, 0.0020

    # Pre-build segment geometry (starts, ends, radii)
    starts = [np.array([0.0, 0.0, -L_ret])]
    ends = [np.array([0.0, 0.0, 0.0])]
    radii = [a_cond]
    tips = []
    for phi in phis:
        u_rad = np.array([np.cos(phi), np.sin(phi), 0.0])
        u_axis = np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)])
        p_att = r_att * u_rad
        p_tip = p_att + d_arc * u_axis
        p_top = p_tip + L_shaft * u_axis
        starts.extend([np.zeros(3), p_att, p_tip])
        ends.extend([p_att, p_tip, p_top])
        radii.extend([a_cond, a_arc, a_cond])
        tips.append(p_tip * 1e3)
    tips = np.asarray(tips)

    n_frames = 72
    phases = np.linspace(0, 2 * np.pi, n_frames, endpoint=False)
    tmp = tempfile.mkdtemp(prefix="mov3_")
    try:
        for f_idx, ph in enumerate(phases):
            # Clockwise rotating wave matching Fig. 5i (20 A base, 50 A peak -> 35 + 15 cos(phi_k + ph))
            # Scaled to 460 A total (mean 115 A, amplitude 50 A -> 65 A to 165 A)
            I_elec = [115.0 + 50.0 * np.cos(phi + ph) for phi in phis]
            I_net = sum(I_elec)
            seg_I = [I_net]
            for Ik in I_elec:
                seg_I.extend([Ik, Ik, Ik])
            bf = ArcMagneticField(starts, ends, seg_I, radii, name="rotating")
            B_xy = np.asarray(vmap(bf.B)(pts_xy)).reshape(nxy, nxy, 3) * 1e3
            Bmag = np.linalg.norm(B_xy, axis=-1)

            # Locate magnetic null inside r < 6 mm
            inner = (XX**2 + YY**2) < 0.006**2
            idx_min = np.argmin(np.where(inner, Bmag, 1e9))
            ix, iy = np.unravel_index(idx_min, Bmag.shape)
            null_x, null_y = XX[ix, iy] * 1e3, YY[ix, iy] * 1e3

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.9), dpi=110,
                                           gridspec_kw={"width_ratios": [1.35, 1.0]})
            fig.patch.set_facecolor("white")

            im = ax1.pcolormesh(XX * 1e3, YY * 1e3, Bmag, shading="auto", cmap="inferno", vmin=0, vmax=22)
            ax1.streamplot(gx * 1e3, gy * 1e3, B_xy[..., 0], B_xy[..., 1], color="#5ef2ff", density=1.05, linewidth=0.75, arrowsize=0.8)
            ax1.add_patch(plt.Circle((0, 0), 10.0, fill=False, ls="--", color="#7CFC00", lw=1.2))
            # Scale electrode marker size by current
            sizes = [35 + 1.1 * (Ik - 65) for Ik in I_elec]
            ax1.scatter(tips[:, 0], tips[:, 1], s=sizes, c="white", edgecolors="black", lw=1.2, zorder=6)
            for k in range(4):
                ax1.text(tips[k, 0] * 1.42, tips[k, 1] * 1.35, f"{I_elec[k]:.0f} A",
                         color="white", fontsize=8.8, fontweight="bold", ha="center", va="center",
                         bbox=dict(boxstyle="round,pad=0.18", fc="black", alpha=0.55, ec="none"))
            ax1.scatter([null_x], [null_y], marker="x", s=70, c="#7CFC00", lw=2.2, zorder=7, label="Magnetic null")
            ax1.set_aspect("equal")
            ax1.set_xlim(-15, 15); ax1.set_ylim(-15, 15)
            ax1.set_xlabel("$x$ (mm)"); ax1.set_ylabel("$y$ (mm)")
            ax1.set_title("Midplane $|\\mathbf{B}|$ ($z = 4$ mm) & Field Lines", fontweight="bold")
            cbar = fig.colorbar(im, ax=ax1, shrink=0.88)
            cbar.set_label("$|\\mathbf{B}|$ (mT)")

            # Right panel: current waveform on each electrode
            labels = ["NE (45°)", "NW (135°)", "SW (225°)", "SE (315°)"]
            colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
            bars = ax2.bar(labels, I_elec, color=colors, edgecolor="black", lw=0.8)
            ax2.axhline(115.0, color="gray", ls="--", lw=1.1, label="Mean (115 A)")
            for b, v in zip(bars, I_elec):
                ax2.text(b.get_x() + b.get_width() / 2, v + 4, f"{v:.0f} A", ha="center", va="bottom", fontsize=9, fontweight="bold")
            ax2.set_ylim(0, 195)
            ax2.set_ylabel("Electrode Current $I_k$ (A)")
            ax2.set_title(f"Clockwise Current Modulation  ($\\omega t = {np.rad2deg(ph):3.0f}^\\circ$)", fontweight="bold")
            ax2.grid(axis="y", alpha=0.3)
            ax2.legend(loc="upper right")

            fig.suptitle("AlloyBot Time-Modulated MHD Stirring Mode (Fig. 5i): Orbiting Magnetic Null & Lorentz Torque",
                         fontsize=12.2, fontweight="bold", y=0.98)
            fig.tight_layout(rect=[0, 0, 1, 0.93])
            fig.savefig(os.path.join(tmp, f"frame_{f_idx:04d}.png"))
            plt.close(fig)

        encode_mp4_and_gif(
            os.path.join(tmp, "frame_%04d.png"),
            os.path.join(MOV_DIR, "movie3_modulated_stirring.mp4"),
            os.path.join(MOV_DIR, "movie3_modulated_stirring.gif"),
            fps=18, gif_width=900,
        )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    trajs = np.load(os.path.join(RES_DIR, "movie_trajectories.npz"))
    make_movie1_electrons(trajs)
    make_movie2_ions(trajs)
    make_movie3_modulated_stirring()
    print("All movies rendered and encoded to", MOV_DIR)


if __name__ == "__main__":
    main()
