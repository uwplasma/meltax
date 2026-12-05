"""Furnace and edge-case tables from results/arc (maps .npz and .json); writes results/arc/furnace.md and fig_<run>.png.

Per run: voltage, anode current and heat (electron, conduction, radiation), the fractions of anode current and heat within
9.5 mm of the z axis (the small button), peak anode current density, heat flux, pressure and shear, and the current
centroid per electrode sector. Figures: anode current density, total heat flux, pressure, shear magnitude, and the top
view of the emission (integral of the net emission along z).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

RES, BUTTON = Path(os.environ.get("ARC_RES", "results/arc")), 9.5e-3


def measures(stem):
    s = json.loads((RES / f"{stem}.json").read_text())["scalars"]
    d = np.load(RES / f"{stem}.npz")
    X, Y = np.meshgrid(d["x"], d["y"], indexing="ij")
    area = np.outer(np.gradient(d["x"]), np.gradient(d["y"]))
    inside = np.hypot(X, Y) < BUTTON
    m = lambda k: d[f"{k}_mean"] if f"{k}_mean" in d else d[k]  # time mean when the run is time-accurate
    jz = np.abs(m("anode_jz"))
    parts = [float(np.sum(m(f"anode_q_{k}") * area)) for k in ("electron", "conduction", "radiation")]
    q = m("anode_q_electron") + m("anode_q_conduction") + d["anode_q_radiation"]  # radiation map: last instant only
    out = dict(stem=stem, currents="/".join(f"{c:g}" for c in s["config"]["currents"]), heat=sum(parts), parts=parts,
               f_heat=float(np.sum(q * area * inside) / np.sum(q * area)), f_current=float(np.sum(jz * area * inside) / np.sum(jz * area)),
               conv=s.get("convergence", {}), mon=s.get("statistics", {}).get("monitors", {}), n=len(s["config"]["currents"]))
    return out, d, s


def stat(mon, key, n, scale=1.0, fmt=".1f"):
    """Per-electrode 'mean +- rms' joined by '/', from statistics.monitors; '-' when the run has no statistics."""
    cells = [mon.get(f"{key}_{k}") for k in range(n)]
    if not all(cells):
        return "-"
    return " / ".join(f"{scale * c['mean']:{fmt}} ± {abs(scale) * c['rms']:{fmt}}" for c in cells)


def figure(stem, d, s):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    q = d["anode_q_electron"] + d["anode_q_conduction"] + d["anode_q_radiation"]
    panels = [("anode |j_z| (MA/m^2)", np.abs(d["anode_jz"]) / 1e6), ("anode heat flux (MW/m^2)", q / 1e6),
              ("anode pressure (Pa)", d["anode_pressure"]), ("anode shear (Pa)", np.hypot(*d["anode_shear"])),
              ("top view, integral of eps_N dz (W/m^2/sr)", d["emission_top_view"])]
    fig, axs = plt.subplots(1, 5, figsize=(22, 4.4))
    ext = [d["x"][0] * 1e3, d["x"][-1] * 1e3, d["y"][0] * 1e3, d["y"][-1] * 1e3]
    for ax, (title, f) in zip(axs, panels):
        im = ax.imshow(f.T, origin="lower", extent=ext, cmap="inferno")
        ax.add_patch(plt.Circle((0, 0), BUTTON * 1e3, fill=False, color="c", lw=0.8))
        for t in s["config"]["tips"]:
            ax.plot(t[0] * 1e3, t[1] * 1e3, "c+")
        ax.set(title=title, xlabel="x (mm)", ylabel="y (mm)", xlim=(-12, 12), ylim=(-12, 12))
        fig.colorbar(im, ax=ax, shrink=0.8)
    fig.suptitle(f"{stem}: currents {s['config']['currents']} A (+: tips; circle: 9.5 mm)")
    fig.tight_layout()
    fig.savefig(RES / f"fig_{stem}.png", dpi=90)
    plt.close(fig)


def table(stems, title, w):
    w(f"\n## {title}\n")
    w("Per electrode, mean ± rms over the second half of the time-accurate record (`statistics.monitors`); period = 1 / `peak_hz` of each "
      "electrode voltage. Anode heat and fractions from the time-mean maps (radiation map: last instant).\n")
    w("| run | currents (A) | status | V per electrode | downward speed on the rod axis (m/s) | tip pressure (Pa) | anode heat (W) | electron / conduction / radiation (W) | "
      "current within 9.5 mm | heat within 9.5 mm | period (ms) | peak_hz |")
    w("|" + "---|" * 12)
    rows = []
    for stem in stems:
        if not (RES / f"{stem}.json").exists():
            w(f"| {stem} | not run |" + " |" * 10)
            continue
        if not (RES / f"{stem}.npz").exists():
            c = json.loads((RES / f"{stem}.json").read_text())["scalars"].get("convergence", {})
            w(f"| {stem} | | diverged (no maps), Mach {c.get('max_mach', float('nan')):.2f} |" + " |" * 9)
            continue
        m, d, s = measures(stem)
        rows.append(m)
        if "--figures" in sys.argv:
            figure(stem, d, s)
        c, mon, n = m["conv"], m["mon"], m["n"]
        status = ("converged" if c.get("converged") else "NOT converged") + (", update cap" if c.get("at_update_cap") else "") + f", Mach {c.get('max_mach', float('nan')):.2f}"
        hz = [mon.get(f"volts_{k}", {}).get("peak_hz", float("nan")) for k in range(n)]
        w(f"| {stem} | {m['currents']} | {status} | {stat(mon, 'volts', n)} | {stat(mon, 'jet', n, -1.0, '.0f')} | {stat(mon, 'p_tip', n, 1.0, '.0f')} | "
          f"{m['heat']:.0f} | {' / '.join(f'{x:.0f}' for x in m['parts'])} | {m['f_current']:.3f} | {m['f_heat']:.3f} | "
          f"{' / '.join(f'{1e3 / h:.2f}' for h in hz)} | {' / '.join(f'{h:.0f}' for h in hz)} |")
    return rows


def record_stats(hist, chunk, em_every=25):
    """Mean, rms and spectral peak of the electrode-0 and axis voltages over the second half of a driver history (as arc.statistics)."""
    win = hist[len(hist) // 2:]
    t = np.cumsum([r["dt"] for r in hist])[len(hist) // 2:] * chunk * em_every
    out = {}
    for k in ("volts", "volts_0", "u_max", "t_max"):
        v = np.array([r.get(k, r["volts"]) for r in win])  # older driver runs record the axis voltage only
        tt = np.linspace(t[0], t[-1], len(t))
        p = np.abs(np.fft.rfft(np.interp(tt, t, v) - v.mean())) ** 2
        out[k] = (v.mean(), v.std(), np.fft.rfftfreq(len(tt), tt[1] - tt[0])[1 + np.argmax(p[1:])])
    return out, t[-1] - t[0], len(hist) * chunk


def grid_table(w, stab):
    """Oscillation period and voltage swing against the grid and the current (four 115 A arcs unless stated)."""
    w("\n## Oscillation against grid and current\n")
    w("Driver runs (robustness directory, `hist` every 5 updates) and production runs; second half of each record. "
      "Swing = rms of the electrode-0 voltage.\n")
    w("| run | grid (mm) | current per arc (A) | updates | record used (ms) | V0 mean ± rms (V) | period from V0 (ms) | u_max mean ± rms (m/s) | T_max mean (kK) |")
    w("|---|---|---|---|---|---|---|---|---|")
    for name, grid, cur in (("v_base", 0.4, 115), ("v_fine250", 0.25, 115), ("v_g200", 0.2, 115), ("v_g150", 0.15, 115), ("v_i80", 0.4, 80)):
        f = stab / f"{name}.json"
        if not f.exists():
            continue
        j = json.loads(f.read_text())
        st, span, ups = record_stats(j["hist"], 5)
        v, u, T = st["volts_0"], st["u_max"], st["t_max"]
        w(f"| {name} | {grid} | {cur} | {ups} | {1e3 * span:.2f} | {v[0]:.2f} ± {v[1]:.2f} | {1e3 / v[2]:.2f} | {u[0]:.0f} ± {u[1]:.0f} | {T[0] / 1e3:.1f} |")
    for stem, grid, cur in (("alloybot_4x115_200um_t_anode2500", 0.2, 115), ("alloybot_4x115_100um", 0.1, 115),
                            ("alloybot_4x115_140um_t_anode2500", 0.14, 115), ("alloybot_3x115_200um", 0.2, 115)):
        f = RES / f"{stem}.json"
        if not f.exists():
            continue
        s = json.loads(f.read_text())["scalars"]
        mon, c = s["statistics"]["monitors"], s["convergence"]
        w(f"| {stem}{'' if c['converged'] else ' (NOT converged)'} | {grid} | {cur} | {c['field_updates']} | - | {mon['volts_0']['mean']:.2f} ± {mon['volts_0']['rms']:.2f} | "
          f"{1e3 / mon['volts_0']['peak_hz']:.2f} | {mon['u_max']['mean']:.0f} ± {mon['u_max']['rms']:.0f} | {mon['t_max']['mean'] / 1e3:.1f} |")


def thrust_table(w):
    """Split-arc thrust: sum over the four arcs of the axial momentum flux rho u_z^2 (per electrode sector) against one arc of the total current."""
    one, cases = RES / "single460_200um.json", [s for s in ("alloybot_4x115_200um_t_anode2500", "alloybot_4x115_200um_tilt25", "alloybot_4x115_200um_tilt45",
                                                            "alloybot_4x115_200um_tilt21.8", "alloybot_4x115_200um_tilt0") if (RES / f"{s}.json").exists()]
    if not one.exists() or not cases:
        return
    e1 = json.loads(one.read_text())["scalars"]["electrodes"][0]
    w("\n## Split-arc thrust: four 115 A arcs against one 460 A arc\n")
    w("Total axial momentum flux through horizontal planes at 25/50/75 % of the gap (last instant of each run: the time-accurate "
      "statistics do not include it). Prediction (1/N) cos(tilt), 0.20 at N = 4, 35 deg.\n")
    w("| run | tilt (deg) | ratio at 25 % | 50 % | 75 % | (1/N) cos(tilt) |\n|---|---|---|---|---|---|")
    for stem in cases:
        s = json.loads((RES / f"{stem}.json").read_text())["scalars"]
        tilt = float(stem.split("tilt")[1]) if "tilt" in stem else 35.0  # run_arc default 35 deg
        r = [sum(e[f"momentum_flux_{x}"] for e in s["electrodes"]) / e1[f"momentum_flux_{x}"] for x in (0.25, 0.5, 0.75)]
        w(f"| {stem} | {tilt:g} | {r[0]:.2f} | {r[1]:.2f} | {r[2]:.2f} | {0.25 * np.cos(np.radians(tilt)):.2f} |")
    flux = ", ".join("%.1f" % (1e3 * e1["momentum_flux_%g" % x]) for x in (0.25, 0.5, 0.75))
    w(f"\nOne 460 A arc: {flux} mN at 25/50/75 %.")


if __name__ == "__main__":
    out = []
    w = out.append
    w("# Furnace cases and edge cases (generated by scripts/arc_furnace.py)")
    stems = sorted(f.stem for f in RES.glob("*.json") if f.stem.startswith("alloybot"))
    table([s for s in stems if s.startswith("alloybot")], "Furnace cases (time-accurate)", w)
    grid_table(w, Path(os.environ.get("ARC_STAB", RES / "stab")))
    thrust_table(w)
    text = "\n".join(out) + "\n"
    (RES / "furnace.md").write_text(text)
    print(text)
