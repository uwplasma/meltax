"""Melt-pool results for results/pool/: python run_pool.py {balance,verify,case NAME [n],scaling NAME n,list}."""
import json
import sys
import time
from pathlib import Path

import jax.numpy as jnp
import numpy as np
from scipy.optimize import brentq
from scipy.special import erf

from alloybot import metal as M
from alloybot import pool as P

OUT = Path(__file__).parent / "results" / "pool"
BUTTONS = {"3.4cm3": (9.5e-3, 12.0e-3), "25cm3": (25.0e-3, 12.7e-3)}  # radius, height of the equivalent cylinder
PHOTO = jnp.array([20.0, 50.0, 40.0, 30.0])  # A at 45, 135, 225, 315 deg in Fig. 5i of the AlloyBot preprint


def rotating(period, scale=1.0):
    """The published pattern stepped clockwise once per quarter period."""
    return lambda t: scale * PHOTO[(jnp.arange(4) + jnp.floor(4 * t / period).astype(int)) % 4]


HOT = {"h_contact": 1e4}  # 460 A on 3.4 cm3 boils in the balance below about 1e4 W/m2K, outside the model
CASES = {  # button, electrodes, currents(t), property overrides
    "steady_4x115": ("3.4cm3", 4, lambda t: jnp.full(4, 115.0), {}),
    "steady_4x115_h1e4": ("3.4cm3", 4, lambda t: jnp.full(4, 115.0), HOT),
    "single_460_h1e4": ("3.4cm3", 1, lambda t: jnp.full(1, 460.0), HOT),
    "scaled_T1_h1e4": ("3.4cm3", 4, rotating(1.0, 460.0 / 140.0), HOT),
    "steady_4x35": ("3.4cm3", 4, lambda t: jnp.full(4, 35.0), {}),
    "photo_T0.2": ("3.4cm3", 4, rotating(0.2), {}),
    "photo_T1": ("3.4cm3", 4, rotating(1.0), {}),
    "photo_T5": ("3.4cm3", 4, rotating(5.0), {}),
    "large_4x115": ("25cm3", 4, lambda t: jnp.full(4, 115.0), {}),
    "large_4x115_h1e4": ("25cm3", 4, lambda t: jnp.full(4, 115.0), HOT),
}


def balance():
    """Skull thickness and surface temperature of the 1-D balance over volume and contact conductance."""
    rows = []
    for vol in (1e-6, 3.4e-6, 10e-6, 25e-6, 50e-6):
        H = min(12.4e-3, (4 * vol / (3 * np.pi)) ** (1 / 3) * 1.3)  # puddle height saturates at twice the capillary length
        R = np.sqrt(vol / (np.pi * H))
        for hc in (375.0, 1e3, 3e3, 1e4, 3e4):
            for nu in (1.0, np.inf):
                b = P.heat_balance(R, H, 460.0, nusselt=nu, h_contact=hc)
                rows.append(dict(volume_cm3=vol * 1e6, R_mm=R * 1e3, H_mm=H * 1e3, h_contact=hc, liquid="conducting" if nu == 1 else "mixed",
                                 **{k: x if isinstance(x, bool) else float(x) for k, x in b.items()}))
    (OUT / "balance.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        print("%5.1f cm3 h=%7.0f %-10s melt=%.2f skull=%5.2f mm Tsurf=%s Pin=%4.0f W Prad=%4.0f W" % (
            r["volume_cm3"], r["h_contact"], r["liquid"], r["melt_fraction"], r["skull"] * 1e3, "boils " if r["boils"] else "%5.0f K" % r["T_surface"], r["P_in"], r["P_rad"]))


def verify():
    """Errors against closed-form answers at several resolutions."""
    out = {}
    k, cp, L, Tm, Th, H = 30.0, 800.0, 2.9e5, 1900.0, 2300.0, 0.01
    lam = brentq(lambda x: x * np.exp(x**2) * erf(x) - cp * (Th - Tm) / L / np.sqrt(np.pi), 1e-3, 5)
    exact = 2 * lam * np.sqrt(k / (M.V["rho"] * cp) * 2.0)
    for nz in (20, 40, 80):
        pool = P.Pool(4 * H / nz, H, P.electrodes(H, n=1), lambda t: jnp.zeros(1), n=4, margin=0.5, flow=False, T_sol=Tm, T_liq=Tm + 1, k_300=k, k_sol=k,
                      k_liq=k, cp_sol=cp, cp_liq=cp, latent=L, emissivity=0.0, h_contact=1e12, T_water=Th)
        s = pool.run(pool.init(Tm - 1e-3), 2.0)
        out[f"stefan_nz{nz}"] = float((pool.thermo(s["h"])[1][0, 0] * pool.d[2]).sum()) / exact - 1
    for n in (32, 64, 128):
        d, xf, xc = (1.0 / n, 1.0 / n, 1.0), np.arange(n + 1) / n - 0.5, (np.arange(n) + 0.5) / n - 0.5
        mask = (np.abs(xf)[:, None] < 0.5) * 1.0
        uf = (jnp.asarray(np.broadcast_to(-2 * np.pi * xc[None, :, None], (n + 1, n, 4)) * mask[:, :, None]),
              jnp.asarray(np.broadcast_to(2 * np.pi * xc[:, None, None], (n, n + 1, 4)) * mask.T[:, :, None]), jnp.zeros((n, n, 5)))
        X, Y = np.meshgrid(xc, xc, indexing="ij")
        c0 = jnp.asarray(np.broadcast_to(np.exp(-((X - 0.2) ** 2 + Y**2) / (2 * 0.07**2))[..., None], (n, n, 4)))
        steps, c = int(np.ceil(1.0 / (0.3 * d[0] / np.pi))), c0
        for _ in range(steps):
            c = P.ssprk3(lambda q, dt: q - dt * P.advect(q, uf, d), c, 1.0 / steps)
        out[f"rotation_variance_n{n}"] = float(jnp.var(c) / jnp.var(c0))
    for n in (24, 48):
        pool = P.Pool(6.0, 1.0, P.electrodes(1.0, n=1), lambda t: jnp.zeros(1), n=n, margin=0.5, frozen=True, T_sol=-11.0, T_liq=-10.0, rho=1.0, mu=1.0,
                      beta=0.0, dgamma_dT=-1.0, k_300=1e-3, k_sol=1e-3, k_liq=1e-3, cp_sol=1.0, cp_liq=1.0, latent=1.0, emissivity=0.0)
        s = pool.init()
        s["h"] = pool.enthalpy(jnp.asarray(pool.g["X"]))
        s = pool.run(s, 3.0)
        z, u = pool.g["z"], np.asarray(s["U"][0, n // 2 - 1 : n // 2 + 1, n // 2 - 1 : n // 2 + 1].mean((0, 1)))
        out[f"birikh_maxerr_n{n}"] = float(np.abs(u + (3 * z**2 - 2 * z) / 4).max())
    sys.path.insert(0, str(Path(__file__).parent / "tests"))
    from test_pool import ampere_error

    for n in (24, 48, 72):
        out[f"ampere_relerr_n{n}"] = float(ampere_error(n)[1])
    (OUT / "verification.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def profile(pool, s):
    """Velocities, surface temperature drop, melt depths and skull of a state, for the scaling tables."""
    T, f = (np.asarray(a) for a in pool.thermo(s["h"]))
    g, dz, liq = pool.g, np.asarray(pool.d[2]), np.asarray(pool.thermo(s["h"])[1]) > 0.99
    r, speed = np.hypot(g["X"], g["Y"])[..., 0], np.sqrt((np.asarray(s["U"]) ** 2).sum(0))
    ring = lambda lo, hi: (r >= lo * g["R"]) & (r < hi * g["R"])
    depth, Ts = (f * dz).sum(-1), T[..., -1]
    return dict(u_peak=float((speed * liq).max()), u_rms=float(np.sqrt((speed**2)[liq].mean())) if liq.any() else 0.0,
                u_surface=float((speed[..., -1] * liq[..., -1]).max()), T_centre=float(Ts[ring(0, 0.15)].mean()), T_edge=float(Ts[ring(0.8, 0.95)].mean()),
                T_surface_max=float(Ts[r < g["R"]].max()), depth_centre_mm=float(depth[ring(0, 0.15)].mean() * 1e3),
                depth_midradius_mm=float(depth[ring(0.45, 0.55)].mean() * 1e3), skull_mean_mm=float(((1 - f) * np.asarray(pool.metal) * dz).sum() / np.asarray(pool.metal)[..., 0].sum() * 1e3),
                melt_fraction=float((f * dz).sum() / (np.asarray(pool.metal) * dz).sum()), q_peak=float(np.asarray(pool.fluxes(pool.thermo(s["h"])[0], pool.conductivity(*pool.thermo(s["h"])), s["t"])[0]).max()))


def simulate(name, button, nel, cur, n=32, t_melt=20.0, t_mix=10.0, T0=300.0, save=True, **kw):
    """Run for t_melt seconds, then follow a tracer that starts in the lower half of the liquid for t_mix."""
    R, H = BUTTONS[button]
    t0 = time.time()
    pool = P.Pool(R, H, P.electrodes(H, n=nel), cur, n=n, **kw)
    log = []
    s = pool.run(pool.init(T0), t_melt, log=log)
    f = np.asarray(pool.thermo(s["h"])[1])
    zmid = float(np.median(pool.g["Z"][f > 0.99])) if (f > 0.99).any() else 0.0
    s["c"] = jnp.asarray(((pool.g["Z"] < zmid) & (f > 0.99)) * 1.0)
    mix = [pool.diagnose(s)]
    s = pool.run(s, t_mix, chunk=50, log=mix)
    T, f = pool.thermo(s["h"])
    _, (lor, buo, mar) = pool.force(T, f, s["t"])
    liq, top = np.asarray(f) > 0.99, np.asarray(f[..., -1]) > 0.99
    Ts, dA = np.asarray(T[..., -1]), pool.d[0] * pool.d[1]
    cov = np.array([m["cov"] for m in mix]) / max(mix[0]["cov"], 1e-30)
    tm = np.array([m["t"] for m in mix]) - mix[0]["t"]
    below = np.nonzero(cov < 0.05)[0]
    tail = [m for m in mix if m["t"] > mix[-1]["t"] - 0.5 * t_mix]
    res = dict(case=name, n=n, grid=pool.g["n"], dx_mm=pool.d[0] * 1e3, dz_top_mm=float(pool.d[2][-1]) * 1e3, wall_s=time.time() - t0, final=mix[-1], profile=profile(pool, s),
               time_mean={k: float(np.mean([m[k] for m in tail])) for k in ("u_max", "u_rms", "u_surface", "melt_fraction")},
               melt_history=[(m["t"], m["melt_fraction"], m["T_max"], m["u_max"], m["u_rms"]) for m in log],
               mixing_time_s=float(tm[below[0]]) if len(below) else None, cov_end=float(cov[-1]), cov_history=list(zip(tm.tolist(), cov.tolist())),
               force_max=dict(lorentz=float(jnp.sqrt((lor**2).sum(0)).max()), buoyancy=float(jnp.abs(buo).max()), marangoni_top_cell=float(jnp.sqrt((mar**2).sum(0)).max())),
               force_rms_liquid=dict(lorentz=float(np.sqrt((np.asarray(lor) ** 2).sum(0)[liq].mean())) if liq.any() else 0.0,
                                     buoyancy=float(np.sqrt((np.asarray(buo) ** 2)[liq].mean())) if liq.any() else 0.0),
               T_surface=dict(max=float(Ts[top].max()) if top.any() else None, min=float(Ts[top].min()) if top.any() else None),
               al_loss_g_per_s=dict(vacuum=float((M.al_flux_vacuum(Ts) * top).sum() * dA * 1e3),
                                    argon_film_1mm=float((M.al_flux_diffusion(Ts, 1e-3) * top).sum() * dA * 1e3)))
    (OUT / f"{name}_n{n}.json").write_text(json.dumps(res, indent=1))
    if save:
        np.savez_compressed(OUT / f"{name}_n{n}.npz", T=np.asarray(T, np.float32), f=np.asarray(f, np.float32), U=np.asarray(s["U"], np.float32),
                            c=np.asarray(s["c"], np.float32), x=pool.g["x"], z=pool.g["z"])
    print(name, n, "wall %.0fs" % res["wall_s"], "tmix", res["mixing_time_s"], res["profile"], flush=True)


def case(name, n=32):
    button, nel, cur, over = CASES[name]
    simulate("case_" + name, button, nel, cur, n, **over)


def scaling():
    """Named runs of the scaling study: name -> keyword arguments of ``simulate``."""
    even = lambda nel, total: (lambda t: jnp.full(nel, total / nel))
    hot = dict(button="3.4cm3", h_contact=1e4, t_melt=12.0, t_mix=5.0, save=False)
    iso = dict(button="3.4cm3", T0=2300.0, frozen=True, forces=("lorentz",), t_melt=3.0, t_mix=3.0, save=False)
    runs = {}
    for label, forces in dict(all=("lorentz", "marangoni", "buoyancy"), lorentz=("lorentz",), marangoni=("marangoni",), buoyancy=("buoyancy",),
                              no_lorentz=("marangoni", "buoyancy"), no_marangoni=("lorentz", "buoyancy"), no_buoyancy=("lorentz", "marangoni")).items():
        runs[f"force_{label}"] = dict(hot, nel=4, cur=even(4, 460.0), forces=forces)
    for top in (2, 4, 8):
        runs[f"top{top}"] = dict(hot, nel=4, cur=even(4, 460.0), top=float(top))
    for nel in (4, 1):
        for total in (140.0, 230.0, 460.0):
            runs[f"iso_{nel}x{total:.0f}"] = dict(iso, nel=nel, cur=even(nel, total))
            runs[f"hot_{nel}x{total:.0f}"] = dict(hot, nel=nel, cur=even(nel, total), t_melt=12.0 if total > 400 else 25.0)
        for a in (1.5, 3.5):
            runs[f"iso_{nel}x460_a{a}"] = dict(iso, nel=nel, cur=even(nel, 460.0), sigma_j=a * 1e-3)
    for a in (1.5, 2.5, 3.5):
        runs[f"spot_q{a}"] = dict(hot, nel=1, cur=even(1, 230.0), forces=("marangoni",), sigma_q=a * 1e-3, t_melt=20.0)
    return runs


def arc(path, n=32, h_contact=None, button="3.4cm3"):
    """Pool driven by an arc-model file of anode maps (heat flux, current density, shear)."""
    over = {} if h_contact is None else {"h_contact": float(h_contact)}
    name = "arc_" + Path(path).stem + ("" if h_contact is None else f"_h{float(h_contact):.0f}")
    simulate(name, button, 4, lambda t: jnp.ones(4), int(n), maps=path, **over)
    R, H = BUTTONS[button]
    m = P.anode_maps(path, P.grid(R, H, int(n)), P.electrodes(H))
    f = OUT / f"{name}_n{int(n)}.json"
    f.write_text(json.dumps(dict(json.loads(f.read_text()), landed={k: m[k] for k in ("current_fraction", "heat_fraction", "current_total", "heat_total")}), indent=1))


def balance_arc(*paths):
    """The 1-D balance with the heat that lands on the button, with and without side radiation and evaporation."""
    R, H = BUTTONS["3.4cm3"]
    g, el, rows = P.grid(R, H, 32), P.electrodes(H), []
    powers = {"gaussian": P.heat_balance(R, H, 460.0)["P_in"]}
    powers.update({Path(p).stem: (lambda m: m["heat_total"] * m["heat_fraction"])(P.anode_maps(p, g, el)) for p in paths})
    for src, power in powers.items():
        for hc in (375.0, 1e3, 3e3, 1e4, 3e4):
            for label, kw in dict(top_radiation_only=dict(film=None, side=False), side_radiation=dict(film=None), film_1mm=dict(film=1e-3), vacuum=dict(film=0.0)).items():
                b = P.heat_balance(R, H, 460.0, power=power, h_contact=hc, **kw)
                rows.append(dict(source=src, h_contact=hc, losses=label, **{k: x if isinstance(x, bool) else float(x) for k, x in b.items()}))
                print("%-42s h=%6.0f %-18s P=%4.0f W melt=%.2f skull=%4.2f mm Ts=%s Prad=%4.0f Pevap=%4.0f Phearth=%4.0f" % (
                    src, hc, label, power, b["melt_fraction"], b["skull"] * 1e3, "boils" if b["boils"] else "%4.0f K" % b["T_surface"], b["P_rad"], b["P_evap"], b["P_hearth"]))
    (OUT / "balance_arc.json").write_text(json.dumps(rows, indent=1))


def tables():
    """results/pool/scaling.md: simulated speeds against the Lorentz and thermocapillary estimates, per grid."""
    v, runs, rows = M.V, scaling(), {}
    for f in sorted(OUT.glob("scaling_*_n*.json")):
        d = json.loads(f.read_text())
        rows.setdefault(d["case"][8:], {})[d["n"]] = d
    alpha, nu = v["k_liq"] / (v["rho"] * v["cp_liq"]), v["mu"] / v["rho"]
    cell = lambda r, k, fmt="%.3f": " / ".join(fmt % (r[n]["profile"][k] if k in r[n]["profile"] else r[n][k]) if r[n].get(k, 1) is not None else "-" for n in sorted(r))
    out = ["# Scaling runs (3.4 cm^3, h_contact = 1e4 W/m2K); entries are the values at " + "/".join(str(n) for n in sorted(next(iter(rows.values())))) + " cells across", "",
           "## Driving forces, 4 x 115 A", "", "| forces | u peak (m/s) | u rms | u surface | T centre - T edge (K) | depth centre (mm) | depth mid-radius (mm) | skull (mm) | mixing time (s) |", "|---|---|---|---|---|---|---|---|---|"]
    for name, r in rows.items():
        if name.startswith(("force_", "top")):
            dT = " / ".join("%.0f" % (r[n]["profile"]["T_centre"] - r[n]["profile"]["T_edge"]) for n in sorted(r))
            tm = " / ".join("-" if r[n]["mixing_time_s"] is None else "%.2f" % r[n]["mixing_time_s"] for n in sorted(r))
            out.append(f"| {name} | {cell(r, 'u_peak')} | {cell(r, 'u_rms')} | {cell(r, 'u_surface')} | {dT} | {cell(r, 'depth_centre_mm', '%.2f')} | {cell(r, 'depth_midradius_mm', '%.2f')} | {cell(r, 'skull_mean_mm', '%.2f')} | {tm} |")
    out += ["", "## Lorentz-driven speed, isothermal fully molten button, against I_k/(2 pi a) sqrt(mu0/rho)", "",
            "| run | I per electrode (A) | a (mm) | estimate (m/s) | u peak | u rms | u peak / estimate |", "|---|---|---|---|---|---|---|"]
    for name, r in rows.items():
        if name.startswith("iso_"):
            kw = runs[name]
            Ik, a = float(kw["cur"](0.0)[0]), kw.get("sigma_j", v["sigma_j"])
            est = Ik / (2 * np.pi * a) * np.sqrt(M.MU0 / v["rho"])
            out.append(f"| {name} | {Ik:.0f} | {a * 1e3:.1f} | {est:.3f} | {cell(r, 'u_peak')} | {cell(r, 'u_rms')} | " + " / ".join("%.2f" % (r[n]["profile"]["u_peak"] / est) for n in sorted(r)) + " |")
    out += ["", "## Thermocapillary surface speed against sqrt(|gamma_T| q sqrt(alpha nu)/(mu k)), q the peak heat flux", "",
            "| run | q peak (W/m2) | estimate (m/s) | u surface | u surface / estimate |", "|---|---|---|---|---|"]
    for name, r in rows.items():
        if name.startswith(("spot_", "force_marangoni", "hot_")):
            q = r[min(r)]["profile"]["q_peak"]
            est = np.sqrt(abs(v["dgamma_dT"]) * q * np.sqrt(alpha * nu) / (v["mu"] * v["k_liq"]))
            out.append(f"| {name} | {q:.3g} | {est:.3f} | {cell(r, 'u_surface')} | " + " / ".join("%.2f" % (r[n]["profile"]["u_surface"] / est) for n in sorted(r)) + " |")
    out += ["", "## All forces against total current", "", "| run | melt fraction | u peak | u rms | u surface | T surface max (K) | mixing time (s) |", "|---|---|---|---|---|---|---|"]
    for name, r in rows.items():
        if name.startswith(("hot_", "force_all")):
            tm = " / ".join("-" if r[n]["mixing_time_s"] is None else "%.2f" % r[n]["mixing_time_s"] for n in sorted(r))
            out.append(f"| {name} | {cell(r, 'melt_fraction', '%.2f')} | {cell(r, 'u_peak')} | {cell(r, 'u_rms')} | {cell(r, 'u_surface')} | {cell(r, 'T_surface_max', '%.0f')} | {tm} |")
    (OUT / "scaling.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    cmd = sys.argv[1]
    if cmd == "case":
        case(sys.argv[2], *(int(a) for a in sys.argv[3:4]))
    elif cmd == "scaling":  # python run_pool.py scaling NAME n [extra top factor]
        kw = scaling()[sys.argv[2]]
        if len(sys.argv) > 4:
            kw = dict(kw, top=float(sys.argv[4]))
        simulate("scaling_" + sys.argv[2] + (f"_top{sys.argv[4]}" if len(sys.argv) > 4 else ""), n=int(sys.argv[3]), **kw)
    elif cmd == "arc":  # python run_pool.py arc FILE.npz [n] [h_contact]
        arc(*sys.argv[2:5])
    elif cmd == "balance_arc":
        balance_arc(*sys.argv[2:])
    elif cmd == "tables":
        tables()
    elif cmd == "list":
        print("\n".join(scaling()))
    else:
        {"balance": balance, "verify": verify}[cmd]()
