"""Melt-pool studies of the furnace, written to results/pool/: python studies.py COMMAND [arguments] (see the end of the file).

The named runs here predate the TOML cases (pool_*.toml); simulate() adds the furnace diagnostics to a run."""
import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import brentq
from scipy.special import erf

from meltax import metal as M
from meltax import pool as P

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "pool"
BUTTONS = {"3.4cm3": (9.5e-3, 12.0e-3), "25cm3": (25.0e-3, 12.7e-3)}  # radius, height of the equivalent cylinder
for _v in (2.6, 3.4, 10.0, 25.0):  # cylinders of the volume and the height of the 150-degree sessile drop
    _H = P.sessile_drop(_v * 1e-6)["height"]
    BUTTONS[f"{_v:g}drop"] = (float(np.sqrt(_v * 1e-6 / (np.pi * _H))), float(_H))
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
        H = P.sessile_drop(vol)["height"]  # height of the static drop (150 degree contact angle)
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
    sys.path.insert(0, str(ROOT / "tests"))
    from test_pool import ampere_error, thermocapillary_error

    for n in (24, 48, 96):
        out[f"thermocapillary_slot_maxerr_n{n}"] = thermocapillary_error(n)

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
    depth, Ts = (f * dz).sum(-1), np.asarray(pool.surface(*(lambda T, f: (T, pool.conductivity(T, f)))(*pool.thermo(s["h"])), s["t"])[0])
    _, (_, _, mar, gas) = pool.force(*pool.thermo(s["h"]), s["t"])
    tau = (np.asarray(mar) + np.asarray(gas)) * dz[-1]  # surface stress, N/m2 (the force density times the top-cell height)
    uf = np.asarray(s["U"])[:2, :, :, -1] + tau * dz[-1] / (2 * pool.v["mu"])  # face value: du/dz = tau/mu over half a cell
    u_face = float((np.sqrt((uf**2).sum(0)) * liq[..., -1]).max())
    return dict(u_face=u_face, tau_max=float(np.sqrt((tau**2).sum(0)).max()), u_peak=float((speed * liq).max()), u_rms=float(np.sqrt((speed**2)[liq].mean())) if liq.any() else 0.0,
                u_surface=float((speed[..., -1] * liq[..., -1]).max()), T_centre=float(Ts[ring(0, 0.15)].mean()), T_edge=float(Ts[ring(0.8, 0.95)].mean()),
                T_surface_max=float(Ts[r < g["R"]].max()), depth_centre_mm=float(depth[ring(0, 0.15)].mean() * 1e3),
                depth_midradius_mm=float(depth[ring(0.45, 0.55)].mean() * 1e3), skull_mean_mm=float(((1 - f) * np.asarray(pool.metal) * dz).sum() / np.asarray(pool.metal)[..., 0].sum() * 1e3),
                melt_fraction=float((f * dz).sum() / (np.asarray(pool.metal) * dz).sum()), q_peak=float(np.asarray(pool.fluxes(pool.thermo(s["h"])[0], pool.conductivity(*pool.thermo(s["h"])), s["t"])[0]).max()))


def simulate(name, button, nel, cur, n=32, t_melt=20.0, t_mix=10.0, T0=300.0, save=True, el_kw=None, dt_scale=1.0, **kw):
    """Run for t_melt seconds, then follow a tracer that starts in the lower half of the liquid for t_mix.

    ``button`` names an entry of BUTTONS or is a (radius, height) pair; ``el_kw`` goes to ``electrodes``."""
    R, H = BUTTONS[button] if isinstance(button, str) else button
    t0 = time.time()
    pool = P.Pool(R, H, P.electrodes(H, n=nel, **(el_kw or {})), cur, n=n, **kw)
    pool.dt_scale = dt_scale
    if t_mix > 0 and pool.alloy:  # as cli.run_pool: the tracer would overwrite the composition
        raise ValueError("t_mix needs a pool without alloy")
    log = []
    s = pool.run(pool.init(T0), t_melt, log=log)
    f = np.asarray(pool.thermo(s["h"])[1])
    zmid = float(np.median(pool.g["Z"][f > 0.99])) if (f > 0.99).any() else 0.0
    s["c"] = jnp.asarray(((pool.g["Z"] < zmid) & (f > 0.99)) * 1.0)
    mix = [pool.diagnose(s)]
    s = pool.run(s, t_mix, chunk=50, log=mix)
    T, f = pool.thermo(s["h"])
    _, (lor, buo, mar, gas) = pool.force(T, f, s["t"])
    dV = np.asarray(pool.d[0] * pool.d[1] * pool.d[2])
    U = np.asarray(s["U"])
    work = dict(lorentz=float((np.asarray(lor) * U).sum(0).__mul__(dV).sum()), buoyancy=float((np.asarray(buo) * U[2] * dV).sum()),
                marangoni=float((np.asarray(mar) * U[:2, :, :, -1]).sum(0).__mul__(dV[..., -1]).sum()),
                gas_shear=float((np.asarray(gas) * U[:2, :, :, -1]).sum(0).__mul__(dV[..., -1]).sum()))
    liq, top = np.asarray(f) > 0.99, np.asarray(f[..., -1]) > 0.99
    Ts, J = pool.evaporated(T, pool.conductivity(T, f), s["t"])  # Al flux tied to the face balance where it pins at boiling
    Ts, dA = np.asarray(Ts), pool.d[0] * pool.d[1]
    cov = np.array([m["cov"] for m in mix]) / max(mix[0]["cov"], 1e-30)
    tm = np.array([m["t"] for m in mix]) - mix[0]["t"]
    below = np.nonzero(cov < 0.05)[0]
    tail = [m for m in mix if m["t"] > mix[-1]["t"] - 0.5 * t_mix]
    res = dict(case=name, n=n, retries=getattr(pool, "retries", 0), h_contact=pool.v["h_contact"], R=R, H=H, contact_area=float(np.asarray(pool.metal[..., 0]).sum() * pool.d[0] * pool.d[1]), grid=pool.g["n"], dx_mm=pool.d[0] * 1e3, dz_top_mm=float(pool.d[2][-1]) * 1e3, wall_s=time.time() - t0, final=mix[-1], profile=profile(pool, s),
               time_mean={k: float(np.mean([m[k] for m in tail])) for k in ("u_max", "u_rms", "u_surface", "melt_fraction")},
               melt_history=[(m["t"], m["melt_fraction"], m["T_max"], m["u_max"], m["u_rms"]) for m in log],
               mixing_time_s=float(tm[below[0]]) if len(below) else None, cov_end=float(cov[-1]), cov_history=list(zip(tm.tolist(), cov.tolist())),
               force_max=dict(lorentz=float(jnp.sqrt((lor**2).sum(0)).max()), buoyancy=float(jnp.abs(buo).max()), marangoni_top_cell=float(jnp.sqrt((mar**2).sum(0)).max()),
                              gas_shear_top_cell=float(jnp.sqrt((gas**2).sum(0)).max())),
               work_rate_W=work,
               force_rms_liquid=dict(lorentz=float(np.sqrt((np.asarray(lor) ** 2).sum(0)[liq].mean())) if liq.any() else 0.0,
                                     buoyancy=float(np.sqrt((np.asarray(buo) ** 2)[liq].mean())) if liq.any() else 0.0),
               T_surface=dict(max=float(Ts[top].max()) if top.any() else None, min=float(Ts[top].min()) if top.any() else None),
               al_loss_g_per_s=dict(vacuum=float((M.al_flux_vacuum(Ts) * top).sum() * dA * 1e3),
                                    argon_film_1mm=float((np.asarray(J["Al"] if pool.film == 1e-3 else M.evaporation(Ts, 1e-3)[0]["Al"]) * top).sum() * dA * 1e3)))
    mh = np.array([(m["t"], m["melt_fraction"], m["al_loss_kg_s"], m["boil_fraction"]) for m in log])
    late = np.abs(mh[:, 1] - mh[-1, 1]) > 0.01  # steady: melt fraction within 0.01 of its final value from then on
    r, sk = np.hypot(pool.g["X"], pool.g["Y"])[..., 0] / R, ((1 - np.asarray(f)) * np.asarray(pool.metal) * dV / dA).sum(-1)
    res.update(al_loss_mg=float(np.trapezoid(mh[:, 2], mh[:, 0]) * 1e6), boil_fraction=dict(end=float(mh[-1, 3]), mean_last_half=float(mh[mh[:, 0] > 0.5 * t_melt, 3].mean())),
               top=float(kw.get("top", 1.0)), t_steady_s=float(mh[np.nonzero(late)[0][-1] + 1, 0]) if late.any() else 0.0, source=kw.get("maps") or "prescribed Gaussian spots",
               skull_mm={f"{lo:g}-{hi:g}R": float(sk[(r >= lo) & (r < hi)].mean() * 1e3) for lo, hi in ((0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0))})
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


def topres(top, n=32, t_end=0.5, current=230.0, sigma_q=None, tag=""):
    """Surface-speed convergence with the top-cell thickness: fully molten 3.4 cm3 button, one 230 A arc, Marangoni only.

    ``current`` and ``sigma_q`` vary the peak heat flux and the spot radius for the thermocapillary scaling."""
    R, H = BUTTONS["3.4cm3"]
    t0 = time.time()
    over = {} if sigma_q is None else {"sigma_q": float(sigma_q)}
    pool = P.Pool(R, H, P.electrodes(H, n=1), lambda t: jnp.full(1, float(current)), n=int(n), top=float(top), forces=("marangoni",), h_contact=1e4, **over)
    log = []
    s = pool.run(pool.init(2300.0), float(t_end), chunk=100, log=log)
    res = dict(top=float(top), n=int(n), dz_top_mm=float(pool.d[2][-1]) * 1e3, nz=pool.g["n"][2], wall_s=time.time() - t0, profile=profile(pool, s),
               history=[(m["t"], m["u_surface"], m["u_max"], m["T_surf_max"]) for m in log], u_surface_peak_in_time=max(m["u_surface"] for m in log))
    res.update(current=float(current), sigma_q=pool.v["sigma_q"])
    (OUT / f"topres{tag}_{float(top):g}_n{int(n)}.json").write_text(json.dumps(res, indent=1))
    print("top", top, "n", n, "dz_top %.3f mm" % res["dz_top_mm"], "u_surf %.3f" % res["profile"]["u_surface"], "Ts_max %.0f" % res["profile"]["T_surface_max"], "wall %.0f" % res["wall_s"], flush=True)


def gradients(n=16, t_end=10.0, h_contact=1e4, flow=1.0, eps=0.02, chunk=100, button="3.4cm3"):
    """Reverse-mode sensitivities of melt fraction and peak surface temperature at t_end, checked by central differences.

    Parameters are multiplicative factors (1 at the base point) on the contact conductance, the anode heat fraction,
    d(gamma)/dT and the current (heat ~ I, Lorentz force ~ I^2). Fixed step (the smallest the adaptive run chose),
    from cold, four arcs at 115 A, checkpointed per ``chunk`` steps.
    """
    import jax

    R, H = BUTTONS[button]
    t0 = time.time()
    pool = P.Pool(R, H, P.electrodes(H), lambda t: jnp.full(4, 115.0), n=int(n), h_contact=float(h_contact), flow=bool(flow))
    s, dts = pool.init(), []
    while float(s["t"]) < t_end:
        dts.append(pool.timestep(s))
        s = pool.march(s, 50, t_end)
    dt = 0.9 * min(dts)
    steps = int(np.ceil(t_end / dt / chunk)) * chunk
    dt = t_end / steps
    keys = ("h_contact", "arc_efficiency", "dgamma_dT", "current")
    metal = pool.metal[..., -1] > 0

    def outputs(par):
        s = dict(pool.init(), par=par)
        body = jax.checkpoint(lambda x: jax.lax.fori_loop(0, chunk, lambda i, y: P.ssprk3(pool.euler, y, dt), x))
        s = jax.lax.fori_loop(0, steps // chunk, lambda i, x: body(x), s)
        T, f = pool.thermo(s["h"])
        Ts = pool.surface(T, pool.conductivity(T, f), s["t"], par=par)[0]
        dV = pool.d[0] * pool.d[1] * pool.d[2]
        melt = (f * dV).sum() / (pool.metal * dV).sum()
        Tmax = 20.0 * jax.scipy.special.logsumexp(jnp.where(metal, Ts / 20.0, -1e9))  # smooth maximum, within ~20 K
        return jnp.stack([melt, Tmax])

    base = {k: jnp.asarray(1.0) for k in keys}
    out = jax.jit(outputs)
    y0 = np.asarray(out(base))
    jac = jax.jit(jax.jacrev(outputs))(base)
    t_grad = time.time() - t0
    fd = {}
    for k in keys:
        yp, ym = (np.asarray(out(dict(base, **{k: jnp.asarray(1.0 + sg * eps)}))) for sg in (1, -1))
        fd[k] = ((yp - ym) / (2 * eps)).tolist()
    res = dict(n=int(n), t_end=t_end, dt=dt, steps=steps, h_contact=h_contact, melt_fraction=float(y0[0]), T_surface_max=float(y0[1]),
               reverse={k: np.asarray(jac[k]).tolist() for k in keys}, central_difference=fd, eps=eps, wall_s=time.time() - t0, wall_grad_s=t_grad,
               note="entries are d(output)/d(ln parameter): [d melt fraction, d T_surface_max (K)]")
    res["flow"] = bool(flow)
    (OUT / f"gradients_n{int(n)}_t{t_end:g}_h{h_contact:g}{'' if flow else '_noflow'}.json").write_text(json.dumps(res, indent=1))
    for k in keys:
        print("%-15s reverse dmelt %+.4f dTmax %+8.1f K | central %+.4f %+8.1f" % (k, *res["reverse"][k], *fd[k]), flush=True)


def arcmap(stem):
    """Path of an arc-model anode-map file: results/arc, then results/arc/earlier, then ../arcmaps."""
    if isinstance(stem, tuple):  # ("mean", widen): the time-mean production map, see mean_map
        stem = mean_map(*stem[2:], widen=stem[1])
    for d in (OUT.parent / "arc", OUT.parent / "arc" / "earlier", ROOT.parent / "arcmaps"):
        if (d / f"{stem}.npz").exists():
            return str(d / f"{stem}.npz")
    raise FileNotFoundError(stem)


MEAN_MAP = "alloybot_4x115_200um_t_anode2500"  # production time-accurate arc run of the earlier solver (results/arc/README.md (e))
OPEN_MAP = "alloybot_4x115_200um_opening"  # the same case with the opening condition and common step (results/arc/README.md)


def mean_map(stem=MEAN_MAP, widen=1.0):
    """Write ../arcmaps/<stem>_w<widen>.npz in the layout ``pool.anode_maps`` reads, from the time-mean map in
    results/design/arc_maps/opening or arc_maps/earlier_solver (keys anode_q_mean, anode_jz_mean). ``widen`` > 1 convolves both maps with a Gaussian of
    radius 0.9 mm sqrt(widen^2 - 1): the 0.9 mm core of the spot (results/design/arc_fit.md) becomes 0.9 widen mm, with
    the current and the heat unchanged. Returns the stem of the written file."""
    from scipy.ndimage import gaussian_filter
    am = OUT.parent / "design" / "arc_maps"
    d = np.load(next(f for f in (am / "opening" / f"{stem}.npz", am / "earlier_solver" / f"{stem}.npz") if f.exists()))
    dx = float(np.diff(d["x"]).mean())
    s = 0.9e-3 * np.sqrt(max(widen**2 - 1, 0.0)) / dx
    pad = int(np.ceil(4 * s)) + 1
    x = np.concatenate([d["x"][0] - dx * np.arange(pad, 0, -1), d["x"], d["x"][-1] + dx * np.arange(1, pad + 1)])
    sm = lambda a: gaussian_filter(np.pad(a, pad), s, mode="constant") if s > 0 else np.pad(a, pad)
    out = ROOT.parent / "arcmaps"
    out.mkdir(exist_ok=True)
    name = f"{stem}_w{widen:g}"
    np.savez(out / f"{name}.npz", x=x, y=x, anode_q_mean=sm(d["anode_q_mean"]), anode_jz=sm(d["anode_jz_mean"]))
    return name


SINGLE = dict(arc_efficiency=1.0, arc_voltage=4856.7 / 460.0, sigma_q=np.sqrt(4856.7 / (2 * np.pi * 1.47e8)))  # arc-model anode heat of 4 x 115 A, peak 147 W/mm2 of one 460 A arc
CATHODES = {"prescribed": "", "thermionic": "_conducting_cathode1"}


def furnace_cases():
    """Furnace runs driven by the arc model's anode maps (both cathode treatments), and the edge-case checks."""
    runs = {}
    for cat, suf in CATHODES.items():
        for h in (3e3, 1e4):
            runs[f"f34_{cat}_h{h:g}"] = dict(button="3.4cm3", nel=4, maps=f"alloybot_4x115_250um{suf}", h_contact=h, t_melt=30.0, t_mix=5.0)
            runs[f"f25_{cat}_h{h:g}"] = dict(button="25cm3", nel=4, maps=f"alloybot_4x115_250um{suf}", h_contact=h, t_melt=60.0, t_mix=5.0)
        for T in (0.2, 1.0, 5.0):
            runs[f"stir_{cat}_T{T:g}"] = dict(button="3.4cm3", nel=4, maps=f"alloybot_stir_250um{suf}", maps_period=T, h_contact=3e3, t_melt=30.0, t_mix=10.0)
        runs[f"stir_{cat}_steady"] = dict(button="3.4cm3", nel=4, maps=f"alloybot_stir_250um{suf}", h_contact=3e3, t_melt=30.0, t_mix=10.0)
    runs["single460_h1e4"] = dict(button="3.4cm3", nel=1, cur=lambda t: jnp.full(1, 460.0), h_contact=1e4, t_melt=30.0, t_mix=5.0, **SINGLE)
    base = dict(button="3.4cm3", nel=4, h_contact=1e4, t_melt=20.0, t_mix=5.0, cur=lambda t: jnp.full(4, 115.0))
    runs["edge_base"] = base
    runs["edge_zero_one"] = dict(base, cur=lambda t: jnp.array([0.0, 460 / 3, 460 / 3, 460 / 3]))
    runs["edge_all_on_one"] = dict(base, cur=lambda t: jnp.array([460.0, 0.0, 0.0, 0.0]))
    runs["edge_small_button"] = dict(base, button=(4.0e-3, 12.0e-3))
    runs["edge_dt_half"] = dict(base, dt_scale=0.5)
    runs["edge_dt_double"] = dict(base, dt_scale=2.0)
    runs["edge_rot45"] = dict(base, el_kw=dict(phase=0.0))
    runs["edge_molten_start"] = dict(base, T0=2300.0)
    for c in (1e8, 1e9):  # Carman-Kozeny 180 mu/lambda^2 = 7e7 (lambda 100 um) to 3e8 (50 um)
        runs[f"edge_darcy_{c:g}"] = dict(base, darcy=c)
    # two-state hearth contact (solid 1e3, liquid 3e4 W/m2K, alloybot_checks.md), one 2-min melt, drop-height cylinders;
    # heat from the newest corrected arc map in results/arc/ when there is one, else the pre-fix map, and Gaussian spots
    two = dict(nel=4, h_contact=1e3, h_liquid=3e4, t_melt=120.0, t_mix=5.0)
    for vol in ("2.6drop", "3.4drop", "10drop", "25drop"):
        runs[f"two_gauss_{vol}"] = dict(two, button=vol, cur=lambda t: jnp.full(4, 115.0))
        runs[f"two_map_{vol}"] = dict(two, button=vol, maps=latest_map())
        runs[f"two_stepped_{vol}"] = dict(two, button=vol, cur=rotating(1.0, 460.0 / 140.0))  # published pattern, 1 s period, 460 A
    for r in (2.5, 4.0, 6.0):  # radius of the ring of arc feet (mm): the main geometric unknown
        runs[f"foot{r:g}_gauss_3.4drop"] = dict(two, button="3.4drop", cur=lambda t: jnp.full(4, 115.0), el_kw=dict(foot=r * 1e-3), t_melt=30.0, t_mix=2.0)  # steady after about 7 s
    f25 = runs["foot2.5_gauss_3.4drop"]
    runs["foot2.5_wide_3.4drop"] = dict(f25, sigma_q=5e-3)  # heat-flux width doubled, same power
    runs["foot2.5_lowpower_3.4drop"] = dict(f25, arc_efficiency=0.75 * 4.7e3 / (460.0 * M.V["arc_voltage"]))  # design prior low end: 0.75 x 4.7 kW
    for x in (3.0, 9.0):  # enhanced (eddy) viscosity and conductivity, x times molecular
        runs[f"foot2.5_mix{x:g}_3.4drop"] = dict(f25, k_liq=x * M.V["k_liq"], mu=x * M.V["mu"])
    for w in (1, 2):  # time-mean production arc map, and the footprint doubled (the arc model's spot is narrower than measured)
        for vol, t in (("3.4drop", 30.0), ("25drop", 120.0)):
            runs[f"mean_w{w}_{vol}"] = dict(two, button=vol, maps=("mean", w), t_melt=t, t_mix=2.0)
            runs[f"open_w{w}_{vol}"] = dict(two, button=vol, maps=("mean", w, OPEN_MAP), t_melt=t, t_mix=2.0)
    runs["foot2.5_les_3.4drop"] = dict(f25, les=1)  # WALE eddy viscosity, Kays turbulent Prandtl number (pool.WALE_C, KAYS)
    return runs


def latest_map(stem="alloybot_4x115_"):
    """Newest anode-map file of the four-arc furnace in results/arc/ (corrected arc model); the pre-fix map of
    results/arc/earlier/ when none is there. Runs record the file they used ('source' in their JSON)."""
    new = sorted((OUT.parent / "arc").glob(f"{stem}*.npz"), key=lambda f: f.stat().st_mtime)
    return new[-1].stem if new else f"{stem}250um"


def turbulence(name="foot2.5_gauss_3.4drop", n=32, top=24.0, t_spin=10.0, t_rec=10.0, every=10, les=0):
    """Time-accurate statistics of the furnace case ``name`` after ``t_spin`` s: every ``every`` steps for ``t_rec`` s, sums of
    U, T, U T, U^2, T^2 in every cell and the surface temperature and speed at four probes, plus the hot spot and the maximum
    surface speed. Writes turbulence_<name>[_les]_n<n>.json: time mean and rms of the surface fields, the turbulent heat
    flux u'T', the effective diffusivity it implies, -<u'T'>.grad<T>/|grad<T>|^2 averaged over the liquid, as a ratio to the
    molecular k/(rho c_p), and the frequency spectra of the probe series."""
    kw = dict(furnace_cases()[name])
    if les:
        kw["les"] = 1
    R, H = BUTTONS[kw.pop("button")] if isinstance(kw["button"], str) else kw.pop("button")
    t0 = time.time()
    pool = P.Pool(R, H, P.electrodes(H, n=kw.pop("nel"), **(kw.pop("el_kw", None) or {})), kw.pop("cur"), n=int(n), top=float(top),
                  **{k: v for k, v in kw.items() if k not in ("t_melt", "t_mix")})
    s = pool.run(pool.init(300.0), float(t_spin))
    g, c = pool.g, int(n) // 2
    probes = [(c, c), (c + int(n) // 8, c), (c, c + int(n) // 4), (c + int(n) // 4, c + int(n) // 4)]
    sums = dict(U=0.0, T=0.0, UT=0.0, UU=0.0, TT=0.0, w=0.0)
    series = []

    @jax.jit
    def sample(s):
        T, f = pool.thermo(s["h"], s["c"])
        Ts = pool.surface(T, pool.conductivity(T, f, s["U"]), s["t"], c=s["c"])[0]
        sp = jnp.sqrt((s["U"][:2, :, :, -1] ** 2).sum(0))
        return T, f, Ts, sp

    end = float(s["t"]) + float(t_rec)
    while float(s["t"]) < end:
        s = pool.march(s, int(every), end, pool.dt_scale)
        T, f, Ts, sp = (np.asarray(a) for a in sample(s))
        dt = float(s["t"]) - (series[-1][0] if series else float(t_spin))
        U = np.asarray(s["U"])
        sums["U"] = sums["U"] + dt * U; sums["T"] = sums["T"] + dt * T; sums["UT"] = sums["UT"] + dt * U * T
        sums["UU"] = sums["UU"] + dt * U**2; sums["TT"] = sums["TT"] + dt * T**2; sums["w"] += dt
        on = (f[..., -1] > 0.99) & (np.asarray(pool.metal[..., -1]) > 0)
        series.append([float(s["t"]), float(Ts[on].max()), float(sp[on].max()), float(Ts[on].mean())] + [float(Ts[i, j]) for i, j in probes] + [float(sp[i, j]) for i, j in probes])
    w = sums["w"]
    Um, Tm = sums["U"] / w, sums["T"] / w
    flux = sums["UT"] / w - Um * Tm  # <u'T'>, per component
    urms, Trms = np.sqrt(np.maximum(sums["UU"] / w - Um**2, 0)), np.sqrt(np.maximum(sums["TT"] / w - Tm**2, 0))
    gT = np.stack([np.gradient(Tm, pool.d[0], axis=0), np.gradient(Tm, pool.d[1], axis=1), np.gradient(Tm, g["z"], axis=2)])
    f = np.asarray(pool.thermo(s["h"], s["c"])[1]) > 0.99
    dV = np.asarray(pool.d[0] * pool.d[1] * pool.d[2]) * np.ones_like(Tm)
    alpha = M.V["k_liq"] / (M.V["rho"] * M.V["cp_liq"])
    ratio = float(-(flux * gT).sum(0)[f].dot(dV[f]) / ((gT**2).sum(0)[f].dot(dV[f]) * alpha))
    ser = np.array(series)
    tu = np.linspace(ser[0, 0], ser[-1, 0], len(ser))
    spectra = {}
    for k, col in (("T_probe_centre", 4), ("T_probe_mid", 5), ("u_probe_mid", 9), ("T_surf_max", 1)):
        y = np.interp(tu, ser[:, 0], ser[:, col]); y = y - y.mean()
        P_ = np.abs(np.fft.rfft(y * np.hanning(len(y)))) ** 2
        fr = np.fft.rfftfreq(len(y), tu[1] - tu[0])
        edges = np.geomspace(max(fr[1], 0.1), fr[-1], 25)  # log-binned power spectral density
        spectra[k] = [(float(np.sqrt(a * b)), float(P_[(fr >= a) & (fr < b)].mean())) for a, b in zip(edges[:-1], edges[1:]) if ((fr >= a) & (fr < b)).any()]
    st = lambda col: dict(mean=float(ser[:, col].mean()), rms=float(ser[:, col].std()), min=float(ser[:, col].min()), max=float(ser[:, col].max()))
    topm = f[..., -1]
    res = dict(case=name, les=bool(les), n=int(n), top=float(top), dx_mm=float(np.ravel(pool.d[0])[0]) * 1e3, dz_top_mm=float(np.ravel(pool.d[2])[-1]) * 1e3, t_spin=float(t_spin), t_rec=float(t_rec),
               samples=len(ser), wall_s=time.time() - t0, T_surf_max=st(1), u_surf_max=st(2), T_surf_mean=st(3),
               probes=dict(T=[st(4 + i) for i in range(4)], u=[st(8 + i) for i in range(4)]),
               u_rms_fluct_liquid=float(np.sqrt((urms**2).sum(0)[f].dot(dV[f]) / dV[f].sum())), T_rms_fluct_liquid=float(np.sqrt((Trms**2)[f].dot(dV[f]) / dV[f].sum())),
               u_rms_fluct_surface=float(np.sqrt((urms[..., -1] ** 2).sum(0)[topm].mean())) if topm.any() else 0.0,
               uT_flux_max=float(np.sqrt((flux**2).sum(0))[f].max()), effective_diffusivity_ratio=ratio,
               mean_surface_speed_max=float(np.sqrt((Um[:2, :, :, -1] ** 2).sum(0))[topm].max()) if topm.any() else 0.0,
               melt_fraction=float((np.asarray(pool.thermo(s["h"], s["c"])[1]) * dV).sum() / (np.asarray(pool.metal) * dV).sum()),
               al_loss_end_mg_s=float(pool.diagnose(s)["al_loss_kg_s"] * 1e6), spectra=spectra, series=ser[:: max(1, len(ser) // 2000)].tolist())
    (OUT / f"turbulence_{name}{'_les' if les else ''}_n{int(n)}.json").write_text(json.dumps(res, indent=1))
    print(f"turbulence {name} les={les} n={n}: Ts max {res['T_surf_max']} u {res['u_surf_max']} ratio {ratio:.3g} wall {res['wall_s']:.0f} s", flush=True)


def depression(cases=("furnace_foot2.5_gauss_3.4drop_n32", "furnace_foot6_gauss_3.4drop_n32", "furnace_foot2.5_mix3_3.4drop_n32", "furnace_foot2.5_mix9_3.4drop_n32",
                      "furnace_mean_w1_3.4drop_n32", "furnace_mean_w2_3.4drop_n32", "furnace_mean_w1_25drop_n32", "furnace_mean_w2_25drop_n32", "furnace_two_gauss_10drop_n32"),
               pressure_map="alloybot_4x115_250um_conducting_cathode1"):
    """Surface depression of the pool from the linearised pressure balance (rho g - gamma lap) zeta = p_arc + p_recoil on
    the top cells of each run's final state, p_arc the anode-pressure map of the arc model. Below the boiling point, under
    1 atm argon, the vapour leaves by diffusion and the net pressure on the surface is the momentum flux of the vapour,
    p_recoil = m''^2 / rho_v, with m'' the evaporated mass flux of metal.evaporation (1 mm film) and rho_v = p_s M_v/(R T)
    the vapour density at the face (ideal gas, p_s the summed partial pressures, M_v the flux-weighted molar mass). At
    and above the boiling point (p_s >= p) the strong-evaporation limit 0.54 p_sat applies. zeta is solved by FFT on a box
    three button diameters wide (pressure zero outside the button), referred to its mean over the button (the volume is
    fixed). Writes depression.json with the largest depression, the largest elevation and the pool depth under the deepest point."""
    rows = []
    for case in cases:
        z = np.load(OUT / f"{case}.npz")
        js = json.loads((OUT / f"{case}.json").read_text())
        R, H, x = js["R"], js["H"], z["x"]
        n, dx = len(x), float(x[1] - x[0])
        X, Y = np.meshgrid(x, x, indexing="ij")
        on = np.hypot(X, Y) <= R
        Ttop = z["T"][..., -1].astype(float)
        Tf = np.maximum(Ttop, 300.0)
        pv = M.vapour_pressure(Tf)
        J = {e: np.asarray(v) for e, v in M.evaporation(Tf, 1e-3)[0].items()}
        m = sum(J.values())
        Mv = m / np.maximum(sum(J[e] / M.VAPOUR[e][2] for e in J), 1e-300)
        rho_v = pv * Mv / (M.R_GAS * Tf)
        recoil = np.where(pv < 101325.0, m**2 / np.maximum(rho_v, 1e-300), 0.54 * pv) * on
        g = dict(X=X[..., None], Y=Y[..., None], metal=on[..., None], R=R)
        parc = P.anode_maps(arcmap(pressure_map), g, P.electrodes(H))["pressure"] if pressure_map else 0 * X
        out = {}
        for label, p in (("arc", parc), ("recoil", recoil), ("both", parc + recoil)):
            N = 3 * n
            pp = np.zeros((N, N)); pp[n : 2 * n, n : 2 * n] = p
            k = 2 * np.pi * np.fft.fftfreq(N, dx)
            K2 = k[:, None] ** 2 + k[None, :] ** 2
            zeta = np.real(np.fft.ifft2(np.fft.fft2(pp) / (M.V["rho"] * M.G + M.V["gamma"] * K2)))[n : 2 * n, n : 2 * n]
            zeta = zeta - zeta[on].mean()
            out[label] = dict(depression_mm=float(zeta[on].max() * 1e3), elevation_mm=float(-zeta[on].min() * 1e3), p_max_Pa=float(p.max()))
        f = z["f"]
        i, j = np.unravel_index(np.argmax(np.where(on, Ttop, 0)), Ttop.shape)
        col = f[i, j]
        depth = float(H - z["z"][np.argmax(col > 0.5)]) if col[-1] > 0.5 else 0.0
        rows.append(dict(case=case, T_top_max=float(Ttop[on].max()), pool_depth_at_hot_spot_mm=depth * 1e3, pool_depth_max_mm=float(max(
            (H - z["z"][np.argmax(f[a, b] > 0.5)]) for a, b in zip(*np.nonzero(on)) if f[a, b, -1] > 0.5) * 1e3), **out))
    (OUT / "depression.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(r["case"], "T %.0f" % r["T_top_max"], "depth %.2f mm" % r["pool_depth_max_mm"], {k: round(r[k]["depression_mm"], 3) for k in ("arc", "recoil", "both")})


def furnace(name, n=32, top=4.0, tag=""):
    kw = dict(furnace_cases()[name])
    if "maps" in kw:
        kw["maps"] = arcmap(kw["maps"])
        kw.setdefault("cur", lambda t: jnp.ones(4))
    simulate(f"furnace_{name}{tag}", n=int(n), top=float(top), **kw)
    if "maps" in kw:
        R, H = BUTTONS[kw["button"]]
        m = P.anode_maps(kw["maps"], P.grid(R, H, int(n)), P.electrodes(H))
        f = OUT / f"furnace_{name}{tag}_n{int(n)}.json"
        f.write_text(json.dumps(dict(json.loads(f.read_text()), landed={k: m[k] for k in ("current_fraction", "heat_fraction", "current_total", "heat_total", "pressure_force")},
                                     arc_pressure_max=float(m["pressure"].max())), indent=1))


SS304 = dict(T_sol=1670.0, T_liq=1730.0, rho=6926.0, beta=1.0e-4, mu=6.0e-3, k_300=13.0, k_sol=35.6, k_liq=17.8, cp_sol=699.0, cp_liq=795.0, latent=2.678e5,
             sigma_e=7.7e5, emissivity=0.3, h_contact=10.0, arc_efficiency=0.8, vapour={"steel": (6.1210, -18836.0, 55.85e-3, 1.0)})
# Kim, ANL-75-55 (1975), Tables 2, 7, 10, 11 and Eq. 13 (vapour pressure) (304L; viscosity is iron's, liquid k estimated by Kim); sigma_e, emissivity and the
# bottom conductance (plate on an insulating support) are assumed; arc efficiency 0.8 from Zacharia & David (1991) Table 2.


def enough_steps(ratio, steps, tries=20):
    """(steps, ratio) with ``ratio(steps)``, the largest sampled ratio of the step to the recommended one, at most 1; ``steps`` is a multiple of 10."""
    for _ in range(tries):
        r = float(ratio(steps))
        if not (np.isfinite(r) and r > 0):
            raise FloatingPointError(f"the ratio of the step to the recommended one is {r} in a run of {steps} steps")
        if r <= 1.0:
            return steps, r
        steps = int(np.ceil(1.1 * r * steps / 10)) * 10
    raise RuntimeError(f"no stable step found in {tries} runs")


def gradcheck(n=12, t_end=3.0, current=115.0):
    """No-flow derivative check of melt fraction and enthalpy against contact conductance and heat fraction: reverse mode
    with and without checkpointing, forward mode and central differences at four step sizes."""
    import jax

    R, H = BUTTONS["3.4cm3"]
    pool = P.Pool(R, H, P.electrodes(H), lambda t: jnp.full(4, float(current)), n=int(n), h_contact=1e4, flow=False)
    trial = jax.jit(lambda s, n: pool.advance(s, t_end / n, n, ratio=True)[1], static_argnums=1)
    # the recommended step falls as the metal melts; checked at the nominal parameters, the perturbed runs take the same step
    steps, ratio = enough_steps(lambda n: trial(pool.init(), n), int(np.ceil(t_end / pool.timestep(pool.init()) / 10)) * 10)
    dt = t_end / steps
    print(f"{steps} steps of {dt:.3g} s, largest sampled ratio to the recommended step {ratio:.3f}")
    dV = pool.d[0] * pool.d[1] * pool.d[2]

    def state(par, ckpt):
        s, step = dict(pool.init(), par=par), (lambda i, y: P.ssprk3(pool.euler, y, dt))
        if ckpt:
            body = jax.checkpoint(lambda x: jax.lax.fori_loop(0, 10, step, x))
            return jax.lax.fori_loop(0, steps // 10, lambda i, x: body(x), s)
        return jax.lax.fori_loop(0, steps, step, s)

    outputs = dict(melt=lambda par, ckpt=True: ((pool.thermo(state(par, ckpt)["h"])[1] * dV).sum() / (pool.metal * dV).sum()),
                   enthalpy=lambda par, ckpt=True: (state(par, ckpt)["h"] * pool.metal * dV).sum())
    base = {k: jnp.asarray(1.0) for k in ("h_contact", "arc_efficiency", "dgamma_dT", "current")}
    out = dict(steps=steps, step_ratio=ratio)
    for name, fn in outputs.items():
        rev, rev0 = jax.jit(jax.grad(fn))(base), jax.jit(jax.grad(lambda p: fn(p, False)))(base)
        for k in ("h_contact", "arc_efficiency"):
            fwd = jax.jvp(lambda x: fn(dict(base, **{k: x})), (jnp.asarray(1.0),), (jnp.asarray(1.0),))[1]
            fd = {e: (float(fn(dict(base, **{k: jnp.asarray(1 + e)}))) - float(fn(dict(base, **{k: jnp.asarray(1 - e)})))) / (2 * e) for e in (2e-2, 2e-3, 2e-4, 2e-5)}
            out[f"{name}/{k}"] = dict(value=float(fn(base)), reverse=float(rev[k]), reverse_no_checkpoint=float(rev0[k]), forward=float(fwd), central=fd)
            print(name, k, out[f"{name}/{k}"], flush=True)
    (OUT / f"gradcheck_noflow_n{int(n)}_t{t_end:g}_I{float(current):g}.json").write_text(json.dumps(out, indent=1))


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


def balance_drop():
    """Sessile-drop balance over contact conductance, landed power, contact angle and the evaporation bound."""
    rows = []
    powers = {"arc_prescribed": (4700.0, 9.5e7), "arc_thermionic": (4650.0, 5.6e7), "calorimetric_low": (3900.0, 9.5e7 * 3900 / 4700), "calorimetric_high": (6300.0, 9.5e7 * 6300 / 4700)}
    for vol in (3.4e-6, 25e-6):
        for theta in (120.0, 150.0, 170.0):
            for src, (power, q) in powers.items():
                for film in (1e-3, 3e-4, 0.0):
                    for hc in np.geomspace(300.0, 3e4, 21):
                        b = P.drop_balance(vol, power, hc, np.deg2rad(theta), film=film, q_peak=q)
                        Tb, Tp, As = b["T_bulk"], b["T_peak"], min(4 * np.pi * 2.5e-3**2, b["free_area"])
                        al = {k: float((f(Tb) * (b["free_area"] - As) + f(Tp) * As) * 1e6) for k, f in
                              dict(al_vacuum_mg_s=M.al_flux_vacuum, al_film_mg_s=lambda T, film=film: float(M.evaporation(T, film or 1e-3)[0]["Al"])).items()}
                        rows.append(dict(volume_cm3=vol * 1e6, theta=theta, source=src, power=power, q_peak=q, film=film, h_contact=float(hc), **al,
                                         **{k: x if isinstance(x, bool) else float(x) for k, x in b.items()}))
    (OUT / "balance_drop.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        if r["theta"] == 150.0 and r["film"] == 1e-3:
            print("%4.1f cm3 %-18s h=%7.0f melt=%.2f skull=%5.2f mm Tbulk=%4.0f Tpeak=%4.0f %s Prad=%4.0f Pev=%4.0f Ph=%4.0f Al %.3g/%.3g mg/s" % (
                r["volume_cm3"], r["source"], r["h_contact"], r["melt_fraction"], r["skull"] * 1e3, r["T_bulk"], r["T_peak"], "BOILS" if r["boils"] else "     ",
                r["P_rad"], r["P_evap"], r["P_hearth"], r["al_film_mg_s"], r["al_vacuum_mg_s"]))


PROPERTY_SPREAD = {  # low / high from the sources opened (results/pool/PROPERTIES.md)
    "dgamma_dT": (-2.6e-4, -1.4e-4), "mu": (3.25e-3, 8.0e-3), "k_liq": (29.8, 34.6), "cp_liq": (730.0, 930.0), "rho": (3920.0, 4123.0),
    "gamma": (1.353, 1.497), "emissivity": (0.30, 0.45), "k_sol": (21.0, 28.0), "T_liq": (1923.0, 1946.5), "latent": (2.86e5, 3.3e5)}


def property_spread(h=7.5e3, power=4700.0, q_peak=9.5e7):
    """Spread of the surface speed estimate u_M, hot-spot excess, melt fraction and peak temperature over the property ranges."""
    v = M.V
    def uM(o):
        w = {**v, **o}
        alpha, nu = w["k_liq"] / (w["rho"] * w["cp_liq"]), w["mu"] / w["rho"]
        return np.sqrt(abs(w["dgamma_dT"]) * q_peak * np.sqrt(alpha * nu) / (w["mu"] * w["k_liq"]))
    base = {vol: P.drop_balance(vol, power, h, q_peak=q_peak) for vol in (3.4e-6, 25e-6)}
    rows, out = [], ["# Property spread carried into the two most sensitive results", "",
                     f"Sessile-drop balance at h = {h:g} W/m2K, {power:g} W landed, q_peak {q_peak:.2g} W/m2, film 1 mm; u_M the thermocapillary estimate.", "",
                     "| property | value | u_M / base | 3.4 cm3 melt fraction | 3.4 cm3 T peak (K) | 25 cm3 melt fraction |", "|---|---|---|---|---|---|",
                     f"| base | - | 1.00 | {base[3.4e-6]['melt_fraction']:.3f} | {base[3.4e-6]['T_peak']:.0f} | {base[25e-6]['melt_fraction']:.3f} |"]
    for k, vals in PROPERTY_SPREAD.items():
        for val in vals:
            o = {k: val}
            if k == "T_liq":
                o["T_sol"] = v["T_sol"] + val - v["T_liq"]
            b3, b25 = (P.drop_balance(vol, power, h, q_peak=q_peak, **o) for vol in (3.4e-6, 25e-6))
            rows.append(dict(property=k, value=val, uM_ratio=float(uM(o) / uM({})), melt34=b3["melt_fraction"], Tpeak34=b3["T_peak"], melt25=b25["melt_fraction"]))
            out.append(f"| {k} | {val:g} | {rows[-1]['uM_ratio']:.2f} | {b3['melt_fraction']:.3f} | {b3['T_peak']:.0f} | {b25['melt_fraction']:.3f} |")
    r = np.array([x["uM_ratio"] for x in rows])
    lo, hi = np.sqrt(sum(min(x - 1, 0) ** 2 for x in r)), np.sqrt(sum(max(x - 1, 0) ** 2 for x in r))
    out += ["", f"u_M, all properties in quadrature: -{lo * 100:.0f} % / +{hi * 100:.0f} %."]
    (OUT / "property_spread.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


def decay_metrics(t, cov, upto=0.3):
    """Early exponential decay rate of the normalised tracer deviation (fit of ln cov while cov > ``upto``) and the
    time at which it first falls below 0.2."""
    t, cov = np.asarray(t), np.asarray(cov) / cov[0]
    early = cov > upto
    early[np.argmax(~early):] = False if (~early).any() else early[np.argmax(~early):]
    rate = float(-np.polyfit(t[early], np.log(cov[early]), 1)[0]) if early.sum() >= 3 else float("nan")
    below = np.nonzero(cov < 0.2)[0]
    return rate, (float(t[below[0]]) if len(below) else None)


def mixing_placements(case, n=32, t_run=4.0, t_start=40.0, top=4.0, tag=""):
    """Restart a furnace run from its saved end state and follow three tracer placements (lower half, x < 0, y < 0)
    for ``t_run`` s. The deviation is measured only on cells that were liquid when the tracer was released and are still
    liquid, so newly melted cells do not enter. Writes mixing_<case>_n<n>.json."""
    kw = dict(furnace_cases()[case])
    if "maps" in kw:
        kw["maps"] = arcmap(kw["maps"])
        kw.setdefault("cur", lambda t: jnp.ones(4))
    R, H = BUTTONS[kw.pop("button")]
    for k in ("t_melt", "t_mix", "nel"):
        kw.pop(k, None)
    cur = kw.pop("cur")
    pool = P.Pool(R, H, P.electrodes(H), cur, n=int(n), top=float(top), **kw)
    d = np.load(OUT / f"furnace_{case}{tag}_n{int(n)}.npz")
    T, f, U = (jnp.asarray(d[k], float) for k in ("T", "f", "U"))
    v = pool.v
    h = jnp.where(T < v["T_sol"], v["cp_sol"] * T, jnp.where(f < 1.0, pool.hs + f * (pool.hl - pool.hs), pool.hl + v["cp_liq"] * (T - v["T_liq"])))
    s = dict(pool.init(), h=h, U=U, t=jnp.asarray(float(t_start)))
    s["uf"] = tuple(P._favg(U[i], i) for i in range(3))
    s = pool.run(s, 0.05)  # let the projection settle the restored velocities
    f0 = np.asarray(pool.thermo(s["h"])[1]) > 0.99
    X, Y, Z = pool.g["X"], pool.g["Y"], pool.g["Z"]
    zmid = float(np.median(Z[f0]))
    res = {}
    for label, blob in dict(lower_half=Z < zmid, x_negative=X < 0, y_negative=Y < 0).items():
        st = dict(s, c=jnp.asarray((blob & f0) * 1.0))
        t, cov, end = [], [], float(st["t"]) + t_run
        while float(st["t"]) < end - 1e-9:
            m = f0 & (np.asarray(pool.thermo(st["h"])[1]) > 0.99)
            c = np.asarray(st["c"])[m]
            t.append(float(st["t"]) - float(s["t"]))
            cov.append(float(c.std() / max(c.mean(), 1e-30)))
            st = pool.march(st, 20, end)
        rate, t20 = decay_metrics(t, cov)
        res[label] = dict(rate_per_s=rate, time_to_20pc_s=t20, history=list(zip(t, (np.asarray(cov) / cov[0]).tolist())))
        print(case, label, "rate %.2f /s, time to 20 %% %s s" % (rate, t20), flush=True)
    (OUT / f"mixing_{case}{tag}_n{int(n)}.json").write_text(json.dumps(res, indent=1))


def rayleigh_taylor(n=64, c1=0.02, lam=4e-3, t_end=0.5):
    """Ti-Ta liquid (3400 K, frozen), Ta-richer layer c1 above pure Ti, interface at mid-height displaced by 0.01 lam cos(k x),
    quasi-2-D (2 cells in y), free-slip walls. Growth rate of the cos(kx) part of w at the interface, from the slope of its
    logarithm while the displacement is below lam/20, against the viscous estimate sqrt(A g k + nu^2 k^4) - nu k^2."""
    R, H = 2 * lam, 2.5 * lam
    rho = M.ELEMENTS["Ti"][3]
    pool = P.Pool(R, H, P.electrodes(H, n=1), lambda t: jnp.zeros(1), n=int(n), margin=0.5, ny=2, slip_y=(0, 1), frozen=True, film=None,
                  forces=("buoyancy",), alloy=("Ti", "Ta"), rho=rho, beta=0.0)
    k, X, Z = 2 * np.pi / lam, pool.g["X"], pool.g["Z"]
    s = pool.init(3400.0)
    s["c"] = jnp.asarray(c1 * 0.5 * (1 + np.tanh((Z - H / 2 - 0.01 * lam * np.cos(k * X)) / pool.d[0])))
    s["h"] = pool.enthalpy(3400.0 + 0 * s["c"], s["c"])
    iz, mode = int(np.argmin(np.abs(pool.g["z"] - H / 2))), np.cos(k * pool.g["x"])
    t, a = [], []
    while float(s["t"]) < t_end:
        s = pool.march(s, 20, t_end)
        t.append(float(s["t"])); a.append(float((np.asarray(s["U"][2, :, :, iz]).mean(1) * mode).sum() / (mode**2).sum()))
    t, a = np.array(t), np.abs(np.array(a))
    eta = np.cumsum(a * np.gradient(t))  # displacement grown since the start
    fit = (eta < lam / 20) & (t > 0.2 * t[eta < lam / 20].max())
    sigma = float(np.polyfit(t[fit], np.log(a[fit]), 1)[0])
    rho1 = 1 / ((1 - c1) / rho + c1 / M.ELEMENTS["Ta"][3])
    A, nu = (rho1 - rho) / (rho1 + rho), pool.v["mu"] / rho
    est = np.sqrt(A * M.G * k + nu**2 * k**4) - nu * k**2
    return dict(n=int(n), sigma=sigma, estimate=float(est), inviscid=float(np.sqrt(A * M.G * k)), atwood=float(A), k_delta=float(k * pool.d[0]),
                history=list(zip(t.tolist(), a.tolist())))


def butler_split(pool, s):
    """Surface stress magnitudes from the temperature and from the composition gradients (Butler gamma), N/m2, rms over
    the liquid top: |dgamma/dT grad T_s| and |dgamma/dx grad x|."""
    T, f = pool.thermo(s["h"], s["c"])
    Ts, x = pool.surface(T, pool.conductivity(T, f), s["t"], c=s["c"])[0], pool.x_top(s["c"])
    gT = (M.butler(Ts + 0.5, x, *pool.alloy) - M.butler(Ts - 0.5, x, *pool.alloy))  # d gamma/dT by a 1 K difference
    grad = lambda a: np.stack(np.gradient(np.asarray(a), pool.d[0], pool.d[1]))
    th = np.asarray(gT) * grad(Ts)
    so = grad(M.butler(Ts, x, *pool.alloy)) - th  # the rest of the surface-tension gradient is solutal
    top = np.asarray(f[..., -1]) > 0.99
    rms = lambda a: float(np.sqrt((a[:, top] ** 2).sum(0).mean())) if top.any() else 0.0
    return dict(thermal=rms(th), solutal=rms(so))


def solutal_marangoni(n=32, top=64.0, c1=0.1, a=2e-3, t_end=0.05):
    """Ti-Al liquid at a uniform 2300 K (frozen), an Al-richer Gaussian patch c1 exp(-r^2/2a^2) in the top 0.5 mm, Marangoni
    force only (Butler surface tension; no thermal gradient). Surface flow direction (radial component) and the peak surface
    speed against the boundary-layer estimate u = (dgamma^2/(rho mu a))^(1/3), dgamma = gamma(0) - gamma(c1)."""
    R, H = BUTTONS["3.4cm3"]
    pool = P.Pool(R, H, P.electrodes(H), lambda t: jnp.zeros(4), n=int(n), top=float(top), frozen=True, film=None, forces=("marangoni",),
                  alloy=("Ti", "Al"), rho=M.ELEMENTS["Ti"][3])
    g = pool.g
    s = pool.init(2300.0)
    s["c"] = jnp.asarray(c1 * np.exp(-(g["X"] ** 2 + g["Y"] ** 2) / (2 * a**2)) * (g["Z"] > H - 5e-4) * g["metal"])
    s["h"] = pool.enthalpy(2300.0 + 0 * s["c"], s["c"])
    log = []
    s = pool.run(s, float(t_end), chunk=20, log=log)
    U = np.asarray(s["U"])[:2, :, :, -1]
    r = np.hypot(g["X"], g["Y"])[..., 0]
    ur = (U[0] * g["X"][..., 0] + U[1] * g["Y"][..., 0]) / np.maximum(r, 1e-12)
    xs = [float(M.mole_fraction(cc, "Ti", "Al")) for cc in (0.0, c1)]
    dg = float(M.butler(2300.0, xs[0], "Ti", "Al") - M.butler(2300.0, xs[1], "Ti", "Al"))
    est = (dg**2 / (pool.v["rho"] * pool.v["mu"] * a)) ** (1 / 3)
    ring = (r > 0.5 * a) & (r < 2 * a) & g["metal"][..., 0]
    return dict(n=int(n), top=float(top), dgamma=dg, estimate=est, u_surface_max=float(np.hypot(*U).max()), u_radial_mean_ring=float(ur[ring].mean()),
                outward=bool(ur[ring].mean() > 0), history=[(m["t"], m["u_surface"]) for m in log])


def composition_verify():
    """results/pool/composition_verification.json: diffusion couple (both directions, three grids), Rayleigh-Taylor growth
    (two grids) and solutal Marangoni direction and speed."""
    sys.path.insert(0, str(ROOT / "tests"))
    from test_pool import couple

    out = {f"couple_axis{ax}_n{n}": couple(n, ax) for ax in (2, 0) for n in (16, 32, 64)}
    out.update({f"rt_n{n}": rayleigh_taylor(n) for n in (32, 64)})
    out.update({f"solutal_top{t:g}": solutal_marangoni(top=t) for t in (16.0, 64.0)})
    (OUT / "composition_verification.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: (v if not isinstance(v, dict) else {a: b for a, b in v.items() if a != "history"}) for k, v in out.items()}, indent=1))


def flip(pool, s):
    """Turn the button over: h and c mirrored in z onto the same graded grid, conservatively (the column integral of each
    field is mirrored, F'(z) = F(H) - F(H - z), and differenced on the cell faces), at rest on the hearth."""
    dz, H = np.asarray(pool.d[2]), pool.g["H"]
    zf = np.concatenate([[0.0], np.cumsum(dz)])

    def mirror(a):
        F = np.concatenate([np.zeros(np.shape(a)[:-1] + (1,)), np.cumsum(np.asarray(a) * dz, -1)], -1)
        G = np.apply_along_axis(lambda col: col[-1] - np.interp(H - zf, zf, col), -1, F)
        return jnp.asarray(np.diff(G, axis=-1) / dz)
    return dict(pool.init(), h=mirror(s["h"]), c=mirror(s["c"]), t=s["t"], par=s["par"])


def remelt(name, button="3.4drop", alloy=("Ti", "Nb"), c_layer=0.3, layer=1 / 3, melts=5, t_on=60.0, t_off=40.0, pattern="steady", n=32, top=16.0):
    """Melt-solidify-flip-remelt sequence of a binary button: B-rich layer (mass fraction c_layer) in the bottom ``layer`` of the
    height, the rest pure A; four Gaussian arcs, two-state contact, ``melts`` melts of t_on s with t_off s of cooling after each,
    flipped between melts. ``pattern``: 'steady' 4 x 115 A or 'stepped' the published 50/20/30/40 A turned every 1 s, scaled
    to 460 A. Records the standard deviation of c over the whole button and over the liquid, per melt."""
    R, H = BUTTONS[button]
    cur = (lambda t: jnp.full(4, 115.0)) if pattern == "steady" else rotating(1.0, 460.0 / 140.0)
    pool = P.Pool(R, H, P.electrodes(H), cur, n=int(n), top=float(top), h_contact=1e3, h_liquid=3e4, alloy=alloy, rho=M.ELEMENTS[alloy[0]][3])
    s = pool.init()
    s["c"] = jnp.asarray((pool.g["Z"] < layer * H) * c_layer * pool.g["metal"])
    s["h"] = pool.enthalpy(300.0 + 0 * s["c"], s["c"])
    s["par"] = {k: jnp.asarray(1.0) for k in ("h_contact", "arc_efficiency", "dgamma_dT", "current")}
    rows, t0 = [], time.time()
    for k in range(int(melts)):
        log = []
        s = pool.run(s, float(t_on), log=log)
        end = pool.diagnose(s)
        s["par"] = dict(s["par"], current=jnp.asarray(0.0))
        s = pool.run(s, float(t_off))
        cold = pool.diagnose(s)
        rows.append(dict(melt=k + 1, t=end["t"], melt_fraction=end["melt_fraction"], c_sd_liquid=end["c_sd_liquid"], c_sd_hot=end["c_sd"], c_sd_solid=cold["c_sd"],
                         melt_left=cold["melt_fraction"], c_mean=cold["c_mean"], T_surf_max=end["T_surf_max"], history=[(m["t"], m["melt_fraction"], m["c_sd"], m["c_sd_liquid"]) for m in log]))
        print(name, rows[-1] | {"history": None}, flush=True)
        s = flip(pool, s)
        s["par"] = dict(s["par"], current=jnp.asarray(1.0))
    res = dict(case=name, button=button, R=R, H=H, alloy=alloy, c_layer=c_layer, layer=layer, t_on=t_on, t_off=t_off, pattern=pattern, n=int(n), top=float(top),
               c_sd_initial=float(np.sqrt(layer * (1 - layer)) * c_layer), melts=rows, wall_s=time.time() - t0, source="prescribed Gaussian spots (pre-fix)")
    (OUT / f"remelt_{name}_n{int(n)}.json").write_text(json.dumps(res, indent=1))


REMELTS = {f"{b}_{p}_t{t:g}": dict(button=b, pattern=p, t_on=t) for b in ("3.4drop", "10drop") for p, ts in (("steady", (30.0, 60.0, 120.0)), ("stepped", (60.0,))) for t in ts}
for B, cl in (("Ta", 0.3), ("Al", 0.12)):  # large density and melting-point contrast (Ta); solutal Marangoni (Al lowers gamma)
    REMELTS[f"3.4drop_Ti{B}_t30"] = dict(button="3.4drop", pattern="steady", t_on=30.0, t_off=20.0, melts=3, alloy=("Ti", B), c_layer=cl)
REMELTS["3.4drop_steady_t30_reduced"] = dict(button="3.4drop", pattern="steady", t_on=30.0, t_off=20.0, melts=3, top=8.0)  # first result, n 24


def piece(name, alloy=("Ti", "Ta"), side=2e-3, where="bottom", t_pre=20.0, t_run=90.0, button="3.4drop", n=32, top=16.0):
    """A cube of pure B (``side``) put into a molten A button after t_pre s of melting at 4 x 115 A (two-state contact), at
    the bottom of the liquid (where a dense piece sinks) or on the top surface; dissolution followed for t_run s.
    Records the B mass still in cells with c > 0.5 and the mass-transfer estimate of the dissolution time."""
    R, H = BUTTONS[button]
    pool = P.Pool(R, H, P.electrodes(H), lambda t: jnp.full(4, 115.0), n=int(n), top=float(top), h_contact=1e3, h_liquid=3e4, alloy=alloy, rho=M.ELEMENTS[alloy[0]][3])
    t0 = time.time()
    s = pool.run(pool.init(), float(t_pre))
    T, f = (np.asarray(a) for a in pool.thermo(s["h"], s["c"]))
    g = pool.g
    zb = float(g["Z"][..., :][(f > 0.99)].min()) if (f > 0.99).any() else 0.5 * H
    z0 = zb if where == "bottom" else H - side
    cube = (np.abs(g["X"]) < side / 2) & (np.abs(g["Y"]) < side / 2) & (g["Z"] >= z0) & (g["Z"] < z0 + side)
    c = np.where(cube, 1.0, np.asarray(s["c"]))
    s = dict(s, c=jnp.asarray(c), h=jnp.where(jnp.asarray(cube), pool.enthalpy(jnp.asarray(T), 1.0 + 0 * jnp.asarray(T)), s["h"]),
             U=jnp.where(jnp.asarray(cube)[None], 0.0, s["U"]))
    dV = np.asarray(pool.d[0] * pool.d[1] * pool.d[2]) + 0 * c
    rhoB = M.ELEMENTS[alloy[1]][3]
    m0 = float((c * dV * cube).sum())
    rows = []
    while float(s["t"]) < t_pre + t_run - 1e-9:
        s = pool.run(s, min(1.0, t_pre + t_run - float(s["t"])))
        d, cc = pool.diagnose(s), np.asarray(s["c"])
        rows.append(dict(t=d["t"] - t_pre, undissolved=float((cc * dV * (cc > 0.5)).sum()) / m0, c_sd_liquid=d["c_sd_liquid"], u_rms=d["u_rms"], melt_fraction=d["melt_fraction"]))
        print(name, rows[-1], flush=True)
    # mass-transfer estimate: Ranz-Marshall Sh = 2 + 0.6 Re^(1/2) Sc^(1/3) on the cube, u the rms liquid speed, saturation at
    # the liquidus composition of the mean liquid temperature
    v = pool.v
    nu, u = v["mu"] / v["rho"], float(np.mean([r["u_rms"] for r in rows]))
    Sh = 2 + 0.6 * np.sqrt(u * side / nu) * (nu / pool.D) ** (1 / 3)
    T, f = (np.asarray(a) for a in pool.thermo(s["h"], s["c"]))
    Tl = float(T[f > 0.99].mean())
    csat = float(np.interp(Tl, np.asarray(pool.lens[0]), np.asarray(pool.lens[1])))
    t_est = rhoB * side / (6 * Sh * pool.D / side * v["rho"] * csat)
    below = [r["t"] for r in rows if r["undissolved"] < 0.1]
    res = dict(case=name, alloy=alloy, side=side, where=where, t_pre=t_pre, n=int(n), top=float(top), rows=rows, u_rms=u, Sh=float(Sh), T_liquid_mean=Tl, c_saturation=csat,
               t_dissolve_estimate_s=float(t_est), t_dissolve_90pc_s=below[0] if below else None, wall_s=time.time() - t0,
               # a dense piece on the surface sinks at the drag-limited speed sqrt(4 side g (rhoB - rho)/(3 C_d rho)), C_d = 1 [assumed]
               settling_time_s=float((H - side - zb) / np.sqrt(4 * side * M.G * (rhoB - v["rho"]) / (3 * v["rho"]))) if where == "top" else None, source="prescribed Gaussian spots (pre-fix)")
    (OUT / f"piece_{name}_n{int(n)}.json").write_text(json.dumps(res, indent=1))


def tial(name="tial", button="3.4drop", t_end=60.0, n=32, top=16.0, al_wt=0.06):
    """Ti + Al from elemental pieces: a cube of Al (al_wt of the button mass) on top of a cold Ti button, 4 x 115 A,
    two-state contact, 1 mm argon film. Thermal and solutal surface stresses (Butler), composition spread and Al lost."""
    R, H = BUTTONS[button]
    pool = P.Pool(R, H, P.electrodes(H), lambda t: jnp.full(4, 115.0), n=int(n), top=float(top), h_contact=1e3, h_liquid=3e4, alloy=("Ti", "Al"), rho=M.ELEMENTS["Ti"][3])
    g, t0 = pool.g, time.time()
    mAl = al_wt / (1 - al_wt) * M.ELEMENTS["Ti"][3] * np.pi * R**2 * H
    side = (mAl / M.ELEMENTS["Al"][3]) ** (1 / 3)
    cube = (np.abs(g["X"]) < side / 2) & (np.abs(g["Y"]) < side / 2) & (g["Z"] > H - side)
    s = pool.init()
    s["c"] = jnp.asarray(cube * 1.0)
    s["h"] = pool.enthalpy(300.0 + 0 * s["c"], s["c"])
    rows = []
    while float(s["t"]) < t_end - 1e-9:
        log = []
        s = pool.run(s, min(2.0, t_end - float(s["t"])), log=log)
        d = pool.diagnose(s)
        rows.append(dict(t=d["t"], melt_fraction=d["melt_fraction"], c_mean=d["c_mean"], c_sd=d["c_sd"], c_sd_liquid=d["c_sd_liquid"], T_surf_max=d["T_surf_max"],
                         u_surface=d["u_surface"], al_loss_kg_s=d["al_loss_kg_s"], **butler_split(pool, s)))
        print(name, rows[-1], flush=True)
    res = dict(case=name, button=button, al_wt=al_wt, side=side, n=int(n), top=float(top), rows=rows, wall_s=time.time() - t0, source="prescribed Gaussian spots (pre-fix)",
               al_lost_mg=float(np.trapezoid([0.0] + [r["al_loss_kg_s"] for r in rows], [0.0] + [r["t"] for r in rows]) * 1e6))
    (OUT / f"alloy_{name}_n{int(n)}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    cmd = sys.argv[1]
    if cmd == "case":
        case(sys.argv[2], *(int(a) for a in sys.argv[3:4]))
    elif cmd == "scaling":  # python studies.py scaling NAME n [extra top factor]
        kw = scaling()[sys.argv[2]]
        if len(sys.argv) > 4:
            kw = dict(kw, top=float(sys.argv[4]))
        simulate("scaling_" + sys.argv[2] + (f"_top{sys.argv[4]}" if len(sys.argv) > 4 else ""), n=int(sys.argv[3]), **kw)
    elif cmd == "arc":  # python studies.py arc FILE.npz [n] [h_contact]
        arc(*sys.argv[2:5])
    elif cmd == "topres":  # python studies.py topres TOP [n] [t_end] [tag]
        topres(*(float(a) for a in sys.argv[2:5]), **({"tag": sys.argv[5]} if len(sys.argv) > 5 else {}))
    elif cmd == "uM":  # python studies.py uM CURRENT SIGMA_Q TOP n: thermocapillary scaling runs
        I, a, top, n = (float(x) for x in sys.argv[2:6])
        topres(top, n, 0.5, I, a * 1e-3, tag=f"_uM_I{I:g}_a{a:g}")
    elif cmd == "gradients":  # python studies.py gradients n t_end h_contact
        gradients(int(sys.argv[2]), *(float(a) for a in sys.argv[3:6]))
    elif cmd == "furnace":  # python studies.py furnace NAME [n] [top]
        furnace(sys.argv[2], *sys.argv[3:6])
    elif cmd == "turbulence":  # python studies.py turbulence NAME n top t_spin t_rec every les
        turbulence(sys.argv[2], *(float(x) for x in sys.argv[3:9]))
    elif cmd == "depression":
        depression()
    elif cmd == "furnace_list":
        print("\n".join(furnace_cases()))
    elif cmd == "mixing":  # python studies.py mixing CASE [n] [t_run] [t_start] [top]
        mixing_placements(sys.argv[2], *(float(a) for a in sys.argv[3:7]))
    elif cmd == "gradcheck":  # python studies.py gradcheck n t_end current
        gradcheck(int(sys.argv[2]), *(float(a) for a in sys.argv[3:5]))
    elif cmd == "balance_arc":
        balance_arc(*sys.argv[2:])
    elif cmd == "remelt":  # python studies.py remelt NAME [n]: an entry of REMELTS
        remelt(sys.argv[2], n=int(sys.argv[3]) if len(sys.argv) > 3 else 32, **REMELTS[sys.argv[2]])
    elif cmd == "piece":  # python studies.py piece B WHERE [n]
        piece(f"{sys.argv[2]}_{sys.argv[3]}", alloy=("Ti", sys.argv[2]), where=sys.argv[3], n=int(sys.argv[4]) if len(sys.argv) > 4 else 32)
    elif cmd == "tial":  # python studies.py tial [n] [t_end]
        tial(n=int(sys.argv[2]) if len(sys.argv) > 2 else 32, t_end=float(sys.argv[3]) if len(sys.argv) > 3 else 60.0)
    elif cmd == "list":
        print("\n".join(scaling()))
    else:
        {"balance": balance, "verify": verify, "balance_drop": balance_drop, "property_spread": property_spread, "composition_verify": composition_verify}[cmd]()
