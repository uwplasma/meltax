"""Melt-pool results for results/pool/: python run_pool.py {balance,verify,case NAME [n]}."""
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
        out[f"stefan_nz{nz}"] = float(pool.thermo(s["h"])[1][0, 0].sum()) * pool.d[2] / exact - 1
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
    for n in (24, 48):
        g, el = P.grid(8e-3, 8e-3, n), P.electrodes(8e-3, n=1)
        J, B = P.em_basis(g, el, 2e-3, 6e5)
        kk, r, dA = g["n"][2] // 2, np.hypot(g["X"], g["Y"])[..., 0], g["d"][0] * g["d"][1]
        Bth = (-B[0, 0, ..., kk] * g["Y"][..., 0] + B[0, 1, ..., kk] * g["X"][..., 0]) / r
        out[f"ampere_relerr_n{n}"] = max(abs(Bth[np.abs(r - rr) < 0.6 * g["d"][0]].mean() / (M.MU0 * (J[0, 2, ..., kk] * (r <= rr)).sum() * dA / (2 * np.pi * rr)) - 1)
                                         for rr in (2e-3, 4e-3, 6e-3))
    (OUT / "verification.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def case(name, n=32, t_melt=20.0, t_mix=10.0):
    """Melt for t_melt seconds, then follow a tracer that starts in the lower half of the liquid."""
    button, nel, cur, over = CASES[name]
    R, H = BUTTONS[button]
    t0 = time.time()
    pool = P.Pool(R, H, P.electrodes(H, n=nel), cur, n=n, **over)
    s, log = pool.init(), []
    s = pool.run(s, t_melt, log=log)
    T, f = pool.thermo(s["h"])
    zc = (np.asarray(f) > 0.99) * pool.g["Z"]
    zmid = float(np.median(pool.g["Z"][np.asarray(f) > 0.99])) if (np.asarray(f) > 0.99).any() else 0.0
    s["c"] = jnp.asarray(((pool.g["Z"] < zmid) & (np.asarray(f) > 0.99)) * 1.0)
    mix = [pool.diagnose(s)]
    s = pool.run(s, t_mix, chunk=50, log=mix)
    T, f = pool.thermo(s["h"])
    _, (lor, buo, mar) = pool.force(T, f, s["t"])
    liq, top = np.asarray(f) > 0.99, np.asarray(f[..., -1]) > 0.99
    Ts, dA = np.asarray(T[..., -1]), pool.d[0] * pool.d[1]
    cov = np.array([m["cov"] for m in mix]) / max(mix[0]["cov"], 1e-30)
    tm = np.array([m["t"] for m in mix]) - mix[0]["t"]
    below = np.nonzero(cov < 0.05)[0]
    res = dict(case=name, n=n, grid=pool.g["n"], dx_mm=pool.d[0] * 1e3, wall_s=time.time() - t0, final=mix[-1],
               melt_history=[(m["t"], m["melt_fraction"], m["T_max"], m["u_max"], m["u_rms"]) for m in log],
               mixing_time_s=float(tm[below[0]]) if len(below) else None, cov_end=float(cov[-1]), cov_history=list(zip(tm.tolist(), cov.tolist())),
               force_max=dict(lorentz=float(jnp.sqrt((lor**2).sum(0)).max()), buoyancy=float(jnp.abs(buo).max()), marangoni_top_cell=float(jnp.sqrt((mar**2).sum(0)).max())),
               force_rms_liquid=dict(lorentz=float(np.sqrt((np.asarray(lor) ** 2).sum(0)[liq].mean())) if liq.any() else 0.0,
                                     buoyancy=float(np.sqrt((np.asarray(buo) ** 2)[liq].mean())) if liq.any() else 0.0),
               T_surface=dict(max=float(Ts[top].max()) if top.any() else None, min=float(Ts[top].min()) if top.any() else None),
               skull_mm=dict(mean=mix[-1]["skull_mean"] * 1e3, centre=float(((1 - f) * pool.metal).sum(-1)[n // 2, n // 2] * pool.d[2] * 1e3)),
               al_loss_g_per_s=dict(vacuum=float((M.al_flux_vacuum(Ts) * top).sum() * dA * 1e3),
                                    argon_film_1mm=float((M.al_flux_diffusion(Ts, 1e-3) * top).sum() * dA * 1e3)))
    (OUT / f"case_{name}_n{n}.json").write_text(json.dumps(res, indent=1))
    np.savez_compressed(OUT / f"case_{name}_n{n}.npz", T=np.asarray(T, np.float32), f=np.asarray(f, np.float32), U=np.asarray(s["U"], np.float32),
                        c=np.asarray(s["c"], np.float32), x=pool.g["x"], z=pool.g["z"])
    print(name, n, {k: res[k] for k in ("wall_s", "mixing_time_s", "cov_end", "force_max", "T_surface", "skull_mm", "al_loss_g_per_s")}, res["final"])


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    cmd = sys.argv[1]
    if cmd == "case":
        case(sys.argv[2], *(int(a) for a in sys.argv[3:4]))
    else:
        {"balance": balance, "verify": verify}[cmd]()
