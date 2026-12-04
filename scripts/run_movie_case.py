"""Time histories for the README film: the arc relaxing to its steady state and the button melting, stirring and freezing.

    python scripts/run_movie_case.py arc CASE [fine_um=250] [snapshots=360] [out=movie_data/arc_CASE.npz] [key=value ...]
    python scripts/run_movie_case.py pool MAPS.npz [n=32] [out=movie_data/pool.npz] [key=value ...]

arc: the furnace case of scripts/run_arc.py, one field update (em_every flow steps) between snapshots, then solve() to the
steady rule of run_arc.py. The marching is pseudo-time with a local
temperature step: the snapshots show the relaxation from the initial hot channel, not a physical ignition transient.
Saves T and u per snapshot (float16), the monitors, and the full steady fields with anode maps (diagnostics()).

pool: the 3.4 cm3 button of run_pool.py driven by the anode maps of MAPS.npz from 300 K; a tracer is released in the
lower half of the liquid at t_tracer; the arcs (heat, current, shear) are switched off at t_off; snapshots every dt_save s
of T, liquid fraction, velocity, tracer, the top-face temperature and the depth-integrated Lorentz and Marangoni forces.
Options: h_contact, maps_period (stepped clockwise rotation, s), t_tracer, t_off, t_end, dt_save, top.
"""
import json
import sys
import time
from functools import partial
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def arc(case, um=250, snapshots=360, out=None, steps=6000, **kw):
    from alloybot.arc import advance, diagnostics, initial, setup, solve
    from run_arc import CASES

    cfg = CASES[case](fine=um * 1e-6, **kw)
    geo = setup(cfg)
    s, t0 = initial(geo), time.perf_counter()
    Ts, us, mons, pseudo = [], [], [], 0.0

    def keep(s, mon):
        Ts.append(np.asarray(s.T, np.float16))
        us.append(np.asarray(s.u, np.float16))
        mons.append(dict(pseudo_time=pseudo, **{k: float(v) for k, v in mon.items()}))

    keep(s, dict(dt=0.0, t_max=float(jnp.max(s.T)), u_max=0.0, volts=0.0, change=0.0))
    for i in range(int(snapshots) - 1):  # one field update per snapshot
        s, mon = advance(cfg, geo, s, 1)
        pseudo += float(mon["dt"]) * cfg.em_every
        keep(s, mon)
        if i % 20 == 0:
            print(i, {k: round(v, 4) for k, v in mons[-1].items()}, flush=True)
    rule = dict(tol=np.inf if cfg.cathode == "thermionic" else 1e6, drift=5.0, min_time=4e-3)  # as scripts/run_arc.py
    s, geo, history = solve(cfg, steps=int(steps), state=s, **rule)
    pseudo += sum(h["dt"] * 50 * cfg.em_every for h in history)
    keep(s, history[-1])
    fields, scal = diagnostics(cfg, geo, s)
    out = Path(out or ROOT / "movie_data" / f"arc_{case}_{um}um.npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, T_hist=np.stack(Ts), u_hist=np.stack(us), monitors=json.dumps(mons), scalars=json.dumps(scal, default=float),
                        tips=np.array(cfg.tips), axes=np.array(cfg.axes), currents=np.array(cfg.currents), rod_radius=cfg.rod_radius,
                        cone_half_angle=cfg.cone_half_angle, gas=cfg.gas, history=json.dumps(history),
                        converged=len(history) * 50 < int(steps), **{k: np.asarray(v, np.float32) for k, v in fields.items()})
    print("wrote", out, "wall", time.perf_counter() - t0, "s", flush=True)


def arc_time(case, um=250, spinup=300, updates=700, every=2, u_every=4, stat_every=10, out=None, start=None, rotate_at=-1, **kw):
    """Time-accurate furnace arc (local_time=False): `spinup` field updates unrecorded, then `updates` recorded ones with T
    every `every`, u every `u_every`, the monitors every update and the anode maps every `stat_every` (their mean and rms are
    saved as mean_anode_* and rms_anode_*; anode_* hold the means, which the pool reads). With rotate_at >= 0 the currents turn a quarter clockwise (seen from above) at that
    recorded update. Saves the full fields of the last state as well."""
    import dataclasses

    from alloybot.arc import advance, anode_maps, diagnostics, fields, initial, setup
    from run_arc import CASES, resume

    cfg = CASES[case](fine=um * 1e-6, local_time=False, **kw)
    geo = setup(cfg)
    s, t0 = (resume(cfg, start) if start else initial(geo)), time.perf_counter()
    for k in range(int(spinup) // 50):
        s, mon = advance(cfg, geo, s, 50)
        print("spin-up", (k + 1) * 50, {k_: round(float(v), 4) for k_, v in mon.items() if k_ in ("t_max", "u_max", "volts", "dt")}, flush=True)
    Ts, us, mons, maps, t = [], [], [], [], 0.0
    for i in range(int(updates)):
        if i == int(rotate_at):  # the stepped pattern turns a quarter clockwise: azimuth q now carries the current of q + 1
            cfg = dataclasses.replace(cfg, currents=tuple(cfg.currents[(q + 1) % 4] for q in range(4)))
            geo = setup(cfg)
        s, mon = advance(cfg, geo, s, 1)
        t += float(mon["dt"]) * cfg.em_every
        mons.append(dict(time=t, currents=list(cfg.currents), **{k: float(v) for k, v in mon.items()}))
        if i % int(every) == 0:
            Ts.append(np.asarray(s.T, np.float16))
        if i % int(u_every) == 0:
            us.append(np.asarray(s.u, np.float16))
        if i % int(stat_every) == 0:
            em = fields(cfg, geo, s.T, s.phi)
            maps.append({k: np.asarray(v, np.float32) for k, v in anode_maps(cfg, geo, s, em, geo["gas"](s.T)).items()})
        if i % 50 == 0:
            print(i, round(t * 1e3, 3), "ms", {k: round(v, 4) for k, v in mons[-1].items() if k in ("t_max", "u_max", "volts")},
                  round(time.perf_counter() - t0), "s", flush=True)
    fields_, scal = diagnostics(cfg, geo, s)
    stack = {k: np.stack([m[k] for m in maps]) for k in maps[0]}
    stats = {}
    for k in ("jz", "q_electron", "q_conduction", "pressure"):
        stats[f"mean_anode_{k}"], stats[f"rms_anode_{k}"] = stack[k].mean(0), stack[k].std(0)
    last = dict(fields_)
    pre = slice(0, max(1, int(rotate_at) // int(stat_every))) if int(rotate_at) > 0 else slice(None)
    for k in ("jz", "q_electron", "q_conduction", "pressure"):  # the pool reads anode_*: the time means (before a rotation)
        last[f"anode_{k}"] = stack[k][pre].mean(0)
    out = Path(out or ROOT / "movie_data" / f"arct_{case}_{um}um.npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, T_hist=np.stack(Ts), u_hist=np.stack(us), t_hist=np.array([m["time"] for m in mons])[::int(every)],
                        tu_hist=np.array([m["time"] for m in mons])[::int(u_every)], monitors=json.dumps(mons), scalars=json.dumps(scal, default=float),
                        hist_anode_q_MW=((stack["q_electron"] + stack["q_conduction"]) / 1e6).astype(np.float16), hist_anode_jz_MA=(stack["jz"] / 1e6).astype(np.float16),
                        hist_anode_t=np.array([m["time"] for m in mons])[::int(stat_every)], time_accurate=True, converged=False, rotate_at=int(rotate_at),
                        tips=np.array(cfg.tips), axes=np.array(cfg.axes), currents=np.array(cfg.currents), rod_radius=cfg.rod_radius,
                        cone_half_angle=cfg.cone_half_angle, gas=cfg.gas, **stats, **{k: np.asarray(v, np.float32) for k, v in last.items()})
    print("wrote", out, "wall", time.perf_counter() - t0, "s", flush=True)


def pool(maps, n=32, out=None, h_contact=1e4, h_liquid=None, maps_period=None, t_tracer=22.0, t_off=30.0, t_end=42.0, dt_save=0.1, top=4.0):
    from alloybot import pool as P
    from run_pool import BUTTONS

    R, H = BUTTONS["3.4cm3"]
    pl = P.Pool(R, H, P.electrodes(H), lambda t: jnp.ones(4), n=int(n), top=float(top), maps=str(maps), h_contact=float(h_contact), **({"h_liquid": float(h_liquid)} if h_liquid else {}),
                maps_period=float(maps_period) if maps_period else None)
    def march(self, s, steps, end):
        # Pool.march with a relative sliver test: its absolute 1e-15 s test is below the float64 spacing of t beyond 8 s
        # (1.8e-15 s), so landing on `end` can leave a one-ulp remainder that is then taken as a step, and the
        # incremental pressure (1/dt) reaches 1e13 Pa: the blow-up seen near t = 8 s.
        def step(i, x):
            dn, rem = self.dt_scale * self._dt(x), end - x["t"]
            dt = jnp.where(rem <= dn, rem, jnp.where(rem < 2 * dn, 0.5 * rem, dn))
            return jax.lax.cond(dt > 1e-9 * dn, lambda y: P.ssprk3(self.euler, y, dt), lambda y: y, x)
        return jax.lax.fori_loop(0, steps, step, s)

    pl.march = jax.jit(partial(march, pl), static_argnums=(1,))
    on = lambda t: jnp.where(t < t_off, 1.0, 0.0)
    tau0 = pl.tau
    pl.currents = lambda t: on(t) * jnp.ones(4)  # arc off at t_off: heat, current and Lorentz force
    pl.tau = lambda t: on(t) * tau0(t)  # and gas shear
    s, t0, snaps, released = pl.init(300.0), time.perf_counter(), [], False
    dz = np.asarray(pl.d[2])

    def keep(s):
        T, f = pl.thermo(s["h"])
        k = pl.conductivity(T, f)
        Ts = pl.surface(T, k, s["t"])[0]
        _, (lor, buo, mar, gas) = pl.force(T, f, s["t"])
        U = np.asarray(s["U"])
        dV = pl.d[0] * pl.d[1] * dz
        snaps.append(dict(t=float(s["t"]), T=np.asarray(T, np.float32), f=np.asarray(f, np.float32), U=U.astype(np.float32), c=np.asarray(s["c"], np.float32),
                          Ts=np.asarray(Ts, np.float32), lorentz_xy=(np.asarray(lor)[:2] * dz).sum(-1).astype(np.float32),
                          marangoni_xy=(np.asarray(mar) * dz[-1]).astype(np.float32), shear_xy=(np.asarray(gas) * dz[-1]).astype(np.float32),
                          work=[float((np.asarray(lor) * U).sum(0).__mul__(dV).sum()), float((np.asarray(mar) * U[:2, :, :, -1]).sum(0).__mul__(dV[-1]).sum()),
                                float((np.asarray(buo) * U[2] * dV).sum()), float((np.asarray(gas) * U[:2, :, :, -1]).sum(0).__mul__(dV[-1]).sum())]))

    keep(s)
    for i in range(1, int(round(t_end / dt_save)) + 1):
        end = i * dt_save
        if not released and end > t_tracer + 1e-9:  # land on t_tracer first, then release the tracer
            while float(s["t"]) < t_tracer - 1e-9:
                s = pl.march(s, 50, t_tracer)
            s["t"] = jnp.asarray(float(t_tracer))
            f = np.asarray(pl.thermo(s["h"])[1])
            zmid = float(np.median(pl.g["Z"][f > 0.99])) if (f > 0.99).any() else 0.0
            s["c"] = jnp.asarray(((pl.g["Z"] < zmid) & (f > 0.99)) * 1.0)
            released = True
        # Snap t onto each save time: Pool.march only skips steps below 1e-15 s, and a remainder of rounding size (1e-12 s)
        # left before a save time is taken as a sliver step whose incremental pressure (1/dt) makes the state non-finite.
        while float(s["t"]) < end - 1e-9:
            new = pl.march(s, 50, end)
            if not np.isfinite(float(jnp.sum(new["h"])) + float(jnp.sum(new["U"]))):
                # Pool.march is jitted with the Pool as a static argument, so a new dt_scale takes effect only after the
                # compiled version is dropped (Pool.run's retry changes dt_scale without that and repeats the same step).
                if pl.dt_scale == 1.0:  # name the operation that first produces a NaN, once
                    import traceback
                    jax.config.update("jax_debug_nans", True)
                    try:
                        pl.march(s, 50, end)
                    except FloatingPointError:
                        traceback.print_exc()
                    jax.config.update("jax_debug_nans", False)
                    np.savez_compressed(Path(out or "pool_state").with_suffix(".nan_state.npz"), h=np.asarray(s["h"]), U=np.asarray(s["U"]),
                                        p=np.asarray(s["p"]), t=float(s["t"]), **{f"uf{i}": np.asarray(s["uf"][i]) for i in range(3)})
                if pl.dt_scale < 1 / 16:
                    t_end = float(s["t"])  # keep the snapshots so far
                    print(f"non-finite state near t = {t_end}: saving the snapshots up to here", flush=True)
                    break
                pl.dt_scale *= 0.5
                jax.clear_caches()
                print(f"non-finite chunk near t = {float(s['t']):.3f} s: step scale now {pl.dt_scale}", flush=True)
                continue
            s = new
        if float(s["t"]) < end - 1e-9:  # stopped early
            break
        s["t"] = jnp.asarray(float(end))
        keep(s)
        if i % 10 == 0:
            d = snaps[-1]
            print(f"t={d['t']:.2f} melt={float((d['f'] * dz).sum() / (np.asarray(pl.metal) * dz).sum()):.3f} Tmax={d['T'].max():.0f} "
                  f"u={np.sqrt((d['U'] ** 2).sum(0)).max():.3f} wall={time.perf_counter() - t0:.0f}s", flush=True)
    out = Path(out or ROOT / "movie_data" / f"pool_{Path(maps).stem}.npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    stack = {k: np.stack([d[k] for d in snaps]) for k in snaps[0]}
    np.savez_compressed(out, x=pl.g["x"], z=pl.g["z"], dz=dz, R=R, H=H, metal=np.asarray(pl.g["metal"]), t_tracer=t_tracer, t_off=t_off,
                        h_contact=float(h_contact), h_liquid=float(h_liquid or h_contact), maps_period=float(maps_period or 0.0), maps=str(maps), T_liq=pl.v["T_liq"], T_sol=pl.v["T_sol"], **stack)
    print("wrote", out, "wall", time.perf_counter() - t0, "s", flush=True)


if __name__ == "__main__":
    cmd, first, rest = sys.argv[1], sys.argv[2], sys.argv[3:]
    pos = [a for a in rest if "=" not in a]
    kw = {k: (v if k in ("out", "cathode", "gas", "start") else float(v)) for k, v in (a.split("=", 1) for a in rest if "=" in a)}
    if cmd == "arc":
        arc(first, *(int(p) for p in pos), **kw)
    elif cmd == "arc_time":
        arc_time(first, *(int(p) for p in pos), **{k: (int(v) if k in ("spinup", "updates", "every", "u_every", "stat_every", "rotate_at") else v)
                                                   for k, v in kw.items()})
    else:
        pool(first, *(int(p) for p in pos), **kw)
