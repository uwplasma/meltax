"""Run a named arc case: results/arc/<case>_<spacing>um.json (scalars, history), .npz (anode maps, top view, two
temperature planes) and full/<same>.npz (all fields).

Usage: python scripts/run_arc.py CASE [fine_spacing_um=200] [max_field_updates=3000] [key=value ...] [start=FULL.npz]
       [restart=1] [restart_every=1800]

Every `restart_every` seconds of wall time the state, history and anode-map samples go to restart/<case tag>.npz; with
restart=1 a run continues exactly from that file (same arguments, chained jobs), else it starts afresh.
"""
import json, subprocess, sys, time
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import numpy as np

from scipy.interpolate import RegularGridInterpolator

from alloybot.arc import Arc, Diverged, State, diagnostics, graded, initial, setup, solve, summary


def grid(fine, half, core, height, gap, coarse=None, below=1.5e-3, above=0.8e-3):
    """Edges refined to `fine` within `core` of the axis and from `below` to `above` the tips, growing to `coarse` (2.5 fine)."""
    coarse = coarse or 2.5 * fine
    below, above = (fine * max(1, round(v / fine)) for v in (below, above))  # a cell face lies on the tip plane
    xy = graded(-half, half, fine, -core, core, coarse)
    return (xy, xy, graded(0.0, height, fine, gap - below, gap + above, coarse))


def alloybot(currents, tilt=35.0, gap=5e-3, ring=6e-3, fine=2e-4, top=0.011, coarse=None, phase=45.0, half=0.018, t_anode=2500.0, by=0.0, local_time=False, **kw):
    """Four cathodes at azimuths phase + 0, 90, 180, 270 degrees (counter-clockwise seen from above, x to the right), tilted
    outward by `tilt` degrees; the domain ends `top` above the tips and `half` from the axis. Time-accurate by default: the
    colliding jets have no steady state (results/arc/ASSUMPTIONS.md, Numerics)."""
    th, az = np.deg2rad(tilt), np.deg2rad(phase + 90.0 * np.arange(4))
    tips = tuple((ring * np.cos(a), ring * np.sin(a), gap) for a in az)
    axes = tuple((np.sin(th) * np.cos(a), np.sin(th) * np.sin(a), np.cos(th)) for a in az)
    # t_anode: the melt surface (Ti-6Al-4V liquidus 1928 K, surface 2000-3500 K); by: uniform field from a return lead, T
    return Arc(edges=grid(fine, half, ring + 3e-3, gap + top, gap, coarse or 3.5e-4), tips=tips, axes=axes, currents=tuple(currents),
               t_anode=t_anode, b_uniform=(0.0, by, 0.0), local_time=local_time, **kw)


def single(current, gap=10e-3, fine=2e-4, core=3e-3, coarse=3.5e-4, below=1.5e-3, above=0.8e-3, half=0.015, top=3e-3, tilt=0.0, **kw):
    """One cathode, tilted by `tilt` degrees in the x-z plane. Defaults follow Hsu et al. (1983), Fig. 1: outer boundary 15 mm
    from the axis, inflow 3 mm above the tip."""
    axis = (np.sin(np.deg2rad(tilt)), 0.0, np.cos(np.deg2rad(tilt)))
    return Arc(edges=grid(fine, half, core, gap + top, gap, coarse, below, above), tips=((0.0, 0.0, gap),), axes=(axis,), currents=(current,), **kw)


def pair(spacing, current=100.0, gap=5e-3, fine=2e-4, **kw):  # two vertical cathodes, `current` each
    tips = ((-spacing / 2, 0.0, gap), (spacing / 2, 0.0, gap))
    half = max(0.016, spacing / 2 + 8e-3)
    return Arc(edges=grid(fine, half, spacing / 2 + 3e-3, gap + 0.004, gap, 3.5e-4), tips=tips, axes=((0, 0, 1.0),) * 2, currents=(current, current), **kw)


def save_restart(path, s, history, samples):
    """State, history and anode-map samples of a run, written atomically."""
    keys = sorted(samples[0][1]) if samples else []
    arrays = dict(T=s.T, u=s.u, F0=s.F[0], F1=s.F[1], F2=s.F[2], p=s.p, phi=s.phi, history=np.array(json.dumps(history)),
                  sample_index=np.array([i for i, _ in samples], int), **{f"sample_{k}": np.stack([m[k] for _, m in samples]) for k in keys})
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **{k: np.asarray(v) for k, v in arrays.items()})
    tmp.replace(path)


def load_restart(path):
    """(state, history, samples) from save_restart."""
    d = np.load(path)
    jn = jax.numpy.asarray
    s = State(jn(d["T"]), jn(d["u"]), (jn(d["F0"]), jn(d["F1"]), jn(d["F2"])), jn(d["p"]), jn(d["phi"]))
    keys = [k[7:] for k in d.files if k.startswith("sample_") and k != "sample_index"]
    samples = [(int(i), {k: d["sample_" + k][n] for k in keys}) for n, i in enumerate(d["sample_index"])]
    return s, json.loads(str(d["history"])), samples


def resume(cfg, path):
    """Initial state for `cfg` interpolated from the full fields of an earlier run of the same case."""
    d, geo = np.load(path), setup(cfg)
    pts = np.stack(np.meshgrid(geo["x"], geo["y"], geo["z"], indexing="ij"), -1)
    put = lambda f: RegularGridInterpolator((d["x"], d["y"], d["z"]), f, bounds_error=False, fill_value=None)(pts)
    g, s = np.asarray(geo["gasmask"]), initial(geo)
    T = np.where(g > 0, np.clip(put(d["T"]), 300.0, 30000.0), cfg.t_cathode)
    return State(jax.numpy.asarray(T), jax.numpy.asarray(np.stack([g * put(d["u"][i]) for i in range(3)])), s.F, jax.numpy.asarray(put(d["p"])), jax.numpy.asarray(put(d["phi"])))


CASES = {
    "hsu200": lambda **k: single(200.0, **k), "hsu100": lambda **k: single(100.0, **k), "hsu300": lambda **k: single(300.0, **k),
    # the anode held at the plasma temperature measured 0.5 mm above it (Hsu et al. 1983, Fig. 12, p. 1299), falling linearly
    # from the 11 kK isotherm at 5.2 mm to 1000 K at 15 mm (an assumption: no measurement beyond 11 kK)
    "hsu200anode": lambda **k: single(200.0, **{"anode_profile": ((0.0, 14300.0), (0.65e-3, 14000.0), (1.75e-3, 13000.0), (3.24e-3, 12000.0),
                                                                  (5.22e-3, 11000.0), (15e-3, 1000.0), (1.0, 1000.0)), **k}),
    # the same at 100 A (Fig. 11) and 300 A (Fig. 13), p. 1299, measured markers 0.5 mm above the anode
    "hsu100anode": lambda **k: single(100.0, **{"anode_profile": ((0.0, 12800.0), (1.69e-3, 12000.0), (2.84e-3, 11000.0), (15e-3, 1000.0),
                                                                  (1.0, 1000.0)), **k}),
    "hsu300anode": lambda **k: single(300.0, **{"anode_profile": ((0.0, 15000.0), (1.40e-3, 14000.0), (2.13e-3, 13000.0), (3.41e-3, 12000.0),
                                                                  (5.47e-3, 11000.0), (15e-3, 1000.0), (1.0, 1000.0)), **k}),
    # gas tungsten arc on a water-cooled copper anode (taken at 500 K, an assumption), for the anode measurements:
    # Tsai and Eagar (75 deg tip, rod 2.4 mm assumed): gta current=.. gap=.. cone_half_angle=37.5 rod_radius=0.0012;
    # Lin and Eagar's Fig. 5 (4.0 mm rod, 90 deg, 5 mm): gta current=.. gap=0.005 cone_half_angle=45 rod_radius=0.002
    "gta": lambda current=200.0, **k: single(current, **{"t_anode": 500.0, **k}),
    "haddad200": lambda **k: single(200.0, **{"gap": 5e-3, **k}),  # Haddad and Farmer (1984): 200 A, 5 mm
    # Lowke, Morrow and Haidar (1997), Secs. 2.5, 3 and 4.1 (pp. 2036-2037): the same arc with a thermionic cathode, flat tip
    # of 0.2 mm radius, a 30 mm rod ending at 300 K, all boundaries at 300 K (the water-cooled anode surface taken at 300 K),
    # the radiation of Evans and Tankin, and no electron enthalpy term (their Eq. 2 has none)
    "lowke200": lambda **k: single(200.0, **{"gap": 5e-3, "top": 0.03, "tip_radius": 2e-4, "cathode": "thermionic", "t_rod": 300.0,
                                             "t_ambient": 300.0, "t_anode": 300.0, "electron_enthalpy": 0.0,
                                             "gas": "argon_lte_1atm_evans_tankin", **k}),
    "hsu200tip": lambda **k: single(200.0, **{"core": 0.8e-3, "below": 1.0e-3, "above": 0.5e-3, "half": 0.012, "top": 8e-3, **k}),  # tip refinement study
    "hsu100tip": lambda **k: single(100.0, **{"core": 0.8e-3, "below": 1.0e-3, "above": 0.5e-3, "half": 0.012, "top": 8e-3, **k}),
    "single460": lambda **k: single(460.0, **{"gap": 5e-3, **k}), "single140": lambda **k: single(140.0, **{"gap": 5e-3, **k}),
    "pair": lambda **k: pair(**k), "pair4": lambda **k: pair(4e-3, **k), "pair6": lambda **k: pair(6e-3, **k), "pair9": lambda **k: pair(9e-3, **k),
    "alloybot_4x115": lambda **k: alloybot((115.0,) * 4, **k),
    "alloybot_4x80": lambda **k: alloybot((80.0,) * 4, **k), "alloybot_4x150": lambda **k: alloybot((150.0,) * 4, **k),
    "alloybot_stir": lambda **k: alloybot((20.0, 50.0, 40.0, 30.0), **k),  # 50 A top left, then 20, 30, 40 clockwise, seen from above
    "alloybot_3x115": lambda **k: alloybot((115.0, 115.0, 115.0, 0.0), **k),  # one electrode without current
}

if __name__ == "__main__":
    case, um = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 200
    steps = int(sys.argv[3]) if len(sys.argv) > 3 else 3000
    extra = {k: v if k in ("start", "cathode", "gas", "anode_field") else float(v) for k, v in (a.split("=") for a in sys.argv[4:])}
    extra.update({k: int(extra[k]) for k in ("upwind", "em_every") if k in extra})
    extra.update({k: bool(int(extra[k])) for k in ("local_time", "plane_face", "opening") if k in extra})
    start = extra.pop("start", None)  # full-field file of an earlier run to start from
    restart, every = bool(extra.pop("restart", 0)), extra.pop("restart_every", 1800.0)
    tag = "".join(f"_{v.replace('argon_lte_1atm_', '')}" if k in ("cathode", "gas") else f"_{k}{Path(v).stem}" if isinstance(v, str)
                  else f"_{k}{v:g}" for k, v in extra.items())
    min_time = extra.pop("min_time", 4e-3)  # s of (pseudo-)time before the stop test applies; longer records for statistics
    cfg = CASES[case](fine=um * 1e-6, **extra)
    out = Path("results/arc")
    out.mkdir(parents=True, exist_ok=True)
    print(case, "cells", cfg.shape, flush=True)
    t0 = time.perf_counter()
    # With a thermionic cathode one cell at the emission limit keeps switching, so only the drift of the monitors is tested.
    # time-accurate runs sample every 10 field updates (about 0.1 ms), so the 1.5-3 ms furnace cycle is resolved
    rule = dict(tol=np.inf if cfg.cathode == "thermionic" else 1e6, drift=5.0, min_time=min_time, chunk=50 if cfg.local_time else 10)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "alloybot"], capture_output=True, text=True).stdout.strip())
    meta = dict(case=case, cells=cfg.shape, fine_spacing_um=um, commit=commit + "+modified" * dirty, device=str(jax.devices()[0]),
                config={k: getattr(cfg, k) for k in cfg.__dataclass_fields__ if k != "edges"})
    name = out / f"{case}_{um}um{tag}.json"
    try:
        rfile, last = Path("restart") / f"{case}_{um}um{tag}.npz", [time.perf_counter()]
        def checkpoint(s, hist, samp):
            if time.perf_counter() - last[0] >= every:
                save_restart(rfile, s, hist, samp)
                last[0] = time.perf_counter()
        if restart and rfile.exists():
            s0, h0, sm0 = load_restart(rfile)
            print("restart from", rfile, "at update", len(h0) * rule["chunk"], flush=True)
        else:
            s0, h0, sm0 = (resume(cfg, start) if start else None), None, None
        state, geo, history, stats = solve(cfg, steps=steps, state=s0, history=h0, samples=sm0, checkpoint=checkpoint, **rule)
    except Diverged as e:  # keep the record of the failed run, then stop with the error
        name.write_text(json.dumps(dict(scalars=dict(meta, error=str(e), convergence=summary(e.history, cfg, steps, rule["chunk"])), history=e.history), indent=1))
        raise
    fields, scalars = diagnostics(cfg, geo, state)
    scalars.update(meta, wall_seconds=time.perf_counter() - t0, flow_steps=len(history) * rule["chunk"] * cfg.em_every, last_change_K=history[-1]["change"],
                   convergence=summary(history, cfg, steps, rule["chunk"]))
    (out / "full").mkdir(exist_ok=True)  # all fields: too large for the repository, kept beside the maps
    np.savez_compressed(out / "full" / f"{case}_{um}um{tag}.npz", **{k: np.asarray(v, np.float32) for k, v in fields.items()})
    maps = {k: v for k, v in fields.items() if v.ndim < 3 or k.startswith("anode")}
    if stats:  # time-accurate run: mean and rms of the anode maps over the second half of the record
        maps.update({f"anode_{k}_{m}": v[m] for k, v in stats["maps"].items() for m in ("mean", "rms")})
        scalars["statistics"] = dict(monitors=stats["monitors"], updates=stats["updates"])
    iy0, mxy = cfg.shape[1] // 2, min(cfg.shape[:2])
    iz_mid = int(np.argmin(np.abs(fields["z"] - 0.5 * min(t[2] for t in cfg.tips))))
    maps["T_plane_y0"], maps["T_plane_diagonal"] = fields["T"][:, iy0, :], np.array([fields["T"][i, i, :] for i in range(mxy)])
    for k in ("u", "J", "B", "p", "phi", "solid"):
        v = fields[k]
        maps[f"{k}_plane_y0"] = v[..., :, iy0, :]
        maps[f"{k}_plane_diagonal"] = np.moveaxis(np.array([v[..., i, i, :] for i in range(mxy)]), 0, -2)
    for k in ("T", "u", "J", "B", "p"):
        maps[f"{k}_plane_zmid"] = fields[k][..., :, :, iz_mid]
    np.savez_compressed(out / f"{case}_{um}um{tag}.npz", **{k: np.asarray(v, np.float32) for k, v in maps.items()})
    name.write_text(json.dumps(dict(scalars=scalars, history=history), indent=1))
    print(json.dumps({k: v for k, v in scalars.items() if k != "config"}, indent=1))
    if not scalars["convergence"]["converged"]:
        print(f"warning: not converged: the stop test was not met in {steps} field updates", flush=True)
