"""Command line: ``meltax CASE.toml [table.key=value ...] [--out DIR]``.

Figures and, for pools and time-accurate arcs, a movie are drawn into the results directory (``--no-plots``: not);
``meltax RESULT_DIR`` draws them again.

Results go to ``results/<case>[_<overrides>]/`` under the working directory unless ``--out`` is given:
``summary.json`` (scalars and history) and ``fields.npz`` for both models, ``maps.npz`` (anode maps and planes) and
``restart.npz`` for arcs.
"""
import argparse
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import jax
import numpy as np

from . import __version__
from . import arc as A
from . import plots
from .metal import boiling_point


def code():
    """The code that runs: version, sha256 of the package's *.py files (None without them), the git commit when the
    package is the src/meltax of a checkout (else None) and, for the start line only, the package directory."""
    path = Path(__file__).resolve().parent
    files = sorted(path.glob("*.py"))
    source = hashlib.sha256(b"".join(f.read_bytes() for f in files)).hexdigest()[:16] if files else None
    commit = None
    try:  # a package installed inside some other repository must not report that repository's commit
        r = subprocess.run(["git", "-C", str(path), "rev-parse", "--show-toplevel", "HEAD"], capture_output=True, text=True, timeout=10, check=False)
        top, _, head = r.stdout.strip().partition("\n")
        if r.returncode == 0 and Path(top).resolve() / "src" / "meltax" == path:
            commit = head
    except (OSError, subprocess.SubprocessError):
        pass
    return dict(version=__version__, source=source, commit=commit), path


def _save(out, summary, case=None, **arrays):
    summary = dict(summary, code=code()[0], **({} if case is None else dict(case=case)))  # the case names the figures
    out.mkdir(parents=True, exist_ok=True)
    for name in plots.GENERATED:  # figures, movie and arrays of an earlier result must not stand beside this one
        (out / name).unlink(missing_ok=True)
    for name, a in arrays.items():
        np.savez_compressed(out / f"{name}.npz", **{k: np.asarray(v, np.float32) for k, v in a.items()})
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))


def anode_planes(cfg, fields):
    """The arrays of maps.npz: the anode maps of arc.diagnostics() and planes through its volume fields."""
    maps = {k: v for k, v in fields.items() if v.ndim < 3 or k.startswith("anode")}
    iy0, mxy = cfg.shape[1] // 2, min(cfg.shape[:2])
    iz = int(np.argmin(np.abs(fields["z"] - 0.5 * min(t[2] for t in cfg.tips))))
    for k in ("T", "u", "J", "B", "p", "phi", "solid"):  # the plane y = 0, the diagonal x = y and, but phi and solid, mid-gap
        v = fields[k]
        maps[f"{k}_plane_y0"] = v[..., :, iy0, :]
        maps[f"{k}_plane_diagonal"] = np.moveaxis(np.array([v[..., i, i, :] for i in range(mxy)]), 0, -2)
        if k not in ("phi", "solid"):
            maps[f"{k}_plane_zmid"] = v[..., :, :, iz]
    return maps


def run_arc(cfg, out, steps=3000, min_time=4e-3, restart=False, restart_every=1800.0, start="", frames=None, case=None):
    """Solve `cfg` for at most `steps` field updates and write the results to the directory `out`.

    Every `restart_every` seconds of wall time the state goes to out/restart.npz; with `restart` a run continues
    exactly from that file. `start` is the fields.npz of an earlier run to interpolate the initial state from. `frames`
    (a :class:`meltax.plots.Frames`) collects snapshots of a time-accurate run for its movie.
    Returns the state, the geometry and the history."""
    out = Path(out)
    # one cell at the thermionic emission limit keeps switching, so only the monitor drift is tested there;
    # time-accurate runs sample every 10 field updates (about 0.1 ms) to resolve millisecond oscillations
    rule = dict(tol=np.inf if cfg.cathode == "thermionic" else 1e6, drift=5.0, min_time=min_time, chunk=50 if cfg.local_time else 10)
    meta = dict(cells=cfg.shape, version=__version__, device=str(jax.devices()[0]), config={k: v for k, v in vars(cfg).items() if k != "edges"})
    rfile, last, t0 = out / "restart.npz", [time.perf_counter()], time.perf_counter()

    def checkpoint(s, hist, samp):
        if frames is not None and not cfg.local_time:
            frames(lambda: plots.arc_frame(cfg, s, sum(h["time"] for h in hist)))
        if time.perf_counter() - last[0] >= restart_every:
            A.save_restart(rfile, s, hist, samp)
            last[0] = time.perf_counter()

    print("cells", cfg.shape, flush=True)
    try:
        if restart and rfile.exists():
            s0, h0, sm0 = A.load_restart(rfile)
        else:
            s0, h0, sm0 = (A.resume(cfg, start) if start else None), None, None
        state, geo, history, stats = A.solve(cfg, steps=steps, state=s0, history=h0, samples=sm0, checkpoint=checkpoint, **rule)
    except A.Diverged as e:  # keep the record of the failed run
        _save(out, dict(scalars=dict(meta, error=str(e), convergence=A.summary(e.history, cfg, steps, rule["chunk"])), history=e.history), case)
        raise
    fields, scalars = A.diagnostics(cfg, geo, state)
    scalars.update(meta, wall_seconds=time.perf_counter() - t0, flow_steps=len(history) * rule["chunk"] * cfg.em_every,
                   convergence=A.summary(history, cfg, steps, rule["chunk"]))
    maps = anode_planes(cfg, fields)
    if stats:  # time-accurate run: mean and rms of the anode maps over the second half of the record
        maps.update({f"anode_{k}_{m}": v[m] for k, v in stats["maps"].items() for m in ("mean", "rms")})
        scalars["statistics"] = dict(monitors=stats["monitors"], updates=stats["updates"])
    _save(out, dict(scalars=scalars, history=history), case, fields=fields, maps=maps)
    if frames is not None:
        frames.save(out)
    if not scalars["convergence"]["converged"]:
        print(f"warning: not converged: the stop test was not met in {steps} field updates", flush=True)
    return state, geo, history


def grid_arrays(pool):
    """Cell centres across a pool and which columns are metal: what drawing needs beyond the fields."""
    return dict(y=pool.g["Y"][0, :, 0], metal=pool.g["metal"][..., 0])


def run_pool(pool, out, t_end=20.0, t_mix=0.0, T0=300.0, chunk=200, dt_scale=1.0, frames=None, case=None):
    """March `pool` from a uniform `T0` for `t_end` seconds and write the results to the directory `out`.

    With `t_mix` > 0 a tracer is then put in the lower half of the liquid and followed for `t_mix` seconds; the mixing
    time is when the coefficient of variation of the tracer in the liquid falls below 5 % of its start. `frames`
    (a :class:`meltax.plots.Frames`) collects snapshots of the march to `t_end` for the movie.
    Returns the final state."""
    out, t0 = Path(out), time.time()
    if t_mix > 0 and pool.alloy:  # the tracer lives in c, which in an alloy is the composition the physics uses
        raise ValueError("run.t_mix needs a pool without alloy: the mixing tracer would overwrite its composition c")
    pool.dt_scale = dt_scale
    log = []
    watch = None if frames is None else lambda s: frames(lambda: plots.pool_frame(pool, s))
    s = pool.init(T0)
    if watch:
        watch(s)
    s = pool.run(s, t_end, chunk=chunk, log=log, watch=watch)
    summary = dict(R=pool.g["R"], H=pool.g["H"], grid=pool.g["n"], retries=getattr(pool, "retries", 0))
    if t_mix > 0:
        f, Z = np.asarray(pool.thermo(s["h"])[1]), pool.g["Z"]
        zmid = float(np.median(Z[f > 0.99])) if (f > 0.99).any() else 0.0
        s["c"] = jax.numpy.asarray(((Z < zmid) & (f > 0.99)) * 1.0)
        mix = [pool.diagnose(s)]
        s = pool.run(s, t_mix, chunk=50, log=mix)
        cov, tm = np.array([m["cov"] for m in mix]) / max(mix[0]["cov"], 1e-30), np.array([m["t"] for m in mix]) - mix[0]["t"]
        below = np.nonzero(cov < 0.05)[0]
        summary.update(mixing_time_s=float(tm[below[0]]) if len(below) and mix[0]["cov"] > 0 else None, mixing=mix)
    T, f = pool.thermo(s["h"], s["c"])
    summary.update(final=pool.diagnose(s), wall_s=time.time() - t0, history=log)
    if pool.film is not None and not pool.alloy:
        summary["T_boil"] = boiling_point(species=pool.v.get("vapour"))
    fields = dict(T=T, f=f, U=s["U"], c=s["c"], x=pool.g["x"], z=pool.g["z"], **({"eta": s["eta"]} if "eta" in s else {}))
    _save(out, summary, case, fields=fields if frames is None else dict(fields, **grid_arrays(pool)))
    if frames is not None:
        frames.save(out)
    print(json.dumps(summary["final"], indent=1), flush=True)
    return s


def draw(out):
    """Figures and movie of the result folder `out`."""
    if importlib.util.find_spec("matplotlib") is None:
        print(f"no figures: install matplotlib, then run meltax {out}")
        return
    t0 = time.perf_counter()
    made = plots.draw(out)
    print(f"{' '.join(p.name for p in made)} in {out} ({time.perf_counter() - t0:.0f} s)", flush=True)


def main(argv=None):
    from . import config

    ap = argparse.ArgumentParser(prog="meltax", description="Arc and melt-pool simulation in JAX.")
    ap.add_argument("case", help="the case file (TOML), or a results directory to draw again")
    ap.add_argument("overrides", nargs="*", metavar="table.key=value", help="replace values of the case file")
    ap.add_argument("--out", help="results directory (default results/<case>[_<overrides>])")
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["run"]:  # job scripts written for ``meltax run CASE.toml`` keep working
        argv = argv[1:]
    ap.add_argument("--no-plots", action="store_true", help="write the results only: no figures or movie")
    a = ap.parse_intermixed_args(argv)
    if Path(a.case).is_dir():
        if a.overrides or a.out or a.no_plots:
            sys.exit("meltax: a results directory takes no overrides or options")
        if not (Path(a.case) / "summary.json").exists():
            sys.exit(f"meltax: no summary.json in {a.case}")
        return draw(Path(a.case))
    jax.config.update("jax_enable_x64", True)
    try:
        case = config.load(a.case, a.overrides)
    except (config.ConfigError, OSError) as e:
        sys.exit(f"meltax: {e}")
    tag = "".join("_" + re.sub(r"[^\w.=-]", "", o.rsplit(".", 1)[-1]) for o in a.overrides)
    out = Path(a.out or Path("results") / (Path(a.case).stem + tag))
    from .coupled import run_case
    c, path = code()
    print("meltax", c["version"], c["commit"] or c["source"], "from", path, flush=True)
    frames = None if a.no_plots else plots.Frames()
    dict(arc=run_arc, pool=run_pool, coupled=run_case)[case.model](case.system, out, frames=frames, case=Path(a.case).stem, **case.run)
    print("results in", out, flush=True)
    if not a.no_plots:
        try:
            draw(out)
        except Exception as e:  # the results are saved: a figure that fails must not fail the run
            print(f"no figures ({type(e).__name__}: {e}); draw them again with: meltax {out}")
