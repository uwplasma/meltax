"""Figures and movie of a run, on grids small enough to run in seconds."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from test_cli import ARC, POOL, case

from meltax import cli, config, coupled, plots

pytest.importorskip("matplotlib")
COUPLED = """model = "coupled"
[arc]
currents = [100.0]
tips = [[0.0, 0.0, 5e-3]]
[grid]
fine = 1e-3
half = 6e-3
core = 2e-3
top = 2e-3
coarse = 2e-3
[button]
radius = 4e-3
height = 4e-3
[pool]
n = 8
film = "none"
[run]
t_end = 0.02
exchange_every = 0.01
arc_updates = 10
samples = 1
"""
FOUR = ["ring.n=4", "ring.radius=3e-3", "ring.gap=3e-3", "ring.tilt=35", "ring.phase=45", "arc.currents=[50.0, 50.0, 50.0, 50.0]"]
FIGURES = {"arc": {"fields.png", "anode.png", "history.png"}, "pool": {"section.png", "history.png"},
           "coupled": {"section.png", "history.png", "arc.png", "anode.png"}}


@pytest.fixture
def short_movies(monkeypatch):
    times = plots._times
    monkeypatch.setattr(plots, "_times", lambda t, n: times(t, 8))


@pytest.mark.parametrize("kind, text, overrides", [("arc", ARC, []), ("arc", ARC, FOUR), ("pool", POOL, ["run.chunk=5"]), ("coupled", COUPLED, [])],
                         ids=["arc", "four arcs", "pool", "coupled"])
def test_a_run_draws_and_the_folder_draws_again(tmp_path, capsys, short_movies, kind, text, overrides):
    out = tmp_path / "out"
    cli.main([str(case(tmp_path, text)), *overrides, "--out", str(out)])
    wanted = FIGURES[kind] | ({"movie.mp4"} if plots.shutil.which("ffmpeg") else set())
    assert wanted <= {p.name for p in out.iterdir()} and "no figures" not in capsys.readouterr().out
    assert all((out / name).stat().st_size > 1000 for name in wanted)
    for name in wanted:
        (out / name).unlink()
    cli.main([str(out)])
    assert wanted <= {p.name for p in out.iterdir()}


@pytest.fixture
def figures(monkeypatch):
    """The figures saved during a test, by file name."""
    from matplotlib.figure import Figure

    seen, save = {}, Figure.savefig

    def keep(fig, path, **kw):
        seen[Path(path).name] = fig
        save(fig, path, **kw)
    monkeypatch.setattr(Figure, "savefig", keep)
    return seen


def names(path):
    return sorted(p.name for p in path.iterdir())


def axes(fig, title):
    return next(a for a in fig.axes if a.get_title("left").startswith(title))


def test_no_plots_writes_the_results_only_and_the_folder_says_what_it_cannot_draw(tmp_path, capsys):
    out = tmp_path / "out"
    cli.main([str(case(tmp_path, POOL)), "--out", str(out), "--no-plots"])
    assert names(out) == ["fields.npz", "summary.json"] and json.loads((out / "summary.json").read_text())["case"] == "case"
    assert sorted(np.load(out / "fields.npz").files) == ["T", "U", "c", "f", "x", "z"]
    assert [p.name for p in plots.draw(out)] == ["history.png"] and "no section figures" in capsys.readouterr().out


def test_diverged_arc_has_its_history_only(tmp_path):
    row = dict(time=1e-5, volts=12.0, t_max=1e4, u_max=10.0, energy=0.1)
    (tmp_path / "summary.json").write_text(json.dumps(dict(scalars=dict(error="x"), history=[row, row])))
    assert [p.name for p in plots.draw(tmp_path)] == ["history.png"]


def test_a_new_result_removes_the_generated_files_and_nothing_else(tmp_path, short_movies):
    out, path = tmp_path / "out", str(case(tmp_path, POOL))
    cli.main([path, "--out", str(out)])
    assert {"section.png", "history.png"} <= set(names(out))
    (out / "notes.txt").write_text("mine")
    cli.main([path, "--out", str(out), "--no-plots"])
    assert names(out) == ["fields.npz", "notes.txt", "summary.json"]


@pytest.mark.skipif(os.name != "posix", reason="the stand-in ffmpeg is a shell script")
def test_an_ffmpeg_that_stops_halfway_loses_the_movie_only(tmp_path, capsys, short_movies, monkeypatch):
    fake = tmp_path / "bin" / "ffmpeg"
    fake.parent.mkdir()
    fake.write_text('#!/bin/sh\nfor last; do :; done\nhead -c 4000000 >/dev/null\necho half > "$last"\nexit 1\n')
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake.parent}{os.pathsep}{os.environ['PATH']}")
    out = tmp_path / "out"
    cli.main([str(case(tmp_path, POOL)), "run.chunk=5", "--out", str(out)])
    said = capsys.readouterr().out
    assert "no movie: ffmpeg failed" in said and "no figures" not in said
    assert {"section.png", "history.png"} <= set(names(out)) and not list(out.glob("movie*"))


@pytest.mark.parametrize("top, bottom, bars", [(0, 0, ["solid (K)"]), (1, 1, ["liquid (K)"]), (1, 0, ["liquid (K)", "solid (K)"])],
                         ids=["nothing melted", "all melted", "molten top, solid bottom"])
def test_colour_bars_follow_what_the_panels_show(tmp_path, figures, top, bottom, bars):
    out = tmp_path / "out"
    cli.main([str(case(tmp_path, POOL)), "--out", str(out)])
    (out / "frames.npz").unlink(missing_ok=True)
    d = dict(np.load(out / "fields.npz"))
    d["f"] = np.where(np.arange(d["f"].shape[2]) >= d["f"].shape[2] // 2, float(top), float(bottom)) * np.ones_like(d["f"])
    np.savez(out / "fields.npz", **d)
    plots.draw(out)
    assert sorted(a.get_ylabel() for a in figures["section.png"].axes if a.get_ylabel().endswith("(K)")) == bars


def test_fields_after_mixing_carry_their_own_time(tmp_path, short_movies, figures):
    out = tmp_path / "out"
    cli.main([str(case(tmp_path, POOL)), "--out", str(out)])
    (out / "frames.npz").unlink(missing_ok=True)
    plots.draw(out)
    s = json.loads((out / "summary.json").read_text())
    end = s["final"]["t"]
    assert end > 1.2 * s["history"][-1]["t"]  # the mixing stage came after the history
    assert f"t = {end:.3g} s" in figures["section.png"]._suptitle.get_text()
    assert axes(figures["section.png"], "top cells")
    assert axes(figures["history.png"], "melt pool").lines[0].get_xdata() == pytest.approx([end])


def test_anode_maps_are_drawn_at_one_instant(tmp_path, short_movies, figures):
    out = tmp_path / "out"
    cli.main([str(case(tmp_path, ARC)), "--out", str(out)])
    m = dict(np.load(out / "maps.npz"))
    m.update({f"anode_{k}_mean": np.full_like(m["anode_jz"], 1e15) for k in ("q_electron", "q_conduction", "jz")})
    np.savez(out / "maps.npz", **m)
    plots.draw(out)
    total, *parts = [line.get_ydata() for line in axes(figures["anode.png"], "heat flux, mean").lines]
    assert total.max() < 1e6 and total == pytest.approx(sum(parts))
    assert axes(figures["anode.png"], "heat flux, final") and axes(figures["anode.png"], "normal current, final")


def test_an_unconverged_arc_and_its_speeds_are_named(tmp_path, short_movies, figures):
    cli.main([str(case(tmp_path, ARC)), "arc.local_time=true", "--out", str(tmp_path / "out")])
    assert "last iterate, not converged" in figures["fields.png"]._suptitle.get_text()
    assert axes(figures["fields.png"], "in-plane flow speed")
    assert axes(figures["history.png"], "largest velocity component")


@pytest.mark.parametrize("n", [8, 9])
def test_the_section_is_taken_at_y_zero(tmp_path, n):
    pool = config.load(case(tmp_path, POOL), [f"pool.n={n}"]).system
    s = pool.init(300.0)
    shape = s["U"].shape[1:]
    assert shape[1] % 2 == n % 2  # an odd and an even number of cells across y
    y = np.broadcast_to(pool.g["Y"], shape)
    s["U"] = s["U"].at[:].set(np.stack([y, y, y]))
    assert np.asarray(plots.pool_frame(pool, s)["U"]) == pytest.approx(0.0, abs=1e-9)


def test_quasi_two_dimensional_pool_has_a_section_only(tmp_path, short_movies):
    cli.main([str(case(tmp_path, POOL)), "pool.ny=2", "pool.margin=0.5", "pool.slip_y=true", "run.t_mix=0", "--out", str(tmp_path / "out")])
    assert (tmp_path / "out" / "section.png").exists() and (tmp_path / "out" / "history.png").exists()


def test_without_ffmpeg_there_is_no_movie(tmp_path, capsys, short_movies, monkeypatch):
    monkeypatch.setattr(plots.shutil, "which", lambda name: None)
    cli.main([str(case(tmp_path, POOL)), "run.chunk=5", "--out", str(tmp_path / "out")])
    assert "ffmpeg not found" in capsys.readouterr().out and (tmp_path / "out" / "section.png").exists()
    assert not (tmp_path / "out" / "movie.mp4").exists()


def test_without_matplotlib_the_run_still_finishes(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(cli.importlib.util, "find_spec", lambda name: None)
    cli.main([str(case(tmp_path, POOL)), "--out", str(tmp_path / "out")])
    assert "install matplotlib" in capsys.readouterr().out and not (tmp_path / "out" / "section.png").exists()


def test_a_failed_figure_keeps_the_results(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(plots, "draw", lambda out: 1 / 0)
    cli.main([str(case(tmp_path, POOL)), "--out", str(tmp_path / "out")])
    assert "ZeroDivisionError" in capsys.readouterr().out and (tmp_path / "out" / "fields.npz").exists()


@pytest.mark.parametrize("argv, message", [(["--no-plots"], "takes no overrides"), ([], "no summary.json")])
def test_bad_folder(tmp_path, argv, message):
    with pytest.raises(SystemExit, match=message):
        cli.main([str(tmp_path), *argv])


def test_importing_meltax_does_not_import_matplotlib():
    code = "import sys, meltax.cli, meltax.coupled, meltax.plots; assert 'matplotlib' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)


def same(a, b):
    import jax

    la, lb = jax.tree.leaves(a), jax.tree.leaves(b)
    assert len(la) == len(lb) and all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(la, lb))


@pytest.mark.parametrize("kind, text", [("arc", ARC), ("pool", POOL), ("coupled", COUPLED)])
def test_snapshots_do_not_change_the_solution(tmp_path, kind, text):
    c = config.load(case(tmp_path, text))
    run = {"arc": cli.run_arc, "pool": cli.run_pool, "coupled": coupled.run_case}[kind]
    states, frames = [], plots.Frames(limit=4)
    for i, f in enumerate((None, frames)):
        system = c.system if kind != "pool" else config.load(case(tmp_path, text)).system
        r = run(system, tmp_path / str(i), frames=f, **c.run)
        states.append(r if kind == "pool" else r[0] if kind == "arc" else (r[0], r[2]))
    same(*states)
    assert len(frames.items) > 1 and (tmp_path / "1" / "frames.npz").exists() and not (tmp_path / "0" / "frames.npz").exists()


def test_frames_stay_bounded_and_end_with_the_last():
    frames = plots.Frames(limit=10)
    for i in range(203):
        frames(lambda i=i: dict(t=i))
    if frames.last:
        frames._keep()
    t = np.array([m["t"] for m in frames.items])
    assert 5 <= len(t) <= 11 and t[-1] == 202 and len(set(np.diff(t[:-1]))) == 1


def test_melt_depth_and_width_in_the_section():
    v = dict(z=np.array([0.5, 1.5, 2.5, 3.5]), x=np.array([-1.0, 0.0, 1.0]), row=np.ones(3, bool), H=4.0)
    f = np.zeros((2, 3, 4))
    f[1, :2, 2:] = 1.0
    depth, width = plots.melt_size(v, f)
    assert depth == pytest.approx([0.0, 2.0], abs=0.01) and width == pytest.approx([0.0, 2.0], abs=0.01)


def test_a_molten_button_is_drawn_with_its_flow(tmp_path, capsys, short_movies):
    cli.main([str(case(tmp_path, POOL)), "run.T0=2500.0", "run.chunk=5", "--out", str(tmp_path / "out")])
    assert "no figures" not in capsys.readouterr().out and (tmp_path / "out" / "section.png").stat().st_size > 1000


def test_the_view_narrows_to_a_small_melt():
    x, z = np.linspace(-9.5e-3, 9.5e-3, 20), np.linspace(0.5e-3, 9.5e-3, 10)
    f, top = np.zeros((20, 10)), np.zeros((20, 20))
    f[9:11, -1], top[9:11, 9:11] = 1.0, 1.0
    d = dict(x=x, y=x, z=z, metal=np.hypot(x[:, None], x[None, :]) <= 1e-2)
    v = plots._pool_view(dict(R=1e-2, H=1e-2), d, f, top)
    assert v["half"] < 4 and v["z0"] > 5
    assert plots._pool_view(dict(R=1e-2, H=1e-2), d, 0 * f, 0 * top)["z0"] == 0


def test_radial_mean_of_an_axisymmetric_field():
    x = np.linspace(-1, 1, 201)
    r = np.array([0.0, 0.3, 0.7])
    assert plots.radial(x, x, np.hypot(*np.meshgrid(x, x, indexing="ij")), r) == pytest.approx(r, abs=0.01)


def test_rods_are_cut_by_the_plane_that_holds_their_axis():
    cfg = dict(tips=[[3e-3, 0.0, 5e-3], [0.0, 3e-3, 5e-3]], axes=[[0.0, 0.0, 1.0]] * 2, rod_radius=1.6e-3, tip_radius=0.0, cone_half_angle=45.0)
    basis = np.array([[1.0, 0, 0], [0, 0, 1], [0, 1, 0]])
    (p,) = plots._rods(cfg, basis)
    assert p[:, 0].min() == pytest.approx(1.4) and p[:, 0].max() == pytest.approx(4.6) and p[:, 1].min() == pytest.approx(5.0)
    assert plots._rods(dict(tips=cfg["tips"]), basis) == []


def test_colour_ramp_is_evenly_spaced_in_lightness():
    rgb = plots._ramp(plots.ARGON)(np.linspace(0, 1, 32))[:, :3]
    assert (np.diff(rgb @ [0.2126, 0.7152, 0.0722]) > 0).all()


@pytest.mark.skipif(plots.shutil.which("ffmpeg") is None, reason="needs ffmpeg")
@pytest.mark.parametrize("height", [3.1e-3, 4e-3, 7.3e-3])
def test_movie_panels_fit_any_button(tmp_path, short_movies, height):
    frames = plots.Frames()
    c = config.load(case(tmp_path, POOL), [f"button.height={height}"])
    cli.run_pool(c.system, tmp_path / "out", t_end=2e-3, chunk=2, frames=frames)
    assert any(p.name.startswith("movie") for p in plots.draw(tmp_path / "out"))
