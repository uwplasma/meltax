"""Figures and movie of a run, on grids small enough to run in seconds."""
import json
import subprocess
import sys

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


def test_no_plots(tmp_path):
    cli.main([str(case(tmp_path, POOL)), "--out", str(tmp_path / "out"), "--no-plots"])
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["fields.npz", "summary.json"]


def test_folder_without_movie_frames_or_fields(tmp_path, short_movies):
    cli.main([str(case(tmp_path, POOL)), "--out", str(tmp_path / "out"), "--no-plots"])
    assert [p.name for p in plots.draw(tmp_path / "out")] == ["section.png", "history.png"]
    row = dict(time=1e-5, volts=12.0, t_max=1e4, u_max=10.0, energy=0.1)
    (tmp_path / "bad").mkdir()  # a diverged arc leaves its history only
    (tmp_path / "bad" / "summary.json").write_text(json.dumps(dict(scalars=dict(error="x"), history=[row, row])))
    assert [p.name for p in plots.draw(tmp_path / "bad")] == ["history.png"]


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
    v = plots._pool_view(dict(R=1e-2, H=1e-2), dict(x=x, z=z), f, top)
    assert v["half"] < 4 and v["z0"] > 5
    assert plots._pool_view(dict(R=1e-2, H=1e-2), dict(x=x, z=z), 0 * f, 0 * top)["z0"] == 0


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


@pytest.mark.parametrize("height", [3.1e-3, 4e-3, 7.3e-3])
def test_movie_panels_fit_any_button(tmp_path, short_movies, height):
    frames = plots.Frames()
    c = config.load(case(tmp_path, POOL), [f"button.height={height}"])
    cli.run_pool(c.system, tmp_path / "out", t_end=2e-3, chunk=2, frames=frames)
    assert any(p.name.startswith("movie") for p in plots.draw(tmp_path / "out"))
