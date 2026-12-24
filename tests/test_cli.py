"""Case files and the command line, on grids small enough to run in seconds."""
import json
from pathlib import Path

import numpy as np
import pytest

from meltax import cli, config, coupled

EXAMPLES = Path(__file__).parents[1] / "examples"
ARC = """model = "arc"
[arc]
currents = [100]
tips = [[0.0, 0.0, 5e-3]]
local_time = false
em_every = 2
[grid]
fine = 1e-3
half = 6e-3
core = 2e-3
top = 2e-3
coarse = 2e-3
[run]
steps = 50
"""
POOL = """model = "pool"
[button]
radius = 4e-3
height = 4e-3
[electrodes]
currents = [60.0]
[pool]
n = 8
film = "none"
forces = ["marangoni"]
[run]
t_end = 0.02
t_mix = 0.01
chunk = 20
"""


def case(tmp_path, text, name="case.toml"):
    (tmp_path / name).write_text(text)
    return tmp_path / name


@pytest.mark.parametrize("path", sorted(EXAMPLES.rglob("*.toml")), ids=lambda p: p.stem)
def test_every_example_loads(path, monkeypatch):
    monkeypatch.setattr(config.P, "Pool", lambda *a, **k: (a, k))  # check the inputs without the field set-up
    c = config.load(path)
    assert c.model in ("arc", "pool", "coupled") and c.system is not None


def test_overrides_types_and_relative_paths(tmp_path):
    c = config.load(case(tmp_path, ARC), ["arc.currents=[150.0]", "arc.anode_field=map.npz", "arc.upwind=1", "grid.fine=2e-3"])
    assert c.system.currents == (150.0,) and c.system.upwind == 1 and isinstance(c.system.tips[0][0], float)
    assert c.system.anode_field == str(tmp_path / "map.npz") and c.system.edges[0][1] - c.system.edges[0][0] == pytest.approx(2e-3)
    assert config.read(case(tmp_path, ARC), ["run.label=a b"])["run"]["label"] == "a b"  # not TOML: taken as a string


@pytest.mark.parametrize("text, overrides, message", [
    (ARC, ["arc.curent=[1.0]"], "unknown key curent"),
    (ARC, ["arc.local_time=1"], "expected bool"),
    (ARC, ["arc.upwind=1.5"], "expected int"),
    (ARC, ["arc.gas=3"], "expected str"),
    (ARC, ["run.stepz=3"], "[run]: unknown key stepz"),
    (ARC, ["ring.radius=1e-3", "ring.spin=1"], "[ring]: unknown key spin"),
    (ARC, ["bogus"], "not key=value"),
    (ARC.replace('"arc"', '"plasma"'), [], "model must be"),
    (ARC + "nonsense", [], "case.toml"),
    (POOL, ["pool.viscosity=1"], "[pool]: unknown key viscosity"),
    (POOL, ["electrodes.n=2"], "n = 2 but 1 currents"),
    (POOL, ["button.volume=1e-6", "button.mass=1"], "[button]: unknown key mass"),
    (POOL.replace("radius = 4e-3\n", ""), [], "needs radius and height, or volume"),
    (POOL.replace("currents = [60.0]\n", ""), [], "needs currents"),
    (POOL, ["electrodes=3"], "[electrodes] must be a table"),
])
def test_bad_cases_name_the_key(tmp_path, text, overrides, message):
    with pytest.raises(config.ConfigError, match=message.replace("[", r"\[").replace("]", r"\]")):
        config.load(case(tmp_path, text), overrides)


def test_stepped_currents_turn_round_the_electrodes(tmp_path, monkeypatch):
    monkeypatch.setattr(config.P, "Pool", lambda R, H, el, cur, **k: cur)
    cur = config.load(case(tmp_path, POOL), ["electrodes.currents=[1.0, 2.0, 3.0, 4.0]", "electrodes.period=1.0", "electrodes.scale=2.0"]).system
    assert np.asarray(cur(0.3)).tolist() == [4.0, 6.0, 8.0, 2.0]
    c = config.load(case(tmp_path, POOL), ["button.volume=3.4e-6", "button.radius=0"])  # volume wins
    assert c.system(0.0).tolist() == [60.0]


def test_pool_run_writes_summary_and_fields(tmp_path, capsys):
    cli.main([str(case(tmp_path, POOL)), "pool.h_contact=1e4", "--out", str(tmp_path / "out"), "--no-plots"])
    s = json.loads((tmp_path / "out" / "summary.json").read_text())
    f = np.load(tmp_path / "out" / "fields.npz")
    assert s["final"]["t"] == pytest.approx(0.03) and s["grid"][0] == 8 and len(s["history"]) >= 1 and "mixing_time_s" in s
    assert f["T"].shape == (8, 8, s["grid"][2]) and np.isfinite(f["T"]).all() and f["T"].max() > 300.0
    assert "results in" in capsys.readouterr().out


def test_case_file_is_the_command(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(cli, "run_pool", lambda system, out, **run: seen.append((str(out), run["t_end"], run["chunk"])))
    monkeypatch.setattr(config, "pool", lambda c: config.Case("pool", None, c["run"]))
    path = str(case(tmp_path, POOL))
    for argv in ([path, "run.t_end=0.5"], ["run", path, "run.t_end=0.5"]):  # the second: older job scripts
        cli.main(argv + ["--out", "d"])
    cli.main([path, "--out", "d", "run.t_end=0.5"])  # overrides may follow the option
    assert seen == [("d", 0.5, 20)] * 3
    cli.main([path, "run.chunk=5"])
    assert seen[-1] == (str(Path("results") / "case_chunk=5"), 0.02, 5)
    monkeypatch.setattr(cli.sys, "argv", ["meltax", path, "--out", "e"])
    cli.main()
    assert seen[-1][0] == "e"


@pytest.mark.parametrize("argv", [["missing.toml"], ["run", "missing.toml"]])
def test_missing_case_file_exits_with_its_name(argv):
    with pytest.raises(SystemExit, match="meltax: .*missing.toml"):
        cli.main(argv)


def test_summary_records_the_code_that_ran(tmp_path, capsys, monkeypatch):
    import hashlib
    import subprocess

    import meltax

    cli.main([str(case(tmp_path, POOL)), "run.t_end=0.01", "--out", str(tmp_path / "out"), "--no-plots"])
    text = (tmp_path / "out" / "summary.json").read_text()
    c = json.loads(text)["code"]
    path = Path(meltax.__file__).resolve().parent
    h = hashlib.sha256(b"".join(f.read_bytes() for f in sorted(path.glob("*.py")))).hexdigest()
    assert h.startswith(c["source"]) and c["version"] == meltax.__version__ and str(path.parent) not in text  # no local path kept
    assert f"from {path}" in capsys.readouterr().out.splitlines()[0]
    head = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if (path.parents[1] / ".git").exists():  # run from a checkout: its commit, and none when git is missing
        assert c["commit"] == head
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError("git")))
    assert cli.code()[0] == dict(c, commit=None)


def test_button_volume_uses_the_pool_properties(tmp_path, monkeypatch):
    monkeypatch.setattr(config.P, "Pool", lambda R, H, el, cur, **k: (R, H))
    R, H = config.load(case(tmp_path, POOL), ["button.volume=2e-6", "pool.gamma=0.3", "pool.rho=2000.0", "pool.gravity=1.62", "pool.R_seat=1e-4", "pool.lid_view=0.5", "pool.T_lid=500.0"]).system
    assert H == pytest.approx(config.P.sessile_drop(2e-6, gamma=0.3, rho=2000.0, gravity=1.62)["height"]) and R == pytest.approx(np.sqrt(2e-6 / (np.pi * H)))


def test_mixing_time_without_liquid_is_none(tmp_path):
    cli.main([str(case(tmp_path, POOL)), "electrodes.currents=[0.0]", "run.t_end=0.01", "--out", str(tmp_path / "out"), "--no-plots"])
    s = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert s["final"]["melt_fraction"] == 0.0 and s["mixing_time_s"] is None


def test_arc_run_restarts_and_resumes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = case(tmp_path, ARC)
    cli.main([str(path), "run.restart_every=0", "--no-plots"])  # default results/<case>_<overrides>
    out = tmp_path / "results" / "case_restart_every=0"
    s = json.loads((out / "summary.json").read_text())
    assert len(s["history"]) == 5 and s["scalars"]["cells"] == [10, 10, 6] and "statistics" in s["scalars"] and (out / "restart.npz").exists()
    maps, fields = np.load(out / "maps.npz"), np.load(out / "fields.npz")
    assert maps["T_plane_y0"].shape == (10, 6) and maps["u_plane_zmid"].shape == (3, 10, 10) and "anode_q_conduction_mean" in maps
    assert fields["T"].shape == (10, 10, 6)
    c = config.load(path, ["run.steps=60", "run.restart=true"])
    state, _, history = cli.run_arc(c.system, out, **c.run)  # continues from the restart file
    assert len(history) == 6 and np.isfinite(np.asarray(state.T)).all()
    state, _, history = cli.run_arc(c.system, tmp_path / "b", steps=50, start=str(out / "fields.npz"))
    assert len(history) == 5


def test_diverged_arc_keeps_its_record(tmp_path, monkeypatch):
    def fail(*a, **k):
        e = cli.A.Diverged("field update 10: Mach number >= 1")
        e.history = [dict(stop=0.0, energy=1.0, change=1.0, solver_capped=0.0, pcg_phi=1.0, pcg_p=1.0, mach=1.2, volts=1.0, t_max=1.0, u_max=1.0)]
        raise e
    monkeypatch.setattr(cli.A, "solve", fail)
    with pytest.raises(cli.A.Diverged):
        cli.run_arc(config.load(case(tmp_path, ARC)).system, tmp_path / "out")
    assert "Mach" in json.loads((tmp_path / "out" / "summary.json").read_text())["scalars"]["error"]


def test_help_and_bad_case_exit(tmp_path, capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(["--help"])
    assert e.value.code == 0 and "meltax" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="unknown key"):
        cli.main([str(case(tmp_path, ARC)), "arc.nope=1"])


COARSE = {"arc": ["grid.fine=1e-3", "grid.coarse=2e-3", "run.steps=50"], "pool": ["pool.n=8", "run.t_end=1e-3", "run.t_mix=0.0", "run.chunk=5"]}
COARSE["coupled"] = ["grid.fine=1e-3", "grid.coarse=2e-3", "pool.n=8", "run.t_end=2e-3", "run.exchange_every=1e-3", "run.arc_updates=20", "run.samples=1"]


@pytest.mark.slow  # 4 to 25 s per case, mostly compilation
@pytest.mark.parametrize("path", sorted(EXAMPLES.rglob("*.toml")), ids=lambda p: p.stem)
def test_every_example_takes_a_step_on_a_coarse_grid(path, tmp_path):
    """Each case file builds its model and advances on a coarsened grid with finite fields, heated above the start."""
    model = config.read(path)["model"]
    c = config.load(path, COARSE[model])
    if model == "arc":
        state, _, history = cli.run_arc(c.system, tmp_path, **c.run)
        T = np.asarray(state.T)
        assert len(history) >= 1 and np.isfinite(T).all() and T.max() > 1e3
    else:
        (coupled.run_case if model == "coupled" else cli.run_pool)(c.system, tmp_path, **c.run)
        T = np.load(tmp_path / "fields.npz")["T"]
        assert np.isfinite(T).all() and T.max() > 300.0 and T.min() > 250.0


def test_arc_run_shorter_than_one_record(tmp_path):
    cli.run_arc(config.load(case(tmp_path, ARC)).system, tmp_path / "out", steps=10)
    assert (tmp_path / "out" / "summary.json").exists()


def test_mixing_tracer_does_not_replace_an_alloy_composition(tmp_path):
    # in an alloy pool c is the composition: a 0/1 tracer in it would run half the liquid as pure B
    import jax.numpy as jnp

    pool = config.P.Pool(4e-3, 4e-3, config.P.electrodes(4e-3, n=1), lambda t: jnp.zeros(1), n=8, flow=False, film=None, alloy=("Ti", "Al"))
    with pytest.raises(ValueError, match="t_mix"):
        cli.run_pool(pool, tmp_path / "out", t_end=1e-3, t_mix=1e-3, T0=2300.0)
