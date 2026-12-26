"""The current I(t) of examples/alloybot/waveform.py: its power in design.column, and the script on a small case."""
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.optimize

from alloybot import design as D
from alloybot import schedule as S

T_END = 30.0
SCRIPT = Path(D.__file__).with_name("waveform.py")


def rows(currents, t_on, exponent=1.257, **kw):
    R, H = D.button(S.VOLUME)
    p = {k: jnp.asarray(v) for k, v in dict(D.NOMINAL, qa=1.0).items()}
    a = D.arc(jnp.full(4, S.I_MAX), p, R)
    kw = kw or dict(scale=D.current_scale(currents / S.I_MAX, t_on, exponent, T_END))
    return D.column(R, H, a["landed"], a["q_peak"], 4, D.spread_fit()["s1"] * p["width"], t_on, p, t_end=T_END, n=16, nu=p["nu"], **kw)


def test_a_constant_current_gives_the_plain_column_while_the_arc_is_on():
    on = np.cumsum(D.time_grid(T_END)) - D.time_grid(T_END) < 12.37  # later the plain column keeps its spot superheat
    np.testing.assert_allclose(rows(jnp.full(10, S.I_MAX), 12.37)[on], rows(None, 12.37, scale=1.0)[on], rtol=1e-10, atol=1e-10)


def test_the_steps_carry_the_energy_of_the_segments():
    ratios, t_on = jnp.array([115.0] * 4 + [80.0] + [115.0] * 4 + [80.0]) / 115.0, 12.0
    hi = np.cumsum(D.time_grid(T_END))
    on = np.clip(t_on - (hi - D.time_grid(T_END)), 0.0, D.time_grid(T_END))
    np.testing.assert_allclose(on @ D.current_scale(ratios, t_on, 1.257, T_END), t_on * np.mean(ratios**1.257), rtol=1e-12)


def test_no_spot_superheat_after_switch_off():
    r = np.asarray(rows(jnp.linspace(115.0, 80.0, 10), 12.0))
    off = np.cumsum(D.time_grid(T_END)) - D.time_grid(T_END) >= 12.0
    assert np.all(r[off, D.KEYS.index("T_spot")] <= r[off, D.KEYS.index("T_top")] + 1e-6)


def test_gradient_in_the_currents_and_the_arc_time_matches_central_differences():
    x = jnp.array([112.0, 96.0, 84.0, 108.0, 12.37])  # segment ends off the time steps
    skull = jax.jit(lambda x: jnp.min(rows(x[:-1], x[-1])[:, D.KEYS.index("skull")]))
    differences = [(skull(x + h) - skull(x - h)) / 2e-3 for h in 1e-3 * jnp.eye(5)]
    np.testing.assert_allclose(jax.grad(skull)(x), differences, rtol=1e-4)


SOLVE = "share_and_slopes = jax.jit(jax.value_and_grad(melted_share, argnums=(0, 1)))"


def with_a_simple_share(tmp_path, monkeypatch):
    """The script with a share that grows linearly with the arc time times the mean current, 0.5 at 8 s x 115 A. No furnace model."""
    def share(currents, t_on):
        m = float(jnp.mean(currents)) / 115.0
        return 0.5 + 0.1 * (t_on * m - 8.0), (np.full(len(currents), 0.1 * t_on / 115.0 / len(currents)), 0.1 * m)

    monkeypatch.setattr(S, "LAWS", {"older": S.LAWS["older"]})
    source = SCRIPT.read_text()
    assert source.count(SOLVE) == 1
    source = source.replace(SOLVE, "share_and_slopes = SHARE_MODEL").replace('D.RES / "design" / "waveform.png"', "FIGURE_PATH")
    out = {"__file__": str(SCRIPT), "__name__": "waveform", "SHARE_MODEL": share, "FIGURE_PATH": tmp_path / "waveform.png"}
    return compile(source, str(SCRIPT), "exec"), out


def test_energy_and_gradient_where_the_arc_time_is_known(tmp_path, monkeypatch):
    code, out = with_a_simple_share(tmp_path, monkeypatch)
    exec(code, out)
    x, n = np.linspace(80.0, 115.0, 10), out["exponent"]
    exact = lambda x: out["full_power"] * np.mean((x / 115.0) ** n) * 8.0 / np.mean(x / 115.0)
    e, g, t_on = out["energy"](x, 12.0)
    again = [out["scaled"](u)[0] for u in (np.ones(10), np.zeros(10), np.ones(10))]
    assert again[0] == again[2]  # whatever was evaluated in between
    np.testing.assert_allclose([e, t_on], [exact(x), 8.0 / np.mean(x / 115.0)], rtol=1e-8)
    np.testing.assert_allclose(g, [(exact(x + h) - exact(x - h)) / 2e-3 for h in 1e-3 * np.eye(10)], rtol=1e-6)


@pytest.mark.parametrize("share, slope, error", [
    (np.nan, 0.1, FloatingPointError), (0.4, np.inf, FloatingPointError), (0.5, 0.0, RuntimeError), (0.4, 0.1, RuntimeError)])
def test_a_solve_without_a_usable_arc_time_is_refused(tmp_path, monkeypatch, share, slope, error):
    code, out = with_a_simple_share(tmp_path, monkeypatch)
    exec(code, out)
    with pytest.raises(error):
        out["energy"](np.full(10, 115.0), 9.0, share_and_slopes=lambda currents, t_on: (share, (np.zeros(10), slope)))
    with pytest.raises(FloatingPointError, match="energy"):
        out["energy"](np.full(10, 115.0), 9.0, full_power=np.nan)


def test_a_failed_search_gives_no_row_and_no_figure(tmp_path, monkeypatch, capsys):
    code, out = with_a_simple_share(tmp_path, monkeypatch)
    real = scipy.optimize.minimize

    def fails(*args, **kw):
        result = real(*args, **kw)
        result.success = False
        return result

    monkeypatch.setattr(scipy.optimize, "minimize", fails)
    with pytest.raises(RuntimeError, match="did not converge"):
        exec(code, out)
    assert "| varying |" not in capsys.readouterr().out and not (tmp_path / "waveform.png").exists()


def test_the_script_on_a_small_case(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "LAWS", {"older": S.LAWS["older"]})
    source = SCRIPT.read_text()
    for old, new in (("DRAWS = 32", "DRAWS = 4"), ("CELLS = 32", "CELLS = 16"), ("SEGMENTS = 10", "SEGMENTS = 3"), ("ITERATIONS = 20", "ITERATIONS = 2"), ("(0, 3, 6, 9)", "(0, 2)"),
                     ("(80.0, 90.0, 100.0, 110.0, 115.0)", "(80.0, 115.0)"), ('D.RES / "design" / "waveform.png"', f"Path({str(tmp_path / 'waveform.png')!r})")):
        assert source.count(old) == 1
        source = source.replace(old, new)
    out = {"__file__": str(SCRIPT), "__name__": "waveform"}
    exec(compile(source, str(SCRIPT), "exec"), out)
    r = out["results"]["older"]
    np.testing.assert_allclose(r["gradient"][[0, 2]], r["differences"], atol=1e-4 * np.abs(r["gradient"]).max())  # through the arc time
    for currents, t_on in (r["constant"], r["varying"]):
        assert np.all((currents >= 80.0) & (currents <= 115.0))
        np.testing.assert_allclose(out["melted_share"](jnp.asarray(currents), t_on), 0.5, atol=1e-8)
    assert r["energies"][1] <= r["energies"][0] * (1 + 1e-9) and (tmp_path / "waveform.png").stat().st_size > 0
