"""The table of settings written by examples/alloybot/design_study.py."""
import json

import jax.numpy as jnp
import pytest


def test_each_row_of_the_settings_table_shows_its_own_setting(tmp_path, monkeypatch):
    from alloybot import design_study as S

    def robust(P, currents, t_on, volume):  # loss and share name the setting
        al = jnp.mean(jnp.asarray(currents)) * t_on * jnp.ones(2)
        return jnp.mean(al), (t_on / 200, dict(al_mg=al, superheat=al))

    def predict(p, **kw):
        return dict(melt=p["x"], efolds=p["x"], t_mix=p["x"], al_mg=p["x"])

    monkeypatch.setattr(S, "OUT", tmp_path)
    monkeypatch.setattr(S, "members", lambda: dict(x=jnp.ones(2)))
    monkeypatch.setattr(S, "robust", robust)
    monkeypatch.setattr(S.D, "predict", predict)
    monkeypatch.setattr(S, "size_limits", lambda P: ({}, []))
    S.optimise()
    end = json.loads((tmp_path / "optimise.json").read_text())["i_gradient"]
    row = next(line for line in (tmp_path / "optimise.md").read_text().splitlines() if "(gradient" in line)
    share, loss = row.split("|")[-3:-1]
    assert float(share) == pytest.approx(end["p_full"], abs=0.0051, rel=0)
    assert float(loss.split("+-")[0]) == pytest.approx(end["al_mean"], abs=0.0051, rel=0)
