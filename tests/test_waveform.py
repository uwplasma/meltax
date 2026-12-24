"""Tests for time-varying current scale in design.column and examples/alloybot/waveform.py."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from alloybot import design as D
from alloybot import schedule as S
from alloybot import waveform as W


def test_column_scale_one_matches_broadcast():
    R, H = D.button(S.VOLUME)
    p = {k: jnp.asarray(v) for k, v in dict(D.NOMINAL, qa=1.0).items()}
    a = D.arc(jnp.full(4, S.I_MAX), p, R)
    a_spot = D.spread_fit()["s1"] * p["width"]
    dt = D.time_grid(20.0)
    h_scalar = np.asarray(D.column(R, H, a["landed"], a["q_peak"], 4, a_spot, 15.0, p, t_end=20.0, n=16, nu=p["nu"], scale=1.0))
    h_vec = np.asarray(D.column(R, H, a["landed"], a["q_peak"], 4, a_spot, 15.0, p, t_end=20.0, n=16, nu=p["nu"], scale=jnp.ones(len(dt))))
    assert np.array_equal(h_scalar, h_vec)


def test_overlap_energy_matches_exact_segment_mean():
    """Codex counterexample: older fit (bq=0.257), t_on=12 s, nonconstant 10-segment schedule."""
    bq = float(S.LAWS["older"]["bq"])
    currents = jnp.array([115.0, 115.0, 115.0, 115.0, 80.0, 115.0, 115.0, 115.0, 115.0, 80.0])
    t_on = 12.0
    scale = W._profile_scale(currents, t_on, bq)
    dt_on = jnp.maximum(0.0, jnp.minimum(W.T_HI, t_on) - W.T_LO)
    integrated = float(jnp.sum(dt_on * scale))
    exact = float(t_on * jnp.mean((currents / W.I_MAX) ** (1.0 + bq)))
    rel_err = abs(integrated - exact) / exact
    assert rel_err < 1e-12, f"integrated={integrated}, exact={exact}, rel_err={rel_err}"


def test_post_switch_off_has_zero_spot_superheat():
    """After t_on, _profile_scale is 0 and design.column sets dTs = 0 so T_spot == T_top (no boiling-pinning excess)."""
    R, H = D.button(S.VOLUME)
    p = {k: jnp.asarray(v) for k, v in dict(D.NOMINAL, qa=1.0).items()}
    a = D.arc(jnp.full(4, S.I_MAX), p, R)
    a_spot = D.spread_fit()["s1"] * p["width"]
    bq = float(S.LAWS["newer"].get("bq", D.arc_fit()["bq"]))
    t_on = 12.0
    currents = jnp.array([115.0, 110.0, 105.0, 100.0, 95.0, 90.0, 85.0, 80.0, 90.0, 115.0])
    scale = W._profile_scale(currents, t_on, bq)
    off_mask = np.asarray(W.T_LO >= t_on)
    assert np.all(np.asarray(scale)[off_mask] == 0.0)
    hist = np.asarray(D.column(R, H, a["landed"], a["q_peak"], 4, a_spot, t_on, p, t_end=W.T_MAX, n=16, nu=p["nu"], scale=scale))
    t_top = hist[off_mask, D.KEYS.index("T_top")]
    t_spot = hist[off_mask, D.KEYS.index("T_spot")]
    # With dTs == 0, T_spot is soft-min(T_top, T_boil) <= T_top (never superheated above T_top)
    assert np.all(t_spot <= t_top + 1e-6), f"max superheat after switch-off: {np.max(t_spot - t_top)}"


def test_nonconstant_schedule_gradients_wrt_currents_and_duration():
    """Reverse-mode jax.grad matches central FD for BOTH segment currents I_j and duration t_on away from knots."""
    R, H = D.button(S.VOLUME)
    p = {k: jnp.asarray(v) for k, v in dict(D.NOMINAL, qa=1.0).items()}
    bq = float(S.LAWS["older"]["bq"])
    # Pick t_on = 12.37 s so segment boundaries j * t_on / 4 do not land on time_grid knots
    currents0 = jnp.array([112.0, 96.0, 84.0, 108.0])
    t_on0 = jnp.asarray(12.37)

    def loss(currents, t_on):
        a = D.arc(jnp.full(4, W.I_MAX), p, R)
        scale = W._profile_scale(currents, t_on, bq)
        hist = D.column(R, H, a["landed"], a["q_peak"], 4, D.spread_fit()["s1"] * p["width"], t_on, p, t_end=W.T_MAX, n=16, nu=p["nu"], scale=scale)
        return jnp.min(hist[:, W.SKULL_COL])

    g_i_ad, g_t_ad = jax.grad(loss, argnums=(0, 1))(currents0, t_on0)
    g_i_ad, g_t_ad = np.asarray(g_i_ad), float(g_t_ad)

    eps_i = 1e-3
    g_i_fd = np.array([
        (float(loss(currents0 + jnp.eye(len(currents0))[j] * eps_i, t_on0)) - float(loss(currents0 - jnp.eye(len(currents0))[j] * eps_i, t_on0)))
        / (2 * eps_i)
        for j in range(len(currents0))
    ])
    rel_i = np.max(np.abs(g_i_ad - g_i_fd)) / max(np.max(np.abs(g_i_fd)), 1e-12)
    assert rel_i < 1e-4, f"current grad rel err {rel_i}: ad={g_i_ad}, fd={g_i_fd}"

    eps_t = 1e-3
    g_t_fd = (float(loss(currents0, t_on0 + eps_t)) - float(loss(currents0, t_on0 - eps_t))) / (2 * eps_t)
    rel_t = abs(g_t_ad - g_t_fd) / max(abs(g_t_fd), 1e-12)
    assert rel_t < 1e-4, f"duration grad rel err {rel_t}: ad={g_t_ad}, fd={g_t_fd}"


def test_compare_results_gates_failing_infeasible_and_unconverged():
    ok_const = {"currents": np.array([100.0]), "t_on": 12.0, "success": True, "status": 0}
    ok_var = {"currents": np.full(10, 100.0), "t_on": 12.0, "success": True, "status": 0}

    # Unconverged solver rejected
    bad_solver = {**ok_var, "success": False, "status": 1}
    r = W.compare_results(ok_const, bad_solver, 0.55, 100.0, 0.55, 99.5, target=0.5)
    assert not r["valid"] and "INVALID" in r["verdict"] and "as good as" not in r["verdict"]

    # Hard target missed rejected
    r_miss = W.compare_results(ok_const, ok_var, 0.55, 100.0, 0.45, 99.5, target=0.5)
    assert not r_miss["valid"] and "hard share" in r_miss["verdict"]

    # Non-finite energy rejected
    r_nan = W.compare_results(ok_const, ok_var, 0.55, 100.0, 0.55, float("nan"), target=0.5)
    assert not r_nan["valid"] and "non-finite" in r_nan["verdict"]

    # Valid case with no improvement reports signed diff and "search found no improvement"
    r_no_imp = W.compare_results(ok_const, ok_var, 0.55, 100.0, 0.55, 100.5, target=0.5)
    assert r_no_imp["valid"] and r_no_imp["delta_kj"] == 0.5
    assert "search found no improvement" in r_no_imp["verdict"]
    assert "equivalent" not in r_no_imp["verdict"].lower()


def test_waveform_optimise_respects_fitted_bounds_for_both_fits():
    assert W.I_MIN == 80.0 and W.I_MAX == 115.0
    members = S.sample(8, seed=0)
    for law in S.LAWS:
        m = S.with_law(members, law)
        res = W.optimise(m, law, k=4, maxiter=3)
        currents, t_on = res["currents"], res["t_on"]
        assert len(currents) == 4 and res["nfev"] > 0
        assert np.all((currents >= W.I_MIN) & (currents <= W.I_MAX)), currents
        assert W.T_MIN <= t_on <= W.T_MAX
        melted, energy, finite = W.evaluate(currents, t_on, m, law)
        assert finite and 0.0 <= melted <= 1.0 and np.isfinite(energy) and energy > 0.0


def test_evaluate_rejects_nonfinite_skulls_before_thresholding(monkeypatch):
    """[0, 0, 0, NaN] skulls must return share=NaN and finite=False (never 0.75)."""
    fake_skulls = jnp.array([0.0, 0.0, 0.0, jnp.nan])
    monkeypatch.setattr(W.jax, "vmap", lambda fn, in_axes=0: (lambda *args, **kwargs: fake_skulls))
    share, energy, finite = W.evaluate(np.array([115.0]), 10.0, {"dummy": jnp.zeros(4)}, "newer")
    assert np.isnan(share), f"expected NaN share, got {share}"
    assert finite is False
    assert np.isfinite(energy)


def test_main_flags_failure_when_both_varying_solves_fail(monkeypatch, capsys):
    """If both 10-segment solves fail while const succeeds, main() must NOT print ok, +0.00%, or 'search found no improvement'."""
    dummy_train = {"tag": "train"}
    dummy_eval = {"tag": "eval"}
    monkeypatch.setattr(W.S, "provenance", lambda: None)
    monkeypatch.setattr(W.S, "sample", lambda n, seed=0: dummy_train if seed == W.TRAIN_SEED else dummy_eval)
    monkeypatch.setattr(W.S, "with_law", lambda m, law: {**m, "law": law})

    def fake_ladder(members, law, current=W.I_MAX, volume=S.VOLUME, target=W.TARGET):
        return {
            "currents": np.array([current]),
            "t_on": 10.0,
            "nfev": 5,
            "success": True,
            "status": 0,
            "message": "ok",
            "train_share": 0.6,
            "train_energy": 100.0,
            "train_finite": True,
            "selection_valid": True,
        }

    def fake_optimise(members, law, k=W.SEGMENTS, volume=S.VOLUME, init_currents=None, init_t_on=None, **kwargs):
        if k == 1:
            return {"currents": np.array([115.0]), "t_on": 10.0, "nfev": 10, "success": True, "status": 0, "message": "ok", "fun": 1.0}
        return {"currents": np.full(k, 100.0), "t_on": 11.0, "nfev": 50, "success": False, "status": 1, "message": "failed", "fun": 2.0}

    monkeypatch.setattr(W, "fixed_current_ladder", fake_ladder)
    monkeypatch.setattr(W, "optimise", fake_optimise)
    monkeypatch.setattr(W, "evaluate", lambda currents, t_on, members, law, volume=S.VOLUME: (0.6, 100.0, True))

    W.main()
    out = capsys.readouterr().out
    assert "INVALID comparison" in out
    assert "varying solver did not converge" in out
    assert "search found no improvement" not in out
    assert "warm_start=FAIL" in out and "fresh_start=FAIL" in out
    var_lines = [line for line in out.splitlines() if "| I(t) (10) |" in line]
    assert len(var_lines) == len(S.LAWS)
    for line in var_lines:
        assert "| INVALID | FAIL |" in line and "| ok |" not in line and "+0.00%" not in line


def test_selection_uses_training_only_and_missed_eval_target_invalidates(monkeypatch):
    """Selection uses training draws ONLY; a frozen winner that misses eval target invalidates the comparison."""
    cand_a = {"currents": np.full(10, 110.0), "t_on": 9.0, "success": True, "status": 0, "start": "warm_start"}
    cand_b = {"currents": np.full(10, 115.0), "t_on": 11.0, "success": True, "status": 0, "start": "fresh_start"}
    train_members = {"split": "train"}
    eval_members = {"split": "eval"}

    def fake_eval(currents, t_on, members, law, volume=S.VOLUME):
        if members["split"] == "train":
            # Both feasible on train; cand_a has lower energy so MUST be selected
            return (0.55, 90.0, True) if t_on == 9.0 else (0.60, 105.0, True)
        # On eval, frozen cand_a misses target (0.45 < 0.50), while cand_b would have passed
        return (0.45, 90.0, True) if t_on == 9.0 else (0.60, 105.0, True)

    monkeypatch.setattr(W, "evaluate", fake_eval)
    winner, _ = W.select_on_training([cand_a, cand_b], train_members, "newer", target=0.5)
    assert winner["t_on"] == 9.0, "must freeze cand_a from training alone"

    pv, ev, fv = W.evaluate(winner["currents"], winner["t_on"], eval_members, "newer")
    const_res = {"currents": np.array([115.0]), "t_on": 10.0, "success": True, "status": 0}
    cmp = W.compare_results(const_res, winner, 0.55, 100.0, pv, ev, target=0.5, fc=True, fv=fv)
    assert not cmp["valid"] and "varying eval hard share" in cmp["verdict"]


@pytest.mark.parametrize("bad", ["varying", "constant", "nan"])
def test_main_marks_invalid_when_training_selection_fails(monkeypatch, capsys, bad):
    """If no candidate qualifies on training (infeasible or NaN), every affected comparison must be INVALID even if eval passes."""
    monkeypatch.setattr(W.S, "provenance", lambda: None)
    monkeypatch.setattr(W.S, "sample", lambda n, seed: seed)
    monkeypatch.setattr(W.S, "with_law", lambda x, law: x)
    monkeypatch.setattr(W.S, "LAWS", {"toy": {}})
    monkeypatch.setattr(
        W,
        "optimise",
        lambda *a, k=W.SEGMENTS, **kw: {
            "currents": np.full(k, 100.0),
            "t_on": 12.0,
            "nfev": 1,
            "success": True,
            "status": 0,
        },
    )

    def fake_ev(c, t, m, *a):
        if m == W.TRAIN_SEED and ((len(c) == 10 and bad != "constant") or (len(c) == 1 and c[0] == 100.0 and bad == "constant")):
            return (float("nan"), 50.0, False) if bad == "nan" else (0.25, 50.0, True)
        return (0.625, 50.0 if len(c) == 10 else 60.0, True)

    monkeypatch.setattr(W, "evaluate", fake_ev)
    W.main()
    out = capsys.readouterr().out
    assert "INVALID comparison vs opt-const (1)" in out
    var_line = [line for line in out.splitlines() if "| I(t) (10) |" in line][0]
    assert "| INVALID |" in var_line
    if bad in ("varying", "nan"):
        assert "-16.67%" not in out and "16.67%" not in out
        assert "INVALID comparison vs 115A ladder" in out
        assert "selected=NONE" in out
    else:
        assert "| opt-const (1) |" in out and "| INFEAS |" in out
        ladder_line = [line for line in out.splitlines() if "| 115A ladder |" in line][0]
        assert "| INVALID |" in ladder_line


def test_fixed_current_ladder_finds_minimum_feasible_duration():
    """Fixed 115 A duration ladder converges on training draws and achieves >= TARGET hard share."""
    members = S.with_law(S.sample(8, seed=0), "newer")
    res = W.fixed_current_ladder(members, "newer", current=W.I_MAX, target=W.TARGET, steps=8)
    assert res["success"] and res["status"] == 0
    assert np.allclose(res["currents"], [W.I_MAX])
    assert W.T_MIN <= res["t_on"] <= W.T_MAX
    assert res["train_finite"] and res["train_share"] >= W.TARGET
