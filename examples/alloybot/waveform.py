"""Gradient search over a time-varying current I(t), next to two constant-current searches. python examples/alloybot/waveform.py

Four equal electrodes, piecewise-constant current I(t) in [80, 115] A (the fitted current range of design.FIT_RUNS,
80 and 115 A per electrode; no extrapolation below 80 A or above 115 A) over K = 10 equal-duration segments of an arc
of duration t_on, minimised for electrical energy on a 3.4 cm3 button subject to melting through (skull <= 1 mm,
design.FULL) in at least TARGET of prior draws (schedule.sample). Per-step power scaling uses exact interval overlap
on the on-portion of each step, and post-switch-off steps (on == 0) have scale == 0 (zero spot superheat dTs = 0).

Three arms are compared under both arc-heat fits (schedule.LAWS: newer bq = -0.23, older bq = +0.257):
  1. Fixed 115 A duration ladder (bisection over t_on on training hard feasibility)
  2. 2-DOF constant current (I, t_on)
  3. 10-segment time-varying current I(t) (warm-start from constant + fresh start; constant is never placed in the
     varying candidate pool)

All candidate selection uses training hard feasibility ONLY (TRAIN_SEED = 0). Frozen winners are evaluated ONCE on a
fresh untouched evaluation seed (EVAL_SEED = 2).

What the table does not show: whether a varying current can save energy. The arms stop on different criteria. The ladder
stops at the shortest feasible time found by bisection on the hard training share. The two gradient searches minimise a
smooth penalty, and the hard share they attain can lie above TARGET, at a higher energy. Where the ladder has the lowest
energy, a lower-energy feasible constant was available under the hard training criterion. That says nothing about the
best waveform.
"""
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).parent.parent))
from alloybot import design as D  # noqa: E402
from alloybot import schedule as S  # noqa: E402

I_MIN, I_MAX = 80.0, S.I_MAX  # A per electrode; fitted range of design.FIT_RUNS (no extrapolation below 80 or above 115 A)
T_MIN, T_MAX = 2.0, 30.0  # s, arc duration bounds and time grid horizon
SEGMENTS = 10  # piecewise-constant current segments over [0, t_on]
TARGET = 0.5  # melted-through share (50 % of prior draws, feasible inside 80-115 A for both fits)
TRAIN_N, EVAL_N = 64, 128
TRAIN_SEED, EVAL_SEED = 0, 2  # fresh untouched evaluation seed (distinct from train seed 0 and prior seed 1)
WIDTH = 1.5e-4  # m, smooth skull-criterion width (0.15 mm)
PENALTY = 500.0  # constraint penalty weight on (TARGET - p_smooth)_+^2
SKULL_COL = D.KEYS.index("skull")
STEPS = jnp.asarray(D.time_grid(T_MAX))
T_HI = jnp.cumsum(STEPS)
T_LO = T_HI - STEPS


def _profile_scale(currents, t_on, bq, steps=STEPS):
    """Exact overlap-weighted per-step power scale (I(t) / I_MAX)**(1 + bq) on the on-portion of each step.

    For each step [t_lo, t_hi], the on-portion is [t_lo, min(t_hi, t_on)] of duration dt_on = max(0, min(t_hi, t_on) - t_lo).
    Its overlap with segment j = [j * t_on / K, (j + 1) * t_on / K] weights (currents[j] / I_MAX)**(1 + bq), so
    sum(dt_on * scale) == t_on * mean((currents / I_MAX)**(1 + bq)) identically and moving-boundary derivatives wrt t_on
    are preserved. Steps with dt_on == 0 (post-switch-off) receive scale == 0.0 (zero spot superheat dTs in design.column).
    """
    t_hi = jnp.cumsum(steps)
    t_lo = t_hi - steps
    t_on_safe = jnp.maximum(t_on, 1e-6)
    on_hi = jnp.minimum(t_hi, t_on_safe)
    dt_on = jnp.maximum(0.0, on_hi - t_lo)
    k = len(currents)
    edges = jnp.linspace(0.0, t_on_safe, k + 1)
    seg_lo, seg_hi = edges[:-1], edges[1:]
    overlap = jnp.maximum(0.0, jnp.minimum(on_hi[:, None], seg_hi[None, :]) - jnp.maximum(t_lo[:, None], seg_lo[None, :]))
    seg_scale = (currents / I_MAX) ** (1.0 + bq)
    denom = jnp.where(dt_on > 0.0, dt_on, 1.0)
    return jnp.where(dt_on > 0.0, jnp.sum(overlap * seg_scale[None, :], axis=1) / denom, 0.0)


def _min_skull(currents, t_on, p, volume, bq, n=S.CELLS):
    R, H = D.button(volume)
    a = D.arc(jnp.full(4, I_MAX), p, R)
    scale = _profile_scale(currents, t_on, bq)
    hist = D.column(R, H, a["landed"], a["q_peak"], 4, D.spread_fit()["s1"] * p["width"], t_on, p, t_end=T_MAX, n=n, nu=p["nu"], scale=scale)
    return jnp.min(hist[:, SKULL_COL])


def energy_kj(currents, t_on, law, volume=S.VOLUME):
    """Nominal electrical energy (kJ) at the electrodes for ``currents`` over [0, t_on]."""
    R, _ = D.button(volume)
    nom = {k: jnp.asarray(v) for k, v in dict(D.NOMINAL, qa=1.0, **S.LAWS[law]).items()}
    bq = float(S.LAWS[law].get("bq", D.arc_fit()["bq"]))
    p_ref = jnp.sum(D.arc(jnp.full(4, I_MAX), nom, R)["Q"]) / nom["eta"]
    return p_ref * t_on * jnp.mean((currents / I_MAX) ** (1.0 + bq)) / 1e3


def evaluate(currents, t_on, members, law, volume=S.VOLUME):
    """Hard melted-through share, nominal energy (kJ), and finiteness flag on ``members``.

    Rejects nonfinite skulls BEFORE thresholding: if any skull is NaN or Inf, returns (nan, energy, False).
    """
    bq = float(S.LAWS[law].get("bq", D.arc_fit()["bq"]))
    skulls = np.asarray(jax.vmap(_min_skull, in_axes=(None, None, 0, None, None))(jnp.asarray(currents), jnp.asarray(t_on), members, volume, bq), dtype=float)
    energy = float(energy_kj(jnp.asarray(currents), jnp.asarray(t_on), law, volume))
    if not np.all(np.isfinite(skulls)):
        return float("nan"), energy, False
    share = float(np.mean(skulls <= D.FULL))
    finite = bool(np.isfinite(share) and np.isfinite(energy))
    return share, energy, finite


def fixed_current_ladder(members, law, current=I_MAX, volume=S.VOLUME, target=TARGET, t_lo=T_MIN, t_hi=T_MAX, steps=16):
    """Bisection ladder over t_on at fixed ``current`` using training hard feasibility ONLY."""
    cur = np.array([float(current)], dtype=float)
    nfev = 0
    s_hi, e_hi, f_hi = evaluate(cur, t_hi, members, law, volume)
    nfev += 1
    if not (f_hi and s_hi >= target):
        return {
            "currents": cur,
            "t_on": float(t_hi),
            "nfev": nfev,
            "success": False,
            "status": 1,
            "message": "fixed-current ladder infeasible at upper t_on bound",
            "train_share": s_hi,
            "train_energy": e_hi,
            "train_finite": f_hi,
            "selection_valid": False,
        }
    s_lo, e_lo, f_lo = evaluate(cur, t_lo, members, law, volume)
    nfev += 1
    if f_lo and s_lo >= target:
        return {
            "currents": cur,
            "t_on": float(t_lo),
            "nfev": nfev,
            "success": True,
            "status": 0,
            "message": "fixed-current ladder feasible at lower t_on bound",
            "train_share": s_lo,
            "train_energy": e_lo,
            "train_finite": f_lo,
            "selection_valid": bool(f_lo and np.isfinite(s_lo) and s_lo >= target and np.isfinite(e_lo) and e_lo > 0.0),
        }
    lo, hi = float(t_lo), float(t_hi)
    best_share, best_energy, best_finite = s_hi, e_hi, f_hi
    for _ in range(steps):
        mid = 0.5 * (lo + hi)
        s_mid, e_mid, f_mid = evaluate(cur, mid, members, law, volume)
        nfev += 1
        if f_mid and s_mid >= target:
            hi = mid
            best_share, best_energy, best_finite = s_mid, e_mid, f_mid
        else:
            lo = mid
    return {
        "currents": cur,
        "t_on": float(hi),
        "nfev": nfev,
        "success": True,
        "status": 0,
        "message": "fixed-current ladder converged",
        "train_share": float(best_share),
        "train_energy": float(best_energy),
        "train_finite": bool(best_finite),
        "selection_valid": bool(best_finite and np.isfinite(best_share) and best_share >= target and np.isfinite(best_energy) and best_energy > 0.0),
    }


def optimise(members, law, k=SEGMENTS, volume=S.VOLUME, target=TARGET, use_grad=True, maxiter=50, init_currents=None, init_t_on=None):
    """Minimise electrical energy over ``k`` current segments in [I_MIN, I_MAX] and arc time t_on."""
    bq = float(S.LAWS[law].get("bq", D.arc_fit()["bq"]))
    v_skull = jax.vmap(_min_skull, in_axes=(None, None, 0, None, None))
    decode = lambda u: (I_MIN + u[:-1] * (I_MAX - I_MIN), T_MIN + u[-1] * (T_MAX - T_MIN))

    def obj(u):
        currents, t_on = decode(u)
        skulls = v_skull(currents, t_on, members, volume, bq)
        p_smooth = jnp.mean(jax.nn.sigmoid((D.FULL - skulls) / WIDTH))
        return energy_kj(currents, t_on, law, volume) / 100.0 + PENALTY * jnp.maximum(0.0, target - p_smooth) ** 2

    vg, val_only = jax.jit(jax.value_and_grad(obj)), jax.jit(obj)
    i0 = np.full(k, 95.0) if init_currents is None else np.asarray(init_currents, float)
    t0 = 12.0 if init_t_on is None else float(init_t_on)
    u0 = np.clip(np.r_[(i0 - I_MIN) / (I_MAX - I_MIN), (t0 - T_MIN) / (T_MAX - T_MIN)], 0.0, 1.0)
    bounds = [(0.0, 1.0)] * (k + 1)
    if use_grad:
        res = minimize(lambda u: tuple(np.asarray(v, float) for v in vg(jnp.asarray(u))), u0, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": maxiter})
    else:
        res = minimize(lambda u: float(val_only(jnp.asarray(u))), u0, method="L-BFGS-B", bounds=bounds, options={"maxiter": maxiter})
    currents, t_on = decode(res.x)
    return {
        "currents": np.asarray(currents, float),
        "t_on": float(t_on),
        "nfev": int(res.nfev),
        "success": bool(res.success),
        "status": int(res.status),
        "message": str(res.message),
        "fun": float(res.fun),
    }


def select_on_training(candidates, train_members, law, volume=S.VOLUME, target=TARGET):
    """Select the lowest-energy converged candidate meeting hard ``target`` on ``train_members`` ONLY."""
    scored = []
    for cand in candidates:
        tr_share, tr_energy, tr_finite = evaluate(cand["currents"], cand["t_on"], train_members, law, volume)
        enriched = {
            **cand,
            "train_share": float(tr_share),
            "train_energy": float(tr_energy),
            "train_finite": bool(tr_finite),
        }
        scored.append(enriched)
    feasible = [
        c for c in scored
        if c.get("success", False)
        and c["train_finite"]
        and np.isfinite(c["train_share"])
        and c["train_share"] >= target
        and np.isfinite(c["train_energy"])
        and c["train_energy"] > 0.0
    ]
    if feasible:
        winner = {**min(feasible, key=lambda c: c["train_energy"]), "selection_valid": True}
    else:
        winner = {**scored[0], "selection_valid": False}
    return winner, scored


def compare_results(const_res, var_res, pc, ec, pv, ev, target=TARGET, fc=True, fv=True, ref_label="opt-const (1)"):
    """Gate comparison on training-selection validity, convergence, finiteness, and eval hard shares >= ``target``.

    Reports only signed energy difference (ev - ec) relative to ``ref_label`` and never claims equivalence from a small gap.
    """
    reasons = []
    if not const_res.get("success", False):
        reasons.append(f"{ref_label} solver did not converge (status={const_res.get('status')})")
    if not var_res.get("success", False):
        reasons.append(f"varying solver did not converge (status={var_res.get('status')})")
    if const_res.get("selection_valid") is False:
        reasons.append(f"{ref_label} failed training selection (train_share={const_res.get('train_share')}, finite={const_res.get('train_finite')})")
    elif "train_share" in const_res:
        tr_c, tr_fc = const_res.get("train_share"), const_res.get("train_finite", True)
        if not (bool(tr_fc) and np.isfinite(tr_c) and tr_c >= target):
            reasons.append(f"{ref_label} failed training feasibility (train_share={tr_c}, finite={tr_fc})")
    if var_res.get("selection_valid") is False:
        reasons.append(f"varying candidate failed training selection (train_share={var_res.get('train_share')}, finite={var_res.get('train_finite')})")
    elif "train_share" in var_res:
        tr_v, tr_fv = var_res.get("train_share"), var_res.get("train_finite", True)
        if not (bool(tr_fv) and np.isfinite(tr_v) and tr_v >= target):
            reasons.append(f"varying candidate failed training feasibility (train_share={tr_v}, finite={tr_fv})")
    finite = (
        bool(fc)
        and bool(fv)
        and np.all(np.isfinite(const_res["currents"]))
        and np.isfinite(const_res["t_on"])
        and np.all(np.isfinite(var_res["currents"]))
        and np.isfinite(var_res["t_on"])
        and np.isfinite(pc)
        and np.isfinite(ec)
        and np.isfinite(pv)
        and np.isfinite(ev)
        and ec > 0.0
        and ev > 0.0
    )
    if not finite:
        reasons.append("non-finite or non-positive result")
    if np.isfinite(pc) and pc < target:
        reasons.append(f"{ref_label} eval hard share {100 * pc:.1f}% < target {100 * target:.1f}%")
    if np.isfinite(pv) and pv < target:
        reasons.append(f"varying eval hard share {100 * pv:.1f}% < target {100 * target:.1f}%")
    if reasons:
        return {
            "valid": False,
            "delta_kj": float("nan"),
            "delta_pct": float("nan"),
            "verdict": f"INVALID comparison vs {ref_label}: " + "; ".join(reasons),
        }
    delta_kj = float(ev - ec)
    delta_pct = float(100.0 * delta_kj / ec)
    if delta_kj >= 0.0:
        verdict = f"vs {ref_label}: search found no improvement (signed energy diff: {delta_kj:+.3f} kJ, {delta_pct:+.2f}%)"
    else:
        verdict = f"vs {ref_label}: search found lower energy (signed energy diff: {delta_kj:+.3f} kJ, {delta_pct:+.2f}%)"
    return {
        "valid": True,
        "delta_kj": delta_kj,
        "delta_pct": delta_pct,
        "verdict": verdict,
    }


def main(volume=S.VOLUME):
    S.provenance()
    train, eval_set = S.sample(TRAIN_N, seed=TRAIN_SEED), S.sample(EVAL_N, seed=EVAL_SEED)
    print(
        f"{volume * 1e6:g} cm3, I(t) in [{I_MIN:g}, {I_MAX:g}] A (fitted range of design.FIT_RUNS; no extrapolation), "
        f"{SEGMENTS} segments, target {100 * TARGET:.0f}% melted; train={TRAIN_N} (seed={TRAIN_SEED}), eval={EVAL_N} (seed={EVAL_SEED})"
    )
    print("| heat fit | mode | t_on (s) | attained I range (A) | train melted | eval melted | energy (kJ) | signed diff vs opt-const (1) | solver | model evals |")
    print("|---" * 10 + "|")
    for law in S.LAWS:
        tr, ev_set = S.with_law(train, law), S.with_law(eval_set, law)

        # Arm 1: Fixed 115 A duration ladder (selected on training hard feasibility ONLY)
        ladder_res = fixed_current_ladder(tr, law, current=I_MAX, volume=volume, target=TARGET)

        # Arm 2: 2-DOF constant (I, t_on) (selected on training hard feasibility ONLY)
        const_raw = optimise(tr, law, k=1, volume=volume)
        const_res, _ = select_on_training([const_raw], tr, law, volume=volume, target=TARGET)

        # Arm 3: 10-segment varying I(t) — replicated constant is warm-start ONLY, NEVER in the varying candidate pool
        rep_currents = np.full(SEGMENTS, const_res["currents"][0])
        var_warm = {**optimise(tr, law, k=SEGMENTS, volume=volume, init_currents=rep_currents, init_t_on=const_res["t_on"]), "start": "warm_start"}
        var_fresh = {**optimise(tr, law, k=SEGMENTS, volume=volume), "start": "fresh_start"}
        var_res, var_scored = select_on_training([var_warm, var_fresh], tr, law, volume=volume, target=TARGET)
        total_var_nfev = var_warm["nfev"] + var_fresh["nfev"]

        # Freeze selected candidates and evaluate ONCE on the fresh untouched evaluation seed
        pl, el, fl = evaluate(ladder_res["currents"], ladder_res["t_on"], ev_set, law, volume)
        pc, ec, fc = evaluate(const_res["currents"], const_res["t_on"], ev_set, law, volume)
        pv, ev, fv = evaluate(var_res["currents"], var_res["t_on"], ev_set, law, volume)

        cmp = compare_results(const_res, var_res, pc, ec, pv, ev, target=TARGET, fc=fc, fv=fv, ref_label="opt-const (1)")
        diff_str = f"{cmp['delta_pct']:+.2f}%" if cmp["valid"] else "INVALID"
        cmp_ladder = compare_results(const_res, ladder_res, pc, ec, pl, el, target=TARGET, fc=fc, fv=fl, ref_label="opt-const (1)")
        ladder_diff_str = f"{cmp_ladder['delta_pct']:+.2f}%" if cmp_ladder["valid"] else "INVALID"
        cmp_vs_ladder = compare_results(ladder_res, var_res, pl, el, pv, ev, target=TARGET, fc=fl, fv=fv, ref_label="115A ladder")

        il, ic, iv = ladder_res["currents"], const_res["currents"], var_res["currents"]
        l_stat = "ok" if (ladder_res["success"] and ladder_res.get("selection_valid", False)) else ("INFEAS" if ladder_res["success"] else "FAIL")
        c_stat = "ok" if (const_res["success"] and const_res.get("selection_valid", False)) else ("INFEAS" if const_res["success"] else "FAIL")
        v_stat = "ok" if (var_res["success"] and var_res.get("selection_valid", False)) else ("INFEAS" if var_res["success"] else "FAIL")
        print(f"| {law} | 115A ladder | {ladder_res['t_on']:.2f} | {il[0]:.1f}-{il[0]:.1f} | {100 * ladder_res['train_share']:.1f}% | {100 * pl:.1f}% | {el:.2f} | {ladder_diff_str} | {l_stat} | {ladder_res['nfev']} |")
        print(f"| {law} | opt-const (1) | {const_res['t_on']:.2f} | {ic[0]:.1f}-{ic[0]:.1f} | {100 * const_res['train_share']:.1f}% | {100 * pc:.1f}% | {ec:.2f} | - | {c_stat} | {const_res['nfev']} |")
        print(f"| {law} | I(t) ({SEGMENTS}) | {var_res['t_on']:.2f} | {iv.min():.1f}-{iv.max():.1f} | {100 * var_res['train_share']:.1f}% | {100 * pv:.1f}% | {ev:.2f} | {diff_str} | {v_stat} | {total_var_nfev} |")
        starts_summary = ", ".join(
            f"{s['start']}={'ok' if s['success'] else 'FAIL'}(status={s['status']}, train={100 * s['train_share']:.1f}%, E={s['train_energy']:.2f}kJ)"
            for s in var_scored
        )
        sel_label = var_res["start"] if var_res.get("selection_valid", False) else "NONE"
        print(f"  {law} fit: {cmp['verdict']}; {cmp_vs_ladder['verdict']}; selected={sel_label}; starts=[{starts_summary}]; attained I range = [{iv.min():.1f}, {iv.max():.1f}] A; I(t) = {[round(float(x), 1) for x in iv]}")
    print("The arms stop on different criteria, so these differences do not show whether a varying current can save energy (see the top of this file).")


if __name__ == "__main__":
    main()
