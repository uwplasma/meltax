"""The electrical energy to melt a button as a function of the current I(t), its gradient, and a search that uses it.

python examples/alloybot/waveform.py

This search found no saving larger than the observed numerical variation. It ends at a constant 115 A, the end of the heat fits,
or within 0.4 A of it, and the nearly flat line in the figure is the expected result. The example shows how to set up
such a search and how to check its gradient.

Four equal electrodes over a 3.4 cm3 button, with the reduced model of design.py. The current has SEGMENTS equal pieces over
the arc time. For each current the arc time is the one at which the smoothed share of melted draws is SHARE, so every energy
printed here is for the same share. A draw counts by its smallest skull over the T_END simulation, cooling included, against
1 mm (design.FULL). A draw can melt through at one arc time and not at a longer one, so there can be several such arc times:
the search between 1 s and T_END finds one of them, not always the earliest. The gradient of the energy takes the change of
that arc time into account (implicit function theorem) and costs one reverse pass once the arc time is known.

For each heat fit (schedule.LAWS; neither is established) the script scans constant currents, checks the gradient at the best
one against central differences, and goes on from there with every segment free. This is one local search on DRAWS draws.

The numerical variation at 115 A is up to 0.5 %, from the grid and from the time steps (docs/examples.md). The model does not resolve
smaller differences, so a result of that size shows neither that a varying current saves energy nor that it cannot, and the
search also ends when an iteration lowers the energy by a share of GAIN or less.
The 3-D case of the same button at 115 A is pool_4x115.toml.
"""
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np
from scipy.optimize import minimize

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CONSTANT = (80.0, 90.0, 100.0, 110.0, 115.0)  # A per electrode, within the range of the runs behind the heat fits
SEGMENTS = 10
FIRST_TIME = 12.0  # s, first guess of the arc time
T_END = 30.0  # s, end of each simulation
DRAWS = 32  # of the priors of design.PRIOR
CELLS = 32  # column cells; the energy at constant 115 A is within 0.5 % of the one with 128, compared with time steps four times longer
SHARE = 0.5  # smoothed share of the draws that melt through
WIDTH = 1.5e-4  # m, smoothing of the 1 mm limit
ITERATIONS = 20
GAIN = 1e-3  # the search also ends when an iteration lowers the energy by this share or less
CHECKED = (0, 3, 6, 9)  # segments with a central difference
STEP = 1e-3  # A, of the central differences; the model has kinks, and larger steps can cross one

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from alloybot import design as D  # noqa: E402
from alloybot import schedule as S  # noqa: E402

from meltax import plots  # noqa: E402

FIGURE = D.RES / "design" / "waveform.png"

R, H = D.button(S.VOLUME)
results = {}
print("| heat fit | current | A per electrode | arc time (s) | energy (kJ) |")
print("|---" * 5 + "|")
for law, changes in S.LAWS.items():
    exponent = 1.0 + changes.get("bq", D.arc_fit()["bq"])  # anode heat against current
    draws = S.with_law(S.sample(DRAWS), law)
    nominal = {k: jnp.asarray(v) for k, v in dict(D.NOMINAL, qa=1.0, **changes).items()}
    full_power = float(jnp.sum(D.arc(jnp.full(4, S.I_MAX), nominal, R)["Q"]) / nominal["eta"]) / 1e3  # kW, 4 x 115 A

    def melted_share(currents, t_on, draws=draws, exponent=exponent):
        def smallest_skull(p):
            a = D.arc(jnp.full(4, S.I_MAX), p, R)
            scale = D.current_scale(currents / S.I_MAX, t_on, exponent, T_END, S.CUT)
            rows = D.column(R, H, a["landed"], a["q_peak"], 4, D.spread_fit()["s1"] * p["width"], t_on, p, t_end=T_END, n=CELLS, nu=p["nu"], scale=scale, cut=S.CUT)
            return jnp.min(rows[:, D.KEYS.index("skull_face")])
        return jnp.mean(jax.nn.sigmoid((D.FULL - jax.vmap(smallest_skull)(draws)) / WIDTH))

    share_and_slopes = jax.jit(jax.value_and_grad(melted_share, argnums=(0, 1)))

    def energy(currents, guess, share_and_slopes=share_and_slopes, exponent=exponent, full_power=full_power):
        """Energy (kJ) at an arc time that melts SHARE, its gradient in the currents, and that arc time (Newton and halving
        from ``guess``). The same currents and guess always give the same result."""
        t_on, low, high = guess, 1.0, T_END
        for i in range(60):
            share, (by_current, by_time) = share_and_slopes(jnp.asarray(currents), t_on)
            if not (np.isfinite(share) and np.all(np.isfinite(by_current)) and np.isfinite(by_time)):
                raise FloatingPointError(f"non-finite share or slope at {t_on} s")
            if abs(share - SHARE) < 1e-9:
                break
            low, high = (t_on, high) if share < SHARE else (low, t_on)
            step = float(t_on - (share - SHARE) / by_time) if by_time else low
            t_on = step if low < step < high and i % 6 < 5 else 0.5 * (low + high)
        else:
            raise RuntimeError(f"found no arc time that melts a share of {SHARE} at {currents} A")
        if abs(by_time) < 1e-6:  # 1/s
            raise RuntimeError(f"the share does not change with the arc time at {t_on} s, so the energy has no gradient there")
        ratio = np.asarray(currents) / S.I_MAX
        power = full_power * np.mean(ratio**exponent)
        by_power = full_power * exponent * ratio ** (exponent - 1) / (S.I_MAX * len(ratio))
        e, g = power * t_on, by_power * t_on - power * np.asarray(by_current) / float(by_time)
        if not (np.isfinite(e) and np.all(np.isfinite(g))):
            raise FloatingPointError(f"non-finite energy or gradient at {currents} A")
        return e, g, t_on

    def show(name, shown, e, t_on, law=law):
        print(f"| {law} | {name} | {shown} | {t_on:.2f} | {e:.2f} |")

    t_on, scan = FIRST_TIME, []
    for amps in CONSTANT:
        e, _, t_on = energy(np.full(SEGMENTS, amps), t_on)
        scan.append((e, amps, t_on))
        show("constant", f"{amps:.0f}", e, t_on)
    e, amps, t_constant = min(scan)
    x = np.full(SEGMENTS, amps)
    gradient = energy(x, t_constant)[1]
    differences = np.array([(energy(x + h, t_constant)[0] - energy(x - h, t_constant)[0]) / (2 * STEP) for h in STEP * np.eye(SEGMENTS)[list(CHECKED)]])

    energies = {}

    def scaled(u, t_constant=t_constant, energy=energy, energies=energies):  # the same guess every time, so that u alone sets the energy
        e, g, _ = energy(CONSTANT[0] + np.ptp(CONSTANT) * u, t_constant)
        energies[u.tobytes()] = e
        return e, g * np.ptp(CONSTANT)

    def progress(u, law=law, energies=energies, constant=e):
        currents = CONSTANT[0] + np.ptp(CONSTANT) * u
        print(f"  {law}: iteration ends at {currents.min():.1f} to {currents.max():.1f} A, {100 * (energies[u.tobytes()] / constant - 1):+.3f} % energy")

    search = minimize(scaled, (x - CONSTANT[0]) / np.ptp(CONSTANT), jac=True, method="L-BFGS-B", bounds=[(0, 1)] * SEGMENTS, callback=progress, options={"maxiter": ITERATIONS, "ftol": GAIN})
    if not search.success:
        raise RuntimeError(f"{law}: the search did not converge ({search.message})")
    varying = CONSTANT[0] + np.ptp(CONSTANT) * search.x
    e, _, t_varying = energy(varying, t_constant)
    show("varying", f"{varying.min():.1f} to {varying.max():.1f}", e, t_varying)
    error = np.max(np.abs(gradient[list(CHECKED)] - differences)) / np.max(np.abs(gradient))
    print(f"  {law}: search converged after {search.nit} iterations, energy {100 * (e / min(scan)[0] - 1):+.4f} % from the constant; gradient against central differences: {error:.1e} of its largest entry")
    results[law] = dict(constant=(x, t_constant), varying=(varying, t_varying), energies=(min(scan)[0], e), gradient=gradient, differences=differences)

with plt.rc_context(plots.STYLE):
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.0, 3.8), constrained_layout=True)
    for (law, r), color in zip(results.items(), plots.SERIES):
        left.stairs(r["varying"][0], np.linspace(0, r["varying"][1], SEGMENTS + 1), baseline=None, color=color, lw=3, label=f"{law} fit, varying")
        left.plot([0, r["constant"][1]], r["constant"][0][:2], ":", color=plots.INK, lw=1.2, zorder=3)
        right.plot(np.arange(1, SEGMENTS + 1), r["gradient"], "-", color=color, label=f"{law} fit, gradient")
        right.plot(np.array(CHECKED) + 1, r["differences"], "o", color=color, mfc="none", label=f"{law} fit, central differences")
    left.plot([], [], ":", color=plots.INK, lw=1.2, label="best constant of each fit")
    left.set(title="current per electrode (A)", xlabel="time (s)", ylim=(CONSTANT[0] - 3, CONSTANT[-1] + 3))
    right.set(title="energy slope at the constant (kJ/A)", xlabel="current segment", xticks=range(1, SEGMENTS + 1))
    for ax in (left, right):
        ax.grid(True)
        ax.legend(fontsize=8)
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, dpi=100)
print("figure", FIGURE)
