"""Which current and arc time melt a button with the least energy? python examples/alloybot/schedule.py [--volume CM3]

Four equal electrodes. For each current the table (16-cell estimates) and the figure give the arc time by which 50 and 90 %
of the cases are melted through (a skull of 1 mm or less, design.FULL, a contact scale, not "no skull") and the fitted
nominal electrical power (qa = 1, eta = 0.77) times that population time quantile (not quantiles of member energies). The cases are draws from the priors of design.PRIOR: the hearth contact and the other inputs are unknown, and the
furnace paper states no size, current and time of a melt to condition on. A case not melted after T_ARC_MAX counts as longer
than that, so there is a time only when that share of all cases melts.

The anode heat against current is the least known step. There are two fits of it (LAWS) and neither is established, so both
are shown: the newer one passes through two runs and so is not checked by any, the older one has a 9 % misfit over five runs
of an earlier solver, and heat per ampere falls with current in one and rises in the other. The runs behind them go to 115 A.
Energy at the electrodes is the anode heat divided by eta, the anode share of the arc's electrical power, 0.77 [assumed,
0.62 to 0.92: multiply the energies by 1.24 to 0.84].

Predicted by the reduced model (design.py), with no measured pool data. It runs cooler than the 3-D model at the hottest
spot and is no match for its temperatures. Dissolving refractory pieces, wetting and flips are not in it.
"""
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import qmc

sys.path.insert(0, str(Path(__file__).parent.parent))
from alloybot import design as D  # noqa: E402

VOLUME = 3.4e-6  # m3, the button shown in the paper
CURRENTS = (80.0, 95.0, 115.0, 135.0, 155.0)  # A per electrode; above 115 both heat fits are extrapolated
PROBS = (0.5, 0.9)
MEMBERS = 256
T_ARC_MAX = 120.0  # s, the paper's 2 min cycle, taken as the longest arc [assumed]
I_MAX = 115.0  # A per electrode, the highest the paper shows; not a supply rating
CELLS = 32  # column cells, 0.33 mm high for 3.4 cm3; melt-through times need 0.35 mm or less at the base
# Not determined: fewer than this share of the sample melts within the simulated time beyond the rank that sets a quantile, unless
# all melt. With 256 draws a share of 90 % is itself known to 1.9 percentage points only (one standard deviation).
MARGIN = 0.03
CUT = D.CUT  # parts of each time step of design.time_grid
OUT = D.RES / "design"
LAWS = {  # what each changes in design.arc: V of anode heat per ampere at 115 A, its exponent in current, narrow-spot share
    "newer": {},  # design.arc_fit and spread_fit: 11.41, -0.23, 0.18
    "older": dict(q115=12.75, bq=0.257, w_spot=0.351),  # fit to runs of the earlier solver, as rounded in its record
}


def with_law(p, law):
    """Parameters ``p`` (one set or a batch of them) with the heat law ``law``."""
    return dict(p, **{k: jnp.full_like(p["qa"], v) for k, v in LAWS[law].items()})


def sample(n=MEMBERS, seed=0):
    """Members drawn from the priors of design.PRIOR (scrambled Sobol points)."""
    return D.from_unit(jnp.asarray(qmc.Sobol(len(D.NAMES), seed=seed).random(n)))


def history(current, p, volume, t_on, t_end, n=CELLS):
    """Columns of design.KEYS against time for four electrodes at ``current`` A, arc on until ``t_on``."""
    R, H = D.button(volume)
    a = D.arc(jnp.full(4, current), p, R)
    hist = D.column(R, H, a["landed"], a["q_peak"], 4, D.spread_fit()["s1"] * p["width"], t_on, p, t_end=t_end, n=n, nu=p["nu"], cut=CUT)
    return dict(zip(D.KEYS, hist.T)), jnp.sum(a["Q"]) / p["eta"]


def time_to_skull(current, p, volume, n=CELLS):
    """Time until the skull is 1 mm or less, inf if that takes longer than T_ARC_MAX."""
    h, _ = history(current, p, volume, T_ARC_MAX, T_ARC_MAX, n)
    return D.first_crossing(h["t"], -h["skull_face"], -D.FULL)


_times = jax.jit(jax.vmap(time_to_skull, in_axes=(None, 0, None)))


def arc_times(members, volume, current=I_MAX):
    """``time_to_skull`` of every member."""
    return np.asarray(_times(current, members, volume))


def provenance():
    import subprocess

    import meltax

    git = subprocess.run(["git", "-C", str(Path(__file__).parent), "describe", "--always", "--dirty"], capture_output=True, text=True).stdout.strip()
    print(f"meltax {meltax.__file__} git {git} jax {jax.__version__} on {jax.default_backend()}; args {sys.argv[1:]}")


def quantile(times, q):
    """Time by which the share q of all cases is melted; inf (not melted) counts as longer than any time; nan: not determined,
    also when a case was not solved (nan)."""
    if np.isnan(times).any():
        return float("nan")
    rank, melted = int(np.ceil(q * len(times))), np.isfinite(times).sum()
    return float("nan") if rank <= melted < min(rank + MARGIN * len(times), len(times)) else float(np.sort(times)[rank - 1])


def sweep(volume=VOLUME, currents=CURRENTS, n=MEMBERS):
    """For each heat law, per current: heat into the button (W), power at the electrodes (W) and the arc times (s)."""
    members, R = sample(n), D.button(volume)[0]
    out = {}
    for law in LAWS:
        rows = []
        for current in currents:
            nominal = {k: jnp.asarray(v) for k, v in dict(D.NOMINAL, qa=1.0, **LAWS[law]).items()}  # the fit as it is
            arc = D.arc(jnp.full(4, current), nominal, R)
            rows.append((float(arc["landed"]), float(jnp.sum(arc["Q"]) / nominal["eta"]), arc_times(with_law(members, law), volume, current)))
        out[law] = rows
    return out


def figure(volume, out, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from meltax import plots

    with plt.rc_context(plots.STYLE):
        fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.8), constrained_layout=True)
        for (law, rows), color in zip(out.items(), plots.SERIES):
            for q, style in zip(PROBS, ("-", "--")):
                t = np.array([quantile(times, q) for _, _, times in rows])
                t = np.where(np.isfinite(t), t, np.nan)  # no point: fewer than that share melt, or not determined
                if np.isnan(t).all():
                    continue
                label = f"{law} fit, {100 * q:.0f} % of cases"
                energy = t * np.array([w for _, w, _ in rows]) / 1e3
                lone = np.flatnonzero(np.isfinite(t))
                marker, size = ("*", 12) if len(lone) == 1 else ("o", 4)
                for ax, y in zip(axs, (t, energy)):
                    ax.plot(CURRENTS, y, style, marker=marker, ms=size, color=color, label=label)
                    if len(lone) == 1:
                        i = lone[0]
                        ax.annotate(f"{law} fit, {100 * q:.0f} %: only at {CURRENTS[i]:g} A", (CURRENTS[i], y[i]), xytext=(-8, 0),
                                    textcoords="offset points", ha="right", va="center", color=color, fontsize=9)
        for ax, title in zip(axs, ("arc time to melt through (s)", "energy at the electrodes (kJ)")):
            ax.axvspan(I_MAX, CURRENTS[-1] + 5, color=plots.INK, alpha=0.06, lw=0)
            ax.set(title=title, xlabel="current per electrode (A)", xlim=(CURRENTS[0] - 5, CURRENTS[-1] + 5), ylim=(0, None))
            ax.margins(y=0.12)
            ax.grid(True)
        axs[0].legend(fontsize=9)
        axs[1].text(I_MAX + 2, 0.04, "beyond the fitted currents", transform=axs[1].get_xaxis_transform(), color=plots.SOFT, fontsize=9)
        fig.suptitle(f"{volume * 1e6:g} cm³ button, four electrodes, reduced model", fontsize=12)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=100)
        plt.close(fig)
    print("figure", path)


def main(volume=VOLUME):
    provenance()
    print(
        f"{volume * 1e6:g} cm3, four equal arcs until the skull is 1 mm or less, {MEMBERS} draws of the priors "
        f"({CELLS}-cell estimates; energies = fitted nominal power at qa=1, eta={D.NOMINAL['eta']:g} times population time quantile)"
    )
    out = sweep(volume)
    print("| heat fit | A per electrode | heat into the button (kW) | melted in 120 s | arc time, 50 / 90 % (s) | nominal energy, 50 / 90 % (kJ) |")
    print("|---" * 6 + "|")
    best = {}
    for law, rows in out.items():
        for current, (heat, power, times) in zip(CURRENTS, rows):
            t = [quantile(times, q) for q in PROBS]
            time_text = " / ".join(f"{x:.0f}" if np.isfinite(x) else "not determined" if np.isnan(x) else f"over {T_ARC_MAX:g}" for x in t)
            energy = " / ".join(f"{power * x / 1e3:.0f}" if np.isfinite(x) else "-" for x in t)
            print(f"| {law} | {current:g} | {heat / 1e3:.1f} | {np.isfinite(times).sum()} of {len(times)} | {time_text} | {energy} |")
            if np.isfinite(t[1]) and (law not in best or power * t[1] < best[law][0]):
                best[law] = (power * t[1], current, t[1])
    for law in LAWS:
        if law not in best:
            print(f"{law} fit: at no current tried is the arc time for 90 % of the cases determined")
            continue
        energy, current, t = best[law]
        edge = " (lowest among the currents tested, at the upper endpoint; beyond the 115 A fit range)" if current == CURRENTS[-1] else ""
        only = " [only current tested reaching 90 %]" if sum(np.isfinite(quantile(r[2], PROBS[1])) for r in out[law]) == 1 else ""
        print(f"{law} fit, least nominal energy to melt 90 % of the cases: {current:g} A{edge}{only}; {t:.0f} s, {energy / 1e3:.0f} kJ")
    figure(volume, out, OUT / "schedule.png")


if __name__ == "__main__":
    argv = sys.argv[1:]
    main(float(argv[argv.index("--volume") + 1]) * 1e-6 if "--volume" in argv else VOLUME)
