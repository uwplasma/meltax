"""3-D pool check of a design setting: python examples/alloybot/design_confirm.py TAG CURRENT_A T_ON_S VOLUME_CM3 H_CONTACT [N].

Equal currents on the four electrodes, Gaussian spots of radius 2.5 mm (pool default) carrying the reduced model's anode
heat per ampere scaled so the landed power equals that of the fitted arc-map spread; nominal geometry and emissivity
of alloybot.metal. Runs the 3-D Pool to T_ON and the reduced model on the same inputs; writes results/design/confirm_TAG.json.
``python examples/alloybot/design_study.py confirm`` tabulates every confirm_*.json against the reduced model of the current code.
"""
import json
import sys
import time
from pathlib import Path

import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from alloybot import design as D  # noqa: E402

SQ = 2.5e-3


def full(t, skull):
    """First time the solid skull (m) is D.FULL thin or thinner, the melt-through test of the reduced model; None if never."""
    t, thin = np.asarray(t), np.asarray(skull) <= D.FULL
    return float(t[np.argmax(thin)]) if thin.any() else None


def setup(I, t_on, vol, h):
    """Geometry, parameters, W per ampere of the Gaussian spots, and the reduced-model history for one setting."""
    R, H = (float(x) for x in D.button(vol))
    p = dict({k: jnp.asarray(v) for k, v in D.NOMINAL.items()}, h=jnp.asarray(h), h_liquid=jnp.asarray(h))  # one h, as in the 3-D runs
    a = D.arc((I,) * 4, p, R)
    cap = float(D.captured(R, float(a["foot"]), SQ))
    volts = float(a["landed"]) / (4 * I * cap)  # W per ampere on a Gaussian spot that lands the same power
    red = dict(zip(D.KEYS, np.asarray(D.column(R, H, 4 * I * volts * cap, jnp.asarray([I * volts / (2 * np.pi * SQ**2)]), 4, SQ, 1e9, p, t_end=t_on, nu=p["nu"])).T))
    return R, H, volts, 4 * I * volts * cap, red


if __name__ == "__main__":
    from meltax import pool as P

    tag, I, t_on, vol, h = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]) * 1e-6, float(sys.argv[5])
    n = int(sys.argv[6]) if len(sys.argv) > 6 else 24
    R, H, volts, landed, red = setup(I, t_on, vol, h)
    t0 = time.time()
    pool = P.Pool(R, H, P.electrodes(H), lambda t: jnp.full(4, I), n=n, top=4.0, h_contact=h, arc_efficiency=1.0, arc_voltage=volts, sigma_q=SQ)
    log = []
    pool.run(pool.init(300.0), t_on, log=log)
    mh = np.array([(m["t"], m["melt_fraction"], m["T_surf_max"], m["T_surf_mean"], m["P_hearth"], m["skull_mean"]) for m in log])
    res = dict(tag=tag, current=I, t_on=t_on, volume_cm3=vol * 1e6, h_contact=h, n=n, R=R, H=H, landed=landed, wall_s=time.time() - t0, retries=getattr(pool, "retries", 0),
               pool=dict(t=mh[:, 0].tolist(), melt=mh[:, 1].tolist(), T_surf_max=mh[:, 2].tolist(), T_surf_mean=mh[:, 3].tolist(), P_hearth=mh[:, 4].tolist(),
                         skull_mm=(1e3 * mh[:, 5]).tolist(), t_full=full(mh[:, 0], mh[:, 5])),
               reduced=dict(t_full=full(red["t"], red["skull"]), melt=float(red["melt"][-1])))
    (D.RES / "design" / f"confirm_{tag}.json").write_text(json.dumps(res, indent=1))
    print(tag, "3-D melt %.3f t_full %s | reduced melt %.3f t_full %s | wall %.0f s" % (mh[-1, 1], res["pool"]["t_full"], red["melt"][-1], res["reduced"]["t_full"], res["wall_s"]))
