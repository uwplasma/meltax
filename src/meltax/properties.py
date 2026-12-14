"""LTE gas properties on a uniform temperature grid (see data/make_argon_table.py for the sources)."""
from pathlib import Path
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

KEYS = ("rho", "cp", "h", "mu", "k", "sigma", "nec", "kint")  # SI; nec in W m^-3 sr^-1; kint is the integral of k over T
LOG = ("sigma", "nec")  # interpolated in the logarithm


class Gas(NamedTuple):
    t0: float
    dt: float
    table: jnp.ndarray  # (n_T, len(KEYS))
    pressure: float

    def __call__(self, temperature):
        """Properties at `temperature` [K] as a dict of arrays shaped like it (clamped to the table range)."""
        s = jnp.clip((temperature - self.t0) / self.dt, 0.0, self.table.shape[0] - 1.000001)
        i = jnp.floor(s).astype(jnp.int32)
        v = self.table[i] + (s - i)[..., None] * (self.table[i + 1] - self.table[i])
        out = {k: jnp.exp(v[..., j]) if k in LOG else v[..., j] for j, k in enumerate(KEYS)}
        k0, k1 = self.table[i, KEYS.index("k")], self.table[i + 1, KEYS.index("k")]
        out["kint"] = self.table[i, -1] + self.dt * (s - i) * (k0 + 0.5 * (s - i) * (k1 - k0))  # exact for the linear k, so its derivative is k at the nodes too
        return out


def load(name="argon_lte_1atm"):
    """Read `meltax/data/<name>.npz` (or a path) into a :class:`Gas`."""
    path = Path(name) if str(name).endswith(".npz") else Path(__file__).parent / "data" / f"{name}.npz"
    d = np.load(path)
    d = dict(d, kint=np.concatenate([[0.0], np.cumsum(0.5 * (d["k"][1:] + d["k"][:-1]) * np.diff(d["T"]))]))
    cols = [np.log(np.maximum(d[k], 1e-300)) if k in LOG else d[k] for k in KEYS]
    return Gas(float(d["T"][0]), float(d["T"][1] - d["T"][0]), jnp.asarray(np.stack(cols, -1)), float(d["pressure"]))
