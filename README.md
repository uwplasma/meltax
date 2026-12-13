# meltax

**Arc and melt-processing simulation in JAX.**

meltax simulates electric arcs and the metal they melt: one or several argon arcs as three-dimensional low-Mach
magnetohydrodynamics in local thermodynamic equilibrium, and the melt pool under them with melting, Marangoni,
Lorentz and buoyancy-driven flow, evaporation and composition. It is written for people who design or control arc
processes (free-burning and multi-electrode arcs, weld pools, arc-melting furnaces for autonomous alloy
laboratories) and want a model they can run on a GPU and differentiate, for optimisation, inverse design and
uncertainty quantification. [SOLVAX](https://github.com/uwplasma/SOLVAX) supplies the linear solvers.

![Temperature and flow of the 200 A free-burning arc](docs/_static/free_arc.webp)

*The 200 A free-burning arc of Hsu, Etemadi and Pfender (1983): temperature with the 10 and 15 kK isotherms (left),
and the cathode jet (right).*

## Install and run

meltax needs Python 3.11 or later.

```bash
git clone https://github.com/uwplasma/meltax && cd meltax
pip install -e .            # JAX on the CPU; for a GPU, install JAX for your accelerator first
meltax run examples/spot_weld.toml
```

A case is a TOML file; `meltax run` solves it and writes `results/<case>/` (`summary.json` with the scalars and
history, `fields.npz` with the fields, and for arcs `maps.npz` with the anode maps). Any input can be overridden:

```bash
meltax run examples/free_arc.toml "arc.currents=[300.0]" --out hsu300
meltax run examples/alloybot/pool_4x115.toml pool.n=24 run.t_end=5.0
```

The pool model can be differentiated through its time march. This takes 0.5 s of heating of the furnace button and
returns the derivatives of its mean temperature with respect to multipliers of four inputs (about 30 s on a laptop):

```python
import jax, jax.numpy as jnp
from meltax import pool as P

R, H = 9.5e-3, 12e-3
pool = P.Pool(R, H, P.electrodes(H), lambda t: jnp.full(4, 115.0), n=12, h_contact=1e4)
s0, dt, steps = pool.init(), 1e-3, 500
dV = pool.d[0] * pool.d[1] * pool.d[2]

def mean_T(par):
    s = jax.lax.fori_loop(0, steps, lambda i, x: P.ssprk3(pool.euler, x, dt), dict(s0, par=par))
    return (pool.thermo(s["h"])[0] * pool.metal * dV).sum() / (pool.metal * dV).sum()

par = {"current": 1.0, "arc_efficiency": 1.0, "h_contact": 1.0, "dgamma_dT": 1.0}
value, grad = jax.jit(jax.value_and_grad(mean_T))(par)    # 469 K; d/d(current) = 131 K
```

## What it does

| capability | status |
|---|---|
| steady 3-D LTE arcs, any number of tilted cathodes, prescribed cathode current | available |
| time-accurate arcs with mean and rms anode maps | available |
| thermionic, conducting tungsten cathode | available (`cathode = "thermionic"`), validated for a single arc; the default and the furnace cases use the prescribed cathode |
| 3-D melt pool: enthalpy-porosity melting, Marangoni, Lorentz, buoyancy, gas shear | available |
| evaporation through an argon film, binary alloy composition, WALE turbulence model | available |
| pool driven by the arc's anode maps (one-way) | available |
| reverse- and forward-mode gradients of the pool | available |
| gradients through the arc solver: tangents, reverse mode, steady adjoint, window gradient | available; checked against finite differences |
| two-way arc-pool coupling, quasi-steady, conservative remap | available; not yet compared with a published coupled case |
| deforming free surface, capillary-gravity, implicit in the pressure projection | available; small slopes only, no contact angle, heat and current maps do not follow the surface |
| metal vapour in the arc | not modelled |

## Validation

![Computed against published values](docs/_static/validation.webp)

| case | quantity | reference | meltax |
|---|---|---|---|
| 200 A, 10 mm free arc (Hsu et al. 1983, computed) | peak temperature | 21.2 kK | −12 % |
| | peak jet speed | 294 m/s | −1 to −4 % |
| | pressure at the cathode tip | 842 Pa | −2 to −10 % |
| | voltage along the axis | 13.3 V | −12 to −17 % |
| 200 A, 5 mm arc, thermionic cathode (Lowke et al. 1997) | peak jet speed | 440 m/s | 351 to 364 m/s |
| tin melting, Ra 2.5 × 10⁵ (Hannoun et al. 2003) | liquid fraction at 2500 s | about 0.60 | 0.588 to 0.599 |
| 304 steel spot weld, 100 A (Zacharia and David 1991) | pool width | 5.8 mm | 5.5 to 5.7 mm |
| | pool depth | 2.4 to 2.6 mm | 0.8 to 1.1 mm; 2.4 to 3.0 mm with their enhanced transport |

With a conducting, thermionically emitting cathode the jet speed and the pressure under the tip of the 200 A arc
agree with Hsu et al. to within 10 % on three grids; the peak temperature and the voltage are about 12 % low. The
result depends on the radius of the cathode's flat end and on the temperature at which emitted electrons enter the
gas, neither of which the reference fixes. The four-cathode furnace case does not yet reach a steady or statistically
steady state with this cathode and still runs with the prescribed one. The [validation page](docs/validation.md) gives the details and sources.

## Examples

| case | what |
|---|---|
| `examples/free_arc.toml` | free-burning argon arc, 200 A, 10 mm (Hsu, Etemadi and Pfender, J. Appl. Phys. 1983) |
| `examples/thermionic_arc.toml` | 200 A, 5 mm arc with a thermionic cathode (Lowke, Morrow and Haidar, J. Phys. D 1997) |
| `examples/cathode_pair.toml` | two cathodes 6 mm apart, 100 A each |
| `examples/spot_weld.toml` | stationary spot weld on 304 stainless steel (Zacharia and David 1991) |
| `examples/pool_free_surface.toml` | the spot weld with a deforming top under a 150 Pa arc pressure |
| `examples/coupled_spot.toml` | 150 A TIG spot on 304 steel, arc and pool coupled both ways (configuration of Tanaka et al., Metall. Mater. Trans. A 2002) |
| `examples/tin_melting.toml` | tin melting in a side-heated cavity (Hannoun, Alexiades and Mai, Numer. Heat Transfer B 2003) |
| `examples/alloybot/` | four-electrode arc-melting furnace |

## The AlloyBot furnace

![Four-electrode furnace: temperature and time-mean anode heat flux](docs/_static/furnace.webp)

[`examples/alloybot/`](examples/alloybot/README.md) models the four-electrode cold-hearth furnace of an autonomous
alloy laboratory (Selvaraj et al., Research Square 2026): four tilted tungsten cathodes over a Ti-6Al-4V button on a
water-cooled copper hearth. It holds the arc cases (115 A per electrode, and the published stepped-stirring
currents), the melting and mixing of the button, a reduced model of the button for design studies that evaluates in
milliseconds and is differentiable, and a web page that serves it. The furnace geometry is estimated from
photographs and no measurements of its pool are published, so its results are predictions.

![Melt-pool section and surface flow](docs/_static/pool.webp)

Short movies of the button [melting](docs/_static/melting.mp4) and of its [surface flow](docs/_static/surface_flow.mp4)
are in the [examples gallery](docs/examples.md).

## Documentation

The documentation in [`docs/`](docs/index.md) covers getting started, the TOML input reference (generated from the
code), the examples with figures and movies, the arc, pool and coupling physics with their assumptions, the validation record
and development. Build it with

```bash
pip install -e ".[docs]"
sphinx-build -b html docs docs/_build
```

## Contributing

```bash
pip install -e ".[dev]"
pytest -m "not slow"     # a few minutes on a CPU
ruff check src tests examples
```

New physics comes with a test against an analytic or published result that runs in seconds; see
[development](docs/development.md) for how to add a case.

## Citing

If you use meltax, cite it with the metadata in [CITATION.cff](CITATION.cff), and cite the papers behind the cases and
properties you use; each case file names its source.

## Licence

MIT, see [LICENSE](LICENSE).
