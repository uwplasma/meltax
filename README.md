# meltax

[![tests](https://github.com/uwplasma/meltax/actions/workflows/tests.yml/badge.svg)](https://github.com/uwplasma/meltax/actions/workflows/tests.yml)
[![docs](https://github.com/uwplasma/meltax/actions/workflows/docs.yml/badge.svg)](https://github.com/uwplasma/meltax/actions/workflows/docs.yml)
[![codecov](https://codecov.io/gh/uwplasma/meltax/branch/main/graph/badge.svg)](https://codecov.io/gh/uwplasma/meltax)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![license](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**Differentiable simulation of electric arcs and the metal they melt, in JAX.**

meltax solves argon arcs in three dimensions and the melt pool under them, on a CPU or a GPU, from a TOML
case file. It is meant for welding arcs, weld pools and arc-melting furnaces.

- **Arcs:** one or several tilted tungsten cathodes, steady or time-accurate, with a prescribed or a
  thermionically emitting cathode.
- **Melt pool:** melting and freezing, Marangoni, Lorentz and buoyancy flow, evaporation, alloy composition
  and a deforming free surface.
- **Coupling:** the arc heats and stirs the pool, one way or both ways.
- **Gradients:** reverse and forward mode through the arc, the pool and their coupling, for optimisation, inverse design
  and uncertainty quantification.
- **Checked against published cases:** a free-burning arc, a spot weld and a melting benchmark, with the
  differences reported below.

![Temperature and flow of the 200 A free-burning arc](docs/_static/free_arc.webp)

*A 200 A free-burning argon arc: temperature with the 10 and 15 kK isotherms (left) and the cathode jet (right).*

## Install

```bash
git clone https://github.com/uwplasma/meltax && cd meltax
pip install -e .
```

Python 3.10 or later. This installs JAX for the CPU; for a GPU, install JAX for your accelerator first.
[SOLVAX](https://github.com/uwplasma/SOLVAX) supplies the linear solvers and is installed with it.

## Quick start

```bash
meltax examples/spot_weld.toml
```

- A case is one TOML file. The run writes `results/<case>/`: `summary.json` (scalars and history),
  `fields.npz` (fields) and, for arcs, `maps.npz` (heat flux, current and pressure on the anode).
- It also draws figures and a movie there: temperature, melt front and flow, and how they change in time.
  `meltax results/<case>` draws them again and `--no-plots` turns them off. Steady arc runs have figures only.
- Any input can be overridden on the command line:

```bash
meltax examples/free_arc.toml "arc.currents=[300.0]" --out hsu300
meltax examples/alloybot/pool_4x115.toml pool.n=24 run.t_end=5.0
```

- Every input key is listed in the input reference of the documentation, which is generated from the code when the
  docs are built.

## Gradients

The pool can be differentiated through its time march. This example heats the furnace button for 0.5 s and
returns the derivatives of its mean temperature with respect to multipliers of four inputs, in about half a minute on a laptop:

```python
import jax, jax.numpy as jnp
from meltax import pool as P

R, H = 9.5e-3, 12e-3
pool = P.Pool(R, H, P.electrodes(H), lambda t: jnp.full(4, 115.0), n=12, h_contact=1e4)
s0, dt, steps = pool.init(), 5e-4, 1000
dV = pool.d[0] * pool.d[1] * pool.d[2]

def mean_T(par):
    s, ratio = pool.advance(dict(s0, par=par), dt, steps, ratio=True)
    return (pool.thermo(s["h"])[0] * pool.metal * dV).sum() / (pool.metal * dV).sum(), ratio

par = {"current": 1.0, "arc_efficiency": 1.0, "h_contact": 1.0, "dgamma_dT": 1.0}
(value, ratio), grad = jax.jit(jax.value_and_grad(mean_T, has_aux=True))(par)    # 469 K; d/d(current) = 132 K
print(ratio)    # 0.71: largest dt / recommended step; above 1 or nan, take more steps
```

## Examples

| Case | What it runs |
|---|---|
| `examples/free_arc.toml` | free-burning argon arc, 200 A, 10 mm (Hsu, Etemadi and Pfender, J. Appl. Phys. 1983) |
| `examples/thermionic_arc.toml` | 200 A, 5 mm arc with a thermionic cathode (Lowke, Morrow and Haidar, J. Phys. D 1997) |
| `examples/cathode_pair.toml` | two cathodes 6 mm apart, 100 A each |
| `examples/spot_weld.toml` | stationary spot weld on 304 stainless steel (Zacharia and David 1991) |
| `examples/pool_free_surface.toml` | the spot weld with a deforming top under a 150 Pa arc pressure |
| `examples/coupled_spot.toml` | 150 A TIG spot on 304 steel, arc and pool coupled both ways (configuration of Tanaka et al., Metall. Mater. Trans. A 2002) |
| `examples/tin_melting.toml` | tin melting in a side-heated cavity (Hannoun, Alexiades and Mai, Numer. Heat Transfer B 2003) |
| `examples/alloybot/` | four-electrode arc-melting furnace |

Figures for each case are in the [examples gallery](docs/examples.md).

## Validation

![Computed against published values](docs/_static/validation.webp)

| Case | Quantity | Reference | meltax |
|---|---|---|---|
| 200 A, 10 mm free arc (Hsu et al. 1983, computed) | peak temperature | 21.2 kK | −12 % |
| | peak jet speed | 294 m/s | −1 to −4 % |
| | pressure at the cathode tip | 842 Pa | −2 to −10 % |
| | voltage along the axis | 13.3 V | −12 to −17 % |
| 200 A, 5 mm arc, thermionic cathode (Lowke et al. 1997) | peak jet speed | 440 m/s | 351 to 364 m/s |
| tin melting, Ra 2.5 × 10⁵ (Hannoun et al. 2003) | liquid fraction at 2500 s | about 0.60 | 0.588 to 0.599 |
| 304 steel spot weld, 100 A (Zacharia and David 1991) | pool width | 5.8 mm | 5.6 mm on 48 cells, 6.6 mm on 64; not settled |
| | pool depth | 2.4 to 2.6 mm | 0.8 mm; 2.4 to 3.0 mm with their enhanced transport |

- With a thermionic cathode, the jet speed and the pressure under the tip of the 200 A arc are within 10% of
  the reference on three grids. The peak temperature and the voltage are about 12% low.
- That result depends on the radius of the cathode's flat end and on the temperature at which emitted
  electrons enter the gas. The reference fixes neither.
- The [validation page](docs/validation.md) gives the grids, sources and details.

## The AlloyBot furnace

![Four-electrode furnace: temperature and time-mean anode heat flux](docs/_static/furnace.webp)

[`examples/alloybot/`](examples/alloybot/README.md) models a four-electrode cold-hearth furnace of an
autonomous alloy laboratory: four tilted tungsten cathodes over a Ti-6Al-4V button on a water-cooled copper
hearth.

- Arc cases at 115 A per electrode and with stepped stirring currents.
- Melting and mixing of the button.
- A reduced, differentiable model of the button that evaluates in milliseconds, for design studies.

The furnace geometry is estimated from photographs and no measurements of its pool are published, so these
results are predictions.

![Melt-pool section and surface flow](docs/_static/pool.webp)

![Melting of the button over 8 s: top surface and centre section](docs/_static/melting.webp)

## Current limits

- The four-cathode furnace does not yet reach a steady state with the thermionic cathode, so the furnace
  cases use the prescribed cathode.
- In the furnace arc case the four arcs merge over the centre, and that state loses its symmetry after a few
  milliseconds ([validation](docs/validation.md)); the pool cases are heated by four separate spots.
- Two-way arc and pool coupling has not yet been compared with a published coupled case.
- The free surface is for small slopes, has no contact angle, and the heat and current maps do not follow it.
- Metal vapour in the arc is not modelled.

## Documentation

[`docs/`](docs/index.md) covers [getting started](docs/getting_started.md), the inputs, the
[examples](docs/examples.md), the physics and its assumptions, and [validation](docs/validation.md). To build
it:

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

New physics comes with a test against an analytic or published result that runs in seconds. See
[development](docs/development.md) for how to add a case.

## Citing

Cite meltax as UW Plasma group, University of Wisconsin-Madison, *meltax: arc and melt-pool simulation in JAX*,
<https://github.com/uwplasma/meltax>. Also cite the papers behind the cases and properties you use; each case
file names its source.

## Licence

MIT, see [LICENSE](LICENSE).

One data file has its own licence: `src/meltax/data/argon_lte_1atm_ppfm.npz` is adapted from "Argon, krypton and
xenon thermophysical properties at different temperatures and pressures" by A. Vagnoni, A. B. Murphy and E. Ghedini
(Entropy 28, 830, 2026; computed with PPFM, Zenodo record 17191785), under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes: the four parts of the thermal conductivity are
summed, and the net emission coefficient of Menart and Malik is added.
