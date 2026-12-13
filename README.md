# meltax

[![tests](https://github.com/uwplasma/meltax/actions/workflows/tests.yml/badge.svg)](https://github.com/uwplasma/meltax/actions/workflows/tests.yml)
[![codecov](https://codecov.io/gh/uwplasma/meltax/branch/main/graph/badge.svg)](https://codecov.io/gh/uwplasma/meltax)
[![license](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**Arc and melt-pool simulation in JAX.**

meltax models electric arcs and the melt pools they drive: single and multiple argon arcs (three-dimensional low-Mach
magnetohydrodynamics in local thermodynamic equilibrium, with prescribed or thermionic cathodes), and the metal under
them (enthalpy-porosity melting with Marangoni, Lorentz and buoyancy forces, evaporation and composition). It covers
welding arcs, stationary weld pools and arc-melting furnaces; a four-electrode furnace is the central worked example.
It runs on a CPU or a GPU, and [SOLVAX](https://github.com/uwplasma/SOLVAX) supplies the linear solvers.

## Install

```bash
pip install -e .            # from a clone; JAX runs on the CPU, for a GPU follow the JAX installation guide
pip install -e ".[dev]"     # adds pytest and ruff
```

## Quick start

A case is a TOML file; `meltax run` solves it and writes `results/<case>/` (`summary.json`, `fields.npz`).

```bash
meltax run examples/free_arc.toml                          # the 200 A free-burning arc of Hsu et al. (1983)
meltax run examples/free_arc.toml "arc.currents=[100.0]"   # any input can be overridden as table.key=value
meltax run examples/spot_weld.toml --out weld              # a stationary spot weld on 304 steel
```

The same from Python:

```python
from meltax import cli, config

case = config.load("examples/spot_weld.toml", ["run.t_end=1.0"])
state = cli.run_pool(case.system, "results/weld", **case.run)
```

## Examples

| case | what |
|---|---|
| [`examples/`](examples/README.md) | free-burning and thermionic arcs, a cathode pair, a spot weld, melting of tin |
| [`examples/alloybot/`](examples/alloybot/README.md) | the four-electrode arc-melting furnace: arcs, button melting and mixing, a reduced design model and its web page |

## Testing

```bash
pytest -m "not slow"     # a few minutes on a CPU
pytest -m slow           # arcs and pools run to a steady state; run weekly in CI
```

## Licence

MIT, see [LICENSE](LICENSE). To cite meltax, see [CITATION.cff](CITATION.cff).
