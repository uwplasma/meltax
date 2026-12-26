# Getting started

## Install

meltax needs Python 3.10 or later.

```bash
git clone https://github.com/uwplasma/meltax && cd meltax
pip install -e .            # JAX on the CPU; for a GPU, install JAX for your accelerator first
pip install -e ".[dev]"     # pytest, pytest-cov and ruff
```

## Run a case

A case is a TOML file. It names the model (`"arc"`, `"pool"` or `"coupled"`) and gives the tables that build it; the
[input reference](inputs.md) lists every key.

```bash
meltax examples/spot_weld.toml                               # 304 steel spot weld, tens of minutes on a CPU
meltax examples/free_arc.toml                                # the 200 A free-burning arc; a GPU is advised
meltax examples/free_arc.toml "arc.currents=[300.0]" --out hsu300
```

Overrides take TOML values (`[1.0, 2.0]`, `true`, and `"none"` for None). Unknown keys and wrong types stop the run
with the name of the key. Results go to `results/<case>[_<overrides>]/`:

| file | contents |
|---|---|
| `summary.json` | scalars (peak temperature, voltage, melt fraction, ...) and the history of the run |
| `fields.npz` | the three-dimensional fields |
| `maps.npz` | arc runs, and coupled runs that are drawn: anode maps (current density, heat flux, pressure, shear) and planes through the arc; time-accurate runs add mean and rms maps |
| `restart.npz` | arc only: `run.restart=true` continues from it |
| `frames.npz` | planes at up to 120 instants, for the movie |
| `*.png`, `movie.mp4` | figures and movie, see below |

## Figures and movie

A run draws its own results, and giving its result folder draws them again:

```bash
meltax examples/spot_weld.toml
meltax results/spot_weld
```

| run | figures | movie |
|---|---|---|
| arc | `fields.png`: temperature, flow, current density and potential; `anode.png`: heat flux and current into the anode; `history.png` | time-accurate runs (`arc.local_time=false`): temperature and flow on the electrode plane and above the anode |
| pool | `section.png`: temperature, melt front and flow; `history.png`: melted fraction, surface temperature, power balance, depth and width | the melt front and the flow, section and top cells |
| coupled | the pool figures, `arc.png` and `anode.png` | as for a pool |

The movie is an MP4 and needs `ffmpeg`; without it the run makes the figures only.
The moving streaks show the direction of the flow: they step a fixed number of pixels per frame, not by the movie's clock.
`--no-plots` turns the drawing off, and less is stored. Of such a run, a pool or coupled case can later be drawn as
`history.png` only (without depth and width), and an arc as its figures without the movie. The same holds for runs from
Python without `frames`.

## From Python

```python
from meltax import cli, config

case = config.load("examples/spot_weld.toml", ["run.t_end=1.0"])
state = cli.run_pool(case.system, "results/weld", **case.run)
```

`case.system` is a `meltax.arc.Arc`, a `meltax.pool.Pool`, or for a coupled case the pair of them; all can be
built directly as well.

## Gradients

The pool model is written in JAX throughout, so reverse-mode derivatives pass through the time march. The state
carries a dictionary `par` of multipliers of the inputs; differentiating with respect to it gives sensitivities of
any output. This example takes 0.5 s of heating of the furnace button and returns the derivative of its mean
temperature with respect to the arc current, the arc efficiency, the hearth contact conductance and the Marangoni
coefficient (about half a minute on a laptop CPU):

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
ok = bool(ratio <= 1.0)    # also False for nan
print(f"sampled maximum of dt / recommended step: {ratio:.2f}", "" if ok else "(too long or invalid: take more steps)")    # 0.71
```

`advance` takes the same step throughout, while the step the solver recommends (`pool.timestep(s)`) falls as the metal melts and
starts to flow: about twentyfold in the 12-cell tutorial case. A step that suits the cold start can therefore be too long later,
and the result still looks normal. `ratio` is the sampled maximum of `dt` over the recommended step: it is taken at every tenth step
and at the last one, so a short peak in between can be missed, and it is nan if at least one sampled limit was invalid. A plain
call of `advance`, or a plain `jax.grad` of it, warns when it is nan or above 1. Inside `jax.jit` and `jax.vmap` nothing can warn, so
return it and check it as above; with `jax.vmap` there is one ratio per run. `pool.run` chooses its own steps.

A ratio below 1 does not show that a derivative has converged. In this example the derivatives in the current and the arc
efficiency change by less than 0.1 % from 1000 to 4000 steps, while the small one in the Marangoni coefficient changes its sign.

For the backward pass `advance` keeps one state per step and recomputes the rest; `checkpoint=False` keeps everything, if you
have the memory. In a gradient over 500 such steps on the 12-cell tutorial geometry, recomputing took 32 MB of temporary memory
instead of 4.1 GB (compiler estimates) and 1.6 times the time (one CPU, compilation not counted).
In a loop of your own, wrap the step in `jax.checkpoint`. `gradcheck` in `examples/alloybot/studies.py` compares reverse mode
with forward mode and finite differences.
The arc solver has its own derivatives: tangents and reverse mode through its steps, a steady adjoint and the
gradient over a window of a time-accurate run (see the [arc model](physics/arc.md)).
