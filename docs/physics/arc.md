# Arc model

`meltax.arc` computes the steady state of one or several argon arcs at atmospheric pressure in three dimensions.

## Equations

The gas is a single fluid in local thermodynamic equilibrium (LTE). Density $\rho$, enthalpy $h$, viscosity, thermal
conductivity $k$, electrical conductivity $\sigma$ and net emission coefficient $\varepsilon_N$ are tabulated against
temperature at 1 atm. The unknowns are $T$, $\mathbf u$, $p$ and the potential $\phi$:

$$
\begin{aligned}
\nabla\cdot(\rho\mathbf u) &= 0,\\
\nabla\cdot(\rho\mathbf u\mathbf u) &= -\nabla p + \nabla\cdot\boldsymbol\tau + \mathbf J\times\mathbf B + (\rho-\rho_\infty)\mathbf g,\\
\nabla\cdot(\rho\mathbf u h) &= \nabla\cdot(k\nabla T) + \mathbf J\cdot\mathbf E - 4\pi\varepsilon_N + \frac{5k_B}{2e}\,\mathbf J\cdot\nabla T,\\
\nabla\cdot(\sigma\nabla\phi) &= 0,\qquad \mathbf J = -\sigma\nabla\phi,\qquad -\nabla^2\mathbf A = \mu_0\mathbf J,\qquad \mathbf B = \nabla\times\mathbf A + \mathbf B_\text{rods}.
\end{aligned}
$$

The flow is low-Mach and laminar. The last term of the energy equation is the enthalpy carried by the electron
current.

## Boundaries

- **Anode:** the plane $z = 0$, at $\phi = 0$, no slip, at a fixed temperature (`t_anode`), a radial profile
  (`anode_profile`) or a surface map from the pool model (`anode_field`).
- **Cathodes:** tungsten cones on rods of any position and tilt (`tips`, `axes`). With the default `cathode="plane"`
  the current density $j_\text{max}e^{-br}$ is imposed on the plane through the tip normal to the rod, out to a cutoff
  radius, as in Hsu, Etemadi and Pfender (J. Appl. Phys. 54, 1293, 1983). `"cone"` and `"surface"` put the same
  density on the faces of the cone. With `"thermionic"` the rods conduct current and heat and the surface emits
  electrons up to the Richardson-Dushman limit, the rest of the current being carried by ions; the surface balance
  is that of Lowke, Morrow and Haidar (J. Phys. D 30, 2033, 1997, Eqs. 8 and 9); `emission_cooling` sets a
  separate work function for the cooling term, as Tanaka et al. (Metall. Mater. Trans. A 33, 2043, 2002) do with
  4.52 V. The gas also heats the rod by conduction, reported as `cathode_conduction`. The emitted electrons enter the
  gas at the gas temperature by default (`cold_emission = 0`, as if heated in the unresolved sheath); with
  `cold_emission = 1` they enter at the surface temperature of the tungsten. Values in between mix the two.
- **Rod beyond the domain (`rod_length`):** a thermionic rod is cut by the top of the domain, and its last
  millimetre is held at `t_rod`. With `rod_length`, the distance from the tip to the holder, that temperature is
  instead computed from steady conduction along the rest of the rod to the holder at `t_holder`, with the Joule
  heating of the arc current and grey-body radiation from the rod's side.
- **Near-cathode layer (experimental, `sheath = true`):** with a thermionic cathode, every face between tungsten
  and gas carries the current and heat of the sheath and ionization layer of Benilov, Cunha and Naidis (Plasma
  Sources Sci. Technol. 14, 517, 2005, Appendix A), tabulated by `meltax.sheath` against the surface temperature
  and the layer voltage. The layer voltage is the potential of the gas cell above that of the tungsten cell. Each
  face's power is split between the tungsten (the layer's heat flux), the work function (`cathode_cooling`) and
  the electrons entering the gas; the gas does not otherwise conduct heat to the rod. With `emit_above` the
  surface emits with `cathode_work_function` only above that temperature (3323 K, molten thoria, in Javidi
  Shirvan, Choquet and Nilsson, J. Phys. D 49, 485201, 2016) and as the tungsten of `bare` below it. The passage
  between the two is smooth over `emit_width` (50 K); from 12.5 to 50 K the jet of the 200 A arc changes by about 2 %, and
  at 5 K the surface locks onto the switch temperature and the run does not settle. The layer
  model has no solution under about 5.5 V, where its table passes to bare thermionic emission; under
  `sheath_floor` (3 V) and beyond the 60 V end of the table the face is ohmic. In those ranges the monitor
  `layer_gap` gives the power handed to the electrons beyond the model; `layer_residual` is the
  distance of the faces from the layer's current-voltage law. Each field update is a Newton step for the layer
  voltages; the potential it linearises about moves at most `sheath_step` towards the last solution, which keeps
  the iteration from alternating between two states when much of the rod is hot enough to emit. See [validation](../validation.md) for what this
  option does and does not reproduce.
- **Open faces:** total pressure zero on inflow and static pressure zero on outflow; inflowing gas at `t_ambient`.
- **Magnetic field:** Biot-Savart values of $\mathbf A$ on the side and top faces, mirrored in the anode; the rods
  beyond the domain are carried as filaments; `b_uniform` adds an external field.

## Assumptions and limits

- LTE throughout, so the sheaths and the non-equilibrium layers next to the electrodes are not resolved; the anode
  and cathode fall voltages are not part of the computed voltage.
- Over an anode much colder than the arc, the voltage and the heat conducted to the anode depend on the height of
  the first cell above it: cold equilibrium argon hardly conducts, so a thinner cell adds resistance.
  In a 150 A, 5 mm arc over a 2000 K anode, first cells of 250, 100 and 50 µm give 9.3, 9.8 and 10.3 V and 690, 800
  and 890 W of conduction. Lowke and Tanaka (J. Phys. D 39, 3634, 2006) set that cell to an electron diffusion
  length, 0.4 mm, for this reason, and their equilibrium voltages for 0.1 to 0.4 mm cells are reproduced
  ([validation](../validation.md)). `grid.anode_cell` sets the first cell; without it the cell can be up to 1.5
  `grid.coarse`, and is 0.25 to 0.50 mm in the examples.
- Pure argon: metal vapour from the pool is not included.
- The anode is the flat plane $z = 0$. Its temperature can come from the pool, one way through `anode_field` or two
  ways through `meltax.coupled` ([coupling](coupled.md)), but a deformed pool surface does not change its shape.
- Radiation is optically thin with the net emission coefficient of Menart and Malik (lines and continuum).
- The argon table has no doubly ionised argon, which at 1 atm is 7 % of the heavy particles at 22 kK and half of
  them at 26 kK: from 22 kK its specific heat is 4 to 11 times too small, and its density is up to 44 % too large
  (at 30 kK). `gas = "argon_lte_1atm_ar2"` selects a table with the density, specific heat and enthalpy corrected
  by a Saha composition; its viscosity, conductivities and net emission are still those of singly ionised argon,
  and it has no Ar3+, without which its specific heat is about 4 % low at 28 kK and 17 % at 30 kK. In the 200 A
  arc with a near-cathode layer, whose gas reaches 26 kK at the cathode tip, that table gives a jet 7 % faster
  and the same peak temperature and voltage; with the transport uncorrected this is not a prediction of the
  full effect. `gas = "argon_lte_1atm_ppfm"` is complete to 30 kK: density, specific heat, enthalpy, viscosity and
  both conductivities from the tables of Vagnoni, Murphy and Ghedini (Entropy 28, 830, 2026; CC BY 4.0), with the
  net emission of Menart and Malik. At 25 kK its electrical conductivity is 28 % and its viscosity 60 % below the
  default table, and its specific heat is 11 times larger.

## Numerical method

Second-order finite volumes on a graded Cartesian grid (`meltax.arc.graded`, `arc_grid`), van Leer upwinding,
pseudo-time marching with a pressure projection of the face mass fluxes and a local time step for the temperature.
The potential, the vector potential and the pressure are solved by preconditioned conjugate gradients from
[SOLVAX](https://github.com/uwplasma/SOLVAX). A run stops when the monitors are steady and the energy balance closes;
with `local_time=false` the march is time-accurate and the anode maps are averaged over the second half of the
record.

`single_preconditioner = true` applies the preconditioner of the pressure and potential solves in single precision;
the iteration, its stopping test and the fields stay in double. It is off by default. Wall time per field update on an
NVIDIA RTX A4000, ten updates from the same state, median of five:

| case | cells | double | single | potential iterations, last update |
|---|---|---|---|---|
| four arcs, 0.3 mm (`alloybot/arc_4x115.toml`) | 98 × 98 × 37 | 804 ms | 380 ms | 59 to 74 |
| four arcs, 0.2 mm | 142 × 142 × 52 | 2957 ms | 1218 ms | 65 to 82 |
| thermionic cathode (`thermionic_arc.toml`) | 100 × 100 × 106 | 3687 ms | 2545 ms | 288 to 732 |

The voltages of the two agree to 3 × 10⁻⁷ or better. With a thermionic cathode the potential solve needs about 2.5 times the
iterations, so check `solver_capped` there and raise `pcg_steps` if it is not zero: it is 1 when any solve since the
previous record reached the cap. The flexible form of the iteration (`flexible=True` in `solvax.pcg`) was tried there
and needs more iterations, 1052.

## Gradients

Continuous inputs (any float or tuple field of `Arc`: `currents`, `t_anode`, `j_max`, `tips`, ...) are passed as a
dict `par`. `linearise(cfg, par)` builds the geometry and its derivative with respect to `par` by central differences
of `setup`; `with_par` gives the configuration and geometry at traced values of `par`, so `jax.jvp` and `jax.grad`
pass through the field update, the conjugate-gradient solves and the time step. Two derivatives are provided:

- `sensitivity(cfg, geo, lin, s, objective, par)`: the gradient of `objective` at a steady state $s = G(s, p)$ of one
  field update and its flow steps (`block`), from the adjoint equation $(I - G_s^{\mathsf T})\lambda = J_s$, solved by
  restarted GMRES or by the fixed-point iteration, then $\mathrm dJ/\mathrm dp = J_p + G_p^{\mathsf T}\lambda$. Memory is
  that of one block. The gradient is only as accurate as the steady state is converged. If the adjoint solve
  stops at its limit before `rtol` is reached, the function raises an error with the residual and the limits. A right-hand side
  that is not finite and a result too large to represent have their own errors.
- `window_gradient(cfg, geo, lin, s, objective, par, n)`: reverse mode through `n` blocks of a time-accurate run, each
  recomputed (`jax.checkpoint`). For an oscillating arc this is the sensitivity of a finite window, meaningful only
  averaged over whole periods; chaotic records would need shadowing methods, which are not implemented.

For an objective of the final state from a fixed initial state, use `window_gradient`. `jax.grad` of `advance` keeps the
inside of every flow step in memory. For the gradient of the final voltage in the current (12 x 12 x 12 cells, three updates
of 25 flow steps, JAX 0.10.2 on CPU) the compiler estimates 699 MB of temporary memory through `advance` and 24 MB through a
scan of `block`, the update that `window_gradient` repeats. These are neither measured peak memory nor numbers for
`window_gradient` itself.

Do not put `jax.vmap` around a gradient through `block`: on a symmetric mesh it differed from the single gradient by up to
7e-5 of its value, for a reason not yet known. Single gradients agreed with forward mode.

Limiters, clips and table ends give subgradients; integer settings and `cathode` are not differentiable. Cell masks
do not move with the tips, so a tip derivative holds the masks fixed. `tests/test_arc_gradients.py` checks tangents of
one step, the steady adjoint and the window gradient against finite differences of the solver on coarse grids.

In a time-accurate run one cell sets the common time step. With equal electrodes mirror cells tie, and the derivative
with respect to a single current can be undefined: over two updates of a coarse 4 x 115 A case the one-sided slopes of
one output differ by 30 %, also with the time step prescribed, and round-off decides which value is returned. On the same
mesh the derivatives for all currents moved together, and for a single current at 100, 108, 117 and 130 A, agree with
central differences. Unequal currents avoid this tie, not every switch of a limiter or of the time step, so check a
derivative against finite differences before relying on it.

`u_max` and `jet_<k>` are maxima over cells. Where cells with different slopes tie, they have no derivative.
Derivatives with respect to the value in a single cell next to a mirror plane can depend on round-off. If the state and
the change are both symmetric, compare such fields after averaging over the mesh's symmetries; otherwise the average
hides a real asymmetry.

## Several cases side by side

`sweep(run, cases)` returns `[run(case) for case in cases]`, with one case at a time on each GPU or CPU device. Each
case is a complete, separate solve. A CPU is a single device unless JAX is started with
`XLA_FLAGS=--xla_force_host_platform_device_count=N`, and those devices share the cores. For the voltage of the
free-burning arc against its current, with the anode temperature that Hsu, Etemadi and Pfender measured at each current
(listed in the head of the case file):

```python
from dataclasses import replace

from meltax import config
from meltax.arc import solve, sweep

base = config.load("examples/free_arc.toml").system
anode = {
    100.0: ((0.0, 12800.0), (1.69e-3, 12000.0), (2.84e-3, 11000.0), (15e-3, 1000.0), (1.0, 1000.0)),
    200.0: base.anode_profile,
    300.0: ((0.0, 15000.0), (1.40e-3, 14000.0), (2.13e-3, 13000.0), (3.41e-3, 12000.0), (5.47e-3, 11000.0),
            (15e-3, 1000.0), (1.0, 1000.0)),
}


def volts(amps):
    history = solve(replace(base, currents=(amps,), anode_profile=anode[amps]), steps=3000, log=None)[2]
    return history[-1]["volts"], bool(history[-1]["stop"])


for amps, (v, stopped) in zip(anode, sweep(volts, anode)):
    print(f"{amps:.0f} A  {v:.2f} V" + ("" if stopped else "  (not stationary, raise steps)"))
```

- For derivatives, call `jax.value_and_grad` inside `run`. `jax.grad` and `jax.jit` cannot go around `sweep`.
- A function under `jax.jit` runs on the device of its case. One compiled beforehand with `.lower().compile()`, or an
  array already committed to a device, stays where it is.
- If a case fails, its error is raised, although other cases may already have run.
- Compilation and dispatch can outweigh parallel execution. Time first and warm calls separately on your hardware. On one
  CPU, `jax.vmap` over eight small cases with gradients was slower than running them one by one.
- Cases that differ in a setting of `Arc`, such as the current, are compiled one by one.
- If several cases of one shape fit on a device, give `sweep` batches and use `jax.vmap` inside `run`, as in
  `sweep(jax.jit(jax.vmap(f)), jnp.split(x, len(jax.local_devices())))`.

## One case on several devices

`Arc(devices=N)` runs one case on the first `N` of `jax.devices()`, cut in slabs along x. `N` need not divide the
number of cells. In a coupled run the melt pool stays on one device. Results are whole arrays on every device of the
case. Take derivatives inside `jax.jit`, as `window_gradient` does; outside it, JAX stops with an error if `N` does not
divide the mesh. `sensitivity` takes such a case too, but computes on one device.

## API

```{eval-rst}
.. autoclass:: meltax.arc.Arc
.. autofunction:: meltax.arc.solve
.. autofunction:: meltax.arc.sweep
.. autofunction:: meltax.arc.diagnostics
.. autofunction:: meltax.arc.arc_grid
.. autofunction:: meltax.arc.ring
.. autofunction:: meltax.arc.linearise
.. autofunction:: meltax.arc.sensitivity
.. autofunction:: meltax.arc.window_gradient
```
