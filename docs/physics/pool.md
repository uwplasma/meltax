# Melt-pool model

`meltax.pool.Pool` solves melting, solidification and the flow of the liquid in a metal button or plate heated by
one or several arcs. `meltax.pool.heat_balance` and `drop_balance` are the one-dimensional steady balances used for
quick estimates and in the reduced design model of `examples/alloybot/`.

## Equations

On a uniform Cartesian grid holding the button, with mixture enthalpy $H$ and liquid fraction $f(H)$
(enthalpy-porosity, Voller and Prakash, Int. J. Heat Mass Transfer 30, 1709, 1987):

$$
\begin{aligned}
\rho\frac{\partial H}{\partial t} + \rho\,\mathbf u\cdot\nabla H &= \nabla\cdot(k\nabla T),\\
\rho\Big(\frac{\partial\mathbf u}{\partial t} + \mathbf u\cdot\nabla\mathbf u\Big) &= -\nabla p + \mu\nabla^2\mathbf u
 + \mathbf J\times\mathbf B - \rho\beta(T-T_\text{ref})\mathbf g - C\frac{(1-f)^2}{f^3+\epsilon}\mathbf u,\\
\nabla\cdot\mathbf u &= 0,\qquad \frac{\partial c}{\partial t} + \mathbf u\cdot\nabla c = \nabla\cdot(D\nabla c).
\end{aligned}
$$

The last momentum term (Darcy damping, constant `darcy`) holds the solid at rest. The current density comes from
the potential problem in the metal with the arc current entering through Gaussian spots or the arc model's anode
map, and $\mathbf B$ from all currents, including the electrode rods, by Biot-Savart.

## Boundaries

- **Top surface:** flat, or deforming with `free_surface` (below). Heat flux from the arcs (Gaussian spots of efficiency $\eta$ and voltage $V$, or the anode
  heat-flux map of an arc run), less radiation and evaporation. Evaporation (`film`, m; None turns it off, 0 is the
  vacuum bound) of Al and Ti from Ti-6Al-4V, or of the species in `vapour`, goes through an argon film of that
  thickness in series with a kinetic (Knudsen) layer at the surface; `meltax.metal.evaporation` states its
  assumptions. The Marangoni stress
  $\mu\,\partial u_t/\partial z = (\mathrm d\gamma/\mathrm dT)\,\nabla_t T$ and, optionally, the gas shear of the arc
  act on the liquid.
- **Side wall:** radiation; no slip.
- **Base:** contact with the water-cooled hearth through a conductance `h_contact`. With `h_liquid` set, the conductance
  rises from `h_contact` to `h_liquid` with the melted share at the base face itself (`pool.contact_face`), and the run reports
  the solid layer from the face up as `skull_face`.

## Assumptions and limits

- The free surface, when enabled, is linearised: valid while $\eta/H$ and the slope stay well below one. There is no
  contact-angle condition at its edge, and the heat and current maps do not follow its shape.
- The top-face temperature is taken half a cell above the top cell centre, so the evaporation loss under an arc
  spot depends on the thickness of the top layer. In the furnace example the melted fraction after 8 s of heating
  is 60, 72, 79 and 81 % on 12, 20, 32 and 48 uniform cells, 80 and 81 % on 20 cells with `top` of 4 and 8, and
  81 % on 32 cells with `top` of 4. The excess evaporation explains most of the 12-cell deficit and little of the
  step from 20 to 32 cells. Use `top` above 1 on coarse grids, and check the result against a thinner top layer.
- The speed and the temperature of the top surface are not grid-converged in that example. At 8 s the largest
  surface speed rises from 0.13 to 0.57 m/s and the hottest metal from 3046 to 3524 K as the top cell thins from 667
  to 65 µm, with a smaller step at the thin end, while the largest speed below the top millimetre stays near 0.2 m/s
  (table in the [examples](../examples.md)).
- With `h_liquid`, the state at rest hardly depends on the lowest cell: in a column of Ti-6Al-4V the solid layer is exact within
  0.003 mm on cells of 0.02 to 1.2 mm. While the base melts, coarse cells still matter, because the cells above take up their latent heat one
  at a time. The columns are 3 mm high under 10.2 MW/m² and 2.8 mm high under 13.5 MW/m², heated from 300 K without flow or losses at the
  top, with 1000 and 30000 W/m²/K at the base, compared with cells of 0.02 mm:

  | cell | time until the base starts to melt | largest difference in the heat into the hearth, of the arc or final heat |
  |---|---|---|
  | 0.70 to 0.75 mm | -1.7 and -2.2 % | 14 and 13 % |
  | 0.35 to 0.38 mm | -0.4 and -0.5 % | 4 and 6 % |
  | 0.18 to 0.19 mm | -0.1 % | 2 and 1 % |

  Take the time at which a button melts through only from cells of 0.35 mm or less at the base. The time step of a run needs no
  extra limit for this: on 0.35 mm cells the time until the base starts to melt changes by 0.2 % between steps of 5 and 0.06 ms. `skull_mean` adds up whole cells and
  is not a measure of a layer thinner than a cell. The contact law itself, a straight line between two conductances over the melting
  range, has not been compared with a measured layer.
- The flow is laminar unless `les` turns on the WALE subgrid model (Nicoud and Ducros, Flow Turbul. Combust. 62,
  183, 1999).
- Properties of Ti-6Al-4V with a value, a range and a source for each (`meltax.metal.P`, listed in the
  [input reference](../inputs.md)); other metals by overriding them in `[pool]`.
- With `alloy=(A, B)` the scalar $c$ is a mass fraction with an ideal-solution solidus and liquidus, solutal
  buoyancy and species evaporation; otherwise it is a passive tracer used to measure mixing.
- With `alloy`, the composition near a melting or freezing front is not reliable. Diffusion moves the elements across the
  front even where it is at rest: in a uniform Ti-30Nb column with a resting front, the solid beside the melt reaches 0.53 Nb
  by weight in 60 s on 0.125 mm cells, although 0.40 is the most that can freeze from that melt. A run prints a warning
  when it holds both solid metal and melt. Runs without `alloy` are not affected.
- The surface temperature is limited to 500 K above the boiling point of Ti-6Al-4V (4085 K). At a face that reaches the limit the
  heat balance is not met: heat the face neither conducts nor loses by radiation and evaporation drops out of the metal. The values
  there are not reliable. In a Ti-30Nb button on 8 cells at 115 A without flow, 40 % of the arc heat drops out this way after 33 s.
  `Pool.run` and `Pool.advance` warn with the number of faces and the share of the arc heat; `advance` looks only at the state
  at the end of the call, so it misses a face that reaches the limit in between. Derivatives
  take the limit as a constant; where a face reaches or leaves it, only one-sided derivatives exist.
- Without flow nothing mixes the top cells of an alloy. In the same button titanium evaporates until the hottest cell is 99 % niobium,
  which hardly evaporates at the limit, so the surface loses its cooling. Alloy runs of many seconds need the flow.

## Free surface

`free_surface` in `[pool]` makes the top deformable in the small-amplitude limit. `true` applies no external load; a
number is the peak arc pressure (Pa) on a Gaussian of radius `sigma_j` under each electrode; from Python it may also
be a function $t \mapsto$ load (Pa, shape $(n_x, n_y)$). The state gains the height $\eta(x, y)$ and the top pressure
$p_s$. On the fixed top plane

$$
\frac{\partial\eta}{\partial t} = w_\text{top},\qquad p_s = \rho g\eta - \gamma\nabla_h^2\eta + p_\text{load},
$$

with the vapour recoil (`meltax.metal.recoil`) added to the load when evaporation is on. Both conditions are taken
implicitly in the pressure projection, which stays one tridiagonal solve per horizontal cosine mode
(`meltax.surface.free_top_projector`), so capillary and gravity waves do not limit the time step. The side walls are
free with a 90° contact angle; solid columns keep their height. The diagnostics `eta_over_H` and `slope` say whether
the linearisation holds. `meltax.surface.static_shape` gives the static shape under a load with the full curvature
and a fixed volume, differentiable by the implicit function theorem. `tests/test_surface.py` checks the static shape
against the Bessel-function solution on a pinned disc, volume conservation and second-order convergence, gradients
against finite differences, the frequency and damping of a standing capillary-gravity wave (Lamb 1932), and the
relaxation of the dynamic surface to the static shape. `examples/pool_free_surface.toml` is the spot weld with a
150 Pa arc pressure.

## Numerical method

Finite volumes with the Koren limiter, SSP-RK3 time stepping, implicit vertical conduction, and an incremental
pressure projection on face velocities solved by a fast diagonalisation from SOLVAX. Every step is a JAX function, so
the time march can be differentiated in forward and reverse mode.

## API

```{eval-rst}
.. autoclass:: meltax.pool.Pool
   :members: init, run, diagnose, thermo
.. autofunction:: meltax.pool.electrodes
.. autofunction:: meltax.pool.heat_balance
```
