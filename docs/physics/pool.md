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

- **Top surface:** flat. Heat flux from the arcs (Gaussian spots of efficiency $\eta$ and voltage $V$, or the anode
  heat-flux map of an arc run), less radiation and evaporation. Evaporation of Al and Ti from Ti-6Al-4V goes through
  an argon film in series with the Hertz-Knudsen limit, with Stefan flow. The Marangoni stress
  $\mu\,\partial u_t/\partial z = (\mathrm d\gamma/\mathrm dT)\,\nabla_t T$ and, optionally, the gas shear of the arc
  act on the liquid.
- **Side wall:** radiation; no slip.
- **Base:** contact with the water-cooled hearth through a conductance `h_contact`.

## Assumptions and limits

- The free surface is flat (deformation in development); the pressure of the arc does not depress it.
- The flow is laminar unless `les` turns on the WALE subgrid model (Nicoud and Ducros, Flow Turbul. Combust. 62,
  183, 1999).
- Properties of Ti-6Al-4V with a value, a range and a source for each (`meltax.metal.P`, listed in the
  [input reference](../inputs.md)); other metals by overriding them in `[pool]`.
- With `alloy=(A, B)` the scalar $c$ is a mass fraction with an ideal-solution solidus and liquidus, solutal
  buoyancy and species evaporation; otherwise it is a passive tracer used to measure mixing.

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
