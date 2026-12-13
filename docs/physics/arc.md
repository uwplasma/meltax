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
  is that of Lowke, Morrow and Haidar (J. Phys. D 30, 2033, 1997, Eqs. 8 and 9).
- **Open faces:** total pressure zero on inflow and static pressure zero on outflow; inflowing gas at `t_ambient`.
- **Magnetic field:** Biot-Savart values of $\mathbf A$ on the side and top faces, mirrored in the anode; the rods
  beyond the domain are carried as filaments; `b_uniform` adds an external field.

## Assumptions and limits

- LTE throughout, so the sheaths and the non-equilibrium layers next to the electrodes are not resolved; the anode
  and cathode fall voltages are not part of the computed voltage.
- Pure argon: metal vapour from the pool is not included (in development).
- The anode is a flat, fixed boundary. The coupling to a deforming pool is in development; today the pool model
  takes the arc's anode maps (heat flux, current density, shear, pressure) one way.
- Radiation is optically thin with the net emission coefficient of Menart and Malik (lines and continuum).

## Numerical method

Second-order finite volumes on a graded Cartesian grid (`meltax.arc.graded`, `arc_grid`), van Leer upwinding,
pseudo-time marching with a pressure projection of the face mass fluxes and a local time step for the temperature.
The potential, the vector potential and the pressure are solved by preconditioned conjugate gradients from
[SOLVAX](https://github.com/uwplasma/SOLVAX). A run stops when the monitors are steady and the energy balance closes;
with `local_time=false` the march is time-accurate and the anode maps are averaged over the second half of the
record.

## API

```{eval-rst}
.. autoclass:: meltax.arc.Arc
.. autofunction:: meltax.arc.solve
.. autofunction:: meltax.arc.diagnostics
.. autofunction:: meltax.arc.arc_grid
.. autofunction:: meltax.arc.ring
```
