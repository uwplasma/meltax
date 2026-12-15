# meltax

meltax simulates electric arcs and the metal they melt. It solves three-dimensional models of one or several argon
arcs and of the melt pool under them, in JAX, so the same code runs on a CPU or a GPU and can be differentiated for
optimisation, inverse design and uncertainty quantification. The applications in the repository are free-burning
and multi-electrode arcs, stationary weld pools, and the arc-melting furnace of an autonomous alloy laboratory.

![Temperature and flow of a 200 A free-burning arc](_static/free_arc.webp)

```{toctree}
:maxdepth: 1

getting_started
tutorials
inputs
examples
physics/arc
physics/pool
physics/coupled
validation
development
```
