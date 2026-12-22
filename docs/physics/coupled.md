# Arc-pool coupling

`meltax.coupled` couples the arc model and the pool model both ways, quasi-steadily. A case sets
`model = "coupled"` and gives the arc tables and the pool tables in one file ([input reference](../inputs.md));
`examples/coupled_spot.toml` is a 150 A stationary TIG spot on 304 stainless steel in the configuration of Tanaka,
Terasaki, Ushio and Lowke (Metall. Mater. Trans. A 33, 2043, 2002).

## Exchange

The arc settles in milliseconds and the pool in seconds, so the two are exchanged at intervals:

1. the arc gets `arc_updates` field updates at a fixed anode temperature, then `samples` more blocks whose anode
   maps are averaged;
2. the pool is advanced by `exchange_every` seconds under those maps;
3. the pool's top-face temperature becomes the arc's next anode temperature, under-relaxed by `relax`; outside the
   metal the anode is at `t_outside` (default the arc's `t_anode`).

From the arc to the pool go the anode current density (which also sets $\mathbf J$ and $\mathbf B$ in the metal),
the total anode heat flux (electron condensation and enthalpy, gas conduction, and the optically thin radiation of
the column), the gas shear and the pressure (which loads a free surface if the pool has one). Both directions go
through a conservative remap built from the overlap areas of the two grids' cells, so the integrals of current,
heat and force, and the area mean of the temperature, are carried exactly where the grids overlap.

## Gradients

`run` is a loop for simulations. `exchange` is one pass of it as a pure function, so that `jax.grad` and `jax.jvp` go
through the arc, the anode maps, the current and field in the metal, the pool, and the anode temperature that the next
exchange starts from. Arc inputs enter through `arc.with_par` (see the [arc model](arc.md)), pool inputs through the
dictionary `par` of its state. The number of pool time steps is fixed beforehand (`steps`), and reverse mode stores
each of them, so it suits a few exchanges. If they do not reach the end of the exchange, the pool state is NaN.

The derivative is that of the march as it is run: `arc_updates` field updates from the given arc state. It approaches
that of an arc in equilibrium with the anode only as the updates let the arc settle, so check that it no longer changes
with `arc_updates`: in the test case the derivative of the melt's heat with respect to the current is 16 % low after 2
updates and within 0.1 % from 160 on. Other results settle later: that of the peak arc temperature still changes by
14 % between 40 and 160 updates.

Over a long pool march the derivative holds for ever smaller changes, because the front, the flow and the limiter
switch from cell to cell. In the same case, with about 30 pool steps per exchange it predicts a change of 0.01 % in the
inputs to 5e-5 of the response; with about 200 steps the derivative is still right (3e-3 for a change of 1e-6), but it
no longer predicts how the mean anode temperature responds to a change of 0.1 %. Compare with a finite
change of the size you need before using it in a design.

## Limits

- Time-scale separation is assumed: the arc is in equilibrium with the anode at every exchange.
- Metal vapour is not passed to the arc, which stays pure argon.
- The arc's anode stays the flat plane $z = 0$; the shape of a free surface is not passed back.
- Heat the arc deposits outside the metal is reported, not applied.
- The coupled model has not yet been compared with a published coupled calculation.

`tests/test_coupled.py` checks that the remap carries current, heat, force and mean temperature exactly, that maps
passed in memory equal those read from a file, that a centred arc gives an axisymmetric load, that the energy of an
exchange closes in the pool's own balance, that the anode temperature and voltage settle under fixed
conditions, and that the derivatives of the melt and the arc with respect to the arc current and the arc
efficiency, through two exchanges, agree with finite differences.

## API

```{eval-rst}
.. autofunction:: meltax.coupled.run
.. autofunction:: meltax.coupled.exchange
```
