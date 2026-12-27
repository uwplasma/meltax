# Examples

Every case is a TOML file in `examples/`, run with `meltax CASE.toml`. The run writes figures, and for pool,
coupled and time-accurate arc cases a movie, into its result folder ([what each shows](getting_started.md#figures-and-movie)).
The figures and movies on this page come from such runs.

| file | case | reference |
|---|---|---|
| `free_arc.toml` | free-burning argon arc, 200 A (100 and 300 A by override), 10 mm gap | Hsu, Etemadi and Pfender, J. Appl. Phys. 54, 1293 (1983) |
| `thermionic_arc.toml` | 200 A, 5 mm arc from a thermionic tungsten cathode | Lowke, Morrow and Haidar, J. Phys. D 30, 2033 (1997) |
| `cathode_pair.toml` | two vertical cathodes 6 mm apart, 100 A each | |
| `spot_weld.toml` | stationary spot weld on 304 stainless steel, 100 A | Zacharia and David (1991) |
| `tin_melting.toml` | tin melting in a side-heated cavity | Hannoun, Alexiades and Mai, Numer. Heat Transfer B 44, 253 (2003) |
| `pool_free_surface.toml` | the spot weld with a deforming top under a 150 Pa arc pressure | |
| `coupled_spot.toml` | 150 A TIG spot on 304 steel, arc and pool coupled both ways | configuration of Tanaka et al., Metall. Mater. Trans. A 33, 2043 (2002) |
| `alloybot/` | the four-electrode arc-melting furnace | Selvaraj et al., Research Square (2026) |

| case | what `meltax` leaves besides the results |
|---|---|
| `free_arc.toml`, `thermionic_arc.toml`, `cathode_pair.toml` | `fields.png`, `anode.png`, `history.png` (with `arc.local_time=false` also `movie.mp4`) |
| `spot_weld.toml`, `pool_free_surface.toml`, `alloybot/pool_*.toml` | `section.png`, `history.png`, `movie.mp4` |
| `tin_melting.toml` | `section.png`, `history.png`, `movie.mp4` (section only) |
| `coupled_spot.toml` | `section.png`, `history.png`, `arc.png`, `anode.png`, `movie.mp4` |
| `alloybot/arc_*.toml` | `fields.png`, `anode.png`, `history.png`, `movie.mp4` |

## Free-burning arc

![Temperature and flow of a 200 A free-burning arc](_static/free_arc.webp)

`free_arc.toml` as it stands: 200 A, 0.2 mm cells at the cathode tip, jet 282 m/s.
Left: temperature in a vertical plane through the cathode, with the 10 and
15 kK isotherms; the cathode is grey. Right: speed and streamlines. The Lorentz force pumps gas along the axis into
a jet that spreads over the anode; ambient gas is drawn in from the sides.

## Four-electrode furnace

![Four-electrode furnace: temperature and anode heat flux](_static/furnace.webp)

`alloybot/arc_4x115.toml`: four cathodes tilted by 35° over a titanium-alloy button, 115 A each, 0.2 mm grid,
run time-accurately for 2.6 ms (`run.steps=1800`). Left: temperature on the vertical plane through two opposite
electrodes. Right: heat flux into the button (electron and conduction terms) averaged over the second half of the
record, during which the run had not settled (the voltage was still rising, from 12.4 to 13.8 V); the dashed
circle is the button edge. The four arcs draw together into one column about 4 mm in radius
over the centre of the button, as two arcs of the same polarity a few millimetres apart do in twin-electrode
welding (Wang et al., J. Phys. D 47, 275202, 2014).

This merged state does not last in the model. A departure from four-fold symmetry grows by a factor of 40 to 55
each millisecond; starting from round-off it reaches 10 % after 5 ms, and the column then leaves the centre and the
arc stops settling. One arc of the same current, on the axis or tilted, stays steady. What the four arcs do after the
symmetry is lost is outside what the model has been checked against ([validation](validation.md)), so the pool
cases below are heated by four spots under the electrodes and not by these maps.

## Melt pool

![Melt-pool section and surface flow](_static/pool.webp)

`alloybot/pool_4x115.toml` as it stands (32 cells across, top layer four times thinner) after 20 s of heating
(`meltax examples/alloybot/pool_4x115.toml run.t_end=20.0 run.t_mix=0`). The
melted fraction has stood at 88 % since 11 s; the surface flow reaches 0.35 m/s and the hottest metal 3340 K, both of
which still depend on the top layer (see below).
Left: temperature on the centre section, the melt front (liquid fraction 0.5) in cyan and the liquid velocity.
Right: speed and direction of the flow on the top surface, driven mostly by the temperature dependence of surface
tension (Marangoni stress) away from the hot spots.

Where the heat lands matters more for the composition than for the melting. The same 20 s run heated by the
time-mean anode maps of the merged arc above (`pool.maps`), with the heat-flux maps scaled so that the same 3.98 kW
enters the button (current, shear and pressure maps unscaled), melts 87 % of it against 89 %, but loses aluminium
at 1.5 × 10⁻⁶ kg/s against 1.8 × 10⁻⁷ kg/s, about eight times faster, with 2.1 % of the top surface at or above
the boiling point and none with the four spots. These are 48-cell runs (meltax `b5fbeb8`); with 32 cells the
losses are 1.6 × 10⁻⁶ and 2.2 × 10⁻⁷ kg/s, a ratio of seven.

## Melting

```{raw} html
<video src="_static/melting.mp4" autoplay loop muted playsinline width="100%"></video>
```

The same button heated from room temperature for 8 s on the grid of the case file (32 cells across, top layer four
times thinner), about half an hour on a laptop CPU
(`meltax examples/alloybot/pool_4x115.toml run.t_end=8.0 run.t_mix=0`). By the end 81 % of the
button is liquid and the melt front has reached the hearth in places; the button is still melting. Left: top surface; right: centre section, with the melt front in cyan and
the liquid velocity as arrows.

The melted fraction depends on the grid, most of all on the thickness of the top layer. The surface temperature
under an arc spot lies half a cell above the top cell centre, and on a coarse grid that half cell puts the spots at
the boiling point, where evaporation removes heat that should melt metal. After 8 s:

| cells across | `top` | melted |
|---|---|---|
| 12 | 1 | 60 % |
| 20 | 1 | 72 % |
| 32 | 1 | 79 % |
| 48 | 1 | 81 % |
| 20 | 4 | 80 % |
| 20 | 8 | 81 % |
| 20 | 16 | 82 % |
| 32 | 4 | 81 % |

Evaporation accounts for most of the 12-cell deficit; between 20 and 32 uniform cells the stored heat differs by
only two points of the arc energy, and the rest of the change comes from how the grid resolves the pool.

The speed on the top surface is not converged on any of these grids. The Marangoni layer is thinner than the top
cell, and the largest surface speed at 8 s rises as that cell thins:

| cells across | `top` | top cell | largest surface speed | hottest metal |
|---|---|---|---|---|
| 32 | 1 | 667 µm | 0.13 m/s | 3046 K |
| 48 | 1 | 429 µm | 0.19 m/s | 3136 K |
| 20 | 4 | 268 µm | 0.24 m/s | 3300 K |
| 32 | 4 | 165 µm | 0.34 m/s | 3374 K |
| 20 | 8 | 125 µm | 0.49 m/s | 3473 K |
| 20 | 16 | 65 µm | 0.57 m/s | 3524 K |

The horizontal spacing differs between these runs as well. The hottest metal is always in the top layer and its
temperature rises with the speed. At 20 cells across, the step from a 125 to a 65 µm top cell adds 0.08 m/s
against 0.24 m/s for the step before it, so the surface speed appears to level off near 0.6 m/s on that horizontal
grid. It still rises with time, by about 5 % between 4 and 8 s in the 65 µm run.
Below the top millimetre the largest speed stays between 0.19 and 0.23 m/s.

## Surface flow

```{raw} html
<video src="_static/surface_flow.mp4" autoplay loop muted playsinline width="100%"></video>
```

The same run coloured by flow speed, as the pool deepens and the flow organises into cells under the four arc spots.

## The furnace application

`examples/alloybot/` holds the arc and pool cases of the furnace and a reduced model of the button for design studies
(milliseconds per evaluation, differentiable, with priors on inputs the paper does not give). Its README describes
each file; the interactive AlloyBot calculator and web site live in `alloybot-arc-confinement`.

## Optimisation

Two questions about a button in the four-electrode furnace, answered with the reduced model
(`examples/alloybot/design.py`). It runs cooler than the 3-D model at the hottest spot and is no match for its
temperatures. Neither fit of the anode heat against current, older or newer, is established.

### Which current and arc time melt a button with the least energy?

```bash
python examples/alloybot/schedule.py
```

```{image} _static/alloybot_schedule.webp
:alt: Arc time and electrical energy to melt a 3.4 cm3 button against current, for both heat fits
```

Melted through means a solid skull of 1 mm or less (column with 24 cells; energies are fitted nominal electrical power
at `qa = 1`, `eta = 0.77` times the population arc-time quantile, not quantiles of member energies). For half of the cases
the energy generally falls with the current:

| A per electrode | 80 | 95 | 115 | 135 | 155 |
|---|---|---|---|---|---|
| newer fit (kJ) | 74.7 | 67.7 | 63.8 | 62.6 | 62.3 |
| older fit (kJ) | 59.2 | 55.2 | 53.1 | 52.5 | 52.7 |

From 95 A on these values changed by at most 0.8 % when the time steps were halved or the cells doubled, so the differences between
135 and 155 A are not resolved. At 80 A they changed by up to about 3 % in these checks: the share of cases that melts through hardly rises
with the arc time there, so a small change of the skull moves the arc time by more than a second.

The column takes the contact with the hearth from the melted share of its lowest cell. This sets the thickness of the thin layer
that remains at rest and shifts the heat into the hearth while the base melts ([limits of the pool model](physics/pool.md)). The
time at which the skull reaches 1 mm hardly depends on it. For 64 draws with the newer fit, 96 cells instead of 24 change the
median arc time by 0.1 % at 80 and at 115 A. No draw changes between melting through and not at 115 A, two do at 80 A, and single
arc times change by up to 17 %. This estimates the effect and does not bound it: 96 cells are 0.11 mm high, and the layer that
the law gives at rest is thinner. The older fit, other button sizes and buttons that only just melt through were not tested. The
numbers will be recalculated when the contact is read at the base face.

Nine in ten cases need more current. With the older fit they melt through at 155 A in 7 s with 82 kJ, the lowest energy of the
currents tested and beyond the 115 A where both fits stop.

The script prints "not determined" when fewer than 3 percentage points of the sample melt through beyond the case that sets the
arc time, within the simulated 120 s and unless all melt. With 256 draws a share of 90 % is itself known to 1.9 percentage points
only (one standard deviation). Nine in ten takes 231 of the 256 cases, and the rule removes two results. The energies given here
are estimates without the rule, from different grids and time steps:

- Newer fit at 155 A, the only current at which it reaches nine in ten: 234 cases melt through. The estimates range from 143 to
  214 kJ, and the rule prints none of them.
- Older fit at 115 A: 238 cases melt through, one fewer than the rule asks for. The estimates range from
  102 to 106 kJ, and the rule prints only those with 16 cells, where 241 cases melt.

The cases are draws from the priors of the unknown inputs. Of such draws 85.16 % (218/256) melt this button at 4 x 115 A
within 120 s under the newer fit. The design study behind the furnace web page weights its draws by published observations,
including calibration fact F1 which uses an assumed operating point for this button, so there the weighted share is 99.57 %
(0.99574 across 1706 members in `posterior_samples.json`).

### How does the energy depend on a current that changes in time?

```bash
python examples/alloybot/waveform.py
```

```{image} _static/alloybot_waveform.webp
:alt: Current against time after the search, and the slope of the energy in each current segment with central differences
```

This search found no saving larger than the observed numerical variation. It ends at a constant 115 A, or within 0.4 A of it,
so the nearly flat line on the left is the expected result. The example shows how to set up such a search and how to check its
gradient.

The current has ten equal segments between 80 and 115 A. For each current the script finds the arc time at which half of the
draws melt through (a smoothed share), so all energies are for the same share. A draw can melt through at one arc time and
not at a longer one; the script finds one such time, not always the earliest. The gradient follows that arc time by the
implicit function theorem. At constant 115 A it agrees with central differences in segments 1, 4, 7 and 10 (steps of 0.001 A,
one side just above 115 A) to 1e-6 of its largest entry.

| A per electrode, constant | 80 | 90 | 100 | 110 | 115 |
|---|---|---|---|---|---|
| newer fit (kJ) | 77.0 | 69.7 | 66.4 | 63.6 | 62.8 |
| older fit (kJ) | 66.0 | 57.4 | 55.8 | 53.3 | 52.8 |

Of these currents 115 A needs the least energy under both heat fits. It is also the highest one tried, because both fits stop there;
`schedule.py` goes further and finds slightly lower energies.

- Older fit: every slope asks for more current, and the search ends after zero iterations, at 115 A.
- Newer fit: the slopes of the first six segments ask for less current. One iteration lowers them by up to 0.4 A and saves 0.03 %.
  Without the 0.1 % rule below, the search made 56 evaluations in 30 minutes. Its best current lies between 113.8 and 115 A and
  saves 0.038 %. That search had not converged.

The numerical variation is larger than that. At 115 A, time steps half as long change the energy by 0.5 % (newer) and 0.1 % (older),
and 128 cells instead of 32 change it by 0.5 % (newer) and 0.4 % (older). The search therefore also ends when an iteration lowers
the energy by 0.1 % or less.

The 128-cell runs and the following comparison used time steps four times longer than the script does now. A larger cut, the first
tenth of the arc at 90 A, changed the energy by these amounts against constant 115 A:

| cells | newer fit | older fit |
|---|---|---|
| 24 | -0.19 % | -0.53 % |
| 32 | +0.11 % | -0.11 % |
| 64 | -0.23 % | -0.23 % |
| 128 | -0.18 % | -0.05 % |

The changes are as small as the numerical variation, and one of them has the other sign. The result shows neither that a varying current saves
energy nor that it cannot. It is one local search for each fit, with 32 draws.

The two scripts answer slightly different questions, so their energies differ at 80 A: `schedule.py` counts the draws whose skull
reaches 1 mm, `waveform.py` smooths that limit over 0.15 mm. At 80 A the share hardly rises with the arc time, and the smoothing moves
the arc time: 74.7 against 77.0 kJ for the newer fit, 59.2 against 66.0 kJ for the older one. At 115 A the two agree within 2 %.

`schedule.py` takes 13 minutes on four threads of a shared server and 3 minutes on a recent laptop; `waveform.py` takes about
19 minutes on the server.
