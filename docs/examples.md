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

Melted through means a solid skull of 1 mm or less (16-cell column estimates; energies are fitted nominal electrical power
at `qa = 1`, `eta = 0.77` times the population arc-time quantile, not quantiles of member energies). For half of the cases
the energy hardly changes with current, 65 to 73 kJ with the newer fit and 55 to 60 kJ with the older one from 80 to 155 A.
For nine in ten, energy is lowest among the currents tested at the upper endpoint of 155 A (beyond the 115 A where both fits
stop, and with the newer fit only 155 A reaches 90 %): 141 kJ in 16 s (newer), 85 kJ in 8 s (older).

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

The current has ten equal segments between 80 and 115 A. For each current the script finds the arc time at which half of the
draws melt through (a smoothed share), so all energies are for the same share. A draw can melt through at one arc time and
not at a longer one; the script finds one such time, not always the earliest. The gradient follows that arc time by the
implicit function theorem. At constant 115 A it agrees with central differences
in segments 1, 4, 7 and 10 (steps of 0.001 A, one side just above 115 A) to about 1e-8 of its largest entry.

In this model and this search, 115 A needs the least energy of the constant currents tried, under both heat fits: 65.96 kJ (newer) and 55.71 kJ (older).
From there, a search with all ten segments free ends at 65.93 and 55.70 kJ, 0.046 % and 0.008 % less. It lowers only the first
tenth of the arc. The slopes of most other segments ask for more than 115 A, where both fits stop.

The search is one local search for each fit, with 32 draws and 16 cells. It does not show how much energy a varying current can save.
