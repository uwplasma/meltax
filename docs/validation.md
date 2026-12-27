# Validation

Each model is compared with published results that it should reproduce. The tables give the present state,
including where the model falls short; the tests in `tests/` check the smaller versions of these cases that run in
seconds.

![Computed against published values for the 200 A arc](_static/validation.webp)

## Free-burning arc, 200 A, 10 mm

`examples/free_arc.toml` against the values computed by Hsu, Etemadi and Pfender (J. Appl. Phys. 54, 1293, 1983,
Table II). The middle column is the example as it stands, with the conducting, thermionically emitting cathode, on
grids of 100, 140 and 200 µm at the tip; the last is the same arc with their prescribed cathode current density
(`cathode = "plane"`) on grids of 50 to 100 µm:

| quantity | Hsu et al. (computed) | conducting cathode | prescribed current density |
|---|---|---|---|
| peak temperature | 21.2 kK | 18.5 to 18.7 kK (−12 %) | 19.9 kK (−6 %) |
| peak speed on the axis | 294 m/s | 282 to 290 m/s (−1 to −4 %) | 171 m/s (−42 %) |
| pressure at the cathode tip | 842 Pa | 760 to 825 Pa (−2 to −10 %) | 438 Pa (−48 %) |
| voltage along the axis | 13.3 V | 11.1 to 11.7 V (−12 to −17 %) | 11.2 V (−16 %) |

With the conducting cathode the jet and the pressure under the tip agree with Hsu et al. to within 10 % on all three
grids; the peak temperature and the voltage stay about 12 % low. Two choices behind these numbers are not fixed by
Hsu et al. and move the result by more than the grid does. The flat end of the cathode is taken as 0.33 mm in radius,
as in Wang et al. (arXiv:2201.05383): a 0.2 mm flat raises the jet to 343 m/s and the pressure to 1090 Pa. The
emitted electrons enter the gas at the gas temperature (`cold_emission = 0`), the sheath that heats them being
unresolved: letting them enter at the surface temperature lowers the jet to 258 m/s. At 100 A and 300 A the same
settings give 104 and 534 m/s, 15.2 and 23.1 kK, and 8.3 and 14.2 V along the axis; these have not yet been set
against Hsu's values.

## Thermionic cathode, 200 A, 5 mm

`examples/thermionic_arc.toml` with a conducting tungsten cathode that emits thermionically, against Lowke, Morrow and
Haidar (J. Phys. D 30, 2033, 1997), who computed a peak jet speed of about 440 m/s: meltax gives 351 to 364 m/s
(−17 to −20 %). The conducting cathode is an option (`cathode = "thermionic"`), not the default.

## Cold anode, 200 A, 5 mm: voltage against the first cell

In equilibrium the cold gas on a cooled anode hardly conducts, so the computed voltage rises as the first cell
gets thinner. Lowke and Tanaka (J. Phys. D 39, 3634, 2006, Table 1) show this for a 200 A arc 5 mm long between a
60° thoriated-tungsten cone and a copper anode, and set that cell near an electron diffusion length, 0.4 mm. The
same arc here, with a 3.2 mm rod, a 60° cone and the thermionic cathode model, in two setups:

| first cell on the anode | Lowke and Tanaka, equilibrium | meltax, setup A | meltax, setup B |
|---|---|---|---|
| 100 µm | 11.4 V | 11.4 V | 10.8 V |
| 200 µm | 10.9 V | 10.9 V | 10.4 V |
| 400 µm | 10.6 V | 10.5 to 10.6 V (425 µm) | 10.2 V |

- **A**: radiation of Menart and Malik, anode at 600 K, 200 µm cells at the cathode tip and across the column.
- **B**: radiation of Evans and Tankin, anode at 300 K, 100 µm cells at the tip and 300 µm across the column, up to 500 µm
  outside, top 10 mm above the tip.

The rise from 400 to 100 µm is 0.8 V in the reference, 0.8 to 0.9 V in A and 0.6 V in B. The voltage itself is uncertain by
about 1 V: with the 200 µm anode cell it lies between 10.1 and 11.1 V depending on these choices, so the 10.9 V of setup A
is not evidence for the model. Changes from setup B at that cell (10.4 V):

| change | voltage |
|---|---|
| radiation of Menart and Malik, and anode at 600 K | 11.1 V |
| 200 µm cells at the tip and across the column, up to 400 µm outside, top 9 mm above the tip | 10.3 V |
| 300 µm cell at the tip | 10.1 to 10.8 V, not steady |
| 50 µm cell at the tip | 10.1 V |
| other heights of the cells along the arc, with the same first cells | 10.1 V |

Their model with electron diffusion gives 9.9, 10.1 and 10.3 V on the same three cells, so it depends on the
cell much less. In an arc case `grid.anode_cell` sets the first cell on the anode; without it the cell can be up to
1.5 `grid.coarse`, and is 0.25 to 0.50 mm in the examples. A cooled anode should keep it between 0.2 and 0.4 mm.

The runs of setup B and of the second table have a fixed length of 2600 updates, without a stop test. Their values are
means over updates 1550 to 2600, in which the voltage moves by up to 0.15 V; over updates 1000 to 1500 they are up to about 0.1 V
different. With the 300 µm cell at the tip the arc has lost its mirror symmetry by then, and the range is given.
Those of setup A are read between 2000 and 2500 updates. By 3000 updates all three states have lost
mirror symmetry: the column leans along a diagonal of the grid, and temperatures at mirror points in the fringe
of the arc differ by several thousand kelvin. With the 100 and 200 µm cells the monitors show it from about
2700 updates, the voltage moving by up to 3 % and the jet speed by up to 13 %. The code before the mean wall
conductivity does the same at the same point. The iteration to a steady state uses a local time step, so this
says the symmetric state is not held by that iteration, not that the arc is unsteady. The same arc on the
graded grid of the examples with a 250 µm first cell (10.8 V there) was marched in real time from its converged
state for 1.4 ms: it settles in the first 0.7 ms, over the remaining 0.7 ms its voltage moves by 4 mV and its jet
by 0.75 m/s, and its mirror asymmetry stays at the 0.001 K it starts with.

## Cathode energy balance, 150 A, 5 mm

Against the balance computed by Tanaka, Terasaki, Ushio and Lowke (Metall. Mater. Trans. A 33, 2043, 2002,
Table II) for a 150 A arc, 5 mm long, from a 3.2 mm rod with a 60° tip. Here the anode is held at a prescribed
temperature profile, 2000 K at the centre, in place of their stainless-steel pool. The last column uses their
choices where meltax has them: 4.52 V in the cooling term (`emission_cooling`), an emission limit with 2.63 V
and 3 A cm⁻² K⁻², and no electron enthalpy flux.

| | Tanaka et al. | meltax default | their settings |
|---|---|---|---|
| thermionic cooling | 678 W | 332 W | 524 W |
| ion heating | 156 W | 352 W | 536 W |
| conducted from the arc | 478 W | 148 W | 171 W |
| tip temperature | 3500 K | 3490 K | 3630 K |
| voltage | 8.1 V | 8.9 V | 9.0 V |

The tip temperature is within 0.3 and 4 %, and the voltage is 9 and 11 % high (theirs is taken from the top of
the cathode to the bottom of the anode). The way the cathode gets its heat is not reproduced. In their balance
the arc conducts three times more heat into the cathode and the ions carry about 10 A (156 W at 15.68 V); here
the ions carry 22 to 34 A and make up the difference. Their current includes an electron diffusion term, which
this model does not have. Their cathode balance is itself out by 77 W, about 11 %.

## Spot weld on 304 stainless steel

`examples/spot_weld.toml`, 100 A, against Zacharia and David (1991), whose model and the measurements of Kraus (1989)
give a pool 5.8 mm wide and 2.4 to 2.6 mm deep. With molecular properties meltax gives, after 5 s:

| top cell | cells across | width | depth |
|---|---|---|---|
| `top = 16` (the example) | 48 | 5.6 mm | 0.82 mm |
| | 64 | 6.6 mm | 0.81 mm |
| `top = 4` | 32 | 5.0 mm | 0.84 mm |
| | 48 | 5.9 mm | 0.65 mm |
| | 64 | 6.6 mm | 0.61 mm |

At 5 s the depth with `top = 16` changed from 0.821 to 0.813 mm between 48 and 64 cells, less than its movement of about 0.1 mm during
the last second; it is about a third of the measured one. The width is not settled. The pool edge sticks near cell faces on both
sides, which are 1.1 mm apart in width on 48 cells and 0.8 mm on 64. The 1 mm between the two grids is about one such step, and the
width is not known better than that. Its closeness to 5.8 mm on 48 cells does not validate it.

With the enhanced viscosity and conductivity that Zacharia and David used (about eight times the molecular values,
standing in for turbulence) meltax gives 5.8 to 6.6 mm and 2.4 to 3.0 mm on 48 cells. The weld time and
heat-flux radius are not given in the paper and are taken from the authors' companion report.

## Melting of tin

`examples/tin_melting.toml`, a side-heated square cavity at Ra 2.5 × 10⁵, against Hannoun, Alexiades and Mai (Numer.
Heat Transfer B 44, 253, 2003): their liquid fraction at 2500 s is about 0.60 (conduction alone gives 0.45);
meltax gives 0.588 on a 50 × 50 grid and 0.599 on 100 × 100.

## Aluminium loss from liquid Ti-6Al-4V (fails)

Siwiec (Arch. Metall. Mater. 57, 951, 2012) held 1 kg of Ti-6Al-4V (5.50 wt.% Al) in a 0.09 m graphite crucible of
a vacuum induction furnace at 1973 K for 600 s at a set system pressure (gas not stated; no argon mentioned). A
well-mixed 0-D melt of the same mass and free area, integrating `metal.evaporation` with the Al activity updated
as Al is lost, gives:

| p (Pa) | measured Al loss, % (Table 3) | measured k_Al, 10⁻⁵ m/s (Table 4) | meltax, film 0.1 mm | film 45 mm (crucible radius) |
|---|---|---|---|---|
| 1000 | 14.41, 14.18 | 1.07, 0.97 | 4.0 | 0.07 |
| 100 | 20.54, 20.36 | 1.54, 1.50 | 5.4 | 0.7 |
| 50 | 21.69, 23.63 | 1.54, 1.75 | 5.4 | 1.3 |
| 10 | 23.27, 24.18 | 1.78, 1.82 | 5.4 | 4.2 |
| 5 | 26.12, 25.81 | 1.88, 1.93 | 5.4 | 5.2 |

(T_gas = 1973 K; meltax columns are Al loss in %.) The free-evaporation bound itself, 6.6 % (k_Al = 0.44 × 10⁻⁵ m/s,
Hertz-Knudsen-Langmuir with γ_Al = 0.044), is below every measurement, so no film thickness fits, and a liquid-side
resistance (the paper puts it below 6 % of the total) can only lower the model further. Matching would need about
five times the Al partial pressure: γ_Al near 0.2, outside the quoted 0.028-0.063, or a surface about 150 K hotter.
The film law also gives a far steeper pressure dependence than the measured factor of two over 5-1000 Pa.

The activity coefficient is the likeliest cause. The evaporation constant that Siwiec tabulates at 1973 K
(1.90 × 10⁻⁵ m/s) corresponds to γ_Al of about 0.17 with the same vapour pressure, while values near 0.03 to 0.06
come from electron-beam melting studies (Isawa et al., ISIJ Int. 32, 607, 1992, and the sources they quote), whose
evaporation constants the present law reproduces to within 8 %. The published values of γ_Al therefore differ by a
factor of four, and the predicted aluminium loss carries that uncertainty until it is calibrated against composition
measured on the melt in question.

## Not yet validated

- The four-electrode furnace: no measured temperatures or pool shapes are published for it. Its geometry is
  estimated from photographs, and its results are predictions. In the arc model its four arcs merge over the
  centre and this merged state is unstable: the departure from four-fold symmetry grows at 3.7 to 4.0 per
  millisecond on grids of 0.3, 0.2 and 0.14 mm, and on the 0.3 mm grid with half the time step, and at about 3 per
  millisecond with the ring turned by 45° on the grid or made 1.5 times wider. The growing mode is a sideways
  displacement of the merged column: a 0.1 % imbalance between two opposite electrodes grows at 3.5 per
  millisecond, and a ten times smaller one reaches each amplitude 0.6 to 0.7 ms later, as exponential growth
  requires; an imbalance that alternates round the ring does not grow: after 4 ms it is no larger than its
  seed, while the displacement grows from round-off in the same runs. Updating the electromagnetic fields five
  times as often gives 4.2 per millisecond. One 115 A arc, on the axis or tilted at its place on the ring, is steady
  for 34 and 16 ms (run before the magnetic field was made mirror symmetric, which a single centred arc does not
  need); two opposite arcs on the same ring keep equal jets to one part in 10⁸ for 7 ms, their voltage still
  drifting by 0.3 V; one column carrying the whole 460 A shows no growth over 2 ms, seven to eight times the
  growth time of the four-arc mode. Two runs were then predicted before they were made, from a proposed
  threshold for the arcs to merge. Four arcs on an 11 mm ring were predicted to stay apart and steady; that
  prediction failed. The arcs moved inward while apart and the departure from symmetry fell from 4.3 × 10⁻³ to
  about 10⁻⁵ and stayed below 10⁻³; they met over the centre near 2.4 ms, and the displacement then grew at about 2.9 per
  millisecond (1, 10 and 50 % at 2.80, 3.30 and 4.45 ms) into the unsteady regime. Two arcs on a 4.5 mm ring
  were predicted to merge; they bridged over the centre, the difference between their jets grew at 0.4 to 0.6
  per millisecond, depending on the fit window (1, 10 and 50 % at 2.53, 6.21 and 10.55 ms), and from 15.7 ms to the end at 21.3 ms they
  held a steady single spot off the axis, with 15.18 and 8.81 V on the two electrodes. A merge threshold with a
  fixed arc length is therefore not supported. Whether a real furnace does the same is not known: no
  published experiment or calculation of a symmetric set of arcs losing its symmetry was found, and effects of
  the model (equilibrium gas at the cold edges, the prescribed cathode current) have not been ruled out. The
  voltage of each electrode sampled at 100 kHz, or fast imaging, would test it. After the symmetry is lost the
  voltage swings and the heating wanders, and the column reaches the side of the box; that regime is not to be relied on.

  With `cathode = "plane"` the current is taken from a disc on the plane through each tip (`cutoff_radius`, 3 mm by
  default), whatever the gas there. In this four-rod field the rim of the disc lies in cold gas at the conductivity
  floor. For floors of 0.1, 1 and 10 S/m, on one stored temperature field with 0.5 mm cells, the voltage of the cell
  with the largest current sink is 16.25, 16.22 and 15.95 V and the current-weighted `volts` 14.47, 14.07 and 13.69 V.
  In coupled runs on 0.75 mm cells, where only differences count, symmetry was lost at all three floors. The sideways
  displacement of the centroid of the electron and conduction heat into the anode, fitted from 0.3 to 3 mm after a
  common developed state, grew 9 and 13 % more slowly at 0.1 and 10 S/m than at 1 S/m, and 12 % faster when no current
  was taken from gas below 100 S/m. From ignition it reached 1 mm at 3.8, 3.1 and 1.1 ms for floors of 0.1, 1 and
  10 S/m; without current in the cold gas the run from ignition diverged.
- The arc-pool coupling has not been compared with a published coupled calculation; its tests check only that
  the exchange conserves current, heat and force, keeps symmetry and settles.
- The free surface is checked against analytic solutions (static shape, standing waves), not yet against a
  measured weld.
- The melted volume of a weld pool can come out too small while the pool grows. For a 304 steel weld at 150 A on 32 cells it was
  14 % below the same model with a tighter velocity solution after 5 s, and 20 to 30 % below at 1, 2 and 4 s. A main cause is
  the pressure stored from the previous step, which acts on faces that the solid closes. A correction is being tested. In the
  100 A weld above (`top = 16`, 48 cells) it raises the melted volume after 5 s by 7 % and changes the depth by less than 1 %.
  The width, read as in the table, goes from 5.6 to 6.4 mm; taken from the melted area of the surface it grows by 4 %. The
  other rows of that table have not been run with it. This shows how much the correction changes, not which value is right: there
  is no reference run at 100 A. The size of the error in other cases is not known.
- Arc gradients are checked against finite differences of the solver itself. That shows they are derivatives
  of the model; their use depends on the accuracy of the model.
- The near-cathode layer (`sheath = true`) is tested for energy conservation across the cathode surface and
  against published curves of the layer model itself (within 5 % of Benilov and Cunha 2002 in their form of the
  equations; the 2005 form used by default gives heat-flux peaks 13 to 24 % lower). It does not yet reproduce the
  200 A, 10 mm arc. On a 0.2 mm grid a uniformly emitting thoriated cathode gives a jet of 145 m/s and 17.2 V
  against 294 m/s and 13.3 V; a tip that emits only above 3323 K gives about 500 m/s and 19 V in a run that had
  not settled. With that tip the arc attaches on the flat end of the cathode, and the jet follows the radius of
  the flat end, which the reference does not give. The rod-to-anode voltage is 4 to 6 V high in every variant.
  In a shorter domain (4 mm gap) the jet of that arc changes by 1 to 3 % with the cooling work function
  (2.6 to 3.5 V, over which the voltage rises by 1.8 V), the grid (0.2 to 0.14 mm), the temperature of the
  holder of a 30 mm rod (300 to 1000 K) and the width of the switch (12.5 to 50 K), and falls from 500 to
  140 m/s as the flat end widens from 0.33 to 0.9 mm. With a cooling work function of 4 V the gas reaches
  30 kK, the end of the argon table, and the run stops. The arc attaches within 0.2 mm of the flat end;
  the activated-cathode model of Javidi Shirvan (PhD thesis, Chalmers University of Technology, 2016,
  Sec. 4.2) attaches over about 23 % of the length of the tip at 200 A, and the photographs it cites show
  about 25 %.
  The default arc cases do not use this option.
- Metal vapour in the arc is not modelled.
