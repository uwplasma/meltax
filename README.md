# AlloyBot furnace model

A physical model of AlloyBot, the four-electrode argon arc-melting furnace for alloy buttons built by the Kube group
([Selvaraj, Boonpetch, Dutta, Pek and Kube, Research Square 2026](https://doi.org/10.21203/rs.3.rs-9761885/v1)). It
couples a 3-D model of the four arcs to a 3-D model of the melting button, with closed-form estimates alongside both,
and states which inputs are published and which are assumed. It is written for the experimentalists who run the
furnace and for readers from plasma physics, welding and fluid mechanics who want to check the physics. Every number
below is quoted from a results file and linked to it. The state on 2026-12-04: the corrected single-arc model is
grid-converged at 200 A, 6 % cooler than Hsu et al. (1983), with the mass flow 8 % high and the jet speed and tip
pressure 42-48 % low; the four-arc furnace flow is time-accurate and settles into a bounded cycle of about 2 ms,
whose physical status is open; the melt model passes its exact tests and the tin benchmark and fails the spot-weld
depth. The main open question is the hot spot on the button: the 3-D pool runs keep it near the boiling point even
with the surface layer resolved, while AlloyBot's Al retention implies at most 2460-2900 K. A reduced model ranks
the measurements that would settle it. A one-screen summary is in [results/STATUS.md](results/STATUS.md).

[![AlloyBot furnace model, presentation movie](docs/media/alloybot_twin_poster.png)](docs/media/alloybot_twin_720p.mp4)

Presentation movie, first cut (86 s, six segments; [720p](docs/media/alloybot_twin_720p.mp4), [1080p](docs/media/alloybot_twin_1080p.mp4)).
Every simulated panel is tagged preliminary. The arc panels show fields from before the arc stability fix
(e5d964f) that had not converged, including the lopsided anode footprint; a second cut from the time-accurate
runs is being rendered. How each segment is produced: [docs/media/README.md](docs/media/README.md).
<!-- PENDING: replace by cut 2 when rendered -->

- Web app (public, no login, runs in the browser): <https://rogeriojorge.github.io/alloybot-arc-confinement/>.
  Set the currents, geometry, button and hearth inputs and read the predictions with their ranges; press `P` or
  the Present button for the presentation tour; the Share button copies a link that restores the inputs. It is
  rebuilt and redeployed from this repository on every push to `main` (the build date and commit are shown at
  the bottom of the page; diagnostics at `#diag`). To run it locally, with coarse 3-D runs of your own inputs:
  `python -m alloybot.web`, then open <http://localhost:8765>. Details and remote use: [docs/web.md](docs/web.md).
- Manuscript: [preprint/alloybot_arc_mhd_preprint.pdf](preprint/alloybot_arc_mhd_preprint.pdf), source in
  [preprint/](preprint/). Its result sections are stubs marked TODO until the reruns land.
- Handoff for anyone continuing the work: [handoff/README.md](handoff/README.md).

## The device

What the AlloyBot preprint states, and what the twin assumes. Sources: Selvaraj et al. (2026), text and Fig. 5; the
assumed values and their ranges are in [results/arc/ASSUMPTIONS.md](results/arc/ASSUMPTIONS.md) and
[results/pool/ASSUMPTIONS.md](results/pool/ASSUMPTIONS.md).

| Quantity | Value | Status | Source |
|---|---|---|---|
| Electrodes | 4 tungsten rods, evenly spaced, pointing diagonally down; one TIG supply each | published | Selvaraj et al. |
| Current | 4 x 115 A, cycles of 2 min | published | Selvaraj et al. |
| Unequal-current demonstration | labels 50/20/30/40 A clockwise from top left (Fig. 5(i)); the caption describes a 20 A base with a 50 A peak | published, internally inconsistent | Selvaraj et al. Fig. 5(i) |
| Button volume | 1-5 cm^3 in the basic crucible (3.4 cm^3 shown); 25 cm^3 (about 110 g Ti-6Al-4V) in the large one, stated as the practical limit | published | Selvaraj et al. |
| Hearth, atmosphere | water-cooled copper; argon purified by a heated getter | published | Selvaraj et al. |
| Gas pressure | 1 atm | assumed | [arc ASSUMPTIONS](results/arc/ASSUMPTIONS.md) |
| Rod tilt from vertical | 35 deg (25-45 deg run) | estimated from photographs | [arc ASSUMPTIONS](results/arc/ASSUMPTIONS.md) |
| Radius of the circle of tips | 6 mm | estimated from photographs | [arc ASSUMPTIONS](results/arc/ASSUMPTIONS.md) |
| Tip height above the melt | 5 mm (3-8 mm run) | assumed | [arc ASSUMPTIONS](results/arc/ASSUMPTIONS.md) |
| Rod | 3.2 mm diameter, 60 deg cone | assumed | [arc ASSUMPTIONS](results/arc/ASSUMPTIONS.md) |
| Cathode current density | 1.2e8 A/m^2 (Hsu et al. 1983, 200 A) | assumed for these rods | [arc ASSUMPTIONS](results/arc/ASSUMPTIONS.md) |
| Arc voltage | not published | the arc model computes it | [arc README](results/arc/README.md) |
| Button-hearth contact conductance | two-state: solid contact about 1e3, liquid contact >= 3e4 W/(m^2 K) fit the AlloyBot observations; 1e4 W/(m^2 K) is the 3-D baseline | inferred, least known input | [alloybot_checks.md](results/pool/alloybot_checks.md), [pool ASSUMPTIONS](results/pool/ASSUMPTIONS.md) items 17, 22 |
| Alloy | Ti-6Al-4V, properties with their spread | literature | [results/pool/PROPERTIES.md](results/pool/PROPERTIES.md) |

## What the twin is

```mermaid
flowchart LR
    I["Inputs<br/>4 currents, geometry,<br/>button volume, h_contact"] --> A["Arc model<br/>alloybot/arc.py, properties.py<br/>steady 3-D LTE MHD, argon"]
    A --> M["Anode maps<br/>heat flux, current density,<br/>pressure, shear"]
    M --> P["Pool model<br/>alloybot/pool.py, metal.py<br/>melting, Marangoni, Lorentz,<br/>buoyancy, hearth contact"]
    P --> O["Observables<br/>melt fraction, skull, surface T,<br/>speeds, mixing time, Al loss"]
    T["Closed-form estimates<br/>alloybot/theory.py"] -.-> A
    T -.-> P
    I --> R["Reduced model, uncertainty,<br/>measurement ranking<br/>alloybot/design.py"]
    R --> O
    O --> W["Web app<br/>public site, alloybot/web.py"]
```

- Arc: steady low-Mach LTE equations for mass, momentum, energy, current and vector potential on a graded Cartesian
  grid, with Hsu's prescribed cathode current or a thermionic cathode. Inputs and their pages:
  [results/arc/ASSUMPTIONS.md](results/arc/ASSUMPTIONS.md); gas properties against Murphy and Arundell (1994):
  [results/arc/properties.md](results/arc/properties.md).
- Pool: enthalpy-method melting with Darcy damping, Boussinesq flow, Marangoni stress on the top face, Lorentz force
  of the button current, radiation, film-limited evaporation of Ti and Al, contact conductance to the hearth.
  The button is a cylinder in 3-D; the static sessile-drop shape enters the 1-D heat balance.
  [results/pool/ASSUMPTIONS.md](results/pool/ASSUMPTIONS.md).
- Closed forms: column field and radius, pinch pressure, jet speed and thrust, field of N arcs on a ring, Lorentz and
  Marangoni speeds, skull thickness, mixing time, evaporation fluxes. Derived in the manuscript, no fitted constants.
- Reduced model: a 1-D transient enthalpy column of the button heat balance with two contact conductances (solid and
  liquid contact), Stefan-flow evaporation with a boiling pin, and convection as a conductivity multiplier Nu that is
  inferred from the observations, not independently validated. It carries the posterior, the measurement ranking and
  the operating map ([results/design/README.md](results/design/README.md)).

## What the twin currently supports

| Component | Supported | Preliminary | Failed or unresolved |
|---|---|---|---|
| Gas properties | transport within 10 % of Murphy and Arundell to 15 kK; enthalpy is the integral of cp (test) | above 20 kK (no Ar2+) | density, enthalpy and cp not checked against a published table |
| Single arc | Hsu 200 A converged: peak temperature 6 % low, mass flow 8 % high | four ladder runs unconverged (100 A at 50 um, all 300 A) | jet speed and tip pressure 42-48 % below Hsu's calculation; voltage 16 % low like for like |
| Four-arc furnace | time-accurate, reported as time means with rms | bounded cycle of about 2 ms, physical status open; production runs in progress | no corrected furnace anode maps yet |
| Pool model | 20 tests pass; surface-speed limit 0.481 m/s against u_M = 0.48 m/s; tin melting; gradients within 0.22 % of finite differences | composition field and flips coded, runs queued | spot-weld depth 2-6 times too shallow; hot spot near boiling against AlloyBot's Al retention |
| Closed forms | Marangoni speed and one-arc Lorentz speed against the 3-D runs; four-spot Lorentz estimate within 3-17 % | | skull estimate low by a factor 2.6-3.8 for the 3.4 cm^3 button |
| Reduced model | final melt fraction 22 % rms against 18 3-D runs (11 % without the 4 mm button) | posterior, ranking, settings | hot-spot closure assumes separate spots, which the 3-D runs do not show; cannot discriminate stepped from steady currents |

## Results so far

### Arc benchmarks

The enthalpy table lacked the ionisation energy and the rod field near the tip grew with grid refinement. Both were
fixed on 2026-12-04, and every earlier arc result was moved to
[results/arc/superseded/](results/arc/superseded/README.md) and is not quoted here. The corrected model was run on
Perlmutter at 100, 70 and 50 um near the tip against Table II of Hsu, Etemadi and Pfender (1983)
([results/arc/benchmark.md](results/arc/benchmark.md), finest grid against the reference):

| quantity | 100 A | 200 A, measured anode | 200 A, 1000 K anode | 300 A |
|---|---|---|---|---|
| T_max | -7 % | -6 % | -6 % | -5 % |
| u_max | -52 % | -42 % | -42 % | -41 % |
| voltage phi_D | -24 % | -16 % | -2 % | -10 % |
| mass flow inside 10 kK | +12 % | +8 % | -2 % | +5 % |
| tip pressure | -61 % | -48 % | -48 % | -40 % |
| converged | no (50 um at update cap) | yes | yes | no (all grids at update cap) |

Hsu's anode boundary is the measured temperature, so the measured-anode case is the like-for-like one: the voltage is
16 % low there. The 1000 K anode reads 2 % low only because its cold anode layer adds 1.9 V, with 80 % too much current
on the anode axis ([results/arc/README.md](results/arc/README.md)). The jet speed and tip pressure stay 40-50 % low on
converged grids while the mass flow agrees; a radial momentum balance places the loss within 0.3 mm of the tip plane,
where the current leaves the prescribed profile and the pinch vents upward along the cone. The cause is open.

The four-arc furnace case has no steady state and is now marched in time and reported as time means with rms
(commits e5d964f and 19e9f71). It settles into a bounded cycle with a period of about 1.8-2.1 ms. Its status is
provisional ([results/arc/README.md](results/arc/README.md)):

- For a physical mode: period and amplitude do not change with a 1.7 times wider and 1.8 times taller domain, inflow at
  rest, half the time step, fields every 5 instead of 25 steps, or a 1000 K instead of 2500 K anode; the pressure on
  the open faces stays below 30 Pa; the period follows the current (about 1/I, 3.0 ms at 4 x 80 A) and the gap (steady
  at 3 mm, 15 ms at 8 mm), not the box or the step; it survives from 0.4 to 0.3, 0.25 and 0.2 mm (period 2.07, 1.92,
  1.78 ms); the symmetric state is unstable and the broken symmetry takes its orientation from the seed, not the mesh.
- Against: it disappears with first-order upwinding, so its existence depends on dissipation; the finest furnace grid
  (0.2 mm) is coarser than the single-arc ladder; rotating the pattern on the mesh changes the peak speed by a third at
  0.4 mm.
- Deciding runs: the same case at 0.15 and 0.1 mm. If the cycle is physical, it is measurable as a peak near 0.5 kHz
  in the voltage spectrum of each supply.

Production runs (furnace set, 300 A time-accurate ladder, Haddad and Farmer, Lowke, pairs) are queued or running on
Perlmutter ([results/arc/perlmutter/README.md](results/arc/perlmutter/README.md)).

- Haddad and Farmer (1984), 200 A, 5 mm gap: <!-- PENDING: Haddad-Farmer comparison in results/arc/benchmark.md --> being recomputed.
- Lowke, Morrow and Haidar (1997), thermionic cathode: <!-- PENDING: lowke200 rows in results/arc/benchmark.md --> being recomputed.
- Pairs of arcs, 4-30 mm apart, 50-200 A: <!-- PENDING: pair table from results/arc/scaling.md --> being recomputed.
- Furnace time means (anode heat, current, pressure per electrode): <!-- PENDING: results/arc/furnace.md (scripts/arc_furnace.py) --> being computed.

### Pool benchmarks

From [results/pool/README.md](results/pool/README.md) and [results/pool/validation.md](results/pool/validation.md):

| Case | Reference | Result |
|---|---|---|
| Stefan melting front | Neumann solution | 0.05 % error at 80 cells |
| Thermocapillary return flow in a slot | exact slot solution | max error 0.0105 (4 cells deep), 0.0023 (8 cells): order 2.2 |
| Energy conservation | enthalpy change against net power | 0.5 % |
| Tin melting, Ra = 2.5e5 (Hannoun et al. 2003) | liquid fraction about 0.6 at 2500 s | 0.588 (50 cells), 0.599 (100 cells) |
| GTA spot weld on 304 steel, 100 and 150 A (Zacharia and David 1991) | diameter 5.8 and 8.8 mm, depth 2.4 and 4.4 mm | diameter 5.50-8.69 mm (1-36 % off, depending on the assumed heat radius); depth 0.87-1.57 mm: fails |
| Same, with a sulphur-dependent d gamma/dT (0.022 wt.% S) | as above | depth 0.69 and 0.76 mm: worse |

The weld depth failure is not explained. The weld time and heat radius are assumed; the remaining suspects are the
enhanced transport of the reference model and the under-resolved surface layer
([validation.md](results/pool/validation.md), [HANDOFF](results/pool/HANDOFF.md)).

### Scaling laws against the simulations

![Marangoni surface speed against top-cell thickness](docs/media/readme_marangoni_topcell.png)

Under one 230 A arc the surface speed at the top-cell centre rises toward the closed form u_M = 0.48 m/s as the top
cell is refined, and the speed extrapolated to the face falls toward it. With the vertical terms implicit the series
continues to 0.477 m/s at a 2.6 um top cell, with a limit of 0.481 m/s
([results/pool/surface_layer.md](results/pool/surface_layer.md), [HANDOFF](results/pool/HANDOFF.md)).

- Lorentz speed, one arc, 140-460 A, current radius 1.5-3.5 mm: peak speed 0.64-0.70 of
  u_L = I/(2 pi a) sqrt(mu0/rho), grid change under 5 % ([scaling_report.md](results/pool/scaling_report.md)).
- Four arcs against one at equal total current: 0.63-0.80 as fast, not 0.25. The four current spots merge in the
  liquid into one wider column ([lorentz_ring_note.md](results/pool/lorentz_ring_note.md)).
  The merged-column estimate a/sqrt(a^2 + r_f^2/2) gives 0.65-0.89, within 3-17 % of the runs.
- Crossover current where Lorentz and Marangoni speeds are equal: 531 A per arc. At 115 A per arc the estimates are
  u_L = 0.160 m/s and u_M = 0.343 m/s, so surface tension drives the surface flow
  ([scaling_report.md](results/pool/scaling_report.md)).
- Skull thickness k_s((T_m - T_w)/q_b - 1/h): 0.21-0.29 mm against 0.76-0.80 mm simulated for 3.4 cm^3 at
  h = 1e4 W/(m^2 K); 7.57-10.39 mm against 10.34-11.12 mm for 25 cm^3
  ([scaling_report.md](results/pool/scaling_report.md)).
- Arc closed forms against the arc model: <!-- PENDING: results/arc/scaling.md (scripts/arc_scaling.py) --> being recomputed.

### The main open question: the hot spot

With the surface layer resolved, the hot spot of the 3.4 cm^3 button at 4 x 115 A stays near the 3585 K boiling point:
3502, 3542 and 3547 K at top cells of 165, 40 and 27 um, while the surface speed rises from 0.36 to 0.65 m/s
([results/pool/surface_layer.md](results/pool/surface_layer.md)). AlloyBot's Al retention implies spots no hotter than
2460-2900 K ([HANDOFF](results/pool/HANDOFF.md)). The conflict is open. The suspects, in order:

- the assumed geometry: the rod axes meet the button 2.5 mm from the centre, so the four feet merge into one spot,
  while the photographs show four separate arcs (runs with the feet on 4 and 6 mm rings are queued);
- the flat surface, which has no depression and no recoil above about 2650 K;
- the arc power and spot radius, which wait for corrected furnace anode maps;
- turbulent transport in the melt, which the grids do not resolve.

The 1-D sessile-drop balance passes all three AlloyBot observations (Al kept, 25 cm^3 made, Al vapour under the lid)
with a solid-contact conductance near 1e3 W/(m^2 K) and liquid contact >= 3e4 W/(m^2 K)
([alloybot_checks.md](results/pool/alloybot_checks.md)). It assumes four separate 2.5 mm spots, which the 3-D runs
with feet on the 2.5 mm ring do not have, so it does not resolve the conflict.

### Furnace predictions (preliminary)

![Operating map of the reduced model](results/design/operating_map.png)

Reduced model at the posterior median of the solid-contact conductance, four equal electrodes, 120 s: melt-through
fraction, peak surface temperature over boiling, Al lost per melt and time to full melt against button volume and
current ([results/design/README.md](results/design/README.md)). The posterior from AlloyBot's observations gives a
solid contact of 360 / 1600 / 7600 W/(m^2 K) (5 / 50 / 95 %) and leaves the liquid contact at its prior; it infers
Nu = 8.5-29, which no independent measurement checks ([posterior.json](results/design/posterior.json)).

- Model error against 18 3-D runs, including the 4 mm button: final melt fraction 22 % rms, skull 2300 %, hearth power
  28 %. Without the 4 mm button, which the 3-D model melted at 4400 K under the old evaporation law: 11 %, 19 % and
  15 % ([model_error.json](results/design/model_error.json), [results/design/README.md](results/design/README.md)).
- Time to full melt of 3.4 cm^3 at 4 x 115 A: 6.1 s (16-84 %: 5.1-7.2 s) ([predictions.md](results/design/predictions.md)).
- Largest button fully molten within 120 s at 4 x 115 A: 8.4 cm^3 (5.1-11.7 cm^3). A full melt of 25 cm^3 in one pass
  needs 284 A (211-468 A) per electrode ([optimise.md](results/design/optimise.md)).
- Recommendation: 4 x 105-115 A for at least 20 s, twice the time to full melt. Al loss no longer sets it (0-2 mg per
  melt from 20 to 120 s in the model); arc time is set by energy, electrode wear and throughput, which the model does
  not price.
- Current patterns at equal total current give the same mixed fraction for 10 cm^3 (0.80-0.82); homogenisation per
  melt is set by the unmelted fraction ([optimise.md](results/design/optimise.md)).
- These numbers rest on the design hot-spot closure (boundary-layer superheat over separate spots), which the 3-D runs
  contradict, and on anode heat fitted to pre-fix arc runs.
- The 3-D furnace melt runs with arc maps (3.4 cm^3 melt fraction 0.934-0.938 at 1e4 W/(m^2 K)) use the pre-fix arc
  maps and are to be rerun ([furnace.md](results/pool/furnace.md)).

### Negative and unresolved findings

- Stepping the currents (50/20/30/40 A pattern rotated with periods 0.2, 1 and 5 s) changes the melt fraction by
  less than 0.005. Its effect on mixing is unresolved: the differences between periods are no larger than those from
  the time-step check ([furnace.md](results/pool/furnace.md), [HANDOFF](results/pool/HANDOFF.md)).
  The reduced model has no stepping period, so the twin cannot yet discriminate stepped from steady currents.
  <!-- PENDING: mixing times with the decay-rate mixing metric, results/pool/furnace.md --> Mixing times are being recomputed with a new metric.
- The 25 cm^3 button melts fully in one 2 min pass at 4 x 115 A only if the solid-contact conductance is near
  1e3 W/(m^2 K) and the anode fraction is 0.8 or more ([alloybot_checks.md](results/pool/alloybot_checks.md)); in the
  reduced-model posterior 7 of 2048 members melt it ([results/design/README.md](results/design/README.md)).
- The spot-weld depth benchmark still fails; the sulphur-dependent surface tension makes it worse
  ([validation.md](results/pool/validation.md)).
- The pool model's composition field and flip sequence are coded; their runs are queued
  ([HANDOFF](results/pool/HANDOFF.md)). <!-- PENDING: flip-sequence results from results/pool/*flip*.json -->
- The flat-surface pool model is outside its validity where the surface nears boiling: recoil pressure exceeds the
  arc pressure above about 2650 K, which covers 30-87 % of the 3.4 cm^3 top in the existing furnace runs
  ([HANDOFF](results/pool/HANDOFF.md), [pool ASSUMPTIONS](results/pool/ASSUMPTIONS.md) item 18).

## What to measure next

The response of the model is strongly nonlinear (contact switching, boiling pin), so only the order of the ranking is
meaningful, not the percentages ([results/design/measurements.md](results/design/measurements.md),
[README](results/design/README.md)). By mean reduction of the spread of five predictions:

1. melts to homogeneity of a binary pair (sectioned, EDX after each melt);
2. cooling curve after arc-off (two-colour pyrometer), which constrains the solid contact most;
3. mass and Al change per melt (balance, ICP-OES);
4. pyrometer on the melt during the arc;
5. hearth cooling-water calorimetry during the arc, which constrains the liquid contact most;
6. supply voltage per electrode, which also tests the furnace arc cycle (a peak near 0.5 kHz if it is physical).

The cooling curve and hearth calorimetry together separate the two contact conductances. Photographs that fix where
the four arc feet land on the button would test the main suspect of the hot-spot conflict.

## Quick start

The commands below were run on 2026-12-04 on macOS (CPU).

```bash
git clone https://github.com/rogeriojorge/alloybot-arc-confinement && cd alloybot-arc-confinement
pip install -r requirements.txt                            # jax, solvax, scipy, numpy, matplotlib
python -m pytest -q -m "not slow"                          # unit tests, about 20 min on a loaded laptop
python -m alloybot.web instant I1=50 I2=20 I3=30 I4=40 period=1 h_contact=1e4   # closed forms with ranges, JSON, 3 s
python -m alloybot.web                                     # web app on http://localhost:8765/
python -m alloybot.web job n=12 t_melt=6 --out run1        # coarse 3-D melt with Gaussian arc spots, minutes
PYTHONPATH=. python scripts/run_arc.py hsu200 300 200      # coarse Hsu 200 A arc, over 10 min on a laptop
python scripts/design_study.py                             # reduced-model study into results/design, about 30 min
```

The production arc runs are listed in [results/arc/production_cases.txt](results/arc/production_cases.txt) and the
pool commands in [results/pool/README.md](results/pool/README.md) (`python run_pool.py <command>`). The web app is
described in [docs/web.md](docs/web.md).

Presentation movie: <!-- PENDING: command for scripts/make_movie.py --> the script is being written.

## Running on HPC

The production runs are many independent cases, each on one device. On NERSC Perlmutter they run one case per A100
through [scripts/slurm/sweep.sh](scripts/slurm/sweep.sh), which takes a list of cases, gives each GPU the next
unclaimed line and resumes a list that hit its time limit. A Hsu 200 A arc at 50 um takes 1930-2720 s on one A100,
and the 62-case production list about 15-25 GPU-hours. One case cannot use more than one GPU, and the four-electrode
arc at 70 um does not fit in 40 GB. Environment, commands, timings and pitfalls: [docs/hpc.md](docs/hpc.md). To use the
web app from a cluster, tunnel to it over SSH ([docs/web.md](docs/web.md)).

## Limitations and assumptions

- The furnace geometry (tilt, tip height, tip circle), rod, gas pressure and arc voltage are not published. With the
  assumed tilt and gap the four arc feet sit 2.5 mm from the centre and merge on the melt.
- The contact conductance between button and hearth is the least known input and controls whether the small button
  overheats and whether the large one melts. The observations constrain the solid contact, not the liquid contact.
- The arc is in local thermodynamic equilibrium everywhere; the electrode layers, where it is not, are not resolved.
  Metal vapour is not in the gas properties, and the melt does not act back on the arc.
- The arc sees a flat anode at a fixed temperature; the pool model sees a flat-topped cylinder in full contact with
  the hearth. Free-surface deformation under the arc pressure (estimated 0.5 mm) is not modelled.
- Flow in the melt at Reynolds numbers of a few thousand is not fully resolved; flow quantities are reported with
  their grid dependence.
- Several Ti-6Al-4V properties come from secondary sources; the papers that could not be opened are listed in
  [PROPERTIES.md](results/pool/PROPERTIES.md).

Full lists: [results/arc/ASSUMPTIONS.md](results/arc/ASSUMPTIONS.md) and
[results/pool/ASSUMPTIONS.md](results/pool/ASSUMPTIONS.md).

The scripts at the repository root other than `run_pool.py`, and the directories `figures/` and `movies/`, belong to
an earlier model of this furnace that was withdrawn; they are not part of the twin.

## Related upstream work

Pieces of general use were contributed to the uwplasma codes: ESSOS
[#284](https://github.com/uwplasma/ESSOS/pull/284) (neutral-gas collisions, differentiable electric and
time-dependent fields; under revision after an independent audit found eight further defects, not ready for
re-review) and [#289](https://github.com/uwplasma/ESSOS/pull/289) (chunked Biot-Savart coil sum; merged), SOLVAX
[#244](https://github.com/uwplasma/SOLVAX/pull/244) (checkpoint option for `chunk_map`) and HARTMAX
[#364](https://github.com/uwplasma/HARTMAX/pull/364) (free surface with Marangoni stress, driven boundary current and
carried scalar), both audited with fixes in progress. The arc model uses SOLVAX operators.

## Citation and acknowledgements

The experiment, the furnace and every published fact used here are from

> V. Selvaraj, P. Boonpetch, A. Dutta, M. E. Pek and S. A. Kube, AlloyBot: On-Demand Synthesis of Bulk Alloys by
> Automatic Arc-Melting, Research Square preprint (2026), doi:10.21203/rs.3.rs-9761885/v1.

To cite this model, cite the manuscript in [preprint/](preprint/) (R. Jorge, "A physical model of a four-electrode
argon arc furnace for alloy buttons", in preparation) and this repository. Benchmarks are from Hsu, Etemadi and
Pfender, J. Appl. Phys. 54, 1293 (1983); Haddad and Farmer, J. Phys. D 17, 1189 (1984); Lowke, Morrow and Haidar,
J. Phys. D 30, 2033 (1997); Hannoun, Alexiades and Mai, Numer. Heat Transfer B 44, 253 (2003); Zacharia and David
(1991), OSTI 6292869.
