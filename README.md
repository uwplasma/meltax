# AlloyBot furnace model

This repository holds a physical model of AlloyBot, the four-electrode argon arc furnace for alloy buttons built by
the Kube group ([Selvaraj, Boonpetch, Dutta, Pek and Kube, Research Square 2026](https://doi.org/10.21203/rs.3.rs-9761885/v1)).
It couples a 3-D model of the four arcs to a 3-D model of the melting button, adds closed-form estimates and a fast
reduced model, and separates the published facts about the furnace from the assumed ones. It is written for the
people who run the furnace and for readers from plasma physics, welding and fluid mechanics who want to check the
physics. Each number below comes from a results file in this repository and links to it. The state of every
component on one screen is in [results/STATUS.md](results/STATUS.md).

[![AlloyBot furnace model, presentation movie](docs/media/alloybot_twin_poster.png)](docs/media/alloybot_twin_720p.mp4)

Presentation movie, second cut (126 s; [720p](docs/media/alloybot_twin_720p.mp4), [1080p](docs/media/alloybot_twin_1080p.mp4)).
It shows the assumed geometry, the four arcs as emitted light with current lines and entrained gas, the
relaxation cycle of the arcs in slow motion with the voltage trace, the mean and fluctuating heat and current
reaching the button, three electrode geometries, the melting button with the forces that stir it, stepped
against steady currents, and the cooling curve after the arcs are switched off. Arc segments are tagged
provisional: they come from time-accurate runs made just before the current arc code and their time-mean
top views show a streak along one diagonal of the square domain that has not been explained. Melt segments are
tagged preliminary. Inputs and commands for each segment: [docs/media/README.md](docs/media/README.md).
<!-- PENDING: re-render the arc segments from the production runs; add the flip-and-remelt segment -->

## The web app

- Web app (public, no login, runs in the browser): <https://rogeriojorge.github.io/alloybot-arc-confinement/>.
  Set the currents, geometry, button and hearth inputs and read the predictions with their ranges; press `P` or
  the Present button for the presentation tour; the Share button copies a link that restores the inputs. It is
  rebuilt and redeployed from this repository on every push to `main` (the build date and commit are shown at
  the bottom of the page; diagnostics at `#diag`). To run it locally, with coarse 3-D runs of your own inputs:
  `python -m alloybot.web`, then open <http://localhost:8765>. Details and remote use: [docs/web.md](docs/web.md).

## The device

The AlloyBot preprint describes the furnace and its operation but gives few dimensions, so most of the geometry is
estimated from its photographs or assumed. The assumed values and the ranges run are in
[results/arc/ASSUMPTIONS.md](results/arc/ASSUMPTIONS.md) and [results/pool/ASSUMPTIONS.md](results/pool/ASSUMPTIONS.md).

| Quantity | Value | Status | Source |
|---|---|---|---|
| Electrodes | 4 tungsten rods, evenly spaced, pointing diagonally down; one TIG supply each | published | Selvaraj et al. |
| Current | up to 115 A per electrode; 4 x 115 A in the vapour-lid test | published | Selvaraj et al. |
| Ti80Al20 vapour-lid test | 5 melts of 2 min at 4 x 115 A; aluminium deposited visibly on the lid and in the exhaust channels | published | Selvaraj et al. Fig. 6 caption |
| Ti-6Al-4V button (Table 2) | 6.5 wt.% Al weighed, 6.4 measured (EDX, +-1 at.%); "no significant evaporative losses" of Al | published | Selvaraj et al. Table 2 |
| Melt history and mass of that Ti-6Al-4V button | 5 melts of 2 min at 4 x 115 A, about 11 g | assumed (not published) | [HANDOFF](results/pool/HANDOFF.md) |
| Unequal-current demonstration | labels 50/20/30/40 A clockwise from top left (Fig. 5(i)); the caption describes a 20 A base with a 50 A peak | published, internally inconsistent | Selvaraj et al. Fig. 5(i) |
| Button volume | 1-5 cm^3 in the basic crucible (3.4 cm^3 shown); 25 cm^3 (about 110 g Ti-6Al-4V) in the large one, stated as the practical limit | published | Selvaraj et al. |
| Hearth, atmosphere | water-cooled copper; argon purified by a heated getter | published | Selvaraj et al. |
| Gas pressure | 1 atm | assumed | [arc ASSUMPTIONS](results/arc/ASSUMPTIONS.md) |
| Rod tilt from vertical | 35 deg (25-45 deg run) | estimated from photographs | [arc ASSUMPTIONS](results/arc/ASSUMPTIONS.md) |
| Radius of the circle of tips | 6 mm | estimated from photographs | [arc ASSUMPTIONS](results/arc/ASSUMPTIONS.md) |
| Tip height above the melt | 5 mm (3-8 mm run) | assumed | [arc ASSUMPTIONS](results/arc/ASSUMPTIONS.md) |
| Where the rod axes meet the melt | on a ring of 2.5 mm radius, so the four arc feet merge | follows from the three rows above | [pool ASSUMPTIONS](results/pool/ASSUMPTIONS.md) item 2 |
| Rod | 3.2 mm diameter, 60 deg cone | assumed | [arc ASSUMPTIONS](results/arc/ASSUMPTIONS.md) |
| Cathode current density | 1.2e8 A/m^2 (Hsu et al. 1983, 200 A) | assumed for these rods | [arc ASSUMPTIONS](results/arc/ASSUMPTIONS.md) |
| Arc voltage | not published | computed by the arc model | [arc README](results/arc/README.md) |
| Button-hearth contact conductance | solid contact about 1e3, liquid contact >= 3e4 W/(m^2 K); 1e4 W/(m^2 K) in most 3-D runs | inferred from the 1-D checks, one of which rests on an assumed melt history | [alloybot_checks.md](results/pool/alloybot_checks.md), [pool ASSUMPTIONS](results/pool/ASSUMPTIONS.md) items 17, 22 |
| Alloy | Ti-6Al-4V, properties with their spread | literature | [results/pool/PROPERTIES.md](results/pool/PROPERTIES.md) |

## How the twin is built

The arc model supplies the heat, current and pressure that reach the button, and the pool model turns them into
melting, flow and evaporation; the closed forms check both, and the reduced model replaces the pool model where
thousands of evaluations are needed.

```mermaid
flowchart LR
    I["Inputs<br/>4 currents, geometry,<br/>button volume, h_contact"] --> A["Arc model<br/>alloybot/arc.py, properties.py<br/>3-D LTE MHD, argon"]
    A --> M["Anode maps<br/>heat flux, current density,<br/>pressure, shear"]
    M --> P["Pool model<br/>alloybot/pool.py, metal.py<br/>melting, Marangoni, Lorentz,<br/>buoyancy, hearth contact"]
    P --> O["Observables<br/>melt fraction, skull, surface T,<br/>speeds, mixing time, Al loss"]
    T["Closed-form estimates<br/>alloybot/theory.py"] -.-> A
    T -.-> P
    I --> R["Reduced model, uncertainty,<br/>measurement ranking<br/>alloybot/design.py"]
    R --> O
    O --> W["Web app<br/>public site, alloybot/web.py"]
```

- Arc: low-Mach LTE equations for mass, momentum, energy, current and vector potential on a graded Cartesian grid,
  with Hsu's prescribed cathode current or a thermionic cathode. Single arcs are solved to a steady state; the
  four-arc furnace is marched in time and reported as time means with rms. Gas properties are compared with Murphy
  and Arundell (1994) in [results/arc/properties.md](results/arc/properties.md).
- Pool: enthalpy-method melting with Darcy damping, Boussinesq flow, Marangoni stress on the top face, the Lorentz
  force of the button current, radiation, Stefan-flow evaporation of Ti and Al through the argon film with the
  surface pinned at boiling, and a contact conductance to the hearth that depends on whether the bottom is solid or
  liquid. The button is a flat-topped cylinder in 3-D and a sessile drop in the 1-D balance.
- Closed forms: column field and radius, pinch pressure, jet speed and thrust, field of N arcs on a ring, Lorentz
  and Marangoni speeds, skull thickness, mixing time, evaporation fluxes. They have no fitted constants.
- Reduced model: a 1-D transient enthalpy column of the button heat balance with the same evaporation and two-state
  contact, and convection as a conductivity multiplier Nu inferred from the observations. It evaluates in about
  20 ms and carries the posterior, the measurement ranking and the operating map
  ([results/design/README.md](results/design/README.md)).

## What the twin shows so far

### The single arc

The corrected arc model was run at 100, 70 and 50 um near the tip and compared with Table II of Hsu, Etemadi and
Pfender (1983). The table gives the finest grid against the reference ([results/arc/benchmark.md](results/arc/benchmark.md)).

| quantity | 100 A | 200 A, measured anode | 200 A, 1000 K anode | 300 A |
|---|---|---|---|---|
| T_max | -7 % | -6 % | -6 % | -5 % |
| u_max | -52 % | -42 % | -42 % | -41 % |
| voltage phi_D | -24 % | -16 % | -2 % | -10 % |
| mass flow inside 10 kK | +12 % | +8 % | -2 % | +5 % |
| tip pressure | -61 % | -48 % | -48 % | -40 % |
| converged | no (50 um at update cap) | yes | yes | no (all grids at update cap) |

Hsu's anode boundary is the measured temperature, so the measured-anode case is the like-for-like comparison, and
its voltage is 16 % low. The 1000 K anode reads 2 % low because its cold anode layer adds 1.9 V, while it puts 80 %
too much current on the anode axis ([results/arc/README.md](results/arc/README.md)). At 200 A the peak temperature
changes by 1 % between grids and the mass flow agrees with Hsu to 8 %. Arc results computed before the 2026-12-04
enthalpy and rod-field fixes are in [results/arc/superseded/](results/arc/superseded/README.md) and are not used.

- Haddad and Farmer (1984), 200 A, 5 mm gap: <!-- PENDING: Haddad-Farmer comparison in results/arc/benchmark.md --> being recomputed.
- Lowke, Morrow and Haidar (1997), thermionic cathode: <!-- PENDING: lowke200 rows in results/arc/benchmark.md --> being recomputed.
- Pairs of arcs, 4-30 mm apart, 50-200 A: <!-- PENDING: pair table from results/arc/scaling.md --> being recomputed.
- Arc closed forms against the arc model: <!-- PENDING: results/arc/scaling.md (scripts/arc_scaling.py) --> being recomputed.

### The four arcs

The four-arc case has no steady state. Marched in time at 4 x 115 A, it settles into a bounded cycle with a period
of 1.8-2.1 ms, and its physical status is provisional ([results/arc/README.md](results/arc/README.md)). The cycle is
not grid converged: the period is 2.07, 1.92 and 1.78 ms at 0.4, 0.25 and 0.2 mm, and the swing of the arc voltage is
7.6-13.5 V in the baseline run but reaches 35.5 V in others ([results/arc/ASSUMPTIONS.md](results/arc/ASSUMPTIONS.md),
Numerics).

- Evidence for a physical mode: period and amplitude do not change with a 1.7 times wider and 1.8 times taller
  domain, inflow at rest, half the time step, fields every 5 instead of 25 steps, or a 1000 K instead of 2500 K
  anode. The pressure on the open faces stays below 30 Pa. The period follows the current (about 1/I, 3.0 ms at
  4 x 80 A) and the gap (steady at 3 mm, 15 ms at 8 mm). It persists from 0.4 to 0.3, 0.25 and 0.2 mm (period 2.07,
  1.92 and 1.78 ms). The symmetric state is unstable, and the broken symmetry takes its orientation from the initial
  perturbation, independent of the mesh.
- Evidence against: the cycle disappears with first-order upwinding, so its existence depends on dissipation; the
  finest furnace grid (0.2 mm) is coarser than the single-arc ladder; rotating the pattern on the mesh changes the
  peak speed by a third at 0.4 mm.
- Deciding runs are the same case at 0.15 and 0.1 mm. If the cycle is physical, each supply's voltage spectrum shows
  a line near 0.5 kHz. That frequency overlaps the harmonics of a mains rectifier, so a line alone does not decide.
  The discriminating tests are a frequency proportional to the current over three or more currents, no line with one
  or two arcs, and phase offsets between the electrodes.

Where the channels are separate, N arcs at the same total current deliver (1/N) cos(tilt) of the vertical gas
thrust of one arc: 0.20 for four arcs at 35 deg. This is a closed-form result; its 3-D test is pending. An earlier
merged-ring value of 0.23 used the wrong ring radius and is withdrawn. <!-- PENDING: 3-D test of the split-arc thrust -->

The furnace production runs are queued on Perlmutter ([results/arc/perlmutter/README.md](results/arc/perlmutter/README.md)).
Until they finish there are no corrected furnace anode maps.
<!-- PENDING: furnace time means per electrode from results/arc/furnace.md (scripts/arc_furnace.py) -->

### The melt

The pool model reproduces its exact solutions and the tin benchmark and fails the spot-weld depth
([results/pool/README.md](results/pool/README.md), [validation.md](results/pool/validation.md)).

| Case | Reference | Result |
|---|---|---|
| Stefan melting front | Neumann solution | 0.05 % error at 80 cells |
| Thermocapillary return flow in a slot | exact slot solution | max error 0.0105 (4 cells deep), 0.0023 (8 cells): order 2.2 |
| Energy conservation | enthalpy change against net power | 0.5 % |
| Tin melting, Ra = 2.5e5 (Hannoun et al. 2003) | liquid fraction about 0.6 at 2500 s | 0.588 (50 cells), 0.599 (100 cells) |
| GTA spot weld on 304 steel, 100 and 150 A (Zacharia and David 1991) | diameter 5.8 and 8.8 mm, depth 2.4 and 4.4 mm | diameter 5.50-8.69 mm (1-36 % off, depending on the assumed heat radius); depth 0.87-1.57 mm |
| Same, sulphur-dependent d gamma/dT (0.022 wt.% S) | as above | depth 0.69 and 0.76 mm |

![Marangoni surface speed against top-cell thickness](docs/media/readme_marangoni_topcell.png)

Under one 230 A arc the surface speed at the top-cell centre rises toward the closed form u_M = 0.48 m/s as the top
cell is refined, and the speed extrapolated to the face falls toward it. The limit is 0.481 m/s, with 0.48-0.52 m/s
across extrapolations; 0.477 m/s is reached at a 2.6 um top cell ([surface_layer.md](results/pool/surface_layer.md),
[README](results/pool/README.md)).

- The Lorentz-driven peak speed of one arc is 0.64-0.70 of u_L = I/(2 pi a) sqrt(mu0/rho) for 140-460 A and current
  radii of 1.5-3.5 mm ([scaling_report.md](results/pool/scaling_report.md)).
- Four arcs at equal total current drive 0.63-0.80 of the speed of one; separate spots would give 0.25. The currents
  merge in the liquid, and the merged-column estimate a/sqrt(a^2 + r_f^2/2) = 0.65-0.89 is within 3-17 % of the runs
  ([lorentz_ring_note.md](results/pool/lorentz_ring_note.md)).
- Lorentz and Marangoni speeds are equal at 531 A per arc. At 115 A per arc the estimates are u_L = 0.160 m/s and
  u_M = 0.343 m/s, so surface tension drives the surface flow in AlloyBot.
- The closed-form skull is 0.21-0.29 mm against 0.76-0.80 mm simulated for 3.4 cm^3 at h = 1e4 W/(m^2 K), and
  7.57-10.39 mm against 10.34-11.12 mm for 25 cm^3.
- Gradients through the pool model agree with central differences to 0.22 % with the surface pinned at boiling and
  0.03 % below it ([HANDOFF](results/pool/HANDOFF.md)).

### Inference and design

The reduced model, conditioned on the published observations, maps how melting depends on button size and current
([results/design/README.md](results/design/README.md)).

![Operating map of the reduced model](results/design/operating_map.png)

The figure shows melt-through fraction, peak surface temperature over boiling and Al lost per melt for four equal
electrodes and 120 s of arc, at the posterior median of the solid-contact conductance. The published facts constrain
the unknowns only weakly. Every parameter set melts the 3.4 cm^3 button at 4 x 115 A, so that observation constrains
nothing. The Al retention of the Ti-6Al-4V button removes weakly stirred members, but only through an assumed melt
history and mass. The 25 cm^3 limit is not used as a constraint; read as a one-pass full melt it would leave 7 of
2048 members. The posterior gives a solid contact of 360 / 1600 / 7600 W/(m^2 K) (5 / 50 / 95 %), leaves the liquid
contact at its prior, and infers Nu = 8.5-29, which no independent measurement checks
([posterior.json](results/design/posterior.json), [results/design/README.md](results/design/README.md)).

- Against 18 3-D runs the reduced model has an rms error of 22 % in final melt fraction, 2300 % in skull thickness and
  28 % in hearth power. Most of it comes from the 4 mm button, which the 3-D model melted at 4400 K under the old
  evaporation law; without it the errors are 11 %, 19 % and 15 % ([model_error.json](results/design/model_error.json)).
- A 3.4 cm^3 button at 4 x 115 A melts through in 6.1 s (16-84 %: 5.1-7.2 s)
  ([predictions.md](results/design/predictions.md)).
- The largest button that melts through in 120 s at 4 x 115 A is 8.4 cm^3 (5.1-11.7 cm^3). A one-pass melt of
  25 cm^3 needs 284 A (211-468 A) per electrode ([optimise.md](results/design/optimise.md)).
- The recommended setting is 4 x 105-115 A for at least 20 s, twice the time to full melt. In the model the Al loss
  is 0-2 mg per melt from 20 to 120 s, so energy, electrode wear and throughput set the arc time, and the model does
  not price them.
- Equal, unequal and three-electrode patterns at the same total current give the same mixed fraction for 10 cm^3
  (0.80-0.82); the unmelted fraction limits homogenisation per melt.
- These numbers assume four separate hot spots and an anode heat fitted to the superseded arc runs. The 3-D runs
  show merged spots, so the reduced model's spot temperature and Al loss are lower bounds for the assumed geometry.

## Open questions and limitations

The main open question is the hot spot on the button. With the surface layer resolved, the hot spot of the 3.4 cm^3
button at 4 x 115 A stays near the 3585 K boiling point: 3502, 3542 and 3547 K at top cells of 165, 40 and 27 um,
while the surface speed rises from 0.36 to 0.65 m/s ([surface_layer.md](results/pool/surface_layer.md)). Whether this
conflicts with the furnace is not established. The bound of 2460-2900 K on the spots
([HANDOFF](results/pool/HANDOFF.md)) follows from the Al retention of the Ti-6Al-4V button only for an assumed melt
history (5 melts of 2 min) and mass (about 11 g), an assumed argon film of 0.3-3 mm, and an EDX accuracy of +-1 at.%,
which allows a loss several times larger than the central value. The Ti80Al20 deposits on the lid show that
aluminium does evaporate at 4 x 115 A. If the conflict is real, the possible causes are:

1. The assumed geometry. The rod axes meet the button 2.5 mm from the centre, so the four feet merge into one spot,
   while the photographs show four separate arcs. Runs with the feet on 4 and 6 mm rings are queued.
2. The flat surface, which has no depression and no recoil. Recoil exceeds the arc pressure above about 2650 K, which
   covers 30-87 % of the 3.4 cm^3 top in the existing furnace runs.
3. The arc power and spot radius, which wait for the corrected furnace anode maps.
4. Turbulent transport in the melt, which the grids do not resolve.

The 1-D sessile-drop balance passes all three AlloyBot checks (Al kept by the Ti-6Al-4V button under the assumed
history, a 25 cm^3 button made, Al vapour under the lid) with solid contact near 1e3 W/(m^2 K) and liquid contact
>= 3e4 W/(m^2 K). It assumes four separate 2.5 mm spots ([alloybot_checks.md](results/pool/alloybot_checks.md)).

Other open results and limitations:

- Jet speed and tip pressure of the single arc stay 40-50 % below Hsu's calculation on converged grids. A radial
  momentum balance places the loss within 0.3 mm of the tip plane, where the current leaves the prescribed profile
  and the pinch vents upward along the cone ([results/arc/README.md](results/arc/README.md)).
- The spot-weld depth is 2-6 times too shallow, and the sulphur-dependent surface tension makes it shallower. The
  weld time and heat radius are assumed; the reference model's enhanced transport and the under-resolved surface
  layer are the remaining suspects ([validation.md](results/pool/validation.md)).
- Stepping the 50/20/30/40 A pattern with periods of 0.2, 1 and 5 s changes the melt fraction by less than 0.005, and
  its effect on mixing is within the numerical scatter ([furnace.md](results/pool/furnace.md)). The reduced model has
  no stepping period, so the twin cannot yet tell stepped from steady currents.
  <!-- PENDING: mixing times with the decay-rate mixing metric, results/pool/furnace.md -->
- The 25 cm^3 button melts through in one 2 min pass at 4 x 115 A only with solid contact near 1e3 W/(m^2 K) and an
  anode heat fraction of 0.8 or more; 7 of 2048 posterior members do so.
- The 3-D furnace melt runs driven by arc maps use the pre-fix maps (3.4 cm^3 melt fraction 0.934-0.938 at
  1e4 W/(m^2 K)) and are to be rerun ([furnace.md](results/pool/furnace.md)).
- The pool model's composition field and flip sequence are coded; their runs are queued.
  <!-- PENDING: flip-sequence results from results/pool/*flip*.json -->
- The arc is in local thermodynamic equilibrium everywhere, including the electrode layers, where it is not. Metal
  vapour is not in the gas properties, and the melt does not act back on the arc.
- Several Ti-6Al-4V properties come from secondary sources ([PROPERTIES.md](results/pool/PROPERTIES.md)).

The full assumption lists are [results/arc/ASSUMPTIONS.md](results/arc/ASSUMPTIONS.md) and
[results/pool/ASSUMPTIONS.md](results/pool/ASSUMPTIONS.md).

## What to measure next

Two facts can be asked of the AlloyBot group before any new run: the melt history (number and length of melts,
currents) and the mass of the Table 2 Ti-6Al-4V button, which decide whether its Al retention constrains the hot
spot, and the real electrode geometry (tilt, tip height, tip circle, where the arcs land), which decides whether the
feet merge.

The reduced model ranks new measurements by how much they would narrow its predictions. The response is strongly
nonlinear (contact switching, boiling pin), so only the order is meaningful
([measurements.md](results/design/measurements.md)):

1. melts to homogeneity of a binary pair, sectioned with EDX after each melt;
2. the cooling curve after arc-off with a two-colour pyrometer, which constrains the solid contact most;
3. mass and Al change per melt (balance, ICP-OES);
4. a pyrometer on the melt during the arc;
5. hearth cooling-water calorimetry during the arc, which constrains the liquid contact most;
6. the voltage of each supply, which also tests the furnace arc cycle at three or more currents and with one or two
   arcs.

The cooling curve and hearth calorimetry together separate the two contact conductances.

## Quick start

These commands were run on 2026-12-04 on macOS (CPU).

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

The production arc cases are in [results/arc/production_cases.txt](results/arc/production_cases.txt), the pool
commands in [results/pool/README.md](results/pool/README.md), and the movie commands in
[docs/media/README.md](docs/media/README.md).

## Running on HPC

Production runs are independent cases, each on one GPU. On NERSC Perlmutter they run one case per A100 through
[scripts/slurm/sweep.sh](scripts/slurm/sweep.sh), which hands each GPU the next unclaimed line of a case list and
resumes a list that hit its time limit. A Hsu 200 A arc at 50 um takes 1930-2720 s on one A100, and the 62-case
production list about 15-25 GPU-hours. One case cannot use more than one GPU, and the four-arc case at 70 um does
not fit in 40 GB. Environment, commands, timings and pitfalls are in [docs/hpc.md](docs/hpc.md).

## Upstream work

Parts of general use went to the uwplasma codes. ESSOS [#289](https://github.com/uwplasma/ESSOS/pull/289) (chunked
Biot-Savart coil sum) is merged. ESSOS [#284](https://github.com/uwplasma/ESSOS/pull/284) (neutral-gas collisions,
differentiable electric and time-dependent fields) is under revision after an independent audit found eight further
defects, and is not ready for re-review. SOLVAX [#244](https://github.com/uwplasma/SOLVAX/pull/244) (checkpoint
option for `chunk_map`) and HARTMAX [#364](https://github.com/uwplasma/HARTMAX/pull/364) (free surface with Marangoni
stress, driven boundary current and carried scalar) have been audited and their fixes are in progress. The arc and
pool models use SOLVAX operators.

## Handoff and manuscript

- Handoff for anyone continuing the work: [handoff/README.md](handoff/README.md).
- Manuscript: [preprint/](preprint/), being rewritten; the PDF there is a draft.
- The scripts at the repository root other than `run_pool.py`, and the directories `figures/` and `movies/`, belong
  to an earlier, withdrawn model of this furnace and are not part of the twin.

## Citation and acknowledgements

The experiment, the furnace and every published fact used here are from

> V. Selvaraj, P. Boonpetch, A. Dutta, M. E. Pek and S. A. Kube, AlloyBot: On-Demand Synthesis of Bulk Alloys by
> Automatic Arc-Melting, Research Square preprint (2026), doi:10.21203/rs.3.rs-9761885/v1.

To cite this model, cite this repository and the manuscript in [preprint/](preprint/) (R. Jorge, "A physical model
of a four-electrode argon arc furnace for alloy buttons", in preparation). The benchmarks are from Hsu, Etemadi and
Pfender, J. Appl. Phys. 54, 1293 (1983); Haddad and Farmer, J. Phys. D 17, 1189 (1984); Lowke, Morrow and Haidar,
J. Phys. D 30, 2033 (1997); Hannoun, Alexiades and Mai, Numer. Heat Transfer B 44, 253 (2003); and Zacharia and
David (1991), OSTI 6292869.
