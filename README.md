# AlloyBot furnace model

A physical model of AlloyBot, the four-electrode argon arc-melting furnace for alloy buttons built by the Kube group
([Selvaraj, Boonpetch, Dutta, Pek and Kube, Research Square 2026](https://doi.org/10.21203/rs.3.rs-9761885/v1)). It
couples a 3-D model of the four arcs to a 3-D model of the melting button, with closed-form estimates alongside both,
and states which inputs are published and which are assumed. It is written for the experimentalists who run the
furnace and for readers from plasma physics, welding and fluid mechanics who want to check the physics. Every number
below is quoted from a results file and linked to it. The state on 2026-12-04: the corrected single-arc model is
converged at 50 um and its peak temperature is 5.6 % below Hsu et al. (1983) at 200 A; the four-electrode arc runs are being
debugged; the melt model passes its exact tests and the tin benchmark, fails the spot-weld depth, and is consistent
with the three AlloyBot observations in 1-D; a reduced model ranks the measurements that would pin it down. A
one-screen summary is in [results/STATUS.md](results/STATUS.md).

[![AlloyBot furnace model, presentation movie](docs/media/alloybot_twin_poster.png)](docs/media/alloybot_twin_720p.mp4)

Presentation movie, first cut (86 s; [720p](docs/media/alloybot_twin_720p.mp4), [1080p](docs/media/alloybot_twin_1080p.mp4)).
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
- Reduced model: a 1-D transient enthalpy column of the button heat balance with a convection multiplier fitted to one
  3-D run, about 20 ms per evaluation and differentiable; 11 % rms error in final melt fraction against 18 held-out
  3-D runs. It carries the uncertainty ensemble, the measurement ranking and the operating map
  ([results/design/README.md](results/design/README.md), [validation.md](results/design/validation.md)).

## What the twin currently supports

| Component | Supported | Preliminary | Failed or unresolved |
|---|---|---|---|
| Gas properties | transport within 10 % of Murphy and Arundell to 15 kK; enthalpy is the integral of cp (test) | above 20 kK (no Ar2+) | density, enthalpy and cp not checked against a published table |
| Arc model | Hsu 200 A arc converged at 50 um: peak temperature 5.6 % low | 300 A runs and the 100 A run at 50 um hit the update cap | jet speed and tip pressure 42-48 % below Hsu's calculation (open); four-electrode runs unstable, no corrected furnace fields |
| Pool model | 16 tests pass (Stefan, slot thermocapillary flow, energy, drop shape); tin melting; gradients within 0.22 % of finite differences | furnace runs (driven by pre-fix arc maps) | spot-weld depth 2-6 times too shallow; furnace surface speeds not grid converged |
| Closed forms | Marangoni speed (limit 0.48-0.52 m/s against 0.48 m/s) and one-arc Lorentz speed against the 3-D runs | four-spot Lorentz estimate within 3-17 % | skull estimate low by a factor 2.6-3.8 for the 3.4 cm^3 button |
| AlloyBot observations | 1-D balance with two-state contact passes all three | not checked in 3-D | hot spots above boiling in the 3-D runs (surface-resolution artefact) |
| Reduced model | 11 % rms melt-fraction error on held-out 3-D runs | measurement ranking and settings | cannot discriminate stepped from steady currents |

## Results so far

### Arc benchmarks

The enthalpy table lacked the ionisation energy and the rod field near the tip grew with grid refinement. Both were
fixed on 2026-12-04, and every earlier arc result was moved to
[results/arc/superseded/](results/arc/superseded/README.md) and is not quoted here. The corrected model was run on
Perlmutter at 100, 70 and 50 um near the tip (commit 456d0b3, `scalars` of the JSON files in
[results/arc/perlmutter/](results/arc/perlmutter/)), against Table II of Hsu, Etemadi and Pfender (1983):

| case | grid (um) | T_max (K) | u_max (m/s) | V axis (V) | p_tip (Pa) |
|---|---|---|---|---|---|
| 200 A, 1000 K anode | 100 / 70 / 50 | 19830 / 19793 / 20019 | 161 / 167 / 170 | 12.62 / 12.91 / 13.02 | 396 / 487 / 440 |
| 200 A, measured anode | 50 | 20012 | 170 | 11.15 | 439 |
| Hsu et al., 200 A | | 21200 | 294 | 13.3 | 842 |
| 100 A, measured anode | 50 (update cap reached) | 17100 | 84 | 8.46 | 158 |
| Hsu et al., 100 A | | 18400 | 173 | 11.2 | 410 |
| 300 A, measured anode | 50 (update cap reached) | 21840 | 235 | 13.73 | 769 |
| Hsu et al., 300 A | | 23100 | 395 | 15.2 | 1290 |

At 200 A the peak temperature is 5.6 % below Hsu's and changes by 1 % between grids. The jet speed and the cathode
pressure stay 42-48 % below Hsu's calculation; the cause is open. The 300 A runs and the 100 A run at 50 um hit the update cap before the stop test.

- Mass flow inside 10 kK against Hsu: <!-- PENDING: mass-flow comparison from results/arc (scripts/arc_benchmark.py) --> being recomputed.
- Haddad and Farmer (1984), 200 A, 5 mm gap: <!-- PENDING: Haddad-Farmer isotherm comparison from results/arc/benchmark.md --> being recomputed.
- Lowke, Morrow and Haidar (1997), thermionic cathode: <!-- PENDING: lowke200 runs from results/arc/benchmark.md --> being recomputed.
- Pairs of arcs, 4-30 mm apart, 50-200 A: <!-- PENDING: pair table from results/arc/scaling.md --> being recomputed.
- Four-electrode furnace arcs: the runs are unstable on the current code and are being debugged. No corrected furnace
  arc fields exist. <!-- PENDING: results/arc/furnace.md (scripts/arc_furnace.py) -->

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
cell is refined, and the speed extrapolated to the face falls toward it; the limit is 0.48-0.52 m/s. Within 5 % at the
cell centre needs a 10 um top cell
([results/pool/scaling_report.md](results/pool/scaling_report.md), [HANDOFF](results/pool/HANDOFF.md), topres_*_n32.json).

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

### The AlloyBot observations

Three published facts are used as checks: a Ti-6Al-4V button kept its Al (6.5 wt.% weighed, 6.4 measured), a
25 cm^3 button was made, and Al vapour deposited under the lid in the Ti80Al20 test. Over 144 combinations of anode
heat fraction, argon film and contact conductances, the 1-D sessile-drop balance with Stefan-flow evaporation passes
the first and third in all, and the second only with a solid-contact conductance near 1e3 W/(m^2 K). The
combination consistent with all three is solid contact about 1e3 W/(m^2 K), liquid contact >= 3e4 W/(m^2 K), anode
fraction 0.8-0.88. This supersedes the earlier single-conductance window of 6e3-7.5e3 W/(m^2 K)
([alloybot_checks.md](results/pool/alloybot_checks.md), [HANDOFF](results/pool/HANDOFF.md)). It has not been checked in 3-D.

The 3-D furnace runs put hot spots above the 3585 K boiling point. That is an artefact of the 0.165 mm top cell: the
measured Al retention implies spots no hotter than 2460-2900 K for films of 0.3-3 mm, and the boundary-layer estimate
gives about 2700 K ([HANDOFF](results/pool/HANDOFF.md)).

### Furnace predictions (preliminary)

![Operating map of the reduced model](results/design/operating_map.png)

Reduced model at the median contact conductance of the conditioned ensemble (6e3 W/(m^2 K), one conductance for both
states), four equal electrodes, 120 s: melt-through fraction, peak surface temperature over boiling and Al lost per
melt against button volume and current ([results/design/README.md](results/design/README.md)).

- Largest button fully molten within 120 s at 4 x 115 A: 4.1 cm^3 (16-84 %: 3.7-5.4 cm^3). A full melt of 25 cm^3
  in one pass needs about 500 A (410-560 A) per electrode, so 25 cm^3 is made by remelting with flips
  ([optimise.md](results/design/optimise.md)).
- For 3.4 cm^3 at 4 x 115 A, about 20 s of arc melts the button (probability 0.93) with 10 +- 6 mg of Al lost per melt,
  against about 100 mg at 120 s; the melt fraction is steady after 10-30 s
  ([optimise.md](results/design/optimise.md)).
- Equal, unequal and three-electrode patterns at the same total current give the same mixed fraction for 10 cm^3
  (0.71-0.72); homogenisation per melt is limited by the unmelted skull, not by stirring
  ([optimise.md](results/design/optimise.md)).
- 3-D check of the reduced model, 3.4 cm^3 at h = 5e3 W/(m^2 K): full melt at 7.8 s (reduced model 7.7 s), hearth
  power 3217 W (3137 W) ([confirm.md](results/design/confirm.md)).
- 3-D furnace runs with arc maps, 3.4 cm^3 at h = 1e4 W/(m^2 K): melt fraction 0.934-0.938; 25 cm^3: 12-18 % molten
  after 60 s. Surface tension does 78-91 % of the work on the liquid. These use the pre-fix arc maps (4.65-4.70 kW
  landed) and are to be rerun ([furnace.md](results/pool/furnace.md)).

### Negative and unresolved findings

- Stepping the currents (50/20/30/40 A pattern rotated with periods 0.2, 1 and 5 s) changes the melt fraction by
  less than 0.005. Its effect on mixing is unresolved: the differences between periods are no larger than those from
  the time-step check ([furnace.md](results/pool/furnace.md), [HANDOFF](results/pool/HANDOFF.md)).
  The reduced model has no stepping period, so the twin cannot yet discriminate stepped from steady currents.
  <!-- PENDING: mixing times with the decay-rate mixing metric, results/pool/furnace.md --> Mixing times are being recomputed with a new metric.
- The 25 cm^3 button melts fully in one 2 min pass at 4 x 115 A only if the solid-contact conductance is near
  1e3 W/(m^2 K) and the anode fraction is 0.8 or more; with solid contact >= 3e3 W/(m^2 K) at most 14 % melts
  ([alloybot_checks.md](results/pool/alloybot_checks.md)). The reduced-model ensemble finds the same: 2 of 2048
  members melt it ([results/design/README.md](results/design/README.md)).
- The furnace surface speeds are not grid converged: the top cell of those runs is 4-16 times thicker than the
  10 um needed for 5 % ([README](results/pool/README.md)).
- The flat-surface pool model is outside its validity where the surface nears boiling: recoil pressure exceeds the
  arc pressure above about 2650 K, which covers 30-87 % of the 3.4 cm^3 top in the existing furnace runs
  ([HANDOFF](results/pool/HANDOFF.md), [pool ASSUMPTIONS](results/pool/ASSUMPTIONS.md) item 18).

## What to measure next

The contact conductance carries 72-96 % of the variance of every prediction, so the most useful measurements are
those that fix it. Ranking by expected reduction of the prediction spread (linearised, with the reduced model's own
error added to each measurement's noise; [results/design/measurements.md](results/design/measurements.md)):

| measurement | constrains | std reduction of the predictions |
|---|---|---|
| cooling curve after arc-off, two-colour pyrometer at 10 and 30 s | h (91 %) | 62-87 % |
| skull thickness of sectioned 10 and 25 cm^3 buttons | h, anode heat | 73-86 % |
| mass and Al change per cycle (balance, ICP-OES) | h, film | 63-74 % |
| hearth cooling-water calorimetry | h | 52-74 % |
| arc voltage per electrode | anode share | 0-4 %; fixes the electrical power |
| top-view tracer speed | nothing | 0 % |

A protocol of 3-5 runs (3.4 cm^3 with voltages, water calorimetry and pyrometry logged and the button weighed;
10 cm^3 and 25 cm^3 sectioned; a binary pair at steady and stepped currents) reduces the prediction spread by about
90 % ([results/design/README.md](results/design/README.md)).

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

- The furnace geometry (tilt, tip height, tip circle), rod, gas pressure and arc voltage are not published.
- The contact conductance between button and hearth is the least known input and controls whether the small button
  overheats and whether the large one melts. The reduced model still uses one conductance for solid and liquid contact.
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
time-dependent fields; open, under review) and [#289](https://github.com/uwplasma/ESSOS/pull/289) (chunked Biot-Savart coil sum;
merged), SOLVAX [#244](https://github.com/uwplasma/SOLVAX/pull/244) (checkpoint option for `chunk_map`; open) and
HARTMAX [#364](https://github.com/uwplasma/HARTMAX/pull/364) (free surface with Marangoni stress, driven boundary
current and carried scalar; open). The arc model uses SOLVAX operators.

## Citation and acknowledgements

The experiment, the furnace and every published fact used here are from

> V. Selvaraj, P. Boonpetch, A. Dutta, M. E. Pek and S. A. Kube, AlloyBot: On-Demand Synthesis of Bulk Alloys by
> Automatic Arc-Melting, Research Square preprint (2026), doi:10.21203/rs.3.rs-9761885/v1.

To cite this model, cite the manuscript in [preprint/](preprint/) (R. Jorge, "A physical model of a four-electrode
argon arc furnace for alloy buttons", in preparation) and this repository. Benchmarks are from Hsu, Etemadi and
Pfender, J. Appl. Phys. 54, 1293 (1983); Haddad and Farmer, J. Phys. D 17, 1189 (1984); Lowke, Morrow and Haidar,
J. Phys. D 30, 2033 (1997); Hannoun, Alexiades and Mai, Numer. Heat Transfer B 44, 253 (2003); Zacharia and David
(1991), OSTI 6292869.
