# AlloyBot furnace model

A physical model of AlloyBot, the four-electrode argon arc-melting furnace for alloy buttons built by the Kube group
([Selvaraj, Boonpetch, Dutta, Pek and Kube, Research Square 2026](https://doi.org/10.21203/rs.3.rs-9761885/v1)). It
couples a 3-D model of the four arcs to a 3-D model of the melting button, with closed-form estimates alongside both,
and states which inputs are published and which are assumed. It is written for the experimentalists who run the
furnace and for readers from plasma physics, welding and fluid mechanics who want to check the physics. Every number
below is quoted from a results file and linked to it. The state on 2026-12-04: the arc model was corrected and its
benchmark runs are being recomputed; the melt model is verified against exact solutions, matches the tin-melting
benchmark, fails the spot-weld depth, and its furnace runs are preliminary. A one-screen summary is in [results/STATUS.md](results/STATUS.md).

<!-- PENDING: movie embed. When docs/media/alloybot_twin_720p.mp4 and its poster are on main, replace this comment and the line below with:
[![AlloyBot furnace model, presentation movie](docs/media/alloybot_twin_poster.png)](docs/media/alloybot_twin_720p.mp4)
-->
Presentation movie: being produced.

- Web app: <!-- PENDING: public URL of the static site (docs/web.md) --> public site being prepared; the local
  version runs today (see [Quick start](#quick-start)).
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
| Button-hearth contact conductance | 375-1e4 W/(m^2 K) in the literature found; 3e3 and 1e4 W/(m^2 K) run | assumed, least known input | [pool ASSUMPTIONS](results/pool/ASSUMPTIONS.md) item 5 |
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
    I --> R["Reduced model, uncertainty,<br/>measurement ranking<br/>alloybot/design.py (in progress)"]
    R --> O
    O --> W["Web app<br/>alloybot/web.py, web.html"]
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
- Reduced model and measurement ranking: <!-- PENDING: alloybot/design.py and results/design/ --> being written.

## What the twin currently supports

| Component | Supported | Preliminary | Failed or unresolved |
|---|---|---|---|
| Gas properties | transport within 10 % of Murphy and Arundell to 15 kK; enthalpy is the integral of cp (test) | above 20 kK (no Ar2+) | density, enthalpy and cp not checked against a published table |
| Arc model | field closure and pinch tested against exact results; coarse check of the fixes below | all benchmark and furnace numbers: being recomputed | far field not steady in 4-8 ms pseudo-time on the old runs; local time stepping just added |
| Pool model | Stefan, tin melting, energy conservation; thermocapillary slot flow (order 2.2, test failing on main, being checked) | furnace runs (driven by superseded arc maps) | spot-weld depth 1.9-3.5 times too shallow; furnace surface speeds not grid converged |
| Closed forms | Marangoni speed (limit 0.48-0.52 m/s against 0.48 m/s) and one-arc Lorentz speed against the 3-D runs | four-spot Lorentz estimate (being revised) | skull estimate low by a factor 2.6-3.8 for the 3.4 cm^3 button |
| Furnace predictions | none yet | 3.4 cm^3 melt fraction, 25 cm^3 partial melt | effect of stepping the currents on mixing; 3-D peak surface temperature (above boiling before the new evaporation law) |

## Results so far

### Arc benchmarks

The enthalpy table lacked the ionisation energy and the rod field near the tip grew with grid refinement. Both were
fixed on 2026-12-04, and every earlier arc result was moved to
[results/arc/superseded/](results/arc/superseded/README.md) and is not quoted here. A coarse (0.2 mm) check of the fixes
for Hsu's 200 A arc ([results/arc/README.md](results/arc/README.md), coarse before/after table):

| hsu200, 0.2 mm grid | T_max (kK) | u_max (m/s) | V axis (V) | p_tip (Pa) | p_anode (Pa) | mdot inside 10 kK (mg/s) |
|---|---|---|---|---|---|---|
| model, corrected, Menart emission | 19.24 | 143 | 12.21 | 314 | 192 | 66.8 |
| Hsu et al. (1983) Table II | 21.2 | 294 | 13.3 | 842 | 394 | 68.8 |

Speed and tip pressure are not converged on this grid; they rise with refinement.

- Hsu, Etemadi and Pfender (1983), 100/200/300 A, three grids: <!-- PENDING: Hsu benchmark table from results/arc/benchmark.md (scripts/arc_benchmark.py) --> being recomputed.
- Haddad and Farmer (1984), 200 A, 5 mm gap: <!-- PENDING: Haddad-Farmer isotherm comparison from results/arc/benchmark.md --> being recomputed.
- Lowke, Morrow and Haidar (1997), thermionic cathode: <!-- PENDING: lowke200 runs from results/arc/benchmark.md --> being recomputed.
- Pairs of arcs, 4-30 mm apart, 50-200 A: <!-- PENDING: pair table from results/arc/scaling.md --> being recomputed.

### Pool benchmarks

From [results/pool/README.md](results/pool/README.md) and [results/pool/validation.md](results/pool/validation.md):

| Case | Reference | Result |
|---|---|---|
| Stefan melting front | Neumann solution | 0.05 % error at 80 cells |
| Thermocapillary return flow in a slot | exact slot solution | max error 0.0105 (4 cells deep), 0.0023 (8 cells): order 2.2. Its test fails on the current main and is being checked <!-- PENDING: thermocapillary order after the face-conduction change, tests/test_pool.py --> |
| Energy conservation | enthalpy change against net power | 0.5 % |
| Tin melting, Ra = 2.5e5 (Hannoun et al. 2003) | liquid fraction about 0.6 at 2500 s | 0.588 (50 cells), 0.599 (100 cells) |
| GTA spot weld on 304 steel, 100 and 150 A (Zacharia and David 1991) | diameter 5.8 and 8.8 mm, depth 2.4 and 4.4 mm | diameter 5.50-8.69 mm (1-36 % off, depending on the assumed heat radius); depth 0.87-1.57 mm: fails |

The weld depth failure is not explained; the weld time and heat radius are assumed (validation.md).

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
  <!-- PENDING: corrected four-spot Lorentz estimate from results/pool/lorentz_ring_note.md and scaling_report.md -->
  The estimate for this ratio is being recomputed.
- Crossover current where Lorentz and Marangoni speeds are equal: 531 A per arc. At 115 A per arc the estimates are
  u_L = 0.160 m/s and u_M = 0.343 m/s, so surface tension drives the surface flow
  ([scaling_report.md](results/pool/scaling_report.md)).
- Skull thickness k_s((T_m - T_w)/q_b - 1/h): 0.21-0.29 mm against 0.76-0.80 mm simulated for 3.4 cm^3 at
  h = 1e4 W/(m^2 K); 7.57-10.39 mm against 10.34-11.12 mm for 25 cm^3
  ([scaling_report.md](results/pool/scaling_report.md)).
- Arc closed forms against the arc model: <!-- PENDING: results/arc/scaling.md (scripts/arc_scaling.py) --> being recomputed.

### Furnace predictions (preliminary)

The 3-D furnace runs use anode maps from arc runs made before the 2026-12-04 fixes, so their heat input (4.65-4.70 kW
landed) is not yet the corrected one ([results/pool/furnace.md](results/pool/furnace.md)).

![Contact-conductance window from the sessile-drop heat balance](docs/media/readme_contact_window.png)

The 1-D sessile-drop balance at a 150 deg contact angle and a 1 mm argon film, with Stefan-flow evaporation through
the film. The 3.4 cm^3 button loses no more than the measured Al budget and still melts fully only for h of about
6e3-7.5e3 W/(m^2 K) (shaded); there its Al loss is 0.02-0.09 wt.% per 2 min cycle. The 25 cm^3 button is 5-6 %
molten at h = 3e3 W/(m^2 K) and not molten at 1e4
([results/pool/heat_balance.md](results/pool/heat_balance.md), [HANDOFF](results/pool/HANDOFF.md)). The landed
powers 3.9 and 6.3 kW bound the calorimetric GTA range; 4.7 kW came from the superseded arc maps.

- 3.4 cm^3, 4 x 115 A, h = 1e4 W/(m^2 K): melt fraction 0.934-0.938 (two cathode maps, 32 and 48 cells), skull
  0.76-0.80 mm ([furnace.md](results/pool/furnace.md)).
- 25 cm^3, same arcs: 12-18 % molten after 60 s at h = 3e3-1e4 W/(m^2 K) ([furnace.md](results/pool/furnace.md)).
- Surface tension does 78-91 % of the work on the liquid in the runs driven by arc maps; the Lorentz force at
  most 13 % and the gas shear at most 17 % in magnitude ([furnace.md](results/pool/furnace.md)).
- Peak surface temperature and Al loss: <!-- PENDING: peak T and Al loss with the boiling-limited evaporation law, results/pool/furnace.md --> being recomputed. The earlier runs exceeded the boiling point at the arc spots.
- Furnace arc runs (4 x 115 A, 50/20/30/40 A, one electrode off, 460 A single arc, tilt and gap):
  <!-- PENDING: results/arc/furnace.md (scripts/arc_furnace.py) --> being recomputed.

### Negative and unresolved findings

- Stepping the currents (50/20/30/40 A pattern rotated with periods 0.2, 1 and 5 s) changes the melt fraction by
  less than 0.005. Its effect on mixing is unresolved: the differences between periods are no larger than those from
  the time-step check ([furnace.md](results/pool/furnace.md), [HANDOFF](results/pool/HANDOFF.md)).
  <!-- PENDING: mixing times with the new mixing metric, results/pool/furnace.md --> Mixing times are being recomputed with a new metric.
- No contact conductance in the admissible window melts the 25 cm^3 button fully. In the 1-D balance a full melt
  needs h of about 1e3 W/(m^2 K), where the 3.4 cm^3 button loses more Al than measured
  ([heat_balance.md](results/pool/heat_balance.md)). This matches the published statement that 25 cm^3 is the
  practical limit only if that means one pass does not melt it.
- The furnace surface speeds are not grid converged: the top cell of those runs is 4-16 times thicker than the
  10 um needed for 5 % ([README](results/pool/README.md)).
- Gradients: below boiling, reverse mode, forward mode and central differences agree to 1e-9. Where the surface
  pins at the boiling point the derivative is not defined; there the heat-fraction derivatives differ from central
  differences by 4.6 % (melt fraction) and 12 % (enthalpy), while the contact-conductance ones agree to 1e-4
  ([HANDOFF](results/pool/HANDOFF.md)).

## What to measure next

<!-- PENDING: ranked measurement list from results/design/ (alloybot/design.py) -->
Being computed by the reduced model. The inputs the results depend on most, without a ranking yet, are listed in
the manuscript, Sec. "Limitations": arc voltage per supply, hearth water flow and temperature rise, electrode
geometry and chamber pressure, cathode tip images, and surface imaging of the melt.

## Quick start

The commands below were run on 2026-12-04 on macOS (CPU).

```bash
git clone https://github.com/rogeriojorge/alloybot-arc-confinement && cd alloybot-arc-confinement
pip install -r requirements.txt                            # jax, solvax, scipy, numpy, matplotlib
python -m pytest -q -m "not slow"                          # unit tests, about 20 min on a loaded laptop
python -m alloybot.web instant I1=50 I2=20 I3=30 I4=40 period=1 h_contact=1e4   # closed forms with ranges, JSON, 3 s
python -m alloybot.web                                     # web app on http://localhost:8765/
python -m alloybot.web job n=12 t_melt=6 --out run1        # coarse 3-D melt with Gaussian arc spots, minutes
PYTHONPATH=. python scripts/run_arc.py hsu200 300 200      # coarse Hsu 200 A arc, over 10 min; writes results/arc/hsu200_300um.*
```

The production arc runs are listed in [results/arc/production_cases.txt](results/arc/production_cases.txt) and the
pool commands in [results/pool/README.md](results/pool/README.md) (`python run_pool.py <command>`). The web app is
described in [docs/web.md](docs/web.md).

Presentation movie: <!-- PENDING: command for scripts/make_movie.py --> the script is being written.

## Running on HPC

<!-- PENDING: summary of docs/hpc.md and scripts/slurm/ -->
The production arc runs need 50-100 um cells near the tips and are being moved to Perlmutter. Instructions are being
written in docs/hpc.md. To use the web app from a cluster or workstation, tunnel to it over SSH as described in
[docs/web.md](docs/web.md).

## Limitations and assumptions

- The furnace geometry (tilt, tip height, tip circle), rod, gas pressure and arc voltage are not published.
- The contact conductance between button and hearth is the least known input and controls whether the small button
  boils and whether the large one melts.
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
time-dependent fields; open) and [#289](https://github.com/uwplasma/ESSOS/pull/289) (chunked Biot-Savart coil sum;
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
