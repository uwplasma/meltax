# AlloyBot furnace model: the arcs and the melt of a four-electrode arc furnace

This repository is a physical model of AlloyBot, the four-electrode argon arc furnace for alloy buttons built by the
Kube group ([Selvaraj, Boonpetch, Dutta, Pek and Kube, Research Square 2026](https://doi.org/10.21203/rs.3.rs-9761885/v1)).
It couples a 3-D model of the four arcs to a 3-D model of the melting button, checks both against closed-form
estimates, and carries the uncertain inputs through a fast reduced model calibrated on published observations
together with an assumed melting history. It finds that splitting the current among four arcs cuts the gas thrust on
the melt to at most 0.20 of one arc of the same total current. The time-averaged downward momentum flux of four arcs over that of one 460 A
arc is 0.24, 0.42 and 1.27 at 25, 50 and 75 % of the tip height on the 0.2 mm grid and 0.03, 0.09 and 0.28 on the 0.14 mm
grid. The ratios change several-fold with the grid, so the simulations neither confirm nor refute the bound. The stirring of the liquid falls only to 0.63-0.80, because the four currents merge in the melt. With
molecular transport, the computed melt surface approaches boiling, and the solid skull limits homogenisation and button
size more than stirring does. Neither the resolved flow nor a standard eddy-viscosity closure supplies the 8-9 times
transport that the weld match needs. The hearth contact and the anode heat are the inputs that a few device measurements would
fix. The four-arc flow does not reach a steady state in the simulations; its dominant period is 1.67 ms at 0.2 mm and
1.64 ms at 0.14 mm, and it varies as the inverse of the current.
Each number below links to the results file it comes from; the state of every component is in
[results/STATUS.md](results/STATUS.md), and the paper is [preprint/alloybot_arc_mhd_preprint.pdf](preprint/alloybot_arc_mhd_preprint.pdf).

[![AlloyBot model, presentation film](docs/media/alloybot_twin_poster.png)](docs/media/alloybot_twin_720p.mp4)

The film ([720p](docs/media/alloybot_twin_720p.mp4), [1080p](docs/media/alloybot_twin_1080p.mp4)) walks through the
assumed geometry, the four arcs as emitted light with current lines and entrained gas, one cycle of the unsteady arcs
in slow motion with the voltage trace, the mean and fluctuating heat and current reaching the button, three electrode
geometries, the melting button with the forces that stir it, stepped against steady currents, and the cooling curve
after the arcs are switched off. Inputs and commands for each segment: [docs/media/README.md](docs/media/README.md).

## The web app

<https://rogeriojorge.github.io/alloybot-arc-confinement/> runs the reduced model in the browser, with no login. A
visitor sets the four currents, the geometry, the button and the hearth inputs and reads the predictions with their
ranges; `P` or the Present button starts a guided tour, and Share copies a link that restores the inputs. The page is
rebuilt from this repository on every push to `main`. To run it locally, with coarse 3-D runs of your own inputs:
`python -m alloybot.web`, then open <http://localhost:8765>. Details: [docs/web.md](docs/web.md).

## The device

The AlloyBot preprint describes the furnace and its operation but gives few dimensions, so the electrode tilt and
tip circle are estimated from its photographs and the other dimensions are assumed. The assumed values and the ranges run are in
[results/arc/ASSUMPTIONS.md](results/arc/ASSUMPTIONS.md) and [results/pool/ASSUMPTIONS.md](results/pool/ASSUMPTIONS.md).

| Quantity | Value | Basis | Source |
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

## How the model is built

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

## Results

### 1. The arcs

| Benchmark | Measured or computed | Model | Outcome |
|---|---|---|---|
| Hsu et al. (1983), 200 A, peak temperature and mass flow | Table II | -6 % and +8 % | agrees |
| Same, jet speed and tip pressure | Table II | 42-48 % low | does not agree |
| Haddad and Farmer (1984), isotherm radii 2.5 mm below the tip, 10-14 kK | 1.38-3.45 mm | within 0.1-0.3 mm | agrees |
| Same, axis temperature near the tip | 22 kK at 0.84 mm | 18.7 kK; 3-4 kK too cold | does not agree |
| Tsai and Eagar (1985), anode heat-flux sigma, 100-280 A | 1.7-3.6 mm | 0.9-2.7 mm (25-55 % narrow; 10-55 % across width definitions) | does not agree |
| Lin and Eagar (1986), centre arc pressure, 100 / 200 / 300 A | 178 / 926 / 1449 Pa | 73 / 279 / 588 Pa (60-70 % low) | does not agree |

The single arc gets temperatures and mass flow right and the jet momentum about half
([benchmark.md](results/arc/benchmark.md), [arc README](results/arc/README.md)). The four furnace arcs at 4 x 115 A
do not reach a steady state in the simulations: three electrodes run at 22.1-22.6 V with an rms swing of 8.2-8.6 V and the fourth at
10.5 +- 1.3 V, and the dominant period, 1.68 ms on the 0.2 mm grid, ranges from 1.5 to 2.2 ms in the shorter records from 0.4
to 0.1 mm ([furnace.md](results/arc/furnace.md)). The period over a 45 ms record at 0.2 mm is
1.67 +- 0.04 ms on three electrodes (about 27 cycles) and the fourth has no regular cycle; the run reached Mach 1.3 at the open
top face after 52.9 ms. At 0.14 mm the period is 1.64 +- 0.03 ms on three electrodes in a 30 ms record, and the voltage mean over
the four electrodes is 20.2 V on both grids. At 4 x 80 A the period is 2.34 ms (22 cycles) and at 4 x 150 A about 1.19 ms
(19 ms record), so period times current is constant within 7 %; with the minmod advection limiter the period at 0.2 mm is 1.73 ms
([arc README](results/arc/README.md)). A run at 0.1 mm has not finished. Where the channels are separate, four arcs at 35 deg deliver at most 0.20 of the vertical gas thrust
of one arc of the same total current. The time-averaged downward momentum flux of the four arcs over that of one 460 A arc
is 0.24 / 0.42 / 1.27 at 25 / 50 / 75 % of the tip height on the 0.2 mm grid and 0.03 / 0.09 / 0.28 on the 0.14 mm grid.
The ratios change several-fold with the grid, so the simulations neither confirm nor refute the bound. Counting the tip-plane
current through the top face of the first cell (`Arc.plane_face`, not the default) raises the tip pressure from 487 to
556 Pa and the jet speed from 167 to 178 m/s at 200 A; the deficit against Hsu remains 36-45 % and is not explained. A
Bennett-pinch test reproduces the analytic pressure within 2 %. The anode heat-flux width is set by the spread of the
current at the anode (arc README).

### 2. What reaches the melt

| Quantity, 4 x 115 A, 0.2 mm grid | Value |
|---|---|
| Heat to the anode plane | 6.5 kW: electron 3.1, conduction 1.2, radiation 2.2 kW |
| Inside the 9.5 mm button | 79 % of the heat, 95 % of the current |
| Anode heat per ampere, fit to five runs | q(I) = 12.75 V (I/115 A)^0.26 (gap/5 mm)^0.08, 9 % rms ([arc_fit.md](results/design/arc_fit.md)) |

With the assumed geometry the rod axes meet the melt on a 2.5 mm ring, so the four heat spots merge into one. Stepped
20/50/40/30 A currents give a nearly steady flow and 1.34 kW; at an 8 mm gap only 37 % of the current enters the
button ([furnace.md](results/arc/furnace.md)). These maps inherit the narrow heat flux of the arc model.

### 3. The melt

![Marangoni surface speed against top-cell thickness](docs/media/readme_marangoni_topcell.png)

The pool model reproduces its exact solutions (Stefan front to 0.05 %, thermocapillary slot flow at second order,
energy to 0.5 %) and the tin-melting benchmark (0.588-0.599 against 0.6), and the surface speed converges to the
closed form 0.48 m/s as the top cell is refined (figure; [surface_layer.md](results/pool/surface_layer.md),
[validation.md](results/pool/validation.md)). Four arcs drive the liquid at 0.63-0.80 of the speed of one of the same
total current, within 3-17 % of the merged-column estimate a/sqrt(a^2 + r_f^2/2), which gives 0.65-0.89 for a = 1.5-3.5 mm
([lorentz_ring_note.md](results/pool/lorentz_ring_note.md)). With molecular transport, the hot spot of a 3.4 cm^3 button
sits near the 3585 K boiling point (3581 K); moving the feet to 4 and 6 mm rings lowers it to 3232 and 2997 K but leaves the Al loss at
0.15-0.21 wt.% per 2-min melt, while 3 and 9 times molecular transport bring it to 0.03 and 0.004 wt.%
([foot_ring.md](results/pool/foot_ring.md)), as does doubling the heat-spot width (0.032 wt.%). At 0.75 of the arc power
the hot spot is 3420 K and the loss 0.095 wt.% per 2-min melt. Resolved flow from 32 to 96 cells is close to steady (hot spot 3579 / 3528 / 3504 / 3490 K at 32 / 48 / 64 / 96 cells, 6-18 K rms;
resolved turbulent diffusivity 0.7-1.0 % of molecular), and the WALE closure changes the hot spot by 4 K or less (3578 K at 32 cells, 3524 K at 48 cells; weld depths
1.10 / 1.92 mm without sulphur, equal to molecular) ([turbulence.md](results/pool/turbulence.md)). A tantalum cube at the bottom is 90 %
dissolved after 16 s against an 18.5 s mass-transfer estimate. The arc pressure alone depresses the free surface by 10 % of
the pool depth; recoil near boiling depresses it by more than the depth, so the flat-surface model fails wherever the surface
nears boiling ([depression.json](results/pool/depression.json)). One flip homogenises a 3.4 cm^3 Ti-Nb button (composition sd 0.053 to
0.001), 10 cm^3 needs four 60 s melts ([remelt.md](results/pool/remelt.md)), and a 25 cm^3 button is 0.33 molten after
120 s with the hearth taking 3.0 of 4.0 kW ([two_state.md](results/pool/two_state.md)).

### 4. Calibration and design

![Operating map of the reduced model](results/design/operating_map.png)

The reduced model, conditioned on the published observations, gives the melt-through fraction, the peak surface
temperature and the Al loss over button size and current (figure; [results/design/README.md](results/design/README.md)).
The observations constrain only the solid contact conductance (350 / 1400 / 6500 W/(m^2 K) at 5 / 50 / 95 %) and infer
Nu = 4.8 / 14 / 28; a 3.4 cm^3 button at 4 x 115 A melts through in 7.5 s (5.4-10.2 s, 16-84 %), and the largest button
that melts through in 120 s is 9.3 cm^3 (5.6-14.2 cm^3, 16-84 %); a 25 cm^3 button does not melt through in 2 min at
4 x 115 A (3-D: melt fraction 0.33 at 120 s) ([predictions.md](results/design/predictions.md),
[optimise.md](results/design/optimise.md)). Against 30 3-D runs it has an rms error of 26 % in final melt fraction;
with the two-state contact its 1-D column underestimates the hearth power by 80-90 % and melts 0.63 of a 25 cm^3
button where the 3-D run melts 0.33 ([model_error.json](results/design/model_error.json),
[validation.md](results/design/validation.md)).

## Accuracy and limits of the model

- Arc benchmarks: peak temperature, outer isotherm radii and mass flow are reproduced; jet momentum is about half the
  computed reference, the anode heat-flux width 10-55 % narrower (25-55 % for the Gaussian fit) and the arc pressure 60-70 % lower than measured, and
  the axis is 3-4 kK too cold near the tip. Anode maps and gas thrust are therefore the least reliable outputs.
- The gas-thrust bound (1/N) cos(tilt) = 0.20 is neither confirmed nor refuted by the 3-D simulations (time-averaged ratios 0.24 / 0.42 /
  1.27 at 0.2 mm, 0.03 / 0.09 / 0.28 at 0.14 mm), and the closed-form estimate of how far neighbouring arcs bend fails for simulated pairs
  ([scaling.md](results/arc/scaling.md)). The property table has no Ar2+ and is invalid above about 22 kK (Ar2+ is 7 % of Ar+ there); the peak
  temperature of the four-arc run exceeds 20 kK in 28 % of its samples.
- The four-arc flow does not reach a steady state in the simulations; its dominant period is 1.67 ms at 0.2 mm
  and 1.64 ms at 0.14 mm (a 0.1 mm record is not finished), 2.34 / 1.67 / about 1.19 ms at 80 / 115 / 150 A, and the cycle disappears with first-order upwinding;
  the downward momentum flux ratios of these records differ by up to a factor of 8 between grids and currents.
- Melt benchmark, spot welds on 304 steel: the melt model matches the measured weld depths only with the effective transport (8-9 times molecular) that its authors fitted for that steel; with molecular transport the depth is 47-83 % too shallow (k 155 W/(m K), mu 0.05 Pa s; depth 2.44 and 2.98 mm against
  2.4 mm at 100 A, 4.06 and 4.49 mm against 4.4 mm at 150 A; molecular variants 0.69-1.92 mm deep;
  [validation.md](results/pool/validation.md)). For Ti-6Al-4V the enhancement is a sensitivity: neither the resolved flow nor WALE supplies it, and the weld match at 9 times is the authors' fitted value.
- The hot spot is as sensitive to the anode heat-flux width as to transport: doubling the Gaussian width at molecular
  transport gives 2895 K, 13 % of the top above 2650 K and 0.032 wt.% Al per 2-min melt instead of 0.21
  ([foot_ring.md](results/pool/foot_ring.md)), and the arc model's width is 10-55 % narrower than measured.
- Assumed inputs: electrode tilt, tip circle (from photographs), tip height (assumed), 1 atm, rod size and cathode current
  density, and the melt history and mass of the Ti-6Al-4V button. Whether the computed Al loss conflicts with the
  device depends on that history.
- Not modelled: metal vapour in the arc, the return current through the hearth, electrode layers outside LTE, surface
  deformation, and back-coupling of the melt to the arc. A 10 cm^3
  two-state button and dense pieces other than one tantalum cube were not simulated.
- The reduced model's Nusselt number absorbs model discrepancy and is not independently measured; its spot
  temperature and Al loss assume four separate spots and are lower bounds for the assumed geometry.

Full lists: [results/arc/ASSUMPTIONS.md](results/arc/ASSUMPTIONS.md), [results/pool/ASSUMPTIONS.md](results/pool/ASSUMPTIONS.md).

## What to measure on the device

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

## Related upstream work

Parts of general use went to the uwplasma codes. ESSOS [#289](https://github.com/uwplasma/ESSOS/pull/289) (chunked
Biot-Savart coil sum) and SOLVAX [#244](https://github.com/uwplasma/SOLVAX/pull/244) (checkpoint option for
`chunk_map`) are merged. ESSOS [#284](https://github.com/uwplasma/ESSOS/pull/284) (neutral-gas collisions,
differentiable electric and time-dependent fields) is open with review requested. HARTMAX
[#364](https://github.com/uwplasma/HARTMAX/pull/364) (free surface with Marangoni stress, driven boundary current and
carried scalar) is open. The arc and pool models use SOLVAX operators.

The scripts at the repository root other than `run_pool.py`, and the directories `figures/` and `movies/`, belong to
an earlier, withdrawn model of this furnace and are not part of this model. Notes for anyone continuing the work are in
[handoff/README.md](handoff/README.md).

## How to cite

The experiment, the furnace and every published fact used here are from

> V. Selvaraj, P. Boonpetch, A. Dutta, M. E. Pek and S. A. Kube, AlloyBot: On-Demand Synthesis of Bulk Alloys by
> Automatic Arc-Melting, Research Square preprint (2026), doi:10.21203/rs.3.rs-9761885/v1.

To cite this model, cite this repository and R. Jorge, "What splitting the current among interacting thermal arcs
changes in the gas and in the melt: a four-electrode alloy furnace" ([preprint/](preprint/)). The benchmarks are from
Hsu, Etemadi and Pfender, J. Appl. Phys. 54, 1293 (1983); Haddad and Farmer, J. Phys. D 17, 1189 (1984); Tsai and
Eagar, Metall. Trans. B 16, 841 (1985); Lin and Eagar, Metall. Trans. B 17, 601 (1986); Lowke, Morrow and Haidar,
J. Phys. D 30, 2033 (1997); Hannoun, Alexiades and Mai, Numer. Heat Transfer B 44, 253 (2003); and Zacharia and David
(1991), OSTI 6292869.
