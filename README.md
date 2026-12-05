# AlloyBot: a physical model of a four-electrode arc furnace

This repository holds a physical model of AlloyBot, the four-electrode argon arc furnace for alloy buttons built by
the Kube group ([Selvaraj, Boonpetch, Dutta, Pek and Kube, Research Square 2026](https://doi.org/10.21203/rs.3.rs-9761885/v1)).
It couples a 3-D model of the four arcs to a 3-D model of the melting button, adds closed-form estimates and a fast
reduced model, and separates the published facts about the furnace from the assumed ones. It is written for the
people who run the furnace and for readers from plasma physics, welding and fluid mechanics who want to check the
physics. Each number below comes from a results file in this repository and links to it. The state of every
component on one screen is in [results/STATUS.md](results/STATUS.md).

[![AlloyBot model, presentation movie](docs/media/alloybot_twin_poster.png)](docs/media/alloybot_twin_720p.mp4)

Presentation movie, second cut (126 s; [720p](docs/media/alloybot_twin_720p.mp4), [1080p](docs/media/alloybot_twin_1080p.mp4)).
It shows the assumed geometry, the four arcs as emitted light with current lines and entrained gas, the
relaxation cycle of the arcs in slow motion with the voltage trace, the mean and fluctuating heat and current
reaching the button, three electrode geometries, the melting button with the forces that stir it, stepped
against steady currents, and the cooling curve after the arcs are switched off. Arc segments are tagged
provisional: they come from time-accurate runs made just before the current arc code and their time-mean
top views show a streak along one diagonal of the square domain that has not been explained. Melt segments are
tagged preliminary. The arc segments have not been re-rendered from the production runs, and the movie has no
flip-and-remelt segment. Inputs and commands for each segment: [docs/media/README.md](docs/media/README.md).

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

## What the model shows so far

### The single arc

The corrected arc model was run at 100, 70 and 50 um near the tip and compared with Table II of Hsu, Etemadi and
Pfender (1983). The table gives the finest grid against the reference ([results/arc/benchmark.md](results/arc/benchmark.md)).

| quantity | 100 A | 200 A, measured anode | 200 A, 1000 K anode | 300 A, pseudo-time |
|---|---|---|---|---|
| T_max | -7 % | -6 % | -6 % | -5 % |
| u_max | -52 % | -42 % | -42 % | -41 % |
| voltage phi_D | -24 % | -16 % | -2 % | -10 % |
| mass flow inside 10 kK | +12 % | +8 % | -2 % | +5 % |
| tip pressure | -61 % | -48 % | -48 % | -40 % |
| converged | no (50 um at update cap) | yes | yes | no (all grids at update cap) |

Marched in time, the 300 A case is steady: 13.06 / 13.39 / 13.54 V at 100 / 70 / 50 um (Richardson limit 13.65 V,
-10 %) and u_max 37 % low. Hsu's anode boundary is the measured temperature, so the measured-anode case is the like-for-like comparison, and
its voltage is 16 % low. The 1000 K anode reads 2 % low because its cold anode layer adds 1.9 V, while it puts 80 %
too much current on the anode axis ([results/arc/README.md](results/arc/README.md)). At 200 A the peak temperature
changes by 1 % between grids and the mass flow agrees with Hsu to 8 %. Arc results computed before the 2026-12-04
enthalpy and rod-field fixes are in [results/arc/superseded/](results/arc/superseded/README.md) and are not used.

Against measurements the arc model does not meet the benchmarks ([results/arc/benchmark.md](results/arc/benchmark.md),
[results/arc/README.md](results/arc/README.md)):

| Benchmark | Measured or computed | Model | Verdict |
|---|---|---|---|
| Haddad and Farmer (1984), 200 A, 5 mm, axis temperature | 22 kK at 0.84 mm below the tip | 18.7 kK there; 3-4 kK too cold near the tip | fails |
| Same, isotherm radii 2.5 mm below the tip, 10-14 kK | 1.38-3.45 mm | within 0.1-0.3 mm | agrees |
| Tsai and Eagar (1985), anode heat-flux sigma, 100-280 A, 2-8 mm | 1.7-3.6 mm | 0.9-2.7 mm (25-55 % narrow) | fails |
| Lin and Eagar (1986), centre arc pressure, 5 mm, 100 / 200 / 300 A | 178 / 926 / 1449 Pa | 73 / 279 / 588 Pa (60-70 % low) | fails |
| Lowke et al. (1997), 200 A, thermionic cathode (computed) | 24 kK, 440 m/s, 12.7 V | 21.8 kK, 364 m/s, 10.9 V; not converged at the update cap | partial; 70 um rerun running |

The model reproduces the peak temperature, the outer isotherms and the mass flow, but gives about half the jet
momentum and too narrow an anode heat flux, so its anode maps and gas thrust are its least reliable outputs.

- Pairs of arcs, 4-30 mm apart, 50-200 A ([scaling.md](results/arc/scaling.md), section e): the centroid
  displacement toward the other arc fits I^0.28 d^0.27, against I^0 d^-1 for the closed-form bending estimate, which
  therefore fails for these runs. At 9 mm and 200 A the arcs merge and the displacement changes sign; 15 mm and
  200 A diverged.
- Arc closed forms against the arc model ([scaling.md](results/arc/scaling.md)): the simulated tip pressure is
  0.26-0.59 of the pinch formula with the prescribed cathode (1.12-1.16 with the thermionic cathode of the Lowke case).

### The four arcs

The four-arc case has no steady state; it is marched in time and reported as means and rms over the second half of
each record ([furnace.md](results/arc/furnace.md), [results/arc/README.md](results/arc/README.md)). At 4 x 115 A on a
0.2 mm grid with a 2500 K anode:

| Quantity | Value |
|---|---|
| Voltage per electrode | 22.6 +- 8.6, 22.1 +- 8.2, 10.5 +- 1.3, 22.1 +- 8.2 V (one electrode runs at about half; which one depends on the seed) |
| Tip pressure per electrode | 144, 120, 296, 120 Pa |
| Heat to the anode | 6.5 kW: electron 3.1, conduction 1.2, radiation 2.2 kW |
| Inside the 9.5 mm button | 79 % of the heat, 95 % of the current |
| Dominant period | 1.68 ms (597 Hz on every electrode) |

Of 31 furnace cases, three thermionic cases diverged (Mach above 1), as did one pair; stepped 20/50/40/30 A currents
give a nearly steady flow (rms below 1 V, 1.34 kW, period 13 ms); a 3 mm gap is steady at 10.1 V; at an 8 mm gap only
37 % of the current enters the button.

The unsteadiness is a numerical observation, not a converged result:

| Run | Grid (mm) | Current per arc (A) | Period (ms) | Electrode-0 voltage (V) |
|---|---|---|---|---|
| driver | 0.4 | 115 | 2.18 | 9.96 +- 1.88 |
| driver | 0.25 | 115 | 0.93 (a harmonic) | 10.81 +- 1.24 |
| driver | 0.2 | 115 | 2.06 | 10.90 +- 1.36 |
| driver | 0.15 | 115 | 2.12 (one cycle; stopped at 1500 updates, not usable) | 28.08 +- 8.18 |
| production | 0.2 | 115 | 1.68 | 22.57 +- 8.59 |
| production | 0.14 | 115 | 1.97 | 11.38 +- 1.22 |
| production | 0.1 | 115 | 1.54 | 24.90 +- 8.18 |
| driver | 0.4 | 80 | 14.41 (the record length) | 12.97 +- 5.75 |

The period does not converge with grid (1.5-2.2 ms from 0.4 to 0.1 mm), and the 4 x 80 A run contradicts the earlier
inverse-current scaling (2.18 x 115/80 = 3.1 ms expected). The cycle disappears with first-order upwinding. A
supply-voltage spectrum of the furnace is the measurement that would show whether anything like it exists.

Where the channels are separate, N arcs at the same total current deliver at most (1/N) cos(tilt) of the vertical gas
thrust of one arc: 0.20 for four arcs at 35 deg. The 3-D test is inconclusive: the total axial momentum flux of the
four arcs over that of one 460 A arc is 0.06 / 0.16 / 2.11 at 25 / 50 / 75 % of the gap, from last-instant values of
an unsteady run; no time-averaged flux was recorded ([furnace.md](results/arc/furnace.md)).

<!-- PENDING: two arc resubmits (lowke200 at 70 um and the timed-out list) on Perlmutter -->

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
| Same, enhanced transport (Zacharia's k and mu) | as above | <!-- PENDING: enhanced-transport welds (p4w1, p4w2) --> queued |
| Diffusion couple, both directions | second-order convergence | error 4.5e-3 / 1.1e-3 / 2.8e-4 at 16 / 32 / 64 cells |
| Rayleigh-Taylor growth rate | viscous estimate 8.43 1/s | 7.85 / 8.23 1/s at 32 / 64 cells (2.4 % at 64) |
| Solutal Marangoni flow | order-of-magnitude estimate 1.4 m/s, outward | outward; 0.54-0.68 m/s, not converged in the top cell (speed unverified) |

No weld variant passes the depth benchmark, so the benchmark does not yet support any transport enhancement
([results/pool/README.md](results/pool/README.md)).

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
the unknowns only weakly. The 3.4 cm^3 button melting through at 4 x 115 A (2-min melt assumed) removes 188 of 2048
members. The Al retention of the Ti-6Al-4V button removes weakly stirred members, but only through an assumed melt
history and mass. The 25 cm^3 limit is not used as a constraint; read as a one-pass full melt it would leave 8 of
2048 members. The posterior (1309 effective samples) gives a solid contact of 350 / 1400 / 6500 W/(m^2 K) (5 / 50 / 95 %), leaves the liquid
contact, the anode-heat multiplier (prior 0.6-1.4) and the flux-width multiplier (prior 0.9-1.7) at their priors, and infers Nu = 4.8 / 14 / 28, which no independent measurement checks
([posterior.json](results/design/posterior.json), [results/design/README.md](results/design/README.md)).

- Against 30 3-D runs the reduced model has an rms error of 26 % in final melt fraction, 2190 % in skull thickness and
  102 % in hearth power; without the 4 mm button, which the 3-D model melted at 4400 K under the old evaporation law,
  19 %, 74 % and 102 % ([model_error.json](results/design/model_error.json)). In the two-state-contact runs the 1-D
  column stays on the solid contact and its hearth power is 80-90 % too low, and it melts 0.63 of a 25 cm^3 button
  where the 3-D run melts 0.34 ([validation.md](results/design/validation.md)).
- The anode heat per ampere is fitted to five time-accurate arc runs: q(I) = 12.75 V (I/115 A)^0.26 (gap/5 mm)^0.08,
  rms misfit 9 % ([arc_fit.md](results/design/arc_fit.md)).
- A 3.4 cm^3 button at 4 x 115 A melts through in 7.5 s (16-84 %: 5.4-10.2 s)
  ([predictions.md](results/design/predictions.md)).
- The largest button that melts through in 120 s at 4 x 115 A is 9.3 cm^3 (5.6-14.2 cm^3). A one-pass melt of
  25 cm^3 needs 223 A (167-279 A) per electrode, with the anode-heat law extrapolated above 115 A ([optimise.md](results/design/optimise.md)).
- The recommended setting is 4 x 105-115 A for at least 20 s, twice the time to full melt. In the model the median mass loss
  is 0.3-3 mg per melt from 20 to 120 s, so energy, electrode wear and throughput set the arc time, and the model does
  not price them.
- Equal, unequal and three-electrode patterns at the same total current give the same mixed fraction for 10 cm^3
  (0.80-0.82); the unmelted fraction limits homogenisation per melt.
- These numbers assume four separate hot spots and an anode heat fitted to the superseded arc runs. The 3-D runs
  show merged spots, so the reduced model's spot temperature and Al loss are lower bounds for the assumed geometry.

## Open questions and limitations

The open questions, in order:

1. The jet momentum deficit of the arc model. On converged grids the single arc has 42-48 % less jet speed and tip
   pressure than Hsu's calculation, a centre anode pressure 60-70 % below Lin and Eagar, and an anode heat flux
   25-55 % narrower than Tsai and Eagar. A radial momentum balance places the loss within 0.3 mm of the tip plane,
   where the current leaves the prescribed profile and the pinch vents upward along the cone
   ([results/arc/README.md](results/arc/README.md)). Anode maps and gas thrust are lower-confidence until this is found.
2. Unresolved transport in the melt. The hot spot of the 3.4 cm^3 button stays near the 3585 K boiling point with the
   surface layer resolved (3502-3547 K at top cells of 165-27 um, [surface_layer.md](results/pool/surface_layer.md)).
   Moving the feet to 2.5 / 4 / 6 mm rings gives 3581 / 3232 / 2997 K but Al losses of 0.21 / 0.15 / 0.17 wt.% per
   2 min melt: inside the 0.7 wt.% bound for one melt, beyond it after 3-5 melts, and never inside the 0.1 wt.%
   measured drop. Three and nine times molecular transport give 3062 / 2584 K and 0.03 / 0.004 wt.%
   ([foot_ring.md](results/pool/foot_ring.md)). No weld benchmark supports such an enhancement yet.
   <!-- PENDING: doubled flux width and low arc power runs (office) -->
3. The unconverged oscillation of the four arcs (above): the period does not converge with grid and its scaling with
   current is not established.
4. The unknown geometry and melt history. The rod axes meet the button 2.5 mm from the centre while the photographs
   show four separate arcs, and the melt history and mass of the published Ti-6Al-4V button are not published, so
   whether the computed Al loss conflicts with the furnace is not established. The Ti80Al20 deposits on the lid show
   that aluminium does evaporate at 4 x 115 A.

The 1-D sessile-drop balance passes all three AlloyBot checks (Al kept by the Ti-6Al-4V button under the assumed
history, a 25 cm^3 button made, Al vapour under the lid) with solid contact near 1e3 W/(m^2 K) and liquid contact
>= 3e4 W/(m^2 K). It assumes four separate 2.5 mm spots ([alloybot_checks.md](results/pool/alloybot_checks.md)).

Other open results and limitations:

- The spot-weld depth is 2-6 times too shallow, and the sulphur-dependent surface tension makes it shallower. The
  weld time and heat radius are assumed; the reference model's enhanced transport and the under-resolved surface
  layer are the remaining suspects ([validation.md](results/pool/validation.md)).
- Stepping the 50/20/30/40 A pattern with periods of 0.2, 1 and 5 s changes the melt fraction by less than 0.005, and
  its effect on mixing is within the numerical scatter ([furnace.md](results/pool/furnace.md)). The reduced model has
  no stepping period, so it cannot yet tell stepped from steady currents.
- The 25 cm^3 button does not melt through in one 2 min melt in 3-D with the two-state contact: melt fraction
  0.04 / 0.14 / 0.23 / 0.33 at 5 / 30 / 60 / 120 s and still rising; skull 1.6 / 3.3 / 12.4 mm at centre / mid-radius /
  rim; the hearth takes 3.0 of the 4.0 kW ([two_state.md](results/pool/two_state.md)). In the reduced model only 7 of
  2048 posterior members melt it through.
  <!-- PENDING: two-state 10 cm^3 run (office) -->
- The 3-D furnace melt runs driven by arc maps use the pre-fix maps (3.4 cm^3 melt fraction 0.934-0.938 at
  1e4 W/(m^2 K)) and are to be rerun ([furnace.md](results/pool/furnace.md)).
- Flip and remelt, Ti-Nb, binary ideal solution ([remelt.md](results/pool/remelt.md)): one flip homogenises a
  3.4 cm^3 button (composition sd 0.053 after the first melt, 0.001 after the flip; the same at 24 and 32 cells);
  10 cm^3 needs four 60 s melts (sd 0.025 after three, 0.003 after four), and with 30 s melts it is still 0.043 after
  five. Dense-piece dissolution has not run.
  <!-- PENDING: dense-piece dissolution (p4e) -->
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
  to an earlier, withdrawn model of this furnace and are not part of this model.

## Citation and acknowledgements

The experiment, the furnace and every published fact used here are from

> V. Selvaraj, P. Boonpetch, A. Dutta, M. E. Pek and S. A. Kube, AlloyBot: On-Demand Synthesis of Bulk Alloys by
> Automatic Arc-Melting, Research Square preprint (2026), doi:10.21203/rs.3.rs-9761885/v1.

To cite this model, cite this repository and the manuscript in [preprint/](preprint/) (R. Jorge, "A physical model
of a four-electrode argon arc furnace for alloy buttons", in preparation). The benchmarks are from Hsu, Etemadi and
Pfender, J. Appl. Phys. 54, 1293 (1983); Haddad and Farmer, J. Phys. D 17, 1189 (1984); Lowke, Morrow and Haidar,
J. Phys. D 30, 2033 (1997); Hannoun, Alexiades and Mai, Numer. Heat Transfer B 44, 253 (2003); and Zacharia and
David (1991), OSTI 6292869.
