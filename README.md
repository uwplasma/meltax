# AlloyBot furnace model

Physical and statistical model of **AlloyBot**, the four-electrode cold-hearth argon arc furnace for autonomous alloy synthesis built by the Kube group ([Selvaraj, Boonpetch, Dutta, Pek, and Kube, Research Square 2026](https://doi.org/10.21203/rs.3.rs-9761885/v1)).

The repository links parameter-free analytical scaling laws, three-dimensional low-Mach magnetohydrodynamic simulations of the four interacting argon arcs, three-dimensional enthalpy-porosity simulations of the melting titanium-alloy button, and a millisecond-scale differentiable reduced model calibrated against published furnace observations. Every numerical claim traces directly to the datasets in [`results/`](results/) (overview in [results/STATUS.md](results/STATUS.md)), the full manuscript is compiled at [preprint/alloybot_arc_mhd_preprint.pdf](preprint/alloybot_arc_mhd_preprint.pdf), and notes for independent continuation live in [handoff/README.md](handoff/README.md).

[![AlloyBot furnace model presentation film](docs/media/alloybot_twin_poster.png)](docs/media/alloybot_twin_720p.mp4)

The presentation film ([720p](docs/media/alloybot_twin_720p.mp4), [1080p](docs/media/alloybot_twin_1080p.mp4), reproducible via [docs/media/README.md](docs/media/README.md)) steps through the chamber geometry, emitted plasma light with current streamlines and entrained argon, one millisecond oscillation cycle in slow motion alongside electrode voltage traces, mean and fluctuating anode heat maps, melting and skull evolution inside the button, rotary current stepping, and post-arc radiative cooling.

## Main physical findings

- **Asymmetric effect of current splitting in the gas versus the melt.** Dividing a fixed total current $I_{\rm tot}$ equally among $N$ tilted electrodes bounds the downward electromagnetic thrust of separate cathode jets to $(\cos\theta/N)F_1$ ($0.20\,F_1$ for four shafts at $35^\circ$), and downstream merging extracts rather than restores axial gas momentum because mutual magnetic energy grows as channels converge. Once the four currents enter the conductive button on a $2.5\,\text{mm}$ ring, however, they merge within millimetres into a single poloidal plume that preserves $63\text{--}80\%$ of the single-arc electromagnetic stirring speed.
- **Grid-converged millisecond oscillation of four DC arcs.** Whereas single benchmark arcs settle to steady state and reproduce spectroscopic temperatures ($-6\%$) and the mass flow Hsu et al. computed ($+8\%$) while underpredicting jet speed ($36\text{--}48\%$) and pure-LTE anode heat-flux width ($10\text{--}55\%$), the four-arc $4\times 115\,\text{A}$ discharge breaks symmetry spontaneously and oscillates with a period of $1.67$, $1.64$, and $1.63\,\text{ms}$ across $0.20$, $0.14$, and $0.10\,\text{mm}$ meshes ($\approx 600\,\text{Hz}$, converged within $3\%$). Across $80\text{--}150\,\text{A}$ per rod the product $I_k\tau_{\rm osc}\approx 186\,\text{A\,ms}$ stays constant within $7\%$, matching the mutual-field Alfvén transit across cool inter-column argon. These four-arc numbers, and the anode heat and maps quoted below, come from the arc solver before the density time-derivative term and the common time step were added (commits a145191 and 14fbf55). Those changes keep the two voltage states of the cycle but change how long each lasts. Over the records after 6 ms the old runs average 20 to 21 V per electrode and spend 31 to 34 % of the time above 25 V, the new solver 68 % of the time at 0.4 mm and 81 % at 0.2 mm. In the high state three arcs bend onto the anode spot of the fourth, so their current paths grow to two or three times the gap, and the production cases are being rerun.
- **Thermocapillary dominance, transport sensitivity, and skull-limited homogenisation.** Inside a $3.4\,\text{cm}^3$ Ti-6Al-4V button, outward Marangoni shear performs roughly $90\%$ of the mechanical work on the liquid ($u_{\max}=0.62\text{--}0.70\,\text{m/s}$). The end-state aluminium evaporation rate changes by at most $30\%$ ($0.17\text{--}0.25\,\text{mg/s}$) when the electrode ring widens from $2.5$ to $6\,\text{mm}$, whereas $3\times$ or $9\times$ liquid heat transport or doubled anode heat spots cut it $7$ to $49$ times ([results/pool/foot_ring.md](results/pool/foot_ring.md)). Both mesh refinement to $96$ cells ($10\,\mu\text{m}$ top layer) and WALE subgrid viscosity fall short of the $8\text{--}9\times$ molecular transport with which the weld authors calibrated their steel spot-weld depths, so that transport is a closure taken from them. Unmelted basal skull against the water-cooled copper hearth governs both single-pass button size ($25\,\text{cm}^3$ reaches $0.33$ molten after $120\,\text{s}$ with Gaussian spots and $0.86$ with the anode maps of the earlier arc solver) and the number of flip-and-remelt cycles required to homogenise stratified charges.

## Interactive browser application

<https://rogeriojorge.github.io/alloybot-arc-confinement/> runs the calibrated reduced model and interactive 3-D field gallery directly in the browser without login. Visitors can vary individual electrode currents, chamber geometry, button volume, and hearth contact conductance while reading posterior uncertainty intervals in real time (`P` launches a guided tour, and `Share` encodes the current state in the URL). Running `python -m alloybot.web` locally at <http://localhost:8765> adds on-demand coarse 3-D melt simulations ([docs/web.md](docs/web.md)).

## Furnace geometry, topologies, and model hierarchy

![Furnace geometry, method of images, model chain, and five operating topologies](docs/media/geometry_topologies.png)

Because Ref. [1] specifies the four-rod TIG architecture, button sizes, and alloy tests without tabulating internal chamber dimensions or arc voltages, shaft inclination and tip spacing are estimated from published photographs and every unmeasured quantity is carried explicitly as a sensitivity or prior range ([results/arc/ASSUMPTIONS.md](results/arc/ASSUMPTIONS.md), [results/pool/ASSUMPTIONS.md](results/pool/ASSUMPTIONS.md), [results/pool/PROPERTIES.md](results/pool/PROPERTIES.md)).

| Parameter | Baseline value | Basis | Reference / replacement |
|---|---|---|---|
| Electrodes and supplies | 4 stationary W rods ($90^\circ$ spacing), independent DC TIG supplies | published | Selvaraj et al. (2026) |
| High-current vapour test | $\text{Ti}_{80}\text{Al}_{20}$, five $2\,\text{min}$ melts at $4\times 115\,\text{A}$, visible Al lid condensate | published | Selvaraj et al. Fig. 6 |
| Ti-6Al-4V composition check | $6.5\,\text{wt\%}$ Al weighed, $6.4\,\text{wt\%}$ EDX ($\pm 1\,\text{at.\%}$, $\approx\pm 0.6\,\text{wt\%}$) | published | Selvaraj et al. Table 2 |
| Ti-6Al-4V button mass & schedule | $\approx 11\,\text{g}$ ($2.6\,\text{cm}^3$), five $2\,\text{min}$ melts at $4\times 115\,\text{A}$ | assumed | synthesis log ([pool HANDOFF](results/pool/HANDOFF.md)) |
| Stepped stirring mode | Fig. 5(i) labels $50/20/30/40\,\text{A}$ clockwise ($20\,\text{A}$ base, $50\,\text{A}$ peak in caption) | published | Selvaraj et al. Fig. 5(i) |
| Button volumes | $1\text{--}5\,\text{cm}^3$ ($3.4\,\text{cm}^3$ shown) in standard hearth, $25\,\text{cm}^3$ ($\approx 110\,\text{g}$) ceiling | published | Selvaraj et al. |
| Hearth and gas | concave water-cooled Cu hearth, Zr-gettered Ar at $1\,\text{atm}$ | published / $p$ assumed | pressure transducer |
| Shaft geometry | $3.2\,\text{mm}$ rod, $60^\circ$ cone, $\theta=35^\circ$ tilt, $R_r=6\,\text{mm}$ tip ring, $\ell=5\,\text{mm}$ gap ($r_f=2.5\,\text{mm}$) | photographs / assumed | chamber CAD drawing |
| Hearth contact $h_c$ | two-state $10^3\,\text{W/(m}^2\text{K)}$ solid, $3\times 10^4\,\text{W/(m}^2\text{K)}$ liquid | calibrated | cooling pyrometry & calorimetry |

```mermaid
flowchart LR
    I["Inputs<br/>4 currents, geometry,<br/>button volume, h_c"] --> A["3-D arc MHD<br/>alloybot/arc.py, properties.py"]
    A --> M["Anode maps<br/>q_a, j_z, p, shear"]
    M --> P["3-D melt-pool MHD<br/>alloybot/pool.py, metal.py"]
    P --> O["Observables<br/>melt fraction, skull, T_max,<br/>speeds, mixing, Al loss"]
    T["Analytical scaling laws<br/>alloybot/theory.py"] -.-> A
    T -.-> P
    I --> R["Differentiable 1-D surrogate<br/>Bayesian UQ & OED<br/>alloybot/design.py"]
    R --> O
    O --> W["Browser app<br/>alloybot/web.py, site/"]
```

- **Analytical theory ([`alloybot/theory.py`](alloybot/theory.py)).** Elenbaas-Lowke radiative column balance, Frullani-integral cathode pinch overpressure, Maecker-Choueiri single- and multi-arc thrust bounds, complex-plane multipole field cancellation and mutual-inductance merging penalty, inertial Shercliff and second-moment ring stirring, low-Prandtl Marangoni boundary layers, Kirchhoff skull thickness, chaotic mixing time, and Stefan-Fick stagnant-film evaporation.
- **3-D arc MHD ([`alloybot/arc.py`](alloybot/arc.py), [`alloybot/properties.py`](alloybot/properties.py)).** Variable-density low-Mach LTE conservation of mass, momentum, enthalpy (including electron enthalpy drift), current continuity, and Coulomb-gauge vector potential with method-of-images hearth symmetry, Mutation++ / NIST argon properties ([results/arc/properties.md](results/arc/properties.md)), Hsu prescribed or coupled Richardson-Dushman thermionic cathodes.
- **3-D melt-pool MHD ([`alloybot/pool.py`](alloybot/pool.py), [`alloybot/metal.py`](alloybot/metal.py), [`run_pool.py`](run_pool.py)).** Incompressible Boussinesq Navier-Stokes with Voller-Prakash enthalpy-porosity phase change, Carman-Kozeny Darcy mushy damping, surface-resolved Marangoni shear, FFT Biot-Savart Lorentz stirring, two-state basal contact conductance, boiling-clamped Ti/Al Stefan evaporation, passive/binary solute mixing, WALE subgrid closure, and refractory particle dissolution.
- **Differentiable reduced model & experimental design ([`alloybot/design.py`](alloybot/design.py), [`scripts/design_study.py`](scripts/design_study.py)).** Implicit Newton 1-D enthalpy column on a Young-Laplace sessile drop with exact analytical derivatives for smooth two-state hearth switching and boiling evaporation, validated out-of-sample across 38 3-D pool runs and used for 2048-member Sobol/Bayesian calibration and expected-information-gain (EIG) sensor ranking.

## Simulation results and validation

### 1. Single-arc benchmarks and four-electrode plasma dynamics

![Two- and three-dimensional single-arc and four-arc plasma fields](docs/media/arc_fields_2d3d.png)

| Benchmark | Reference | 3-D arc model | Assessment |
|---|---|---|---|
| Hsu et al. (1983), $200\,\text{A}$, $10\,\text{mm}$: $T_{\max}$ & $\dot m_{10\,\text{kK}}$ | $21.2\,\text{kK}$, $68.8\,\text{mg/s}$ | $20.0\,\text{kK}$ ($-6\%$), $74.5\,\text{mg/s}$ ($+8\%$ against Hsu's computed value) at $50\,\mu\text{m}$ | matches |
| Hsu et al. (1983), $200\,\text{A}$: $u_{\max}$ & $p_{\rm tip}$ | $294\,\text{m/s}$, $842\,\text{Pa}$ | $170\,\text{m/s}$, $439\,\text{Pa}$ ($178\,\text{m/s}$, $556\,\text{Pa}$ with `plane_face`) | $36\text{--}48\%$ low |
| Haddad & Farmer (1984), $200\,\text{A}$, $5\,\text{mm}$: $10\text{--}14\,\text{kK}$ radii | $1.38\text{--}3.45\,\text{mm}$ at $z=2.5\,\text{mm}$ | within $0.1\text{--}0.3\,\text{mm}$ ($18.7$ vs. $22\,\text{kK}$ near tip; $21.8\,\text{kK}$ thermionic) | core matches, tip cool |
| Tsai & Eagar (1985), $100\text{--}280\,\text{A}$: anode $\sigma_q$ | $1.7\text{--}3.6\,\text{mm}$ | $0.9\text{--}2.7\,\text{mm}$ pure LTE ($25\text{--}55\%$ narrow) | pure LTE narrow |
| Lin & Eagar (1986), $100/200/300\,\text{A}$: anode $p(0)$ | $178 / 926 / 1449\,\text{Pa}$ | $73 / 279 / 588\,\text{Pa}$ | $60\text{--}70\%$ low |

At $4\times 115\,\text{A}$ ([results/arc/furnace.md](results/arc/furnace.md), [results/arc/README.md](results/arc/README.md)), the four $35^\circ$-tilted plumes collide above the button, vent hot plasma upward along the central axis around an octupolar magnetic null, and deliver $6.5\,\text{kW}$ to the anode plane ($3.1\,\text{kW}$ electronic, $1.2\,\text{kW}$ conductive, $2.2\,\text{kW}$ radiative), of which $79\%$ ($5.1\,\text{kW}$) and $95\%$ of the current land inside the $R_b=9.5\,\text{mm}$ button rim. Across five multi-arc production runs, landed anode heat per rod follows $Q/I_k = 12.75\,\text{V}\,(I_k/115\,\text{A})^{0.26}(\ell/5\,\text{mm})^{0.08}$ ($8.9\%$ rms, [results/design/arc_fit.md](results/design/arc_fit.md)). Downward gas momentum-flux ratios relative to a single $460\,\text{A}$ arc remain strongly mesh-dependent ($0.13 / 0.29 / 0.94$ across $25 / 50 / 75\%$ of the gap on the $0.10\,\text{mm}$ grid), leaving the $0.20$ separate-jet bound an open experimental and finer-grid question.

### 2. Three-dimensional melt-pool transport, skull, and homogenisation

![Two- and three-dimensional melt-pool temperature, Marangoni flow, skull, and composition fields](docs/media/pool_fields_2d3d.png)

![Marangoni surface speed convergence with top-cell refinement](docs/media/readme_marangoni_topcell.png)

The melt solver verifies Neumann-Stefan solidification to $0.05\%$, finite-slot Birikh thermocapillary return flow at second order, Young-Laplace drop shapes to $0.1\%$, Hannoun tin cavity melting ($0.588\text{--}0.599$ vs. $0.60$), and top-cell Marangoni convergence to $u_M = 0.48\,\text{m/s}$ ([results/pool/validation.md](results/pool/validation.md), [results/pool/surface_layer.md](results/pool/surface_layer.md)).

- **Skull and button-size ceiling ([results/pool/two_state.md](results/pool/two_state.md)).** With two-state hearth contact, a $3.4\,\text{cm}^3$ button reaches $95\%$ liquid within $10\,\text{s}$ ($0.5\text{--}0.6\,\text{mm}$ skull) and a $10\,\text{cm}^3$ button reaches $91\%$ liquid at $30\,\text{s}$, whereas a $25\,\text{cm}^3$ button reaches $0.33$ liquid at $120\,\text{s}$ under $4.0\,\text{kW}$ Gaussian spots ($1.6\,\text{mm}$ central skull thickening to $12.4\,\text{mm}$ at the rim as $3.0\,\text{kW}$ drains into the hearth) and $0.86$ liquid under the $6.5\,\text{kW}$ anode maps of the earlier arc solver.
- **Hot spot, evaporation, and free surface ([results/pool/foot_ring.md](results/pool/foot_ring.md), [results/pool/turbulence.md](results/pool/turbulence.md), [results/pool/depression.json](results/pool/depression.json)).** Under molecular transport on the $2.5\,\text{mm}$ foot ring, $4.0\,\text{kW}$ Gaussian spots heat the centre to $3581\,\text{K}$ (near $T_b=3585\,\text{K}$) and the $3.4\,\text{cm}^3$ button loses $0.095\,\text{wt\%}$ Al in $60\,\text{s}$ ($0.033\text{--}0.036\,\text{wt\%}$ in $30\,\text{s}$ on $4\text{--}6\,\text{mm}$ rings). $3\times$ and $9\times$ transport multipliers lower the loss to $0.013$ and $0.002\,\text{wt\%}$ in $60\,\text{s}$, and doubled spot width to $0.0069\,\text{wt\%}$ in $30\,\text{s}$. The runs driven by the arc model's anode maps are being repeated with the evaporation on faces at the boiling point tied to the face energy balance. Arc pressure indents the pool by $1.08\,\text{mm}$ on $3.4\,\text{cm}^3$ ($10\%$ of the depth), $1.36\,\text{mm}$ on $10\,\text{cm}^3$ and $1.47\,\text{mm}$ on $25\,\text{cm}^3$, and vapour recoil below the boiling point adds at most $0.003\,\text{mm}$.
- **Flip-and-remelt homogenisation ([results/pool/remelt.md](results/pool/remelt.md)).** One $30\,\text{s}$ melt homogenises the molten interior of a stratified $3.4\,\text{cm}^3$ Ti-Nb button to $\text{s.d.}=0.003$, while unmelted basal skull keeps whole-button $\text{s.d.}$ at $0.048\text{--}0.053$ until a single flip-and-remelt brings the entire button to $0.001\text{--}0.003$. A $10\,\text{cm}^3$ button requires four $60\,\text{s}$ flip cycles.

### 3. Calibration, operating map, and experimental roadmap

![Posterior operating map of the four-electrode furnace](docs/media/operating_design_summary.png)

Out-of-sample validation of the implicit two-state 1-D reduced model ($\text{Nu}=3$) across 38 three-dimensional pool runs yields rms errors of **$16\%$ on final melt fraction** ($22\%$ including one legacy unpinned $4\,\text{mm}$ run), **$14\%$ on hearth cooling power** ($22\%$ maximum across non-outlier runs), **$14\%$ on surface temperatures**, and **$38\%$ on skull thickness** ([results/design/validation.md](results/design/validation.md), [results/design/README.md](results/design/README.md)). Conditioning a 2048-member Sobol prior across 14 uncertain inputs on $3.4\,\text{cm}^3$ melt-through (F1) and Ti-6Al-4V EDX aluminium retention (F3) retains $N_{\rm eff}=1380$ effective samples, constrains solid contact conductance $h_c$ to $350 / 1500 / 7200\,\text{W/(m}^2\text{K)}$ ($5/50/95\%$), shifts $\text{Nu}$ to $5.0 / 13 / 28$, predicts $7.1\,\text{s}$ ($5.5\text{--}9.8\,\text{s}$, $16\text{--}84\%$) melt-through for $3.4\,\text{cm}^3$ at $4\times 115\,\text{A}$, and places the single-pass $120\,\text{s}$ melt-through ceiling at $14.3\,\text{cm}^3$ ($7.4\text{--}19.5\,\text{cm}^3$). Melt-through is a definition here. The button counts as melted through once its unmelted skull is $1\,\text{mm}$ or thinner, the solid conductivity over the liquid contact conductance. With it $25\,\text{cm}^3$ needs $163\,\text{A}$ ($138\text{--}248\,\text{A}$) per electrode in one pass and at $4\times 115\,\text{A}$ keeps a $1.08\text{--}1.10\,\text{mm}$ skull ([results/design/README.md](results/design/README.md)).

**Highest-leverage experimental checks on the device ([results/design/measurements.md](results/design/measurements.md)).**

1. **Zero-hardware metadata from existing logs.** Exact melt duration, cycle count, and button mass for the Table 2 Ti-6Al-4V sample, plus CAD drawings of shaft tilt, tip circle, and operating gap.
2. **Per-electrode DC voltage and ripple logging ($\text{EIG}=2.70\,\text{nats}$).** Constrains landed power $q_a$ by $56\%$ and directly tests the predicted $\approx 600\,\text{Hz}$ ($I_k\tau_{\rm osc}\approx\text{const}$) multi-arc oscillation across $80\text{--}150\,\text{A}$.
3. **Post-arc two-colour pyrometer cooling curve at $10$ and $30\,\text{s}$ ($\text{EIG}=1.89\,\text{nats}$).** Narrows solid hearth contact $h_c$ by $75\%$.
4. **Electrode and hearth cooling-water calorimetry ($\text{EIG}=1.53$ & $0.58\,\text{nats}$).** Separates arc efficiency $\eta$ from liquid contact conductance $h_{c,\ell}$.
5. **Per-cycle gravimetric mass and ICP-OES aluminium loss ($\text{EIG}=1.32\,\text{nats}$) and etched $25\,\text{cm}^3$ single-melt cross-section.** Pins effective liquid heat transport $\text{Nu}$ and tests the predicted unmelted skull ($4.5\,\text{mm}$ median at arc-off, [results/design/predictions.md](results/design/predictions.md)).

## Quick start and HPC execution

```bash
git clone https://github.com/rogeriojorge/alloybot-arc-confinement && cd alloybot-arc-confinement
pip install -r requirements.txt
python -m pytest -q -m "not slow"                                              # fast unit & verification suite
python -m alloybot.web instant I1=50 I2=20 I3=30 I4=40 period=1 h_contact=1e4  # posterior + closed-form JSON (~2 s)
python -m alloybot.web                                                         # local web app on http://localhost:8765/
python -m alloybot.web job n=12 t_melt=6 --out run1                            # coarse 3-D melt simulation
PYTHONPATH=. python scripts/run_arc.py hsu200 350 250 coarse=0.001 plane_face=1 tip_radius=0.000515
python scripts/design_study.py                                                 # full UQ, Sobol, and OED pipeline
cd preprint && make                                                            # rebuild all 12 figures and preprint PDF
```

Production 3-D arc and pool sweeps run one independent case per GPU on NERSC Perlmutter via [scripts/slurm/sweep.sh](scripts/slurm/sweep.sh) ([results/arc/production_cases.txt](results/arc/production_cases.txt), [docs/hpc.md](docs/hpc.md)).

## Related upstream contributions and repository layout

General-purpose numerical operators developed alongside this work are contributed upstream to `uwplasma`.
- **Merged.** [ESSOS #289](https://github.com/uwplasma/ESSOS/pull/289) (checkpointed chunked Biot-Savart coil sums and penalties) and [SOLVAX #244](https://github.com/uwplasma/SOLVAX/pull/244) (`checkpoint=True` in `chunk_map`).
- **Open for review.** [ESSOS #284](https://github.com/uwplasma/ESSOS/pull/284) (elastic neutral-gas collisions, differentiable `ElectricField`, and inductive `TimeDependentField`), [HARTMAX #364](https://github.com/uwplasma/HARTMAX/pull/364) (free-slip Marangoni stress, driven boundary current, and passive scalar transport), [SOLVAX #260](https://github.com/uwplasma/SOLVAX/pull/260) (batched volume Biot-Savart), and [SOLVAX #269](https://github.com/uwplasma/SOLVAX/pull/269) (`jacfwd` and `hessian` differentiation through `pcg_linear_solve` and `affine_fixed_point_gmres`).

Repository layout and documentation.
- [`alloybot/`](alloybot/) and [`run_pool.py`](run_pool.py) contain the core JAX solvers, thermodynamics, reduced model, and web application.
- [`scripts/`](scripts/) and [`tests/`](tests/) contain the arc and design runners, site builder, Slurm scripts, and literature-anchored verification suite.
- [`results/`](results/) holds the complete simulation summaries, validation tables, posterior ensembles, and assumptions logs.
- [`preprint/`](preprint/) holds the REVTeX manuscript, figure generator (`make_figures.py`), bibliography, and compiled PDF.
- [`site/`](site/) and [`docs/`](docs/) hold the static GitHub Pages bundle, presentation media, and HPC/web guides.
- [`handoff/`](handoff/) and [`legacy_v1/`](legacy_v1/) preserve the full engineering logs, plans, constraints, upstream PR tracker, and archived Phase-1 exploratory scripts.

## Citation

All hardware facts and experimental observations of the AlloyBot device come from Ref. [1],

> V. Selvaraj, P. Boonpetch, A. Dutta, M. E. Pek, and S. A. Kube, *AlloyBot: On-Demand Synthesis of Bulk Alloys by Automatic Arc-Melting*, Research Square preprint (2026), [doi:10.21203/rs.3.rs-9761885/v1](https://doi.org/10.21203/rs.3.rs-9761885/v1).

To cite this model and manuscript, refer to

> R. Jorge and Co-authors, *Current splitting, arc interaction, and melt-pool transport in a four-electrode alloy furnace* ([`preprint/alloybot_arc_mhd_preprint.pdf`](preprint/alloybot_arc_mhd_preprint.pdf), 2026).
