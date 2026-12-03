> **Status, 3 December 2026.** This repository is being rebuilt. An audit found that the results in Sections 6 to 9 below, and the manuscript PDF in `preprint/`, rest on prescribed or tuned formulas and do not hold: the "self-consistent" arc fixed its own temperature field, the melt-pool runs covered 0.1 to 0.2 s on a 14 x 14 x 8 grid, and the sheath closure used fitted clips. They are kept for the record only and will be replaced.
>
> The replacement is in `alloybot/` (`arc.py`, `pool.py`, `metal.py`, `properties.py`, `theory.py`), with tests in `tests/`, results and their assumptions in `results/arc/` and `results/pool/`, and the analytical sections of the new manuscript in `preprint/theory.tex`. Its current state, stated plainly: the arc model does not yet reproduce the peak temperature of the Hsu, Etemadi and Pfender (1983) benchmark; the melt model overheats small buttons unless the contact conductance to the hearth is high; the furnace geometry (tilt, gap, tip spacing, pressure) is not published and is estimated from photographs.

# Electromagnetic Field Topology, Multi-Arc Coalescence, and Molten-Pool MHD Optimization in Four-Electrode Arc-Melting

Multi-physics modeling, charged-particle transport, 3D arc current continuity, liquid-metal crucible magnetohydrodynamics (MHD), and electrode sheath analysis of the four-electrode **AlloyBot** arc-melting furnace (*Selvaraj et al.*, 2026), built on the differentiable **[UWPlasma](https://github.com/uwplasma)** JAX ecosystem (**[ESSOS](https://github.com/uwplasma/ESSOS)**, **[HARTMAX](https://github.com/uwplasma/HARTMAX)**, **[SOLVAX](https://github.com/uwplasma/SOLVAX)**, and **[JAX-in-Cell](https://github.com/uwplasma/JAX-in-Cell)**).

This repository compares AlloyBot's four-current geometry against single- and two-electrode baselines at fixed total current (460 A), audits guiding-center validity, maps Coulomb and neutral-gas collisions from vacuum-arc to atmospheric-pressure Argon (`0.01–700 mbar`), solves 3D self-consistent arc coalescence, optimizes four-channel stirring waveforms in a 3D molten Ti–6Al–4V pool via reverse-mode automatic differentiation, and closes the cathode/anode sheath voltage budget.

**Manuscript Preprint:** [**`preprint/alloybot_arc_mhd_preprint.pdf`**](preprint/alloybot_arc_mhd_preprint.pdf) ([LaTeX source & BibTeX in `preprint/`](preprint/))

**Contents:** [Summary](#summary-of-findings) · [UWPlasma PRs](#uwplasma-stack-and-upstream-pull-requests) · [1. Geometry](#1-alloybot-geometry) · [2. Fields](#2-electromagnetic-fields) · [3. Collisionless Confinement](#3-collisionless-confinement-and-scaling) · [4. Guiding-Center Validity](#4-validity-of-the-guiding-center-approximation) · [5. Coulomb Collisions](#5-collisional-transport-with-background-species) · [6. 3D Arc Continuity & Coalescence](#6-self-consistent-3d-arc-continuity-and-coalescence) · [7. Neutral Argon Pressure Scan](#7-partially-ionized-argon-transport-across-pressure) · [8. Molten-Pool MHD & Waveform Optimization](#8-coupled-3d-molten-pool-mhd-and-waveform-optimization) · [9. Electrode Sheaths & PIC Roadmap](#9-electrode-sheath-physics-and-pic-roadmap) · [10. Experimental Roadmap](#10-prioritized-experimental-roadmap-for-alloybot) · [11. Reproducibility](#11-reproducing-the-results) · [References](#references)

---

## Summary of Findings

- **Magnetic topology & collisionless confinement:** Splitting 460 A across four symmetric, $32^\circ$-tilted electrodes ($`4 \times 115`$ A) replaces the single-arc Z-pinch with an inner four-pointed minimum-$`B`$ well enclosed by an outer azimuthal Z-pinch return sheath. In low-density magnetized regimes ($`\beta_e > 1`$), AlloyBot confines 1.5 eV electrons 28–35% longer than a single vertical arc and retains 1.0 eV $`\mathrm{Ar}^+`$ ions 2.6× more effectively (45.5% vs. 17.4% at 15 μs; rising to 63.7% with Coulomb drag at $`n_e = 10^{19}\ \mathrm{m}^{-3}`$).
- **Guiding-center breakdown:** Guiding-center integration is accurate in a single vertical arc (98.7% valid volume, $r = 0.99$) and in AlloyBot's outer sheath, but fails inside the 4-arc central magnetic null (24.1% invalid volume, $r = 0.55\text{--}0.63$) and everywhere for $`\mathrm{Ar}^+`$ ions ($`\epsilon_{\mathrm{GC}} > 10`$), requiring full-orbit integration.
- **Kinetic-to-MHD neutral pressure transition (`0.01–700 mbar`):** Coupling `ESSOS` to energy-tabulated $`e^-\text{--}\mathrm{Ar}`$ Ramsauer–Townsend and $`\mathrm{Ar}^+\text{--}\mathrm{Ar}`$ charge-exchange cross sections pins the electron Hall transition $`\beta_e = 1`$ at $`p_{\mathrm{Ar}} \approx 1.3`$ mbar. At AlloyBot's 700 mbar operating pressure ($`\beta_e = 5.1\times 10^{-3}`$, $`\lambda_{\mathrm{mfp},e} = 2.7\ \mu\mathrm{m}`$), transport is locally isotropic ($`\sigma_\perp/\sigma_\parallel = 0.99997`$) and the 3D $\mathbf{B}$ field acts through resistive MHD and $\mathbf{J}\times\mathbf{B}$ forces.
- **3D arc current continuity & coalescence:** Solving $`-\nabla\cdot[\sigma(T)\nabla\Phi] = S_I`$ coupled to $`-\nabla^2\mathbf{A} = \mu_0\mathbf{J}`$ and Elenbaas–Heller heating shows that **neither $\mathbf{J}\times\mathbf{B}$ pinch alone nor Ohmic heating alone** shifts the arc roots ($`r_{\mathrm{root}} = 3.40`$ mm). Their coupled feedback heats the inter-arc bridge from 1630 K to 8345 K ($`\sigma_{\mathrm{axis}} = 1410\ \mathrm{S/m}`$), pulling the four anode roots inward by **49%** ($`3.40 \to 1.75`$ mm at 460 A) and halving peak anode heat flux relative to a single 460 A arc ($`146.5`$ vs. $`267.7\ \mathrm{MW/m^2}`$), explaining the merged central plume in Selvaraj et al. Fig. 5e.
- **Coupled 3D molten-pool MHD & waveform optimization:** In a 20 mm $\times$ 5 mm Ti–6Al–4V button modeled in `HARTMAX`, crucible mixing requires both Marangoni thermocapillary shear and Lorentz torque (either alone drops homogenization from 64.5% to 44–47%), while trace oxygen ($`\mathrm{O}_2 \gtrsim 80`$ ppm, $`\partial\gamma/\partial T > 0`$) degrades mixing to 58.2%. End-to-end `jax.value_and_grad` optimization at constant $`I_{\mathrm{tot}}(t) \equiv 460`$ A discovers a **chirped rotary waveform** ($`115 \pm 93.6`$ A at 1.53 Hz with phase-reversal index $`\beta = 1.84`$ rad) that reaches **66.9% homogenization** while holding peak melt temperature at **2549 K**—160 K cooler than a single 460 A arc (2709 K) and 243 K below pure Al boiling (2792 K).
- **Electrode sheath budget & cathode survival:** Coupled Richardson–Schottky thermionic cathode and anode sheath balances yield a total terminal voltage of **16.22 V** for AlloyBot ($`7.19`$ V cathode + $`6.94`$ V 3D column + $`2.10`$ V anode), matching 15–19 V TIG supply telemetry, and show that 2% $`\mathrm{La_2O_3}`$–W electrodes at $`4 \times 115`$ A run at **2430 K** (1265 K below W melting at 3695 K), whereas pure W at $`1 \times 460`$ A exceeds melting (4044 K).

---

## UWPlasma Stack and Upstream Pull Requests

To perform these studies without duplicating solver infrastructure, focused extensions were contributed upstream and verified on both CPU and NVIDIA RTX A4000 GPU:

| Package / PR | Role in This Study | Core Capabilities Used or Added |
| :--- | :--- | :--- |
| **[`uwplasma/SOLVAX`](https://github.com/uwplasma/SOLVAX)** | Numerical backbone | `flux_form_operator` + `pcg_linear_solve` (3D variable-$`\sigma`$ continuity with implicit AD), `fast_diagonal` & `fast_diagonal_schur` (3D vector-potential Poisson & pressure Schur solvers), `aitken_fixed_point` (arc coalescence), `newton_krylov_root` (electrode sheaths), `cubic_spline` ($`\sigma(T)`$ and neutral cross sections) |
| **[`uwplasma/ESSOS#284`](https://github.com/uwplasma/ESSOS/pull/284)** | Kinetic & collisional particle tracing | Neutral-gas `BackgroundSpecies` (`"Ar"`, `"H"`, `"H2"`, `"He"`, scalar $\sigma_0$, or `(E_eV, sigma_m2)` spline tables satisfying Maxwellian detailed balance, Townsend mobility, and Wannier drift energy), Cartesian `ElectricField`, synchronized Verlet–Boris `FullOrbit_Boris`, and `TimeDependentField` with optional $-\partial_t\mathbf{A}$ induction |
| **[`uwplasma/HARTMAX#364`](https://github.com/uwplasma/HARTMAX/pull/364)** | 3D liquid-metal crucible MHD | Free-slip top-surface Marangoni thermocapillary shear (`marangoni`), surface-injected arc current `boundary_current_faces` closing through grounded walls, time-dependent magnetic/current/heat drives with reverse-mode AD, and passive-scalar solute transport (`scalar_diffusivity`, `scalar_variance`) |
| **[`uwplasma/JAX-in-Cell`](https://github.com/uwplasma/JAX-in-Cell)** & **[`PyPIC3D`](https://github.com/uwplasma/PyPIC3D)** | Kinetic electrode sheaths | 1D3V electrostatic/magnetized Chodura PIC sheath verification (`run_sheath_analysis.py`) and two-tier sub-grid + 3D Debye-rescaled cathode-spot PIC coupling architecture |

---

## 1. AlloyBot Geometry

Geometry and currents are extracted from Selvaraj, Boonpetch, Dutta, Pek, and Kube, *"AlloyBot: On-Demand Synthesis of Bulk Alloys by Automatic Arc-Melting"* (Research Square, May 2026, [doi:10.21203/rs.3.rs-9761885/v1](https://doi.org/10.21203/rs.3.rs-9761885/v1); compressed copy in [`reference/`](reference/Selvaraj_Kube_2026_AlloyBot_preprint.pdf)).

AlloyBot uses **four stationary tungsten TIG electrodes** (modified MTI AM-400 chamber, four Everlast 250EX DC supplies) spaced every 90° ($`\phi_k = 45^\circ, 135^\circ, 225^\circ, 315^\circ`$) and tilted $\theta \approx 32^\circ$ from vertical toward a concave copper crucible. In DC electrode-negative (DCEN) operation, each tungsten tip is a cathode (−) and the water-cooled copper hearth is the common grounded anode (+).

| Parameter | Modeled Value | Preprint Source |
| :--- | :--- | :--- |
| Basic crucible inner radius / molten button radius | 20 mm / 10 mm | Fig. 6d (1–5 cm³ buttons) |
| Electrode tip ring radius and height ($`r_{\mathrm{tip}}, z_{\mathrm{tip}}`$) | 8.0 mm, 8.0 mm | Figs. 5d–f, 6b, 6e |
| Unperturbed arc guide radius and length ($`r_{\mathrm{att}}, d_{\mathrm{arc}}`$) | 3.0–3.4 mm, 9.5 mm | Fig. 5e |
| Electrode inclination $\theta$ from vertical | 32° | Figs. 4a, 6b, 6e |
| Uniform melting mode ($`C_{4v}`$ symmetry) | 4 × 115 A (460 A total) | Fig. 6c.1 |
| Modulated stirring mode (clockwise, broken $`C_4`$) | 50 : 20 : 30 : 40 A ratio | Fig. 5i |

Five configurations are compared at fixed total current $`I_{\mathrm{tot}} = 460`$ A:
1. **`1arc_vertical`** ($`C_\infty`$): single vertical 460 A arc on the $z$-axis.
2. **`2arc_tilted`** ($`C_{2v}`$): two opposing tilted 230 A arcs at $\phi = 0^\circ, 180^\circ$.
3. **`4arc_equal`** ($`C_{4v}`$): AlloyBot uniform melting mode (4 × 115 A).
4. **`4arc_modulated`** (broken $`C_4`$): Fig. 5i stirring ratio scaled to 460 A (65.7, 164.3, 131.4, 98.6 A).
5. **`4arc_cusp`** ($`D_{2d}`$, control): alternating polarity (+115, −115, +115, −115 A; zero net return current).

---

## 2. Electromagnetic Fields

Filamentary reference fields are implemented in [`fields_alloybot.py`](fields_alloybot.py) as JAX-differentiable ESSOS classes (`ArcMagneticField` and `ArcElectricField`), and generalized to 3D distributed variable-conductivity fields in Section 6.

### Magnetic Field

Each closed current path—common hearth return along $+z$, radial spread in the molten droplet, plasma arc ($`a_{\mathrm{arc}} = 1.5`$ mm), and tungsten shaft ($`a_{\mathrm{cond}} = 2.0`$ mm)—is summed via the regularized Biot–Savart expression for straight segments $`\mathbf{a}_j \to \mathbf{b}_j`$ with unit tangent $`\hat{\mathbf{t}}_j`$:

```math
\mathbf{B}(\mathbf{r}) = \frac{\mu_0}{4\pi} \sum_j I_j \frac{\hat{\mathbf{t}}_j \times \mathbf{R}_{a,j}}{\rho_j^2 + a_j^2} \left( \frac{\mathbf{R}_{a,j}\cdot\hat{\mathbf{t}}_j}{\sqrt{|\mathbf{R}_{a,j}|^2 + a_j^2}} - \frac{\mathbf{R}_{b,j}\cdot\hat{\mathbf{t}}_j}{\sqrt{|\mathbf{R}_{b,j}|^2 + a_j^2}} \right)
```

where $`\mathbf{R}_{a,j} = \mathbf{r} - \mathbf{a}_j`$, $`\mathbf{R}_{b,j} = \mathbf{r} - \mathbf{b}_j`$, and $`\rho_j = |\mathbf{R}_{a,j} - (\mathbf{R}_{a,j}\cdot\hat{\mathbf{t}}_j)\hat{\mathbf{t}}_j|`$. Current conservation at every node keeps $`\nabla\cdot\mathbf{B} \sim 10^{-16}`$ outside the cores while keeping `jax.jacfwd` derivatives smooth everywhere.

### Electrostatic Field

A DC argon TIG arc drops 15–19 V total across thin cathode/anode sheaths plus the bulk plasma column (Hsu et al. 1983; Tanaka & Lowke 2007). For kinetic particle tracing in the bulk column, we model $\Phi(\mathbf{r})$ above the grounded hearth ($z = 0$) using cathode-tip charges at $`\mathbf{p}_{\mathrm{tip},k}`$ paired with opposite images at $`\tilde{\mathbf{p}}_{\mathrm{tip},k} = (x_k, y_k, -z_k)`$:

```math
\Phi(\mathbf{r}) = \sum_{k=1}^{N_e} q_k \left( \frac{1}{\sqrt{|\mathbf{r}-\mathbf{p}_{\mathrm{tip},k}|^2 + \epsilon^2}} - \frac{1}{\sqrt{|\mathbf{r}-\tilde{\mathbf{p}}_{\mathrm{tip},k}|^2 + \epsilon^2}} \right), \qquad \mathbf{E}(\mathbf{r}) = -\nabla\Phi(\mathbf{r})
```

The charges $`q_k`$ are solved linearly so that $`\Phi = -V_{\mathrm{bulk}}`$ (baseline 4.0 V) on each 3.2 mm tip surface, enforcing $\Phi(x, y, 0) = 0$ identically on the hearth.

### Field Comparison ($`I_{\mathrm{tot}} = 460`$ A, $`V_{\mathrm{bulk}} = 4.0`$ V)

| Configuration | Symmetry | Mean $B$ (mT) | Peak $B$ (mT) | On-Axis $B$ at $z=4$ mm (mT) | $e^-$ $\rho_L$ at 1.5 eV (mm) | Peak Single-Arc $\Delta P_M$ (Pa) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `1arc_vertical` | $`C_\infty`$ | 12.43 | 30.49 | 0.00 | 0.33 | 2994 |
| `2arc_tilted` | $`C_{2v}`$ | 8.71 | 20.02 | 0.00 | 0.47 | 748 |
| `4arc_equal` | $`C_{4v}`$ | 7.09 | 15.24 | 0.00 | 0.58 | 187 |
| `4arc_modulated` | Broken $`C_4`$ | 7.45 | 17.49 | 3.46 | 0.55 | 382 |
| `4arc_cusp` | $`D_{2d}`$ | 4.78 | 9.31 | 0.00 | 0.86 | 187 |

![3D Magnetic Field Topology](figures/fig1_magnetic_fields.png)

![Electrostatic Potential and Radial Magnetic Wells](figures/fig2_electric_and_wells.png)

In `1arc_vertical`, purely azimuthal field lines have inward curvature and inward $\nabla B$, driving electron drifts monotonically down into the hearth. In `4arc_equal`, the four converging currents form a four-pointed star minimum-$`B`$ well inside $r \lesssim 5$ mm bounded by a 10–14 mT magnetic wall and an outer azimuthal Z-pinch sheath ($r > 8$ mm). Breaking $`C_4`$ symmetry (`4arc_modulated`) shifts the null off-axis and raises the central field to 3.46 mT. Removing the net return current (`4arc_cusp`) eliminates the outer sheath, leaving open radial cusp loss cones.

---

## 3. Collisionless Confinement and Scaling

Trajectories are integrated in [`run_essos_confinement.py`](run_essos_confinement.py) with ESSOS (`Particles`, `Tracing`, `GuidingCenterMu`) and Diffrax (`Tsit5`, `rtol=1e-6`, `atol=1e-8`) for $N = 512$ particles initialized uniformly in the central plasma zone ($r \in [1.5, 7.0]$ mm, $z \in [1.5, 7.5]$ mm) with isotropic 3D velocities. Loss boundaries are the crucible cylinder ($r = 15$ mm, $z = 18$ mm) and the molten hearth ($z = 0.2$ mm).

- **Electrons (1.5 eV):** $`v_0 = 7.26 \times 10^5`$ m/s, free-streaming transit $`\tau_0 = R/v_0 = 20.65`$ ns.
- **$`\mathrm{Ar}^+`$ ions (1.0 eV):** $`v_0 = 2.20 \times 10^3`$ m/s, $`\tau_0 = 6.82`$ μs (unmagnetized, $`\rho_{L,i} \approx 73\text{--}190`$ mm).

For guiding-center runs with $\mathbf{E} \neq 0$, we use ESSOS's 5-state `GuidingCenterMu` ($\dot{\mu} = 0$) rather than 4-state `GuidingCenter` (which assumes constant kinetic energy and breaks when $`E_\parallel \neq 0`$). Both `GuidingCenterMu` and Full-Orbit conserve $H = K + q\Phi$ to median $`\lvert\Delta H\rvert/K_0 \le 2.7 \times 10^{-5}`$.

### Confinement Summary ($`I_{\mathrm{tot}} = 460`$ A, $`V_{\mathrm{bulk}} = 4.0`$ V, $N = 512$)

| Configuration | GC B-Only $e^-$ $\bar{\tau}$ (ns) | GC-μ B+E $e^-$ $\bar{\tau}$ (ns) | Full-Orbit B-Only $e^-$ $\bar{\tau}$ (ns) | Full-Orbit B+E $e^-$ $\bar{\tau}$ (ns) | Full-Orbit B+E $`\mathrm{Ar}^+`$ $\bar{\tau}$ (μs) | $`\mathrm{Ar}^+`$ Retained at 15 μs | $`\mathrm{Ar}^+`$ Radial Loss |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1arc_vertical` | 219.4 | 153.3 | 209.7 | 146.5 | 9.21 | 17.4% | 28.5% |
| `2arc_tilted` | 373.3 | 192.5 | 252.8 | 177.0 | 9.54 | 21.3% | 37.9% |
| `4arc_equal` | 370.5 | 198.8 | 269.2 | 162.5 | 11.08 | 45.5% | 14.1% |
| `4arc_modulated` | 355.9 | 164.1 | 282.2 | 148.0 | 10.98 | 44.3% | 14.3% |
| `4arc_cusp` | 105.6 | 74.9 | 59.5 | 75.3 | 6.43 | 8.8% | 52.5% |

![ESSOS Confinement Comparison](figures/fig3_confinement_comparison.png)

![Representative 3D Particle Trajectories](figures/fig5_3d_trajectories.png)

- **Pure magnetic confinement:** AlloyBot extends full-orbit electron confinement by 28% (`4arc_equal`, 269 ns) to 35% (`4arc_modulated`, 282 ns) over `1arc_vertical` (210 ns). `4arc_modulated` leads slightly because lifting the central null reduces non-adiabatic $\mu$-scattering (median $`\lvert\Delta\mu\rvert/\mu_0`$ drops from 0.70 to 0.57).
- **Electric field effect:** At $`V_{\mathrm{bulk}} = 4`$ V, electrons entering the 4-arc null demagnetize and accelerate downward to the hearth (81.6% hearth loss, 162.5 ns). Meanwhile, the four negative cathode tips trap $`\mathrm{Ar}^+`$ ions 2.6× more effectively than 1-arc (45.5% vs. 17.4% at 15 μs) and cut radial ion escape in half (14.1% vs. 28.5%).
- **Shared hearth return:** Removing the net return current (`4arc_cusp`) drops electron confinement 4.5× (59.5 ns) and ion retention 5× (8.8%).

### Parameter Sweeps ($N = 256$, Full-Orbit)

![Parameter Sweeps](figures/fig4_parameter_sweeps.png)

- **Current (100–1840 A, panel a):** Below ~150 A, $`\rho_{L,e}`$ approaches the well width and all geometries behave similarly. Across 230–920 A, AlloyBot outperforms 1-arc by 25–41%.
- **Bulk voltage (0–10 V, panel b):** For low bulk column drops ($`V_{\mathrm{bulk}} \le 1.5`$ V), `4arc_equal` confines electrons 58% longer than 1-arc (283 vs. 179 ns). Higher $`V_{\mathrm{bulk}}`$ sweeps electrons into the hearth while raising $`\mathrm{Ar}^+`$ retention up to 66% at 10 V.
- **Tilt angle (15°–55°, panel c):** Steep angles ($\le 22^\circ$) increase downward $`E_z`$ sweep and block top optical access; shallow angles ($\ge 45^\circ$) degrade both $`\mathrm{Ar}^+`$ retention (30.5% to 14.5%) and hearth energy coupling (55% to 39%). AlloyBot's ~32° tilt sits at the peak of B+E electron confinement (165 ns) and on the $`\mathrm{Ar}^+`$ retention plateau (45.7%) with 82.4% hearth coupling.

### Animations

**Movie 1 — Full-orbit 1.5 eV electron confinement (B-only):** 1-Arc Vertical vs. AlloyBot 4-Arc Equal vs. 4-Arc Alternating Cusp ([MP4](movies/movie1_electron_orbits.mp4)).

![Electron Orbits Animation](movies/movie1_electron_orbits.gif)

**Movie 2 — Full-orbit 1.0 eV Ar+ electrostatic trapping (B+E, 4 V):** 1-Arc Vertical vs. AlloyBot 4-Arc Equal ([MP4](movies/movie2_ion_trapping.mp4)).

![Ion Trapping Animation](movies/movie2_ion_trapping.gif)

**Movie 3 — AlloyBot Fig. 5i modulated stirring mode:** Orbiting magnetic null and rotating current wave in the $z = 4$ mm midplane ([MP4](movies/movie3_modulated_stirring.mp4)).

![Modulated Stirring Animation](movies/movie3_modulated_stirring.gif)

---

## 4. Validity of the Guiding-Center Approximation

Guiding-center perturbation theory (Northrop 1963; Littlejohn 1983; Boozer 2004) requires the adiabaticity parameter to stay small everywhere along the orbit:

```math
\epsilon_{\mathrm{GC}}(\mathbf{r}) = \max\!\left(\rho_L \frac{|\nabla B|}{B},\; \rho_L |\boldsymbol{\kappa}|\right) \ll 1
```

Magnetic moment $\mu$ stays well conserved for $`\epsilon_{\mathrm{GC}} \lesssim 0.1`$, while non-adiabatic scattering becomes order unity for $`\epsilon_{\mathrm{GC}} \gtrsim 0.3`$ (Hastie, Hobbs & Taylor 1969; Chirikov 1979).

Outside the 1.5 mm core of `1arc_vertical`, $`B_\phi = \mu_0 I / (2\pi r)`$ and $`\lvert\nabla B\rvert/B = \lvert\boldsymbol{\kappa}\rvert = 1/r`$, so radius cancels identically:

```math
\epsilon_{\mathrm{GC}}^{\text{1-arc}} = \frac{2\pi m v}{\mu_0 |q| I} \approx
\begin{cases}
0.045 & \text{for 1.5 eV electrons} \\
10.3 & \text{for 1.0 eV Ar}^+ \text{ ions}
\end{cases}
```

In `4arc_equal`, the outer sheath ($r \gtrsim 8$ mm) encloses the same 460 A and maintains $`\epsilon_{\mathrm{GC}} \approx 0.04\text{--}0.08`$, but near the four-fold axis $B \propto r^3$, driving $`\epsilon_{\mathrm{GC}} \propto r^{-4} \to \infty`$ across the central well.

In [`analyze_gc_validity.py`](analyze_gc_validity.py), we map $`\epsilon_{\mathrm{GC}}`$ across the plasma core ($r \le 12$ mm, $z \in [1, 10]$ mm) and compare $N = 256$ phase-matched pairs (`GuidingCenterMu` vs. Full-Orbit initialized with `essos.dynamics.gc_to_fullorbit`):

| Configuration | Valid Vol. ($`\epsilon_{\mathrm{GC}} < 0.1`$) | Invalid Vol. ($`\epsilon_{\mathrm{GC}} \ge 0.3`$) | $e^-$ Median / p90 $`\epsilon_{\mathrm{GC}}`$ | $`\mathrm{Ar}^+`$ Median $`\epsilon_{\mathrm{GC}}`$ | Lifetime Corr. $r$ (B / B+E) | Median $`\max \lvert \Delta\mu \rvert / \mu_0`$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `1arc_vertical` | 98.7% | 0.1% | 0.047 / 0.053 | 10.3 | 0.99 / 0.99 | 0.07 |
| `2arc_tilted` | 77.2% | 7.6% | 0.059 / 0.240 | 13.0 | 0.70 / 0.74 | 0.14 |
| `4arc_equal` | 58.3% | 24.1% | 0.078 / 1.787 | 17.1 | 0.63 / 0.55 | 0.16 |
| `4arc_modulated` | 59.9% | 17.5% | 0.075 / 0.545 | 16.4 | 0.58 / 0.66 | 0.21 |
| `4arc_cusp` | 6.9% | 46.3% | 0.280 / 0.537 | 61.7 | — | — |

![Guiding-Center Validity Analysis](figures/fig6_gc_validity.png)

**Movie 4 — Orbit-by-orbit comparison (ESSOS Guiding-Center in red vs. Exact Full-Orbit in blue):** 1-Arc Vertical (valid), AlloyBot 4-Arc Outer Sheath (0.20 mm max error over 220 ns), and AlloyBot 4-Arc Inner Well (non-adiabatic breakdown) ([MP4](movies/movie4_gc_vs_fullorbit.mp4)).

![GC vs Full-Orbit Comparison](movies/movie4_gc_vs_fullorbit.gif)

Guiding-center is **accurate for electrons in `1arc_vertical`** ($r = 0.99$; the +10.7% mean lifetime bias is a finite-Larmor-radius boundary shift where the gyro-orbit contacts the hearth one $\rho_L$ earlier) and **locally accurate in AlloyBot's outer sheath** (0.20 mm error over 220 ns at $`r_0 = 9.5`$ mm). It **breaks down inside the 4-arc central well** (24.1% invalid volume; at $`r_0 = 3.4`$ mm, $`\max \lvert\Delta\mu\rvert/\mu_0 = 136.8`$ and the full-orbit electron escapes in 23.9 ns while GC predicts 66.0 ns on a different path) and is **invalid everywhere for $`\mathrm{Ar}^+`$ ions**. Full-orbit integration is therefore required for quantitative confinement predictions.

---

## 5. Collisional Transport with Background Species

[`run_collisional_study.py`](run_collisional_study.py) couples a symplectic Boris pusher ($\mathbf{E} + \mathbf{v}\times\mathbf{B}$) to the exact Itô Fokker–Planck Coulomb operator from **`essos.background_species`** (`BackgroundSpecies`, NRL Coulomb logarithm, $`\nu_s`$, $`\nu_D`$, $`\nu_\parallel`$, and $`\mathrm{d}\nu_\parallel/\mathrm{d}v`$):

```math
\mathrm{d}\mathbf{v}_{\mathrm{coll}} = \left(-\nu_s + 2\nu_\parallel - \nu_D + \frac{1}{2}v\frac{\mathrm{d}\nu_\parallel}{\mathrm{d}v}\right)\mathbf{v}\,\mathrm{d}t + v\sqrt{\nu_\parallel\,\mathrm{d}t}\,(\hat{\mathbf{v}}\cdot\mathrm{d}\mathbf{W})\,\hat{\mathbf{v}} + v\sqrt{\nu_D\,\mathrm{d}t}\,\left[\mathrm{d}\mathbf{W} - (\hat{\mathbf{v}}\cdot\mathrm{d}\mathbf{W})\,\hat{\mathbf{v}}\right]
```

**Operator checks:**
- *Detailed balance:* In open space ($E = 0$, $`n_e = 10^{18}\ \mathrm{m}^{-3}`$, $`T_e = 1.5`$ eV), electrons initialized at 1.50 eV relax smoothly toward 2.11 eV (Maxwellian equilibrium $\frac{3}{2}T_e = 2.25$ eV).
- *ESSOS cross-check:* At $`n_e = 10^{18}\ \mathrm{m}^{-3}`$ (`4arc_equal`, B-only), ESSOS native `Tracing(model='FullOrbitCollisions')` gives $\bar{\tau} = 198.6$ ns vs. 204.1 ns from the Boris + Itô integrator (2.7% agreement, ~100× faster).

### Coulomb Collisionality Scan ($N = 256$, Pure Ar: $`T_e = 1.5`$ eV, $`T_i = 1.0`$ eV)

| Density $`n_e`$ ($`\mathrm{m}^{-3}`$) | Hall $`\beta_e`$ (4-arc) | $e^-$ $`\lambda_{\mathrm{mfp}}`$ (mm) | $e^-$ B-Only $\bar{\tau}$ (1 / 4 / 4-Mod, ns) | $e^-$ B+E $\bar{\tau}$ (1 / 4 / 4-Mod, ns) | $`\mathrm{Ar}^+`$ B+E Retained at 15 μs (1 / 2 / 4-Arc) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 0 | $\infty$ | $\infty$ | 210 / 285 / 275 | 132 / 168 / 155 | 14.1% / 21.5% / 47.7% |
| $`10^{17}`$ | 333 | 194 | 225 / 309 / 270 | 151 / 138 / 126 | 21.1% / 26.2% / 43.8% |
| $`10^{18}`$ | 37.2 | 21.7 | 177 / 200 / 210 | 141 / 111 / 114 | 35.9% / 35.2% / 47.3% |
| $`10^{19}`$ | 4.21 | 2.45 | 131 / 148 / 146 | 115 / 103 / 116 | 47.3% / 50.8% / 63.7% |
| $`10^{20}`$ | 0.49 | 0.28 | 178 / 155 / 169 | 140 / 112 / 115 | — |

![Collisional Transport and Hearth Footprints](figures/fig7_collisional_transport.png)

**Movie 5 — Collisional electron transport in AlloyBot 4-Arc (B+E):** $`n_e = 0`$ vs. $`10^{18}`$ vs. $`10^{19}\ \mathrm{m}^{-3}`$ ([MP4](movies/movie5_collisional_transport.mp4)).

![Collisional Electron Transport Animation](movies/movie5_collisional_transport.gif)

- **Hall transition:** In pure $\mathbf{B}$, intermediate collisions ($`n_e = 10^{18}\text{--}10^{19}\ \mathrm{m}^{-3}`$, $`\beta_e = 37 \to 4.2`$) enhance cross-field transport ($`D_\perp \sim \rho_L^2\nu_D`$) while keeping AlloyBot 13–19% ahead of 1-arc. Once $`\beta_e < 1`$ ($`n_e = 10^{20}\ \mathrm{m}^{-3}`$), diffusive trapping ($`D \propto 1/\nu_D`$) turns $\bar{\tau}$ back upward across all geometries.
- **Collisional $`\mathrm{Ar}^+`$ trapping & metal-vapor seeding:** Slowing-down drag ($`\nu_s`$) damps ions inside the four-cathode potential well, lifting 15 μs retention to **63.7%** at $`n_e = 10^{19}\ \mathrm{m}^{-3}`$. Replacing 40% of ionic charge with $`\mathrm{Ti}^{2+}`$ metal vapor ($`Z_{\mathrm{eff}} = 1.4`$; Murphy 2010) shifts electron residence time by less than 5%.

---

## 6. Self-Consistent 3D Arc Continuity and Coalescence

In Sections 2–5, arc paths were prescribed as straight filaments. In reality, four parallel-sense DCEN arcs attract each other magnetically while Ohmic heating raises electrical conductivity $\sigma(T)$ inside their shared central overlap zone. [`run_self_consistent_arc.py`](run_self_consistent_arc.py) solves the coupled 3D variable-conductivity current continuity, vector-potential Ampère system, and Elenbaas–Heller thermal balance natively in JAX on a $`44 \times 44 \times 28`$ Cartesian domain ($`32 \times 32 \times 11.2\ \mathrm{mm}^3`$) using **`SOLVAX`**:

```math
-\nabla\cdot\!\left[\sigma(T)\nabla\Phi\right] = S_I(\mathbf{r}), \qquad \mathbf{J} = -\sigma(T)\nabla\Phi, \qquad -\nabla^2\mathbf{A} = \mu_0\mathbf{J}, \qquad \mathbf{B} = \nabla\times\mathbf{A} + \mathbf{B}_{\mathrm{shaft}}
```

- **Solvers & differentiability:** Elliptic current continuity is solved via `solvax.flux_form_operator` (`pcg_linear_solve` with Jacobi preconditioning and `jax.custom_vjp` implicit differentiation; grounded Dirichlet hearth $\Phi(x, y, 0) = 0$, insulating crucible walls), 3D self-field via `solvax.fast_diagonal`, LTE Argon + Ti/Al vapor $\sigma(T)$ via `solvax.cubic_spline` (Murphy 2010), and coupled root coalescence via `solvax.aitken_fixed_point`.
- **Conservation & exact implicit AD:** Integrated anode current matches injected cathode current to machine tolerance ($`I_{\mathrm{anode}} = -460.0000`$ A across all geometries). Reverse-mode `jax.grad` of anode current-centroid position with respect to electrode current ($`\partial x_c / \partial I_1 = +4.1732\ \mu\mathrm{m/A}`$) matches central finite differences to **$1.21 \times 10^{-6}$ relative error**.

### 3D Self-Consistent Arc Comparison ($`I_{\mathrm{tot}} = 460`$ A)

| Configuration | Column Drop $`V_{\mathrm{col}}`$ (V) | Peak $`T_{\max}`$ (K) | Midplane Axis $T$ (K) | Axis $\sigma$ (S/m) | Peak Anode $`\lvert J_z \rvert`$ ($`\mathrm{MA/m^2}`$) | Peak Anode $`q_{\max}`$ ($`\mathrm{MW/m^2}`$) | Coalesced Root $`r_{\mathrm{root}}`$ (mm) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1arc_vertical` | 9.72 | 15,343 | 14,045 | 7493 | 13.70 | 267.7 | 0.00 |
| `2arc_tilted` | 9.43 | 10,748 | 6089 | 252 | 7.28 | 158.6 | 2.05 |
| `4arc_equal` | 6.94 | 11,815 | 8345 | 1410 | 3.07 | 146.5 | 1.75 |
| `4arc_modulated` | 7.72 | 11,855 | 8242 | 1321 | 3.76 | 148.4 | 1.77 |

### Mechanism Ablation: Why AlloyBot's Four Arcs Merge into a Central Plume (`4arc_equal`, 460 A)

| Physics Included | Root Radius $`r_{\mathrm{root}}`$ (mm) | Core Current Share ($r < 3$ mm) | Midplane Axis $T$ (K) | Midplane Axis $\sigma$ (S/m) | Peak Anode $`q_{\max}`$ ($`\mathrm{MW/m^2}`$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Unperturbed geometric guide | 3.40 | 11.8% | 1630 | 8.0 | 236.6 |
| Ohmic $\sigma(T)$ bootstrap only ($\mathbf{J}\times\mathbf{B} = 0$) | 3.40 | 10.1% | 6862 | 485 | 118.7 |
| $\mathbf{J}\times\mathbf{B}$ Lorentz pinch only (fixed guide $T$) | 3.40 | 11.8% | 1630 | 8.0 | 236.6 |
| **Coupled $\mathbf{J}\times\mathbf{B}$ + Ohmic $\sigma(T)$ (pure Ar)** | **1.72** | **18.3%** | **8818** | **1437** | **151.3** |
| **Coupled $\mathbf{J}\times\mathbf{B}$ + Ohmic $\sigma(T)$ (Ar + 1% Ti/Al vapor)** | **1.75** | **17.4%** | **8345** | **1410** | **146.5** |

![Self-Consistent 3D Arc Continuity and Coalescence](figures/fig8_self_consistent_arc.png)

**Movie 6 — 3D self-consistent arc pinch coalescence (60 → 600 A ramp) and 460 A rotary current wave:** Midplane plasma temperature + self-magnetic streamlines (left) and coalesced anode current footprint $`\lvert J_z(x,y,0)\rvert`$ (right) ([MP4](movies/movie6_arc_pinch_coalescence.mp4)).

![3D Arc Pinch Coalescence Animation](movies/movie6_arc_pinch_coalescence.gif)

- **Ampère–Ohmic bootstrap synergy:** Neither $\mathbf{J}\times\mathbf{B}$ deflection at fixed cold-core conductivity nor Ohmic conduction without magnetic deflection moves the anode roots ($`3.40`$ mm). When coupled, inward Lorentz deflection raises inter-arc Ohmic heating above the ~7000 K Argon ionization knee, igniting a conductive central bridge ($`T_{\mathrm{axis}} = 8345`$ K, $`\sigma_{\mathrm{axis}} = 1410\ \mathrm{S/m}`$) that pulls the four anode roots inward by **49%** ($`3.40 \to 1.75`$ mm at 460 A; $`3.32 \to 1.59`$ mm across 60–600 A). This reproduces the bright coalesced central plume photographed in Selvaraj et al. Fig. 5e while keeping peak anode heat flux **1.83× lower** than a single 460 A arc ($`146.5`$ vs. $`267.7\ \mathrm{MW/m^2}`$).

---

## 7. Partially Ionized Argon Transport Across Pressure

To close the gap between low-density Coulomb tracing (Section 5) and AlloyBot's sub-atmospheric/atmospheric Argon backfill (500–700 mbar), we evaluated `uwplasma/NEUTRAX` (which targets tokamak-edge fluid neutral recycling rather than velocity-space particle Monte Carlo) and implemented native neutral-species Fokker–Planck collisions directly in **`ESSOS`** ([`uwplasma/ESSOS#284`](https://github.com/uwplasma/ESSOS/pull/284)).

In `essos.background_species`, neutral species ($`Z_b = 0`$) evaluate energy-dependent momentum-transfer cross sections $\sigma_{\mathrm{mt}}(E)$ via `solvax.cubic_spline` (`bc="not-a-knot"`), including the **0.23 eV Ramsauer–Townsend minimum** in $`e^-\text{--}\mathrm{Ar}`$ scattering (Biagi / LXCat) and energy-dependent $`\mathrm{Ar}^+\text{--}\mathrm{Ar}`$ resonant charge exchange + polarization scattering (Phelps 1991). Including the exact isotropic thermal diffusion floor $`\nu_{D,ab} = [m_b/(m_a+m_b)]^2 \nu_{\mathrm{mt}} + \nu_{\parallel,ab}`$ removes the $\mathbf{v}=\mathbf{0}$ projector singularity and simultaneously satisfies Maxwellian detailed balance, Townsend drift mobility $`\langle\mathbf{v}\rangle = q\mathbf{E}/(m_a\nu_m)`$, and Wannier's (1953) ion drift-heating relation:

```math
\left\langle \frac{1}{2} m_a v^2 \right\rangle = \frac{3}{2} k_B T_n + \frac{1}{2}(m_a + m_n) v_d^2
```

### Argon Periphery Transport Scan ($`T_e = 1.2`$ eV, $`T_i = 0.25`$ eV, $`T_n = 0.12`$ eV; [`run_neutral_pressure_scan.py`](run_neutral_pressure_scan.py))

| Chamber $`p_{\mathrm{Ar}}`$ (mbar) | Neutral $`n_{\mathrm{Ar}}`$ ($`\mathrm{m}^{-3}`$) | $`\nu_{e,\mathrm{Ar}}`$ ($`\mathrm{s}^{-1}`$) | $`\nu_{\mathrm{Ar^+,\mathrm{Ar}}}`$ ($`\mathrm{s}^{-1}`$) | Electron Hall $`\beta_e`$ | $e^-$ $`\lambda_{\mathrm{mfp}}`$ (mm) | $`\mathrm{Ar}^+`$ $`\lambda_{\mathrm{mfp}}`$ (mm) | Anisotropy $`\sigma_\perp / \sigma_\parallel`$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0.01 | $`1.29 \times 10^{19}`$ | $`1.97 \times 10^5`$ | $`1.36 \times 10^4`$ | 98.2 | 51.7 | 30.4 | $`1.04 \times 10^{-4}`$ |
| 0.10 | $`1.29 \times 10^{20}`$ | $`1.97 \times 10^6`$ | $`1.36 \times 10^5`$ | 11.1 | 5.83 | 3.40 | $`8.07 \times 10^{-3}`$ |
| **1.00** | $`1.29 \times 10^{21}`$ | $`1.97 \times 10^7`$ | $`1.36 \times 10^6`$ | **1.27** | **0.67** | **0.39** | **0.382** |
| 10.0 | $`1.29 \times 10^{22}`$ | $`1.97 \times 10^8`$ | $`1.36 \times 10^7`$ | 0.15 | 0.079 | 0.045 | 0.978 |
| 100 | $`1.29 \times 10^{23}`$ | $`1.97 \times 10^9`$ | $`1.36 \times 10^8`$ | 0.018 | $`9.5 \times 10^{-3}`$ | $`5.3 \times 10^{-3}`$ | 0.9997 |
| **700 (AlloyBot)** | $`9.18 \times 10^{23}`$ | $`1.40 \times 10^{10}`$ | $`9.66 \times 10^8`$ | **0.0051** | **$`2.7 \times 10^{-3}`$** | **$`1.1 \times 10^{-3}`$** | **0.99997** |

![Partially Ionized Argon Transport Scan](figures/fig9_essos_neutral_pressure_scan.png)

- **Exact kinetic-to-MHD crossover:** Electron gyromotion decouples from collisions below **$`p_{\mathrm{Ar}} \approx 1.3`$ mbar** ($`\beta_e > 1`$, relevant to vacuum-arc remelting and low-pressure glow/hollow-cathode pre-ionizers). Above 10 mbar ($`\beta_e \le 0.15`$), cross-field conductivity isotropizes ($`\sigma_\perp / \sigma_\parallel > 0.978`$), justifying the scalar-conductivity 3D `SOLVAX` arc model in Section 6 and resistive `HARTMAX` pool model in Section 8 at AlloyBot's 700 mbar operating point.

---

## 8. Coupled 3D Molten-Pool MHD and Waveform Optimization

Using the coalesced 4-arc anode profiles ($`r_{\mathrm{root}}/R_{\mathrm{pool}} = 0.175`$), [`optimize_alloybot_stirring.py`](optimize_alloybot_stirring.py) models a 20 mm diameter $\times$ 5 mm deep molten Ti–6Al–4V button ($`T_{\mathrm{liq}} = 1933`$ K) in **`HARTMAX`** ([`uwplasma/HARTMAX#364`](https://github.com/uwplasma/HARTMAX/pull/364)):

- **Coupled melt physics:** Incompressible Navier–Stokes + projection Schur solver (`solvax.fast_diagonal_schur`) with water-cooled no-slip bottom/side crucible walls ($T = T_{\mathrm{liq}}$, grounded electric potential $\Phi = 0$), a free-slip top melt surface driven by Marangoni thermocapillary shear $`\mu\,\partial_z \mathbf{u}_\parallel = (\partial\gamma/\partial T)\nabla_\parallel T`$, surface-injected 4-arc current density $`J_z(x,y,H,t)`$ (`boundary_current_faces`, conserving $`\nabla\cdot\mathbf{J} = 0`$ to $`1.8 \times 10^{-13}`$), 3D $\mathbf{J}\times\mathbf{B}$ Lorentz force, Boussinesq buoyancy, and passive-scalar advection–diffusion of an initially segregated refractory solute addition ($c(\mathbf{r},0)$, e.g. Nb/V/Ta tracer).
- **Homogenization metric:** Volumetric solute variance reduction $`1 - \sigma_c^2(t)/\sigma_c^2(0)`$ computed via `hartmax.thermal.scalar_variance`.

### 3D Molten-Pool Physics Matrix ($`I_{\mathrm{tot}} = 460`$ A, 120-Step Verification Horizon)

| Crucible Regime | Solute Variance $`\sigma_c^2/\sigma_0^2`$ | Homogenization (%) | Peak Melt $`T_{\max}`$ (K) | Superheat $`T_{\max}-T_{\mathrm{liq}}`$ (K) | Peak / RMS $u$ (mm/s) | Max $`\lvert\nabla\cdot\mathbf{J}\rvert`$ Residual |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `1arc_460A_static` | 0.350 | 65.0% | **2709** | 776 | 151.2 / 37.4 | $`1.78 \times 10^{-13}`$ |
| `4arc_equal_static` (clean melt, $`\gamma_T < 0`$) | 0.381 | 61.9% | 2514 | 581 | 114.3 / 30.9 | $`1.49 \times 10^{-13}`$ |
| `4arc_fig5i_rotary_1p2Hz` (steady $m=1$) | 0.355 | 64.5% | 2539 | 606 | 113.4 / 31.3 | $`1.56 \times 10^{-13}`$ |
| `4arc_lorentz_only` ($`\gamma_T = 0`$) | 0.530 | 47.0% | 2590 | 657 | 21.0 / 5.4 | $`1.53 \times 10^{-13}`$ |
| `4arc_marangoni_only` ($\mathbf{J}\times\mathbf{B} = 0$) | 0.560 | 44.0% | 1980 | 47 | 9.0 / 2.2 | 0 |
| `4arc_oxygen_surfactant_rev` ($`\mathrm{O}_2 > 80`$ ppm, $`\gamma_T > 0`$) | 0.418 | **58.2%** | 2577 | 644 | 110.5 / 22.8 | $`1.71 \times 10^{-13}`$ |
| **`4arc_optimized_dual_waveform` (JAX AD)** | **0.331** | **66.9%** | **2549** | **616** | **132.4 / 32.1** | $`1.74 \times 10^{-13}`$ |

![3D HARTMAX Crucible MHD Regimes](figures/fig10_hartmax_crucible_mhd.png)

### Differentiable Waveform Optimization & Programmable Recipe for AlloyBot

We parameterize the four DCEN supply currents ($`k = 1,2,3,4`$ at $`\phi_k = 45^\circ + 90^\circ(k-1)`$) with an **exact iso-current** basis ($`\sum_{k=1}^4 I_k(t) \equiv 4 I_{\mathrm{base}} = 460`$ A whenever $`I_k > I_{\min}`$):

```math
I_k(t) = I_{\mathrm{base}} + \Delta I_1 \cos\!\left[2\pi f_1 t + \beta_{\mathrm{chirp}}\sin(\pi f_1 t) - \phi_k\right] + \Delta I_2 \cos\!\left(2\pi f_2 t - 2\phi_k\right)
```

subject to a smooth $`I_{\min} = 12`$ A pilot-arc floor so no TIG torch extinguishes. Differentiating the 64-step 3D `HARTMAX` trajectory end-to-end via `jax.value_and_grad` + `optax.adam` (verified on NVIDIA RTX A4000 GPU, reducing gradient norm from $`4.82 \times 10^{-3}`$ to $`2.86 \times 10^{-4}`$) yields a concrete stirring recipe directly programmable on AlloyBot's four Everlast 250EX supplies:

| Waveform Parameter | Preprint Fig. 5i Rotary | JAX-Optimized Chirped Rotary | Physical Role |
| :--- | :---: | :---: | :--- |
| Per-electrode DC base $`I_{\mathrm{base}}`$ | 115.0 A | **115.0 A** | Fixes total furnace power ($`I_{\mathrm{tot}} = 460`$ A) |
| Dipole rotary amplitude $`\Delta I_1`$ | 48.0 A | **93.6 A** | Sweeps each supply across 22–209 A (within 250 A supply limit) |
| Rotary frequency $`f_1`$ | ~1.0–1.2 Hz | **1.53 Hz** | Matches crucible eddy turnover time ($`D/u_{\mathrm{rms}} \approx 0.65`$ s) |
| Phase-reversal chirp $`\beta_{\mathrm{chirp}}`$ | 0.0 rad | **+1.84 rad** | Periodically reverses rotation to break closed vortex islands (chaotic advection) |
| Quadrupole amplitude $`\Delta I_2`$ ($`f_2`$) | 0.0 A | **0.45 A (0.47 Hz)** | Optimizer suppresses $m=2$ squeezing in favor of full-pool $m=1$ chirped swirl |

![Differentiable HARTMAX Waveform Optimization](figures/fig11_waveform_optimization.png)

**Movie 7 — 3D `HARTMAX` molten-pool mixing comparison:** Top surface temperature & flow (top row), vertical solute cross-section $c(x,0,z,t)$ (bottom row), and real-time variance decay $`\sigma_c^2(t)/\sigma_c^2(0)`$ comparing Static 4-Arc, Preprint Fig. 5i Rotary, and JAX-Optimized Chirped Rotary ([MP4](movies/movie7_hartmax_pool_mixing.mp4)).

![3D HARTMAX Pool Mixing Animation](movies/movie7_hartmax_pool_mixing.gif)

- **Why chirped rotary beats steady rotary and single-arc:** Steady unidirectional rotation (`4arc_fig5i_rotary_1p2Hz`) establishes a single co-rotating vortex whose closed streamlines trap solute near the bottom corner (64.5% mixed). Adding phase-reversal modulation ($`\beta_{\mathrm{chirp}} = 1.84`$ rad, Fig. 11c) rocks and reverses the off-axis stagnation point every ~0.65 s (analogous to Aref's blinking-vortex chaotic advection), boosting homogenization to **66.9%**—exceeding even `1arc_460A_static` (65.0%) while keeping peak surface temperature **160 K lower** (2549 K vs. 2709 K, well below Al's 2792 K normal boiling point).
- **Trace oxygen sensitivity (Heiple–Roper effect):** Dissolved oxygen or sulfur above ~80 ppm in liquid Ti/Fe/Ni alloys reverses $`\partial\gamma/\partial T`$ from negative to positive (Heiple & Roper 1982). Column 4 of Fig. 10 shows that $`\partial\gamma/\partial T > 0`$ flips surface streamlines inward, opposing outward thermal spreading and cutting homogenization by **6.3 percentage points** (64.5% to 58.2%). Pre-melting a Ti/Zr getter button is therefore essential for convective mixing, not solely for alloy purity.

---

## 9. Electrode Sheath Physics and PIC Roadmap

To make the electrical and thermal circuit self-consistent from tungsten cathode tip to molten alloy anode, [`run_sheath_analysis.py`](run_sheath_analysis.py) solves the coupled non-LTE cathode and anode sheath balances via `solvax.newton_krylov_root` (Lowke, Morrow & Haidar 1997; Benilov & Marotta 1995) and benchmarks 1D3V kinetic sheaths with **[`JAX-in-Cell`](https://github.com/uwplasma/JAX-in-Cell)**:

```math
J_{\mathrm{rich}}(T_c) = A_R T_c^2 \exp\!\left(-\frac{e\phi_{\mathrm{eff}} - \Delta\phi_{\mathrm{Sch}}(E_c)}{k_B T_c}\right), \qquad V_{\mathrm{tot}} = V_{\mathrm{cath}}(I_k) + V_{\mathrm{col,3D}}(I_{\mathrm{tot}}) + |V_{\mathrm{anode}}|
```

### Electrode-to-Hearth Voltage & Thermal Budget at $`I_{\mathrm{tot}} = 460`$ A

| Configuration & Electrode Material | Per-Tip $`I_k`$ (A) | Spot $`r_{\mathrm{spot}}`$ (mm) | Cathode $`V_{\mathrm{cath}}`$ (V) | 3D Column $`V_{\mathrm{col}}`$ (V) | Anode $`V_{\mathrm{anode}}`$ (V) | **Total $`V_{\mathrm{tot}}`$ (V)** | Tip $`T_{\mathrm{tip}}`$ (K) | Margin to W Melt (3695 K) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1arc_vertical` (2% $`\mathrm{La_2O_3}`$–W, $\phi=2.68$ eV) | 460 | 1.12 | 5.87 | 9.72 | −2.07 | **17.66** | 2495 | +1200 K |
| `1arc_vertical` (Pure W, $\phi=4.54$ eV) | 460 | 1.12 | 5.87 | 9.72 | −2.07 | 17.66 | **4044** | **−349 K (melts!)** |
| **`4arc_equal` (2% $`\mathrm{La_2O_3}`$–W, $\phi=2.68$ eV)** | **115** | **0.62** | **7.19** | **6.94** | **−2.10** | **16.22** | **2430** | **+1265 K** |
| `4arc_equal` (Pure W, $\phi=4.54$ eV) | 115 | 0.62 | 7.19 | 6.94 | −2.10 | 16.22 | 3934 | −239 K (melts!) |

![Electrode Sheath Budget and 1D3V JAX-in-Cell Kinetic PIC](figures/fig12_sheath_pic_analysis.png)

- **Terminal voltage & tungsten contamination:** Combining the 7.19 V cathode fall, 6.94 V 3D column drop (Section 6), and 2.10 V electron-repelling anode fall yields **$`V_{\mathrm{tot}} = 16.22`$ V** at 460 A (16.05–17.86 V across 60–600 A), right inside the 15–19 V operating window of Everlast 250EX TIG supplies. Both rare-earth doping (lanthanated/thoriated W) and 4-way current splitting are required to keep tip temperatures near 2430 K and prevent tungsten droplet spitting into refractory buttons.
- **1D3V `JAX-in-Cell` kinetic verification:** Electrostatic and oblique-$`\mathbf{B}`$ ($`32^\circ`$ Chodura 1982) 1D3V PIC runs confirm positive Debye space-charge formation ($`\lambda_{D,c} = 24`$ nm, $`\lambda_{D,a} = 38`$ nm) and supersonic Bohm ion entry across unmagnetized ($`M_i = 1.31`$), Argon-mass ($`m_{\mathrm{Ar}}/m_e = 73{,}350`$, $`M_i = 1.20`$), and $`32^\circ`$-tilted magnetic presheath ($`M_i = 1.59`$) benchmarks (Fig. 12c–d).

### Architecture for Fully Self-Consistent Sheath–Arc–Pool Coupling (`JAX-in-Cell` + `PyPIC3D`)

At 700 mbar and 460 A, the 9.5 mm arc gap spans **$`L/\lambda_D \approx 3.98 \times 10^5`$ Debye lengths** ($`\omega_{pe} \approx 2.26 \times 10^{13}\ \mathrm{rad/s}`$). A naive 3D explicit PIC grid resolving $\lambda_D$ across the chamber would require $`1.9 \times 10^{19}`$ cells, which is physically unnecessary (since the bulk column is collisional LTE, $`\lambda_{\mathrm{mfp}} \approx 3\ \mu\mathrm{m}`$) and computationally intractable. The highest-accuracy tractable architecture is a **two-tier hybrid**:

1. **Tier 1 — Differentiable 1D3V `JAX-in-Cell` sub-grid Robin boundary surrogate (production furnace runs):** Solve 1D3V `JAX-in-Cell` with thermionic cathode emission and Argon Monte Carlo collisions across a $`40\lambda_D`$ ($`\sim 1\text{--}10\ \mu\mathrm{m}`$, 256-cell, $`2 \times 10^4`$-particle, ~18 ms/point on GPU) boundary normal patch over $`(J_n, T_e, T_{\mathrm{wall}}, \theta_B)`$. Fit the resulting $`(V_{\mathrm{sheath}}, q_{\mathrm{sheath}}, j_i/J_n)`$ response surface with `solvax.cubic_spline` so `SOLVAX` (`flux_form_operator` Robin BC) and `HARTMAX` (`heat_flux` BC) remain end-to-end differentiable with zero PIC noise during gradient optimization.
2. **Tier 2 — Local 3D Debye-rescaled `PyPIC3D` cathode-spot & HF-ignition solver (spot constriction & breakdown):** Use **[`uwplasma/PyPIC3D`](https://github.com/uwplasma/PyPIC3D)** (3D tile-decomposed PIC with Esirkepov charge-conserving current deposition) on a local $`4 \times 4 \times 3\ \mathrm{mm}^3`$ patch around a single tungsten tip with vacuum permittivity rescaling $`\varepsilon_{0,\mathrm{eff}} = s^2 \varepsilon_0`$ ($s = 25$, preserving $`e\Delta\Phi/k_B T_e`$ and Bohm speed $`c_s`$ while coarsening $`\lambda_{D,\mathrm{eff}} \to 0.6\text{--}6\ \mu\mathrm{m}`$): $`384 \times 384 \times 288 = 42.5\times 10^6`$ cells and $`1.36 \times 10^9`$ particles across $`8 \times 8 \times 6`$ tiles on 4–8 GPUs, capturing 3D multi-spot fragmentation and high-frequency streamer ignition before handing off to Tier 1 + `SOLVAX`/`HARTMAX`.

---

## 10. Prioritized Experimental Roadmap for AlloyBot

Ordered by return on effort, the three experiments below test the core quantitative predictions of Sections 6–9 using **existing AlloyBot hardware** (viewport camera, four Everlast 250EX V/I logs, Ar pressure valve, Zr getter, and standard metallographic SEM/EDS):

| Priority & Experiment | Protocol on Existing AlloyBot Hardware | Quantitative Model Prediction Tested |
| :--- | :--- | :--- |
| **1. Optical coalescence & $V\text{--}I$ telemetry ramp** *(Zero hardware changes, ~1 day)* | Ramp symmetric current $`I_{\mathrm{tot}} = 60 \to 500`$ A ($`15 \to 125`$ A/tip) on a water-cooled Cu calibration puck or Ti button at 700 mbar Ar; log per-supply $`V_k(I_k)`$ and top/side camera plume separation. | Anode root radius contracts **~49%** ($`3.32 \to 1.75`$ mm from 60 to 460 A, Fig. 8c) as midplane bridge conductivity ignites above $`I_{\mathrm{tot}} \approx 180\text{--}220`$ A; terminal voltage follows the U-shaped sheath+column curve (**17.9 V → 16.0 V → 16.2 V**, Fig. 12a). |
| **2. Chirped-rotary waveform vs. flip-count trial** *(Software-only supply update, ~2–3 days)* | Melt `Ti–6Al–4V + 5 at.% Nb` (refractory mixing tracer) and `Zr55Cu30Ni5Al10` (volatile Al loss test) under (a) static $`4 \times 115`$ A, (b) Fig. 5i steady 1.2 Hz rotary, and (c) **JAX-optimized chirped rotary** ($`I_k(t) = 115 + 94\cos[2\pi(1.53)t + 1.84\sin(\pi(1.53)t) - \phi_k]`$ A, 30 s dwell) at **1 flip vs. 3 flips**; measure cross-section EDS Nb variance $`\sigma_c^2`$ and gravimetric/EDS $`\Delta m_{\mathrm{Al}}`$. | Chirped rotary cuts residual bottom-corner Nb segregation below steady rotary (**66.9% vs. 64.5% single-dwell homogenization**, Fig. 11d) so **1–2 flips match 3–4 static flips**, while keeping Al mass loss comparable to static 4-arc ($`T_{\max} \approx 2549`$ K $< T_{\mathrm{boil,Al}}$) and far below single-arc 460 A. |
| **3. Getter $\mathrm{O}_2$ sensitivity & Ar pressure scan** *(Existing gas manifold, ~2 days)* | (a) Melt identical Ti–6Al–4V buttons with vs. without Zr-getter pre-melting (varying trace $\mathrm{O}_2$ across ~20–150 ppm); section and measure pool aspect ratio $D/H$ and EDS variance. (b) Scan $`p_{\mathrm{Ar}} \in \{100, 300, 500, 700\}`$ mbar at $`4 \times 100`$ A. | High trace $\mathrm{O}_2$ ($`\gamma_T > 0`$) narrows/deepens the pool via inward Marangoni jetting and degrades homogeneity by **~6 percentage points** (Fig. 10, col. 4). Lowering $`p_{\mathrm{Ar}}`$ broadens the arc column while testing the volatility floor before Al vapor loss rises below ~200 mbar. |

---

## 11. Reproducing the Results

Requires Python ≥ 3.11, `jax`, `diffrax`, `optax`, `solvax` ([uwplasma/SOLVAX](https://github.com/uwplasma/SOLVAX)), `essos` ([uwplasma/ESSOS#284](https://github.com/uwplasma/ESSOS/pull/284)), `hartmax` ([uwplasma/HARTMAX#364](https://github.com/uwplasma/HARTMAX/pull/364)), `JAX-in-Cell` ([uwplasma/JAX-in-Cell](https://github.com/uwplasma/JAX-in-Cell)), `numpy`, `matplotlib`, and `ffmpeg`:

```bash
pip install -r requirements.txt

# Phase 1: Electromagnetic topology, collisionless ESSOS orbits, GC audit, and Coulomb collisions
python analyze_fields.py
python run_essos_confinement.py
python analyze_gc_validity.py
python run_collisional_study.py
python make_all_figures.py
python make_movies.py
python make_gc_and_collisional_media.py

# Phase 2: 3D SOLVAX arc continuity, ESSOS neutral Ar scan, HARTMAX pool optimization, and sheaths/PIC
python run_self_consistent_arc.py
python run_neutral_pressure_scan.py
python optimize_alloybot_stirring.py
python run_sheath_analysis.py
python make_phase2_figures_and_movies.py
```

| File | Description |
| :--- | :--- |
| [`fields_alloybot.py`](fields_alloybot.py) / [`analyze_fields.py`](analyze_fields.py) | Biot–Savart `ArcMagneticField` and image-charge `ArcElectricField` (JAX pytrees) + verification |
| [`run_essos_confinement.py`](run_essos_confinement.py) | Collisionless ESSOS GC, `GuidingCenterMu`, Full-Orbit ($N = 512$), and current/voltage/tilt sweeps |
| [`analyze_gc_validity.py`](analyze_gc_validity.py) | Spatial $`\epsilon_{\mathrm{GC}}`$ maps and $N = 256$ phase-matched GC vs. Full-Orbit audit |
| [`run_collisional_study.py`](run_collisional_study.py) | ESSOS `BackgroundSpecies` Coulomb Fokker–Planck sweeps (Ar and $`\mathrm{Ti}^{2+}`$) |
| [`run_self_consistent_arc.py`](run_self_consistent_arc.py) | 3D `SOLVAX` variable-$`\sigma(T)`$ current continuity, self-$`\mathbf{B}`$ Poisson, implicit AD check, and arc coalescence |
| [`run_neutral_pressure_scan.py`](run_neutral_pressure_scan.py) | Partially ionized Argon transport across `0.01–700 mbar` using `ESSOS` PR #284 neutral splines |
| [`optimize_alloybot_stirring.py`](optimize_alloybot_stirring.py) | Coupled 3D `HARTMAX` PR #364 molten-pool MHD regimes + `jax.value_and_grad` waveform optimization |
| [`run_sheath_analysis.py`](run_sheath_analysis.py) | Coupled thermionic W cathode + molten anode sheath solver (`SOLVAX`) and 1D3V `JAX-in-Cell` PIC benchmarks |
| [`make_all_figures.py`](make_all_figures.py) / [`make_movies.py`](make_movies.py) / [`make_gc_and_collisional_media.py`](make_gc_and_collisional_media.py) | Figures 1–7 and Movies 1–5 |
| [`make_phase2_figures_and_movies.py`](make_phase2_figures_and_movies.py) | Figures 8–12 and compressed Movies 6–7 |
| [`preprint/`](preprint/) | Two-column `revtex4-2` manuscript source (`main.tex`, `references.bib`, `make_preprint_figures.py`) and compiled [`alloybot_arc_mhd_preprint.pdf`](preprint/alloybot_arc_mhd_preprint.pdf) |
| [`results/`](results/) | JSON summary metrics and compressed `float32` `.npz` archives |

---

## References

1. V. Selvaraj, P. Boonpetch, A. Dutta, M. E. Pek, and S. A. Kube, *"AlloyBot: On-Demand Synthesis of Bulk Alloys by Automatic Arc-Melting,"* Research Square Preprint (2026), [doi:10.21203/rs.3.rs-9761885/v1](https://doi.org/10.21203/rs.3.rs-9761885/v1).
2. R. Jorge et al., *UWPlasma Differentiable Simulation Suite: [ESSOS](https://github.com/uwplasma/ESSOS), [HARTMAX](https://github.com/uwplasma/HARTMAX), [SOLVAX](https://github.com/uwplasma/SOLVAX), [JAX-in-Cell](https://github.com/uwplasma/JAX-in-Cell), and [PyPIC3D](https://github.com/uwplasma/PyPIC3D)*.
3. T. G. Northrop, *The Adiabatic Motion of Charged Particles*, Interscience Publishers (1963).
4. R. G. Littlejohn, *"Variational principles of guiding centre motion,"* J. Plasma Phys. **29**, 111–125 (1983).
5. R. J. Hastie, G. D. Hobbs, and J. B. Taylor, *"Non-adiabatic behaviour of particles in inhomogeneous magnetic fields,"* Plasma Phys. Controlled Nucl. Fusion Res. (IAEA, 1969), Vol. 1, pp. 389–402.
6. B. V. Chirikov, *"A universal instability of many-dimensional oscillator systems,"* Phys. Rep. **52**, 263–379 (1979).
7. A. H. Boozer, *"Physics of magnetically confined plasmas,"* Rev. Mod. Phys. **76**, 1071–1141 (2004).
8. K. C. Hsu, K. Etemadi, and E. Pfender, *"Study of the free-burning high-intensity argon arc,"* J. Appl. Phys. **54**, 1293–1301 (1983).
9. J. J. Lowke, R. Morrow, and J. Haidar, *"A simplified unified theory of arcs and their electrodes,"* J. Phys. D: Appl. Phys. **30**, 2033–2042 (1997).
10. M. S. Benilov and A. Marotta, *"A model of the cathode region of atmospheric pressure arcs,"* J. Phys. D: Appl. Phys. **28**, 1869–1882 (1995).
11. M. Tanaka and J. J. Lowke, *"Predictions of weld pool profiles using plasma physics,"* J. Phys. D: Appl. Phys. **40**, R1–R23 (2007).
12. H. Maecker, *"Plasmaströmungen in Lichtbögen infolge eigenmagnetischer Kompression,"* Z. Phys. **141**, 198–216 (1955).
13. J. F. Lancaster, *The Physics of Welding*, 2nd ed., Pergamon Press (1986).
14. A. B. Murphy, *"The effects of metal vapour in arc welding,"* J. Phys. D: Appl. Phys. **43**, 434001 (2010).
15. A. V. Phelps, *"Cross sections and swarm coefficients for nitrogen ions and neutrals in N2 and argon ions and neutrals in Ar for energies from 0.1 eV to 10 keV,"* J. Phys. Chem. Ref. Data **20**, 557–573 (1991); S. F. Biagi, *Magboltz / LXCat Argon Electron Cross-Section Database*.
16. G. H. Wannier, *"Motion of gaseous ions in strong electric fields,"* Bell Syst. Tech. J. **32**, 170–254 (1953).
17. C. R. Heiple and J. R. Roper, *"Mechanism for minor element effect on GTA fusion zone geometry,"* Welding J. **61**, 97s–102s (1982).
18. H. Aref, *"Stirring by chaotic advection,"* J. Fluid Mech. **143**, 1–21 (1984).
19. R. Chodura, *"Plasma-wall transition in an oblique magnetic field,"* Phys. Fluids **25**, 1628–1633 (1982).
