# Electromagnetic Field Topology and Plasma Confinement in Four-Electrode Arc-Melting

Electromagnetic field modeling and charged-particle trajectory simulations of the four-electrode **AlloyBot** arc-melting furnace (*Selvaraj et al.*, 2026), performed with **[ESSOS](https://github.com/uwplasma/ESSOS)** (UWPlasma).

This repository compares AlloyBot's four-current geometry against single- and two-electrode baselines at fixed total current (460 A), tests the validity of the guiding-center approximation, and extends the study to Coulomb collisions with Argon and titanium-vapor background species.

**Contents:** [Summary](#summary-of-findings) · [1. Geometry](#1-alloybot-geometry) · [2. Fields](#2-electromagnetic-fields) · [3. Collisionless Confinement](#3-collisionless-confinement-and-scaling) · [4. Guiding-Center Validity](#4-validity-of-the-guiding-center-approximation) · [5. Collisional Transport](#5-collisional-transport-with-background-species) · [6. Arc-Melting Implications](#6-implications-for-atmospheric-pressure-arc-melting) · [7. Reproducibility](#7-reproducing-the-results) · [References](#references)

---

## Summary of Findings

- **Magnetic topology:** Splitting 460 A across four symmetric, tilted electrodes (4 × 115 A) replaces the single-arc Z-pinch with an inner four-pointed minimum-B well enclosed by an outer azimuthal Z-pinch sheath from the shared hearth return.
- **Collisionless confinement:** In pure magnetic fields, AlloyBot confines 1.5 eV electrons 28–35% longer than a single vertical arc in full-orbit simulations (69% in guiding-center). Adding a 4 V bulk electric field creates a four-cathode electrostatic trough that increases 1.0 eV Ar+ retention 2.6× (45.5% vs. 17.4% at 15 μs) and halves radial ion loss.
- **Electrode tilt angle:** Across 15°–55°, AlloyBot's ~32° tilt sits at the peak of full-orbit B+E electron confinement (165 ns) and on the Ar+ retention plateau (45.7%), while coupling 82.4% of electron flux into the molten alloy hearth.
- **Guiding-center validity:** Guiding-center theory is accurate for electrons in a single vertical arc (98.7% valid volume, lifetime correlation $r = 0.99$) and in AlloyBot's outer sheath, but fails inside the central 4-arc magnetic null (24.1% invalid volume, $r = 0.55\text{--}0.63$). It is invalid everywhere for Ar+ ions ($`\epsilon_{\mathrm{GC}} > 10`$). Full-orbit integration is therefore required.
- **Collisional regime:** Across background densities $`n_e = 0\text{--}10^{20}\ \mathrm{m}^{-3}`$ (Hall parameter $`\beta_e = \infty \to 0.49`$), AlloyBot retains its pure-B electron advantage throughout the magnetized regime ($`\beta_e > 1`$) and increases Ar+ retention to 63.7% at $`n_e = 10^{19}\ \mathrm{m}^{-3}`$. At atmospheric pressure ($`\beta_e \lesssim 0.1`$), four-way current splitting lowers peak per-arc Maecker pinch pressure 16× (2994 Pa to 187 Pa), consistent with the low Al evaporative loss reported in the preprint.

---

## 1. AlloyBot Geometry

Geometry and currents are extracted from Selvaraj, Boonpetch, Dutta, Pek, and Kube, *"AlloyBot: On-Demand Synthesis of Bulk Alloys by Automatic Arc-Melting"* (Research Square, May 2026, [doi:10.21203/rs.3.rs-9761885/v1](https://doi.org/10.21203/rs.3.rs-9761885/v1); compressed copy in [`reference/`](reference/Selvaraj_Kube_2026_AlloyBot_preprint.pdf)).

AlloyBot uses **four stationary tungsten TIG electrodes** (modified MTI AM-400 chamber, four Everlast 250EX DC supplies) spaced every 90° ($`\phi_k = 45^\circ, 135^\circ, 225^\circ, 315^\circ`$) and tilted $\theta \approx 32^\circ$ from vertical toward a concave copper crucible. In DC electrode-negative (DCEN) operation, each tungsten tip is a cathode (−) and the water-cooled copper hearth is the common grounded anode (+).

| Parameter | Modeled Value | Preprint Source |
| :--- | :--- | :--- |
| Basic crucible inner radius / molten button radius | 20 mm / 10 mm | Fig. 6d (1–5 cm³ buttons) |
| Electrode tip ring radius and height ($`r_{\mathrm{tip}}, z_{\mathrm{tip}}`$) | 8.0 mm, 8.0 mm | Figs. 5d–f, 6b, 6e |
| Arc root radius and length ($`r_{\mathrm{att}}, d_{\mathrm{arc}}`$) | 3.0 mm, 9.5 mm | Fig. 5e |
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

Both fields are implemented in [`fields_alloybot.py`](fields_alloybot.py) as JAX-differentiable ESSOS classes (`ArcMagneticField` and `ArcElectricField`).

### Magnetic Field

Each closed current path—common hearth return along $+z$, radial spread in the molten droplet, plasma arc ($`a_{\mathrm{arc}} = 1.5`$ mm), and tungsten shaft ($`a_{\mathrm{cond}} = 2.0`$ mm)—is summed via the regularized Biot–Savart expression for straight segments $`\mathbf{a}_j \to \mathbf{b}_j`$ with unit tangent $`\hat{\mathbf{t}}_j`$:

```math
\mathbf{B}(\mathbf{r}) = \frac{\mu_0}{4\pi} \sum_j I_j \frac{\hat{\mathbf{t}}_j \times \mathbf{R}_{a,j}}{\rho_j^2 + a_j^2} \left( \frac{\mathbf{R}_{a,j}\cdot\hat{\mathbf{t}}_j}{\sqrt{|\mathbf{R}_{a,j}|^2 + a_j^2}} - \frac{\mathbf{R}_{b,j}\cdot\hat{\mathbf{t}}_j}{\sqrt{|\mathbf{R}_{b,j}|^2 + a_j^2}} \right)
```

where $`\mathbf{R}_{a,j} = \mathbf{r} - \mathbf{a}_j`$, $`\mathbf{R}_{b,j} = \mathbf{r} - \mathbf{b}_j`$, and $`\rho_j = |\mathbf{R}_{a,j} - (\mathbf{R}_{a,j}\cdot\hat{\mathbf{t}}_j)\hat{\mathbf{t}}_j|`$. Current conservation at every node keeps $`\nabla\cdot\mathbf{B} \sim 10^{-16}`$ outside the cores while keeping `jax.jacfwd` derivatives smooth everywhere.

### Electrostatic Field

A DC argon TIG arc drops 12–18 V total, with 8–12 V across thin cathode/anode sheaths and 2–5 V across the bulk plasma column (Hsu et al. 1983; Tanaka & Lowke 2007). We model the bulk potential $\Phi(\mathbf{r})$ above the grounded hearth ($z = 0$) using cathode-tip charges at $`\mathbf{p}_{\mathrm{tip},k}`$ paired with opposite images at $`\tilde{\mathbf{p}}_{\mathrm{tip},k} = (x_k, y_k, -z_k)`$:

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

In `1arc_vertical`, purely azimuthal field lines have inward curvature and inward $\nabla B$, driving electron drifts monotonically down into the hearth. In `4arc_equal`, the four converging currents form a four-pointed star minimum-B well inside $r \lesssim 5$ mm bounded by a 10–14 mT magnetic wall and an outer azimuthal Z-pinch sheath ($r > 8$ mm). Breaking $`C_4`$ symmetry (`4arc_modulated`) shifts the null off-axis and raises the central field to 3.46 mT. Removing the net return current (`4arc_cusp`) eliminates the outer sheath, leaving open radial cusp loss cones.

---

## 3. Collisionless Confinement and Scaling

Trajectories are integrated in [`run_essos_confinement.py`](run_essos_confinement.py) with ESSOS (`Particles`, `Tracing`, `GuidingCenterMu`) and Diffrax (`Tsit5`, `rtol=1e-6`, `atol=1e-8`) for $N = 512$ particles initialized uniformly in the central plasma zone ($r \in [1.5, 7.0]$ mm, $z \in [1.5, 7.5]$ mm) with isotropic 3D velocities. Loss boundaries are the crucible cylinder ($r = 15$ mm, $z = 18$ mm) and the molten hearth ($z = 0.2$ mm).

- **Electrons (1.5 eV):** $`v_0 = 7.26 \times 10^5`$ m/s, free-streaming transit $`\tau_0 = R/v_0 = 20.65`$ ns.
- **Ar+ ions (1.0 eV):** $`v_0 = 2.20 \times 10^3`$ m/s, $`\tau_0 = 6.82`$ μs (unmagnetized, $`\rho_{L,i} \approx 73\text{--}190`$ mm).

For guiding-center runs with $\mathbf{E} \neq 0$, we use ESSOS's 5-state `GuidingCenterMu` ($\dot{\mu} = 0$) rather than 4-state `GuidingCenter` (which assumes constant kinetic energy and breaks when $`E_\parallel \neq 0`$). Both `GuidingCenterMu` and Full-Orbit conserve $H = K + q\Phi$ to median $`|\Delta H|/K_0 \le 2.7 \times 10^{-5}`$.

### Confinement Summary ($`I_{\mathrm{tot}} = 460`$ A, $`V_{\mathrm{bulk}} = 4.0`$ V, $N = 512$)

| Configuration | GC B-Only $e^-$ $\bar{\tau}$ (ns) | GC-μ B+E $e^-$ $\bar{\tau}$ (ns) | Full-Orbit B-Only $e^-$ $\bar{\tau}$ (ns) | Full-Orbit B+E $e^-$ $\bar{\tau}$ (ns) | Full-Orbit B+E Ar+ $\bar{\tau}$ (μs) | Ar+ Retained at 15 μs | Ar+ Radial Loss |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1arc_vertical` | 219.4 | 153.3 | 209.7 | 146.5 | 9.21 | 17.4% | 28.5% |
| `2arc_tilted` | 373.3 | 192.5 | 252.8 | 177.0 | 9.54 | 21.3% | 37.9% |
| `4arc_equal` | 370.5 | 198.8 | 269.2 | 162.5 | 11.08 | 45.5% | 14.1% |
| `4arc_modulated` | 355.9 | 164.1 | 282.2 | 148.0 | 10.98 | 44.3% | 14.3% |
| `4arc_cusp` | 105.6 | 74.9 | 59.5 | 75.3 | 6.43 | 8.8% | 52.5% |

![ESSOS Confinement Comparison](figures/fig3_confinement_comparison.png)

![Representative 3D Particle Trajectories](figures/fig5_3d_trajectories.png)

- **Pure magnetic confinement:** AlloyBot extends full-orbit electron confinement by 28% (`4arc_equal`, 269 ns) to 35% (`4arc_modulated`, 282 ns) over `1arc_vertical` (210 ns). `4arc_modulated` leads slightly because lifting the central null reduces non-adiabatic $\mu$-scattering (median $`|\Delta\mu|/\mu_0`$ drops from 0.70 to 0.57).
- **Electric field effect:** At $`V_{\mathrm{bulk}} = 4`$ V, electrons entering the 4-arc null demagnetize and accelerate downward to the hearth (81.6% hearth loss, 162.5 ns). Meanwhile, the four negative cathode tips trap Ar+ ions 2.6× more effectively than 1-arc (45.5% vs. 17.4% at 15 μs) and cut radial ion escape in half (14.1% vs. 28.5%).
- **Shared hearth return:** Removing the net return current (`4arc_cusp`) drops electron confinement 4.5× (59.5 ns) and ion retention 5× (8.8%).

### Parameter Sweeps ($N = 256$, Full-Orbit)

![Parameter Sweeps](figures/fig4_parameter_sweeps.png)

- **Current (100–1840 A, panel a):** Below ~150 A, $`\rho_{L,e}`$ approaches the well width and all geometries behave similarly. Across 230–920 A, AlloyBot outperforms 1-arc by 25–41%.
- **Bulk voltage (0–10 V, panel b):** For realistic low bulk column drops ($`V_{\mathrm{bulk}} \le 1.5`$ V), `4arc_equal` confines electrons 58% longer than 1-arc (283 vs. 179 ns). Higher $`V_{\mathrm{bulk}}`$ sweeps electrons into the hearth while raising Ar+ retention up to 66% at 10 V.
- **Tilt angle (15°–55°, panel c):** Steep angles ($\le 22^\circ$) increase downward $`E_z`$ sweep and block top optical access; shallow angles ($\ge 45^\circ$) degrade both Ar+ retention (30.5% to 14.5%) and hearth energy coupling (55% to 39%). AlloyBot's ~32° tilt sits at the peak of B+E electron confinement (165 ns) and on the Ar+ retention plateau (45.7%) with 82.4% hearth coupling.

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

Outside the 1.5 mm core of `1arc_vertical`, $`B_\phi = \mu_0 I / (2\pi r)`$ and $`|\nabla B|/B = |\boldsymbol{\kappa}| = 1/r`$, so radius cancels identically:

```math
\epsilon_{\mathrm{GC}}^{\text{1-arc}} = \frac{2\pi m v}{\mu_0 |q| I} \approx
\begin{cases}
0.045 & \text{for 1.5 eV electrons} \\
10.3 & \text{for 1.0 eV Ar}^+ \text{ ions}
\end{cases}
```

In `4arc_equal`, the outer sheath ($r \gtrsim 8$ mm) encloses the same 460 A and maintains $`\epsilon_{\mathrm{GC}} \approx 0.04\text{--}0.08`$, but near the four-fold axis $B \propto r^3$, driving $`\epsilon_{\mathrm{GC}} \propto r^{-4} \to \infty`$ across the central well.

In [`analyze_gc_validity.py`](analyze_gc_validity.py), we map $`\epsilon_{\mathrm{GC}}`$ across the plasma core ($r \le 12$ mm, $z \in [1, 10]$ mm) and compare $N = 256$ phase-matched pairs (`GuidingCenterMu` vs. Full-Orbit initialized with `essos.dynamics.gc_to_fullorbit`):

| Configuration | Valid Vol. ($`\epsilon_{\mathrm{GC}} < 0.1`$) | Invalid Vol. ($`\epsilon_{\mathrm{GC}} \ge 0.3`$) | $e^-$ Median / p90 $`\epsilon_{\mathrm{GC}}`$ | Ar+ Median $`\epsilon_{\mathrm{GC}}`$ | Lifetime Corr. $r$ (B / B+E) | Median $`\max \lvert \Delta\mu \rvert / \mu_0`$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `1arc_vertical` | 98.7% | 0.1% | 0.047 / 0.053 | 10.3 | 0.99 / 0.99 | 0.07 |
| `2arc_tilted` | 77.2% | 7.6% | 0.059 / 0.240 | 13.0 | 0.70 / 0.74 | 0.14 |
| `4arc_equal` | 58.3% | 24.1% | 0.078 / 1.787 | 17.1 | 0.63 / 0.55 | 0.16 |
| `4arc_modulated` | 59.9% | 17.5% | 0.075 / 0.545 | 16.4 | 0.58 / 0.66 | 0.21 |
| `4arc_cusp` | 6.9% | 46.3% | 0.280 / 0.537 | 61.7 | — | — |

![Guiding-Center Validity Analysis](figures/fig6_gc_validity.png)

**Movie 4 — Orbit-by-orbit comparison (ESSOS Guiding-Center in red vs. Exact Full-Orbit in blue):** 1-Arc Vertical (valid), AlloyBot 4-Arc Outer Sheath (0.20 mm max error over 220 ns), and AlloyBot 4-Arc Inner Well (non-adiabatic breakdown) ([MP4](movies/movie4_gc_vs_fullorbit.mp4)).

![GC vs Full-Orbit Comparison](movies/movie4_gc_vs_fullorbit.gif)

Guiding-center is **accurate for electrons in `1arc_vertical`** ($r = 0.99$; the +10.7% mean lifetime bias is a finite-Larmor-radius boundary shift where the gyro-orbit contacts the hearth one $\rho_L$ earlier) and **locally accurate in AlloyBot's outer sheath** (0.20 mm error over 220 ns at $`r_0 = 9.5`$ mm). It **breaks down inside the 4-arc central well** (24.1% invalid volume; at $`r_0 = 3.4`$ mm, $`\max |\Delta\mu|/\mu_0 = 136.8`$ and the full-orbit electron escapes in 23.9 ns while GC predicts 66.0 ns on a different path) and is **invalid everywhere for Ar+ ions**. Full-orbit integration is therefore required for quantitative confinement predictions.

---

## 5. Collisional Transport with Background Species

[`run_collisional_study.py`](run_collisional_study.py) couples a symplectic Boris pusher ($\mathbf{E} + \mathbf{v}\times\mathbf{B}$) to the exact Itô Fokker–Planck Coulomb operator from **`essos.background_species`** (`BackgroundSpecies`, NRL Coulomb logarithm, $`\nu_s`$, $`\nu_D`$, $`\nu_\parallel`$, and $`\mathrm{d}\nu_\parallel/\mathrm{d}v`$):

```math
\mathrm{d}\mathbf{v}_{\mathrm{coll}} = \left(-\nu_s + 2\nu_\parallel - \nu_D + \frac{1}{2}v\frac{\mathrm{d}\nu_\parallel}{\mathrm{d}v}\right)\mathbf{v}\,\mathrm{d}t + v\sqrt{\nu_\parallel\,\mathrm{d}t}\,(\hat{\mathbf{v}}\cdot\mathrm{d}\mathbf{W})\,\hat{\mathbf{v}} + v\sqrt{\nu_D\,\mathrm{d}t}\,\left[\mathrm{d}\mathbf{W} - (\hat{\mathbf{v}}\cdot\mathrm{d}\mathbf{W})\,\hat{\mathbf{v}}\right]
```

**Operator checks:**
- *Detailed balance:* In open space ($E = 0$, $`n_e = 10^{18}\ \mathrm{m}^{-3}`$, $`T_e = 1.5`$ eV), electrons initialized at 1.50 eV relax smoothly toward 2.11 eV (Maxwellian equilibrium $\frac{3}{2}T_e = 2.25$ eV).
- *ESSOS cross-check:* At $`n_e = 10^{18}\ \mathrm{m}^{-3}`$ (`4arc_equal`, B-only), ESSOS native `Tracing(model='FullOrbitCollisions')` gives $\bar{\tau} = 198.6$ ns vs. 204.1 ns from the Boris + Itô integrator (2.7% agreement, ~100× faster).

### Collisionality Scan ($N = 256$, Pure Ar: $`T_e = 1.5`$ eV, $`T_i = 1.0`$ eV)

| Density $`n_e`$ ($`\mathrm{m}^{-3}`$) | Hall $`\beta_e`$ (4-arc) | $e^-$ $`\lambda_{\mathrm{mfp}}`$ (mm) | $e^-$ B-Only $\bar{\tau}$ (1 / 4 / 4-Mod, ns) | $e^-$ B+E $\bar{\tau}$ (1 / 4 / 4-Mod, ns) | Ar+ B+E Retained at 15 μs (1 / 2 / 4-Arc) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 0 | $\infty$ | $\infty$ | 210 / 285 / 275 | 132 / 168 / 155 | 14.1% / 21.5% / 47.7% |
| $`10^{17}`$ | 333 | 194 | 225 / 309 / 270 | 151 / 138 / 126 | 21.1% / 26.2% / 43.8% |
| $`10^{18}`$ | 37.2 | 21.7 | 177 / 200 / 210 | 141 / 111 / 114 | 35.9% / 35.2% / 47.3% |
| $`10^{19}`$ | 4.21 | 2.45 | 131 / 148 / 146 | 115 / 103 / 116 | 47.3% / 50.8% / 63.7% |
| $`10^{20}`$ | 0.49 | 0.28 | 178 / 155 / 169 | 140 / 112 / 115 | — |

![Collisional Transport and Hearth Footprints](figures/fig7_collisional_transport.png)

**Movie 5 — Collisional electron transport in AlloyBot 4-Arc (B+E):** $`n_e = 0`$ vs. $`10^{18}`$ vs. $`10^{19}\ \mathrm{m}^{-3}`$ ([MP4](movies/movie5_collisional_transport.mp4)).

![Collisional Electron Transport Animation](movies/movie5_collisional_transport.gif)

- **Hall transition (panel a):** In pure $\mathbf{B}$, intermediate collisions ($`n_e = 10^{18}\text{--}10^{19}\ \mathrm{m}^{-3}`$, $`\beta_e = 37 \to 4.2`$) enhance cross-field transport ($`D_\perp \sim \rho_L^2\nu_D`$) while keeping AlloyBot 13–19% ahead of 1-arc. Once $`\beta_e < 1`$ ($`n_e = 10^{20}\ \mathrm{m}^{-3}`$), diffusive trapping ($`D \propto 1/\nu_D`$) turns $\bar{\tau}$ back upward across all geometries and washes out the magnetic-topology advantage.
- **Ohmic heating and hearth footprint (panel b and bottom row):** At $`V_{\mathrm{bulk}} = 4`$ V, collisions heat electrons to $`\langle K_{\mathrm{end}} \rangle \approx 3.8\text{--}4.2`$ eV and drive mobility drift onto the molten button across a broader, four-lobed footprint in AlloyBot ($`r_{\mathrm{rms}} = 5.0\text{--}5.9`$ mm).
- **Collisional Ar+ trapping (panel c):** Slowing-down drag ($`\nu_s`$) damps ions inside the four-cathode potential well, lifting 15 μs retention from 47.7% ($`n_e = 0`$) to **63.7%** ($`n_e = 10^{19}\ \mathrm{m}^{-3}`$) and maintaining a +16 to +34 percentage-point edge over 1-arc across all densities.
- **Metal-vapor seeding (panel d):** Replacing 40% of the ionic charge with doubly ionized titanium vapor (20% Ti2+, $`Z_{\mathrm{eff}} = 1.4`$; cf. Murphy 2010) shifts electron residence time by less than 5%.

---

## 6. Implications for Atmospheric-Pressure Arc-Melting

- **Collisionality boundary:** At 0.5–1 bar Ar ($`n_n \sim 10^{23}\text{--}10^{24}\ \mathrm{m}^{-3}`$), $`\nu_e \sim 10^{10}\text{--}10^{11}\ \mathrm{s}^{-1}`$ gives $`\beta_e \lesssim 0.1`$ (Tanaka & Lowke 2007; Murphy 2010). The collisionless and $`\beta_e \gtrsim 1`$ runs directly represent low-pressure / vacuum-arc regimes ($P \lesssim 1\text{--}10$ mbar), whereas at 1 atm the same 3D $\mathbf{B}(\mathbf{r})$ governs resistive MHD and Lorentz body forces ($\mathbf{J}\times\mathbf{B}$).
- **Maecker jet and volatile evaporation:** Self-magnetic pinching drives an axial cathode jet with stagnation pressure $`\Delta P_M \sim \mu_0 I_{\mathrm{arc}}^2 / (4\pi^2 a_{\mathrm{arc}}^2)`$ (Maecker 1955; Lancaster 1986). Splitting 460 A across four 115 A arcs reduces per-arc stagnation pressure **16×** (2994 Pa to 187 Pa) and halves peak $B$, reducing local melt superheat and explaining the negligible Al evaporative loss reported for Ti-6Al-4V and Zr55Cu30Ni5Al10 (Selvaraj et al., Table 2).
- **Rotating MHD stirring:** Cycling the current peak clockwise (Movie 3) orbits the magnetic null around the droplet, producing a rotating non-axisymmetric $\mathbf{J}\times\mathbf{B}$ torque that mixes refractory alloys without mechanical contact.

---

## 7. Reproducing the Results

Requires Python ≥ 3.10, `jax`, `diffrax`, `essos` ([uwplasma/ESSOS](https://github.com/uwplasma/ESSOS)), `numpy`, `matplotlib`, and `ffmpeg`:

```bash
pip install -r requirements.txt
# Install ESSOS from https://github.com/uwplasma/ESSOS

python analyze_fields.py
python run_essos_confinement.py
python analyze_gc_validity.py
python run_collisional_study.py
python make_all_figures.py
python make_movies.py
python make_gc_and_collisional_media.py
```

| File | Description |
| :--- | :--- |
| [`fields_alloybot.py`](fields_alloybot.py) | ESSOS-compatible `ArcMagneticField` and `ArcElectricField` (JAX pytrees) |
| [`analyze_fields.py`](analyze_fields.py) | Field verification ($\nabla\cdot\mathbf{B} = 0$, $\Phi(z=0)=0$, well profiles) |
| [`run_essos_confinement.py`](run_essos_confinement.py) | Collisionless ESSOS GC, `GuidingCenterMu`, Full-Orbit ($N = 512$), and parameter sweeps |
| [`analyze_gc_validity.py`](analyze_gc_validity.py) | Spatial $`\epsilon_{\mathrm{GC}}`$ maps and $N = 256$ phase-matched GC vs. Full-Orbit audit |
| [`run_collisional_study.py`](run_collisional_study.py) | ESSOS `BackgroundSpecies` Coulomb Fokker–Planck sweeps (Ar and Ti2+) |
| [`make_all_figures.py`](make_all_figures.py) / [`make_movies.py`](make_movies.py) | Figures 1–5 and Movies 1–3 |
| [`make_gc_and_collisional_media.py`](make_gc_and_collisional_media.py) | Figures 6–7 and Movies 4–5 |
| [`results/`](results/) | JSON summary metrics and compressed `.npz` trajectory archives |

---

## References

1. V. Selvaraj, P. Boonpetch, A. Dutta, M. E. Pek, and S. A. Kube, *"AlloyBot: On-Demand Synthesis of Bulk Alloys by Automatic Arc-Melting,"* Research Square Preprint (2026), [doi:10.21203/rs.3.rs-9761885/v1](https://doi.org/10.21203/rs.3.rs-9761885/v1).
2. R. Jorge et al., *ESSOS: e-Stellarator Simulation and Optimization Suite*, UWPlasma, [github.com/uwplasma/ESSOS](https://github.com/uwplasma/ESSOS).
3. T. G. Northrop, *The Adiabatic Motion of Charged Particles*, Interscience Publishers (1963).
4. R. G. Littlejohn, *"Variational principles of guiding centre motion,"* J. Plasma Phys. **29**, 111–125 (1983).
5. R. J. Hastie, G. D. Hobbs, and J. B. Taylor, *"Non-adiabatic behaviour of particles in inhomogeneous magnetic fields,"* Plasma Phys. Controlled Nucl. Fusion Res. (IAEA, 1969), Vol. 1, pp. 389–402.
6. B. V. Chirikov, *"A universal instability of many-dimensional oscillator systems,"* Phys. Rep. **52**, 263–379 (1979).
7. A. H. Boozer, *"Physics of magnetically confined plasmas,"* Rev. Mod. Phys. **76**, 1071–1141 (2004).
8. K. C. Hsu, K. Etemadi, and E. Pfender, *"Study of the free-burning high-intensity argon arc,"* J. Appl. Phys. **54**, 1293–1301 (1983).
9. J. J. Lowke, R. Morrow, and J. Haidar, *"A simplified unified theory of arcs and their electrodes,"* J. Phys. D: Appl. Phys. **30**, 2033–2042 (1997).
10. M. Tanaka and J. J. Lowke, *"Predictions of weld pool profiles using plasma physics,"* J. Phys. D: Appl. Phys. **40**, R1–R23 (2007).
11. H. Maecker, *"Plasmaströmungen in Lichtbögen infolge eigenmagnetischer Kompression,"* Z. Phys. **141**, 198–216 (1955).
12. J. F. Lancaster, *The Physics of Welding*, 2nd ed., Pergamon Press (1986).
13. A. B. Murphy, *"The effects of metal vapour in arc welding,"* J. Phys. D: Appl. Phys. **43**, 434001 (2010).
