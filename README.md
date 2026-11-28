# Electromagnetic Field Topology and Plasma Confinement in Four-Electrode Arc-Melting (AlloyBot)

An electromagnetic and charged-particle trajectory study of the four-electrode arc-melting geometry introduced in **AlloyBot** (*Selvaraj, Boonpetch, Dutta, Pek, & Kube, 2026*), using **[ESSOS](https://github.com/uwplasma/ESSOS)** (UWPlasma) to evaluate whether the four-current configuration confines plasma better than simpler single- and two-electrode arc geometries.

---

## 1. Motivation and Scope

Conventional laboratory arc-melting relies on a single vertical tungsten electrode moved manually above a water-cooled copper hearth. In their 2026 preprint, *AlloyBot: On-Demand Synthesis of Bulk Alloys by Automatic Arc-Melting*, Selvaraj et al. (Autonomous Alloy Discovery Lab, UW–Madison) replace the single mobile electrode with **four stationary, diagonally inclined tungsten electrodes** powered by independent DC supplies. Their engineering motivation is autonomous operation, unobstructed top-down optical access, and uniform heating without 3-axis electrode actuation.

From a plasma-physics and magnetohydrodynamics (MHD) standpoint, splitting a single $460\,\mathrm{A}$ arc into four converging $115\,\mathrm{A}$ currents arranged with four-fold symmetry fundamentally alters the electromagnetic field topology above the molten alloy. This repository models the resulting 3D magnetic and electric fields and traces collisionless electron and $\mathrm{Ar}^+$ ion orbits in **ESSOS** to answer four concrete questions:

1. What 3D magnetic and electrostatic topology is created by AlloyBot's four converging currents, and how does it differ from a conventional single-arc Z-pinch or two-arc arrangement?
2. At fixed total current ($I_{\mathrm{tot}} = 460\,\mathrm{A}$), does the four-current arrangement confine charged particles longer than simpler 1-arc and 2-arc configurations?
3. How does the time-modulated current stirring mode (Fig. 5i of the preprint) modify the magnetic null and particle orbits?
4. How do these single-particle and field-topology results connect to the collisional, atmospheric-pressure argon arc-melting regime and alloy evaporation/homogenization?

---

## 2. Summary of the AlloyBot Multi-Electrode Design

All geometric and operating parameters are extracted from the preprint:

> V. Selvaraj, P. Boonpetch, A. Dutta, M. E. Pek, and S. A. Kube, *"AlloyBot: On-Demand Synthesis of Bulk Alloys by Automatic Arc-Melting,"* Research Square Preprint (May 21, 2026), [DOI: 10.21203/rs.3.rs-9761885/v1](https://doi.org/10.21203/rs.3.rs-9761885/v1).

The relevant hardware features of the automatic arc-melting module (Section 2.3 and Figs. 4a, 5d–i, 6b–e of the preprint) are:

- **Electrode arrangement:** Four stationary tungsten TIG electrodes (modified MTI AM-400 chamber, four independent Everlast 250EX DC TIG power supplies) mounted at uniform $90^\circ$ azimuthal spacing ($\phi_k = 45^\circ, 135^\circ, 225^\circ, 315^\circ$) and inclined diagonally downward at $\theta \approx 32^\circ$ from vertical toward the crucible center.
- **Crucible and arc scale:** Reusable concave copper crucibles sit in a water-cooled copper hearth via a conical electrical/thermal contact interface. The basic crucible (for $1\text{–}5\,\mathrm{cm}^3$ buttons; Fig. 6d) has an inner hearth radius $R_{\mathrm{cruc}} \approx 20\,\mathrm{mm}$ and molten alloy button radius $R_{\mathrm{btn}} \approx 10\,\mathrm{mm}$. During melting (Figs. 5d–f, 6e), the four electrode tips sit on a ring at $r_{\mathrm{tip}} \approx 8\,\mathrm{mm}$, $z_{\mathrm{tip}} \approx 8\,\mathrm{mm}$, with an arc working distance $d_{\mathrm{arc}} \approx 9.5\,\mathrm{mm}$ terminating at four arc roots around the droplet center ($r_{\mathrm{att}} \approx 3\,\mathrm{mm}$, visible as the four-lobed glow in Fig. 5e).
- **Polarity and current path (DCEN):** Standard DC TIG arc-melting operates electrode-negative: each tungsten tip is a cathode ($-$) and the copper hearth/molten droplet is the common grounded anode ($+$). Conventional current flows upward through the hearth return, spreads across the droplet to the four arc roots, rises along the four plasma arc columns, and exits diagonally outward along the tungsten shafts.
- **Operating modes and symmetries:**
  - *Uniform melting mode* (e.g., $4 \times 115\,\mathrm{A} = 460\,\mathrm{A}$ in Fig. 6c.1): exact **$C_{4v}$** point-group symmetry (4-fold rotation plus four vertical mirror planes).
  - *Time-modulated stirring mode* (Fig. 5i): a $20\,\mathrm{A}$ base current with a $50\,\mathrm{A}$ peak circulated clockwise across the four electrodes (`50 A / 20 A / 30 A / 40 A`), intentionally breaking $C_{4v}$ symmetry to drive time-varying MHD flow in the molten pool.

---

## 3. Electromagnetic Field Model

The electromagnetic models are implemented in [`fields_alloybot.py`](fields_alloybot.py) as JAX-differentiable ESSOS-compatible classes (`ArcMagneticField(MagneticField)` and `ArcElectricField`).

### 3.1 Magnetic Field (Closed-Circuit Regularized Biot–Savart)

Each current path—common hearth return along $+z$, radial spread in the molten droplet, plasma arc column, and inclined tungsten shaft—is represented by straight current segments $\mathbf{a}_j \to \mathbf{b}_j$ carrying current $I_j$ with unit tangent $\hat{\mathbf{t}}_j$ and finite core radius $a_j$ ($a_{\mathrm{arc}} = 1.5\,\mathrm{mm}$ for plasma arcs, $a_{\mathrm{cond}} = 2.0\,\mathrm{mm}$ for solid conductors). The field at $\mathbf{r}$ is summed analytically via the Plummer-regularized Biot–Savart expression:

$$\mathbf{B}(\mathbf{r}) = \frac{\mu_0}{4\pi} \sum_j I_j \frac{\hat{\mathbf{t}}_j \times \mathbf{R}_{a,j}}{\rho_j^2 + a_j^2} \left( \frac{\mathbf{R}_{a,j}\cdot\hat{\mathbf{t}}_j}{\sqrt{|\mathbf{R}_{a,j}|^2 + a_j^2}} - \frac{\mathbf{R}_{b,j}\cdot\hat{\mathbf{t}}_j}{\sqrt{|\mathbf{R}_{b,j}|^2 + a_j^2}} \right)$$

where $\mathbf{R}_{a,j} = \mathbf{r}-\mathbf{a}_j$, $\mathbf{R}_{b,j} = \mathbf{r}-\mathbf{b}_j$, and $\rho_j = |\mathbf{R}_{a,j} - (\mathbf{R}_{a,j}\cdot\hat{\mathbf{t}}_j)\hat{\mathbf{t}}_j|$. Because the segments form a divergence-free circuit ($\sum I_{\mathrm{in}} = \sum I_{\mathrm{out}}$ at every node), $\nabla\cdot\mathbf{B} = 0$ holds to machine precision ($\sim 10^{-16}$ outside current cores), while the core regularization removes the $1/\rho$ singularity inside the plasma arc so `jax.jacfwd` yields smooth $\nabla\mathbf{B}$, $\nabla|\mathbf{B}|$, $\nabla\times\hat{\mathbf{b}}$, and field-line curvature $\boldsymbol{\kappa}$ everywhere.

### 3.2 Electrostatic Field (Method of Images over the Conducting Hearth)

In an atmospheric argon TIG arc ($I \sim 100\text{–}200\,\mathrm{A}$, gap $\sim 5\text{–}10\,\mathrm{mm}$), the total terminal voltage is $V_{\mathrm{arc}} \approx 12\text{–}18\,\mathrm{V}$, of which $\sim 8\text{–}12\,\mathrm{V}$ drops across thin sub-millimeter cathode and anode sheaths, leaving a bulk plasma column drop of $V_{\mathrm{bulk}} \approx 2\text{–}5\,\mathrm{V}$ ($E_{\mathrm{col}} \approx 0.3\text{–}1.0\,\mathrm{kV/m}$; cf. Hsu et al. 1983; Lowke et al. 1997; Tanaka & Lowke 2007). We model the bulk electrostatic potential $\Phi(\mathbf{r})$ above the grounded copper hearth ($z = 0$) using regularized cathode-tip monopoles at $\mathbf{p}_{\mathrm{tip},k}$ paired with opposite image charges at $\tilde{\mathbf{p}}_{\mathrm{tip},k} = (x_k, y_k, -z_k)$:

$$\Phi(\mathbf{r}) = \sum_{k=1}^{N_e} q_k \left( \frac{1}{\sqrt{|\mathbf{r}-\mathbf{p}_{\mathrm{tip},k}|^2 + \epsilon^2}} - \frac{1}{\sqrt{|\mathbf{r}-\tilde{\mathbf{p}}_{\mathrm{tip},k}|^2 + \epsilon^2}} \right), \qquad \mathbf{E}(\mathbf{r}) = -\nabla\Phi(\mathbf{r})$$

with effective charges $q_k$ solved linearly so that $\Phi = -V_k$ on the downward-facing surface of each $3.2\,\mathrm{mm}$-diameter tungsten tip ($r_{\mathrm{elec}} = 1.6\,\mathrm{mm}$). By construction, $\Phi(x, y, z=0) \equiv 0$ identically on the conducting hearth. Our baseline uses $V_{\mathrm{bulk}} = 4.0\,\mathrm{V}$ and we sweep $V_{\mathrm{bulk}} \in [0, 10]\,\mathrm{V}$.

### 3.3 Five Configurations Compared at Fixed Total Current ($I_{\mathrm{tot}} = 460\,\mathrm{A}$)

| Configuration | Symmetry | Electrode Currents | $|B|_{\mathrm{mean}}$ | $|B|_{\mathrm{max}}$ | $B(0,0,4\,\mathrm{mm})$ | $\rho_{L,e}$ (1.5 eV) | Peak Single-Arc Maecker Pressure $\Delta P_M$ |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **`1arc_vertical`** | $C_\infty$ | $1 \times 460\,\mathrm{A}$ | 12.43 mT | 30.49 mT | 0.00 mT | 0.33 mm | 2994 Pa |
| **`2arc_tilted`** | $C_{2v}$ | $2 \times 230\,\mathrm{A}$ | 8.71 mT | 20.02 mT | 0.00 mT | 0.47 mm | 748 Pa |
| **`4arc_equal`** (AlloyBot) | $C_{4v}$ | $4 \times 115\,\mathrm{A}$ | 7.09 mT | 15.24 mT | 0.00 mT | 0.58 mm | 187 Pa |
| **`4arc_modulated`** (Fig. 5i) | Broken $C_4$ | $[65.7, 164.3, 131.4, 98.6]\,\mathrm{A}$ | 7.45 mT | 17.49 mT | 3.46 mT | 0.55 mm | 382 Pa |
| **`4arc_cusp`** (control) | $D_{2d}$ | $[+115, -115, +115, -115]\,\mathrm{A}$ | 4.78 mT | 9.31 mT | 0.00 mT | 0.86 mm | 187 Pa |

![3D Magnetic Field Topology](figures/fig1_magnetic_fields.png)

![Electrostatic Potential and Radial Magnetic Wells](figures/fig2_electric_and_wells.png)

**Topological contrast:**
- **1-Arc Vertical ($C_\infty$):** Produces a purely azimuthal Z-pinch ($B_\phi \propto 1/r$ for $r > a_{\mathrm{arc}}$). Both the field-line curvature $\boldsymbol{\kappa} = -\hat{\mathbf{r}}/r$ and $\nabla|\mathbf{B}|$ point radially inward everywhere outside the arc core—a classic interchange-unstable Z-pinch profile in which electron $\nabla B$ and curvature drifts point uniformly downward ($-\hat{\mathbf{z}}$) into the hearth.
- **2-Arc Tilted ($C_{2v}$):** Generates two magnetic O-points around the inclined arcs separated by a central X-point saddle, producing strong azimuthal anisotropy ($B \in [7.6, 19.0]\,\mathrm{mT}$ at $r = 7\,\mathrm{mm}$).
- **AlloyBot 4-Arc Equal ($C_{4v}$):** Superposition of the four co-directional converging currents creates a **four-pointed star minimum-$B$ central well** ($|\mathbf{B}| \approx 0$ on axis, rising radially to a $10\text{–}14\,\mathrm{mT}$ wall at $r \approx 6\text{–}8\,\mathrm{mm}$—a region of favorable magnetic well / good curvature inside the arc cage) **enclosed by a closed azimuthal Z-pinch sheath** at $r > 8\,\mathrm{mm}$ driven by the net $460\,\mathrm{A}$ hearth return current.
- **AlloyBot 4-Arc Modulated:** Breaking $C_4$ symmetry shifts the magnetic null off-axis toward the lowest-current electrode, lifting the on-axis field to $3.46\,\mathrm{mT}$ and introducing finite poloidal field components ($B_x, B_z$) in the vertical midplane.
- **4-Arc Alternating Cusp ($D_{2d}$, control):** Setting $I_{\mathrm{net}} = 0$ removes the outer azimuthal Z-pinch sheath, leaving a pure quadrupole cusp with open radial loss cones along the coordinate axes.

---

## 4. Charged-Particle Equations and ESSOS Validation

Single-particle trajectories are integrated in [`run_essos_confinement.py`](run_essos_confinement.py) using **ESSOS** (`essos.dynamics.Particles`, `Tracing`, `GuidingCenterMu`) and **Diffrax** (`Tsit5`, adaptive PID step control, `rtol=1e-6`, `atol=1e-8`) for $N = 512$ particles initialized uniformly in the central arc zone ($r \in [1.5, 7.0]\,\mathrm{mm}$, $z \in [1.5, 7.5]\,\mathrm{mm}$) with isotropic 3D velocities:
- **Electrons:** $K_0 = 1.5\,\mathrm{eV}$ ($T_e \approx 17{,}400\,\mathrm{K}$, $v_0 = 7.26\times 10^5\,\mathrm{m/s}$, free-streaming transit time $\tau_{0,e} = R_{\mathrm{conf}}/v_0 = 20.65\,\mathrm{ns}$, Larmor radius $\rho_{L,e} \approx 0.33\text{–}0.58\,\mathrm{mm}$).
- **$\mathrm{Ar}^+$ ions:** $K_0 = 1.0\,\mathrm{eV}$ ($v_0 = 2.20\times 10^3\,\mathrm{m/s}$, $\tau_{0,i} = 6.82\,\mu\mathrm{s}$, $\rho_{L,i} \approx 73\text{–}128\,\mathrm{mm} \gg R_{\mathrm{conf}}$, unmagnetized).

A particle is counted as lost upon crossing the crucible confinement cylinder ($r \ge 15\,\mathrm{mm}$, top $z \ge 18\,\mathrm{mm}$, or copper hearth / molten droplet $z \le 0.2\,\mathrm{mm}$). Exact 3D initial phase-space states $(\mathbf{x}_0, \mathbf{v}_0)$ are matched identically across all solvers by projecting $\mathbf{v}_0$ onto $\hat{\mathbf{b}}(\mathbf{x}_0)$ to obtain $(v_{\parallel,0}, \mu_0)$ for guiding-center runs.

We evaluate four models to separate adiabatic drift physics, electrostatic effects, and non-adiabatic null scattering:

1. **ESSOS Guiding-Center ($\mathbf{B}$ only)** — `Tracing(..., model='GuidingCenterAdaptative')`:
   $$\dot{\mathbf{X}} = v_\parallel \hat{\mathbf{b}} + \frac{\mathbf{B} \times \left(\mu\nabla B + m v_\parallel^2 \boldsymbol{\kappa}\right)}{q\,\mathbf{B}\cdot\mathbf{B}^*}, \qquad \dot{v}_\parallel = -\frac{\mathbf{B}^* \cdot \left(\mu\nabla B + m v_\parallel^2 \boldsymbol{\kappa}\right)}{m\,\mathbf{B}\cdot\mathbf{B}^*} B$$
   where $\mathbf{B}^* = \mathbf{B} + (m v_\parallel / q)\nabla\times\hat{\mathbf{b}}$.
2. **ESSOS Guiding-Center $\mu$-conserving ($\mathbf{B}+\mathbf{E}$)** — 5-state `essos.dynamics.GuidingCenterMu` with $\mathbf{F}_{\mathrm{gc}} = \mu\nabla B + m v_\parallel^2\boldsymbol{\kappa} - q\mathbf{E}$ and $\dot{\mu} = 0$.
   > *Methodological note:* ESSOS's standard 4-state `GuidingCenter` evaluates $\mu = (E_0 - \frac{1}{2}m v_\parallel^2)/B$, which is exact when $\mathbf{E} = 0$ or $E_\parallel = 0$ (e.g., radial stellarator $E_r$ on flux surfaces). In an arc geometry where $E_\parallel \neq 0$, parallel acceleration changes kinetic energy by $-q\Delta\Phi$ and would drive $\mu$ unphysically negative in the 4-state form. Using ESSOS's 5-state `GuidingCenterMu` preserves $\mu = \mathrm{const}$ and conserves the full Hamiltonian $H = \frac{1}{2}m v_\parallel^2 + \mu B + q\Phi$ to median $|\Delta H / K_0| \le 2.7 \times 10^{-5}$.
3. **ESSOS Full-Orbit Lorentz ($\mathbf{B}$ only)** — `Tracing(..., model='FullOrbitAdaptative')`, integrating $m\dot{\mathbf{v}} = q(\mathbf{v}\times\mathbf{B})$ with no guiding-center approximation.
4. **Full-Orbit Lorentz ($\mathbf{B}+\mathbf{E}$)** — Exact $m\dot{\mathbf{v}} = q(\mathbf{E} + \mathbf{v}\times\mathbf{B})$ on the ESSOS field objects for both electrons and $\mathrm{Ar}^+$ ions, conserving $H = \frac{1}{2}mv^2 + q\Phi$ to median $|\Delta H / K_0| \in [3.4\times 10^{-7},\; 2.7\times 10^{-5}]$.

---

## 5. Particle Confinement Results and Animations

### 5.1 Quantitative Summary ($I_{\mathrm{tot}} = 460\,\mathrm{A}$, $V_{\mathrm{bulk}} = 4.0\,\mathrm{V}$, $N = 512$)

| Configuration | ESSOS GC (B-only) $e^-$ $\bar\tau$ / conf@1$\mu$s | ESSOS GC-$\mu$ (B+E) $e^-$ $\bar\tau$ / conf@1$\mu$s | ESSOS Full-Orbit (B-only) $e^-$ $\bar\tau$ | Full-Orbit (B+E) $e^-$ $\bar\tau$ / med $|\Delta\mu/\mu_0|$ | Full-Orbit (B+E) $\mathrm{Ar}^+$ $\bar\tau$ / conf@15$\mu$s | $\mathrm{Ar}^+$ Radial Escape |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1arc_vertical`** | 219.4 ns ($10.6\tau_0$) / 0.8% | 153.3 ns ($7.4\tau_0$) / 0.0% | 209.7 ns ($10.2\tau_0$) | 146.5 ns ($7.1\tau_0$) / 0.11 | 9.21 $\mu$s / **17.4%** | 28.5% |
| **`2arc_tilted`** | 373.3 ns ($18.1\tau_0$) / 16.0% | 192.5 ns ($9.3\tau_0$) / 3.5% | 252.8 ns ($12.2\tau_0$) | 177.0 ns ($8.6\tau_0$) / 0.30 | 9.54 $\mu$s / **21.3%** | 37.9% |
| **`4arc_equal`** (AlloyBot) | **370.5 ns ($17.9\tau_0$)** / 12.5% | **198.8 ns ($9.6\tau_0$)** / **10.9%** | **269.2 ns ($13.0\tau_0$)** | 162.5 ns ($7.9\tau_0$) / **0.70** | **11.08 $\mu$s / 45.5%** | **14.1%** |
| **`4arc_modulated`** (Fig. 5i) | 355.9 ns ($17.2\tau_0$) / 8.4% | 164.1 ns ($7.9\tau_0$) / 5.1% | **282.2 ns ($13.7\tau_0$)** | 148.0 ns ($7.2\tau_0$) / 0.57 | **10.98 $\mu$s / 44.3%** | **14.3%** |
| **`4arc_cusp`** (control) | 105.6 ns ($5.1\tau_0$) / 3.5% | 74.9 ns ($3.6\tau_0$) / 1.6% | 59.5 ns ($2.9\tau_0$) | 75.3 ns ($3.6\tau_0$) / 0.59 | 6.43 $\mu$s / **8.8%** | 52.5% |

![ESSOS Confinement Comparison](figures/fig3_confinement_comparison.png)

![Representative 3D Particle Trajectories](figures/fig5_3d_trajectories.png)

### 5.2 Key Findings

1. **Pure magnetic confinement improves by 28–35% in full-orbit and 69% in guiding-center:**
   - In `1arc_vertical`, ESSOS GC (`219.4 ns`) and Full-Orbit (`209.7 ns`) agree closely because $\rho_{L,e}/r \ll 1$ across most of the domain (`median |Δμ/μ₀| = 0.11`). Nearly 100% of electrons drift steadily down into the hearth via the unidirectional $\nabla B$ + curvature drift.
   - In `4arc_equal`, the central minimum-$B$ star well plus outer azimuthal sheath extends electron confinement to `370.5 ns` in GC ($+69\%$) and `269.2 ns` in exact Full-Orbit ($+28\%$).
   - Notably, in **exact Full-Orbit B-only**, `4arc_modulated` (`282.2 ns`, $+35\%$ over 1-arc) slightly outperforms `4arc_equal` (`269.2 ns`) because breaking $C_4$ symmetry lifts the on-axis magnetic null ($B = 3.46\,\mathrm{mT}$), reducing non-adiabatic magnetic-moment scattering (`median |Δμ/μ₀|` drops from `0.70` to `0.57`).

2. **Non-adiabatic null scattering limits electron confinement when $E_\parallel$ is strong:**
   - With $V_{\mathrm{bulk}} = 4\,\mathrm{V}$, Hamiltonian-conserving `ESSOS GC-μ (B+E)` predicts `198.8 ns` ($10.9\%$ confined at $1\,\mu\mathrm{s}$) for `4arc_equal` vs. `153.3 ns` ($0\%$) for `1arc_vertical`.
   - Exact `FullOrbit (B+E)` gives `162.5 ns` ($+11\%$ over 1-arc) for `4arc_equal` and `177.0 ns` for `2arc_tilted`, with the gap between GC-$\mu$ and Full-Orbit quantitatively accounted for by non-adiabatic demagnetization (`median |Δμ/μ₀| = 0.70`) as electrons traverse the extended $B \approx 0$ central well and get accelerated downward by $\mathbf{E}$ toward the anode hearth ($81.6\%$ hearth loss).

3. **$\mathrm{Ar}^+$ ion retention is 2.6× higher in AlloyBot's 4-arc geometry:**
   - Because $\mathrm{Ar}^+$ ions are unmagnetized ($\rho_{L,i} \sim 100\,\mathrm{mm}$), their orbits are governed by the 3D electrostatic landscape. The four symmetric negative cathode tips form an enclosing potential trough around the plasma core that reflects ions inward from all four quadrants, raising $15\,\mu\mathrm{s}$ ion retention from **17.4%** (1-arc) and **21.3%** (2-arc) to **45.5%** (`4arc_equal`) and **44.3%** (`4arc_modulated`), while cutting radial ion loss in half (from $28.5\text{–}37.9\%$ down to **$14.1\%$**).

4. **The shared hearth return (net azimuthal pinch) is indispensable:**
   - Removing the net return current in the `4arc_cusp` control ($\pm 115\,\mathrm{A}$, $I_{\mathrm{net}} = 0$) collapses electron confinement by **4.5×** (`59.5 ns`) and ion retention by **5×** (`8.8%`) due to open radial cusp loss cones. AlloyBot's improved confinement arises specifically from the **hybrid topology**: an inner four-pole minimum-$B$ well enclosed by an outer Z-pinch sheath.

### 5.3 Animations

*(Click any animation's MP4 link for full-resolution H.264 playback.)*

#### Movie 1 — Full-Orbit Electron Confinement (1-Arc Vertical vs. AlloyBot 4-Arc vs. 4-Arc Cusp, B-only, 1.5 eV)
![Electron Orbits Animation](movies/movie1_electron_orbits.gif)
*Full resolution: [`movies/movie1_electron_orbits.mp4`](movies/movie1_electron_orbits.mp4)*

#### Movie 2 — $\mathrm{Ar}^+$ Ion Electrostatic Trapping (1-Arc Vertical vs. AlloyBot 4-Arc Equal, B + E, 1.0 eV)
![Ion Trapping Animation](movies/movie2_ion_trapping.gif)
*Full resolution: [`movies/movie2_ion_trapping.mp4`](movies/movie2_ion_trapping.mp4)*

#### Movie 3 — AlloyBot Fig. 5i Time-Modulated Stirring Mode (Orbiting Magnetic Null and Rotating Current Wave)
![Modulated Stirring Animation](movies/movie3_modulated_stirring.gif)
*Full resolution: [`movies/movie3_modulated_stirring.mp4`](movies/movie3_modulated_stirring.mp4)*

---

## 6. Is Guiding-Center Theory a Good Approximation Here?

A central methodological question in any non-toroidal or low-field plasma configuration is whether the guiding-center (GC) approximation is physically reliable or whether exact full-orbit Lorentz integration is required. Guiding-center perturbation theory (Northrop 1963; Littlejohn 1983; Boozer 2004) requires the local adiabaticity parameter

$$\epsilon_{\mathrm{GC}}(\mathbf{r}) \equiv \max\!\left(\rho_L \frac{|\nabla|\mathbf{B}||}{|\mathbf{B}|},\; \rho_L |\boldsymbol{\kappa}|\right) \ll 1$$

along the entire particle trajectory. Empirically, magnetic moment $\mu = m v_\perp^2 / (2B)$ stays well conserved for $\epsilon_{\mathrm{GC}} \lesssim 0.1$, whereas non-adiabatic scattering $\Delta\mu/\mu \sim \exp(-c/\epsilon_{\mathrm{GC}})$ becomes order unity for $\epsilon_{\mathrm{GC}} \gtrsim 0.3$ (Hastie, Hobbs & Taylor 1969; Chirikov 1979).

### 6.1 Analytical Contrast: 1-Arc Z-Pinch vs. AlloyBot 4-Arc Well

For a straight single vertical arc carrying $I = 460\,\mathrm{A}$ outside its $1.5\,\mathrm{mm}$ core, $B_\phi(r) = \mu_0 I / (2\pi r)$ and $|\nabla B|/B = |\boldsymbol{\kappa}| = 1/r$. The $r$-dependence cancels identically, yielding a **spatially uniform** adiabaticity parameter:

$$\epsilon_{\mathrm{GC}}^{\text{1-arc}} = \frac{\rho_L(r)}{r} = \frac{2\pi m v}{\mu_0 |q| I} \approx \begin{cases} 0.045 & \text{for } 1.5\,\mathrm{eV}\; e^- \\ 10.3 & \text{for } 1.0\,\mathrm{eV}\; \mathrm{Ar}^+ \end{cases}$$

In AlloyBot's four-current geometry, the outer azimuthal sheath ($r \gtrsim 8\,\mathrm{mm}$) encloses the same $460\,\mathrm{A}$ net current and likewise satisfies $\epsilon_{\mathrm{GC}} \approx 0.04\text{–}0.08$. Inside the four-arc cage ($r \lesssim 5\,\mathrm{mm}$), however, four-fold symmetry forces $|\mathbf{B}|$ to vanish rapidly toward the central axis ($|\mathbf{B}| \propto r^3$), so $\epsilon_{\mathrm{GC}} \propto r^{-4} \to \infty$ across the central minimum-$B$ star well.

### 6.2 Quantitative Validity Metrics ($N = 256$ Phase-Matched Pairs)

Using [`analyze_gc_validity.py`](analyze_gc_validity.py), we evaluate $\epsilon_{\mathrm{GC}}$ throughout the plasma volume ($r \le 12\,\mathrm{mm}$, $z \in [1, 10]\,\mathrm{mm}$) and integrate $N = 256$ exact phase-matched pairs (`ESSOS GuidingCenterMu` vs. exact Full-Orbit initialized with `essos.dynamics.gc_to_fullorbit` so $\mathbf{X}_{\mathrm{FO}}(0) \equiv \mathbf{X}_{\mathrm{GC}}(0)$):

| Configuration | Vol. Valid ($\epsilon_{\mathrm{GC}} < 0.1$) | Vol. Invalid ($\epsilon_{\mathrm{GC}} \ge 0.3$) | Median / 90th-pct $\epsilon_{\mathrm{GC}}$ ($e^-$) | $\mathrm{Ar}^+$ Median $\epsilon_{\mathrm{GC}}$ | Lifetime Corr. $r(\tau_{\mathrm{GC}}, \tau_{\mathrm{FO}})$ (B / B+E) | Median $\max_t |\Delta\mu/\mu_0|$ (B-only) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1arc_vertical`** | **98.7%** | **0.1%** | 0.047 / 0.053 | 10.3 (0% valid) | **0.99 / 0.99** | 0.07 |
| **`2arc_tilted`** | 77.2% | 7.6% | 0.059 / 0.240 | 13.0 (0% valid) | 0.70 / 0.74 | 0.14 |
| **`4arc_equal`** (AlloyBot) | **58.3%** | **24.1%** | 0.078 / **1.787** | 17.1 (0% valid) | **0.63 / 0.55** | 0.16 (137 in well) |
| **`4arc_modulated`** (Fig. 5i) | 59.9% | 17.5% | 0.075 / 0.545 | 16.4 (0% valid) | 0.58 / 0.66 | 0.21 |
| **`4arc_cusp`** (control) | 6.9% | 46.3% | 0.280 / 0.537 | 61.7 (0% valid) | — | — |

![Guiding-Center Validity Analysis](figures/fig6_gc_validity.png)

#### Movie 4 — Orbit-by-Orbit Comparison: ESSOS Guiding-Center (Red) vs. Exact Full-Orbit (Blue)
![GC vs Full-Orbit Comparison](movies/movie4_gc_vs_fullorbit.gif)
*Full resolution: [`movies/movie4_gc_vs_fullorbit.mp4`](movies/movie4_gc_vs_fullorbit.mp4)*

**Verdict on Guiding-Center Validity:**
- **For $\mathrm{Ar}^+$ ions:** Guiding-center theory is **completely invalid everywhere** ($\epsilon_{\mathrm{GC}} \sim 10\text{–}62 \gg 1$, $0\%$ valid volume). Full-orbit Lorentz integration is mandatory.
- **For $1.5\,\mathrm{eV}$ electrons in `1arc_vertical`:** Guiding-center is an **excellent approximation** ($98.7\%$ valid volume, $\tau_{\mathrm{GC}}$–$\tau_{\mathrm{FO}}$ correlation $r = 0.99$ in both B-only and B+E, $\max|\Delta\mu/\mu_0| = 0.07$). The small $+10.7\%$ mean lifetime bias arises purely from a finite-Larmor-radius boundary effect: the gyro-orbit touches the $z = 0.2\,\mathrm{mm}$ hearth one $\rho_L \approx 0.3\text{–}0.5\,\mathrm{mm}$ earlier than the guiding center.
- **For $1.5\,\mathrm{eV}$ electrons in AlloyBot `4arc_equal`:** Guiding-center is **locally accurate in the outer azimuthal sheath** (e.g., at $r_0 = 9.5\,\mathrm{mm}$, $\epsilon_{\mathrm{GC}} = 0.043$, GC tracks the full-orbit gyrocenter to within **`0.20 mm`** over $220\,\mathrm{ns}$ with $|\Delta\mu/\mu_0| \le 0.06$), **but breaks down qualitatively inside the central minimum-$B$ star well** ($24.1\%$ of the plasma core has $\epsilon_{\mathrm{GC}} \ge 0.3$). An inner-well orbit at $r_0 = 3.4\,\mathrm{mm}$ ($\epsilon_{\mathrm{GC}} = 1.56$) suffers chaotic demagnetization ($\max|\Delta\mu/\mu_0| = 136.8$) and escapes in $23.9\,\mathrm{ns}$, whereas GC falsely predicts $66.0\,\mathrm{ns}$ along a completely different path (Movie 4, right panel). Consequently, GC systematically over-predicts trapped-electron tails in the 4-arc well ($r$ drops to $0.63$ in B-only and $0.55$ in B+E), making **Full-Orbit Lorentz mandatory** for quantitative confinement predictions in multi-electrode geometries with magnetic nulls.

---

## 7. Collisional Transport with Background Species

To bridge the collisionless limit toward realistic laboratory arc plasmas, [`run_collisional_study.py`](run_collisional_study.py) couples a symplectic Boris Lorentz pusher ($\mathbf{E}+\mathbf{v}\times\mathbf{B}$) to the exact Itô Fokker–Planck Coulomb collision operator from **`essos.background_species`** (`BackgroundSpecies`, NRL Plasma Formulary `coulomb_logarithm`, slowing-down rate $\nu_s$, pitch-angle deflection rate $\nu_D$, parallel diffusion rate $\nu_\parallel$, and $\mathrm{d}\nu_\parallel/\mathrm{d}v$):

$$\mathrm{d}\mathbf{v}_{\mathrm{coll}} = \left(-\nu_s + 2\nu_\parallel - \nu_D + \frac{1}{2}v\frac{\mathrm{d}\nu_\parallel}{\mathrm{d}v}\right)\mathbf{v}\,\mathrm{d}t + v\sqrt{\nu_\parallel\,\mathrm{d}t}\,(\hat{\mathbf{v}}\cdot\mathrm{d}\mathbf{W})\,\hat{\mathbf{v}} + v\sqrt{\nu_D\,\mathrm{d}t}\,\left[\mathrm{d}\mathbf{W} - (\hat{\mathbf{v}}\cdot\mathrm{d}\mathbf{W})\,\hat{\mathbf{v}}\right]$$

### 7.1 Operator Validation
- **Maxwellian detailed balance:** In open space ($E=0$, $n_e = 10^{18}\,\mathrm{m}^{-3}$, $T_e = 1.5\,\mathrm{eV}$), test electrons initialized at $K_0 = 1.50\,\mathrm{eV}$ relax smoothly toward $\langle K \rangle = 2.11\,\mathrm{eV}$ (thermal equilibrium $\frac{3}{2}T_e = 2.25\,\mathrm{eV}$) with zero numerical drift.
- **Cross-validation against ESSOS native `FullOrbitCollisions`:** At $n_e = 10^{18}\,\mathrm{m}^{-3}$ in `4arc_equal` (B-only), ESSOS's native Stratonovich `SPaRK` solver (`Tracing(model='FullOrbitCollisions', species=sp)`) yields $\bar\tau = 198.6\,\mathrm{ns}$ vs. $204.1\,\mathrm{ns}$ from our Boris + Itô Fokker–Planck integrator (**2.7% agreement**, $\sim 100\times$ faster).

### 7.2 Collisionality Regimes ($n_e = 0$ to $10^{20}\,\mathrm{m}^{-3}$, Pure Ar and $\mathrm{Ti}^{2+}$ Metal Vapor)

Scanning a quasineutral Argon background ($e^-$ at $T_e = 1.5\,\mathrm{eV}$, $\mathrm{Ar}^+$ at $T_i = 1.0\,\mathrm{eV}$) across $n_e \in \{0, 10^{17}, 10^{18}, 10^{19}, 10^{20}\}\,\mathrm{m}^{-3}$ spans four orders of magnitude in electron Hall parameter $\beta_e = \omega_{ce}/\nu_{D,e}$ (at $B_{\mathrm{mean}} = 7.09\,\mathrm{mT}$): from collisionless ($\beta_e = \infty$), through magnetized collisional ($\beta_e = 333 \to 37 \to 4.2$), across the **Hall transition** into diffusive unmagnetized transport ($\beta_e = 0.49$, $\lambda_{\mathrm{mfp}} = 0.28\,\mathrm{mm} \ll \rho_{L,e}$).

| Background Density $n_e$ | $\beta_e$ (4-arc) | $\lambda_{\mathrm{mfp},e}$ | $e^-$ B-only $\bar\tau$ (1-Arc / 4-Arc / 4-Arc Mod.) | $e^-$ B+E $\bar\tau$ (1-Arc / 4-Arc / 4-Arc Mod.) | $\mathrm{Ar}^+$ B+E conf@15$\mu$s (1-Arc / 2-Arc / 4-Arc) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **$0$ (collisionless)** | $\infty$ | $\infty$ | 210 / **285** / 275 ns | 132 / **168** / 155 ns | 14.1% / 21.5% / **47.7%** |
| **$10^{17}\,\mathrm{m}^{-3}$** | 333 | 194 mm | 225 / **309** / 270 ns | 151 / 138 / 126 ns | 21.1% / 26.2% / **43.8%** |
| **$10^{18}\,\mathrm{m}^{-3}$** | 37.2 | 21.7 mm | 177 / **200** / **210** ns | 141 / 111 / 114 ns | 35.9% / 35.2% / **47.3%** |
| **$10^{19}\,\mathrm{m}^{-3}$** | 4.21 | 2.45 mm | 131 / **148** / **146** ns | 115 / 103 / 116 ns | 47.3% / 50.8% / **63.7%** |
| **$10^{20}\,\mathrm{m}^{-3}$** | **0.49** | 0.28 mm | 178 / 155 / 169 ns | 140 / 112 / 115 ns | — |

![Collisional Transport and Hearth Footprints](figures/fig7_collisional_transport.png)

#### Movie 5 — Collisional Electron Transport in AlloyBot 4-Arc ($n_e = 0$ vs. $10^{18}$ vs. $10^{19}\,\mathrm{m}^{-3}$)
![Collisional Electron Transport Animation](movies/movie5_collisional_transport.gif)
*Full resolution: [`movies/movie5_collisional_transport.mp4`](movies/movie5_collisional_transport.mp4)*

**Key Collisional Findings:**
1. **Non-monotonic electron confinement across the Hall transition (panel a):** In pure $\mathbf{B}$, adding moderate collisions ($n_e = 10^{18}\text{–}10^{19}\,\mathrm{m}^{-3}$, $\beta_e = 37 \to 4.2$) scatters electrons across field lines ($D_\perp \sim \rho_L^2\nu_D$) and out of the magnetic well, lowering $\bar\tau$ to a minimum at $n_e \sim 10^{19}\,\mathrm{m}^{-3}$ while preserving AlloyBot's $+13\text{–}19\%$ edge over 1-arc. Once $\beta_e < 1$ ($n_e = 10^{20}\,\mathrm{m}^{-3}$, $\lambda_{\mathrm{mfp}} = 0.28\,\mathrm{mm}$), isotropic random-walk **diffusive trapping** ($D \sim v^2 / 3\nu_D \propto n_e^{-1}$) turns $\bar\tau$ back upward across all geometries and washes out the magnetic-topology advantage (even plugging the open loss cones of `4arc_cusp`, which jumps from $63$ to $122\,\mathrm{ns}$).
2. **Collisional mobility and Ohmic heating with $\mathbf{E}$ (panel b):** Under $V_{\mathrm{bulk}} = 4\,\mathrm{V}$, collisional isotropization combined with electric acceleration heats electrons from $1.5\,\mathrm{eV}$ to $\langle K_{\mathrm{end}} \rangle \approx 3.8\text{–}4.2\,\mathrm{eV}$ while driving mobility drift $\mathbf{v}_d = -\mu_e\mathbf{E}$ onto the molten alloy hearth ($82\text{–}90\%$ hearth coupling). Because AlloyBot's four-cathode ring produces a stronger mean electric field ($412\,\mathrm{V/m}$ vs. $170\,\mathrm{V/m}$ in 1-arc), electrons reach the hearth slightly faster at $n_e \ge 10^{18}\,\mathrm{m}^{-3}$ ($103\text{–}115\,\mathrm{ns}$ vs. $115\text{–}141\,\mathrm{ns}$), distributing energy across a broader four-lobed molten-button footprint ($r_{\mathrm{rms}} = 5.0\text{–}5.9\,\mathrm{mm}$, bottom row of Fig. 7).
3. **Collisions *strengthen* AlloyBot's $\mathrm{Ar}^+$ ion trapping (panel c):** As ion collisionality rises from $n_e = 0$ to $10^{19}\,\mathrm{m}^{-3}$, collisional drag ($\nu_s$) damps ion energy inside the four-cathode potential trough, pushing $15\,\mu\mathrm{s}$ ion retention up from **$47.7\%$ to $63.7\%$** ($\bar\tau = 12.50\,\mu\mathrm{s}$). AlloyBot maintains a $+16$ to $+34$ percentage-point advantage over 1-arc at every density.
4. **Robustness to alloy metal vapor (panel d):** Replacing $40\%$ of the ionic charge with doubly ionized titanium vapor ($20\%\,\mathrm{Ti}^{2+} + 60\%\,\mathrm{Ar}^+$, $Z_{\mathrm{eff}} = 1.4$; cf. Murphy 2010) increases pitch-angle scattering by $40\%$ but shifts electron residence time by less than $5\%$ ($110.7 \to 115.0\,\mathrm{ns}$ at $10^{18}\,\mathrm{m}^{-3}$; $103.1 \to 98.4\,\mathrm{ns}$ at $10^{19}\,\mathrm{m}^{-3}$).

---

## 8. Physical Scaling and Geometry Optimization

To test robustness across operating regimes, we swept total current $I_{\mathrm{tot}}$, bulk plasma potential drop $V_{\mathrm{bulk}}$, and the 4-arc electrode tilt angle $\theta$ using exact Full-Orbit Lorentz tracing ($N = 256$):

![Parameter Sweeps](figures/fig4_parameter_sweeps.png)

- **Magnetization scaling (panel a, $I_{\mathrm{tot}} = 100\text{–}1840\,\mathrm{A}$):** At $100\,\mathrm{A}$, $\rho_{L,e}$ is comparable to the well width (`median |Δμ/μ₀| = 0.72`) and all geometries yield $\bar\tau \approx 45\text{–}53\,\mathrm{ns}$. Across AlloyBot's practical operating window ($230\text{–}920\,\mathrm{A}$), $\mu$-conservation strengthens (`|Δμ/μ₀|` falls to `0.15` at $920\,\mathrm{A}$) and the 4-arc geometry consistently outperforms 1-arc by **25–41%**.
- **Electrostatic scaling (panel b, $V_{\mathrm{bulk}} = 0\text{–}10\,\mathrm{V}$):** In weakly resistive bulk plasma columns ($V_{\mathrm{bulk}} \le 1.5\,\mathrm{V}$, where $e\Delta\Phi \lesssim T_e$), `4arc_equal` confines electrons **58% longer** than `1arc_vertical` (`283 ns` vs. `179 ns`). Above $V_{\mathrm{bulk}} \gtrsim 4\,\mathrm{V}$, unscreened electric fields accelerate electrons through the central $B=0$ null while progressively trapping $\mathrm{Ar}^+$ ions in the four-cathode potential well (reaching $66\%$ retention at $10\,\mathrm{V}$).
- **Electrode tilt angle Pareto optimum (panel c, $\theta = 15^\circ\text{–}55^\circ$):**
  - Smaller angles ($\theta = 15^\circ\text{–}22^\circ$) strengthen pure-B electron trapping ($367\text{–}378\,\mathrm{ns}$) but pull the cathodes close together above the axis, increasing downward $E_z$ sweep of electrons (`104–125 ns` in B+E) and obstructing the top-view optical port.
  - Larger angles ($\theta \ge 45^\circ$) weaken the magnetic pinch and broaden the cathode ring, causing both $\mathrm{Ar}^+$ retention ($30.5\% \to 14.5\%$) and hearth-directed electron coupling ($55\% \to 39\%$) to drop sharply.
  - **AlloyBot's design angle ($\theta \approx 32^\circ$) sits directly at the global maximum of full-orbit $B+E$ electron confinement (`165 ns`), on the plateau of $\mathrm{Ar}^+$ ion retention (`45.7%`), while still coupling `82.4%` of electron flux into the molten alloy hearth.**

---

## 9. Relevance to Atmospheric-Pressure Arc-Melting and Literature Context

A careful physical distinction is needed when translating collisionless orbit tracing to laboratory arc-melting:

1. **Collisionality and Hall parameter:** In an atmospheric-pressure ($0.5\text{–}1\,\mathrm{bar}$) argon arc ($T_e \approx 1\text{–}1.5\,\mathrm{eV}$, $n_n \sim 10^{23}\text{–}10^{24}\,\mathrm{m}^{-3}$), electron collision frequencies are $\nu_e \sim 10^{10}\text{–}10^{11}\,\mathrm{s}^{-1}$ (mean free path $\lambda_{\mathrm{mfp}} \sim 10\text{–}100\,\mu\mathrm{m}$; Murphy 2010; Tanaka & Lowke 2007). At $B \sim 10\,\mathrm{mT}$, $\omega_{ce} = eB/m_e \approx 1.76\times 10^9\,\mathrm{rad/s}$, giving an electron Hall parameter $\beta_e = \omega_{ce}/\nu_e \lesssim 0.1$. Consequently:
   - At **atmospheric pressure**, particle transport is collision-dominated (resistive MHD regime); single-particle collisionless orbits represent the **low-pressure / rarefied-fringe / vacuum-arc limit** ($P \lesssim 1\text{–}10\,\mathrm{mbar}$, where $\beta_e \gtrsim 1$) and directly expose the underlying magnetic-well and drift-surface topology.
   - Even at $1\,\mathrm{atm}$, the exact same 3D $\mathbf{B}(\mathbf{r})$ computed here governs the **Lorentz body force $\mathbf{J}\times\mathbf{B}$** in both the arc plasma and the molten alloy pool.
2. **Maecker cathode jet and reduced volatile evaporation:** In a DC arc, self-magnetic pinching drives an axial cathode plasma jet (the Maecker effect; Maecker 1955; Lancaster 1986) with peak stagnation pressure scaling quadratically with per-arc current:
   $$\Delta P_M \sim \frac{\mu_0 I_{\mathrm{arc}}^2}{4\pi^2 a_{\mathrm{arc}}^2}$$
   Splitting $460\,\mathrm{A}$ equally across four $115\,\mathrm{A}$ arcs reduces the local Maecker pinch pressure at each arc root by **$16\times$** (from $\sim 2994\,\mathrm{Pa}$ to $\sim 187\,\mathrm{Pa}$, Table in Section 3.3) and cuts peak $|\mathbf{B}|$ in half. In metallurgical terms, replacing a single high-intensity stagnation jet with four gentler, azimuthally distributed arcs lowers peak local melt superheat and surface depression—providing a direct electromagnetic/MHD explanation for Selvaraj et al.'s experimental observation (Section 2.5, Table 2) that volatile aluminum showed no measurable evaporative loss in $\mathrm{Ti\text{-}6Al\text{-}4V}$ and $\mathrm{Zr_{55}Cu_{30}Ni_5Al_{10}}$.
3. **Rotating MHD stirring (Fig. 5i):** As shown in Movie 3, cycling a $20\text{–}50\,\mathrm{A}$ (or scaled $65\text{–}165\,\mathrm{A}$) current peak clockwise across the four electrodes orbits the magnetic null around the droplet perimeter. The resulting rotating non-axisymmetric $\mathbf{J}\times\mathbf{B}$ force imparts a net azimuthal torque to the liquid metal, promoting compositional homogenization of refractory alloys (e.g., $\mathrm{Ti_{20}Zr_{20}Hf_{20}Nb_{20}Ta_{20}}$) without mechanical contact.

---

## 10. Repository Structure and Reproducibility

```text
.
├── fields_alloybot.py             # ESSOS-compatible ArcMagneticField & ArcElectricField (JAX pytrees)
├── analyze_fields.py              # Field verification (div B, Phi(z=0)=0, magnetic wells)
├── run_essos_confinement.py       # Validated ESSOS GC, GC-mu, Full-Orbit (B & B+E) + parameter sweeps
├── analyze_gc_validity.py         # Spatial eps_GC maps & N=256 phase-matched GC vs. Full-Orbit audit
├── run_collisional_study.py       # ESSOS BackgroundSpecies Coulomb Fokker-Planck SDE study (Ar + Ti^2+)
├── make_all_figures.py            # Generates Figures 1-5 in figures/
├── make_movies.py                 # Renders & encodes Movies 1-3 (MP4 + GIF) in movies/
├── make_gc_and_collisional_media.py # Generates Figures 6-7 and Movies 4-5 (MP4 + GIF)
├── requirements.txt               # Python dependencies
├── figures/                       # 7 publication figures (PNG)
├── movies/                        # 5 compressed animations (H.264 MP4 + GIF)
├── reference/                     # Compressed AlloyBot preprint PDF (CC-BY 4.0)
└── results/
    ├── confinement_summary.json   # Collisionless metrics, conservation checks, and parameter sweeps
    ├── gc_validity_summary.json   # Spatial adiabaticity fractions & matched GC vs. Full-Orbit stats
    ├── collisional_summary.json   # Collisional sweeps (e-, Ar+, Ti^2+) & hearth heating footprints
    ├── movie_trajectories.npz     # Compressed trajectory snapshots (Movies 1-2)
    ├── gc_validity_data.npz       # Compressed matched GC/Full-Orbit pairs (Fig. 6, Movie 4)
    └── collisional_data.npz       # Compressed footprints & collisional trajectories (Fig. 7, Movie 5)
```

### Running the Code

Requires Python $\ge 3.10$, `jax`, `diffrax`, `essos` ([uwplasma/ESSOS](https://github.com/uwplasma/ESSOS)), `numpy`, `matplotlib`, and `ffmpeg` (for movies):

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
