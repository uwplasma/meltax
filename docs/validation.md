# Validation

Each model is compared with published results that it should reproduce. The tables give the present state,
including where the model falls short; the tests in `tests/` check the smaller versions of these cases that run in
seconds.

![Computed against published values for the 200 A arc](_static/validation.webp)

## Free-burning arc, 200 A, 10 mm

`examples/free_arc.toml` against the values computed by Hsu, Etemadi and Pfender (J. Appl. Phys. 54, 1293, 1983,
Table II), with the default prescribed cathode current density, on grids of 50 to 100 µm at the tip:

| quantity | Hsu et al. (computed) | meltax | difference |
|---|---|---|---|
| peak temperature | 21.2 kK | 19.9 kK | −6 % |
| mass flow above 10 kK | 68.8 mg/s | 74.3 mg/s | +8 % |
| voltage along the axis | 13.3 V | 11.2 V | −16 % |
| peak speed on the axis | 294 m/s | 171 m/s | −42 % |
| pressure at the cathode tip | 842 Pa | 438 Pa | −48 % |

Temperature and mass flow agree to within 10 %; the jet is too slow and the pressure under the cathode too low. Both
depend on how the current is concentrated at the cathode tip, which the prescribed boundary condition fixes rather
than computes. Refining the grid from 100 to 50 µm changes these numbers by less than 10 %, so the gap lies in the model rather than the resolution.

## Thermionic cathode, 200 A, 5 mm

`examples/thermionic_arc.toml` with a conducting tungsten cathode that emits thermionically, against Lowke, Morrow and
Haidar (J. Phys. D 30, 2033, 1997), who computed a peak jet speed of about 440 m/s: meltax gives 351 to 364 m/s
(−17 to −20 %). The conducting cathode is an option (`cathode = "thermionic"`), not the default.

## Spot weld on 304 stainless steel

`examples/spot_weld.toml`, 100 A, against Zacharia and David (1991), whose model and the measurements of Kraus (1989)
give a pool 5.8 mm wide and 2.4 to 2.6 mm deep. With molecular properties meltax gives 5.5 to 5.7 mm and a depth of
0.8 to 1.1 mm; with the enhanced viscosity and conductivity that Zacharia and David used (about eight times the
molecular values, standing in for turbulence) it gives 5.8 to 6.6 mm and 2.4 to 3.0 mm. The weld time and heat-flux
radius are not given in the paper and are taken from the authors' companion report.

## Melting of tin

`examples/tin_melting.toml`, a side-heated square cavity at Ra 2.5 × 10⁵, against Hannoun, Alexiades and Mai (Numer.
Heat Transfer B 44, 253, 2003): their liquid fraction at 2500 s is about 0.60 (conduction alone gives 0.45);
meltax gives 0.588 on a 50 × 50 grid and 0.599 on 100 × 100.

## Not yet validated

- The four-electrode furnace: no measured temperatures or pool shapes are published for it. Its geometry is
  estimated from photographs, and its results are predictions.
- The arc-pool coupling has not been compared with a published coupled calculation; its tests check only that
  the exchange conserves current, heat and force, keeps symmetry and settles.
- The free surface is checked against analytic solutions (static shape, standing waves), not yet against a
  measured weld.
- Arc gradients are checked against finite differences of the solver itself. That shows they are derivatives
  of the model; their use depends on the accuracy of the model.
- Metal vapour in the arc is not modelled.
