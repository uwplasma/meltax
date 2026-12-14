# Examples

Every case is a TOML file in `examples/`, run with `meltax run CASE.toml`. The figures and movies on this page come
from such runs and are drawn by `docs/make_media.py` (its docstring gives the commands).

| file | case | reference |
|---|---|---|
| `free_arc.toml` | free-burning argon arc, 200 A (100 and 300 A by override), 10 mm gap | Hsu, Etemadi and Pfender, J. Appl. Phys. 54, 1293 (1983) |
| `thermionic_arc.toml` | 200 A, 5 mm arc from a thermionic tungsten cathode | Lowke, Morrow and Haidar, J. Phys. D 30, 2033 (1997) |
| `cathode_pair.toml` | two vertical cathodes 6 mm apart, 100 A each | |
| `spot_weld.toml` | stationary spot weld on 304 stainless steel, 100 A | Zacharia and David (1991) |
| `tin_melting.toml` | tin melting in a side-heated cavity | Hannoun, Alexiades and Mai, Numer. Heat Transfer B 44, 253 (2003) |
| `pool_free_surface.toml` | the spot weld with a deforming top under a 150 Pa arc pressure | |
| `coupled_spot.toml` | 150 A TIG spot on 304 steel, arc and pool coupled both ways | configuration of Tanaka et al., Metall. Mater. Trans. A 33, 2043 (2002) |
| `alloybot/` | the four-electrode arc-melting furnace | Selvaraj et al., Research Square (2026) |

## Free-burning arc

![Temperature and flow of a 200 A free-burning arc](_static/free_arc.webp)

`free_arc.toml` at 200 A on a 70 µm grid. Left: temperature in a vertical plane through the cathode, with the 10 and
15 kK isotherms; the cathode is grey. Right: speed and streamlines. The Lorentz force pumps gas along the axis into
a jet that spreads over the anode; ambient gas is drawn in from the sides.

## Four-electrode furnace

![Four-electrode furnace: temperature and anode heat flux](_static/furnace.webp)

`alloybot/arc_4x115.toml`: four cathodes tilted by 35° over a titanium-alloy button, 115 A each, 0.2 mm grid,
run time-accurately. Left: temperature on the vertical plane through two opposite electrodes. Right: heat flux into
the button (electron and conduction terms) averaged over the second half of the record; the dashed circle is the
button edge. The four arcs repel one another's columns and bend outward, so the strongest heating sits near the edge
of the button rather than under the tips.

## Melt pool

![Melt-pool section and surface flow](_static/pool.webp)

`alloybot/pool_4x115.toml` on a 48-cell grid with a hearth contact conductance of 10⁴ W m⁻² K⁻¹, at steady state.
Left: temperature on the centre section, the melt front (liquid fraction 0.5) in cyan and the liquid velocity.
Right: speed and direction of the flow on the top surface, driven mostly by the temperature dependence of surface
tension (Marangoni stress) away from the hot spots.

## Melting

```{raw} html
<video src="_static/melting.mp4" autoplay loop muted playsinline width="100%"></video>
```

The same button heated from room temperature for 8 s on the 32-cell grid of the case file, about 20 minutes on a
laptop CPU (`make_media.py series examples/alloybot/pool_4x115.toml OUT.npz run.t_end=8.0 run.t_mix=0`). By the end
79 % of the button is liquid. Left: top surface; right: centre section, with the melt front in cyan and the liquid
velocity as arrows.

The melted fraction depends on the grid, most of all on the thickness of the top layer. The surface temperature
under an arc spot lies half a cell above the top cell centre, and on a coarse grid that half cell puts the spots at
the boiling point, where evaporation removes heat that should melt metal: 12 and 20 cells across give 60 % and 72 %.
Evaporation accounts for most of the 12-cell deficit; between 20 and 32 cells the stored heat differs by only two
points of the arc energy, and the rest of the change comes from how the grid resolves the pool. A thinner top layer
is the cheaper remedy: 20 cells with `pool.top=4` and `pool.top=8` give 80 % and 81 %, so the 32-cell value is
itself about two points low. These are values at 8 s of a button that is still melting, by about two points every
0.25 s.

## Surface flow

```{raw} html
<video src="_static/surface_flow.mp4" autoplay loop muted playsinline width="100%"></video>
```

The same run coloured by flow speed, as the pool deepens and the flow organises into cells under the four arc spots.

## The furnace application

`examples/alloybot/` holds the arc and pool cases of the furnace, a reduced model of the button for design studies
(milliseconds per evaluation, differentiable, with priors on inputs the paper does not give), and a web page that
serves it. Its README describes each file.
