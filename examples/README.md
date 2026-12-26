# Examples

Run any case with `meltax CASE.toml [table.key=value ...]`; results, figures and movies go to `results/<case>/`.

| file | case |
|---|---|
| `free_arc.toml` | free-burning argon arc, 200 A (100 and 300 A by override), 10 mm: Hsu, Etemadi and Pfender (1983) |
| `thermionic_arc.toml` | 200 A, 5 mm arc with a thermionic tungsten cathode: Lowke, Morrow and Haidar (1997) |
| `cathode_pair.toml` | two vertical cathodes 6 mm apart, 100 A each |
| `spot_weld.toml`, `spot_weld.py` | stationary spot weld on 304 stainless steel, 100 A: Zacharia and David (1991); the script prints the pool size |
| `pool_free_surface.toml` | the spot weld with a deformable surface under 150 Pa of arc pressure (small-amplitude model); writes the height `eta` |
| `coupled_spot.toml` | two-way coupled 150 A, 5 mm argon arc and melt pool on a 304 stainless plate: the configuration of Tanaka, Terasaki, Ushio and Lowke (2002) |
| `tin_melting.toml` | tin melting in a side-heated square cavity: Hannoun, Alexiades and Mai (2003) |
| `tutorials/` | sensitivities, inverse design and uncertainty of a small melting run, by differentiation: see the [tutorials](../docs/tutorials.md) |
| `alloybot/` | the four-electrode arc-melting furnace, see its [README](alloybot/README.md) |
