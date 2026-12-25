# AlloyBot: a four-electrode arc-melting furnace

AlloyBot is the four-electrode cold-hearth argon arc furnace for autonomous alloy synthesis of Selvaraj et al.,
Research Square (2026), [doi:10.21203/rs.3.rs-9761885/v1](https://doi.org/10.21203/rs.3.rs-9761885/v1): four tungsten
cathodes tilted over a titanium-alloy button on a water-cooled copper hearth. Geometry not given in the paper (tilt,
tip ring, gap) is estimated from its photographs.

Run the cases from the repository root with `meltax examples/alloybot/CASE.toml`:

| file | case |
|---|---|
| `arc_4x115.toml` | the four arcs at 115 A each, time-accurate |
| `arc_stir.toml` | the published stepped-stirring currents, 20, 50, 40 and 30 A |
| `pool_4x115.toml` | 3.4 cm3 Ti-6Al-4V button under four 115 A Gaussian spots: melting, then mixing of a tracer |
| `pool_stir.toml` | the same under the stirring pattern stepped once per quarter second |
| `pool_drop.toml` | a sessile-drop button with two-state hearth contact |

The rest is Python run from `examples/` (it imports this folder as the package `alloybot`):

| file | what |
|---|---|
| `design.py` | reduced model of the button: milliseconds per evaluation, differentiable, with priors on the unknown inputs |
| `design_study.py`, `design_confirm.py` | calibration, ensembles, sensitivities and measurement ranking of the reduced model, and its check against 3-D runs |
| `schedule.py` | arc time and energy to melt the button against a constant current |
| `waveform.py` | gradient of the melting energy in a current that varies in time, and a search with it |
| `studies.py` | named 3-D pool studies (scaling, turbulence, remelting, composition, gradients); `python -m alloybot.studies` |

These scripts write to `results/` at the repository root, which is not tracked. Without the outputs of
`design_study.py` the reduced model uses the calibration of December 2026, written into `design.py`.

The interactive AlloyBot calculator and web site live in the separate `alloybot-arc-confinement` repository.
