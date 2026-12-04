# AlloyBot furnace model: the web page

A local page for experimentalists: set the furnace inputs, read predictions with intervals, run a coarse 3-D melt,
and browse the high-resolution results in `results/`. Server `alloybot/web.py` (standard library only), page
`alloybot/web.html` (Plotly from a CDN), tests `tests/test_web.py`.

## Start

```bash
pip install -r requirements.txt          # jax, solvax, scipy, numpy: the same environment as the models
python -m alloybot.web                    # serves http://localhost:8765/ on 127.0.0.1 only
python -m alloybot.web serve --port 9000  # another port
```

Open the printed address. The first estimate takes a few seconds (JAX import); later ones take well under a second.
The browser needs internet access once to load Plotly from cdn.jsdelivr.net.

The same computations run from the shell (the page's "Copy command" button prints these lines):

```bash
python -m alloybot.web instant I1=50 I2=20 I3=30 I4=40 period=1 h_contact=1e4   # tier 1, JSON on stdout
python -m alloybot.web job n=16 t_melt=20 --out run1                              # tier 2, run1/result.{json,npz}
```

## What the page computes

| tier | what | source | time on a laptop |
|---|---|---|---|
| 1 instant | column field and radius, pinch pressure, jet speed, landed arc heat, peak heat flux, Lorentz and Marangoni speeds, spot superheat, skull, melt fraction, bulk and peak temperature, time-to-melt bound, Al loss, mixing time | `alloybot/theory.py`, `pool.captured_fraction`, `pool.drop_balance`, `metal.evaporation` | 0.1-0.3 s per change (8 s for a new button volume: drop shape) |
| 2 minutes | coarse 3-D melt-pool run: melt front, surface temperature, flow, tracer; 20 frames | `pool.Pool` with Gaussian arc spots, one run at a time in a child process | 12 cells, 6 s: 1.5 min; 16 cells, 6 s: 2.5 min; 16 cells, 20 s: about 10 min (measured at load average 100-300) |
| 3 precomputed | anode maps and temperature planes of the arc runs, final 3-D state of the pool runs | `results/arc/*.npz`, `results/pool/*.npz` | instant |

Intervals: each unknown input (arc efficiency and voltage, heat and current radii, liquid properties, Al activity,
column and jet temperatures, cathode current density, argon film thickness; listed with sources on the page) is moved
to its low and high value one at a time; the changes are added in quadrature above and below the nominal value.
This is a sensitivity range, not a probability interval. When `alloybot/design.py` lands, `web.reduced` is the
one place to swap.

Every input shows whether its default is published, estimated from photographs, taken from the literature or
assumed, and its validated range; a value outside that range is computed but flagged in orange with a warning.
Every output carries its unit, its provenance (formula, reduced model, 3-D run, precomputed) and, where the
models are being corrected, a "preliminary" tag. The status banner is `results/STATUS.md` when that file exists,
otherwise the state paragraphs of `results/arc/HANDOFF.md` and `results/pool/HANDOFF.md`; the "What was
validated" tab shows the results READMEs. Both are read at request time, so they never go stale.

Tier-2 results are cached in `~/.cache/alloybot-web/<hash>/` (set `ALLOYBOT_WEB_CACHE` to move it); the hash covers
the inputs and the source of `pool.py` and `metal.py`, so a model change invalidates old runs.

## Security

- Binds to 127.0.0.1 by default. There is no authentication: do not bind to a public address; use an SSH tunnel.
- Requests whose `Host` header is not the server (DNS rebinding) or whose `Origin` is another site are refused.
- The API accepts only the numeric inputs listed on the page (finite numbers, clamped to hard limits, anything else
  is HTTP 400), the alloy names in `web.ALLOYS` and the case names found under `results/`. No file paths, shell
  input or code are accepted; bodies over 64 kB are refused. The 3-D run is started with a fixed argument list.
- One 3-D run at a time; cancelling kills its process.

## Running on a workstation or an HPC login node

On the remote machine (inside the project environment):

```bash
python -m alloybot.web --port 8765        # listens on the remote 127.0.0.1 only
```

On your laptop:

```bash
ssh -N -L 8765:127.0.0.1:8765 user@workstation
# through a jump host:
ssh -N -J user@gateway -L 8765:127.0.0.1:8765 user@login-node
```

then open http://localhost:8765/. If 8765 is taken on either side, change the first number (laptop port) or the
`--port`. On shared login nodes keep the tier-2 grid coarse or run the server inside an interactive allocation
(`salloc`, then tunnel to the compute node through the login node with `-J`). Login nodes usually forbid
long CPU jobs; tier 1 and tier 3 are light.

## A static read-only version (not built)

Tier 1 and tier 3 need no server. A static site could be produced by a script that (a) exports the tier-3 payloads
(`web.case_payload(name)` for every case) to JSON files, and (b) evaluates tier 1 on a grid of the inputs that
matter most (total and largest current, button volume, contact conductance, emissivity) and stores the outputs
and intervals as a table, which the page interpolates; or ports the closed forms of `theory.py` and the drop balance
to JavaScript (a few hundred lines; the drop shape would be tabulated by volume). `web.html` would read
`meta.json`, the case files and the table instead of calling `/api/*`, hide the 3-D run tab, and could then be
served from any static host (GitHub Pages, an institutional web space). The status banner and the validation
texts would be frozen at export time, so the export must be rerun whenever `results/` changes.
