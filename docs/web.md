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
| 1 instant | column field and radius, pinch pressure (exponential cathode profile), jet speed, gas thrust (split law), landed arc heat, peak heat flux, radiated and hearth power, Lorentz (merged spots) and Marangoni speeds, spot superheat, skull, melt fraction, bulk and peak temperature, time-to-melt and mixing-time lower bounds, Al loss | `alloybot/theory.py`, `pool.captured_fraction`, `pool.drop_balance`, `metal.evaporation`; in the browser `alloybot/web.js` | 7 ms in the browser; 0.1-0.3 s in Python |
| 2 minutes | coarse 3-D melt-pool run: melt front, surface temperature, flow, tracer; 20 frames | `pool.Pool` with Gaussian arc spots, one run at a time in a child process | 12 cells, 6 s: 1.5 min; 16 cells, 6 s: 2.5 min; 16 cells, 20 s: about 10 min (measured at load average 100-300) |
| 3 precomputed | anode maps and temperature planes of the arc runs, final 3-D state of the pool runs | `results/arc/*.npz`, `results/pool/*.npz` | instant |

Intervals: each unknown input (arc efficiency and voltage, heat and current radii, liquid properties, Al activity,
column and jet temperatures, cathode current density, argon film thickness; listed with sources on the page) is moved
to its low and high value one at a time; the changes are added in quadrature above and below the nominal value.
This is a sensitivity range, not a probability interval. When `alloybot/design.py` lands, `web.reduced` is the
one place to swap.

Every input shows whether its default is published, estimated from photographs, taken from the literature or
assumed, and its validated range; a value outside that range is computed but flagged in orange with a warning.
Every output carries its unit, its source chip (formula, reduced model, 3-D simulation) and, where relevant, a short
qualifier in plain words (the fifth field of `OUTPUTS` in `web.py`, shipped as `note`; for example "lower bound for
the assumed geometry"). The page carries no status banner or status tags: what the model assumes and how accurate it is
is stated as facts in the "Model and accuracy" section (static text in `web.html`, the reduced-model error filled in
from `results/design/model_error.json`) and in the "Assumptions and limitations" list (`status()` in
`build_site.py`). Wording rule for the public page: no work-in-progress language ("preliminary", "pending", "not
yet", ...); every limitation stays, written as a fact with its number.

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

## Page structure

One question per region, in reading order.

| region | content |
|---|---|
| bar | name; Export menu (pin, CSV, JSON, melt log, print, 3-D PNG); Present; theme; Share (copies the link with the inputs in the hash) |
| hero, left | "What happens when you melt this button?"; arc time defaults to the published 2-min cycle (120 s; 20 s is the shortest arc time that melts most cases of a 3.4 cm3 button); alloy, button size (with the mass), current per electrode (All equal: one slider; Set each: presets, the dial and one slider), arc time; the Assumptions button with the count of inputs that differ from default; warnings |
| hero, centre | the 3-D furnace, camera and stepping controls in a bar above it, one legend below it (temperature ramp, scale bar, one note); labels E1-E4 and the cut-away labels only |
| hero, right | four answers (`ANS`): does it melt through (the share of the 96 calibrated members whose largest melt fraction during the arc reaches the melted-through threshold 0.965, the same test as the calibration fact F1; the melt fraction at arc-off is the secondary number: yes at 90 % or more, likely 60-90 %, uncertain 40-60 %, unlikely below 40 %; the central inputs until the ensemble has run, and with prior ranges), time to full melt (flagged when it exceeds the arc time set), hot-spot temperature, melts to homogeneity (rounded up to whole melts, with the flips between them); each with value, unit, one plain sentence, one range and a Details block |
| Assumptions sheet | geometry, contact conductances, emissivities, pressure, stepping period, the unknown inputs, posterior or prior ranges; reset to defaults; Esc closes |
| tabs | Explore (operating map, recommendations, any output against any input, the contact-conductance strip); Arcs (arc and heat cards, one electrode or four, voltage oscillation, 3-D arc maps, arc model against measurements); Melt (cycle curves, melt, flow and evaporation cards, 3-D melt-pool results, coarse runs); Measure (questions, ranking, four-run protocol, enter my measurement); Model and accuracy (what is modelled and assumed, comparisons, calibration facts and posterior variant, assumptions and limitations, the film); Plan a melt |

The open tab is kept in the link (`tab=`). Each tab starts with one sentence saying what it answers. `#diag` (or the key D)
opens the diagnostics below the tabs. A first-visit hint, floating at the lower left so it pushes nothing, is dismissed once and remembered in
`localStorage` (`alloybot-hint`); the page works without storage.

Each quantity has one presentation: the four answers are not repeated as cards, and the cycle section shows only the
curves. Cards show label, value with unit, range and the qualifier (`note`); source, model error, the sparkline against
its input, the formula and what drives the range sit behind "Details".

**Adding a result.** Add it to `OUTPUTS` in `web.py` (label, unit, scale, provenance, qualifier, formula text, TeX, group,
sparkline input) and to `reduced` in both languages. It appears as a card in the tab that holds its group (`GROUPS` in
`web.html`: Arc and Heat to the button in Arcs; Melt, Flow and mixing, Evaporation in Melt), in the exports, the explore
menu and the diagnostics. A new group needs an entry in `GROUPS`; `test_page_structure` fails otherwise. Promoting a result
to an answer means editing `ANS`, `QUESTION` and `renderAnswers`.

**Design tokens** (`:root` in `web.html`). Type: `--fs-s` 13 px (labels, notes), `--fs-m` 15 px (body), `--fs-l` 20 px
(section titles, card values), `--fs-num` 32 px (answers and the headline); tabular numerals for values. Spacing `--s1`..`--s6`
= 4, 8, 12, 16, 24, 40 px. Radii `--r` 12 px (cards), `--r-s` 8 px (controls). One accent (`--accent`, orange) and one
shadow. Light and dark palettes are separate sets (dark uses lifted panels, a lighter accent and no drop shadow); the
furnace view is dark in both. Controls are at least 36 px high, 44 px on touch screens. Transitions are 160-200 ms and
off under reduced motion.

## UX audit (December 2026, before the restructuring)

Full-page screenshots of the deployed page at 1280 and 390 px, read as a first-time visitor:

- Within ten seconds a newcomer could not tell what the page answers. The first screen held a two-line tagline, three
  numbered step cards, four buttons, then a 3-D scene with four result cards laid over it; at 390 px no result was
  visible on the first screen (the page was 30 900 px tall, 14 100 px at 1280).
- Competing for attention: the overlaid cards against the scene, a long input panel (presets, dial, every geometry and
  contact input, an "unknown inputs" drawer), four bright current labels stacked on the button, and a sticky bar of
  section links.
- Redundant: the headline cards repeated four of the 30 result cards; the cycle section repeated ten cards again;
  every card carried a range bar, a sparkline, a source chip, a qualifier chip, a model-error line and a "why" drawer at
  once; "How accurate is it?", "Model and accuracy" and "Assumptions and limitations" overlapped.
- The four questions an operator asks (does it melt through, how long, how hot, how many melts) were spread over three
  sections and named differently in each.

## The public static site

`python scripts/build_site.py` writes `site/` (about 1 MB plus the 3-D library), which needs no server and works on
GitHub Pages or any static host:

| file | content |
|---|---|
| `index.html`, `web.js` | the page (copied from `alloybot/web.html`) and the browser port of tier 1 (`alloybot/web.js`) |
| `data/meta.json` | inputs, unknown inputs, outputs with formulas, constants, the argon table and the sessile-drop table |
| `data/reference.json` | Python results of `web.instant` on 24 inputs; the page checks itself against them (footer; full table with `#diag`) |
| `data/status.json` | the assumptions and limitations list, build date and commit |
| `data/results.json` | the 3-D results gallery: time-mean anode heat-flux and current maps of four furnace arc runs (resampled to 64 x 64) with per-electrode voltage mean and rms, the foot-ring and transport runs, melt fraction against time for 2.6 and 25 cm3, the flip-and-remelt spreads, the reduced model's error (`results_extras()`) |
| `data/library.json`, `data/library/*.bin` | the 3-D library: gzip of uint16 temperature, uint8 liquid fraction and tracer, int8 velocity per frame |

Commands: `build_site.py` (all tables, a few minutes), `build_site.py light` (page, status and privacy check only;
what the Pages workflow runs, needs only numpy and scipy), `build_site.py library-run DIR` (the coarse 3-D runs of
`LIBRARY`, one at a time, retrying runs that stop early at half the time step), `build_site.py library-pack DIR...`.
Every build ends with a privacy check that fails on home-directory paths, host or user names and e-mail addresses.

Tier 1 in the browser is a line-by-line port of `web.reduced`, not an emulator: the closed forms and the drop heat
balance (`pool.drop_balance`, 100-step bisection) take about 7 ms per evaluation with its 26 one-at-a-time changes.
The only tabulated part is the sessile-drop shape (61 volumes, 0.2-80 cm3, interpolated in log volume, and the
skull volume on 201 heights). Measured against Python on the reference cases and in `tests/test_web.py`: closed forms
agree to 3e-7 (the argon table is stored to 12 decimals), the drop-balance outputs to 8e-4 (largest, melt fraction;
temperatures 1e-5). A multilinear emulator over (current, split, volume, conductance, emissivity, time) would have
been coarser and larger than this; it remains the plan for `alloybot/design.py` if that model is too slow to port.

The 3-D library (`LIBRARY` in `scripts/build_site.py`): 3 current patterns (4 x 115 A, 50/20/30/40 A stepped every
1 s, one electrode at 460 A) x 2 button volumes (3.4, 25 cm3) x 2 contact conductances (3e3, 1e4 W/m2K), 24 cells,
20 s, 40 frames, Gaussian arc spots. About 45 min per run on one shared workstation core pair. The page shows the run
nearest to the inputs (distance in log total current, current split, log volume, half log conductance and stepping)
and says when it is far. The section is hidden while `library.json` lists no run (and the local server is not used).

Every asset URL carries the build id (`web.js?v=<commit>`, `data/*.json?v=<commit>`), and `meta.json` repeats it: a
browser holding a cached page from an older build reloads once with the new id. The Pages workflow runs the full build
and then `python scripts/build_site.py smoke`, which opens the built site in headless Chromium and fails the deploy on
any console error, any failing diagnostics check or a self-check difference above 1e-3.

### Publishing

On this repository: Settings, Pages, Source "GitHub Actions"; the workflow `.github/workflows/pages.yml` then deploys
`site/` on every push to main that touches the page, the build script, `site/` or the results notes (or by hand from
the Actions tab). A private repository needs a plan that allows Pages from private repositories.

As a separate public repository: `site/` is self-contained (relative paths, no calls to this repository):

```bash
python scripts/build_site.py light
cd site && git init -b main && git add -A && git commit -m "AlloyBot furnace model site"
git remote add origin <public repository URL> && git push -u origin main
# then Settings, Pages, "Deploy from a branch", main, / (root)
```

One model evaluation drives every panel. `web.reduced` (Python) and `Twin.reduced` (`alloybot/web.js`) call the
transient design model `design.predict` (arc heat, landed heat, the 1-D enthalpy column with melting, the two-state
contact, phase-dependent emittance, boiling-pinned hot spots, evaporation) and add theory's closed forms for the arc and
the melt flow. `web.js` contains a line-by-line port of `design.predict`: implicit Euler on the same time grid, Newton on
the tridiagonal Jacobian (analytic here, forward-mode in JAX), the same evaporation law. Against Python over random
points of the whole input space every output agrees to better than 1e-4 relative (tests/test_web.py; typically 1e-6),
and the energy balance (stored enthalpy against the integrated arc, radiation, evaporation, side and hearth power)
closes to 1e-6 of the gross flow. One evaluation takes 20-50 ms in a browser; the intervals take nine evaluations
(unknowns that do not reach the column reuse it). The cards, the scene, the cycle curves, the operating map (computed
at the current inputs), the explore plot, the strip and the exports all read the same results. The diagnostics panel
(`#diag` or the key D) shows the consistency checks: energy closure, melt fraction in [0, 1], intervals around the value,
monotonic trends in conductance and current, map against cards, exports against the display.

The operating map, the measurement ranking and four-run protocol, and the recommended settings are read from
`results/design/` at build time. Intervals default to the joint posterior of the design study (below), with a toggle
back to the prior and a choice of posterior variant in the Calibration section.

The 3-D library ships only runs that completed; with none, its section stays hidden.

The hero scene is three.js 0.160.0 (orbit controls, bloom), driven by the same browser model: arc width from the
column-radius estimate and colour from the estimated plasma temperature, the button
coloured by the reduced-model temperature, the cut-away showing liquid and skull. The page loads three.js, Plotly
2.35.2 and KaTeX 0.16.11 from cdn.jsdelivr.net; without them the numbers still work and the
plots show a notice. The local server (`python -m alloybot.web`) serves the same page and adds a "Run these inputs here"
button for tier 2.

## Maintaining the site

**Files.** `alloybot/web.html` (the page: markup, styles, the three.js scene, all panels), `alloybot/web.js` (the model in
the browser: closed forms and the port of `design.predict`), `alloybot/web.py` (the same model in Python, the local
server and the API), `scripts/build_site.py` (build, library, smoke test), `tests/test_web.py`, `site/` (build output).

**Build modes** (`python scripts/build_site.py ...`):

| command | does | needs |
|---|---|---|
| (none) | full build: argon and drop tables, design constants, reference cases, status, extras, privacy check | numpy, scipy, jax, solvax (about 2 min) |
| `light` | page, status and labels only; refuses to run if the model files changed since the tables were computed | numpy, scipy, jax |
| `smoke` | opens `site/` in Chromium: no console errors, the 8 diagnostics pass, self-check below 1e-3 | playwright (`SMOKE_CHANNEL=chrome` uses a local Chrome) |
| `library-run DIR` | the coarse 3-D runs of `LIBRARY`, one at a time, retrying runs that stop early at half the step | the pool model, hours per run |
| `library-pack DIR...` | quantises the runs that completed into `site/data/library/` | numpy |

**Data sources, read at build time.** `results/design/posterior.json` (posterior
percentiles: nominal unknowns, interval ranges, the members for "Enter my measurement" and "Plan a melt"),
`results/design/posterior_samples.json` (the joint members with their F1 x F3 weights), `results/design/model_error.json`
(the model's own error on the cards: the figure without the 4 mm button first, the full set second; for the Al film the
full-set rms is the smaller one, as in the file), `results/design/{measurements,optimise,
predictions}.md` (ranking and recommendations, parsed by `design_extras`; adjust the regular expressions there if the
wording changes), `results/design/arc_maps/*.npz` and `totals.json`, `results/arc/perlmutter/<case>.json`
(`statistics.monitors.volts_<k>`), `results/pool/foot_ring.md`, `furnace_two_gauss_{2.6,25}drop_n32.json`,
`remelt_*_n32.json` (gallery, `results_extras`; the cases are `ARC_CASES`),
`docs/media/alloybot_twin_{720p.mp4,poster.png}` (Overview film, copied to `site/media`, not committed there).

**When `alloybot/design.py` changes.** The browser port must follow line by line: `column` (residual, losses, contact
and spot lagging, time grid), `summarize` (every output key) and `predict` (arc fit, capture, Lorentz) in
`alloybot/web.js`; new constants go into `design_constants()` in `build_site.py`; new unknowns into `UNKNOWN` in
`web.py` (they appear in the panel, the intervals and the posterior members automatically); new outputs into `OUTPUTS`
and, if they reach the card logic, `reduced` in both languages. Then run the full build and
`pytest tests/test_web.py`: `test_browser_design_equals_python` compares the port with Python at random points of the
whole prior (states where Python's Newton does not converge, the button boiling away, are skipped), and
`test_browser_instant_equals_python` the full interval computation. Keep `smoke` passing.

**The 3-D library.** Copy the code to the workstation, run `library-run lib` there (one run at a time, shared machine),
rsync `lib/*/result.{json,npz}` back and run `library-pack`; only runs that completed are shipped and the page says how
many of the planned ones exist.

**Arc fields.** The public page shows the time-mean anode maps of `ARC_CASES` (Arcs tab, section "3-D arc simulations", and one
tour slide). Adding a case: put its map in `results/design/arc_maps/` and its summary in `results/arc/perlmutter/`, add
it to `ARC_CASES`. The scene still draws schematic cones, not arc isosurfaces.

**Deploy.** Push to main: `.github/workflows/pages.yml` runs the full build, the smoke test and the Pages upload; a
failing smoke test stops the deploy. Asset URLs carry the build id, so visitors never mix an old page with new data.

**Caching.** GitHub Pages serves `index.html` with a ten-minute cache, so a returning visitor can see the previous page
for up to ten minutes after a deploy. Scripts and data are versioned with the build id, and a page that finds newer
data than itself reloads once, so old and new never mix.

**Posterior members and variants.** `posterior_samples()` ships the design study's joint members
(`results/design/posterior_samples.json`, 1197 members with F1 x F3 weights, effective sample size about 900) as columns
of h, h_liquid, qa, eta, film, spot, chi and nu. The page draws 96 of them by systematic resampling on the weights and
runs them at the panel inputs (geometry, pressure and emissivity stay at the panel): the card value is the weighted median of
those runs (the statistic of `results/design/predictions.md`, the README and the manuscript) and the range their 16-84 %,
so the correlations between inputs are kept. The nominal evaluation stays in `R.outputs[k].nominal` (the operating map and
the diagnostics compare with it). With the prior toggle the card shows the nominal value and the 16-84 % marginals moved one
at a time (`postRanges`, `web.ranges`). Every percentile on the page is 16-84 %, said once under "Model and accuracy". "Enter my measurement" runs all members at the panel
configuration, multiplies their weights by the measurement likelihood (the model error with the 4 mm button added to the
stated uncertainty) and shows the new effective sample size; later intervals and "Plan a melt" draw from those weights.
The Calibration section lists `posterior.json` `facts` with their status and lets the user pick a `variants` entry; only
the default (F1 + F3, as used) has joint members, the others use their 16-84 % marginals one at a time and set the
nominal Nu, qa and film to their medians (stated on the page).

**Card display.** `DISP` in `web.html`: a skull below 0.01 mm shows as "< 0.01"; a melt fraction at or above
`design.FULL` (0.965, at most the bottom cell of 32 solid) shows as "≥ 96.5" with the threshold in the card note (the 3-D runs
stop near 0.95); ranges show the plain numbers. Exports keep the full values.

**Large buttons.** The current per electrode for a full melt of 25 cm3 (`design.current_for_full_melt`, `design_study.py
sizes`) falls with arc time up to 20-30 s and is then constant, because the reduced model reaches its steady melt fraction
within tens of seconds; the 3-D run of 25 cm3 is at 0.33 after 120 s with Gaussian spots of 4.0 kW and at 0.86 with the anode maps of the arc model, so it depends on the heat input (the reduced model: 0.62). The page
states this beside the 25 cm3 figure.

**Gas thrust.** `theory.split_thrust_ratio`: separate channels give cos(tilt) sum I_k^2 / I^2 of one arc carrying the
total current, (1/N) cos(tilt) for equal currents (0.20 for 4 at 35 deg); one arc's thrust is `jet_thrust` from a
uniform spot at j_max to the radiation-limited column. `theory.merged_ring_thrust` returns nan outside R_r < a_m and is
not used by the page (the cathode spots sit on the 6 mm tip circle, outside a 3.7 mm merged column).

**Robustness.** Without WebGL (checked before three.js is used, or when the renderer cannot be created, or when the
scene has not started after 8 s) the hero shows a static SVG side view drawn from the same model state. Reduced motion
turns off camera tweens, headline easing and orbit damping. Wide tables sit in scrolling wrappers. When a change of 1e-9
in the solid contact conductance changes the melt fraction (a switching point of the two-state contact, present in
`design.py` too), a note appears under the inputs; the port is not smoothed, so it stays equal to Python.

**Presentation mode.** "Present" in the bar or the key P: full screen, the furnace on the left and the slide on the right
(nothing covers the scene); arrow keys or space step through the seven slides of `TOUR` in `web.html` (the furnace, set a
melt, does it melt, what the arcs do, what stirs the melt, what to measure, model and accuracy with a QR code); each slide
sets inputs, camera, four result tiles and an optional plot. Esc leaves and restores the inputs.

**Checking a deploy by hand.** A headless Chromium script that opens the page with `#diag` at 390, 800, 1280 and 1920 px in
both colour schemes (Playwright with `channel="chrome"` uses the installed Chrome when Playwright's own browser is
missing), reads the diagnostics and the self-check, records console errors and takes screenshots is enough;
the Python side must run in an environment with a working jaxlib (not a system Python): a project venv with
jax 0.12.1 for `build_site.py` and the tests; the smoke step needs `playwright` in the same environment.

**Known gaps.** "Plan a melt" uses the panel's currents and geometry and only Ti-6Al-4V; the stepping period and rod
diameter do not enter the reduced models; Al and Ti losses are shown greyed; melts to homogeneity is a compartment estimate
capped at 20 (`design.FLIP_CAP`, which the port reads from `dsn.FLIP_CAP`), with the 3-D flip results for 3.4 and
10 cm3 quoted beside it; the non-default posterior variants have no joint members. The coarse 3-D melt library has no
completed run on the current model, so its section is hidden.
