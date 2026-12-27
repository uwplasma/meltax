"""Sphinx configuration for the meltax documentation. Writes inputs.md, the TOML input reference, from the code."""
import dataclasses
import inspect
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import meltax  # noqa: E402
from meltax import arc as A, cli, config, coupled, metal as M, pool as P  # noqa: E402

project = "meltax"
copyright = "2026, UW Plasma group"
author = "UW Plasma group"
release = meltax.__version__
extensions = ["sphinx.ext.autodoc", "sphinx.ext.mathjax", "myst_parser"]
myst_enable_extensions = ["dollarmath", "amsmath"]
html_theme = "furo"
html_title = "meltax"
html_static_path = ["_static"]
exclude_patterns = ["_build", "README.md"]
autodoc_member_order = "bysource"


def _cell(v):
    if isinstance(v, float):
        return f"`{v:g}`"
    return f"`{v!r}`".replace("|", "\\|") if len(repr(v)) < 40 else "(see source)"


def _table(rows):
    return "| key | default | meaning |\n|---|---|---|\n" + "".join(f"| `{k}` | {_cell(v)} | {m.replace('|', '/')} |\n" for k, v, m in rows) + "\n"


NOTE = {  # meanings of function arguments, by table; the defaults come from the signatures
    "arc": {"cfl": "Courant number of the pseudo-time step"},
    "ring": {"n": "number of cathodes", "radius": "m, radius of the circle of tips", "gap": "m, tip height above the anode",
             "tilt": "degrees, outward tilt of each rod", "phase": "degrees, azimuth of the first tip"},
    "grid": {"fine": "m, cell size near the axis and the tip plane", "half": "m, half-width of the domain", "core": "m, radius of the fine region",
             "top": "m, domain height above the tips", "coarse": "m, outer cell size (default 2.5 fine)", "below": "m, fine region below the tip plane",
             "above": "m, fine region above the tip plane", "anode_cell": "m, first cell above the anode, at most coarse (default from the grading)",
             "cathode_cell": "m, first cells below and above the tip plane, at most fine (default fine)"},
    "run_arc": {"steps": "cap on field updates", "min_time": "s of pseudo-time before the stop test", "restart": "continue from out/restart.npz",
                "restart_every": "s of wall time between restart files", "start": "fields.npz of an earlier run to start from"},
    "electrodes": {"n": "number of electrodes", "r_tip": "m, radius of the ring of tips", "tilt": "degrees", "gap": "m, tip above the surface",
                   "rod": "m, rod length carried for B", "phase": "degrees, azimuth of the first electrode",
                   "centred": "one electrode on the axis is vertical unless false", "foot": "m, radius of the ring of arc feet instead of r_tip"},
    "pool": {"n": "cells across", "flow": "false: conduction and melting only", "D": "m^2/s, diffusivity of c", "margin": "box half-width / R",
             "frozen": "hold the temperature field", "sweeps": "projection sweeps that close the faces of the solid", "top": "dx / thickness of the top cell",
             "forces": "subset of lorentz, marangoni, buoyancy, shear", "maps": "maps.npz of an arc run in place of the Gaussian spots",
             "film": "m, argon film for evaporation; none: off, 0: vacuum bound", "ny": "cells in y (quasi-2-D cavities)",
             "slip_y": "free-slip walls in y, or a list of axes", "walls": "[K, K]: walls x = -L, +L held at these temperatures", "maps_period": "s, stepped rotation of the maps",
             "alloy": "[A, B]: c is the mass fraction of B", "les": "WALE subgrid model", "free_surface": "true, or peak arc pressure in Pa: deforming top"},
    "run_pool": {"t_end": "s", "t_mix": "s of tracer mixing after t_end", "T0": "K, initial temperature", "chunk": "steps per compiled block",
                 "dt_scale": "multiplies the stable time step"},
    "coupled": {"t_end": "s of pool time", "exchange_every": "s of pool time between exchanges", "arc_updates": "arc field updates per exchange",
                "samples": "blocks whose anode maps are averaged", "relax": "under-relaxation of the anode temperature", "T0": "K, initial pool temperature",
                "t_outside": "K, anode outside the metal (default arc t_anode)"},
}


def _signature(f, skip=(), table=""):
    return [(k, p.default, NOTE.get(table, {}).get(k, "")) for k, p in inspect.signature(f).parameters.items()
            if k not in skip and k not in ("self", "kw", "over") and p.default is not inspect.Parameter.empty]


def _inputs():
    """The TOML input reference, from the fields of meltax.arc.Arc (with their source comments), the signatures that
    meltax.config passes each table to, and the property table meltax.metal.P."""
    src = inspect.getsource(A.Arc)
    note = {m[1]: m[2] for m in re.finditer(r"^\s+(\w+): \w+ = .*?#\s*(.*)$", src, re.M)}
    arc = [(f.name, f.default, note.get(f.name, NOTE["arc"].get(f.name, ""))) for f in dataclasses.fields(A.Arc)]
    pool = _signature(P.Pool.__init__, ("R", "H", "el", "currents", "tau"), "pool")
    extra = {"gravity": (M.G, "m/s^2, buoyancy and the free surface"), "sulphur": (None, "mass fraction of S: d gamma/dT of Sahoo et al. (1988) in place of dgamma_dT"),
             "vapour": (None, "table of evaporating species {name = [A, B, M kg/mol, activity]}, log10 p/atm = A + B/T; default Al and Ti"),
             "h_liquid": (None, "W/m^2/K, hearth contact conductance where the bottom cell is molten; the solid layer at the base is then set by the grid; default h_contact"), "x_Al": (M.V["x_Al"], "mole fraction of Al in the melt")}
    pool += [(k, *extra.get(k, (None, ""))) for k in sorted(config.POOL_KEYS - set(M.P) - {k for k, *_ in pool})]
    props = [(k, v[0], f"range {v[1]:g} to {v[2]:g}; {v[3]}") for k, v in M.P.items()]
    out = ["# Input reference\n\nGenerated from the code when the documentation is built. A case file sets `model = \"arc\"` "
           "or `model = \"pool\"` and the tables below; any key can be overridden on the command line as "
           "`table.key=value`. Keys not listed are rejected. TOML has no null: the string `\"none\"` stands for None. "
           "File names in a case are relative to the case file.\n\n",
           "## Arc cases\n\n### `[arc]`\n\nFields of `meltax.arc.Arc`.\n\n", _table(arc),
           "### `[ring]`\n\nArguments of `meltax.arc.ring`; set `tips` and `axes`.\n\n", _table(_signature(A.ring, table="ring")),
           "### `[grid]`\n\nArguments of `meltax.arc.arc_grid`; set `edges`. `fine`, `half`, `core` and `top` are required.\n\n",
           _table(_signature(A.arc_grid, ("tip",), "grid")),
           "### `[run]`\n\nArguments of `meltax.cli.run_arc`.\n\n", _table(_signature(cli.run_arc, ("cfg", "out", "frames", "case"), "run_arc")),
           "## Pool cases\n\n### `[button]`\n\n`radius` and `height` of the cylinder (m), or the `volume` (m³) of a "
           "150° sessile drop.\n\n### `[electrodes]`\n\n`currents` (A, one per electrode, required), `period` (s, steps the "
           "pattern round the electrodes) and `scale`, plus the arguments of `meltax.pool.electrodes`.\n\n",
           _table(_signature(P.electrodes, ("H",), "electrodes")),
           "### `[pool]`\n\nArguments of `meltax.pool.Pool`, and any material property below.\n\n", _table(pool),
           "#### Material properties (Ti-6Al-4V defaults, `meltax.metal.P`)\n\n", _table(props),
           "### `[run]`\n\nArguments of `meltax.cli.run_pool`.\n\n", _table(_signature(cli.run_pool, ("pool", "out", "frames", "case"), "run_pool")),
           "## Coupled cases\n\nThe arc tables (`[arc]`, `[ring]`, `[grid]`) and the pool tables (`[button]`, `[electrodes]`, "
           "`[pool]`) as above, in one file; the `[electrodes]` currents default to the arc's.\n\n### `[run]`\n\nArguments of "
           "`meltax.coupled.run`; `t_end` and `exchange_every` (s) are required.\n\n",
           _table(_signature(coupled.run, ("arc_cfg", "pool", "log", "arc_state", "pool_state", "watch"), "coupled")),
           "`arc_state` and `pool_state` are for calls from Python.\n\n"]
    return "".join(out)


_doc = Path(__file__).parent / "inputs.md"
if not _doc.exists() or _doc.read_text() != _inputs():
    _doc.write_text(_inputs())
