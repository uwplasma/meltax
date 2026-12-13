"""Sphinx configuration for the meltax documentation. Writes inputs.md, the TOML input reference, from the code."""
import dataclasses
import inspect
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import meltax  # noqa: E402
from meltax import arc as A, cli, metal as M, pool as P  # noqa: E402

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


def _signature(f, skip=()):
    return [(k, p.default, "") for k, p in inspect.signature(f).parameters.items()
            if k not in skip and k not in ("self", "kw", "over") and p.default is not inspect.Parameter.empty]


def _inputs():
    """The TOML input reference, from the fields of meltax.arc.Arc (with their source comments), the signatures that
    meltax.config passes each table to, and the property table meltax.metal.P."""
    src = inspect.getsource(A.Arc)
    note = {m[1]: m[2] for m in re.finditer(r"^\s+(\w+): \w+ = .*?#\s*(.*)$", src, re.M)}
    arc = [(f.name, f.default, note.get(f.name, "")) for f in dataclasses.fields(A.Arc)]
    pool = _signature(P.Pool.__init__, ("R", "H", "el", "currents", "tau"))
    props = [(k, v[0], f"range {v[1]:g} to {v[2]:g}; {v[3]}") for k, v in M.P.items()]
    out = ["# Input reference\n\nGenerated from the code when the documentation is built. A case file sets `model = \"arc\"` "
           "or `model = \"pool\"` and the tables below; any key can be overridden on the command line as "
           "`table.key=value`. Keys not listed are rejected. TOML has no null: the string `\"none\"` stands for None. "
           "File names in a case are relative to the case file.\n\n",
           "## Arc cases\n\n### `[arc]`\n\nFields of `meltax.arc.Arc`.\n\n", _table(arc),
           "### `[ring]`\n\nArguments of `meltax.arc.ring`; set `tips` and `axes`.\n\n", _table(_signature(A.ring)),
           "### `[grid]`\n\nArguments of `meltax.arc.arc_grid`; set `edges`. `fine`, `half`, `core` and `top` are required.\n\n",
           _table(_signature(A.arc_grid, ("tip",))),
           "### `[run]`\n\nArguments of `meltax.cli.run_arc`.\n\n", _table(_signature(cli.run_arc, ("cfg", "out"))),
           "## Pool cases\n\n### `[button]`\n\n`radius` and `height` of the cylinder (m), or the `volume` (m³) of a "
           "150° sessile drop.\n\n### `[electrodes]`\n\n`currents` (A, one per electrode, required), `period` (s, steps the "
           "pattern round the electrodes) and `scale`, plus the arguments of `meltax.pool.electrodes`.\n\n",
           _table(_signature(P.electrodes, ("H",))),
           "### `[pool]`\n\nArguments of `meltax.pool.Pool`, and any material property below.\n\n", _table(pool),
           "#### Material properties (Ti-6Al-4V defaults, `meltax.metal.P`)\n\n", _table(props),
           "### `[run]`\n\nArguments of `meltax.cli.run_pool`.\n\n", _table(_signature(cli.run_pool, ("pool", "out")))]
    return "".join(out)


_doc = Path(__file__).parent / "inputs.md"
if not _doc.exists() or _doc.read_text() != _inputs():
    _doc.write_text(_inputs())
