# Getting started

```bash
pip install -e .
meltax run examples/free_arc.toml
meltax run examples/free_arc.toml "arc.currents=[300.0]" "grid.fine=1.4e-4" --out hsu300
```

A case file names its `model` (`"arc"` or `"pool"`) and the tables that build it; unknown keys and wrong types are
rejected with the name of the key. Overrides on the command line take TOML values (`[1.0, 2.0]`, `true`, `"none"` for
None). Results go to `results/<case>[_<overrides>]/`: `summary.json` with the scalars and the history of the run and
`fields.npz` with the fields; arc runs add `maps.npz` (anode maps and planes) and `restart.npz`
(`run.restart=true` continues from it).

```{eval-rst}
.. automodule:: meltax.config
   :members: load, read, Case, ConfigError

.. automodule:: meltax.cli
   :members: run_arc, run_pool
```
