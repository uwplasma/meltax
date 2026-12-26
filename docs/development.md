# Development

## Tests

```bash
pip install -e ".[dev]"
pytest -m "not slow"          # a few minutes on a CPU
pytest -m slow                # arcs and pools run to a steady state; run weekly in CI
ruff check src tests examples
```

Tests check physics and mathematics against analytic solutions and published results, sized to run in seconds. A
test that takes longer than about 20 s on a CPU is marked `slow`. Coverage is measured with
`pytest --cov`; the project target is 95 % and new code should be covered by at least 90 % (`codecov.yml`).

## Adding a case

1. Write a TOML file in `examples/` with a comment at the top that names the source (authors, journal, year,
   table or figure) and what to compare.
2. Check it runs: `meltax examples/new_case.toml`. Inputs are checked against the [input reference](inputs.md).
3. Add a reduced version to `tests/` that compares with the published value, and list the case in
   `examples/README.md` and on the [validation](validation.md) page with the numbers, including any disagreement.

## Adding an input

A new field of `meltax.arc.Arc`, a new argument of `meltax.pool.Pool` or a new property in `meltax.metal.P` becomes a
TOML key with no further code, and the input reference picks it up when the documentation is built. Give the units
and the source in the trailing comment of the field.

## Documentation and media

```bash
pip install -e ".[docs]"
sphinx-build -b html docs docs/_build
```

The figures and movies of a run are drawn by `meltax.plots` into its result folder. To put one in the documentation,
copy the movie, or convert the figure with `cwebp -q 82 results/<case>/section.png -o docs/_static/<name>.webp`.
`python docs/make_media.py` draws the validation chart. Keep each figure under about 120 kB and each movie under
about 400 kB.
