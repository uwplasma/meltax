# Tutorials

Three short scripts in `examples/tutorials/` show what a differentiable solver adds to a simulation. They share one
case, defined in `button.py`: a titanium-alloy button of 5 mm radius and height on a cooled hearth, heated from 300 K
for half a second by four 115 A arcs. On its 12-cell grid 27 % of the button melts. The function `melted(par)` returns
that fraction for multipliers `par` of the arc current, the arc efficiency, the hearth contact conductance and the
temperature coefficient of surface tension.

```bash
cd examples/tutorials
python sensitivities.py
python inverse_design.py
python uncertainty.py
```

Each takes a few minutes on a laptop CPU, most of it compilation. The grid is too coarse for the numbers to mean
much for a real furnace ([resolution](examples.md)); the scripts are about the method.

## Sensitivities

`sensitivities.py` differentiates the run with respect to all four inputs in one reverse pass:

```python
value, grad = jax.jit(jax.value_and_grad(melted))(NOMINAL)
```

```text
SENSITIVITIES_OUTPUT
```

Half a second is too short for the hearth to matter, and the Marangoni flow moves little heat at this stage: the
melted fraction follows the arc power. The current counts slightly more than the efficiency because it also sets the
Lorentz force. The last line checks one derivative against a central finite difference, which costs two runs per
input where reverse mode costs about one more run for all of them.

## Inverse design

`inverse_design.py` asks which current melts 40 % of the button in the same half second. With the derivative from
reverse mode this is Newton's method on one number:

```python
step = jax.jit(jax.value_and_grad(lambda a: melted(NOMINAL | {"current": a})))
a -= (value - TARGET) / slope
```

```text
iteration 0: current  115.0 A per electrode, melted fraction 0.2716
iteration 1: current  158.0 A per electrode, melted fraction 0.3706
iteration 2: current  194.4 A per electrode, melted fraction 0.3986
iteration 3: current  202.8 A per electrode, melted fraction 0.4000
```

The response flattens as the current rises, so the first step undershoots. With several design variables the same
gradient feeds an optimiser; `examples/alloybot/design_study.py` does this for the furnace with a reduced model.

## Uncertainty

`uncertainty.py` propagates uncertain inputs to the melted fraction in two ways. To first order the variance is the
sum over the inputs of (derivative × standard deviation)², which needs only the gradient already computed. The check
is a batch of 32 runs with sampled inputs, written with `jax.vmap`:

```python
samples = jax.jit(jax.vmap(melted))(draws)
```

```text
UNCERTAINTY_OUTPUT
```

The first-order estimate also says where the uncertainty comes from: nearly all of it is the arc efficiency.
