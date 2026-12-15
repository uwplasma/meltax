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
melted fraction 0.2716
  a 1 % rise in arc_efficiency  changes it by +0.00343
  a 1 % rise in current         changes it by +0.00344
  a 1 % rise in dgamma_dT       changes it by -0.00004
  a 1 % rise in h_contact       changes it by -0.00000
dgamma_dT: reverse mode -0.003633, finite difference -0.003629
```

After half a second the hearth contact has no effect yet and the Marangoni coefficient a small one: the melted
fraction follows the arc power. The current counts slightly more than the efficiency because it also sets the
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
is a batch of 32 runs with sampled inputs (normal draws, rescaled to exactly zero mean and the stated spread),
written with `jax.vmap`:

```python
samples = jax.jit(jax.vmap(melted))(draws)
```

```text
melted fraction 0.2716 +- 0.0350 (first order)
  current           3.9 % of the variance
  arc_efficiency   96.1 % of the variance
  h_contact         0.0 % of the variance
  dgamma_dT         0.0 % of the variance
melted fraction 0.2728 +- 0.0285 (32 samples)
```

The first-order estimate also says where the uncertainty comes from: nearly all of it is the arc efficiency. Its
spread is a fifth larger than the sampled one. The derivative is a local slope, 0.34 per unit of efficiency here,
while across the ±10 % that the samples cover the melted fraction rises by 0.29 per unit (`melted` at
efficiencies of 0.9 and 1.1 gives 0.2448 and 0.3027): a first-order estimate is
only as good as the response is straight over the spread of the inputs, and the samples are the check.
