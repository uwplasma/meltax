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

`sensitivities.py` and `inverse_design.py` take one to two minutes on four threads of a recent laptop CPU.
`uncertainty.py` makes 33 runs and takes longer: 19 minutes on four threads of a shared server.
For a quick look set `DRAWS = 8` at the top of the script: 2 minutes on the laptop, but the spread is then only rough (0.024 instead
of 0.029).

**The numbers on this page show methods, not predictions.** With 12 cells and a fixed step the melted fraction is 15 % lower at 115 A
and 32 % lower at 207 A than with 32 cells and steps chosen by the solver. The comparison changes the grid and the step together, and
32 cells are the finest run, not a converged one: at 207 A the fraction still rises by 8 % from 24 to 32 cells. We have not
established convergence of the local derivatives. Compare them with the change over a finite range of the input before using them.

For a finer grid, change `n`, `DT` and `STEPS` in `button.py`. The step has to shrink with the cells. The scripts print the sampled
maximum of the step over the one the solver recommends, which should stay below 1:

| cells | steps for 0.5 s | melted fraction at 207 A | one run | one gradient |
|---|---|---|---|---|
| 12 | 2000 | 0.400 | 9 s | 21 s, measured at 115 A |
| 20 | 3000 | 0.505 | 34 s | 1.5 min, estimated |
| 24 | 4000 | 0.532 | 64 s | 3 min, estimated |

The times are for four CPU threads without compilation. With 12 cells and 2000 steps the ratio reaches 1.16 at 203 A. Do not stop at
16 cells: there the fraction hardly changes around 115 A (0.284 at 113 A, 0.285 at 117 A), so Newton's first step in
`inverse_design.py` would go far beyond the range of currents tried here. With 32 cells and steps chosen by the solver the fraction
at 207 A is 0.590.

## Sensitivities

`sensitivities.py` differentiates the run with respect to all four inputs in one reverse pass:

```python
(value, ratio), grad = jax.jit(jax.value_and_grad(melted, has_aux=True))(NOMINAL)
```

```text
melted fraction 0.2716, largest step / recommended step 0.59
  a 1 % rise in arc_efficiency  changes it by +0.00343
  a 1 % rise in current         changes it by +0.00344
  a 1 % rise in dgamma_dT       changes it by -0.00004
  a 1 % rise in h_contact       changes it by -0.00000
current: reverse mode 0.34357, finite difference 0.34353
```

After half a second the effect of the hearth contact is negligible here, and the effect of the Marangoni coefficient is too small to resolve: its
sign changes with the time step. The melted fraction follows the arc power. The last line checks one derivative against a central
finite difference, which costs two runs per input where reverse mode costs about one more run for all of them. The two agree because
both differentiate the same run. That says nothing about the grid or the step: with half the step the derivative in the current is
0.25 instead of 0.34, while the melted fraction moves by less than 1 %.

## Inverse design

`inverse_design.py` asks which current melts 35 % of the button in the same half second. With the derivative from
reverse mode this is Newton's method on one number:

```python
step = jax.jit(jax.value_and_grad(lambda a: melted(NOMINAL | {"current": a}), has_aux=True))
a -= (value - TARGET) / slope
```

```text
iteration 0: current  115.0 A per electrode, melted fraction 0.2716, step ratio 0.59
iteration 1: current  141.2 A per electrode, melted fraction 0.3384, step ratio 0.73
iteration 2: current  146.7 A per electrode, melted fraction 0.3501, step ratio 0.75
```

147 A is the answer on this grid. With 32 cells 35 % melts at about 126 A (linear interpolation between runs at 115 and 161 A). The value of
the last run checks the result: with half the step the same current melts 0.3510. The slope is less certain. From 143 to 150 A the
fraction rises by 0.25 per unit of the current multiplier, and by 0.27 with half the step, while the derivative at 150 A changes
from 0.27 to 0.11. Newton's method needs only a usable slope. With 12 cells and 2000 steps the fraction almost stops rising near 0.40
and the derivative there is 0, so Newton's method cannot go on to a higher target; with 4000 steps it is 0.09 at 203 A. With 32 cells
the fraction rose from 0.52 at 184 A to 0.59 at 207 A, the highest current tried.

With several design variables the same
gradient feeds an optimiser; `examples/alloybot/design_study.py` does this for the furnace with a reduced model.

## Uncertainty

`uncertainty.py` propagates uncertain inputs to the melted fraction in two ways. To first order the variance is the
sum over the inputs of (derivative × standard deviation)², which needs only the gradient already computed. The check
is a batch of 32 runs with sampled inputs (normal draws, rescaled to exactly zero mean and the stated spread),
written with `jax.vmap`:

```python
samples, ratios = jax.jit(jax.vmap(melted))(draws)
```

```text
melted fraction 0.2716 +- 0.0350 (first order)
  current           3.9 % of the variance
  arc_efficiency   96.1 % of the variance
  h_contact         0.0 % of the variance
  dgamma_dT         0.0 % of the variance
melted fraction 0.2728 +- 0.0285 (32 samples)
largest step / recommended step 0.85, above 1 or invalid in 0 of 33 runs
```

We have not established convergence of the slope behind the first-order estimate, so these numbers show the method, not a prediction.

The first-order estimate also says where the uncertainty comes from: nearly all of it is the arc efficiency. Its
spread is a fifth larger than the sampled one. The derivative is a local slope, 0.34 per unit of efficiency here,
while across one standard deviation on either side (±10 %) the melted fraction rises by 0.29 per unit (`melted` at
efficiencies of 0.9 and 1.1 gives 0.2448 and 0.3027): a first-order estimate is
only as good as the response is straight over the spread of the inputs, and the samples are the check.
