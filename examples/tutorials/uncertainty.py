"""Uncertainty of the melted fraction from uncertain inputs, two ways.

First order: the variance is the sum of (derivative x standard deviation)^2 over the inputs, from one reverse pass.
Sampling: the same run for 32 draws of the inputs, batched with jax.vmap. The two agree as far as the response
is straight over the spread of the inputs; the samples are the check on the first-order estimate."""
import jax
import jax.numpy as jnp

from button import NOMINAL, melted

SIGMA = {"current": 0.02, "arc_efficiency": 0.10, "h_contact": 0.30, "dgamma_dT": 0.20}  # relative standard deviations

value, grad = jax.jit(jax.value_and_grad(melted))(NOMINAL)
share = {k: (float(grad[k]) * SIGMA[k]) ** 2 for k in SIGMA}
print(f"melted fraction {float(value):.4f} +- {sum(share.values()) ** 0.5:.4f} (first order)")
for k, v in share.items():
    print(f"  {k:<15s} {100 * v / sum(share.values()):5.1f} % of the variance")

keys = jax.random.split(jax.random.PRNGKey(0), len(SIGMA))
unit = lambda z: (z - z.mean()) / z.std()  # 32 draws with exactly zero mean and unit spread
draws = {k: 1.0 + SIGMA[k] * unit(jax.random.normal(key, (32,))) for k, key in zip(SIGMA, keys)}
samples = jax.jit(jax.vmap(melted))(draws)
print(f"melted fraction {float(jnp.mean(samples)):.4f} +- {float(jnp.std(samples)):.4f} (32 samples)")
