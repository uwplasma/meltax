"""Derivatives of a melting run with respect to its inputs, from one reverse pass.

Reverse mode returns the derivative of the melted fraction with respect to all four inputs at about the cost of one
more run. A central finite difference, which needs two runs per input, checks one of them."""
import jax

from button import NOMINAL, melted

value, grad = jax.jit(jax.value_and_grad(melted))(NOMINAL)
print(f"melted fraction {float(value):.4f}")
for k, g in grad.items():
    print(f"  a 1 % rise in {k:<15s} changes it by {0.01 * float(g):+.5f}")

e, run = 1e-3, jax.jit(melted)
fd = (run(NOMINAL | {"dgamma_dT": 1 + e}) - run(NOMINAL | {"dgamma_dT": 1 - e})) / (2 * e)
print(f"dgamma_dT: reverse mode {float(grad['dgamma_dT']):.6f}, finite difference {float(fd):.6f}")
