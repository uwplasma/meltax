"""Derivatives of a melting run with respect to its inputs, from one reverse pass.

Reverse mode returns the derivative of the melted fraction with respect to all four inputs at about the cost of one
more run. A central finite difference, which needs two runs per input, checks the one in the current. It checks the
derivative of this run, not its convergence with the grid or the step."""
import jax

from button import NOMINAL, melted

(value, ratio), grad = jax.jit(jax.value_and_grad(melted, has_aux=True))(NOMINAL)
print(f"melted fraction {float(value):.4f}, largest step / recommended step {float(ratio):.2f}" + ("" if ratio <= 1 else ": take more steps"))
for k, g in grad.items():
    print(f"  a 1 % rise in {k:<15s} changes it by {0.01 * float(g):+.5f}")

e, run = 1e-4, jax.jit(lambda par: melted(par)[0])
fd = (run(NOMINAL | {"current": 1 + e}) - run(NOMINAL | {"current": 1 - e})) / (2 * e)
print(f"current: reverse mode {float(grad['current']):.5f}, finite difference {float(fd):.5f}")
