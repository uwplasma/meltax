"""Inverse design: the arc current that melts a chosen fraction of the button.

Newton's method on the current multiplier, with the derivative from reverse mode. Each iteration is one run and one
reverse pass; a search without derivatives would need a bracket and several runs per digit."""
import jax

from button import NOMINAL, melted

TARGET = 0.35
step = jax.jit(jax.value_and_grad(lambda a: melted(NOMINAL | {"current": a}), has_aux=True))
a = 1.0
for it in range(5):
    (value, ratio), slope = jax.tree.map(float, step(a))
    print(f"iteration {it}: current {115 * a:6.1f} A per electrode, melted fraction {value:.4f}, step ratio {ratio:.2f}" + ("" if ratio <= 1 else ": take more steps"))
    if abs(value - TARGET) < 1e-3:
        break
    a -= (value - TARGET) / slope
