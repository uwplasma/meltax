"""Inverse design: the arc current that melts a chosen fraction of the button.

Newton's method on the current multiplier, with the derivative from reverse mode. Each iteration is one run and one
reverse pass; a search without derivatives would need a bracket and several runs per digit."""
import jax

from button import NOMINAL, melted

TARGET = 0.40
step = jax.jit(jax.value_and_grad(lambda a: melted(NOMINAL | {"current": a})))
a = 1.0
for it in range(5):
    value, slope = (float(v) for v in step(a))
    print(f"iteration {it}: current {115 * a:6.1f} A per electrode, melted fraction {value:.4f}")
    if abs(value - TARGET) < 1e-3:
        break
    a -= (value - TARGET) / slope
