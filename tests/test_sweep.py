"""sweep(): independent cases side by side, one at a time on each device. The test on two CPU devices runs in its own
process (this file as a script), because the number of devices is fixed when JAX starts."""
import os
import subprocess
import sys
import threading
import time
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from meltax.arc import Arc, advance, fields, initial, linearise, setup, sweep, uniform, with_par

CFG = Arc(edges=uniform((12, 12, 12), (0.016, 0.016, 0.014)), rtol=1e-10)


def arc_volts(amps):
    """The current as par, and the arc voltage after three field updates as a function of par, around `amps`."""
    cfg = replace(CFG, currents=(amps,))
    geo, lin = linearise(cfg, dict(currents=(amps,)))

    def volts(par):
        c, g = with_par(cfg, geo, lin, par)
        s, _ = advance(c, g, initial(g), 3)
        return fields(c, g, s.T, s.phi)["volts"]
    return lin[0], volts


def volts_and_slope(amps):
    par, volts = arc_volts(amps)
    v, d = jax.jit(jax.value_and_grad(volts))(par)
    return v, d["currents"][0]


def test_one_case_per_device_slot_in_order():
    busy, peak, lock = [0], [0], threading.Lock()

    def run(k):
        with lock:
            busy[0] += 1
            peak[0] = max(peak[0], busy[0])
        time.sleep(0.05)
        with lock:
            busy[0] -= 1
        return k

    # one device listed twice: two slots that share it
    assert sweep(run, range(6), devices=jax.local_devices()[:1] * 2) == list(range(6))
    assert peak[0] == 2
    assert sweep(run, []) == []
    with pytest.raises(ValueError, match="at least one device"):
        sweep(run, range(2), devices=[])


def test_the_first_error_is_raised_and_the_devices_are_freed():
    def run(k):
        if k:
            raise ValueError(f"case {k}")
        return k

    with pytest.raises(ValueError, match="case 1"):
        sweep(run, range(3))
    assert sweep(abs, [-1, -2]) == [1, 2]


def test_advance_takes_keyword_arguments():
    geo = setup(CFG)
    s0 = initial(geo)
    ref, _ = advance(CFG, geo, s0, 2)
    for s, _ in (advance(cfg=CFG, geo=geo, s=s0, n=2), advance(CFG, geo, n=2, s=s0)):
        np.testing.assert_array_equal(s.T, ref.T)
    advance.lower(cfg=CFG, geo=geo, s=s0, n=2).compile()


def in_two_devices(part):
    env = os.environ | {"JAX_PLATFORMS": "cpu", "XLA_FLAGS": os.environ.get("XLA_FLAGS", "") + " --xla_force_host_platform_device_count=2",
                        "PYTHONPATH": os.pathsep.join(sys.path)}
    out = subprocess.run([sys.executable, __file__, part], env=env, capture_output=True, text=True, timeout=900)
    assert out.returncode == 0, out.stderr[-4000:]


def test_two_devices():
    in_two_devices("placement")


@pytest.mark.slow
def test_gradient_of_the_arc_through_a_sweep_on_two_devices():
    in_two_devices("gradient")


def side_by_side(value_and_slope, cases):
    """sweep() of two cases on two devices: at once, each where it was put, and equal to running them one by one."""
    devices = jax.local_devices()
    assert len(devices) == 2
    meet = threading.Barrier(2, timeout=600)  # passed only while two cases run at once

    def run(case):
        meet.wait()
        return jax.config.jax_default_device, value_and_slope(case)

    out = sweep(run, cases)
    assert {device for device, _ in out} == set(devices)
    for device, (v, d) in out:
        assert v.devices() == d.devices() == {device}  # the value and its adjoint ran where the case was put
    np.testing.assert_allclose([r for _, r in out], [value_and_slope(c) for c in cases], rtol=1e-12)
    return [r for _, r in out]


def placement():
    side_by_side(jax.jit(jax.value_and_grad(lambda a: jnp.sum(jnp.tanh(a * jnp.arange(100.0) / 1e4)))), [1.0, 2.0])

    # several cases per device: a batch inside run
    f = jax.jit(jax.vmap(lambda x: jnp.sum(jnp.tanh(x * jnp.arange(100.0)))))
    x = jnp.arange(8.0) / 8
    batches = sweep(f, jnp.split(x, 2))
    assert [b.shape for b in batches] == [(4,), (4,)]
    np.testing.assert_allclose(np.concatenate([np.asarray(b) for b in batches]), f(x), rtol=1e-12)


def gradient():
    (_, slope), _ = side_by_side(volts_and_slope, [150.0, 250.0])
    par, volts = arc_volts(150.0)
    f, h = jax.jit(volts), 0.05
    up, down = (f({"currents": par["currents"] + e}) for e in (h, -h))
    np.testing.assert_allclose(slope, (up - down) / (2 * h), rtol=1e-4)


if __name__ == "__main__":
    dict(placement=placement, gradient=gradient)[sys.argv[1]]()
