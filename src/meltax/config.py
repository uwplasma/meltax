"""Case files. A TOML file names the model and its inputs; :func:`load` builds the objects to run.

Arc cases have the tables ``[arc]`` (fields of :class:`meltax.arc.Arc`), ``[ring]`` (arguments of
:func:`meltax.arc.ring`, replacing ``tips`` and ``axes``), ``[grid]`` (arguments of :func:`meltax.arc.arc_grid`,
replacing ``edges``) and ``[run]`` (arguments of :func:`meltax.cli.run_arc`). Pool cases have ``[button]``
(``radius`` and ``height``, or the ``volume`` of a sessile drop), ``[electrodes]`` (arguments of
:func:`meltax.pool.electrodes` plus ``currents``, and optionally ``period`` and ``scale`` for currents that step round
the electrodes), ``[pool]`` (arguments of :class:`meltax.pool.Pool` and any property of :data:`meltax.metal.V`) and
``[run]`` (arguments of :func:`meltax.cli.run_pool`). TOML has no null: the string ``"none"`` stands for None.
File names in a case are relative to the case file.
"""
import dataclasses
import inspect
from pathlib import Path
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

from . import arc as A
from . import metal as M
from . import pool as P

PATHS = ("anode_field", "maps", "start")  # keys holding file names


class ConfigError(ValueError):
    """A case file names an unknown key or gives a value of the wrong type."""


class Case(NamedTuple):
    model: str  # "arc" or "pool"
    system: object  # meltax.arc.Arc or meltax.pool.Pool
    run: dict  # keyword arguments of cli.run_arc or cli.run_pool


def _args(f, skip=()):
    return {k for k in inspect.signature(f).parameters if k not in skip and k not in ("self", "kw", "over")}


POOL_KEYS = _args(P.Pool.__init__, ("R", "H", "el", "currents", "tau")) | set(M.V) | P.EXTRA_KEYS


def _check(table, allowed, where):
    if not isinstance(table, dict):
        raise ConfigError(f"{where} must be a table")
    bad = sorted(set(table) - set(allowed))
    if bad:
        raise ConfigError(f"{where}: unknown key {', '.join(bad)}; allowed: {', '.join(sorted(allowed))}")


def _value(v):
    """TOML value to Python: lists to tuples, "none" to None."""
    if isinstance(v, dict):
        return {k: _value(x) for k, x in v.items()}
    if isinstance(v, list):
        return tuple(_value(x) for x in v)
    return None if v == "none" else v


def _like(v, default, where):
    """`v` converted to the type of `default` (int to float, nested lists to tuples of floats), else ConfigError."""
    if isinstance(default, bool):
        ok = isinstance(v, bool)
    elif isinstance(default, int | float):
        ok = isinstance(v, int | float) and not isinstance(v, bool) and (isinstance(default, float) or float(v).is_integer())
        v = type(default)(v) if ok else v
    elif isinstance(default, tuple):
        ok = isinstance(v, tuple)
        v = tuple(_like(x, 0.0, where) if not isinstance(x, tuple) else _like(x, (), where) for x in v) if ok else v
    else:
        ok = isinstance(v, type(default))
    if not ok:
        raise ConfigError(f"{where}: expected {type(default).__name__}, got {v!r}")
    return v


def read(path, overrides=()):
    """The case file as a dict, with ``table.key=value`` overrides (values in TOML syntax, else taken as strings)."""
    try:
        case = tomllib.loads(Path(path).read_text())
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path}: {e}") from None
    for item in overrides:
        key, sep, text = item.partition("=")
        if not sep or not key:
            raise ConfigError(f"override {item!r} is not key=value")
        try:
            value = tomllib.loads(f"v = {text}")["v"]
        except tomllib.TOMLDecodeError:
            value = text
        *head, last = key.split(".")
        table = case
        for k in head:
            table = table.setdefault(k, {})
        table[last] = value
    return case


def load(path, overrides=()):
    """Read and check the case file at `path` and build its model."""
    case, base = read(path, overrides), Path(path).parent
    model = case.get("model")
    if model not in ("arc", "pool", "coupled"):
        raise ConfigError(f"{path}: model must be \"arc\", \"pool\" or \"coupled\", got {model!r}")
    for k in PATHS:  # file names relative to the case file
        for table in case.values():
            if isinstance(table, dict) and isinstance(table.get(k), str) and table[k] not in ("", "none"):
                table[k] = str(base / table[k])
    return dict(arc=arc, pool=pool, coupled=coupled)[model](case)


def arc(case):
    _check(case, {"model", "arc", "ring", "grid", "run"}, "case")
    fields = {f.name: f.default for f in dataclasses.fields(A.Arc)}
    kw = case.get("arc", {})
    _check(kw, fields, "[arc]")
    kw = {k: _like(_value(v), fields[k], f"arc.{k}") for k, v in kw.items()}
    if "ring" in case:
        _check(case["ring"], _args(A.ring), "[ring]")
        kw["tips"], kw["axes"] = A.ring(**case["ring"])
    if "grid" in case:
        _check(case["grid"], _args(A.arc_grid, ("tip",)), "[grid]")
        kw["edges"] = A.arc_grid(tip=max(t[2] for t in kw.get("tips", fields["tips"])), **case["grid"])
    run = case.get("run", {})
    from .cli import run_arc

    _check(run, _args(run_arc, ("cfg", "out", "frames", "case")), "[run]")
    return Case("arc", A.Arc(**kw), dict(run))


def pool(case):
    _check(case, {"model", "button", "electrodes", "pool", "run"}, "case")
    b = case.get("button", {})
    _check(b, {"radius", "height", "volume"}, "[button]")
    _check(case.get("pool", {}), POOL_KEYS, "[pool]")
    if "volume" in b:  # cylinder of the volume and the height of the 150-degree sessile drop
        pv = {k: _value(v) for k, v in case.get("pool", {}).items() if k in ("gamma", "rho", "gravity")}
        H = P.sessile_drop(b["volume"], **pv)["height"]
        R, H = float(np.sqrt(b["volume"] / (np.pi * H))), float(H)
    elif {"radius", "height"} <= set(b):
        R, H = b["radius"], b["height"]
    else:
        raise ConfigError("[button] needs radius and height, or volume")
    el = case.get("electrodes", {})
    _check(el, _args(P.electrodes, ("H",)) | {"currents", "period", "scale"}, "[electrodes]")
    if "currents" not in el:
        raise ConfigError("[electrodes] needs currents, one per electrode (A)")
    el = dict(el)
    values, period, scale = jnp.asarray(el.pop("currents"), float), el.pop("period", None), el.pop("scale", 1.0)
    n = el.setdefault("n", len(values))
    if n != len(values):
        raise ConfigError(f"[electrodes]: n = {n} but {len(values)} currents")
    if period:  # the pattern steps by one electrode every period / n
        currents = lambda t: scale * values[(jnp.arange(n) + jnp.floor(n * t / period).astype(int)) % n]
    else:
        currents = lambda t: scale * values
    kw = {k: _value(v) for k, v in case.get("pool", {}).items()}
    run = case.get("run", {})
    from .cli import run_pool

    _check(run, _args(run_pool, ("pool", "out", "frames", "case")), "[run]")
    return Case("pool", P.Pool(R, H, P.electrodes(H, **el), currents, **kw), dict(run))


def coupled(case):
    """Arc tables and pool tables in one file; ``[electrodes]`` currents default to the arc's; ``[run]`` holds the
    arguments of :func:`meltax.coupled.run`."""
    from .coupled import run

    _check(case, {"model", "arc", "ring", "grid", "button", "electrodes", "pool", "run"}, "case")
    a = arc({k: v for k, v in case.items() if k in ("arc", "ring", "grid")}).system
    el = {"currents": list(a.currents), **case.get("electrodes", {})}
    p = pool({**{k: v for k, v in case.items() if k in ("button", "pool")}, "electrodes": el}).system
    _check(case.get("run", {}), _args(run, ("arc_cfg", "pool", "log", "watch")), "[run]")
    return Case("coupled", (a, p), dict(case.get("run", {})))
