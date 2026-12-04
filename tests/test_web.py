"""The web front end: input validation, rejection of bad requests, tier-1 numbers against theory.py, a tiny 3-D job."""
import http.client
import shutil
import subprocess
import json
import threading
import time
from http.server import ThreadingHTTPServer

import numpy as np
import pytest

from alloybot import metal as M
from alloybot import pool as P
from alloybot import theory as T
from alloybot import web as W
from alloybot.properties import load


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    W.CACHE = tmp_path_factory.mktemp("cache")
    srv = ThreadingHTTPServer(("127.0.0.1", 0), W.Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv.server_address[1]
    srv.shutdown()


def call(port, method, path, body=None, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    data = body if isinstance(body, (bytes, type(None))) else json.dumps(body).encode()
    c.request(method, path, data, {"Content-Type": "application/json", **(headers or {})})
    r = c.getresponse()
    out = r.read()
    return r.status, (json.loads(out) if r.getheader("Content-Type") == "application/json" else out)


@pytest.mark.parametrize("raw", [[], {"I1": "115"}, {"I1": True}, {"I1": None}, {"bogus": 1}, {"alloy": "unobtainium"},
                                 {"I1": 0, "I2": 0, "I3": 0, "I4": 0}, {"__class__": 1}, {"n": float("nan")}, {"gap": float("inf")}])
def test_validate_rejects(raw):
    with pytest.raises(W.BadInput):
        W.validate(raw)


def test_validate_clamps_and_warns():
    p, warn = W.validate({"I1": 1e6, "gap": 10.0, "n": 15.6})
    assert p["I1"] == W.PARAMS["I1"][3][1] and p["n"] == 16.0 and p["gap"] == 10.0
    assert any("clamped" in w for w in warn) and any("Tip height" in w and "validated" in w for w in warn)
    p, warn = W.validate({"n": 32})
    assert warn == [] and p["alloy"] == "Ti-6Al-4V"


def test_instant_equals_theory():
    p, _ = W.validate({"I1": 50.0, "I2": 20.0, "I3": 30.0, "I4": 40.0, "volume": 3.4, "h_contact": 1e4})
    out = {o["key"]: o for o in W.instant(p)["outputs"]}
    gas, u = load(), {k: v[0] for k, v in W.UNKNOWN.items()}
    gc, gj = gas(np.asarray(u["T_col"])), gas(np.asarray(u["T_jet"]))
    I, v = 50.0, M.V
    q = v["arc_efficiency"] * v["arc_voltage"] * I / (2 * np.pi * v["sigma_q"] ** 2)
    alpha, nu = v["k_liq"] / (v["rho"] * v["cp_liq"]), v["mu"] / v["rho"]
    r_f = 6e-3 - 5e-3 * np.tan(np.deg2rad(35.0))
    ref = dict(E_col=1e-3 * float(T.column_field(gc["sigma"], gc["nec"])), a_col=1e3 * float(T.column_radius(I, gc["sigma"], gc["nec"])),
               p_pinch=T.pinch_pressure_exponential(I, u["j_max"]), u_jet=float(np.sqrt(2 * T.pinch_pressure_exponential(I, u["j_max"]) / gj["rho"])), q_peak=1e-6 * q,
               u_M=T.marangoni_speed(v["dgamma_dT"], q, v["mu"], v["k_liq"], nu, alpha), u_L=T.lorentz_speed_ring(140.0, 4, v["sigma_j"], r_f, v["rho"]))
    for k, x in ref.items():
        assert out[k]["value"] == pytest.approx(x, rel=1e-6), k
        assert out[k]["lo"] <= out[k]["value"] <= out[k]["hi"] and out[k]["unit"] and out[k]["provenance"] in ("formula", "reduced model")
    power = v["arc_efficiency"] * v["arc_voltage"] * 140.0 * P.captured_fraction(P.sessile_drop(3.4e-6)["max_radius"], r_f, v["sigma_q"])
    b = P.drop_balance(3.4e-6, power, 1e4, q_peak=q, n_spots=4)
    assert out["melt_fraction"]["value"] == pytest.approx(100 * b["melt_fraction"], rel=1e-9)
    assert out["T_peak"]["preliminary"] and out["al_loss"]["preliminary"] and out["p_pinch"]["preliminary"]


def test_http_api(server):
    st, meta = call(server, "GET", "/api/meta")
    assert st == 200 and set(meta["params"]) == set(W.PARAMS) and meta["status"] and meta["cases"]
    st, page = call(server, "GET", "/")
    assert st == 200 and b"AlloyBot" in page
    st, r = call(server, "POST", "/api/instant", {"I1": 115})
    assert st == 200 and len(r["outputs"]) == len(W.OUTPUTS) and r["command"].startswith("python -m alloybot.web instant")
    assert r["design"] is None or all(len(v) == 3 for v in r["design"].values())  # design.predict at h16 / h50 / h84
    for bad in ({"I1": "1; rm -rf /"}, {"x": 1}, b"{not json", b'{"I1": NaN}', b"[" * 70000):
        assert call(server, "POST", "/api/instant", bad)[0] == 400
    assert call(server, "POST", "/api/instant", {}, {"Content-Type": "text/plain"})[0] == 400
    assert call(server, "GET", "/api/meta", headers={"Host": "evil.example:80"})[0] == 403
    assert call(server, "POST", "/api/instant", {}, {"Origin": "http://evil.example"})[0] == 403
    for path in ("/api/case?name=../../etc/passwd", "/api/case?name=pool/nope"):
        assert call(server, "GET", path)[0] == 400
    assert call(server, "GET", "/api/jobs/zzzz")[0] == 404 and call(server, "GET", "/api/jobs/0123456789abcdef")[0] == 404
    assert call(server, "GET", "/web.py")[0] == 404 and call(server, "PUT", "/api/instant")[0] == 501
    for name in (next(c for c in meta["cases"] if c.startswith("pool/")), next(c for c in meta["cases"] if c.startswith("arc/"))):
        st, d = call(server, "GET", "/api/case?name=" + name)
        assert st == 200 and d["source"].startswith("precomputed")
    assert len(d["maps"]["q"]["data"]) == d["nx"] * d["ny"]


def test_job_lifecycle(server):
    raw = {"n": 8, "t_melt": 0.5, "volume": 1.0, "I1": 20, "I2": 0, "I3": 0, "I4": 0}
    st, r = call(server, "POST", "/api/jobs", raw)
    assert st == 200 and r["state"] in ("running", "done")
    assert call(server, "POST", "/api/jobs", {**raw, "n": 9})[0] == 400  # one run at a time
    t0 = time.time()
    while (s := call(server, "GET", f"/api/jobs/{r['id']}")[1])["state"] == "running" and time.time() - t0 < 900:
        time.sleep(0.5)
    assert s["state"] == "done", s
    st, d = call(server, "GET", f"/api/jobs/{r['id']}/result")
    nx, ny, nz = d["shape"]
    assert st == 200 and len(d["frames"]) == 20 and len(d["frames"][-1]["T"]) == nx * ny * nz and d["frames"][-1]["t"] == pytest.approx(0.5)
    assert call(server, "POST", "/api/jobs", raw)[1]["state"] == "done"  # cached
    st, r2 = call(server, "POST", "/api/jobs", {**raw, "t_melt": 30.0})
    assert call(server, "DELETE", f"/api/jobs/{r2['id']}")[1]["state"] == "cancelled"
    assert call(server, "GET", f"/api/jobs/{r2['id']}")[1]["state"] == "cancelled" and not W.JOBS.running()


SITE = W.ROOT / "site" / "data"
CLOSED = ("E_col", "a_col", "p_pinch", "u_jet", "q_peak", "u_L", "u_M", "dT_spot")
NODE = """const T=require(process.argv[1]).Twin,fs=require("fs");T.init(JSON.parse(fs.readFileSync(process.argv[2])));
const cases=JSON.parse(fs.readFileSync(0));console.log(JSON.stringify(cases.map(p=>{const r=T.instant(p);const o={};for(const k in r.outputs)o[k]=[r.outputs[k].value,r.outputs[k].lo,r.outputs[k].hi];return o})))"""


@pytest.mark.skipif(shutil.which("node") is None or not (SITE / "meta.json").exists(), reason="needs node and a built site (scripts/build_site.py)")
def test_browser_model_equals_python():
    """alloybot/web.js against web.instant on random inputs: closed forms to 1e-6, the drop balance to the drop-table error."""
    rng, cases, ref = np.random.default_rng(7), [], []
    for i in range(6):
        raw = {k: float(rng.uniform(*v[4])) for k, v in W.PARAMS.items() if k != "n"}
        if i == 5:
            raw.update(I2=0.0, I3=0.0, I4=0.0)
        p, _ = W.validate(raw)
        cases.append(p)
        ref.append({o["key"]: (o["value"], o["lo"], o["hi"]) for o in W.instant(p)["outputs"]})
    js = json.loads(subprocess.run(["node", "-e", NODE, str(W.HERE / "web.js"), str(SITE / "meta.json")], input=json.dumps(cases),
                                   capture_output=True, text=True, check=True).stdout)
    for r, j in zip(ref, js):
        for k, v in r.items():
            assert np.allclose(j[k], v, rtol=1e-6 if k in CLOSED else 3e-3, atol=1e-12), (k, v, j[k])


def test_privacy_check(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("build_site", W.ROOT / "scripts" / "build_site.py")
    B = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(B)
    assert "office" not in B.public_markdown("# A\nkeep\nrun on the office machine\n## Running jobs\nhidden\n## B\nok").lower()
    (tmp_path / "a.json").write_text('{"x": "Math.log(2)", "y": "plotly.js-dist-min@2.35.2"}')
    B.privacy_check(tmp_path)
    for bad in ("/Users/someone/x", "name@example.org", "see ~/results", "ssh host"):
        (tmp_path / "b.json").write_text(bad)
        with pytest.raises(SystemExit):
            B.privacy_check(tmp_path)


def test_static_files(server):
    assert call(server, "GET", "/web.js")[0] == 200
    for path in ("/data/../web.py", "/data/x.py", "/data/library/../../a.json"):
        assert call(server, "GET", path)[0] == 404
