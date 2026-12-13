"""The web front end: input validation, rejection of bad requests, tier-1 numbers against theory.py, a tiny 3-D job."""
import http.client
import shutil
import subprocess
import json
import math
import threading
import time
from http.server import ThreadingHTTPServer

import numpy as np
import pytest

from meltax import metal as M
from meltax import theory as T
from alloybot import web as W
from meltax.properties import load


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


def test_instant_equals_theory_and_design():
    """Arc and flow outputs are theory.py's closed forms; the button and the arc heat are design.predict itself."""
    from alloybot import design as Dm

    p, _ = W.validate({"I1": 50.0, "I2": 20.0, "I3": 30.0, "I4": 40.0, "volume": 3.4, "h_contact": 7e3, "h_liquid": 2e4, "t_melt": 30.0})
    out = {o["key"]: o for o in W.instant(p)["outputs"]}
    gas, u = load(), {k: v[0] for k, v in W.UNKNOWN.items()}
    u.update(W.ranges()[2])  # the posterior nominal values the page and the CLI use
    gc = gas(np.asarray(u["T_col"]))
    r_f = 6e-3 - 5e-3 * np.tan(np.deg2rad(35.0))
    ref = dict(E_col=1e-3 * float(T.column_field(gc["sigma"], gc["nec"])), a_col=1e3 * float(T.column_radius(50.0, gc["sigma"], gc["nec"])),
               p_pinch=T.pinch_pressure_exponential(50.0, u["j_max"]), u_L=T.lorentz_speed_ring(140.0, 4, u["sigma_j"], r_f, M.V["rho"]))
    for k, x in ref.items():
        assert out[k]["value"] == pytest.approx(float(x), rel=1e-6), k
    d = Dm.predict(W.design_params(W.si(p), u), (50.0, 20.0, 30.0, 40.0), 30.0, 3.4e-6)
    for k, kd in (("melt", "melt"), ("t_full", "t_full_or_ton"), ("T_spot", "T_spot"), ("landed", "landed"), ("P_hearth", "P_hearth"), ("al_mg", "al_mg")):
        assert out[k]["value"] == pytest.approx(float(d[kd]) * W.OUTPUTS[k][2], rel=1e-9), k
    for o in out.values():
        assert o["lo"] <= o["value"] * (1 + 1e-12) + 1e-12 and o["value"] <= o["hi"] * (1 + 1e-12) + 1e-12 and o["unit"], o["key"]
    assert 0 <= out["melt"]["value"] <= 100 and "lower bound" in out["T_spot"]["note"] and "lower bound" in out["al_mg"]["note"]


def test_http_api(server):
    st, meta = call(server, "GET", "/api/meta")
    assert st == 200 and set(meta["params"]) == set(W.PARAMS) and meta["status"] and isinstance(meta["cases"], list)
    st, page = call(server, "GET", "/")
    assert st == 200 and b"AlloyBot" in page
    st, r = call(server, "POST", "/api/instant", {"I1": 115})
    assert st == 200 and len(r["outputs"]) == len(W.OUTPUTS) and r["command"].startswith("python -m alloybot.web instant")
    for bad in ({"I1": "1; rm -rf /"}, {"x": 1}, b"{not json", b'{"I1": NaN}', b"[" * 70000):
        assert call(server, "POST", "/api/instant", bad)[0] == 400
    assert call(server, "POST", "/api/instant", {}, {"Content-Type": "text/plain"})[0] == 400
    assert call(server, "GET", "/api/meta", headers={"Host": "evil.example:80"})[0] == 403
    assert call(server, "POST", "/api/instant", {}, {"Origin": "http://evil.example"})[0] == 403
    for path in ("/api/case?name=../../etc/passwd", "/api/case?name=pool/nope"):
        assert call(server, "GET", path)[0] == 400
    assert call(server, "GET", "/api/jobs/zzzz")[0] == 404 and call(server, "GET", "/api/jobs/0123456789abcdef")[0] == 404
    assert call(server, "GET", "/web.py")[0] == 404 and call(server, "PUT", "/api/instant")[0] == 501
    # precomputed cases live in the untracked results/ tree: check one of each kind when present
    for kind in ("pool/", "arc/"):
        for name in [c for c in meta["cases"] if c.startswith(kind)][:1]:
            st, d = call(server, "GET", "/api/case?name=" + name)
            assert st == 200 and d["source"].startswith("precomputed")
            if kind == "arc/":
                assert len(d["maps"]["q"]["data"]) == d["nx"] * d["ny"]


@pytest.mark.slow  # starts a real coarse 3-D pool run in a child process; minutes on a loaded laptop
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
CLOSED = ("E_col", "a_col", "p_pinch", "u_jet", "u_L", "u_L_one", "F_four", "F_one")
NODE = """const T=require(process.argv[1]).Twin,fs=require("fs");T.init(JSON.parse(fs.readFileSync(process.argv[2])));
const C=JSON.parse(fs.readFileSync(0));console.log(JSON.stringify(C.map(c=>{if(c.p){const d=T.predict(c.p,c.I,c.ton,c.vol),e=T.energyCheck(d);delete d.hist;return {...d,energy_rel:e.rel,melt_ok:true}}
const Mt=JSON.parse(fs.readFileSync(process.argv[2])),q=Mt.posterior.params,rg={};for(const k in Mt.unknown)if(q[k])rg[k]=[q[k].p05,q[k].p95];
const r=T.instant(c,T.nominal(),rg,{h_contact:[q.h.p05,q.h.p95],h_liquid:[q.h_liquid.p05,q.h_liquid.p95]});const o={};for(const k in r.outputs)o[k]=[r.outputs[k].value,r.outputs[k].lo,r.outputs[k].hi];return o})))"""


def node(cases):
    return json.loads(subprocess.run(["node", "-e", NODE, str(W.HERE / "web.js"), str(SITE / "meta.json")], input=json.dumps(cases), capture_output=True, text=True, check=True).stdout)


@pytest.mark.skipif(shutil.which("node") is None or not (SITE / "meta.json").exists(), reason="needs node and a built site (examples/alloybot/build_site.py)")
def test_browser_design_equals_python():
    """web.js's port of design.predict against Python over random points of the whole design input space, and the energy
    balance of every JS run: storage equals the integrated net power to 1e-3 of the gross flow."""
    from alloybot import design as Dm

    rng, cases = np.random.default_rng(11), []
    for i in range(8):
        p = {k: float(v) for k, v in Dm.from_unit(rng.uniform(size=len(Dm.NAMES))).items()}
        p.update(emissivity_solid=float(rng.uniform(0.3, 0.45)))
        I = [460.0, 0.0, 0.0, 0.0] if i == 0 else [float(x) for x in rng.uniform(0, 200, 4)]
        cases.append(dict(p=p, I=I, ton=float(rng.uniform(5, 140)), vol=float(np.exp(rng.uniform(np.log(0.5e-6), np.log(50e-6))))))
    for c, j in zip(cases, node(cases)):
        py = {k: float(v) for k, v in Dm.predict(c["p"], tuple(c["I"]), c["ton"], c["vol"]).items()}
        if py["residual"] > 1e-2 or py["loss_capped"]:  # Newton not converged in Python (button boiling away): outside validity
            continue
        nudged = float(Dm.predict(dict(c["p"], h=c["p"]["h"] * (1 + 1e-9)), tuple(c["I"]), c["ton"], c["vol"])["melt"])
        if abs(nudged - py["melt"]) > 1e-6:  # branch point of the two-state contact: rounding picks the branch
            continue
        for k, v in py.items():
            if not math.isfinite(v):  # t_full when the button never melts; flips at degenerate mixing
                assert k in ("t_full", "flips"), k
            elif k != "residual":
                assert j[k] == pytest.approx(v, rel=1e-4, abs=1e-6 * max(1.0, abs(v))), (k, v, j[k])
        assert j["energy_rel"] < 1e-3


@pytest.mark.skipif(shutil.which("node") is None or not (SITE / "meta.json").exists(), reason="needs node and a built site (examples/alloybot/build_site.py)")
def test_browser_instant_equals_python():
    """web.js instant (value and interval, posterior ranges as on the page) against web.instant on random page inputs."""
    rng, cases, ref = np.random.default_rng(7), [], []
    for i in range(12):
        if len(cases) == 4:
            break
        raw = {k: float(rng.uniform(*v[4])) for k, v in W.PARAMS.items() if k != "n"}
        p, _ = W.validate(raw)
        s_ = dict(W.si(p), alloy=p["alloy"])
        u0 = {k: v[0] for k, v in W.UNKNOWN.items()}
        u0.update(W.ranges()[2])  # the posterior nominal values web.instant uses: the branch check must see the same state
        d0 = W.reduced(s_, u0)
        if d0["loss_capped"] or d0["residual"] > 1e-2:
            continue  # the button boils away (Al loss capped) or Newton does not converge: outside validity, as in the design test
        d1 = W.reduced(dict(s_, h_contact=s_["h_contact"] * (1 + 1e-9)), u0)
        if any(not np.isclose(d1[k], d0[k], rtol=1e-4, atol=1e-9) for k in W.OUTPUTS if k not in CLOSED and np.isfinite(d0[k])):
            continue  # Python itself moves by more than the tolerance under a 1e-9 change of an input (branch point of the
            # two-state contact, or a trajectory that amplifies round-off near boiling): the port cannot be compared there
        cases.append(p)
        ref.append({o["key"]: (o["value"], o["lo"], o["hi"]) for o in W.instant(p)["outputs"]})
    assert len(cases) == 4
    for r, j in zip(ref, node(cases)):
        for k, v in r.items():
            assert np.isclose(j[k][0], v[0], rtol=1e-6 if k in CLOSED else 1e-4, atol=1e-9), (k, v, j[k])
            # interval ends of the design outputs come from runs that may sit on a branch point of the two-state contact,
            # where rounding picks the branch (see test_browser_design_equals_python): only the closed forms are compared
            if k in CLOSED:
                assert np.allclose(j[k][1:], v[1:], rtol=1e-6, atol=1e-9), (k, v, j[k])


def test_physical_limits():
    """No arc gives a cold button and no arc quantities; Al loss never exceeds the Al present; thrust stays positive."""
    s = W.si(W.validate({})[0])
    s["alloy"] = "Ti-6Al-4V"
    u = {k: v[0] for k, v in W.UNKNOWN.items()}
    cold = W.reduced(dict(s, I1=0.0, I2=0.0, I3=0.0, I4=0.0), u)
    assert cold["melt_max"] < 1e-6 and cold["T_top"] < 400 and cold["P_anode"] == 0 and cold["F_four"] == 0 and cold["a_col"] == 0
    hot = W.reduced(dict(s, I1=400.0, I2=400.0, I3=400.0, I4=400.0, volume=0.5e-6, t_melt=150.0), dict(u, film=0.3e-3))
    assert hot["al_mg"] <= 0.06 * M.V["rho"] * 0.5e-6 * 1e6 + 1e-9 and hot["d_al_wt"] <= 6.0
    assert max(hot["T_top"], hot["T_spot"]) <= hot["T_boil"] + 1e-6 and hot["boiling"] == (max(hot["T_top_raw"], hot["T_spot"]) >= hot["T_boil"] - 1.5)
    for r_tip in (0.0, 20e-3):
        f = W.reduced(dict(s, r_tip=r_tip), u)
        assert f["F_four"] > 0 and f["F_one"] > 0


def test_privacy_check(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("build_site", W.HERE / "build_site.py")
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


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_page_scripts_parse():
    """Every inline classic script of web.html compiles (a syntax error leaves the page blank without a console error)."""
    js = r"""const h=require("fs").readFileSync(process.argv[1],"utf8"),re=/<script(?![^>]*src)(?![^>]*importmap)(?![^>]*type="module")[^>]*>([\s\S]*?)<\/script>/g;
let m,n=0;while((m=re.exec(h))){new Function(m[1]);n++}console.log(n)"""
    assert int(subprocess.run(["node", "-e", js, str(W.HERE / "web.html")], capture_output=True, text=True, check=True).stdout) >= 2


def test_page_structure():
    """The page opens on one question with three inputs and four answers; everything else sits in six named tabs,
    the unknown inputs in the assumptions sheet. Every output the model returns is either an answer or a card."""
    import re
    h = (W.HERE / "web.html").read_text()
    assert "What happens when you melt this button?" in h
    for i in ("p-volume", "cur-eq", "cur-each", "p-time", "alloy", "answers", "stage", "sheet", "unknowns", "nchg", "resetas", "diag"):
        assert f'id="{i}"' in h, i
    tabs = re.findall(r'role="tab" id="t-(\w+)"', h)
    assert tabs == ["explore", "arcs", "melt", "measure", "model", "plan"]
    for t in tabs:
        assert f'id="tab-{t}" role="tabpanel"' in h
    hero = h[h.index('<div id="hero">'):h.index('<aside id="sheet"')]
    assert 'id="unknowns"' not in hero and 'class="cards"' not in hero  # no unknown inputs or result cards above the fold
    ans = re.search(r'ANS=\[([^\]]*)\]', h).group(1)
    assert [a.strip('"') for a in ans.split(",")] == ["melt", "t_full", "T_spot", "flips"]
    groups = set(re.findall(r'"([A-Z][^"]+)"', re.search(r'const GROUPS=(\[.*?\]\]\]);', h).group(1)))
    assert {o[7] for o in W.OUTPUTS.values()} <= groups  # every output group has a home in a tab
