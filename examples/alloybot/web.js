/* Tier 1 of the AlloyBot furnace model in the browser: a line-by-line port of web.reduced / web.instant
   (alloybot/theory.py closed forms, pool.captured_fraction, pool.drop_balance, metal.evaporation).
   The only tabulated part is the sessile-drop shape against volume (data/meta.json "drop"), interpolated in
   log(volume); tests/test_web.py checks this file against Python with node. */
(function (root) {
  "use strict";
  let D = null; // meta.json
  const PI = Math.PI, LN10 = Math.log(10), cache = new Map();
  let LOGT = null, IDX = null;
  function init(meta) { D = meta; cache.clear(); const t = D.drop; LOGT = {}; IDX = t.logv.map((_, n) => n);
    for (const k of ["contact_radius", "height", "area_free", "area_contact", "max_radius"]) LOGT[k] = t[k].map(Math.log); }
  function interp(x, xs, ys) { // numpy.interp: clamped linear interpolation on increasing xs
    if (x <= xs[0]) return ys[0];
    const n = xs.length; if (x >= xs[n - 1]) return ys[n - 1];
    let lo = 0, hi = n - 1;
    while (hi - lo > 1) { const m = (lo + hi) >> 1; if (xs[m] <= x) lo = m; else hi = m; }
    return ys[lo] + (x - xs[lo]) * (ys[hi] - ys[lo]) / (xs[hi] - xs[lo]);
  }
  function gas(T) { const g = D.gas; return { rho: interp(T, g.T, g.rho), sigma: Math.exp(interp(T, g.T, g.sigma)), nec: Math.exp(interp(T, g.T, g.nec)) }; }
  function drop(volume) { // pool.sessile_drop at the nominal surface tension and density, by volume
    const key = "d" + volume; if (cache.has(key)) return cache.get(key);
    const t = D.drop, x = Math.log(volume), out = {};
    for (const k in LOGT) out[k] = Math.exp(interp(x, t.logv, LOGT[k]));
    out.slab = s => { // volume below height s
      const H = out.height, f = Math.min(Math.max(s / H, 0), 1), j = t.slab_s.length - 1, i = Math.min(Math.floor(f * j), j - 1);
      const at = r => { const a = r[i], b = r[i + 1]; return a + (f * j - i) * (b - a); };
      const k = Math.min(Math.max(interp(x, t.logv, IDX), 0), t.logv.length - 1), k0 = Math.min(Math.floor(k), t.logv.length - 2);
      return volume * ((1 - (k - k0)) * at(t.slab[k0]) + (k - k0) * at(t.slab[k0 + 1]));
    };
    cache.set(key, out); return out;
  }
  function captured(R, rf, sig, n = 400) { // pool.captured_fraction
    const key = [R, rf, sig, n].join(); if (cache.has(key)) return cache.get(key);
    const dx = 2 * R / n, c = 1 / (2 * PI * sig * sig); let sum = 0;
    for (let i = 0; i < n; i++) { const x = (i + 0.5) * dx - R;
      for (let j = 0; j < n; j++) { const y = (j + 0.5) * dx - R; if (x * x + y * y <= R * R) sum += Math.exp(-((x - rf) ** 2 + y * y) / (2 * sig * sig)) * c; } }
    const r = sum * dx * dx; if (cache.size > 500) cache.clear(); cache.set(key, r); return r;
  }
  function evaporation(T, film, p = 101325.0, species) { // metal.evaporation: Hertz-Knudsen in series with the Stefan-flow film
    const tab = species || D.const.VAPOUR, R = D.const.R_GAS, names = Object.keys(tab), pv = {}, out = {};
    let ps = 0; for (const k of names) { const [A, B, , act] = tab[k]; pv[k] = act * 101325.0 * 10 ** (A + B / T); ps += pv[k]; }
    let phi = 1, below = true, g = 0;
    if (film != null) { g = 1e-4 * (3000.0 / 1000.0) ** 1.75 * 101325.0 / p / (R * 3000.0 * film); const x = ps / p; below = x < 1.0 - 1e-9; const xs = below ? x : 0.5;
      phi = xs < 1e-4 ? 1.0 + xs / 2 + xs * xs / 3 : -Math.log1p(-xs) / xs; }
    let heat = 0;
    for (const k of names) { const mm = tab[k][2], kin = Math.sqrt(2 * PI * R * T / mm), res = film == null ? 0 : (below ? 1.0 / (g * mm * phi) : 0); out[k] = pv[k] / (kin + res); heat += out[k] * LN10 * R * Math.abs(tab[k][1]) / mm; }
    return [out, heat];
  }
  function dropBalance(volume, power, h, film, q, nSpots, v) { // pool.drop_balance
    const C = D.const, d = drop(volume), Ac = d.area_contact, Af = d.area_free, H = d.height, Tm = v.T_sol, Tw = v.T_water;
    const eps = T => v.emissivity + Math.min(Math.max((T - v.T_sol) / (v.T_liq - v.T_sol), 0), 1) * ((v.emissivity_liquid ?? v.emissivity) - v.emissivity);
    const rad = T => eps(T) * C.SB * (T ** 4 - Tw ** 4); // metal.radiation without a lid
    const ks = 0.5 * (v.k_300 + v.k_sol), evap = film == null ? (() => 0) : (T => evaporation(T, film || null)[1]);
    let dT = 0;
    if (q) { const alpha = v.k_liq / (v.rho * v.cp_liq), nu = v.mu / v.rho, uM = Math.sqrt(Math.abs(v.dgamma_dT) * q * Math.sqrt(alpha * nu) / (v.mu * v.k_liq));
      dT = q / v.k_liq * Math.sqrt(alpha * v.sigma_q / uM); }
    const As = Math.min(nSpots * PI * v.sigma_q ** 2, Af), flux = T => rad(T) + evap(T);
    const loss = T => flux(T) * (Af - As) + flux(T + dT) * As;
    const Pfree = power - loss(Tm);
    let s = ks * ((Tm - Tw) * Ac / Math.max(Pfree, 1e-9) - 1 / h), T;
    if (s >= H) { s = H; T = Tm; } else if (s > 0) T = Tm;
    else { let lo = Tm, hi = 2e4; for (let i = 0; i < 100; i++) { const mid = 0.5 * (lo + hi); if (power - loss(mid) - Ac * (mid - Tw) / (1 / h) > 0) lo = mid; else hi = mid; } s = 0; T = lo; }
    const Ph = s < H ? power - loss(T) : Ac * (Tm - Tw) / (H / ks + 1 / h);
    return { melt_fraction: s < H ? 1 - d.slab(Math.min(s, H)) / volume : 0, skull: s, T_bulk: T, T_peak: T + dT, P_hearth: Ph, free_area: Af,
      P_rad: rad(T) * (Af - As) + rad(T + dT) * As, boils: T + dT > C.T_BOIL, contact_radius: d.contact_radius };
  }
  function si(p) { const o = { alloy: p.alloy }; for (const k in D.params) o[k] = p[k] * D.params[k].si; return o; }
  const colCache = new Map();
  function designParams(s, u) { return { h: s.h_contact, h_liquid: s.h_liquid, qa: u.qa, width: u.width ?? 1, eta: u.eta, emissivity: s.emissivity_liquid, emissivity_solid: s.emissivity,
    tilt: s.tilt * 180 / PI, gap: s.gap, r_tip: s.r_tip, pressure: s.pressure, film: u.film, spot: u.spot, chi: u.chi, nu: u.nu }; }
  function reduced(s, u) { // web.reduced: design.predict for the button and the arc heat, theory's closed forms for the arc and the flow
    const C = D.const, V = C.V, I = [s.I1, s.I2, s.I3, s.I4], Itot = I.reduce((a, b) => a + b), Imax = Math.max(...I), nact = I.filter(x => x > 0.5).length;
    const dp = designParams(s, u), key = JSON.stringify([dp, I, s.t_melt, s.volume]);
    let d = colCache.get(key); if (!d) { d = predict(dp, I, s.t_melt, s.volume); if (colCache.size > 200) colCache.clear(); colCache.set(key, d); }
    const gc = gas(u.T_col), gj = gas(u.T_jet), E = Math.sqrt(4 * PI * gc.nec / gc.sigma), rf = Math.abs(s.r_tip - s.gap * Math.tan(s.tilt));
    const pc = (Math.log(2) - 0.5) * C.MU0 * Imax * u.j_max / (2 * PI), [F4, F1] = thrusts(I, s.tilt, u.j_max, gc.sigma, E);
    const aeff = Math.sqrt(u.sigma_j ** 2 + 0.5 * rf ** 2 * (Math.max(nact, 1) > 1));
    d = { ...d, t_full_raw: d.t_full, t_full: d.t_full_or_ton, t_mix: isFinite(d.t_mix) ? d.t_mix : 0, flips: isFinite(d.flips) ? d.flips : D.dsn.FLIP_CAP, al_clamped: !!d.loss_capped, boiling: !!d.boils };
    if (Itot < 1e-9) return { ...d, E_col: 0, a_col: 0, p_pinch: 0, u_jet: 0, F_four: 0, F_one: 0, u_L: 0, u_L_one: 0, arc_period: 0, boils: !!d.boils, r_foot: rf };
    d.arc_period = u.arc_period_115 * 115.0 / (Itot / Math.max(nact, 1)); // arc-model cycle at 115 A, scaled by 1/I for orientation
    return { ...d, E_col: E, a_col: Math.sqrt(Imax / (PI * gc.sigma * E)), p_pinch: pc, u_jet: Math.sqrt(2 * pc / gj.rho),
      F_four: F4, F_one: F1,
      u_L: Math.max(Itot / (2 * PI * aeff), Itot / Math.max(nact, 1) / (2 * PI * u.sigma_j)) * Math.sqrt(C.MU0 / V.rho), u_L_one: Itot / (2 * PI * u.sigma_j) * Math.sqrt(C.MU0 / V.rho), boils: !!d.boils, r_foot: rf }; }
  function thrusts(I, tilt, jmax, sigma, E) { // web.thrusts: one channel from a uniform spot at j_max to the column; separate channels x cos(tilt) sum I_k^2 / I^2
    const C = D.const, Itot = I.reduce((a, b) => a + b);
    if (Itot < 1e-9) return [0, 0];
    const one = C.MU0 * Itot * Itot / (4 * PI) * Math.log(Math.sqrt(Itot / (PI * sigma * E)) / Math.sqrt(Itot / (PI * jmax)));
    return [one * Math.cos(tilt) * I.reduce((a, b) => a + b * b, 0) / (Itot * Itot), one]; }
  function energyCheck(d) { // storage against the integrated net power: closes for any input when the column is right
    const H = d.hist, n = H.t.length; let net = 0, gross = 0;
    for (let i = 0; i < n; i++) { const dt = H.t[i] - (i ? H.t[i - 1] : 0), pin = d.landed * H.on[i], out = H.P_rad[i] + H.P_evap[i] + H.P_hearth[i] + H.P_side[i]; net += dt * (pin - out); gross += dt * (pin + out); }
    const stored = H.energy[n - 1] - H.energy0; return { stored, net, rel: Math.abs(stored - net) / Math.max(gross, 1e-9) }; }
  function nominal() { const u = {}; for (const k in D.unknown) u[k] = D.unknown[k].nominal; return u; }
  function validate(raw) { // web.validate, without the exceptions: clamps and returns warnings
    const p = { alloy: D.alloys[raw.alloy] ? raw.alloy : Object.keys(D.alloys)[0] }, warn = [];
    for (const k in D.params) { const m = D.params[k]; let x = +(raw[k] ?? m.default); if (!isFinite(x)) x = m.default;
      let y = Math.min(Math.max(x, m.hard[0]), m.hard[1]); if (k === "n") y = Math.round(y); p[k] = y;
      if (y < m.valid[0] || y > m.valid[1]) warn.push({ key: k, text: `${m.label} = ${+y.toPrecision(4)} ${m.unit} is outside the validated range ${m.valid[0]}-${m.valid[1]} ${m.unit} (${m.status})` }); }
    return [p, warn];
  }
  function instant(p, u0 = nominal(), ranges = {}, pin = {}) { // web._instant: one-at-a-time low/high changes added in quadrature
    // ranges: {unknown: [lo, hi]} replaces the prior range (posterior); pin: {input: [lo, hi]} treats an input as unknown too
    const s = si(p), f0 = reduced(s, u0), dev = {}, runs = [f0];
    for (const k in D.outputs) dev[k] = [];
    for (const name in D.unknown) for (const x of (ranges[name] || [D.unknown[name].lo, D.unknown[name].hi])) {
      const f = reduced(s, { ...u0, [name]: x }); runs.push(f); for (const k in D.outputs) dev[k].push([name, f[k] - f0[k]]); }
    for (const name in pin) for (const x of pin[name]) {
      const q = { ...p, [name]: x };
      const f = reduced(si(q), u0); runs.push(f); for (const k in D.outputs) dev[k].push([name, f[k] - f0[k]]); }
    const out = {};
    for (const k in D.outputs) { const o = D.outputs[k], sc = o.scale;
      const up = Math.sqrt(dev[k].reduce((a, [, d]) => a + Math.max(d, 0) ** 2, 0)), dn = Math.sqrt(dev[k].reduce((a, [, d]) => a + Math.min(d, 0) ** 2, 0));
      const top = k === "melt" ? 1 : Infinity, dr = {}, v0 = f0[k], lo = Math.max(v0 - dn, Math.min(0, v0)), hi = Math.min(v0 + up, Math.max(top, v0));
      for (const [n, d] of dev[k]) dr[n] = Math.max(dr[n] || 0, Math.abs(d) * sc);
      out[k] = { value: v0 * sc, lo: Math.min(lo, hi) * sc, hi: Math.max(lo, hi) * sc,
        drivers: Object.entries(dr).filter(([, d]) => d > 0).sort((a, b) => b[1] - a[1]).slice(0, 6) }; }
    return { outputs: out, boils: f0.boils, geometry: f0, runs, state: { boiling: f0.boiling, al_clamped: f0.al_clamped, melted: !!f0.melts_fully, liquid: f0.melt >= 0.01, arc: f0.P_anode > 0 } };
  }
  function nominalOutputs(p, u = nominal()) { const f = reduced(si(p), u), o = {}; for (const k in D.outputs) o[k] = f[k] * D.outputs[k].scale; return o; }

  // ---------------------------------------------------------------- port of alloybot/design.py (predict, column, arc)
  const sp = (x, w = 3.0) => w * (Math.max(x / w, 0) + Math.log1p(Math.exp(-Math.abs(x / w)))); // softplus, = w logaddexp(0, x/w)
  function i0e(x) { // exp(-|x|) I0(x) by its power series started at exp(-|x|): positive terms, full double precision
    const ax = Math.abs(x), q = ax * ax / 4; let term = Math.exp(-ax), sum = term;
    for (let k = 1; k < 2000; k++) { term *= q / (k * k); sum += term; if (term < 1e-17 * sum && k > ax) break; } return sum; }
  function captured2(R, rf, sig) { const G = D.dsn.leg; let s = 0; for (let i = 0; i < G.x.length; i++) { const r = 0.5 * R * (G.x[i] + 1); s += G.w[i] * r / sig ** 2 * Math.exp(-((r - rf) ** 2) / (2 * sig ** 2)) * i0e(r * rf / sig ** 2); } return 0.5 * R * s; }
  function button(volume) { const t = D.dsn.drop, lv = t.volume.map(Math.log), h = interp(Math.log(volume), lv, t.height); return [Math.sqrt(volume / (PI * h)), h]; }
  function tBoil(p) { const tab = D.const.VAPOUR; let T = 3500.0;
    for (let k = 0; k < 8; k++) { let S = 0, dS = 0; for (const n in tab) { const [A, B, , act] = tab[n], e = act * 10 ** (A + B / T); S += e; dS += e * LN10 * (-B / (T * T)); } T -= (Math.log(S) - Math.log(p / 101325.0)) / (dS / S); } return T; }
  function meltFrac(T) { const V = D.const.V; return (sp(T - V.T_sol) - sp(T - V.T_liq)) / (V.T_liq - V.T_sol); }
  function enth(T) { const V = D.const.V, hl = V.cp_sol * V.T_sol + V.latent + 0.5 * (V.cp_sol + V.cp_liq) * (V.T_liq - V.T_sol);
    return V.cp_sol * T + (hl - V.cp_sol * V.T_liq) * meltFrac(T) + (V.cp_liq - V.cp_sol) * sp(T - V.T_liq); }
  function timeGrid(tEnd, dt0 = 2e-3, growth = 1.06, dtMax = 0.25) { const d = [dt0]; let s = dt0;
    while (s < tEnd) { const x = Math.min(d[d.length - 1] * growth, dtMax); d.push(x); s += x; } d[d.length - 1] -= s - tEnd; return d.filter(x => x > 1e-12); }
  function tridiag(a, b, c, r) { const n = b.length, cp = new Float64Array(n), dp = new Float64Array(n);
    cp[0] = c[0] / b[0]; dp[0] = r[0] / b[0]; for (let i = 1; i < n; i++) { const m = b[i] - a[i] * cp[i - 1]; cp[i] = c[i] / m; dp[i] = (r[i] - a[i] * dp[i - 1]) / m; }
    const x = new Float64Array(n); x[n - 1] = dp[n - 1]; for (let i = n - 2; i >= 0; i--) x[i] = dp[i] - cp[i] * x[i + 1]; return x; }
  function column(R, H, power, qpk0, nSpots, aSpot, tOn, p, tEnd = 150.0, n = 32) { // design.column (round 2): contact state and spots lagged one step
    const V = D.const.V, C = D.const, nu = p.nu ?? D.dsn.NU, dz = H / n, A = PI * R * R, rho = V.rho, Tw = V.T_water, Ts = V.T_sol, Tl = V.T_liq, Tw4 = Tw ** 4, SB = C.SB;
    const alpha = V.k_liq / (rho * V.cp_liq), nuk = V.mu / rho, qpk = qpk0 + 1.0;
    const uM = Math.sqrt(Math.abs(V.dgamma_dT) * qpk * Math.sqrt(alpha * nuk) / (V.mu * V.k_liq));
    const dTs = p.spot * qpk / V.k_liq * Math.sqrt(alpha * aSpot / uM), fa = Math.min(nSpots * PI * aSpot * aSpot / A, 1.0), Tb = tBoil(p.pressure);
    const es = p.emissivity_solid ?? V.emissivity, el = p.emissivity, hl = V.cp_sol * Ts + V.latent + 0.5 * (V.cp_sol + V.cp_liq) * (Tl - Ts), dTm = Tl - Ts;
    const sig = x => 1 / (1 + Math.exp(-x));
    const rad = T => { const w = T <= Ts ? 0 : T >= Tl ? 1 : (T - Ts) / dTm, T2 = T * T; return (es + w * (el - es)) * SB * (T2 * T2 - Tw4); };
    const drad = T => { const w = T <= Ts ? 0 : T >= Tl ? 1 : (T - Ts) / dTm, dw = T > Ts && T < Tl ? 1 / dTm : 0; return dw * (el - es) * SB * (T ** 4 - Tw4) + (es + w * (el - es)) * 4 * SB * T ** 3; };
    const mf = T => (sp(T - Ts) - sp(T - Tl)) / dTm, dmf = T => (sig((T - Ts) / 3) - sig((T - Tl) / 3)) / dTm;
    const en = T => V.cp_sol * T + (hl - V.cp_sol * Tl) * mf(T) + (V.cp_liq - V.cp_sol) * sp(T - Tl);
    const den = T => V.cp_sol + (hl - V.cp_sol * Tl) * dmf(T) + (V.cp_liq - V.cp_sol) * sig((T - Tl) / 3);
    const evap = T => { const [f, q] = evaporation(T, p.film, p.pressure); let m = 0; for (const k in f) m += f[k]; return [f.Al, m, q]; };
    const kcell = T => { const ks = V.k_300 + (V.k_sol - V.k_300) * Math.min(Math.max((T - 300.0) / (Ts - 300.0), 0), 1); return ks + mf(T) * (nu * V.k_liq - ks); };
    const hLiq = p.h_liquid ?? p.h, Rseat = p.R_seat ?? V.R_seat ?? 0.0, hcon = T0 => p.h + Math.min(Math.max(mf(T0), 0), 1) * (hLiq - p.h);
    const spots = Tt => { const Tp = -sp(-(Tt + Math.min(Math.max(mf(Tt), 0), 1) * dTs - Tb), 10.0) + Tb, e = evap(Tp); return [rad(Tp), e[2], e[0], e[1], Tp]; };
    const losses = (Tt, spt) => { const e = evap(Tt), mix = (x0, x1) => (1 - fa) * x0 + fa * x1; return [mix(rad(Tt), spt[0]), mix(e[2], spt[1]), mix(e[0], spt[2]), mix(e[1], spt[3])]; };
    const topLoss = (Tt, spt) => { const l = losses(Tt, spt); return l[0] + l[1]; };
    const kf = new Float64Array(n), r = new Float64Array(n), a = new Float64Array(n), b = new Float64Array(n), c = new Float64Array(n), cp = new Float64Array(n), dp = new Float64Array(n), dT = new Float64Array(n);
    const trial = new Float64Array(n), best = new Float64Array(n), k = new Float64Array(n), h0 = new Float64Array(n);
    let spt = null;
    const baseFlux = T0 => (T0 - Tw) / (1 / hcon(T0) + Rseat + 0.5 * dz / k[0]);
    function res(T, dt, on, out) { let side = 0;
      for (let i = 0; i < n; i++) { const Ti = T[i], s = rad(Ti) * 2 * dz / R; out[i] = rho * dz * (en(Ti) - h0[i]) / dt + s; side += s; }
      for (let i = 0; i < n - 1; i++) { const F = -kf[i] * (T[i + 1] - T[i]) / dz; out[i] += F; out[i + 1] -= F; }
      out[n - 1] -= on * power / A - topLoss(T[n - 1], spt); const base = baseFlux(T[0]); out[0] += base; return [base, side]; }
    const dts = timeGrid(tEnd), rows = []; let T = new Float64Array(n).fill(300.0), t = 0;
    rows.E0 = rho * dz * A * n * en(300.0);
    for (const dt of dts) {
      const on = Math.min(Math.max((tOn - t) / dt, 0), 1);
      for (let i = 0; i < n; i++) { k[i] = kcell(T[i]); h0[i] = en(T[i]); }
      for (let i = 0; i < n - 1; i++) kf[i] = 2 * k[i + 1] * k[i] / (k[i + 1] + k[i]);
      spt = spots(T[n - 1]);
      const Tn = Float64Array.from(T);
      for (let it = 0; it < 6; it++) {
        res(Tn, dt, on, r); let rm = 0; for (let i = 0; i < n; i++) rm = Math.max(rm, Math.abs(r[i]));
        if (rm === 0) break;
        for (let i = 0; i < n; i++) { b[i] = rho * dz * den(Tn[i]) / dt + drad(Tn[i]) * 2 * dz / R + (i > 0 ? kf[i - 1] / dz : 0) + (i < n - 1 ? kf[i] / dz : 0); a[i] = i > 0 ? -kf[i - 1] / dz : 0; c[i] = i < n - 1 ? -kf[i] / dz : 0; }
        const e = 1e-3, hc0 = hcon(Tn[0]), Rb0 = 1 / hc0 + Rseat + 0.5 * dz / k[0];
        b[n - 1] += (topLoss(Tn[n - 1] + e, spt) - topLoss(Tn[n - 1] - e, spt)) / (2 * e);
        b[0] += 1 / Rb0 + (Tn[0] - Tw) * dmf(Tn[0]) * (hLiq - p.h) / ((Rb0 * hc0) ** 2);
        cp[0] = c[0] / b[0]; dp[0] = r[0] / b[0]; for (let i = 1; i < n; i++) { const m = b[i] - a[i] * cp[i - 1]; cp[i] = c[i] / m; dp[i] = (r[i] - a[i] * dp[i - 1]) / m; }
        dT[n - 1] = dp[n - 1]; for (let i = n - 2; i >= 0; i--) dT[i] = dp[i] - cp[i] * dT[i + 1];
        let bv = Infinity;
        for (const f of STEPS) { for (let i = 0; i < n; i++) trial[i] = Tn[i] - f * Math.min(Math.max(dT[i], -500), 500); res(trial, dt, on, dp);
          let m = 0; for (let i = 0; i < n; i++) m = Math.max(m, Math.abs(dp[i])); if (m < bv) { bv = m; best.set(trial); }
        }
        Tn.set(best); }
      const [base, side] = res(Tn, dt, on, r); let err = 0; for (let i = 0; i < n; i++) err = Math.max(err, Math.abs(r[i])); err *= dt / (rho * dz * V.cp_liq);
      const [radt, ev, al, mt] = losses(Tn[n - 1], spt), Tp = spots(Tn[n - 1])[4]; let fs = 0, sk = 0, ft = 0, E = 0;
      for (let i = 0; i < n; i++) { const f = Math.min(Math.max(mf(Tn[i]), 0), 1); fs += f; sk += (1 - f) * dz; ft += f * Tn[i]; E += en(Tn[i]); }
      rows.push([t + dt, fs / n, sk, Tn[n - 1], Tp, radt * A, ev * A, base * A, side * A, al * A, mt * A, ft / Math.max(fs, 1e-9), on, err, rho * dz * A * E]);
      T = Tn; t += dt; }
    return rows; }
  const STEPS = [1.0, 0.5, 0.25];
  const KEYS = ["t", "melt", "skull", "T_top", "T_spot", "P_rad", "P_evap", "P_hearth", "P_side", "al_rate", "mass_rate", "T_liquid", "on", "residual", "energy"];
  function firstCrossing(t, x, level) { let i = x.findIndex(v => v >= level); if (i < 0) return Infinity; if (i === 0) return t[0];
    const i0 = i - 1, fr = Math.min(Math.max((level - x[i0]) / (x[i] > x[i0] ? x[i] - x[i0] : 1.0), 0), 1); return t[i0] + fr * (t[i] - t[i0]); }
  function predict(p, currents, tOn, volume, tEnd = 150.0, n = 32) { // design.predict (round 2)
    const V = D.const.V, a = D.dsn.arc, s = D.dsn.spread, [R, Hh] = button(volume), I = currents.map(Number), rf = Math.abs(p.r_tip - p.gap * Math.tan(p.tilt * PI / 180));
    const gq = (p.gap / 5e-3) ** a.gap_q, Q = I.map(x => x * a.q115 * (Math.max(x, 1.0) / 115.0) ** a.bq * gq * p.qa), sQ = Q.reduce((u, v) => u + v), sI = I.reduce((u, v) => u + v);
    const volts = Q.map((q, i) => q / Math.max(I[i], 1e-12) / p.eta), sw = p.width ?? 1, s1 = s.s1 * sw, land = s.w * captured2(R, rf, s1) + (1 - s.w) * captured2(R, rf, s.s2 * sw), qpk = Q.map(q => q * s.w / (2 * PI * s1 ** 2));
    const nS = I.filter(x => x > 0.5).length, rows = column(R, Hh, sQ * land, Math.max(...qpk), nS, s1, tOn, p, tEnd, n), H = { energy0: rows.E0 }; KEYS.forEach((k, j) => H[k] = rows.map(r => r[j]));
    const dt = H.t.map((x, i) => x - (i ? H.t[i - 1] : 0)), iOn = argmin(H.t.map(x => Math.abs(x - tOn))), at = k => H[k][iOn], mass = V.rho * volume, Tb = tBoil(p.pressure), wAl = D.dsn.WT_AL;
    const lost = Math.min(H.mass_rate.reduce((u, v, i) => u + v * dt[i], 0), mass), lostRaw = H.mass_rate.reduce((u, v, i) => u + v * dt[i], 0);
    const al = Math.min(H.al_rate.reduce((u, v, i) => u + v * dt[i], 0), Math.min(wAl * mass, lost)), hot = H.on.reduce((u, v) => u + v, 0) > 0, qq = Math.max(...qpk);
    const uM = qq > 0 ? Math.sqrt(Math.abs(V.dgamma_dT) * (qq + 1.0) * Math.sqrt((V.k_liq / (V.rho * V.cp_liq)) * (V.mu / V.rho)) / (V.mu * V.k_liq)) : 0;
    const tLiq = H.melt.reduce((u, v, i) => u + dt[i] * H.on[i] * v, 0), Lm = Math.max(at("melt") * volume ** (1 / 3), 1e-4), um = Math.max(uM, 1e-9);
    const tmix = uM > 0 ? 0.5 * Lm / um * Math.log(um * Lm / 5e-9) : Infinity, mixed = Math.min(Math.max(at("melt") * (1 - Math.exp(-tLiq / tmix)), 1e-3), 0.999);
    const i10 = argmin(H.t.map(x => Math.abs(x - (tOn + 10)))), i30 = argmin(H.t.map(x => Math.abs(x - (tOn + 30)))), tFull = firstCrossing(H.t, H.skull.map(x => -x), -D.dsn.FULL); // skull down to design.FULL (m)
    const ns = Math.max(nS, 1), sj = V.sigma_j, ring = sI / (2 * PI * Math.sqrt(sj ** 2 + 0.5 * rf ** 2 * (ns > 1))) * Math.sqrt(D.const.MU0 / V.rho), single = sI / ns / (2 * PI * sj) * Math.sqrt(D.const.MU0 / V.rho);
    const Ttr = Math.max(...H.T_top);
    const out = { melt: at("melt"), melt_max: Math.max(...H.melt), skull_min: Math.min(...H.skull), t_full: tFull, melts_fully: isFinite(tFull) ? 1 : 0, t_full_or_ton: isFinite(tFull) ? tFull : tOn, skull: at("skull"),
      T_top: Math.min(at("T_top"), Tb), T_spot: Math.min(at("T_spot"), Tb), superheat: at("melt") > 0.01 ? Math.max(at("T_liquid") - V.T_liq, 0) : 0,
      P_rad: at("P_rad"), P_evap: at("P_evap"), P_hearth: at("P_hearth"), P_side: at("P_side"), al_mg: al * 1e6, mass_mg: lost * 1e6,
      d_al_wt: 100 * (al - wAl * lost) / Math.max(mass - lost, 1e-12), loss_capped: lostRaw >= mass ? 1 : 0, u_M: hot ? uM : 0, t_mix: tmix, efolds: tLiq / tmix,
      flips: Math.log(0.01) / Math.log1p(-mixed) > D.dsn.FLIP_CAP ? Infinity : Math.log(0.01) / Math.log1p(-mixed), T_cool10: Math.min(H.T_top[i10], Tb), T_cool30: Math.min(H.T_top[i30], Tb), residual: Math.max(...H.residual), T_top_raw: Ttr,
      landed: sQ * land, capture: land, P_anode: sQ, volts: volts.reduce((u, v, i) => u + v * I[i], 0) / Math.max(sI, 1e-9), P_electrode: p.chi * sQ * (1 / p.eta - 1),
      q_peak: Math.max(...qpk), u_L: Math.max(ring, single), T_boil: Tb, hist: H, R, H: Hh, foot: rf };
    out.boils = Math.max(Ttr, out.T_spot) >= Tb - 1.5 ? 1 : 0; return out; }
  const argmin = a => a.reduce((b, v, i) => v < a[b] ? i : b, 0);
  function design(T, p) { // trilinear interpolation of the design-model table (data/design.json) in log current, log volume, arc time
    const g = T.grid, I = [p.I1, p.I2, p.I3, p.I4], Ie = I.reduce((a, b) => a + b) / 4, ax = [g.current.map(Math.log), g.volume.map(Math.log), g.t_on];
    const x = [Math.log(Math.max(Ie, 1e-6)), Math.log(p.volume), p.t_melt], w = ax.map((a, d) => { const v = Math.min(Math.max(x[d], a[0]), a[a.length - 1]);
      let i = 0; while (i < a.length - 2 && a[i + 1] < v) i++; return [i, (v - a[i]) / (a[i + 1] - a[i])]; });
    const outside = ax.some((a, d) => x[d] < a[0] - 1e-9 || x[d] > a[a.length - 1] + 1e-9);
    const at = (arr, q) => { let v = 0; for (let c = 0; c < 8; c++) { const ii = [0, 1, 2].map(d => w[d][0] + ((c >> d) & 1)), f = [0, 1, 2].reduce((m, d) => m * ((c >> d) & 1 ? w[d][1] : 1 - w[d][1]), 1);
      const y = arr[q][ii[0]][ii[1]][ii[2]]; v = f ? v + f * (Array.isArray(y) ? 0 : y) : v; } return v; };
    const wc = [w[0], w[1], [w[2][0], w[2][1] > 0.5 ? 1 : 0]], tNear = g.t_on[wc[2][0] + wc[2][1]]; // curves: nearest arc time, no blending of arc-off
    const curve = (arr, q) => arr[q][0][0][0].map((_, n) => { let v = 0; for (let c = 0; c < 8; c++) { const ii = [0, 1, 2].map(d => wc[d][0] + ((c >> d) & 1)), f = [0, 1, 2].reduce((m, d) => m * ((c >> d) & 1 ? wc[d][1] : 1 - wc[d][1]), 1); if (f) v += f * arr[q][ii[0]][ii[1]][ii[2]][n]; } return v; });
    const out = {}; for (const k in T.out) out[k] = [0, 1, 2].map(q => at(T.out[k], q));
    return { out, melt: [0, 1, 2].map(q => curve(T.curves.melt, q)), T_top: [0, 1, 2].map(q => curve(T.curves.T_top, q)), t: T.t, t_curve: tNear, outside, I_eq: Ie, unequal: Math.max(...I) - Math.min(...I) > 1 };
  }
  root.Twin = { energyCheck, designParams, predict, column, tBoil, captured2, i0e, design, init, gas, drop, captured, evaporation, dropBalance, reduced, instant, nominalOutputs, validate, si, nominal, interp };
})(typeof module !== "undefined" ? module.exports : window);
