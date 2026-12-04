/* Tier 1 of AlloyBot furnace model in the browser: a line-by-line port of web.reduced / web.instant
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
  function evaporation(T, film, p = 101325.0, species) { // metal.evaporation (Stefan flow through the film)
    const tab = species || D.const.VAPOUR, R = D.const.R_GAS, names = Object.keys(tab), n = names.length, pv = new Array(n), hk = new Array(n);
    let ps = 0;
    for (let i = 0; i < n; i++) { const [A, B, mm, act] = tab[names[i]]; pv[i] = act * 101325.0 * 10 ** (A + B / T); hk[i] = pv[i] * Math.sqrt(mm / (2 * PI * R * T)); ps += pv[i]; }
    if (film != null) {
      const Tg = 3000.0, g = 1e-4 * (Tg / 1000.0) ** 1.75 * 101325.0 / p / (R * Tg * film);
      const x = Math.min(Math.max(ps / p, 0), 1 - 1e-12), total = g * p * (x < 1e-6 ? x + 0.5 * x * x : -Math.log1p(-x));
      for (let i = 0; i < n; i++) { const inv = ps >= p ? 0 : ps / (total * pv[i] * tab[names[i]][2] + 1e-300); hk[i] = hk[i] / (1 + hk[i] * inv); }
    }
    let heat = 0; const out = {};
    for (let i = 0; i < n; i++) { const t = tab[names[i]]; heat += hk[i] * LN10 * R * Math.abs(t[1]) / t[2]; out[names[i]] = hk[i]; }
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
  function reduced(s, u) { // web.reduced
    const C = D.const, I = [s.I1, s.I2, s.I3, s.I4], Itot = I.reduce((a, b) => a + b), Imax = Math.max(...I), nact = I.filter(x => x > 0).length;
    const v = { ...C.V, ...(D.alloys[s.alloy] || {}) }; for (const k in u) if (k in C.V) v[k] = u[k]; v.emissivity = s.emissivity;
    const gc = gas(u.T_col), gj = gas(u.T_jet), E = Math.sqrt(4 * PI * gc.nec / gc.sigma), dr = drop(s.volume);
    const rf = Math.abs(s.r_tip - s.gap * Math.tan(s.tilt)), etaV = v.arc_efficiency * v.arc_voltage;
    const power = etaV * Itot * captured(dr.max_radius, rf, v.sigma_q), q = etaV * Imax / (2 * PI * v.sigma_q ** 2);
    const alpha = v.k_liq / (v.rho * v.cp_liq), nu = v.mu / v.rho;
    const uM = Math.sqrt(Math.abs(v.dgamma_dT) * q * Math.sqrt(alpha * nu) / (v.mu * v.k_liq));
    const aeff = Math.sqrt(v.sigma_j ** 2 + 0.5 * rf ** 2 * (nact > 1)), uL = Itot / (2 * PI * aeff) * Math.sqrt(C.MU0 / v.rho);
    const b = dropBalance(s.volume, power, s.h_contact, u.film, q, nact, v);
    const vap = { ...C.VAPOUR, Al: [...C.VAPOUR.Al.slice(0, 3), u.gamma_Al * C.X_Al] };
    const al = T => evaporation(T, u.film, s.pressure, vap)[0].Al, As = Math.min(nact * PI * v.sigma_q ** 2, b.free_area);
    const loss = al(b.T_peak) * As + al(b.T_bulk) * (b.free_area - As), mass = v.rho * s.volume;
    const pc = (Math.log(2) - 0.5) * C.MU0 * Imax * u.j_max / (2 * PI), um = Math.max(uL, uM), L = dr.contact_radius;
    const ac = I_ => Math.sqrt(I_ / (PI * u.j_max)), ring = (I_, n, R, a, am) => C.MU0 * I_ * I_ / (4 * PI) * ((Math.log(R / a) + 0.25) / n + Math.log(am / R) - 0.25 - Math.log(n) / n);
    return { E_col: E, a_col: Math.sqrt(Imax / (PI * gc.sigma * E)), p_pinch: pc, u_jet: Math.sqrt(2 * pc / gj.rho), P_anode: power, P_rad: b.P_rad, P_hearth: b.P_hearth, F_four: ring(Itot, nact, Math.max(rf, ac(Imax)), ac(Imax), C.A_MERGED),
      F_one: ring(Itot, 1, ac(Itot), ac(Itot), C.A_MERGED), u_L_one: Itot / (2 * PI * v.sigma_j) * Math.sqrt(C.MU0 / v.rho),
      q_peak: q, u_L: uL, u_M: uM, dT_spot: q / v.k_liq * Math.sqrt(alpha * v.sigma_q / uM), skull: b.skull, melt_fraction: b.melt_fraction, T_bulk: b.T_bulk,
      T_peak: b.T_peak, al_loss: loss, al_loss_wt: loss * s.t_melt / mass, t_melt_min: mass * (v.cp_sol * (v.T_sol - v.T_water) + v.latent) * b.melt_fraction / power,
      t_mix: 0.5 * L / um * Math.log(um * L / 5e-9), boils: b.boils, r_foot: rf, R_drop: dr.max_radius, H_drop: dr.height, R_contact: L };
  }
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
    const s = si(p), f0 = reduced(s, u0), dev = {};
    for (const k in D.outputs) dev[k] = [];
    for (const name in D.unknown) for (const x of (ranges[name] || [D.unknown[name].lo, D.unknown[name].hi])) {
      const f = reduced(s, { ...u0, [name]: x }); for (const k in D.outputs) dev[k].push([name, f[k] - f0[k]]); }
    for (const name in pin) for (const x of pin[name]) {
      const f = reduced(si({ ...p, [name]: x }), u0); for (const k in D.outputs) dev[k].push([name, f[k] - f0[k]]); }
    const out = {};
    for (const k in D.outputs) { const o = D.outputs[k], sc = o.scale;
      const up = Math.sqrt(dev[k].reduce((a, [, d]) => a + Math.max(d, 0) ** 2, 0)), dn = Math.sqrt(dev[k].reduce((a, [, d]) => a + Math.min(d, 0) ** 2, 0));
      const top = k === "melt_fraction" ? 1 : Infinity, dr = {};
      for (const [n, d] of dev[k]) dr[n] = Math.max(dr[n] || 0, Math.abs(d) * sc);
      out[k] = { value: f0[k] * sc, lo: Math.max(f0[k] - dn, 0) * sc, hi: Math.min(f0[k] + up, top) * sc,
        drivers: Object.entries(dr).filter(([, d]) => d > 0).sort((a, b) => b[1] - a[1]).slice(0, 6) }; }
    return { outputs: out, boils: f0.boils, geometry: f0 };
  }
  function nominalOutputs(p, u = nominal()) { const f = reduced(si(p), u), o = {}; for (const k in D.outputs) o[k] = f[k] * D.outputs[k].scale; return o; }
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
  root.Twin = { design, init, gas, drop, captured, evaporation, dropBalance, reduced, instant, nominalOutputs, validate, si, nominal, interp };
})(typeof module !== "undefined" ? module.exports : window);
