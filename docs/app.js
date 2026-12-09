/* Cloud Sounding Viewer - front end (no dependencies).
 * Reads data/index.json + data/runs/<run>/<STN>.json produced by the Python back end.
 */
(function () {
  'use strict';

  // ------------------------------------------------------------------ utilities
  const $ = (s, r) => (r || document).querySelector(s);
  const SVGNS = 'http://www.w3.org/2000/svg';
  function el(tag, attrs, parent) {
    const e = document.createElementNS(SVGNS, tag);
    for (const k in (attrs || {})) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }
  function h(tag, props, ...kids) {
    const e = document.createElement(tag);
    for (const k in (props || {})) {
      if (k === 'class') e.className = props[k];
      else if (k === 'text') e.textContent = props[k];
      else if (k.startsWith('on')) e.addEventListener(k.slice(2), props[k]);
      else e.setAttribute(k, props[k]);
    }
    kids.forEach(c => c != null && e.append(c));
    return e;
  }
  const km = m => (m / 1000).toFixed(1);
  const ft = m => Math.round(m * 3.28084 / 100) * 100;
  const kft = m => (m * 3.28084 / 1000).toFixed(1);
  const cToF = c => c * 9 / 5 + 32;
  const pct = x => Math.round(x * 100) + '%';
  const MIN_SHOW_PCT = 10;     // cloud types below this likelihood (AM and PM) are not listed in the gallery
  const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
  const rng = seed => () => { seed = (seed * 1664525 + 1013904223) % 4294967296; return seed / 4294967296; };

  // ------------------------------------------------------------------ theme (light by default, remembered per browser)
  // CSS handles the page itself; these palettes colour the SVG drawings, which are rebuilt when the theme changes.
  const PALS = {
    dark:  { plot: '#0a0f14', iso: '#ffffff14', isoCold: '#9ecae133', iso0: '#6baed6', isobar: '#ffffff22', dry: '#fdae6b24', moist: '#74c47633',
             mix: '#9ecae133', frame: '#3b4a5a', text: '#94a3b2', zeroTxt: '#6baed6', lblBg: '#0a0f14', lblOp: .82, lblTxt: '#e8eef4', barb: '#cfd8e0',
             cross: '#ffffffaa', dot: '#fff', grid: '#ffffff1c', rhBg: '#0a0f14', rhOp: .78, rhLine: '#9ecae1', warn: '#fec44f', hit: '#a1d99b', miss: '#fdae6b',
             t: '#e41a1c', td: '#4daf4a', parcel: '#e78ac3', ground: '#2f5a3766', groundLn: '#7fb98a' },
    light: { plot: '#f7f9fb', iso: '#0000001a', isoCold: '#3182bd55', iso0: '#2b7bb9', isobar: '#00000030', dry: '#e6550d40', moist: '#2e8b3a55',
             mix: '#3182bd55', frame: '#8c9bab', text: '#4d5d6f', zeroTxt: '#2b7bb9', lblBg: '#ffffff', lblOp: .92, lblTxt: '#14202b', barb: '#2f3d4b',
             cross: '#000000b0', dot: '#000', grid: '#0000002a', rhBg: '#ffffff', rhOp: .86, rhLine: '#2b7bb9', warn: '#b7791f', hit: '#2e8b3a', miss: '#d9480f',
             t: '#d7191c', td: '#238b2d', parcel: '#c2379f', ground: '#5a8f6a40', groundLn: '#3d7a50' }
  };
  const THEME_KEY = 'csv-theme';
  let P = PALS.light;
  function savedTheme() { try { const t = localStorage.getItem(THEME_KEY); if (t === 'dark' || t === 'light') return t; } catch (e) { /* storage blocked */ } return 'light'; }
  function applyTheme(t, persist) {
    document.documentElement.setAttribute('data-theme', t); P = PALS[t];
    const b = $('#themeBtn'); if (b) { b.textContent = t === 'light' ? '\u263E Dark mode' : '\u2600 Light mode'; b.setAttribute('aria-pressed', String(t === 'dark')); }
    const m = document.querySelector('meta[name="theme-color"]'); if (m) m.setAttribute('content', t === 'light' ? '#eef2f6' : '#0e1318');
    if (persist) { try { localStorage.setItem(THEME_KEY, t); } catch (e) { /* ignore */ } }
  }

  const state = { index: null, catalog: null, cat: {}, var: {}, vs: {}, fam: {}, stn: null, run: null, data: null,
                  k: 0, mode: 'am', sel: null, credits: {}, hl: null, obsSel: null };

  // ------------------------------------------------------------------ thermo (display only)
  const KAPPA = 0.2854, EPS = 0.62197, RD = 287.04, CP = 1005.7, LV0 = 2.501e6;
  const esw = T => 6.1094 * Math.exp(17.625 * T / (T + 243.04));
  function dTdp(p, T) {
    const t = T + 273.15, es = esw(T), rs = EPS * es / (p - es), lv = LV0 - 2370 * T;
    return (RD * t + lv * rs) / (p * (CP + lv * lv * rs * EPS / (RD * t * t)));
  }
  function moistCurve(T0, p0, pEnd, dp) {
    const pts = [[p0, T0]]; let p = p0, T = T0;
    while (p - dp >= pEnd - 1e-9) {
      const hh = -dp;
      const k1 = dTdp(p, T), k2 = dTdp(p + hh / 2, T + hh / 2 * k1), k3 = dTdp(p + hh / 2, T + hh / 2 * k2), k4 = dTdp(p + hh, T + hh * k3);
      T += hh / 6 * (k1 + 2 * k2 + 2 * k3 + k4); p += hh; pts.push([p, T]);
    }
    return pts;
  }

  // ------------------------------------------------------------------ data loading
  async function getJSON(url) {
    const r = await fetch(url, { cache: 'no-cache' });
    if (!r.ok) throw new Error(url + ' -> HTTP ' + r.status);
    return r.json();
  }
  function hashParams() {
    const o = {}; (location.hash || '').replace(/^#/, '').split('&').forEach(kv => { const [a, b] = kv.split('='); if (a) o[a] = decodeURIComponent(b || ''); });
    return o;
  }
  function writeHash() {
    const p = ['stn=' + state.stn, 'run=' + state.run, 'k=' + state.k, 'view=' + state.mode];
    history.replaceState(null, '', '#' + p.join('&'));
  }

  async function init() {
    applyTheme(savedTheme(), false);
    $('#themeBtn').addEventListener('click', () => { applyTheme(document.documentElement.getAttribute('data-theme') === 'light' ? 'dark' : 'light', true); if (state.data) renderAll(true); });
    try {
      const [index, catalog] = await Promise.all([getJSON('data/index.json'), getJSON('clouds.json')]);
      state.index = index; state.catalog = catalog;
      catalog.clouds.forEach(c => state.cat[c.id] = c);
      (catalog.varieties || []).forEach(c => state.var[c.id] = c);
      state.fam = catalog.families;
      getJSON('data/cloud_credits.json').then(c => { state.credits = c; if (state.data) renderCards(); }).catch(() => {});
    } catch (e) { return fatal('Could not load data: ' + e.message); }
    const hp = hashParams();
    const stns = Object.keys(state.index.stations);
    if (!stns.length) return fatal('No soundings have been archived yet. Run the update workflow (or python -m cloudsonde.fetch).');
    $('#selStation').replaceChildren(...stns.map(s => h('option', { value: s, text: `${s} - ${state.index.stations[s].name}` })));
    state.stn = stns.includes(hp.stn) ? hp.stn : (stns.includes(state.index.default_station) ? state.index.default_station : stns[0]);
    state.mode = hp.view === 'pm' ? 'pm' : 'am';
    $('#tabAm').classList.toggle('on', state.mode === 'am'); $('#tabPm').classList.toggle('on', state.mode === 'pm');
    await selectStation(state.stn, hp.run, hp.k != null ? +hp.k : null);
    $('#selStation').addEventListener('change', e => selectStation(e.target.value));
    $('#selRun').addEventListener('change', e => loadRun(e.target.value));
    $('#tabAm').addEventListener('click', () => setMode('am'));
    $('#tabPm').addEventListener('click', () => setMode('pm'));
    $('#tmax').addEventListener('input', e => { state.k = +e.target.value; renderAll(true); });
    window.addEventListener('hashchange', () => {
      const q = hashParams(); if (!q.stn || !state.index.stations[q.stn]) return;
      state.mode = q.view === 'pm' ? 'pm' : 'am'; $('#tabAm').classList.toggle('on', state.mode === 'am'); $('#tabPm').classList.toggle('on', state.mode === 'pm');
      if (q.stn !== state.stn) selectStation(q.stn, q.run, q.k != null ? +q.k : null);
      else if (q.run && q.run !== state.run) loadRun(q.run, q.k != null ? +q.k : null);
      else { if (q.k != null && !isNaN(+q.k)) { state.k = clamp(+q.k, 0, state.data.scenarios.length - 1); $('#tmax').value = state.k; } renderAll(true); }
    });
    $('#tmaxReset').addEventListener('click', () => { state.k = state.data.meta.default_scenario; $('#tmax').value = state.k; renderAll(true); });
  }
  function fatal(msg) {
    $('#headline').textContent = msg;
    return null;
  }
  async function selectStation(stn, run, k) {
    state.stn = stn; $('#selStation').value = stn;
    const runs = state.index.stations[stn].runs;
    $('#selRun').replaceChildren(...runs.map(r => h('option', { value: r, text: `${r.slice(0, 4)}-${r.slice(4, 6)}-${r.slice(6, 8)} ${r.slice(8)}Z` })));
    await loadRun(runs.includes(run) ? run : runs[0], k);
  }
  async function loadRun(run, k) {
    state.run = run; $('#selRun').value = run;
    try { state.data = await getJSON(`data/runs/${run}/${state.stn}.json`); }
    catch (e) { return fatal('Could not load sounding: ' + e.message); }
    const n = state.data.scenarios.length;
    state.k = clamp(k != null && !isNaN(k) ? k : state.data.meta.default_scenario, 0, n - 1);
    const t = $('#tmax'); t.max = n - 1; t.value = state.k;
    state.sel = null; state.hl = null; state.obsSel = null;
    renderAll(false);
  }
  function setMode(m) {
    state.mode = m;
    $('#tabAm').classList.toggle('on', m === 'am'); $('#tabPm').classList.toggle('on', m === 'pm');
    $('#tabAm').setAttribute('aria-selected', m === 'am'); $('#tabPm').setAttribute('aria-selected', m === 'pm');
    renderAll(true);
  }

  // ------------------------------------------------------------------ accessors
  const scen = () => state.data.scenarios[state.mode === 'am' ? 0 : state.k];
  const layers = () => state.data.layers;
  function famColor(f) { return (state.fam[f] || {}).color || '#999'; }
  function topGenus(L) {
    let best = null, bw = -1;
    for (const g in L.genera) if (L.genera[g] > bw) { bw = L.genera[g]; best = g; }
    return best;
  }
  // ---- species / varieties / features (tags come from the back end; older archived records have none)
  const NOTABLE = .4;                                      // at or above this a tag is named in labels ("possibly ...")
  const LABEL_SKIP = new Set(['opacus', 'translucidus']);
  const cap1 = s => s ? s.charAt(0).toUpperCase() + s.slice(1) : s;
  function wrapText(str, n) { // greedy word wrap
    const out = []; let cur = '';
    str.split(' ').forEach(w => { if (cur && (cur + ' ' + w).length > n) { out.push(cur); cur = w; } else cur = cur ? cur + ' ' + w : w; });
    if (cur) out.push(cur); return out;
  }
  const union = a => 1 - a.reduce((q, x) => q * (1 - clamp(x, 0, 1)), 1);
  const tagsOf = (L, gid) => (L.tags || []).filter(t => t.genus === gid && !t.default);
  function layerLabel(L) { const g = topGenus(L); return L.label || (state.cat[g] || {}).name || g; }
  function varStats() { // tag id -> { am[], pm[], amP, pmP, items[] } using the same AM / PM definitions as the genus cards
    const d = state.data, pmS = d.scenarios[state.k], out = {};
    const add = (t, a, p, where) => { const o = out[t.id] || (out[t.id] = { am: [], pm: [], items: [] }); if (a) o.am.push(a); if (p) o.pm.push(p); o.items.push(Object.assign({ t, p: Math.max(a, p) }, where)); };
    layers().forEach((L, i) => (L.tags || []).forEach(t => {
      if (t.default) return;
      const wt = (L.genera[t.genus] || 0) * (L.prob || 0) * t.score; if (wt <= 0) return;
      add(t, wt, wt * (L.persistence || 1), { z0: L.base_agl, z1: L.top_agl, i, gid: t.genus });
    }));
    const c = pmS.cloud;
    if (c && c.tags) c.tags.forEach(t => { const e = pmS.genera[t.genus]; if (e) add(t, 0, e.p * t.score, { z0: c.base_agl, z1: c.top_agl, i: -1, gid: t.genus, conv: true }); });
    for (const id in out) { out[id].amP = union(out[id].am); out[id].pmP = union(out[id].pm); out[id].items.sort((a, b) => b.p - a.p); }
    return out;
  }
  function interp1(xs, ys, x) { // xs ascending
    if (x <= xs[0]) return ys[0]; if (x >= xs[xs.length - 1]) return ys[ys.length - 1];
    let i = 1; while (xs[i] < x) i++;
    const a = ys[i - 1], b = ys[i];
    if (a == null || b == null) return null;
    return a + (b - a) * (x - xs[i - 1]) / (xs[i] - xs[i - 1]);
  }
  function profileAt(p) { // by ln(p)
    const S = state.data.sounding, xs = S.p.map(v => -Math.log(v)), x = -Math.log(p), o = { p };
    for (const k of ['z_agl', 't', 'td', 'rh_w', 'rh_i', 'rh_eff', 'wdir', 'wspd']) o[k] = interp1(xs, S[k], x);
    return o;
  }
  function pAtZ(zAgl) { // pressure at a height AGL
    const S = state.data.sounding;
    const lnp = interp1(S.z_agl, S.p.map(Math.log), zAgl);
    return Math.exp(lnp);
  }

  // ------------------------------------------------------------------ SKEW-T
  const SK = { W: 700, H: 760, L: 52, T: 14, PW: 520, PH: 668, pBot: 1050, pTop: 150, tMin: -40, sx: 6.4, skew: 0.85 };
  const yOf = p => SK.T + SK.PH * Math.log(p / SK.pTop) / Math.log(SK.pBot / SK.pTop);
  const xOf = (T, p) => SK.L + (T - SK.tMin) * SK.sx + (SK.T + SK.PH - yOf(p)) * SK.skew;
  const pOfY = y => SK.pTop * Math.exp((y - SK.T) / SK.PH * Math.log(SK.pBot / SK.pTop));
  const path = pts => pts.map((q, i) => (i ? 'L' : 'M') + q[0].toFixed(1) + ' ' + q[1].toFixed(1)).join('');

  function fitSkew() { // choose tMin (5 degC steps) so the T/Td/parcel curves are centred in the plot
    const S = state.data.sounding, sc = scen(); let lo = 1e9, hi = -1e9;
    const upd = (T, p) => { if (T == null || p < 180) return; const x = T * SK.sx + (SK.T + SK.PH - yOf(p)) * SK.skew; lo = Math.min(lo, x); hi = Math.max(hi, x); };
    S.p.forEach((p, i) => { upd(S.t[i], p); upd(S.td[i], p); });
    state.data.parcel_p.forEach((p, i) => upd(sc.parcel_t[i], p));
    const margin = Math.max((SK.PW - (hi - lo)) / 2, 18);
    SK.tMin = Math.round((lo - margin) / SK.sx / 5) * 5;
  }
  function drawSkew() {
    const d = state.data, S = d.sounding, svg = $('#skew');
    fitSkew();
    svg.replaceChildren();
    const defs = el('defs', {}, svg);
    const cp = el('clipPath', { id: 'plotclip' }, defs); el('rect', { x: SK.L, y: SK.T, width: SK.PW, height: SK.PH }, cp);
    el('rect', { x: SK.L, y: SK.T, width: SK.PW, height: SK.PH, fill: P.plot }, svg);
    const g = el('g', { 'clip-path': 'url(#plotclip)' }, svg);
    const ySfc = yOf(S.p[0]);      // the surface: the sky column puts its ground line at exactly this height
    if (ySfc < SK.T + SK.PH) el('rect', { x: SK.L, y: ySfc, width: SK.PW, height: SK.T + SK.PH - ySfc, fill: P.ground }, g);
    const grid = el('g', { fill: 'none', 'stroke-width': 1 }, g);

    // isotherms
    for (let T = -140; T <= 50; T += 10) {
      const hot = T === 0, cold = T === -20 || T === -40;
      el('path', { d: path([[xOf(T, SK.pBot), yOf(SK.pBot)], [xOf(T, SK.pTop), yOf(SK.pTop)]]),
        stroke: hot ? P.iso0 : cold ? P.isoCold : P.iso, 'stroke-width': hot ? 1.6 : 1, 'stroke-dasharray': hot ? '' : '' }, grid);
    }
    // isobars
    for (const p of [1000, 900, 800, 700, 600, 500, 400, 300, 200, 150]) el('path', { d: path([[SK.L, yOf(p)], [SK.L + SK.PW, yOf(p)]]), stroke: P.isobar }, grid);
    // dry adiabats
    for (let th = -40; th <= 200; th += 10) {
      const pts = []; for (let p = SK.pBot; p >= SK.pTop; p -= 25) { const T = (th + 273.15) * Math.pow(p / 1000, KAPPA) - 273.15; pts.push([xOf(T, p), yOf(p)]); }
      el('path', { d: path(pts), stroke: P.dry, 'stroke-width': 1 }, grid);
    }
    // moist adiabats
    for (let T0 = -24; T0 <= 36; T0 += 4) {
      const pts = moistCurve(T0, 1000, SK.pTop, 25).map(([p, T]) => [xOf(T, p), yOf(p)]);
      el('path', { d: path(pts), stroke: P.moist, 'stroke-width': 1, 'stroke-dasharray': '3 3' }, grid);
    }
    // mixing ratio lines
    for (const w of [1, 2, 4, 8, 16, 24]) {
      const pts = []; for (let p = SK.pBot; p >= 600; p -= 50) { const e = p * w / (622 + w), l = Math.log(e / 6.1094); const Td = 243.04 * l / (17.625 - l); pts.push([xOf(Td, p), yOf(p)]); }
      el('path', { d: path(pts), stroke: P.mix, 'stroke-width': 1, 'stroke-dasharray': '1 4' }, grid);
    }

    // cloud layer bands (observed)
    const bands = el('g', {}, g);
    const pm = state.mode === 'pm';
    layers().forEach((L, i) => {
      const y0 = yOf(L.p_top), y1 = yOf(L.p_base), col = famColor(L.family), on = state.hl === i;
      const r = el('rect', { x: SK.L, y: y0, width: SK.PW, height: Math.max(y1 - y0, 3), fill: col, 'fill-opacity': on ? .36 : .17, stroke: col, 'stroke-opacity': on ? 1 : .55, 'stroke-width': on ? 1.5 : .8 }, bands);
      r.classList.add(pm ? 'dim' : 'x'); if (pm) r.style.opacity = .7;
    });
    // convective cloud band (afternoon scenario)
    const sc = scen();
    if (sc.cloud && sc.cloud.prob >= .2) {
      const pb = pAtZ(sc.cloud.base_agl), pt = pAtZ(Math.min(sc.cloud.top_agl, S.z_agl[S.z_agl.length - 1]));
      el('rect', { x: SK.L, y: yOf(pt), width: SK.PW, height: Math.max(yOf(pb) - yOf(pt), 3), fill: famColor('convective'), 'fill-opacity': .14 * (.4 + sc.cloud.prob),
        stroke: famColor('convective'), 'stroke-dasharray': '5 3', 'stroke-opacity': .9 }, bands);
    }

    // profiles
    const segs = (arr, col, w) => {
      let cur = [];
      const flush = () => { if (cur.length > 1) el('path', { d: path(cur), fill: 'none', stroke: col, 'stroke-width': w, 'stroke-linejoin': 'round' }, g); cur = []; };
      arr.forEach((v, i) => { if (v == null) flush(); else cur.push([xOf(v, S.p[i]), yOf(S.p[i])]); });
      flush();
    };
    segs(S.td, P.td, 2.6); segs(S.t, P.t, 2.6);

    // parcel
    const pp = d.parcel_p, pt = sc.parcel_t;
    el('path', { d: path(pp.map((p, i) => [xOf(pt[i], p), yOf(p)])), fill: 'none', stroke: P.parcel, 'stroke-width': 1.9, 'stroke-dasharray': '6 4' }, g);

    // frame and labels
    el('rect', { x: SK.L, y: SK.T, width: SK.PW, height: SK.PH, fill: 'none', stroke: P.frame }, svg);
    for (const p of [1000, 900, 800, 700, 600, 500, 400, 300, 200]) el('text', { x: SK.L - 6, y: yOf(p) + 4, 'text-anchor': 'end', 'font-size': 11, fill: P.text }, svg).textContent = p;
    for (let T = -120; T <= 60; T += 10) {
      const x = xOf(T, SK.pBot); if (x < SK.L + 4 || x > SK.L + SK.PW - 4) continue;
      el('text', { x, y: SK.T + SK.PH + 14, 'text-anchor': 'middle', 'font-size': 11, fill: T === 0 ? P.zeroTxt : P.text }, svg).textContent = T;
    }
    el('text', { x: SK.L + SK.PW / 2, y: SK.H - 6, 'text-anchor': 'middle', 'font-size': 11, fill: P.text }, svg).textContent = 'Temperature (°C) at 1050 hPa  |  pressure (hPa)';
    el('path', { d: path([[SK.L, ySfc], [SK.L + SK.PW, ySfc]]), stroke: P.groundLn, 'stroke-width': 1.4 }, svg);
    el('text', { x: SK.L + 4, y: ySfc - 4, 'font-size': 9.5, fill: P.groundLn }, svg).textContent = `ground ${Math.round(S.p[0])} hPa`;
    // height ticks (AGL, km) on the left of the pressure labels would clash, so put them on the right edge
    for (const zk of [1, 2, 3, 4, 6, 8, 10, 12]) {
      const p = pAtZ(zk * 1000); if (!(p >= SK.pTop)) continue;
      const y = yOf(p);
      el('path', { d: path([[SK.L + SK.PW - 6, y], [SK.L + SK.PW, y]]), stroke: P.text }, svg);
      el('text', { x: SK.L + SK.PW - 9, y: y + 3.5, 'text-anchor': 'end', 'font-size': 10, fill: P.text }, svg).textContent = zk + ' km';
    }

    // METAR cloud bases at their pressure level (right of the plot, between the km ticks and the wind barbs)
    obsTicks().forEach(({ s: st, l }) => {
      if (!(l.p >= SK.pTop && l.p <= SK.pBot)) return;
      obsTick(svg, SK.L + SK.PW + 2, yOf(l.p), st, l);
    });

    // layer labels
    const lab = el('g', {}, svg); let lastY = -99;
    layers().slice().sort((a, b) => yOf(a.p_base) - yOf(b.p_base)).reverse().forEach(L => {
      const gid = topGenus(L), c = state.cat[gid]; if (!c) return;
      const ymid = (yOf(L.p_top) + yOf(L.p_base)) / 2; let y = ymid; if (Math.abs(y - lastY) < 14) y = lastY - 14; lastY = y;
      const txt = `${cap1(layerLabel(L))} ${km(L.base_agl)}-${km(L.top_agl)} km`;
      el('rect', { x: SK.L + 6, y: y - 9, width: txt.length * 5.9 + 10, height: 15, rx: 3, fill: P.lblBg, 'fill-opacity': P.lblOp, stroke: famColor(L.family), 'stroke-opacity': .7 }, lab);
      el('text', { x: SK.L + 11, y: y + 2.5, 'font-size': 10.5, fill: P.lblTxt }, lab).textContent = txt;
    });

    // wind barbs
    const wx = SK.L + SK.PW + 56;
    el('text', { x: wx, y: SK.T + 8, 'text-anchor': 'middle', 'font-size': 10, fill: P.text }, svg).textContent = 'kt';
    for (let p = 1000; p >= 200; p -= 50) {
      const o = profileAt(p); if (o.wspd == null || o.wdir == null) continue;
      barb(svg, wx, yOf(p), o.wdir, o.wspd);
    }

    // crosshair layer (updated on hover)
    const ch = el('g', { id: 'xh', style: 'pointer-events:none' }, svg);
    el('path', { id: 'xhLine', stroke: P.cross, 'stroke-width': 1, 'stroke-dasharray': '4 3', d: '' }, ch);
    el('circle', { id: 'xhT', r: 4, fill: P.t, stroke: P.dot, 'stroke-width': 1, display: 'none' }, ch);
    el('circle', { id: 'xhTd', r: 4, fill: P.td, stroke: P.dot, 'stroke-width': 1, display: 'none' }, ch);
    const hit = el('rect', { x: SK.L, y: SK.T, width: SK.PW, height: SK.PH, fill: 'transparent' }, svg);
    hit.addEventListener('mousemove', ev => hover(ev, svg));
    hit.addEventListener('mouseleave', () => { $('#xhLine').setAttribute('d', ''); $('#xhT').setAttribute('display', 'none'); $('#xhTd').setAttribute('display', 'none'); $('#readout').textContent = 'Hover the diagram to interrogate the sounding.'; });
  }

  function barb(svg, x, y, dir, spd) {
    const s = Math.round(spd / 5) * 5, L = 30, a = dir * Math.PI / 180, sx = Math.sin(a), sy = -Math.cos(a), px = -sy, py = sx;
    const g = el('g', { stroke: P.barb, 'stroke-width': 1.3, fill: 'none' }, svg);
    if (s < 5) { el('circle', { cx: x, cy: y, r: 3.5 }, g); return; }
    el('path', { d: `M${x} ${y}L${x + sx * L} ${y + sy * L}` }, g);
    let rem = s, cur = L;
    while (rem >= 50) { const x0 = x + sx * cur, y0 = y + sy * cur, x1 = x + sx * (cur - 6), y1 = y + sy * (cur - 6);
      el('path', { d: `M${x0} ${y0}L${x0 + px * 11} ${y0 + py * 11}L${x1} ${y1}Z`, fill: P.barb }, g); cur -= 8; rem -= 50; }
    while (rem >= 10) { const x0 = x + sx * cur, y0 = y + sy * cur; el('path', { d: `M${x0} ${y0}L${x0 + px * 11 - sx * 4} ${y0 + py * 11 - sy * 4}` }, g); cur -= 4.5; rem -= 10; }
    if (rem >= 5) { if (cur === L) cur -= 4.5; const x0 = x + sx * cur, y0 = y + sy * cur; el('path', { d: `M${x0} ${y0}L${x0 + px * 6 - sx * 2} ${y0 + py * 6 - sy * 2}` }, g); }
  }

  function hover(ev, svg) {
    const pt = svg.createSVGPoint(); pt.x = ev.clientX; pt.y = ev.clientY;
    const q = pt.matrixTransform(svg.getScreenCTM().inverse());
    const p = clamp(pOfY(q.y), 100.5, state.data.sounding.p[0]);
    const o = profileAt(p), y = yOf(p);
    $('#xhLine').setAttribute('d', path([[SK.L, y], [SK.L + SK.PW, y]]));
    const tC = $('#xhT'), tdC = $('#xhTd');
    if (o.t != null) { tC.setAttribute('cx', xOf(o.t, p)); tC.setAttribute('cy', y); tC.removeAttribute('display'); }
    if (o.td != null) { tdC.setAttribute('cx', xOf(o.td, p)); tdC.setAttribute('cy', y); tdC.removeAttribute('display'); } else tdC.setAttribute('display', 'none');
    let inL = '';
    layers().forEach(L => { if (o.z_agl >= L.base_agl - 25 && o.z_agl <= L.top_agl + 25) inL = ' | in ' + (state.cat[topGenus(L)] || {}).name; });
    const f = (v, n) => v == null ? '--' : v.toFixed(n);
    $('#readout').innerHTML = `<b>${Math.round(p)}</b> hPa  <b>${km(o.z_agl)}</b> km AGL (${kft(o.z_agl)} kft)  T <b>${f(o.t, 1)}</b>  Td <b>${f(o.td, 1)}</b> &deg;C<br>` +
      `RHw <b>${f(o.rh_w, 0)}</b>%  RHi <b>${f(o.rh_i, 0)}</b>%  wind <b>${o.wdir == null ? '--' : Math.round(o.wdir)}&deg;/${o.wspd == null ? '--' : Math.round(o.wspd)}</b> kt${inL}`;
  }

  // ------------------------------------------------------------------ cloud glyphs (shared by column and card fallbacks)
  // Each draws into <g>, within box x0..x1, from yb (base, larger y) up to yt (top).
  function puff(g, cx, cy, r, fill, op) { el('circle', { cx, cy, r, fill, 'fill-opacity': op }, g); }
  function cloudFill(dark) { return dark ? '#7d8791' : '#f2f6fa'; }

  function glyph(g, kind, x0, x1, yb, yt, cover, op, seed) {
    const R = rng(seed || 7), w = x1 - x0, ht = Math.max(yb - yt, 6);
    const white = '#f2f6fa', grey = '#aab4be', dark = '#6b7580';
    const n = Math.max(1, Math.round(1 + cover * 4));
    switch (kind) {
      case 'fog': {
        el('rect', { x: x0, y: yt, width: w, height: ht, fill: '#dfe7ee', 'fill-opacity': .55 * op }, g);
        for (let i = 0; i < 5; i++) el('ellipse', { cx: x0 + R() * w, cy: yt + R() * ht, rx: w * .25, ry: 5, fill: '#fff', 'fill-opacity': .25 * op }, g);
        break; }
      case 'sheet': case 'sheet-high': case 'deep': {
        const col = kind === 'deep' ? dark : kind === 'sheet-high' ? '#e8eef6' : grey;
        el('rect', { x: x0, y: yt, width: w, height: Math.max(ht, 10), rx: Math.min(ht / 2, 12), fill: col, 'fill-opacity': (kind === 'sheet-high' ? .42 : .75) * op * (.55 + .45 * cover) }, g);
        for (let i = 0; i < 6; i++) el('path', { d: `M${x0 + R() * w * .6} ${yt + 3 + R() * (ht - 6)}h${w * (.25 + R() * .3)}`, stroke: '#fff', 'stroke-opacity': .25 * op, 'stroke-width': 1.2 }, g);
        if (kind === 'deep') for (let i = 0; i < 26; i++) { const x = x0 + R() * w; el('path', { d: `M${x} ${yb + 4}l-3 ${24 + R() * 34}`, stroke: '#cfe0ef', 'stroke-opacity': .35 * op, 'stroke-width': 1 }, g); }
        break; }
      case 'puffs': {
        const rows = ht > 26 ? 2 : 1, r0 = clamp(ht / (rows * 1.6), 5, 15);
        for (let r = 0; r < rows; r++) for (let i = 0; i < n * 2; i++) {
          const cx = x0 + (i + .3 + R() * .4) * w / (n * 2), cy = yb - r * r0 * 1.2 - R() * 3, rr = r0 * (.7 + R() * .5);
          puff(g, cx, cy - rr * .35, rr, r ? white : '#dfe7ee', .9 * op); puff(g, cx + rr * .6, cy, rr * .75, white, .9 * op); }
        break; }
      case 'grain': {
        for (let i = 0; i < 18 + n * 12; i++) puff(g, x0 + R() * w, yt + R() * ht, 1.7 + R() * 1.2, '#fff', .7 * op);
        break; }
      case 'turrets': {
        for (let i = 0; i < n * 2; i++) { const cx = x0 + (i + .5) * w / (n * 2), hh = clamp(ht, 10, 26) * (.6 + R() * .6);
          el('rect', { x: cx - 6, y: yb - hh, width: 12, height: hh, rx: 4, fill: white, 'fill-opacity': .9 * op }, g);
          puff(g, cx, yb - hh, 6.5, white, .9 * op); }
        el('rect', { x: x0 + 4, y: yb - 5, width: w - 8, height: 6, rx: 3, fill: grey, 'fill-opacity': .8 * op }, g);
        break; }
      case 'cu-small': case 'cu-mid': case 'cu-tall': case 'cb': {
        const tall = kind === 'cu-tall' || kind === 'cb';
        const nn = tall ? Math.max(1, Math.round(cover * 2) || 1) : n;
        for (let i = 0; i < nn; i++) {
          const cx = x0 + (i + .5) * w / nn + (R() - .5) * 6, tw = Math.min(w / nn * .9, tall ? 50 : 42);
          const rows = Math.max(2, Math.min(10, Math.round(ht / (tw * .3))));
          for (let r = 0; r < rows; r++) {
            const f = r / (rows - 1), wf = tw * (1 - (tall ? .6 : .45) * f), cnt = Math.max(1, Math.round(wf / (tw * .3))), rr = wf / cnt * .62;
            const cy = yb - rr * .7 - f * Math.max(ht - rr * 1.7, 0), shade = f > .55 ? '#ffffff' : f > .25 ? '#e6edf3' : '#cfd8e0';
            for (let j = 0; j < cnt; j++) puff(g, cx - wf / 2 + (j + .5) * wf / cnt + (R() - .5) * 2, cy + (R() - .5) * 2, rr * (.9 + R() * .25), shade, .96 * op);
          }
          el('rect', { x: cx - tw * .5, y: yb - 2, width: tw, height: 3, rx: 1.5, fill: kind === 'cu-small' ? '#9aa6b2' : '#6b7580', 'fill-opacity': .85 * op }, g);
          if (kind === 'cb') {
            el('ellipse', { cx: cx + tw * .15, cy: yt + 7, rx: tw * 1.35, ry: 7, fill: '#ffffff', 'fill-opacity': .88 * op }, g);
            el('path', { d: `M${cx - tw * .25} ${yb}l-4 24M${cx + tw * .05} ${yb}l-4 30M${cx + tw * .3} ${yb}l-4 22`, stroke: '#bcd0e0', 'stroke-opacity': .55 * op, 'stroke-width': 1.2 }, g);
          }
        }
        break; }
      case 'wisps': {
        for (let i = 0; i < 5 + n; i++) { const x = x0 + R() * w * .8, y = yt + R() * ht, l = w * (.15 + R() * .2);
          el('path', { d: `M${x} ${y}q${l * .5} ${-6 - R() * 6} ${l} ${-3 + R() * 6}q${l * .2} 4 ${l * .35} 8`, fill: 'none', stroke: '#fff', 'stroke-opacity': .8 * op, 'stroke-width': 1.6, 'stroke-linecap': 'round' }, g); }
        break; }
      case 'contrail': {
        for (let i = 0; i < 3; i++) { const y = yt + i * 7 + R() * 4; el('path', { d: `M${x0 + R() * 30} ${y + 6}L${x1 - R() * 30} ${y - 4}`, stroke: '#fff', 'stroke-opacity': .85 * op, 'stroke-width': 1.8 - i * .4, 'stroke-linecap': 'round' }, g); }
        break; }
    }
  }

  function glyphSVG(kind) { // small illustration used when no photo is available
    const s = el('svg', { viewBox: '0 0 160 100', preserveAspectRatio: 'xMidYMid slice' });
    const d = el('defs', {}, s), gr = el('linearGradient', { id: 'sg' + kind, x1: 0, y1: 0, x2: 0, y2: 1 }, d);
    el('stop', { offset: 0, 'stop-color': '#16457a' }, gr); el('stop', { offset: 1, 'stop-color': '#7fb0dd' }, gr);
    el('rect', { width: 160, height: 100, fill: `url(#sg${kind})` }, s);
    const g = el('g', {}, s);
    const spec = { fog: [20, 88, 40, 0], sheet: [0, 45, 25, 0], 'sheet-high': [0, 30, 14, 0], deep: [0, 55, 20, 0], puffs: [5, 52, 28, 0], grain: [0, 55, 12, 0], turrets: [0, 52, 40, 0],
      'cu-small': [0, 80, 66, 0], 'cu-mid': [0, 90, 55, 0], 'cu-tall': [0, 92, 24, 0], cb: [0, 92, 22, 0], wisps: [0, 52, 22, 0], contrail: [0, 52, 20, 0] }[kind] || [0, 60, 30, 0];
    const [x0, yb, yt] = [spec[0] + 4, spec[1], spec[2]];
    glyph(g, kind, x0, 156, yb, yt, .8, 1, 11);
    if (['cu-small', 'cu-mid', 'cu-tall', 'cb', 'fog'].includes(kind)) el('rect', { y: 92, width: 160, height: 8, fill: '#2f5a37' }, s);
    return s;
  }

  // ------------------------------------------------------------------ SKY COLUMN
  // The column shares the skew-T's vertical scale: a height z sits at the y of the pressure at z, so the ground, every
  // cloud layer and every km mark line up across the two charts (both SVGs are drawn at the same size, see style.css).
  const CO = { W: 380, H: 760, T: SK.T, B: SK.T + SK.PH, zMax: 14000, rx0: 40, rx1: 132, sx0: 150, sx1: 372 };
  function setColGeom() {
    const S = state.data.sounding, lnTop = Math.log(SK.pTop);
    CO.T = SK.T; CO.B = Math.min(yOf(S.p[0]), SK.T + SK.PH);
    let z = S.z_agl[S.z_agl.length - 1];                                  // height of the skew-T's top pressure (default: top of sounding)
    for (let i = 1; i < S.p.length; i++) if (Math.log(S.p[i]) <= lnTop) { const a = Math.log(S.p[i - 1]), b = Math.log(S.p[i]);
      z = S.z_agl[i - 1] + (lnTop - a) / (b - a) * (S.z_agl[i] - S.z_agl[i - 1]); break; }
    CO.zMax = Math.max(Math.floor(z / 100) * 100, 3000);
  }
  const yz = z => clamp(yOf(pAtZ(clamp(z, 0, CO.zMax))), CO.T, CO.B);
  const colYofObs = l => clamp(yOf(l.p), CO.T, CO.B);                    // METAR bases: same pressure the skew-T triangle uses

  function drawColumn() {
    const d = state.data, S = d.sounding, svg = $('#column'); svg.replaceChildren(); setColGeom();
    const defs = el('defs', {}, svg), gr = el('linearGradient', { id: 'skyg', x1: 0, y1: 0, x2: 0, y2: 1 }, defs);
    el('stop', { offset: 0, 'stop-color': '#07152b' }, gr); el('stop', { offset: .6, 'stop-color': '#1f4c85' }, gr); el('stop', { offset: 1, 'stop-color': '#7fb0dd' }, gr);
    const cp = el('clipPath', { id: 'colclip' }, defs); el('rect', { x: CO.sx0, y: CO.T, width: CO.sx1 - CO.sx0, height: CO.B - CO.T }, cp);
    el('rect', { x: CO.sx0, y: CO.T, width: CO.sx1 - CO.sx0, height: CO.B - CO.T, fill: 'url(#skyg)' }, svg);

    // height axis + gridlines
    for (const z of [0, 1000, 2000, 3000, 4000, 5000, 6000, 8000, 10000, 12000, 14000].filter(z => z <= CO.zMax)) {
      el('path', { d: `M${CO.rx0} ${yz(z)}H${CO.sx1}`, stroke: P.grid }, svg);
      el('text', { x: CO.rx0 - 5, y: yz(z) + 4, 'text-anchor': 'end', 'font-size': 10.5, fill: P.text }, svg).textContent = z / 1000;
    }
    el('text', { x: 10, y: 14, 'font-size': 10, fill: P.text }, svg).textContent = 'km AGL';

    // effective-RH profile
    el('rect', { x: CO.rx0, y: CO.T, width: CO.rx1 - CO.rx0, height: CO.B - CO.T, fill: P.rhBg, 'fill-opacity': P.rhOp }, svg);
    const rx = v => CO.rx0 + clamp(v, 0, 100) / 100 * (CO.rx1 - CO.rx0);
    for (const v of [25, 50, 75]) el('path', { d: `M${rx(v)} ${CO.T}V${CO.B}`, stroke: P.iso }, svg);
    el('path', { d: `M${rx(90)} ${CO.T}V${CO.B}`, stroke: P.warn, 'stroke-dasharray': '4 3', 'stroke-opacity': .85 }, svg);
    el('text', { x: rx(90), y: CO.T - 5, 'text-anchor': 'middle', 'font-size': 9.5, fill: P.warn }, svg).textContent = '90';
    el('text', { x: (CO.rx0 + CO.rx1) / 2, y: CO.B + 16, 'text-anchor': 'middle', 'font-size': 10, fill: P.text }, svg).textContent = 'effective RH %';
    const pts = []; S.rh_eff.forEach((v, i) => { if (v != null && S.z_agl[i] <= CO.zMax) pts.push([rx(v), yOf(S.p[i])]); });
    if (pts.length > 1) {
      el('path', { d: path(pts), fill: 'none', stroke: P.rhLine, 'stroke-width': 1.8 }, svg);
      layers().forEach((L, i) => { // highlight the profile inside each detected layer
        const seg = []; S.rh_eff.forEach((v, j) => { if (v != null && S.z_agl[j] >= L.base_agl - 40 && S.z_agl[j] <= L.top_agl + 40) seg.push([rx(v), yOf(S.p[j])]); });
        if (seg.length > 1) el('path', { d: path(seg), fill: 'none', stroke: famColor(L.family), 'stroke-width': state.hl === i ? 4 : 3, 'stroke-linecap': 'round' }, svg);
      });
    }

    // base and top of every detected layer, at the very y the skew-T draws its band edges
    layers().forEach(L => [L.p_base, L.p_top].forEach(pp => { if (pp != null && yOf(pp) >= CO.T && yOf(pp) <= CO.B)
      el('path', { d: `M${CO.rx0} ${yOf(pp)}H${CO.sx1}`, stroke: famColor(L.family), 'stroke-width': 1, 'stroke-dasharray': '3 3', 'stroke-opacity': .6 }, svg); }));

    // temperature reference lines (0 and -20 C) from the sounding
    for (const [Tref, col] of [[0, '#9ecae1'], [-20, '#bcbddc']]) {
      let zz = null; for (let i = 1; i < S.t.length; i++) if ((S.t[i - 1] - Tref) * (S.t[i] - Tref) <= 0 && S.t[i] !== S.t[i - 1]) { zz = S.z_agl[i - 1] + (Tref - S.t[i - 1]) / (S.t[i] - S.t[i - 1]) * (S.z_agl[i] - S.z_agl[i - 1]); break; }
      if (Tref === 0 && S.t[0] <= 0) zz = 0;
      if (zz != null && zz < CO.zMax) { el('path', { d: `M${CO.rx0} ${yz(zz)}H${CO.sx1}`, stroke: col, 'stroke-dasharray': '2 4', 'stroke-opacity': .9 }, svg);
        el('text', { x: CO.sx1 - 3, y: yz(zz) - 3, 'text-anchor': 'end', 'font-size': 9.5, fill: col }, svg).textContent = Tref + '°C'; }
    }

    // sun, ground
    el('circle', { cx: CO.sx1 - 26, cy: CO.T + 26, r: 9, fill: '#ffd966', 'fill-opacity': .95 }, svg);
    const ground = el('g', {}, svg);
    el('rect', { x: CO.rx0, y: CO.B, width: CO.sx1 - CO.rx0, height: CO.H - CO.B, fill: '#233a2a' }, ground);
    el('path', { d: `M${CO.rx0} ${CO.B}H${CO.sx1}`, stroke: '#7fb98a', 'stroke-width': 1.4 }, ground);   // surface line = the skew-T's ground line
    el('text', { x: CO.sx0 + 6, y: CO.B + 28, 'font-size': 10.5, fill: '#bcd9c2' }, ground).textContent = `${state.stn} ground (${Math.round(d.meta.station_elev_m)} m MSL)`;

    // clouds
    const cl = el('g', { 'clip-path': 'url(#colclip)' }, svg), items = [], pm = state.mode === 'pm', sc = scen(), usedPhotos = new Set();
    layers().forEach((L, i) => {
      const gid = topGenus(L), c = state.cat[gid]; if (!c) return;
      const pf = pm ? (L.persistence || 1) : 1, cover = clamp((L.cover || 0) * pf, 0, 1), op = clamp(.35 + L.prob * .65, .3, 1) * (pm ? .55 + .45 * pf : 1);
      const kind = gid === 'ns' ? 'deep' : c.glyph, yb = L.surface_based && gid === 'fog' ? yz(0) : yz(L.base_agl), yt = yz(L.top_agl);
      items.push({ id: gid, i, L, z0: L.base_agl, z1: L.top_agl, cover, op, kind, yb, yt, p: L.prob * pf });
    });
    if (pm && sc.cloud && sc.cloud.prob >= .15) {
      let gid = null, bp = 0; for (const k of ['sc', 'cu_hum', 'cu_med', 'cg', 'cb']) { const e = sc.genera[k]; if (e && e.src !== 'layer' && e.p > bp) { bp = e.p; gid = k; } }
      if (gid && gid !== 'sc') { const c = state.cat[gid], cc = sc.cloud;
        items.push({ id: gid, i: -1, conv: true, z0: cc.base_agl, z1: Math.min(cc.top_agl, CO.zMax), cover: clamp(cc.cover / Math.max(cc.prob, .01), .15, 1), op: clamp(.4 + cc.prob * .6, .4, 1), kind: c.glyph, yb: yz(cc.base_agl), yt: yz(Math.min(cc.top_agl, CO.zMax)), p: cc.prob }); }
    }
    const cg = d.layer_genera.contrail;
    if (cg && cg.p >= .35) { const e = (pm ? sc : d.scenarios[0]).genera.contrail; if (e && e.base != null) items.push({ id: 'contrail', i: -2, z0: e.base, z1: e.top, cover: 1, op: .5 + e.p * .5, kind: 'contrail', yb: yz(e.base), yt: yz(e.top), p: e.p }); }
    items.sort((a, b) => b.z0 - a.z0).forEach((it, n) => {
      const g = el('g', { class: 'cloud-g', tabindex: 0 }, cl);
      if (photoBand(g, defs, it, n)) usedPhotos.add(it.id);
      else glyph(g, it.kind, CO.sx0 + 4, CO.sx1 - 4, it.yb, it.yt, it.cover, it.op, 31 + n * 17);
      const nm = it.L ? cap1(layerLabel(it.L)) : cap1((sc.genera[it.id] && sc.genera[it.id].label) || state.cat[it.id].name);
      el('title', {}, g).textContent = `${nm}: ${km(it.z0)}-${km(it.z1)} km AGL (${kft(it.z0)}-${kft(it.z1)} kft), likelihood ${pct(it.p)}`;
      g.addEventListener('click', () => { if (it.i >= 0) { state.hl = it.i; renderAll(true); } openDetail(it.id); });
      it.g = g;
    });

    // labels: full cloud name (wrapped) over its height range, stacked so they never overlap
    const lab = el('g', {}, svg); let last = 1e9;
    items.slice().sort((a, b) => ((a.yb + a.yt) / 2) - ((b.yb + b.yt) / 2)).reverse().forEach(it => {
      const name = cap1(it.L ? layerLabel(it.L) : ((sc.genera[it.id] && sc.genera[it.id].label) || state.cat[it.id].name));
      const lines = wrapText(name, 32).concat(`${kft(it.z0)}-${kft(it.z1)} kft`), lh = 12.5, hgt = lines.length * lh + 4;
      let y = (it.yb + it.yt) / 2; if (y + hgt / 2 > last - 2) y = last - 2 - hgt / 2; last = y - hgt / 2;
      const w = Math.max(...lines.map(l => l.length)) * 5.6 + 10;
      el('rect', { x: CO.sx0 + 4, y: y - hgt / 2, width: w, height: hgt, rx: 3, fill: '#0a0f14', 'fill-opacity': .78, stroke: it.conv ? famColor('convective') : famColor(state.cat[it.id].family), 'stroke-opacity': .8 }, lab);
      lines.forEach((l, i) => { const t = el('text', { x: CO.sx0 + 9, y: y - hgt / 2 + 12 + i * lh, 'font-size': 10, fill: i === lines.length - 1 ? '#b9c6d3' : '#e8eef4' }, lab); t.textContent = l; });
    });
    if (!items.length) el('text', { x: (CO.sx0 + CO.sx1) / 2, y: (CO.T + CO.B) / 2, 'text-anchor': 'middle', 'font-size': 13, fill: '#e8eef4', 'fill-opacity': .85 }, svg).textContent = 'No cloud layers indicated';

    if (!pm) { // METAR cloud bases, right edge (12Z view only: the reports are from the sounding hour)
      const og = el('g', {}, svg), ot = obsTicks().filter(({ l }) => l.z_agl != null && l.z_agl <= CO.zMax);
      ot.forEach(({ s: st, l }) => obsTick(og, CO.sx1 - 12, colYofObs(l), st, l));
      const sel = ot.filter(({ s: st }) => state.obsSel === st.id).sort((a, b) => a.l.z_agl - b.l.z_agl);
      let lastY = 1e9;
      sel.reverse().forEach(({ s: st, l }) => { // label the selected station (stacked so labels never overlap)
        let y = colYofObs(l); if (lastY - y < 13) y = lastY - 13; lastY = y;
        const txt = `${st.icao} ${l.cover} ${Math.round(l.base_ft / 100) * 100} ft`;
        el('rect', { x: CO.sx1 - 20 - txt.length * 5.6, y: y - 9, width: txt.length * 5.6 + 8, height: 14, rx: 3, fill: '#0a0f14', 'fill-opacity': .85, stroke: '#fff', 'stroke-opacity': .7 }, og);
        el('text', { x: CO.sx1 - 16, y: y + 1.5, 'text-anchor': 'end', 'font-size': 9.5, fill: '#fff' }, og).textContent = txt;
      });
    }
    renderColCredits(usedPhotos);
    const obsN = !pm ? obsTicks().length : 0;
    $('#colNote').innerHTML = pm
      ? `<b>Afternoon</b>, high ${Math.round(scen().tmax_f)}&deg;F: 12Z layers faded by persistence, plus heated-parcel cloud. Heights line up with the skew-T.`
      : `<b>12Z snapshot</b>: detected layers, on the same height scale as the skew-T.` + (obsN ? ` Triangles: METAR cloud bases (filled = in a layer).` : '');
  }

  // ------------------------------------------------------------------ METAR / ASOS observations
  const obsBlock = () => (state.data && state.data.obs && state.data.obs.stations) ? state.data.obs : null;
  function obsTicks() { // one entry per reported cloud layer that could be placed on the sounding
    const o = obsBlock(), out = [];
    if (o) o.stations.forEach(s => s.sky.forEach(l => { if (l.p != null && l.z_agl != null) out.push({ s, l }); }));
    return out;
  }
  function obsLayerText(s, l) {
    const base = `${l.cover} ${Math.round(l.base_ft / 100) * 100} ft` + (l.type ? ' ' + l.type : '');
    return `${s.icao}: ${base} AGL stn \u2192 ${l.p != null ? Math.round(l.p) + ' hPa' : '?'}` +
      (l.t_env != null ? `, ${Math.round(l.t_env)}\u00B0C` : '') + (l.rh_near != null ? `, sounding RH ${l.rh_near}%` : '') + (l.matched ? ' \u2713 inside a detected layer' : ' (no detected layer here)');
  }
  function obsTick(parent, x, y, s, l) { // left-pointing triangle: filled = inside a detected layer, hollow = not
    const sel = state.obsSel === s.id, pts = `${x},${y} ${x + 9},${y - 4.5} ${x + 9},${y + 4.5}`;
    const g = el('g', { class: 'obs-tick', style: 'cursor:pointer' }, parent);
    el('polygon', { points: pts, fill: l.matched ? P.hit : 'none', 'fill-opacity': l.matched ? .85 : 0, stroke: sel ? '#ffd966' : (l.matched ? P.hit : P.miss), 'stroke-width': sel ? 2 : 1.4 }, g);
    el('title', {}, g).textContent = obsLayerText(s, l);
    g.addEventListener('click', ev => { ev.stopPropagation(); state.obsSel = state.obsSel === s.id ? null : s.id; renderAll(true); });
  }
  const VERDICT = {
    match: ['\u2713 inside a detected layer', 'good'], partial: ['\u2248 partly inside a layer', 'mid'],
    near: ['\u2248 humid there, below threshold', 'mid'], miss: ['\u2717 sounding is dry there', 'bad'], clear_ok: ['\u2713 clear, none expected', 'good'],
    clear_miss: ['\u2717 clear; sounding shows low cloud', 'bad'],
  };
  function renderObs() {
    const o = obsBlock(), tbl = $('#obsTable'), sum = $('#obsSummary'), note = $('#obsNote');
    if (!o) {
      sum.textContent = 'No METAR/ASOS data is stored with this run. Add it with: python -m cloudsonde.fetch --obs-only';
      note.textContent = ''; tbl.replaceChildren(); return;
    }
    const demo = state.data.meta.synthetic, sm = o.summary || {};
    note.textContent = `within ${o.radius_km} km \u00B7 \u00B1${o.window_min} min of ${state.data.meta.valid_label || '12Z'}` + (demo ? ' \u00B7 DEMO: invented reports' : '');
    sum.replaceChildren();
    if (!o.stations.length) { sum.append(o.notes && o.notes.length ? o.notes.join(' ') : 'No reports found.'); tbl.replaceChildren(); return; }
    sum.append(h('b', { text: sm.text || '' }), h('span', { class: 'muted', text: `  Source: ${o.source}.` }));
    if (sm.types_seen && sm.types_seen.length) sum.append(h('div', { class: 'muted', text: 'Cloud types named in the reports: ' + sm.types_seen.map(t => (state.cat[t.genus] || { name: t.genus }).name + ' (' + t.code + ')').join(', ') + '.' }));
    const head = h('thead', {}, h('tr', {}, ...['Station', 'Dist', 'Report', 'Sky (base AGL station \u2192 sounding level, RH)', 'Weather', 'T / Td', 'Check'].map(x => h('th', { text: x }))));
    const rows = [];
    o.stations.forEach(s => {
      const sky = s.sky.length ? s.sky.map(l => h('span', { class: 'lay' },
        h('span', { class: l.matched ? 'ok' : 'no', text: l.matched ? '\u2713 ' : '\u2022 ' }),
        `${l.cover} ${Math.round(l.base_ft / 100) * 100} ft${l.type ? ' ' + l.type : ''}`,
        h('span', { class: 'muted', text: l.p != null ? ` \u2192 ${Math.round(l.p)} hPa, ${Math.round(l.t_env)}\u00B0C` + (l.rh_near != null ? `, RH ${l.rh_near}%` : '') : '' }))) :
        [h('span', { class: 'muted', text: s.clear ? 'clear below 12,000 ft' : 'no cloud reported' })];
      const wxs = [s.wx_text, s.vis_sm != null ? `vis ${s.vis_sm >= 10 ? '10+' : +s.vis_sm.toFixed(2)} mi` : null].filter(Boolean).join(' \u00B7 ');
      const v = VERDICT[s.verdict] || ['-', 'mid'];
      const tr = h('tr', { class: state.obsSel === s.id ? 'sel' : '', tabindex: 0, onclick: () => { state.obsSel = state.obsSel === s.id ? null : s.id; renderAll(true); } },
        h('td', { class: 'stn' }, h('b', { text: s.icao || s.id }), h('span', { class: 'sub', text: `${s.name || ''}${s.elev_m > 300 ? ' \u00B7 ' + Math.round(s.elev_m) + ' m' : ''}` })),
        h('td', { text: `${Math.round(s.dist_km)} km ${s.compass}` }),
        h('td', { text: `${s.valid.slice(11, 16)}Z`, title: s.speci ? 'special report' : '' }, h('span', { class: 'sub', text: `${s.dt_min > 0 ? '+' : ''}${s.dt_min} min${s.speci ? ' SPECI' : ''}` })),
        h('td', {}, ...sky), h('td', { text: wxs || '-' }),
        h('td', { text: s.temp_c == null ? '-' : `${s.temp_c.toFixed(1)} / ${s.dew_c == null ? '-' : s.dew_c.toFixed(1)}\u00B0C` }),
        h('td', { class: 'v ' + v[1], text: v[0] }));
      tr.addEventListener('keydown', ev => { if (ev.key === 'Enter') tr.click(); });
      rows.push(tr);
      if (state.obsSel === s.id) {
        const sn = s.snd_at_station, extra = [];
        if (sn) extra.push(`Sounding at ${Math.round(sn.z_msl != null ? sn.z_msl : s.elev_m)} m MSL${sn.z_msl > s.elev_m ? ' (lowest level)' : ''} (${Math.round(sn.p)} hPa): T ${sn.t.toFixed(1)}\u00B0C` + (sn.td != null ? `, Td ${sn.td.toFixed(1)}\u00B0C` : '') + (sn.rh_eff != null ? `, effective RH ${sn.rh_eff}%` : '') + (s.dt_vs_sounding != null ? `; observed minus sounding T: ${s.dt_vs_sounding > 0 ? '+' : ''}${s.dt_vs_sounding.toFixed(1)}\u00B0C` : ''));
        if (s.in_cloud) extra.push('Visibility under 1 mile with a ceiling at or below 200 ft: the station is inside cloud or fog.');
        if (s.remark_flags && s.remark_flags.length) extra.push('Remarks: ' + s.remark_flags.join(', '));
        rows.push(h('tr', { class: 'rawrow' }, h('td', { colspan: 7 }, h('div', { class: 'raw', text: s.raw }), ...extra.map(t => h('div', { class: 'sub', text: t })))));
      }
    });
    tbl.replaceChildren(head, h('tbody', {}, ...rows));
  }
  // ---------- satellite (GOES) check ----------
  const SAT = { tol: 0.25, present: 0.15, lowMax: 2500, midMax: 6500 };
  const BANDS = ['low', 'mid', 'high'];
  const BAND_NAME = { low: 'Low tops (< 2.5 km)', mid: 'Mid tops (2.5\u20136.5 km)', high: 'High tops (> 6.5 km)' };
  const satBlock = () => (state.data && state.data.sat && (state.data.sat.am || state.data.sat.pm)) ? state.data.sat : null;
  const layerBand = L => { const m = (L.base_agl + L.top_agl) / 2; return m < SAT.lowMax ? 'low' : (m < SAT.midMax ? 'mid' : 'high'); };
  function satCompare(blk, lays, pred) {   // same rules as cloudsonde.goes.compare
    const out = { sat: blk.cloud_frac, pred };
    const d = pred - blk.cloud_frac;
    out.cover = Math.abs(d) <= SAT.tol ? 'agree' : (d > 0 ? 'too_cloudy' : 'too_clear');
    const fr = blk.tops && blk.tops.frac;
    if (fr) {
      const predB = {}, seen = {};
      BANDS.forEach(b => { predB[b] = lays.some(L => layerBand(L) === b && (L.prob || 0) >= .5); seen[b] = fr[b] >= SAT.present; });
      out.bands = {};
      BANDS.forEach((b, i) => {
        const above = BANDS.slice(i + 1).some(x => seen[x]);
        out.bands[b] = predB[b] && seen[b] ? 'match' : seen[b] ? 'missed' : predB[b] ? (above ? 'hidden' : 'not_seen') : null;
      });
    }
    return out;
  }
  const SAT_COVER_TXT = { agree: 'Sky cover agrees with the satellite.', too_cloudy: 'Predicted cover is higher than the satellite shows.', too_clear: 'The satellite shows more cloud than predicted.' };
  const BAND_MARK = { match: ['\u2713 predicted and seen', 'ok'], missed: ['! seen, not predicted', 'no'], hidden: ['predicted, under higher cloud', 'mid'], not_seen: ['predicted, not seen', 'mid'] };
  function satColumn(title, blk, cmp, missingMsg) {
    const col = h('div', { class: 'satcol' }, h('h3', { text: title }));
    if (!blk) { col.append(h('p', { class: 'muted fine', text: missingMsg })); return col; }
    const row = (label, v, cls) => h('div', { class: 'satrow' }, h('span', { text: label }), h('div', { class: 'bar' }, h('i', { class: cls || '', style: `width:${Math.round(clamp(v, 0, 1) * 100)}%` })), h('em', { text: pct(v) }));
    col.append(h('div', { class: 'satsub', text: `Cloud cover within ${blk.radius_km} km \u00B7 scan ${blk.scan.slice(11, 16)}Z` }),
      row('Satellite', blk.cloud_frac, 'sat'), row('Predicted', cmp.pred, 'pred'),
      h('p', { class: 'satv ' + (cmp.cover === 'agree' ? 'good' : 'bad'), text: SAT_COVER_TXT[cmp.cover] }));
    if (blk.tops && blk.tops.frac && cmp.bands) {
      col.append(h('div', { class: 'satsub', text: `Cloud tops seen from space (${blk.tops.n} retrievals; median ${kft(blk.tops.p50)} kft AGL)` }));
      BANDS.forEach(b => {
        const mk = BAND_MARK[cmp.bands[b]];
        col.append(h('div', { class: 'satrow' }, h('span', { text: BAND_NAME[b] }), h('div', { class: 'bar' }, h('i', { class: 'top', style: `width:${Math.round(blk.tops.frac[b] * 100)}%` })),
          h('em', { text: pct(blk.tops.frac[b]) }), mk ? h('span', { class: 'bandv ' + mk[1], text: mk[0] }) : null));
      });
    } else col.append(h('p', { class: 'muted fine', text: 'No cloud-top heights were retrieved here (few cloudy pixels or the product was unavailable).' }));
    return col;
  }
  function renderSat() {
    const sec = $('#sat'), s = satBlock(), grid = $('#satGrid');
    if (!s) { $('#satNote').textContent = ''; grid.replaceChildren(h('p', { class: 'muted fine', text: 'No satellite data is stored with this run yet. It is added automatically (or with: python -m cloudsonde.fetch --sat-only).' })); return; }
    const d = state.data, am = d.scenarios[0], pmS = d.scenarios[state.k];
    const pmL = layers().slice(); if (pmS.cloud && (pmS.cloud.prob || 0) >= .5) pmL.push({ base_agl: pmS.cloud.base_agl, top_agl: pmS.cloud.top_agl, prob: pmS.cloud.prob });
    $('#satNote').textContent = `${(s.am || s.pm).satellite} \u00B7 NOAA ABI cloud mask + cloud-top height` + (d.meta.synthetic ? ' \u00B7 DEMO: invented values' : '');
    grid.replaceChildren(
      satColumn('12Z morning', s.am, s.am && satCompare(s.am, layers(), am.sky_cover), 'The 12Z scan could not be retrieved for this site.'),
      satColumn(`Afternoon (chosen high ${Math.round(pmS.tmax_f)}\u00B0F)`, s.pm, s.pm && satCompare(s.pm, pmL, pmS.sky_cover), 'The afternoon scan is not available yet. It is added by the evening update.'));
  }
  const seenIn = id => (obsBlock() ? obsBlock().stations.filter(s => (s.types || []).some(t => t.genus === id)).map(s => s.icao) : []);

  // A real photo of the cloud genus, cropped to the layer's height band with soft edges so it blends into the sky.
  // Returns false (so the drawn glyph is used) when the photo is missing or fails to load.
  const photoOk = {};     // id -> true/false once known
  function photoBand(g, defs, it, n) {
    if (photoOk[it.id] === false) return false;
    const x0 = CO.sx0 + 2, x1 = CO.sx1 - 2, w = x1 - x0, mid = (it.yb + it.yt) / 2, h0 = Math.abs(it.yb - it.yt);
    const hh = Math.max(h0 + 10, it.kind === 'deep' ? 70 : 38), y0 = mid - hh / 2;
    const mk = el('mask', { id: 'pm' + n, maskUnits: 'userSpaceOnUse', x: x0 - 10, y: y0 - 10, width: w + 20, height: hh + 20 }, defs);
    const bl = el('filter', { id: 'pb' + n, x: '-30%', y: '-60%', width: '160%', height: '220%' }, defs);
    el('feGaussianBlur', { stdDeviation: Math.min(9, hh / 5) }, bl);
    el('rect', { x: x0 + 8, y: y0 + Math.min(10, hh / 4), width: w - 16, height: hh - 2 * Math.min(10, hh / 4), rx: 10, fill: '#fff', filter: `url(#pb${n})` }, mk);
    const img = el('image', { href: `img/clouds/${it.id}.jpg`, x: x0, y: y0, width: w, height: hh, preserveAspectRatio: 'xMidYMid slice',
      mask: `url(#pm${n})`, opacity: clamp(it.op * (.55 + .45 * (it.cover || 0)), .35, 1) }, g);
    img.addEventListener('error', () => { photoOk[it.id] = false; img.remove(); mk.remove(); bl.remove(); drawColumn(); }, { once: true });
    img.addEventListener('load', () => { photoOk[it.id] = true; }, { once: true });
    return true;
  }
  function renderColCredits(ids) {
    const box = $('#colCredits'); if (!box) return;
    const parts = [...ids].map(id => { const c = state.credits[id]; return c ? `${(state.cat[id] || {}).abbr || id}: ${c.author || 'Wikimedia Commons'}${c.license ? ' (' + c.license + ')' : ''}` : null; }).filter(Boolean);
    box.textContent = parts.length ? 'Cloud photos: ' + parts.join(' \u00B7 ') + ' \u00B7 Wikimedia Commons' : '';
  }

  // ------------------------------------------------------------------ interpretation + slider
  function renderInterp() {
    const d = state.data, m = d.meta, sc = scen(), am = d.scenarios[0], pmS = d.scenarios[state.k];
    $('#headline').innerHTML = (state.mode === 'am' ? am.headline : pmS.headline).replace(/^([^:]+):/, '<b>$1:</b>');
    const lows = layers().filter(L => (L.cover || 0) >= .5).sort((a, b) => a.base_agl - b.base_agl);
    const ceil = lows[0] ? `${ft(lows[0].base_agl).toLocaleString()} ft AGL` : 'unlimited';
    const idx = d.indices, fz = idx.freezing_level_agl;
    const chips = [
      ['Sky 12Z', am.sky_label.replace(/ \(.*\)/, '')],
      ['Sky PM', pmS.sky_label.replace(/ \(.*\)/, '')],
      ['Ceiling (12Z)', ceil],
      ['Freezing level', fz == null ? 'n/a' : fz === 0 ? 'surface' : `${ft(fz).toLocaleString()} ft`],
    ];
    if (m.cu_onset_f != null) chips.push(['Cu onset', `≥${Math.round(m.cu_onset_f)}°F`]);
    const sb = satBlock(); if (sb && sb.am) chips.push(['GOES 12Z', `${pct(sb.am.cloud_frac)} cloud vs ${pct(am.sky_cover)}`]);
    const ob = obsBlock(); if (ob && ob.summary && ob.summary.n) chips.push(['METAR check', `${ob.summary.n_match + ob.summary.n_clear_ok}/${ob.summary.n} agree` + (ob.summary.n_near ? `, ${ob.summary.n_near} near` : '')]);
    $('#chips').replaceChildren(...chips.map(([a, b]) => h('span', { class: 'chip' }, a + ' ', h('b', { text: b }))));
  }
  function renderHeat() {
    const m = state.data.meta, s = state.data.scenarios, k = state.k, S = s[k];
    $('#tmaxOut').textContent = `${Math.round(S.tmax_f)}°F / ${S.tmax_c.toFixed(1)}°C`;
    const src = m.tmax_source === 'estimate' ? 'forecast high unavailable; mixing estimate' : (m.tmax_source || '');
    $('#tmaxSrc').textContent = k === m.default_scenario ? src : `default ${Math.round(m.tmax_f)}°F (${src})`;
    $('#heatMin').textContent = `${Math.round(s[0].tmax_f)}°F (12Z sfc)`;
    $('#heatMax').textContent = `${Math.round(s[s.length - 1].tmax_f)}°F`;
    $('#heatOnset').textContent = m.cu_onset_f != null ? `cumulus need ≥ ${Math.round(m.cu_onset_f)}°F` : 'no cumulus in this range';
  }

  // ------------------------------------------------------------------ cards
  function genusProb(id, S) { const e = S.genera[id]; return e ? e.p : 0; }
  function whyText(id) { // {head: one line for cards, lines: full reasoning for the dialog}
    const d = state.data, S = scen(), lg = d.layer_genera[id], e = S.genera[id], lines = [], heads = [];
    if (lg && lg.reasons.length) { heads.push(lg.reasons[0]); lines.push(...(lg.detail || lg.reasons)); }
    if (e && e.src !== 'layer') { const n = (state.mode === 'pm' ? S : d.scenarios[0]).notes; if (!heads.length) heads.push(n[0]); lines.push(...n); }
    if (!heads.length) { const t = 'Not indicated by this sounding. ' + (state.cat[id] || {}).signal; heads.push(t); lines.push(t); }
    return { head: heads[0], lines };
  }
  function renderCards() {
    const d = state.data, am = d.scenarios[0], pm = d.scenarios[state.k];
    const ids = state.catalog.clouds.map(c => c.id);
    const score = id => Math.max(genusProb(id, am), genusProb(id, pm));
    ids.sort((a, b) => score(b) - score(a) || ids.indexOf(a) - ids.indexOf(b));
    const top = ids.filter(id => Math.round(score(id) * 100) >= MIN_SHOW_PCT).slice(0, 6);   // single-digit likelihoods are hidden
    if (!top.length) { $('#cards').replaceChildren(h('div', { class: 'muted nocards', text: `No cloud type reaches ${MIN_SHOW_PCT}% in this analysis (clear or nearly clear sky).` })); return; }
    $('#cards').replaceChildren(...top.map(id => card(id, am, pm)));
  }
  function card(id, am, pm) {
    const c = state.cat[id], pa = genusProb(id, am), pp = genusProb(id, pm), fam = state.fam[c.family] || {};
    const e = (pm.genera[id] || am.genera[id]) || null;
    const alt = e && e.base != null ? `${km(e.base)}-${km(e.top)} km AGL  (${kft(e.base)}-${kft(e.top)} kft)` : `typical ${c.typical}`;
    const shot = h('div', { class: 'shot' });
    attachPhoto(shot, c);
    const fchip = h('span', { class: 'fam', text: fam.label || c.family }); fchip.style.borderLeftColor = famColor(c.family); shot.append(fchip);
    const seen = seenIn(id); if (seen.length) shot.append(h('span', { class: 'seen', text: 'in METAR', title: 'Named in a nearby report: ' + seen.join(', ') }));
    const b = (cls, lab, v) => [h('span', { text: lab }), h('div', { class: 'bar ' + cls }, (() => { const i = h('i'); i.style.width = pct(v); return i; })()), h('em', { text: pct(v) })];
    const why = whyText(id).head;
    const chips = ((state.vs || {}) && Object.keys(state.vs || {}).flatMap(tid => state.vs[tid].items.filter(it => it.gid === id && it.t.score >= NOTABLE && !LABEL_SKIP.has(tid)).map(it => ({ tid, sc: it.t.score }))))
      .sort((a, b) => b.sc - a.sc).slice(0, 3).map(x => h('span', { class: 'ctag', title: `${state.var[x.tid].name}: ${Math.round(x.sc * 100)}% chance of this form if the cloud is present`, text: `${state.var[x.tid].name.toLowerCase()} ${Math.round(x.sc * 100)}%` }));
    const node = h('button', { class: 'card' + (Math.max(pa, pp) < .05 ? ' off' : '') + (state.sel === id ? ' sel' : ''), type: 'button', 'aria-label': `${c.name}, details`, onclick: () => openDetail(id) },
      shot,
      h('div', { class: 'cbody' },
        h('div', { class: 'cname' }, h('b', { text: c.name }), h('span', { text: c.abbr })),
        h('div', { class: 'bars' }, ...b('am', 'AM', pa), ...b('pm', 'PM', pp)),
        h('div', { class: 'calt', text: alt }),
        chips.length ? h('div', { class: 'ctags' }, ...chips) : null,
        h('div', { class: 'cwhy', text: why })));
    return node;
  }
  // species / variety / feature cards ------------------------------------------------------------------
  const VAR_MIN_PCT = 15;
  const barRow = (cls, lab, v) => [h('span', { text: lab }), h('div', { class: 'bar ' + cls }, (() => { const i = h('i'); i.style.width = pct(v); return i; })()), h('em', { text: pct(v) })];
  function renderVarieties() {
    const box = $('#vcards'); if (!box) return;
    const st = state.vs = varStats(), m = id => Math.max(st[id].amP, st[id].pmP);
    const ids = Object.keys(st).filter(id => state.var[id]).sort((a, b) => m(b) - m(a));
    const top = ids.filter(id => Math.round(m(id) * 100) >= VAR_MIN_PCT).slice(0, 6);
    if (!top.length) { box.replaceChildren(h('div', { class: 'muted nocards', text: `No species, variety or feature reaches ${VAR_MIN_PCT}% in this analysis (or this record was archived without them).` })); return; }
    box.replaceChildren(...top.map(id => vcard(id, st[id])));
  }
  function vcard(id, s) {
    const c = state.var[id], fam = state.fam[c.kind] || {}, best = s.items[0];
    const shot = h('div', { class: 'shot' }); attachPhoto(shot, c);
    const fchip = h('span', { class: 'fam', text: fam.label || c.kind }); fchip.style.borderLeftColor = fam.color || '#999'; shot.append(fchip);
    const on = best ? `${(state.cat[best.gid] || {}).name || best.gid} ${km(best.z0)}-${km(best.z1)} km AGL` : '';
    return h('button', { class: 'card', type: 'button', 'aria-label': `${c.name}, details`, onclick: () => openVarDetail(id) },
      shot,
      h('div', { class: 'cbody' },
        h('div', { class: 'cname' }, h('b', { text: c.name }), h('span', { text: c.abbr })),
        h('div', { class: 'bars' }, ...barRow('am', 'AM', s.amP), ...barRow('pm', 'PM', s.pmP)),
        h('div', { class: 'calt', text: on }),
        h('div', { class: 'cwhy', text: best ? best.t.why : c.signal })));
  }
  function openVarDetail(id) {
    const c = state.var[id], s = (state.vs || {})[id] || { items: [], amP: 0, pmP: 0 }, fam = state.fam[c.kind] || {};
    const body = $('#detailBody'); body.replaceChildren();
    const shot = h('div', { class: 'shot' }); attachPhoto(shot, c);
    body.append(shot, h('h3', { text: `${c.name} (${c.abbr})` }),
      h('p', { text: `${fam.label || c.kind}. Can occur with: ${c.genera.map(g => (state.cat[g] || {}).name || g).join(', ')}.` }),
      h('h4', { text: 'What you would see' }), h('p', { text: c.look }),
      h('h4', { text: 'What the sounding must show' }), h('p', { text: c.signal }),
      h('h4', { text: `Likelihood here: 12Z ${pct(s.amP)} \u00B7 afternoon ${pct(s.pmP)}` }),
      s.items.length ? h('ul', {}, ...s.items.map(it => h('li', { text: `${(state.cat[it.gid] || {}).name || it.gid} ${km(it.z0)}-${km(it.z1)} km AGL: ${Math.round(it.t.score * 100)}% if that cloud is present. ${it.t.why}` })))
                     : h('p', { class: 'muted', text: 'Not indicated by this sounding.' }),
      h('p', { class: 'muted', text: 'A heuristic reading of one profile (wind shear against stability, lapse rate, temperature), not validated against observations. Percentages are relative confidence.' }),
      c.wmo ? h('p', {}, h('a', { href: c.wmo, target: '_blank', rel: 'noopener', text: 'Reference photos: WMO International Cloud Atlas \u2197' })) : null);
    const dlg = $('#detail'); if (!dlg.open) dlg.showModal();
  }

  // Photo resolution: local file (downloaded by scripts/fetch_cloud_images.py) -> Wikipedia lead image -> drawn illustration
  const wikiCache = {};
  async function wikiImage(title) {
    if (wikiCache[title] !== undefined) return wikiCache[title];
    const u = 'https://en.wikipedia.org/w/api.php?action=query&format=json&origin=*&redirects=1&prop=pageimages|info&inprop=url&piprop=thumbnail&pithumbsize=720&titles=' + encodeURIComponent(title);
    try {
      const j = await (await fetch(u)).json(), pg = Object.values(j.query.pages)[0];
      wikiCache[title] = pg && pg.thumbnail ? { src: pg.thumbnail.source, page: pg.fullurl } : null;
    } catch (e) { wikiCache[title] = null; }
    return wikiCache[title];
  }
  function attachPhoto(box, c) {
    const credit = h('span', { class: 'credit' }), img = h('img', { alt: c.name + ' cloud photo', loading: 'lazy' });
    const cr = state.credits[c.id];
    const fallbackGlyph = () => { img.remove(); box.prepend(glyphSVG(c.glyph)); credit.textContent = 'illustration'; };
    let usedParent = false;
    const toParent = () => {   // species / varieties without their own photo show an example of the first genus they occur in
      const g = c.genera && state.cat[c.genera[0]];
      if (!g || usedParent) return fallbackGlyph();
      usedParent = true; img.addEventListener('error', fallbackGlyph, { once: true }); img.src = `img/clouds/${g.id}.jpg`; credit.textContent = `example: ${g.name.toLowerCase()}`;
    };
    img.addEventListener('error', async function once() {
      img.removeEventListener('error', once);
      const w = await wikiImage(c.wiki);
      if (w) { img.addEventListener('error', toParent, { once: true }); img.src = w.src; credit.textContent = 'Photo via Wikipedia'; credit.title = w.page; }
      else toParent();
    });
    img.addEventListener('load', () => { if (img.src.includes('img/clouds/') && cr) credit.textContent = `Photo: ${cr.author || 'Wikimedia Commons'} · ${cr.license || ''}`; });
    img.src = `img/clouds/${c.id}.jpg`;
    box.append(img, credit);
  }

  function openDetail(id) {
    const c = state.cat[id], d = state.data, am = d.scenarios[0], pm = d.scenarios[state.k];
    state.sel = id;
    const body = $('#detailBody'); body.replaceChildren();
    const shot = h('div', { class: 'shot' }); attachPhoto(shot, c);
    const e = pm.genera[id] || am.genera[id];
    body.append(shot, h('h3', { text: `${c.name} (${c.abbr})` }),
      h('p', { text: `${state.fam[c.family].label} cloud. Typical heights: ${c.typical}.` }),
      h('h4', { text: 'What you would see' }), h('p', { text: c.look }),
      h('h4', { text: 'What the sounding must show' }), h('p', { text: c.signal }),
      h('h4', { text: `Likelihood here: 12Z ${pct(genusProb(id, am))} · afternoon ${pct(genusProb(id, pm))}` + (e && e.base != null ? ` · ${km(e.base)}-${km(e.top)} km AGL` : '') }),
      h('ul', {}, ...whyText(id).lines.map(t => h('li', { text: t }))),
      seenIn(id).length ? h('p', { text: 'Named in nearby METAR/ASOS reports: ' + seenIn(id).join(', ') + '.' }) : null,
      c.wmo ? h('p', {}, h('a', { href: c.wmo, target: '_blank', rel: 'noopener', text: 'Reference photos: WMO International Cloud Atlas \u2197' })) : null);
    const dlg = $('#detail'); if (!dlg.open) dlg.showModal();
    dlg.addEventListener('close', () => { state.sel = null; renderCards(); }, { once: true });
  }

  // ------------------------------------------------------------------ tables
  function renderTables() {
    const d = state.data, I = d.indices, m = d.meta, sp = I.sfc_parcel;
    const f = (v, u, n) => v == null ? 'n/a' : (n != null ? (+v).toFixed(n) : v) + (u || '');
    const rows = [
      ['Valid', m.valid_label || '-'], ['Station elevation', f(m.station_elev_m, ' m', 0)],
      ['Surface T / Td', `${f(I.sfc_t, '', 1)} / ${f(I.sfc_td, '', 1)} °C`], ['Surface RH', f(I.sfc_rh, '%')],
      ['Freezing level', I.freezing_level_agl == null ? 'n/a' : I.freezing_level_agl === 0 ? 'surface' : `${km(I.freezing_level_agl)} km AGL`],
      ['Precipitable water', f(I.pwat_mm, ' mm')], ['Lapse rate 700-500 hPa', f(I.lapse_700_500, ' K/km')],
      ['Humidity data to', f(I.rh_top_hpa, ' hPa', 0)],
      ['12Z sfc parcel LCL', f(sp.lcl_agl, ' m', 0)], ['12Z sfc parcel LFC', f(sp.lfc_agl, ' m', 0)],
      ['12Z sfc parcel CAPE / CIN', `${f(sp.cape, '', 0)} / ${f(sp.cin, '', 0)} J/kg`],
      ['Scenario thermal top', f(state.data.scenarios[state.k].thermal_top_agl, ' m', 0)],
      ['Scenario mixed-layer LCL', f(state.data.scenarios[state.k].lcl_agl, ' m', 0)],
      ['Scenario CAPE / CIN', `${f(state.data.scenarios[state.k].cape, '', 0)} / ${f(state.data.scenarios[state.k].cin, '', 0)} J/kg`],
    ];
    $('#indices').replaceChildren(...rows.flatMap(([a, b]) => [h('dt', { text: a }), h('dd', { text: b })]));

    const t = $('#layerTable');
    const head = h('thead', {}, h('tr', {}, ...['Layer', 'km AGL', 'T \u00B0C', 'RHw/RHi', 'Prob', 'Cover', 'Wind'].map(x => h('th', { text: x }))));
    const body = h('tbody', {}, ...layers().map((L, i) => {
      const gid = topGenus(L), c = state.cat[gid] || { name: gid };
      const dot = h('span', { class: 'dot' }); dot.style.background = famColor(L.family);
      const tr = h('tr', { class: state.hl === i ? 'sel' : '', onclick: () => { state.hl = state.hl === i ? null : i; renderAll(true); } },
        h('td', {}, dot, cap1(L.label || c.name), L.capped_humid ? h('span', { class: 'muted', text: ' (under inversion)', title: 'Humid but below the 85% layer threshold, capped by an inversion; treated as a probable deck because radiosonde humidity often reads low in cloud.' }) : null), h('td', { text: `${km(L.base_agl)}-${km(L.top_agl)}` }),
        h('td', { text: `${L.t_base.toFixed(0)}/${L.t_top.toFixed(0)}` }), h('td', { text: L.t_mid < -5 ? `${L.rhw_peak}/${L.rhi_peak}%` : `${L.rhw_peak}%` }), h('td', { text: pct(L.prob) }), h('td', { text: pct(L.cover) }),
        h('td', { text: L.wind_kt == null ? '-' : `${Math.round(L.wind_dir)}°/${Math.round(L.wind_kt)}` }));
      tr.title = L.reasons.concat((L.tags || []).filter(t => !t.default && t.score >= NOTABLE).map(t => `${t.id} (${Math.round(t.score * 100)}% if present): ${t.why}`)).join('\n'); return tr;
    }));
    if (!layers().length) body.append(h('tr', {}, h('td', { colspan: 7, text: 'No moist layers detected (dry column or humidity data missing).' })));
    t.replaceChildren(head, body);
  }

  // ------------------------------------------------------------------ top-level render
  function renderHeader() {
    const m = state.data.meta;
    const b = $('#badgeSource'); b.textContent = m.source === 'iem' ? 'IEM RAOB' : 'SPC RAOB'; b.title = m.source_url || '';
    $('#badgeDemo').classList.toggle('on', !!m.synthetic);
    $('#footSource').innerHTML = (m.source_url ? `Source: <a href="${m.source_url}" target="_blank" rel="noopener">${m.source === 'iem' ? 'Iowa Environmental Mesonet RAOB archive' : 'NOAA/NWS Storm Prediction Center sounding'}</a>` : 'Source: demo (synthetic) data') +
      ` · analysis generated ${m.generated ? m.generated.replace('T', ' ').replace('Z', ' UTC') : ''}`;
    document.title = `${state.stn} ${m.valid_label || ''} - Cloud Sounding Viewer`;
  }
  function renderAll(light) {
    if (!state.data) return;
    renderHeader(); renderInterp(); renderHeat(); drawSkew(); drawColumn(); state.vs = varStats(); renderCards(); renderVarieties(); renderTables(); renderObs(); renderSat(); writeHash();
  }

  init();
  window.CSV = { state, renderAll };   // handy in the console / for tests
})();
