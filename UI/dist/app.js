/* GeoProspect / ThermalRank — main app
   Vanilla JS + Leaflet. Renders all data into a single canvas overlay
   for performance with thousands of points.
   Consumes window.GP_DATA emitted by UI/dist/build_data.py.
*/
(function () {
  const D = window.GP_DATA;
  const B = D.bounds;
  const GRID = D.grid;                   // columnar: {lon:[…], lat:[…], …}
  const GRID_N = GRID.lon.length;
  const GRID_HAS = (k) => Array.isArray(GRID[k]);

  // Feature labels (mirrors app.py:FEAT_LABELS)
  const FEAT_LABELS = {
    hf_mean:               'Heat Flow mean (mW/m²)',
    hf_max:                'Heat Flow max (mW/m²)',
    hf_n:                  'Heat Flow sample count',
    bht_mean:              'BHT mean (mW/m²)',
    gravity_mean:          'Bouguer Gravity (mGal)',
    magnetics_mean:        'Magnetic Anomaly (nT)',
    fault_length_total:    'Fault length total (km)',
    fault_length_holocene: 'Fault length Holocene (km)',
    dist_nearest_fault:    'Distance to nearest fault (km)',
    dist_nearest_holocene: 'Distance to nearest Holocene fault (km)',
  };
  const FEAT_KEYS = Object.keys(FEAT_LABELS).filter(k => GRID_HAS(k));

  // Default model = first one available (XGBoost score, then CNN, then ensemble)
  const DEFAULT_MODEL = GRID_HAS('ensemble_score') ? 'ensemble_score'
                      : GRID_HAS('cnn_score')       ? 'cnn_score'
                      : 'score';

  // ---------- State ----------
  const state = {
    theme: localStorage.getItem('gp.theme') || 'dark',
    pinMode: false,
    activePin: null,           // {lat, lon, ...derived}
    savedPins: JSON.parse(localStorage.getItem('gp.pins') || '[]'),
    layers: {
      hf:        { on: true,  opacity: 0.85, range: [0, 400] },
      bht:       { on: false, opacity: 0.55, range: [0, 400] },
      grav:      { on: false, opacity: 0.55, range: [-300, 80] },
      mag:       { on: false, opacity: 0.5,  range: [-1000, 1000] },
      faults:    { on: true,  opacity: 0.85, ages: new Set(D.AGE_KEYS) },
      sites:     { on: true,  opacity: 1,    types: new Set(['operating-power-plant','developing-power-plant','low-temp-hydrothermal']) },
      pred:      { on: true,  opacity: 0.85, model: DEFAULT_MODEL, threshold: 0.04, novelOnly: false, feature: null },
      coverage:  { on: false, opacity: 0.6,  layer: 'hf' },
    },
    dock: {
      open: true,
      tab: 'distributions',
    },
    leftOpen: true,
    // Starts closed: on first load it has nothing to show, and the map is the
    // point. Dropping a pin opens it automatically.
    rightOpen: false,
  };

  function saveTheme() { localStorage.setItem('gp.theme', state.theme); }
  function savePins()  { localStorage.setItem('gp.pins', JSON.stringify(state.savedPins)); }

  // ---------- Theme ----------
  document.documentElement.dataset.theme = state.theme;

  // ---------- Leaflet map ----------
  const map = L.map('map', {
    zoomControl: false,
    attributionControl: true,
    preferCanvas: true,
    minZoom: 4, maxZoom: 11,
    worldCopyJump: false,
  }).setView([39.5, -113.5], 5);

  // The background (land, water, roads, borders) is OpenFreeMap, which is free
  // and needs no API key. The data draws first and doesn't depend on it.
  const baseStyles = { dark: 'dark', light: 'positron' };
  const baseCredit = '<a href="https://openfreemap.org" target="_blank">OpenFreeMap</a>'
    + ' &copy; <a href="https://openmaptiles.org/" target="_blank">OpenMapTiles</a>'
    + ' &copy; <a href="https://www.openstreetmap.org/copyright" target="_blank">OpenStreetMap</a>';
  let baseLayer = null;

  async function swapBaseLayer() {
    if (!L.maplibreGL) return;                 // its scripts didn't load
    const theme = state.theme;
    const res = await fetch('https://tiles.openfreemap.org/styles/' + baseStyles[theme]);
    const style = await res.json();
    if (theme !== state.theme) return;         // switched again while loading
    style.layers = style.layers.filter(l => l.type !== 'symbol');   // no place names over the data
    if (baseLayer) { baseLayer.getMaplibreMap().setStyle(style); return; }
    const layer = L.maplibreGL({ style, attributionControl: { customAttribution: baseCredit } });
    try { layer.addTo(map); baseLayer = layer; }
    catch (e) { map.off(layer.getEvents(), layer); }   // no WebGL: plain background
  }
  document.addEventListener('DOMContentLoaded', swapBaseLayer);

  // ---------- Canvas overlay (single canvas for all data layers) ----------
  const DataCanvasLayer = L.Layer.extend({
    onAdd: function (m) {
      this._map = m;
      const canvas = this._canvas = L.DomUtil.create('canvas', 'gp-data-canvas');
      canvas.style.position = 'absolute';
      canvas.style.pointerEvents = 'none';
      m.getPanes().overlayPane.appendChild(canvas);
      m.on('viewreset zoom move moveend resize', this._reset, this);
      this._reset();
    },
    onRemove: function (m) {
      L.DomUtil.remove(this._canvas);
      m.off('viewreset zoom move moveend resize', this._reset, this);
    },
    _reset: function () {
      const size = this._map.getSize();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      this._canvas.width  = size.x * dpr;
      this._canvas.height = size.y * dpr;
      this._canvas.style.width  = size.x + 'px';
      this._canvas.style.height = size.y + 'px';
      const tl = this._map.containerPointToLayerPoint([0, 0]);
      L.DomUtil.setPosition(this._canvas, tl);
      this._dpr = dpr;
      this.redraw();
    },
    redraw: function () {
      if (!this._map) return;
      const ctx = this._canvas.getContext('2d');
      const dpr = this._dpr || 1;
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.clearRect(0, 0, this._canvas.width, this._canvas.height);
      ctx.scale(dpr, dpr);
      drawAll(ctx, this._map);
    },
  });
  // ---------- Color scales (defined before layer init) ----------
  function lerp(a, b, t) { return a + (b - a) * t; }
  function rgb(r, g, b, a = 1) { return `rgba(${r|0},${g|0},${b|0},${a})`; }

  const MAGMA = [
    [12, 8, 30], [60, 18, 80], [130, 30, 110], [200, 60, 90],
    [240, 110, 60], [255, 170, 50], [255, 230, 130],
  ];
  const PLASMA = [
    [13, 8, 135], [75, 3, 161], [125, 3, 168], [168, 34, 150],
    [203, 70, 121], [229, 107, 93], [248, 148, 65], [253, 195, 40], [240, 249, 33],
  ];
  const RDBU = [
    [33, 102, 172], [67, 147, 195], [146, 197, 222], [209, 229, 240],
    [253, 219, 199], [244, 165, 130], [214, 96, 77], [178, 24, 43],
  ];
  function colorScale(stops, t) {
    t = Math.max(0, Math.min(1, t));
    const n = stops.length - 1;
    const i = Math.min(Math.floor(t * n), n - 1);
    const f = t * n - i;
    const a = stops[i], b = stops[i + 1];
    return [lerp(a[0], b[0], f), lerp(a[1], b[1], f), lerp(a[2], b[2], f)];
  }
  const AGE_HEX = {
    'Holocene (latest Quat + historic)': '#ff5a4a',
    'Late Quaternary':                   '#ff9a3c',
    'Middle and late Quaternary':        '#ffd266',
    'Undifferentiated Quaternary':       '#7fbfda',
    'Other':                             '#8a8f99',
  };
  const SITE_HEX = {
    'operating-power-plant':  '#ff5a4a',
    'developing-power-plant': '#ff9a3c',
    'low-temp-hydrothermal':  '#58d68d',
  };

  const dataLayer = new DataCanvasLayer().addTo(map);

  // ---------- Drawing ----------
  function drawAll(ctx, m) {
    const z = m.getZoom();
    const sizeFactor = Math.max(0.6, (z - 4) / 7);

    // Predictions / feature grid (drawn first, under everything)
    if (state.layers.pred.on) drawPredictions(ctx, m, sizeFactor);

    // Coverage (translucent overlay)
    if (state.layers.coverage.on) drawCoverage(ctx, m);

    // Gravity / Mag (large soft dots)
    if (state.layers.grav.on) drawScalar(ctx, m, D.grav, 'mgal', state.layers.grav, RDBU, 5 * sizeFactor);
    if (state.layers.mag.on)  drawScalar(ctx, m, D.mag, 'nT', state.layers.mag, RDBU, 4 * sizeFactor);

    // BHT
    if (state.layers.bht.on) drawHFLike(ctx, m, D.bht, 'well_ave_hf', state.layers.bht, 2.5 * sizeFactor);

    // HF (equilibrium)
    if (state.layers.hf.on) drawHFLike(ctx, m, D.hf, 'heat_flow', state.layers.hf, 3.5 * sizeFactor);

    // Faults
    if (state.layers.faults.on) drawFaults(ctx, m);

    // Sites
    if (state.layers.sites.on) drawSites(ctx, m, sizeFactor);
  }

  // Quantile cache for feature-grid coloring (computed lazily, reused).
  const featRangeCache = {};
  function featRange(key) {
    if (featRangeCache[key]) return featRangeCache[key];
    const arr = GRID[key];
    if (!arr) return [0, 1];
    const xs = [];
    for (let i = 0; i < arr.length; i++) {
      const v = arr[i];
      if (v != null && isFinite(v)) xs.push(v);
    }
    xs.sort((a, b) => a - b);
    const lo = xs[Math.floor(xs.length * 0.02)] ?? 0;
    const hi = xs[Math.floor(xs.length * 0.98)] ?? 1;
    return (featRangeCache[key] = [lo, hi]);
  }

  function drawPredictions(ctx, m, sf) {
    const cfg = state.layers.pred;
    const featMode = !!cfg.feature;
    const col = featMode ? cfg.feature : cfg.model;
    const arr = GRID[col];
    if (!arr) return;
    const isNovel = GRID.is_novel || [];
    const isGeo = GRID.is_geothermal || [];
    const lats = GRID.lat, lons = GRID.lon;
    const size = m.getSize();
    const RES = 0.1;  // real grid resolution (matches feature_engineering)
    const p1 = m.latLngToContainerPoint([0, 0]);
    const p2 = m.latLngToContainerPoint([RES, RES]);
    const px = Math.abs(p2.x - p1.x);
    const py = Math.abs(p2.y - p1.y);
    ctx.globalAlpha = cfg.opacity;

    // Coloring strategy
    let lo = 0, hi = 0.1, scale = PLASMA;
    if (featMode) {
      [lo, hi] = featRange(col);
      scale = RDBU; // diverging like app.py:cb_feat_grid (RdYlBu_r)
    }

    for (let i = 0; i < arr.length; i++) {
      const v = arr[i];
      if (v == null || !isFinite(v)) continue;
      if (!featMode && v < cfg.threshold) continue;
      if (cfg.novelOnly && !featMode && isNovel[i] !== 1) continue;
      const pt = m.latLngToContainerPoint([lats[i], lons[i]]);
      if (pt.x < -px || pt.y < -py || pt.x > size.x + px || pt.y > size.y + py) continue;
      let t;
      if (featMode) {
        t = (v - lo) / (hi - lo);
      } else {
        t = Math.min(1, v / 0.1);
      }
      t = Math.max(0, Math.min(1, t));
      const [r, g, b] = colorScale(scale, t);
      ctx.fillStyle = rgb(r, g, b, featMode ? 0.7 : 0.55);
      ctx.fillRect(pt.x - px / 2, pt.y - py / 2, px + 0.5, py + 0.5);
    }
    ctx.globalAlpha = 1;
  }

  // Coverage: 0.2 deg histogram of HF/BHT/grav/sites (mirrors app.py:_cov)
  function drawCoverage(ctx, m) {
    const cfg = state.layers.coverage;
    const cov = D.coverage;
    if (!cov || !cov[cfg.layer]) return;
    const grid = cov[cfg.layer];           // rows = lat (y), cols = lon (x)
    const lons = cov.lons, lats = cov.lats;
    const RES = 0.2;
    const p1 = m.latLngToContainerPoint([0, 0]);
    const p2 = m.latLngToContainerPoint([RES, RES]);
    const px = Math.abs(p2.x - p1.x);
    const py = Math.abs(p2.y - p1.y);
    let cmax = 0;
    for (let r = 0; r < grid.length; r++) for (let c = 0; c < grid[0].length; c++) if (grid[r][c] > cmax) cmax = grid[r][c];
    if (cmax <= 0) return;
    const size = m.getSize();
    ctx.globalAlpha = cfg.opacity;
    for (let r = 0; r < grid.length; r++) {
      for (let c = 0; c < grid[0].length; c++) {
        const v = grid[r][c];
        if (!v) continue;
        const pt = m.latLngToContainerPoint([lats[r], lons[c]]);
        if (pt.x < -px || pt.y < -py || pt.x > size.x + px || pt.y > size.y + py) continue;
        const t = Math.min(1, v / cmax);
        const [rr, gg, bb] = colorScale(MAGMA, t);
        ctx.fillStyle = rgb(rr, gg, bb, 0.7);
        ctx.fillRect(pt.x - px / 2, pt.y - py / 2, px + 0.5, py + 0.5);
      }
    }
    ctx.globalAlpha = 1;
  }

  function drawHFLike(ctx, m, arr, key, cfg, baseR) {
    const [lo, hi] = cfg.range;
    const size = m.getSize();
    ctx.globalAlpha = cfg.opacity;
    for (let i = 0; i < arr.length; i++) {
      const d = arr[i];
      if (d[key] < lo || d[key] > hi) continue;
      const pt = m.latLngToContainerPoint([d.lat, d.lon]);
      if (pt.x < -10 || pt.y < -10 || pt.x > size.x + 10 || pt.y > size.y + 10) continue;
      const t = Math.max(0, Math.min(1, (d[key] - 30) / 170));
      const [r, g, b] = colorScale(MAGMA, t);
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, baseR, 0, Math.PI * 2);
      ctx.fillStyle = rgb(r, g, b, 0.85);
      ctx.fill();
    }
    ctx.globalAlpha = 1;
  }

  function drawScalar(ctx, m, arr, key, cfg, scale, baseR) {
    const [lo, hi] = cfg.range;
    const size = m.getSize();
    ctx.globalAlpha = cfg.opacity;
    for (let i = 0; i < arr.length; i++) {
      const d = arr[i];
      const v = d[key];
      const pt = m.latLngToContainerPoint([d.lat, d.lon]);
      if (pt.x < -10 || pt.y < -10 || pt.x > size.x + 10 || pt.y > size.y + 10) continue;
      const t = Math.max(0, Math.min(1, (v - lo) / (hi - lo)));
      const [r, g, b] = colorScale(scale, t);
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, baseR, 0, Math.PI * 2);
      ctx.fillStyle = rgb(r, g, b, 0.7);
      ctx.fill();
    }
    ctx.globalAlpha = 1;
  }

  function drawFaults(ctx, m) {
    const cfg = state.layers.faults;
    ctx.globalAlpha = cfg.opacity;
    ctx.lineWidth = 1.2;
    // Compact encoding: D.faults[age] = [lat, lon, lat, lon, null, null, ...]
    // null pairs are polyline breaks ("MoveTo").
    for (const age of D.AGE_KEYS) {
      if (!cfg.ages.has(age)) continue;
      const flat = D.faults[age];
      if (!flat || !flat.length) continue;
      ctx.strokeStyle = AGE_HEX[age] || '#999';
      ctx.beginPath();
      let needMove = true;
      for (let i = 0; i < flat.length; i += 2) {
        const la = flat[i], lo = flat[i + 1];
        if (la == null) { needMove = true; continue; }
        const pt = m.latLngToContainerPoint([la, lo]);
        if (needMove) { ctx.moveTo(pt.x, pt.y); needMove = false; }
        else ctx.lineTo(pt.x, pt.y);
      }
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
  }

  function drawSites(ctx, m, sf) {
    const cfg = state.layers.sites;
    const r = 5 * Math.max(0.7, sf);
    for (const s of D.sites) {
      if (!cfg.types.has(s.type)) continue;
      const pt = m.latLngToContainerPoint([s.lat, s.lon]);
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, r + 1.2, 0, Math.PI * 2);
      ctx.fillStyle = 'rgba(11,14,18,0.85)';
      ctx.fill();
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, r, 0, Math.PI * 2);
      ctx.fillStyle = SITE_HEX[s.type] || '#fff';
      ctx.fill();
      ctx.lineWidth = 1.2;
      ctx.strokeStyle = 'rgba(255,255,255,0.7)';
      ctx.stroke();
    }
  }

  // ---------- Pinpoint logic ----------
  let activeMarker = null;

  function nearest(arr, lat, lon, key) {
    let best = null, bd = Infinity;
    for (const d of arr) {
      const dl = (d.lat - lat), dn = (d.lon - lon);
      const dd = dl * dl + dn * dn;
      if (dd < bd) { bd = dd; best = d; }
    }
    return best ? best[key] : null;
  }
  function nearestObj(arr, lat, lon) {
    let best = null, bd = Infinity;
    for (const d of arr) {
      const dl = (d.lat - lat), dn = (d.lon - lon);
      const dd = dl * dl + dn * dn;
      if (dd < bd) { bd = dd; best = d; }
    }
    return { obj: best, distDeg: Math.sqrt(bd) };
  }
  function kmDist(lat1, lon1, lat2, lon2) {
    const dlat = (lat2 - lat1) * 111;
    const dlon = (lon2 - lon1) * 111 * Math.cos(((lat1 + lat2) / 2) * Math.PI / 180);
    return Math.sqrt(dlat * dlat + dlon * dlon);
  }

  // Find nearest grid cell index by (lat,lon) — single pass over columnar arrays.
  function nearestGridIdx(lat, lon) {
    const lats = GRID.lat, lons = GRID.lon;
    let best = -1, bd = Infinity;
    for (let i = 0; i < lats.length; i++) {
      const dd = (lats[i] - lat) ** 2 + (lons[i] - lon) ** 2;
      if (dd < bd) { bd = dd; best = i; }
    }
    return best;
  }

  function gridCellAt(idx) {
    if (idx < 0) return null;
    const out = {};
    for (const k of Object.keys(GRID)) out[k] = GRID[k][idx];
    return out;
  }

  function makeLocationDetail(lat, lon, name) {
    const gi = nearestGridIdx(lat, lon);
    const cell = gridCellAt(gi);
    const hf  = nearest(D.hf,  lat, lon, 'heat_flow');
    const bht = nearest(D.bht, lat, lon, 'well_ave_hf');
    const grav = nearest(D.grav, lat, lon, 'mgal');
    const mag = nearest(D.mag,  lat, lon, 'nT');
    const ns = nearestObj(D.sites, lat, lon);
    const distSiteKm = ns.obj ? kmDist(lat, lon, ns.obj.lat, ns.obj.lon) : null;

    // Nearest fault — scan flat arrays per age
    let bestAge = null, bestFd = Infinity;
    for (const age of D.AGE_KEYS) {
      const flat = D.faults[age];
      if (!flat) continue;
      for (let i = 0; i < flat.length; i += 2) {
        const la = flat[i], lo = flat[i + 1];
        if (la == null) continue;
        const dd = (la - lat) ** 2 + (lo - lon) ** 2;
        if (dd < bestFd) { bestFd = dd; bestAge = age; }
      }
    }
    const distFaultKm = bestAge ? Math.sqrt(bestFd) * 111 : null;

    // SHAP lookup — payload is keyed by row index
    let shap = null;
    if (D.shap && D.shap.by_idx && D.shap.feats) {
      const entries = D.shap.by_idx[gi];
      if (entries) {
        shap = entries.map(([fi, val]) => ({ feature: D.shap.feats[fi], value: val }));
      }
    }

    return {
      lat, lon, name: name || `Location ${state.savedPins.length + 1}`,
      gridIdx:  gi,
      score:    cell ? (cell.score ?? 0) : 0,
      cnn:      cell ? (cell.cnn_score ?? 0) : 0,
      ensemble: cell ? (cell.ensemble_score ?? cell.score ?? 0) : 0,
      cell,
      hf, bht, grav, mag,
      nearestSite: ns.obj,
      distSiteKm,
      faultAge: bestAge,
      distFaultKm,
      isNovel: cell ? cell.is_novel === 1 : false,
      shap,
    };
  }

  // ---------- DOM utilities ----------
  const $ = (s, p) => (p || document).querySelector(s);
  const $$ = (s, p) => Array.from((p || document).querySelectorAll(s));

  function setPinMode(on) {
    state.pinMode = on;
    document.body.classList.toggle('pin-mode', on);
    $('#tool-pin').classList.toggle('active', on);
  }

  function setActivePin(detail) {
    state.activePin = detail;
    if (activeMarker) { map.removeLayer(activeMarker); activeMarker = null; }
    if (detail) {
      activeMarker = L.marker([detail.lat, detail.lon], {
        icon: L.divIcon({
          className: '',
          html: '<div class="pin-marker"><div class="pin-pulse"></div><div class="pin-body"></div></div>',
          iconSize: [22, 22], iconAnchor: [11, 22],
        }),
      }).addTo(map);
      if (!state.rightOpen) toggleRight();
    } else if (state.rightOpen) {
      toggleRight();
    }
    renderRight();
  }

  function showToast(html) {
    const el = $('#toast');
    el.innerHTML = html;
    el.classList.add('show');
    clearTimeout(showToast._t);
    showToast._t = setTimeout(() => el.classList.remove('show'), 2200);
  }

  // ---------- Map events ----------
  map.on('click', (e) => {
    if (!state.pinMode) return;
    const detail = makeLocationDetail(e.latlng.lat, e.latlng.lng);
    setActivePin(detail);
  });

  map.on('mousemove', (e) => {
    $('#coord-readout').innerHTML =
      `<span class="label">LAT</span><strong>${e.latlng.lat.toFixed(4)}°</strong>` +
      `<span class="label">LON</span><strong>${e.latlng.lng.toFixed(4)}°</strong>` +
      `<span class="label">Z</span><strong>${map.getZoom()}</strong>`;
  });

  // ---------- Render: top bar + sidebars ----------
  function fmtNum(n, d = 1) {
    if (n == null || isNaN(n)) return '—';
    return Number(n).toFixed(d).replace(/\.0+$/, '');
  }
  function fmtCount(n) {
    return n.toLocaleString();
  }

  function renderTopbar() {
    const s = D.stats || {};
    const faultsTotal = s.faults_simplified ?? Object.values(D.faults).reduce((a, f) => a + (f.length / 2 | 0), 0);
    $('#status-counts').innerHTML =
      `<span class="pill"><span class="dot"></span>${fmtCount(s.hf ?? D.hf.length)} HF</span>` +
      `<span class="pill">${fmtCount(s.bht ?? D.bht.length)} BHT</span>` +
      `<span class="pill">${fmtCount(s.grav_binned ?? D.grav.length)} grav</span>` +
      `<span class="pill">${fmtCount(s.mag_binned ?? D.mag.length)} mag</span>` +
      `<span class="pill">${fmtCount(faultsTotal)} faults</span>` +
      `<span class="pill">${fmtCount(s.sites ?? D.sites.length)} sites</span>` +
      `<span class="pill">${fmtCount(s.grid ?? GRID_N)} cells</span>`;
  }

  function renderLeft() {
    const lyr = state.layers;
    const html = `
      <div class="panel-section">
        <div class="panel-header" data-toggle="layers">
          <h3>Layers</h3>
          <span class="chev">▾</span>
        </div>
        <div class="panel-body">
          ${layerRow('hf',     'Heat flow',       'equilibrium · ' + fmtCount(D.hf.length), magmaSwatch())}
          ${layerDetail('hf',  rangeSlider('hf', 0, 400, lyr.hf.range, 'mW/m²') + opacitySlider('hf', lyr.hf.opacity))}
          ${layerRow('bht',    'BHT',             'wells · ' + fmtCount(D.bht.length), magmaSwatch())}
          ${layerDetail('bht', rangeSlider('bht', 0, 400, lyr.bht.range, 'mW/m²') + opacitySlider('bht', lyr.bht.opacity))}
          ${layerRow('grav',   'Gravity',         'Bouguer · ' + fmtCount(D.grav.length), divSwatch())}
          ${layerDetail('grav', rangeSlider('grav', -350, 80, lyr.grav.range, 'mGal') + opacitySlider('grav', lyr.grav.opacity))}
          ${layerRow('mag',    'Magnetics',       'anomaly · ' + fmtCount(D.mag.length), divSwatch())}
          ${layerDetail('mag', rangeSlider('mag', -1500, 2500, lyr.mag.range, 'nT', 100) + opacitySlider('mag', lyr.mag.opacity))}
          ${layerRow('faults', 'Faults',          'Quaternary · ' + fmtCount((D.stats?.faults_simplified) ?? Object.values(D.faults).reduce((a,f)=>a+(f.length/2|0),0)), '<span class="swatch" style="background:linear-gradient(90deg,#ff5a4a,#ff9a3c,#ffd266,#7fbfda)"></span>')}
          ${layerDetail('faults', faultAgeChecks() + opacitySlider('faults', lyr.faults.opacity))}
          ${layerRow('sites',  'Known sites',     fmtCount(D.sites.length) + ' geothermal', '<span class="swatch" style="background:#ff5a4a"></span>')}
          ${layerDetail('sites', siteTypeChecks() + opacitySlider('sites', lyr.sites.opacity))}
          ${layerRow('pred',   'Predictions',     'ML score grid · ' + fmtCount(GRID_N), '<span class="swatch" style="background:linear-gradient(90deg,#0d0887,#cc4778,#f89540,#f0f921)"></span>')}
          ${layerDetail('pred', predControls())}
          ${layerRow('coverage', 'Data coverage', '0.2° density', '<span class="swatch" style="background:linear-gradient(90deg,#0c081e,#3c1250,#821e6e,#c83c5a,#f06a3c,#ffaa32,#ffe682)"></span>')}
          ${layerDetail('coverage', coverageControls())}
        </div>
      </div>

      <div class="panel-section">
        <div class="panel-header" data-toggle="basemap">
          <h3>Basemap</h3>
          <span class="chev">▾</span>
        </div>
        <div class="panel-body">
          <div class="segmented" id="theme-seg">
            <button data-theme="dark" class="${state.theme==='dark'?'on':''}">Dark</button>
            <button data-theme="light" class="${state.theme==='light'?'on':''}">Light</button>
          </div>
        </div>
      </div>

      <div class="panel-section">
        <div class="panel-header" data-toggle="pins">
          <h3>Saved locations · <span class="dim">${state.savedPins.length}</span></h3>
          <span class="chev">▾</span>
        </div>
        <div class="panel-body" style="padding:0 6px 12px">
          ${state.savedPins.length ? '' : '<div class="empty-pins">Drop a pin (P) to start tracking targets.</div>'}
          <div class="pin-list">
            ${state.savedPins.map((p, i) => `
              <div class="pin-item ${state.activePin && state.activePin.lat===p.lat && state.activePin.lon===p.lon ? 'active' : ''}" data-pin-idx="${i}">
                <span class="pin-color"></span>
                <div class="meta">
                  <div class="name">${escapeHtml(p.name)}</div>
                  <div class="coords">${p.lat.toFixed(3)}°, ${p.lon.toFixed(3)}°</div>
                </div>
                <div class="score">${(p.score * 100).toFixed(1)}%</div>
                <div class="del" data-del-idx="${i}" title="Remove">✕</div>
              </div>`).join('')}
          </div>
        </div>
      </div>
    `;
    $('#left').innerHTML = html;
    bindLeftEvents();
  }

  function escapeHtml(s) {
    return String(s).replace(/[<>&"']/g, c => ({'<':'&lt;','>':'&gt;','&':'&amp;','"':'&quot;',"'":'&#39;'}[c]));
  }

  function magmaSwatch() {
    return '<span class="swatch" style="background:linear-gradient(90deg,#0c081e,#3c1250,#821e6e,#c83c5a,#f06a3c,#ffaa32,#ffe682)"></span>';
  }
  function divSwatch() {
    return '<span class="swatch" style="background:linear-gradient(90deg,#2166ac,#92c5de,#f7f7f7,#f4a582,#b2182b)"></span>';
  }

  function layerRow(key, name, sub, swatch) {
    const cfg = state.layers[key];
    return `
      <div class="layer-row ${cfg.on?'on':''}" data-layer="${key}">
        ${swatch}
        <div class="layer-meta">
          <div class="lname">${name}</div>
          <div class="lcount">${sub}</div>
        </div>
        <div class="toggle"></div>
        <div class="dim" data-expand="${key}" style="cursor:pointer;text-align:center">›</div>
      </div>`;
  }
  function layerDetail(key, inner) {
    return `<div class="layer-detail" data-detail="${key}">${inner}</div>`;
  }

  function rangeSlider(key, min, max, val, unit, step) {
    step = step || 1;
    return `
      <label class="lab"><span>Range (${unit})</span><span class="v">${val[0]} – ${val[1]}</span></label>
      <div class="dual-range" data-dual="${key}" data-min="${min}" data-max="${max}" data-step="${step}">
        <div class="track"></div>
        <div class="fill"></div>
        <input type="range" min="${min}" max="${max}" step="${step}" value="${val[0]}" data-side="lo">
        <input type="range" min="${min}" max="${max}" step="${step}" value="${val[1]}" data-side="hi">
      </div>`;
  }

  function opacitySlider(key, val) {
    return `
      <label class="lab"><span>Opacity</span><span class="v">${Math.round(val*100)}%</span></label>
      <input type="range" min="0" max="100" value="${Math.round(val*100)}" data-opacity="${key}">`;
  }

  function faultAgeChecks() {
    const ages = state.layers.faults.ages;
    return D.AGE_KEYS.map(a => `
      <div class="chk-row ${ages.has(a) ? 'on' : ''}" data-age="${a}">
        <span class="chk"></span>
        <span class="swatch-mini" style="background:${AGE_HEX[a]}"></span>
        <span>${a}</span>
      </div>`).join('');
  }
  function siteTypeChecks() {
    const types = state.layers.sites.types;
    const labels = {
      'operating-power-plant':  'Operating power plant',
      'developing-power-plant': 'Developing',
      'low-temp-hydrothermal':  'Low-temp hydrothermal',
    };
    return Object.keys(labels).map(t => `
      <div class="chk-row ${types.has(t) ? 'on' : ''}" data-site-type="${t}">
        <span class="chk"></span>
        <span class="swatch-mini" style="background:${SITE_HEX[t]}"></span>
        <span>${labels[t]}</span>
      </div>`).join('');
  }

  function predControls() {
    const cfg = state.layers.pred;
    const hasCnn = GRID_HAS('cnn_score');
    const hasEns = GRID_HAS('ensemble_score');
    return `
      <label class="lab"><span>Color by</span></label>
      <select class="select" data-pred-feature>
        <option value="">— Model score —</option>
        ${FEAT_KEYS.map(k => `<option value="${k}" ${cfg.feature===k?'selected':''}>${FEAT_LABELS[k]}</option>`).join('')}
      </select>
      <label class="lab" style="margin-top:8px"><span>Model</span></label>
      <div class="segmented" data-pred-model>
        <button data-model="score" class="${cfg.model==='score'?'on':''}">XGBoost</button>
        ${hasCnn ? `<button data-model="cnn_score" class="${cfg.model==='cnn_score'?'on':''}">CNN</button>` : ''}
        ${hasEns ? `<button data-model="ensemble_score" class="${cfg.model==='ensemble_score'?'on':''}">Ensemble</button>` : ''}
      </div>
      <label class="lab"><span>Score threshold</span><span class="v">${cfg.threshold.toFixed(3)}</span></label>
      <input type="range" min="0" max="0.15" step="0.002" value="${cfg.threshold}" data-pred-thresh>
      <div class="chk-row ${cfg.novelOnly?'on':''}" data-pred-novel style="margin-top:6px">
        <span class="chk"></span>
        <span>Novel cells only (>50 km from known)</span>
      </div>
      ${opacitySlider('pred', cfg.opacity)}`;
  }

  function coverageControls() {
    const cfg = state.layers.coverage;
    const layers = [
      ['hf',    'Equilibrium HF'],
      ['bht',   'BHT'],
      ['grav',  'Gravity (log)'],
      ['sites', 'Known sites'],
    ];
    return `
      <label class="lab"><span>Layer</span></label>
      <div class="segmented" data-cov-layer>
        ${layers.map(([k, l]) => `<button data-cov="${k}" class="${cfg.layer===k?'on':''}">${l}</button>`).join('')}
      </div>
      ${opacitySlider('coverage', cfg.opacity)}`;
  }

  function bindLeftEvents() {
    // Section collapse
    $$('.panel-header[data-toggle]').forEach(h => h.addEventListener('click', () => {
      h.parentElement.classList.toggle('collapsed');
    }));

    // Layer toggle. Detail panel can only be opened when the layer is on;
    // toggling a layer off auto-collapses its detail.
    $$('.layer-row[data-layer]').forEach(row => {
      row.addEventListener('click', (e) => {
        const k = row.dataset.layer;
        if (e.target.dataset.expand) {
          if (!state.layers[k].on) return;          // disabled → ignore
          row.classList.toggle('show-detail');
          return;
        }
        state.layers[k].on = !state.layers[k].on;
        row.classList.toggle('on', state.layers[k].on);
        if (!state.layers[k].on) row.classList.remove('show-detail');
        dataLayer.redraw();
        renderLegend();
      });
    });

    // Dual-range sliders
    $$('.dual-range').forEach(dr => {
      const key = dr.dataset.dual;
      const lo = dr.querySelector('[data-side="lo"]');
      const hi = dr.querySelector('[data-side="hi"]');
      const fill = dr.querySelector('.fill');
      const min = +dr.dataset.min, max = +dr.dataset.max;
      function update() {
        let a = +lo.value, b = +hi.value;
        if (a > b) [a, b] = [b, a];
        state.layers[key].range = [a, b];
        const pa = (a - min) / (max - min) * 100;
        const pb = (b - min) / (max - min) * 100;
        fill.style.left = pa + '%';
        fill.style.width = (pb - pa) + '%';
        const lab = dr.parentElement.querySelector('.lab .v');
        if (lab) lab.textContent = `${a} – ${b}`;
        dataLayer.redraw();
      }
      lo.addEventListener('input', update);
      hi.addEventListener('input', update);
      update();
    });

    // Opacity sliders
    $$('input[data-opacity]').forEach(s => {
      s.addEventListener('input', () => {
        const k = s.dataset.opacity;
        state.layers[k].opacity = +s.value / 100;
        s.parentElement.querySelector('.lab .v').textContent = s.value + '%';
        dataLayer.redraw();
      });
    });

    // Fault age toggles
    $$('[data-age]').forEach(el => el.addEventListener('click', () => {
      const a = el.dataset.age;
      const set = state.layers.faults.ages;
      if (set.has(a)) set.delete(a); else set.add(a);
      el.classList.toggle('on');
      dataLayer.redraw();
    }));
    // Site type toggles
    $$('[data-site-type]').forEach(el => el.addEventListener('click', () => {
      const t = el.dataset.siteType;
      const set = state.layers.sites.types;
      if (set.has(t)) set.delete(t); else set.add(t);
      el.classList.toggle('on');
      dataLayer.redraw();
    }));
    // Pred model
    const seg = $('[data-pred-model]');
    if (seg) {
      seg.querySelectorAll('button').forEach(b => b.addEventListener('click', () => {
        seg.querySelectorAll('button').forEach(x => x.classList.remove('on'));
        b.classList.add('on');
        state.layers.pred.model = b.dataset.model;
        dataLayer.redraw();
        renderRight(); // pred score may be displayed
      }));
    }
    const t = $('[data-pred-thresh]');
    if (t) t.addEventListener('input', () => {
      state.layers.pred.threshold = +t.value;
      t.parentElement.querySelector('.lab .v').textContent = (+t.value).toFixed(3);
      dataLayer.redraw();
    });
    const nov = $('[data-pred-novel]');
    if (nov) nov.addEventListener('click', () => {
      state.layers.pred.novelOnly = !state.layers.pred.novelOnly;
      nov.classList.toggle('on');
      dataLayer.redraw();
    });
    // Feature-grid select (color predictions by an engineered feature)
    const featSel = $('[data-pred-feature]');
    if (featSel) featSel.addEventListener('change', () => {
      state.layers.pred.feature = featSel.value || null;
      dataLayer.redraw();
      renderLegend();
    });
    // Coverage layer segmented control
    const covSeg = $('[data-cov-layer]');
    if (covSeg) {
      covSeg.querySelectorAll('button').forEach(b => b.addEventListener('click', () => {
        covSeg.querySelectorAll('button').forEach(x => x.classList.remove('on'));
        b.classList.add('on');
        state.layers.coverage.layer = b.dataset.cov;
        dataLayer.redraw();
      }));
    }

    // Theme
    $$('#theme-seg button').forEach(b => b.addEventListener('click', () => {
      state.theme = b.dataset.theme;
      saveTheme();
      document.documentElement.dataset.theme = state.theme;
      $$('#theme-seg button').forEach(x => x.classList.remove('on'));
      b.classList.add('on');
      swapBaseLayer();
      renderCharts();
    }));

    // Pin items
    $$('.pin-item[data-pin-idx]').forEach(el => {
      el.addEventListener('click', (e) => {
        if (e.target.closest('[data-del-idx]')) return;
        const idx = +el.dataset.pinIdx;
        const p = state.savedPins[idx];
        map.flyTo([p.lat, p.lon], Math.max(map.getZoom(), 7), { duration: 0.7 });
        setActivePin(makeLocationDetail(p.lat, p.lon, p.name));
      });
    });
    $$('[data-del-idx]').forEach(el => el.addEventListener('click', (e) => {
      e.stopPropagation();
      const idx = +el.dataset.delIdx;
      state.savedPins.splice(idx, 1);
      savePins();
      renderLeft();
    }));
  }

  // ---------- Right panel ----------
  function renderRight() {
    if (!state.activePin) {
      $('#right').innerHTML = `
        <div class="detail-empty">
          <div class="ico">
            <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6"><path d="M12 21s-7-7.5-7-12a7 7 0 1 1 14 0c0 4.5-7 12-7 12z"/><circle cx="12" cy="9" r="2.5"/></svg>
          </div>
          <h3>No location selected</h3>
          <p>Press <kbd>P</kbd> or click the pin tool, then click anywhere on the map to inspect heat flow, gravity, faults, and prediction scores at that point.</p>
        </div>`;
      return;
    }
    const p = state.activePin;
    const score = p[ {'score':'score','cnn_score':'cnn','ensemble_score':'ensemble'}[state.layers.pred.model] || 'ensemble' ];
    const pct = Math.min(100, score * 1000); // 0..0.1 → 0..100
    const verdict = score >= 0.06 ? 'high' : score >= 0.025 ? 'med' : 'low';
    const verdictLabel = verdict === 'high' ? 'High prospectivity' : verdict === 'med' ? 'Moderate signal' : 'Low signal';
    const modelLabel = {'score':'XGBoost','cnn_score':'CNN','ensemble_score':'Ensemble'}[state.layers.pred.model];

    $('#right').innerHTML = `
      <div class="detail-head">
        <div class="pin">
          <svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor"><path d="M12 2a7 7 0 0 0-7 7c0 5 7 13 7 13s7-8 7-13a7 7 0 0 0-7-7zm0 9.5A2.5 2.5 0 1 1 12 6.5a2.5 2.5 0 0 1 0 5z"/></svg>
        </div>
        <div style="flex:1;min-width:0">
          <h2 contenteditable="true" data-pin-name>${escapeHtml(p.name)}</h2>
          <div class="coords">${p.lat.toFixed(4)}°, ${p.lon.toFixed(4)}°${p.isNovel ? ' · <span style="color:var(--accent-2)">novel</span>' : ''}</div>
        </div>
        <div class="x" data-close>✕</div>
      </div>

      <div class="score-card">
        <div class="label">${modelLabel} prospectivity score</div>
        <div class="value">${score.toFixed(4)}<span class="pct">${pct.toFixed(1)} / 100 percentile</span></div>
        <div class="bar"><div class="fill" style="width:${pct}%"></div></div>
        <div class="meta">
          <span class="verdict ${verdict}">● ${verdictLabel}</span>
          <span>XGB ${p.score.toFixed(3)} · CNN ${p.cnn.toFixed(3)} · Ens ${p.ensemble.toFixed(3)}</span>
        </div>
      </div>

      <div class="detail-section-title">Geophysics at point</div>
      <table class="kvtable">
        <tr><td class="k">Heat flow (eq.)</td><td class="v">${fmtNum(p.hf, 1)}<span class="unit">mW/m²</span></td></tr>
        <tr><td class="k">BHT heat flow</td><td class="v">${fmtNum(p.bht, 1)}<span class="unit">mW/m²</span></td></tr>
        <tr><td class="k">Bouguer gravity</td><td class="v">${fmtNum(p.grav, 1)}<span class="unit">mGal</span></td></tr>
        <tr><td class="k">Magnetic anomaly</td><td class="v">${fmtNum(p.mag, 0)}<span class="unit">nT</span></td></tr>
      </table>

      <div class="detail-section-title">Structural context</div>
      <table class="kvtable">
        <tr><td class="k">Nearest fault</td><td class="v">${p.faultAge ? escapeHtml(p.faultAge.split(' (')[0]) : '—'}</td></tr>
        <tr><td class="k">Distance to fault</td><td class="v">${fmtNum(p.distFaultKm, 1)}<span class="unit">km</span></td></tr>
        <tr><td class="k">Nearest known site</td><td class="v">${p.nearestSite ? escapeHtml(p.nearestSite.name) : '—'}</td></tr>
        <tr><td class="k">Distance to site</td><td class="v">${fmtNum(p.distSiteKm, 1)}<span class="unit">km</span></td></tr>
      </table>

      ${p.shap && p.shap.length ? `
      <div class="detail-section-title">Why this score? <span class="dim" style="font-weight:400">SHAP top-${p.shap.length}</span></div>
      <div class="shap-bars" data-shap></div>
      ` : ''}

      <div class="detail-section-title">Where it sits in the dataset</div>
      <div class="spark" data-spark="hf"></div>
      <div class="spark" data-spark="grav"></div>
      <div class="spark" data-spark="score"></div>

      <div class="detail-actions">
        <button class="btn primary" data-save-pin>
          <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M19 21l-7-5-7 5V5a2 2 0 0 1 2-2h10a2 2 0 0 1 2 2z"/></svg>
          Save pin
        </button>
        <button class="btn ghost" data-export-pin>
          <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 3v12m0 0l-4-4m4 4l4-4M4 17v2a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-2"/></svg>
          Export
        </button>
      </div>
    `;
    bindRightEvents();
    drawSparks();
    drawShapBars();
  }

  function drawShapBars() {
    const p = state.activePin;
    const el = $('[data-shap]');
    if (!el || !p || !p.shap) return;
    const max = Math.max(...p.shap.map(s => Math.abs(s.value)), 0.001);
    el.innerHTML = p.shap.map(s => {
      const w = (Math.abs(s.value) / max) * 100;
      const pos = s.value >= 0;
      const color = pos ? '#ff5a4a' : '#4ec9ff';
      const label = (FEAT_LABELS[s.feature] || s.feature).split(' (')[0];
      return `
        <div class="shap-row">
          <div class="shap-label" title="${escapeHtml(s.feature)}">${escapeHtml(label)}</div>
          <div class="shap-track">
            <div class="shap-fill" style="background:${color};width:${w.toFixed(1)}%"></div>
          </div>
          <div class="shap-val ${pos ? 'pos' : 'neg'}">${pos ? '+' : ''}${s.value.toFixed(2)}</div>
        </div>`;
    }).join('');
  }

  function bindRightEvents() {
    $('[data-close]').addEventListener('click', () => setActivePin(null));
    $('[data-pin-name]').addEventListener('blur', (e) => {
      if (state.activePin) state.activePin.name = e.target.textContent.trim() || 'Unnamed';
    });
    $('[data-save-pin]').addEventListener('click', () => {
      if (!state.activePin) return;
      state.savedPins.unshift({
        ...state.activePin,
        name: state.activePin.name,
        nearestSite: state.activePin.nearestSite ? state.activePin.nearestSite.name : null,
      });
      if (state.savedPins.length > 50) state.savedPins.length = 50;
      savePins();
      showToast(`<span class="accent">Pinned</span> &nbsp;${escapeHtml(state.activePin.name)}`);
      renderLeft();
    });
    $('[data-export-pin]').addEventListener('click', () => {
      const blob = new Blob([JSON.stringify(state.activePin, null, 2)], { type: 'application/json' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url; a.download = `geoprospect-${state.activePin.lat.toFixed(3)}_${state.activePin.lon.toFixed(3)}.json`;
      a.click();
      URL.revokeObjectURL(url);
    });
  }

  function drawSparks() {
    const p = state.activePin;
    if (!p) return;
    const scoreArr = (GRID.ensemble_score || GRID.score).filter(v => v != null && isFinite(v));
    const scoreVal = (GRID.ensemble_score ? p.ensemble : p.score) ?? 0;
    let scoreMax = 0;
    for (let i = 0; i < scoreArr.length; i++) if (scoreArr[i] > scoreMax) scoreMax = scoreArr[i];
    const specs = [
      { key: 'hf',    label: 'Heat flow vs WUS distribution', val: p.hf,    arr: D.hf.map(d=>d.heat_flow), unit: 'mW/m²', max: 300 },
      { key: 'grav',  label: 'Gravity vs WUS distribution',   val: p.grav,  arr: D.grav.map(d=>d.mgal),    unit: 'mGal',  max: 80, min: -350 },
      { key: 'score', label: 'Prospectivity vs grid',         val: scoreVal, arr: scoreArr, unit: '', max: scoreMax || 1 },
    ];
    for (const s of specs) {
      const el = $(`[data-spark="${s.key}"]`);
      const min = s.min ?? Math.min(...s.arr);
      const max = s.max ?? Math.max(...s.arr);
      const bins = 32;
      const counts = new Array(bins).fill(0);
      for (const v of s.arr) {
        const t = (v - min) / (max - min);
        if (t < 0 || t > 1) continue;
        counts[Math.min(bins - 1, Math.floor(t * bins))]++;
      }
      const cmax = Math.max(...counts);
      el.innerHTML = `
        <div class="spark-label"><span>${s.label}</span><span class="vv">${fmtNum(s.val, s.key==='score'?3:1)} ${s.unit}</span></div>
        <canvas></canvas>`;
      const c = el.querySelector('canvas');
      const w = el.clientWidth - 20;
      const h = 48;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      c.width = w * dpr; c.height = h * dpr;
      c.style.width = w + 'px'; c.style.height = h + 'px';
      const ctx = c.getContext('2d');
      ctx.scale(dpr, dpr);
      const bw = w / bins;
      for (let i = 0; i < bins; i++) {
        const bh = (counts[i] / cmax) * (h - 4);
        ctx.fillStyle = 'rgba(78,201,255,0.5)';
        ctx.fillRect(i * bw + 0.5, h - bh, bw - 1, bh);
      }
      // marker line
      const t = (s.val - min) / (max - min);
      if (t >= 0 && t <= 1) {
        ctx.fillStyle = '#ff7a45';
        ctx.fillRect(t * w - 1, 0, 2, h);
        ctx.beginPath();
        ctx.arc(t * w, 6, 3, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }

  // ---------- Bottom dock charts ----------
  function renderDockTabs() {
    $$('.dock-tab').forEach(b => {
      b.classList.toggle('active', b.dataset.tab === state.dock.tab);
    });
  }

  function renderCharts() {
    const tab = state.dock.tab;
    const content = $('#dock-content');
    if (tab === 'distributions') {
      content.innerHTML = `
        <div class="chart-row">
          <div class="chart-card"><h4>Heat flow (eq.)</h4><div class="legend-mini"><span style="color:#ff9a3c">●</span> ${fmtCount(D.hf.length)} pts · μ=${fmtNum(mean(D.hf,'heat_flow'),0)} mW/m²</div><canvas data-chart="hf"></canvas></div>
          <div class="chart-card"><h4>BHT heat flow</h4><div class="legend-mini"><span style="color:#58d68d">●</span> ${fmtCount(D.bht.length)} pts · μ=${fmtNum(mean(D.bht,'well_ave_hf'),0)} mW/m²</div><canvas data-chart="bht"></canvas></div>
          <div class="chart-card"><h4>Bouguer gravity</h4><div class="legend-mini"><span style="color:#4ec9ff">●</span> ${fmtCount(D.grav.length)} pts · μ=${fmtNum(mean(D.grav,'mgal'),0)} mGal</div><canvas data-chart="grav"></canvas></div>
        </div>`;
      drawHist('[data-chart="hf"]',   D.hf.map(d=>d.heat_flow),  '#ff9a3c', 0, 300);
      drawHist('[data-chart="bht"]',  D.bht.map(d=>d.well_ave_hf),'#58d68d', 0, 300);
      drawHist('[data-chart="grav"]', D.grav.map(d=>d.mgal),     '#4ec9ff', -350, 80);
    } else if (tab === 'kde') {
      // Use precomputed KDE samples from build_data.py (mirrors app.py:cb_kde)
      const k = D.kde || { random: {}, sites: {} };
      const r = k.random || {}, ss = k.sites || {};
      content.innerHTML = `
        <div class="chart-row">
          <div class="chart-card"><h4>Heat flow density</h4><div class="legend-mini"><span style="color:#4ec9ff">●</span> random WUS &nbsp; <span style="color:#ff7a45">●</span> known sites</div><canvas data-kde="hf"></canvas></div>
          <div class="chart-card"><h4>Gravity density</h4><div class="legend-mini"><span style="color:#4ec9ff">●</span> random WUS &nbsp; <span style="color:#ff7a45">●</span> known sites</div><canvas data-kde="grav"></canvas></div>
          <div class="chart-card"><h4>Magnetics density</h4><div class="legend-mini"><span style="color:#4ec9ff">●</span> random WUS &nbsp; <span style="color:#ff7a45">●</span> known sites</div><canvas data-kde="mag"></canvas></div>
        </div>`;
      drawKDE('[data-kde="hf"]',   r.heat_flow || [], ss.heat_flow || [], 10, 300);
      drawKDE('[data-kde="grav"]', r.gravity   || [], ss.gravity   || [], -300, 100);
      drawKDE('[data-kde="mag"]',  r.magnetics || [], ss.magnetics || [], -600, 600);
    } else if (tab === 'top') {
      const scoreCol = state.layers.pred.model;
      const arr = GRID[scoreCol];
      if (!arr) { content.innerHTML = '<div class="empty-pins">No predictions available.</div>'; return; }
      const novelOnly = state.layers.pred.novelOnly;
      // Build (idx, score) pairs, filter, sort
      const idxs = [];
      for (let i = 0; i < arr.length; i++) {
        const v = arr[i];
        if (v == null || !isFinite(v)) continue;
        if (novelOnly && GRID.is_novel && GRID.is_novel[i] !== 1) continue;
        idxs.push(i);
      }
      idxs.sort((a, b) => arr[b] - arr[a]);
      const top = idxs.slice(0, 30);
      content.innerHTML = `
        <div style="height:100%;overflow:auto">
          <table class="kvtable" style="margin:0;width:100%">
            <thead>
              <tr style="color:var(--text-dim);text-transform:uppercase;font-size:10.5px;letter-spacing:0.06em">
                <td>#</td><td>Lon, Lat</td><td>Score</td><td>HF mean</td><td>Grav</td><td>Dist fault</td><td>Dist site</td><td>Novel</td><td></td>
              </tr>
            </thead>
            <tbody>
              ${top.map((i, k) => {
                const lat = GRID.lat[i], lon = GRID.lon[i];
                return `
                <tr data-fly="${lat},${lon}" style="cursor:pointer">
                  <td class="k mono">${k+1}</td>
                  <td class="mono">${lon.toFixed(2)}, ${lat.toFixed(2)}</td>
                  <td class="mono" style="color:var(--accent);font-weight:600">${arr[i].toFixed(4)}</td>
                  <td class="mono">${(GRID.hf_mean?.[i] ?? NaN).toFixed?.(0) ?? '—'}</td>
                  <td class="mono">${(GRID.gravity_mean?.[i] ?? NaN).toFixed?.(0) ?? '—'}</td>
                  <td class="mono">${(GRID.dist_nearest_fault?.[i] ?? NaN).toFixed?.(1) ?? '—'}</td>
                  <td class="mono">${(GRID.dist_to_nearest_site?.[i] ?? NaN).toFixed?.(0) ?? '—'}</td>
                  <td>${GRID.is_novel?.[i] === 1 ? '<span style="color:var(--accent-2)">●</span> yes' : '<span class="dim">no</span>'}</td>
                  <td class="dim">→</td>
                </tr>`;
              }).join('')}
            </tbody>
          </table>
        </div>`;
      $$('tr[data-fly]').forEach(tr => tr.addEventListener('click', () => {
        const [la, lo] = tr.dataset.fly.split(',').map(Number);
        map.flyTo([la, lo], 7, { duration: 0.6 });
        setActivePin(makeLocationDetail(la, lo));
      }));
    } else if (tab === 'corr') {
      // Correlation matrix + Gravity vs HF scatter (mirrors app.py:cb_corr)
      const k = D.kde || { random: {}, sites: {} };
      const r = k.random || {}, ss = k.sites || {};
      const feats = ['gravity', 'magnetics', 'heat_flow'];
      const labels = ['Gravity', 'Magnetics', 'Heat Flow'];
      // Combine random + sites for correlation (both contribute)
      const combined = {};
      for (const f of feats) {
        combined[f] = (r[f] || []).concat(ss[f] || []).filter(v => v != null && isFinite(v));
      }
      const corr = computeCorrMatrix(combined, feats);
      content.innerHTML = `
        <div class="chart-row">
          <div class="chart-card"><h4>Correlation matrix</h4><div class="legend-mini">Pearson r · combined background + sites</div><canvas data-corr="mat"></canvas></div>
          <div class="chart-card"><h4>Gravity vs Heat flow</h4><div class="legend-mini"><span style="color:#4ec9ff">●</span> random WUS &nbsp; <span style="color:#ff7a45">●</span> known sites</div><canvas data-corr="scatter"></canvas></div>
        </div>`;
      drawCorrMatrix('[data-corr="mat"]', corr, labels);
      drawScatter('[data-corr="scatter"]',
        r.gravity || [], r.heat_flow || [],
        ss.gravity || [], ss.heat_flow || [],
        [-300, 100], [10, 300]);
    }
  }

  function mean(arr, k) {
    let s = 0, n = 0;
    for (const d of arr) { s += d[k]; n++; }
    return s / n;
  }

  function pearson(xs, ys) {
    const n = Math.min(xs.length, ys.length);
    if (n < 2) return 0;
    let sx = 0, sy = 0;
    for (let i = 0; i < n; i++) { sx += xs[i]; sy += ys[i]; }
    const mx = sx / n, my = sy / n;
    let nu = 0, dx = 0, dy = 0;
    for (let i = 0; i < n; i++) {
      const a = xs[i] - mx, b = ys[i] - my;
      nu += a * b; dx += a * a; dy += b * b;
    }
    return (dx > 0 && dy > 0) ? nu / Math.sqrt(dx * dy) : 0;
  }

  function computeCorrMatrix(data, feats) {
    const n = feats.length;
    const out = Array.from({ length: n }, () => new Array(n).fill(0));
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        out[i][j] = (i === j) ? 1 : pearson(data[feats[i]], data[feats[j]]);
      }
    }
    return out;
  }

  function drawCorrMatrix(sel, corr, labels) {
    const c = $(sel);
    if (!c) return;
    const w = c.parentElement.clientWidth, h = c.parentElement.clientHeight - 38;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    c.width = w * dpr; c.height = h * dpr;
    c.style.width = w + 'px'; c.style.height = h + 'px';
    const ctx = c.getContext('2d');
    ctx.scale(dpr, dpr);
    const n = corr.length;
    const labelPad = 80;
    const cellW = (w - labelPad - 10) / n;
    const cellH = (h - 24) / n;
    ctx.font = '10px IBM Plex Mono, monospace';
    ctx.textBaseline = 'middle';
    for (let i = 0; i < n; i++) {
      ctx.fillStyle = state.theme === 'dark' ? '#cfd5dd' : '#3a4150';
      ctx.textAlign = 'right';
      ctx.fillText(labels[i], labelPad - 6, i * cellH + cellH / 2);
    }
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        const v = corr[i][j];                // -1..1
        const t = (v + 1) / 2;
        const [r, g, b] = colorScale(RDBU, t);
        ctx.fillStyle = rgb(r, g, b, 0.95);
        ctx.fillRect(labelPad + j * cellW, i * cellH, cellW - 1, cellH - 1);
        ctx.fillStyle = Math.abs(v) > 0.5 ? '#fff' : (state.theme === 'dark' ? '#0b0e12' : '#000');
        ctx.textAlign = 'center';
        ctx.fillText(v.toFixed(2), labelPad + j * cellW + cellW / 2, i * cellH + cellH / 2);
      }
    }
    ctx.textAlign = 'left';
    ctx.textBaseline = 'alphabetic';
  }

  function drawScatter(sel, bgX, bgY, siteX, siteY, xRange, yRange) {
    const c = $(sel);
    if (!c) return;
    const w = c.parentElement.clientWidth, h = c.parentElement.clientHeight - 38;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    c.width = w * dpr; c.height = h * dpr;
    c.style.width = w + 'px'; c.style.height = h + 'px';
    const ctx = c.getContext('2d');
    ctx.scale(dpr, dpr);
    const padL = 40, padB = 22, padR = 8, padT = 6;
    const plotW = w - padL - padR, plotH = h - padT - padB;
    const sx = (x) => padL + ((x - xRange[0]) / (xRange[1] - xRange[0])) * plotW;
    const sy = (y) => padT + plotH - ((y - yRange[0]) / (yRange[1] - yRange[0])) * plotH;
    // axes
    ctx.strokeStyle = state.theme === 'dark' ? '#3a4250' : '#cdd2da';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padL, padT); ctx.lineTo(padL, padT + plotH); ctx.lineTo(padL + plotW, padT + plotH);
    ctx.stroke();
    // background
    ctx.fillStyle = 'rgba(78,201,255,0.35)';
    const n = Math.min(bgX.length, bgY.length);
    for (let i = 0; i < n; i++) {
      const x = bgX[i], y = bgY[i];
      if (x == null || y == null) continue;
      ctx.beginPath(); ctx.arc(sx(x), sy(y), 1.5, 0, Math.PI * 2); ctx.fill();
    }
    // sites
    ctx.fillStyle = 'rgba(255,122,69,0.85)';
    const m = Math.min(siteX.length, siteY.length);
    for (let i = 0; i < m; i++) {
      const x = siteX[i], y = siteY[i];
      if (x == null || y == null) continue;
      ctx.beginPath(); ctx.arc(sx(x), sy(y), 2.5, 0, Math.PI * 2); ctx.fill();
    }
    // tick labels
    ctx.fillStyle = state.theme === 'dark' ? '#7a8290' : '#6b7382';
    ctx.font = '10px IBM Plex Mono, monospace';
    ctx.textAlign = 'left';
    ctx.fillText(xRange[0].toString(), padL, h - 4);
    ctx.textAlign = 'right';
    ctx.fillText(xRange[1].toString(), padL + plotW, h - 4);
    ctx.textAlign = 'right';
    ctx.fillText(yRange[1].toString(), padL - 4, padT + 8);
    ctx.fillText(yRange[0].toString(), padL - 4, padT + plotH);
    ctx.textAlign = 'left';
  }

  function drawHist(sel, vals, color, lo, hi) {
    const c = $(sel);
    if (!c) return;
    const w = c.parentElement.clientWidth, h = c.parentElement.clientHeight - 38;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    c.width = w * dpr; c.height = h * dpr;
    c.style.width = w + 'px'; c.style.height = h + 'px';
    const ctx = c.getContext('2d');
    ctx.scale(dpr, dpr);
    const bins = 50;
    const counts = new Array(bins).fill(0);
    for (const v of vals) {
      if (v < lo || v > hi) continue;
      const t = (v - lo) / (hi - lo);
      counts[Math.min(bins - 1, Math.floor(t * bins))]++;
    }
    const cmax = Math.max(...counts);
    const bw = w / bins;
    for (let i = 0; i < bins; i++) {
      const bh = (counts[i] / cmax) * (h - 8);
      ctx.fillStyle = color + 'cc';
      ctx.fillRect(i * bw + 0.5, h - bh, bw - 1, bh);
    }
    // axis ticks
    ctx.fillStyle = state.theme === 'dark' ? '#7a8290' : '#6b7382';
    ctx.font = '10px IBM Plex Mono, monospace';
    ctx.fillText(lo.toString(), 2, h - 1);
    ctx.textAlign = 'right';
    ctx.fillText(hi.toString(), w - 2, h - 1);
    ctx.textAlign = 'left';
  }

  function drawKDE(sel, bg, sites, lo, hi) {
    const c = $(sel);
    if (!c) return;
    const w = c.parentElement.clientWidth, h = c.parentElement.clientHeight - 38;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    c.width = w * dpr; c.height = h * dpr;
    c.style.width = w + 'px'; c.style.height = h + 'px';
    const ctx = c.getContext('2d');
    ctx.scale(dpr, dpr);

    function kde(data, n, bw) {
      const xs = []; for (let i = 0; i < n; i++) xs.push(lo + (hi - lo) * i / (n - 1));
      const ys = new Array(n).fill(0);
      const inv = 1 / (data.length * bw * Math.sqrt(2 * Math.PI));
      for (const v of data) {
        for (let i = 0; i < n; i++) {
          const z = (xs[i] - v) / bw;
          ys[i] += Math.exp(-0.5 * z * z) * inv;
        }
      }
      return { xs, ys };
    }
    const N = 80;
    const span = hi - lo;
    const k1 = kde(bg.filter(v => v >= lo && v <= hi), N, span * 0.04);
    const k2 = kde(sites.filter(v => v >= lo && v <= hi), N, span * 0.04);
    const ymax = Math.max(Math.max(...k1.ys), Math.max(...k2.ys));

    function plot(k, fill, stroke) {
      ctx.beginPath();
      for (let i = 0; i < N; i++) {
        const x = (k.xs[i] - lo) / span * w;
        const y = h - 4 - (k.ys[i] / ymax) * (h - 14);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.lineTo(w, h - 4); ctx.lineTo(0, h - 4); ctx.closePath();
      ctx.fillStyle = fill; ctx.fill();
      ctx.beginPath();
      for (let i = 0; i < N; i++) {
        const x = (k.xs[i] - lo) / span * w;
        const y = h - 4 - (k.ys[i] / ymax) * (h - 14);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.strokeStyle = stroke; ctx.lineWidth = 1.5; ctx.stroke();
    }
    plot(k1, 'rgba(78,201,255,0.18)', '#4ec9ff');
    plot(k2, 'rgba(255,122,69,0.25)', '#ff7a45');
    ctx.fillStyle = state.theme === 'dark' ? '#7a8290' : '#6b7382';
    ctx.font = '10px IBM Plex Mono, monospace';
    ctx.fillText(lo.toString(), 2, h - 1);
    ctx.textAlign = 'right';
    ctx.fillText(hi.toString(), w - 2, h - 1);
    ctx.textAlign = 'left';
  }

  // ---------- Legend ----------
  function renderLegend() {
    const lyr = state.layers;
    let html = '';
    if (lyr.hf.on || lyr.bht.on) {
      html += `<h4>Heat flow (mW/m²)</h4>
      <div class="legend-bar" style="background:linear-gradient(90deg,#0c081e,#3c1250,#821e6e,#c83c5a,#f06a3c,#ffaa32,#ffe682)"></div>
      <div class="legend-ticks"><span>30</span><span>100</span><span>200</span></div>`;
    }
    if (lyr.pred.on) {
      html += `<h4 style="margin-top:8px">${({'score':'XGB','cnn_score':'CNN','ensemble_score':'Ensemble'})[lyr.pred.model]} score</h4>
      <div class="legend-bar" style="background:linear-gradient(90deg,#0d0887,#7e03a8,#cc4778,#f89540,#f0f921)"></div>
      <div class="legend-ticks"><span>${lyr.pred.threshold.toFixed(2)}</span><span>0.10+</span></div>`;
    }
    if (lyr.faults.on) {
      html += `<h4 style="margin-top:8px">Fault age</h4>` +
        D.AGE_KEYS.filter(a => lyr.faults.ages.has(a)).map(a =>
          `<div class="legend-row"><span class="swatch-line" style="background:${AGE_HEX[a]}"></span><span>${a.split(' (')[0]}</span></div>`
        ).join('');
    }
    if (lyr.sites.on) {
      const labels = {
        'operating-power-plant': 'Operating',
        'developing-power-plant': 'Developing',
        'low-temp-hydrothermal':  'Low-temp',
      };
      html += `<h4 style="margin-top:8px">Sites</h4>` +
        Object.keys(labels).filter(t => lyr.sites.types.has(t)).map(t =>
          `<div class="legend-row"><span class="swatch-dot" style="background:${SITE_HEX[t]}"></span><span>${labels[t]}</span></div>`
        ).join('');
    }
    $('#legend').innerHTML = html;
    $('#legend').style.display = html ? 'block' : 'none';
  }

  // ---------- Search ----------
  function bindSearch() {
    const inp = $('#search-input');
    const res = $('#search-results');
    inp.addEventListener('focus', () => runSearch(inp.value));
    inp.addEventListener('input', () => runSearch(inp.value));
    inp.addEventListener('blur', () => setTimeout(() => res.classList.remove('open'), 150));
    inp.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') {
        const m = inp.value.match(/(-?\d+(?:\.\d+)?)\s*[, ]\s*(-?\d+(?:\.\d+)?)/);
        if (m) {
          const a = +m[1], b = +m[2];
          // Heuristic: if first looks like lat (-90..90) use as lat; else swap
          let lat = a, lon = b;
          if (Math.abs(a) > 60 && Math.abs(b) < 60) { lat = b; lon = a; }
          map.flyTo([lat, lon], 7, { duration: 0.6 });
          setActivePin(makeLocationDetail(lat, lon, `Coords ${lat.toFixed(2)}, ${lon.toFixed(2)}`));
          res.classList.remove('open');
          inp.blur();
        }
      }
    });
  }

  function runSearch(q) {
    const res = $('#search-results');
    q = q.trim().toLowerCase();
    let items = [];
    if (q) {
      items = items.concat(
        D.cities.filter(c => c.n.toLowerCase().includes(q))
                .map(c => ({ kind: 'CITY', name: c.n, lat: c.lat, lon: c.lon })),
        D.sites.filter(s => s.name && s.name.toLowerCase().includes(q))
                .slice(0, 8)
                .map(s => ({ kind: 'SITE', name: s.name, lat: s.lat, lon: s.lon, type: s.type }))
      );
      // coordinate parser
      const m = q.match(/(-?\d+(?:\.\d+)?)\s*[, ]\s*(-?\d+(?:\.\d+)?)/);
      if (m) {
        const a = +m[1], b = +m[2];
        let lat = a, lon = b;
        if (Math.abs(a) > 60 && Math.abs(b) < 60) { lat = b; lon = a; }
        items.unshift({ kind: 'COORD', name: `${lat.toFixed(4)}°, ${lon.toFixed(4)}°`, lat, lon });
      }
    } else {
      items = D.cities.slice(0, 6).map(c => ({ kind: 'CITY', name: c.n, lat: c.lat, lon: c.lon }));
    }
    items = items.slice(0, 14);
    res.innerHTML = items.length ? items.map(it => `
      <div class="search-row" data-fly="${it.lat},${it.lon}" data-name="${escapeHtml(it.name)}">
        <span>${escapeHtml(it.name)}</span>
        <span class="kind">${it.kind}</span>
      </div>`).join('') : '<div class="search-row"><span class="muted">No matches</span></div>';
    res.classList.add('open');
    $$('.search-row[data-fly]').forEach(r => r.addEventListener('mousedown', (e) => {
      e.preventDefault();
      const [la, lo] = r.dataset.fly.split(',').map(Number);
      map.flyTo([la, lo], 7, { duration: 0.6 });
      setActivePin(makeLocationDetail(la, lo, r.dataset.name));
      res.classList.remove('open');
    }));
  }

  // ---------- Toolbar / dock / keyboard ----------
  function bindUI() {
    $('#tool-pin').addEventListener('click', () => setPinMode(!state.pinMode));
    $('#tool-locate').addEventListener('click', () => {
      map.flyTo([39.5, -113.5], 5, { duration: 0.7 });
    });
    $('#tool-export').addEventListener('click', () => {
      const blob = new Blob([JSON.stringify({
        pins: state.savedPins,
        active: state.activePin,
        view: { center: map.getCenter(), zoom: map.getZoom() },
      }, null, 2)], { type: 'application/json' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url; a.download = 'geoprospect-session.json'; a.click();
      URL.revokeObjectURL(url);
      showToast('<span class="accent">Session exported</span>');
    });
    $('#tool-help').addEventListener('click', () => $('#help-modal').classList.add('open'));
    $('#help-modal').addEventListener('click', (e) => {
      if (e.target.id === 'help-modal' || e.target.dataset.close) {
        $('#help-modal').classList.remove('open');
      }
    });

    $('#zoom-in').addEventListener('click', () => map.zoomIn());
    $('#zoom-out').addEventListener('click', () => map.zoomOut());

    $('#theme-toggle').addEventListener('click', () => {
      state.theme = state.theme === 'dark' ? 'light' : 'dark';
      saveTheme();
      document.documentElement.dataset.theme = state.theme;
      swapBaseLayer();
      renderLeft();
      renderCharts();
    });

    $('#left-toggle').addEventListener('click', toggleLeft);
    $('#right-toggle').addEventListener('click', toggleRight);
    $('#left-handle').addEventListener('click', toggleLeft);
    $('#right-handle').addEventListener('click', toggleRight);

    $('#dock-toggle').addEventListener('click', () => {
      state.dock.open = !state.dock.open;
      $('#app').dataset.dock = state.dock.open ? 'open' : 'closed';
      $('#dock-toggle').textContent = state.dock.open ? '▾' : '▴';
      setTimeout(() => renderCharts(), 200);
    });
    $$('.dock-tab').forEach(b => b.addEventListener('click', () => {
      state.dock.tab = b.dataset.tab;
      renderDockTabs();
      renderCharts();
    }));

    document.addEventListener('keydown', (e) => {
      if (e.target.tagName === 'INPUT' || e.target.isContentEditable) return;
      if (e.key === 'p' || e.key === 'P') setPinMode(!state.pinMode);
      else if (e.key === '[' )            toggleLeft();
      else if (e.key === ']' )            toggleRight();
      else if (e.key === '?')             $('#help-modal').classList.toggle('open');
      else if (e.key === 'Escape')        { setPinMode(false); $('#help-modal').classList.remove('open'); }
      else if (e.key === '/')             { e.preventDefault(); $('#search-input').focus(); }
      else if (e.key === '+' || e.key === '=') map.zoomIn();
      else if (e.key === '-' )            map.zoomOut();
    });
  }

  // Both panels render from state, so the markup and the flags cannot drift
  // apart when a default changes.
  function syncPanels() {
    $('#app').dataset.left = state.leftOpen ? 'open' : 'closed';
    $('#app').dataset.right = state.rightOpen ? 'open' : 'closed';
    $('#left-handle').style.display = state.leftOpen ? 'none' : 'flex';
    $('#right-handle').style.display = state.rightOpen ? 'none' : 'flex';
  }
  function toggleLeft() {
    state.leftOpen = !state.leftOpen;
    syncPanels();
    setTimeout(() => map.invalidateSize(), 220);
  }
  function toggleRight() {
    state.rightOpen = !state.rightOpen;
    syncPanels();
    setTimeout(() => map.invalidateSize(), 220);
  }

  // ---------- Init ----------
  renderTopbar();
  renderLeft();
  renderRight();
  renderLegend();
  renderDockTabs();
  bindSearch();
  bindUI();
  syncPanels();

  // initial render after tile load
  setTimeout(() => { dataLayer.redraw(); renderCharts(); }, 50);
  window.addEventListener('resize', () => { renderCharts(); });
})();
