/* PolarEye Frontend — Simplified Live Map & Dispatch Client */
'use strict';

const SURFACE_META = {
  black_ice:  { label: 'Black ice',   short: 'Ice',         shape: 'diamond',  color: 'var(--danger)',      hex: '#C62828', darkHex: '#F25C5C', haz: true },
  ice_likely: { label: 'Ice likely',  short: 'Likely',      shape: 'triangle', color: 'var(--warn)',        hex: '#B86B00', darkHex: '#F0A429', haz: true },
  frost_risk: { label: 'Frost risk',  short: 'Frost',       shape: 'ring',     color: 'var(--frost)',       hex: '#22789E', darkHex: '#6CC4EA', haz: true },
  snow:       { label: 'Snow',        short: 'Snow',        shape: 'square',   color: 'var(--snow)',        hex: '#5E7087', darkHex: '#93A5BA', haz: true },
  slush:      { label: 'Slush',       short: 'Slush',       shape: 'square',   color: 'var(--slush)',       hex: '#6E59A5', darkHex: '#B9A8E8', haz: true },
  obstruction:{ label: 'Obstruction', short: 'Obstruction', shape: 'octagon',  color: 'var(--obstruction)', hex: '#9A3412', darkHex: '#FB923C', haz: true },
  wet:        { label: 'Wet',         short: 'Wet',         shape: 'dot',      color: 'var(--accent)',      hex: '#0F5C8C', darkHex: '#4DA8DA', haz: false },
  dry:        { label: 'Dry',         short: 'Dry',         shape: 'dot',      color: 'var(--ok)',          hex: '#16794F', darkHex: '#34D399', haz: false },
  unknown:    { label: 'Unknown',     short: 'Unk',         shape: 'dot',      color: 'var(--muted)',       hex: '#435568', darkHex: '#9FB2C6', haz: false },
};

const CREWS = ['Crew 1 · Gritter 04', 'Crew 2 · Spreader 07', 'Crew 3 · Plough 11'];
const shortCrew = (c) => {
  if (!c) return 'Crew 1';
  const m = String(c).match(/^(Crew\s+\S+)/i);
  return m ? m[1] : String(c).split('·')[0].trim();
};
const cleanSiteTitle = (s) => String(s || 'Rīga transit corridor').replace(/\s*\(\d+\s+cells?\)\s*$/i, '').trim();

const state = {
  view: 'ops',
  railTab: 'queue',
  theme: localStorage.getItem('polareye_theme') || 'light',
  overview: null,
  risk: null,
  rasterGrid: null,
  rasterMeta: null,
  rasterScores: null,
  rasterRev: 0,
  rasterHoverIdx: -1,
  sim: null,
  stations: null,
  liveFleet: null,
  sidewalks: null,
  transit: [],
  routes: null,
  selectedKey: null,
  hourIdx: 0,
  weather: { mode: 'live', event: '', date: '', scope: 'region', scenario: 'freeze_thaw' },
  filterSurface: 'all',
  filterStatus: 'all',
  layers: { bus: true, tram: true, live: true, fleet: true, allFleet: false, risk: false, sidewalks: true },
  enabledLines: new Set(),
  seqOverview: 0,
  seqRisk: 0,
  seqRaster: 0,
  seqStations: 0,
  seqFleet: 0,
  seqSidewalks: 0,
  seqEv: 0,
  leafletOk: false,
  tileErrors: 0,
  tileLoaded: false,
  schematicForced: false,
};

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const fmtTemp = (t) => (t == null || Number.isNaN(Number(t)) ? '—' : `${Number(t) >= 0 ? '+' : '−'}${Math.abs(Number(t)).toFixed(1)} °C`);
const fmtNum = (v, d = 2) => (v == null || Number.isNaN(Number(v)) ? '—' : Number(v).toFixed(d));
const ago = (t) => {
  if (!t) return '—';
  const s = Math.max(0, Math.round(Date.now() / 1000 - t));
  if (s < 60) return `${s}s ago`;
  const m = Math.round(s / 60);
  return m < 60 ? `${m}m ago` : `${Math.floor(m / 60)}h ${m % 60}m`;
};
const surfHex = (s) => {
  const m = SURFACE_META[s] || SURFACE_META.unknown;
  return state.theme === 'dark' ? m.darkHex : m.hex;
};
const shapeSvg = (shape, color, size = 11) => {
  if (shape === 'diamond') return `<svg width="${size}" height="${size}" viewBox="0 0 12 12"><polygon points="6,1 11,6 6,11 1,6" fill="${color}"/></svg>`;
  if (shape === 'triangle') return `<svg width="${size}" height="${size}" viewBox="0 0 12 12"><polygon points="6,1 11,10.5 1,10.5" fill="${color}"/></svg>`;
  if (shape === 'octagon') return `<svg width="${size}" height="${size}" viewBox="0 0 12 12"><polygon points="4,1 8,1 11,4 11,8 8,11 4,11 1,8 1,4" fill="${color}"/></svg>`;
  if (shape === 'square') return `<svg width="${size}" height="${size}" viewBox="0 0 12 12"><rect x="2" y="2" width="8" height="8" rx="1.5" fill="${color}"/></svg>`;
  if (shape === 'ring') return `<svg width="${size}" height="${size}" viewBox="0 0 12 12"><circle cx="6" cy="6" r="4" fill="none" stroke="${color}" stroke-width="2"/></svg>`;
  return `<svg width="${size}" height="${size}" viewBox="0 0 12 12"><circle cx="6" cy="6" r="4" fill="${color}"/></svg>`;
};
const badgeHtml = (surf, small = false) => {
  const m = SURFACE_META[surf] || SURFACE_META.unknown;
  return `<span class="badge badge-${esc(surf)}">${shapeSvg(m.shape, surfHex(surf), small ? 9 : 10)}${esc(m.label)}</span>`;
};

function toast(msg) {
  const el = $('toast');
  if (!el) return;
  el.textContent = msg;
  el.classList.add('show');
  clearTimeout(toast._t);
  toast._t = setTimeout(() => el.classList.remove('show'), 2600);
}

/* ---------- Single Tooltip System ---------- */
function initTooltip() {
  const tip = $('tip');
  if (!tip) return;
  const show = (el) => {
    const txt = el.getAttribute('data-tip');
    if (!txt) return;
    tip.textContent = txt;
    tip.classList.add('show');
    const r = el.getBoundingClientRect();
    const w = tip.offsetWidth;
    const h = tip.offsetHeight;
    tip.style.left = `${Math.max(8, Math.min(innerWidth - w - 8, r.left + r.width / 2 - w / 2))}px`;
    tip.style.top = `${r.top - h - 8 < 8 ? r.bottom + 8 : r.top - h - 8}px`;
  };
  const hide = () => tip.classList.remove('show');
  ['pointerover', 'focusin'].forEach((ev) => {
    document.addEventListener(ev, (e) => {
      const el = e.target.closest?.('[data-tip]');
      if (el) show(el); else hide();
    });
  });
  document.addEventListener('pointerdown', hide);
  document.addEventListener('pointerout', (e) => {
    if (!e.relatedTarget || !e.relatedTarget.closest?.('[data-tip]')) hide();
  });
  document.addEventListener('scroll', hide, true);
  document.addEventListener('keydown', (e) => { if (e.key === 'Escape') hide(); });
}

/* ---------- Theme ---------- */
function applyTheme(theme) {
  state.theme = theme;
  document.documentElement.setAttribute('data-theme', theme);
  localStorage.setItem('polareye_theme', theme);
  if ($('themeLabel')) $('themeLabel').textContent = theme === 'dark' ? 'Light' : 'Dark';
  updateLeafletTiles();
  if (state.overview) renderAll();
  window.PolarEyeVision?.onThemeChange?.(theme);
}

/* ---------- Leaflet + Street Raster + Offline SVG Map ---------- */
let lMap = null, lTileLayer = null, lRasterLayer = null, lSidewalks = null, lRoutes = null, lAllFleet = null, lLive = null, lFleet = null, lRisk = null;

function b64ToU8(s) {
  if (!s) return new Uint8Array(0);
  const bin = atob(s);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

function b64ToI8(s) {
  const u8 = b64ToU8(s);
  return new Int8Array(u8.buffer, u8.byteOffset, u8.byteLength);
}

function rasterClsLabel(cls, flags) {
  if (flags & 1) return 'Bridge deck';
  if (cls === 3) return 'Arterial';
  if (cls === 1) return 'Walkway';
  return 'Street';
}

function rasterDriverList(bits) {
  const tags = [];
  if (bits & 64) tags.push('Live sensor');
  if (bits & 1) tags.push('Refreeze');
  if (bits & 2) tags.push('Frost');
  if (bits & 4) tags.push('Freezing rain');
  if (bits & 8) tags.push('Bridge cooling');
  if (bits & 16) tags.push('Shaded canyon');
  if (bits & 32) tags.push('Waterfront');
  return tags;
}

function makeStreetRasterLayer() {
  const TAU = Math.PI * 2;
  const MAX_CANVAS_PX = 9e6;
  return L.Layer.extend({
    options: { padding: 0.55 },
    onAdd(map) {
      this._map = map;
      this._canvas = L.DomUtil.create('canvas', 'leaflet-zoom-animated raster-canvas');
      const pane = map.getPane('rasterPane') || map.getPane('overlayPane');
      pane.appendChild(this._canvas);
      map.on({
        viewreset: this._reset,
        zoom: this._onZoom,
        moveend: this._update,
        zoomanim: this._onAnimZoom,
        resize: this._update,
      }, this);
      this._update();
    },
    onRemove(map) {
      map.off({
        viewreset: this._reset,
        zoom: this._onZoom,
        moveend: this._update,
        zoomanim: this._onAnimZoom,
        resize: this._update,
      }, this);
      if (this._raf) cancelAnimationFrame(this._raf);
      this._raf = 0;
      this._canvas?.remove();
      this._canvas = null;
    },
    _onAnimZoom(e) { this._updateTransform(e.center, e.zoom); },
    _onZoom() { this._updateTransform(this._map.getCenter(), this._map.getZoom()); },
    _updateTransform(center, zoom) {
      if (!this._map || !this._canvas || this._zoom == null) return;
      const scale = this._map.getZoomScale(zoom, this._zoom);
      const viewHalf = this._map.getSize().multiplyBy(0.5 + (this._pad != null ? this._pad : this.options.padding));
      const currentCenterPoint = this._map.project(this._center, zoom);
      const topLeftOffset = viewHalf.multiplyBy(-scale).add(currentCenterPoint)
        .subtract(this._map._getNewPixelOrigin(center, zoom));
      L.DomUtil.setTransform(this._canvas, topLeftOffset, scale);
    },
    _reset() {
      this._update();
      this._updateTransform(this._center, this._zoom);
    },
    _update() {
      if (!this._map || !this._canvas) return;
      if (this._map._animatingZoom && this._bounds) return;
      const size = this._map.getSize();
      let p = this.options.padding;
      let dpr = Math.min(2, window.devicePixelRatio || 1);
      if ((size.x * (1 + 2 * p)) * (size.y * (1 + 2 * p)) * dpr * dpr > MAX_CANVAS_PX) dpr = 1;
      if ((size.x * (1 + 2 * p)) * (size.y * (1 + 2 * p)) > MAX_CANVAS_PX) {
        p = Math.max(0.05, (Math.sqrt(MAX_CANVAS_PX / Math.max(1, size.x * size.y)) - 1) / 2);
      }
      this._pad = p;
      this._dpr = dpr;
      const min = this._map.containerPointToLayerPoint(size.multiplyBy(-p)).round();
      this._bounds = L.bounds(min, min.add(size.multiplyBy(1 + 2 * p)).round());
      this._center = this._map.getCenter();
      this._zoom = this._map.getZoom();
      L.DomUtil.setPosition(this._canvas, min);
      const bSize = this._bounds.getSize();
      this._canvas.width = Math.max(1, Math.round(bSize.x * dpr));
      this._canvas.height = Math.max(1, Math.round(bSize.y * dpr));
      this._canvas.style.width = `${bSize.x}px`;
      this._canvas.style.height = `${bSize.y}px`;
      this._draw();
    },
    redraw() {
      if (this._raf) return;
      this._raf = requestAnimationFrame(() => { this._raf = 0; this._draw(); });
    },
    _draw() {
      if (!this._map || !this._canvas || !this._bounds) return;
      const bMin = this._bounds.min;
      const bSize = this._bounds.getSize();
      const sig = `${state.hourIdx}|${state.theme}|${state.rasterRev}|${state.layers.risk}|${state.rasterHoverIdx}|${this._zoom}|${this._center.lat.toFixed(5)},${this._center.lng.toFixed(5)}|${bMin.x},${bMin.y}|${bSize.x}x${bSize.y}`;
      if (sig === this._sig) return;
      this._sig = sig;

      const dpr = this._dpr || 1;
      const ctx = this._canvas.getContext('2d');
      ctx.setTransform(dpr, 0, 0, dpr, -bMin.x * dpr, -bMin.y * dpr);
      ctx.clearRect(bMin.x, bMin.y, bSize.x, bSize.y);
      const g = state.rasterGrid;
      const sc = state.rasterScores;
      const m = state.rasterMeta;
      if (!state.layers.risk || !g || !sc || !sc.n_hours || !g.cells.length || !m) return;

      const N = g.cells.length;
      const h = Math.min(state.hourIdx, sc.n_hours - 1);
      const hOff = h * N;
      const riskArr = sc.risk;
      const zoom = this._zoom;
      const dark = state.theme === 'dark';
      const gxArr = m.gx, gyArr = m.gy, stArr = m.st;

      const b = this._map.getBounds().pad((this._pad || this.options.padding) + 0.08);
      const gxMin = Math.floor((b.getWest() - g.lon0) / g.dlon);
      const gxMax = Math.ceil((b.getEast() - g.lon0) / g.dlon);
      const gyMin = Math.floor((b.getSouth() - g.lat0) / g.dlat);
      const gyMax = Math.ceil((b.getNorth() - g.lat0) / g.dlat);
      const colBase = gxMin - 1, rowBase = gyMin - 1;
      const nCols = gxMax - colBase + 2, nRows = gyMax - rowBase + 2;
      if (nCols < 3 || nRows < 2) return;
      const colX = new Float64Array(nCols);
      const rowY = new Float64Array(nRows);
      const latMid = (b.getNorth() + b.getSouth()) / 2;
      const lonMid = (b.getWest() + b.getEast()) / 2;
      for (let k = 0; k < nCols; k++) colX[k] = this._map.latLngToLayerPoint([latMid, g.lon0 + (colBase + k + 0.5) * g.dlon]).x;
      for (let k = 0; k < nRows; k++) rowY[k] = this._map.latLngToLayerPoint([g.lat0 + (rowBase + k + 0.5) * g.dlat, lonMid]).y;
      const cellW = colX[2] - colX[1];
      const w = Math.max(1.2, Math.min(26, cellW * 0.78));

      const minTi = zoom < 13 ? 1 : 0;
      const segs = [[], [], [], []];
      const dots = [[], [], [], []];
      for (let i = 0; i < N; i++) {
        const gx = gxArr[i];
        if (gx < gxMin || gx > gxMax) continue;
        const gy = gyArr[i];
        if (gy < gyMin || gy > gyMax) continue;
        const rv = riskArr[hOff + i];
        const ti = rv >= 75 ? 3 : rv >= 50 ? 2 : rv >= 25 ? 1 : 0;
        if (ti < minTi) continue;
        const x = colX[gx - colBase];
        const y = rowY[gy - rowBase];
        const j = i - 1;
        if (j >= 0 && stArr[j] === stArr[i]) {
          const djx = gx - gxArr[j], djy = gy - gyArr[j];
          if (djx >= -1 && djx <= 1 && djy >= -1 && djy <= 1) {
            const rvj = riskArr[hOff + j];
            const tj = rvj >= 75 ? 3 : rvj >= 50 ? 2 : rvj >= 25 ? 1 : 0;
            if (tj >= minTi) {
              segs[ti > tj ? ti : tj].push(colX[gxArr[j] - colBase], rowY[gyArr[j] - rowBase], x, y);
              continue;
            }
          }
        }
        dots[ti].push(x, y);
      }

      const tierInk = dark
        ? ['rgba(245,158,11,0.26)', 'rgba(242,116,42,0.27)', 'rgba(226,72,52,0.28)', 'rgba(220,38,38,0.30)']
        : ['rgba(245,158,11,0.22)', 'rgba(242,116,42,0.23)', 'rgba(226,72,52,0.24)', 'rgba(200,30,30,0.25)'];
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.lineWidth = w;
      const r = w / 2;
      for (let ti = 0; ti < 4; ti++) {
        const s = segs[ti], d = dots[ti];
        if (!s.length && !d.length) continue;
        ctx.strokeStyle = tierInk[ti];
        ctx.beginPath();
        for (let k = 0; k < s.length; k += 4) { ctx.moveTo(s[k], s[k + 1]); ctx.lineTo(s[k + 2], s[k + 3]); }
        for (let k = 0; k < d.length; k += 2) { ctx.moveTo(d[k] + r, d[k + 1]); ctx.arc(d[k], d[k + 1], r, 0, TAU); }
        ctx.stroke();
      }

      const hi = state.rasterHoverIdx;
      if (hi >= 0 && hi < N) {
        const gx = gxArr[hi], gy = gyArr[hi];
        if (gx >= colBase && gx - colBase < nCols && gy >= rowBase && gy - rowBase < nRows) {
          ctx.beginPath();
          ctx.arc(colX[gx - colBase], rowY[gy - rowBase], Math.max(4, r + 2), 0, TAU);
          ctx.strokeStyle = dark ? '#F8FAFC' : '#111922';
          ctx.lineWidth = 2;
          ctx.stroke();
        }
      }
    },
  });
}

const MAP_BOUNDS = { latMin: 56.9400, latMax: 56.9625, lonMin: 24.0800, lonMax: 24.1365 };
const svgProj = (lat, lon) => {
  const x = ((lon - MAP_BOUNDS.lonMin) / (MAP_BOUNDS.lonMax - MAP_BOUNDS.lonMin)) * 920;
  const y = (1 - (lat - MAP_BOUNDS.latMin) / (MAP_BOUNDS.latMax - MAP_BOUNDS.latMin)) * 580;
  return [Number(x.toFixed(1)), Number(y.toFixed(1))];
};

function updateLeafletTiles() {
  if (!lMap || typeof L === 'undefined') return;
  if (lTileLayer) return;
  lTileLayer = L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
    maxZoom: 19,
    className: 'leaflet-tiles',
    attribution: '&copy; OpenStreetMap',
    updateWhenZooming: false,
    keepBuffer: 6,
  });
  lTileLayer.on('tileload', () => { state.tileLoaded = true; });
  lTileLayer.on('tileerror', () => {
    state.tileErrors += 1;
    if (!state.schematicForced && state.tileErrors >= 4 && !state.tileLoaded) {
      enableSvgMapFallback();
    }
  });
  lTileLayer.addTo(lMap);
}

function enableSvgMapFallback() {
  state.leafletOk = false;
  $('leafletMap')?.classList.add('hidden');
  $('svgMap')?.classList.remove('hidden');
  if ($('mapModeBtn')) $('mapModeBtn').textContent = 'Street map';
  renderSvgMap();
}

function fitRigaMap() {
  if (state.leafletOk && lMap) lMap.setView([56.9515, 24.1110], 14, { animate: true });
}

function fitRegionMap() {
  if (state.leafletOk && lMap) lMap.setView([56.9660, 24.1220], 11, { animate: true });
}

function toggleMapMode() {
  if (state.leafletOk) {
    state.schematicForced = true;
    enableSvgMapFallback();
  } else if (lMap) {
    state.schematicForced = false;
    state.leafletOk = true;
    $('svgMap')?.classList.add('hidden');
    $('leafletMap')?.classList.remove('hidden');
    if ($('mapModeBtn')) $('mapModeBtn').textContent = 'Schematic';
    setTimeout(() => lMap.invalidateSize(), 40);
    renderLeafletLayers();
  }
}

function hideRasterTip() {
  if (state.rasterHoverIdx !== -1) {
    state.rasterHoverIdx = -1;
    lRasterLayer?.redraw();
    $('tip')?.classList.remove('show');
  }
}

function handleRasterHover(e) {
  const g = state.rasterGrid;
  const sc = state.rasterScores;
  const m = state.rasterMeta;
  const ev = e.originalEvent;
  if (!state.layers.risk || !g || !sc || !m || !sc.n_hours ||
      ev?.target?.closest?.('.leaflet-interactive, .leaflet-marker-icon, .map-float-tr, .map-float-bottom, .evidence-card, .leaflet-control')) {
    hideRasterTip();
    return;
  }
  const N = g.cells.length;
  const h = Math.min(state.hourIdx, sc.n_hours - 1);
  const hOff = h * N;
  const gx = Math.floor((e.latlng.lng - g.lon0) / g.dlon);
  const gy = Math.floor((e.latlng.lat - g.lat0) / g.dlat);
  let idx = m.cellByKey.get(`${gx}:${gy}`) ?? -1;
  const zoom = lMap.getZoom();
  if (idx < 0 && zoom < 13) {
    const agg = zoom === 12 ? 2 : 4;
    const bx = Math.floor(gx / agg) * agg;
    const by = Math.floor(gy / agg) * agg;
    let bestR = -1;
    for (let dx = 0; dx < agg; dx++) {
      for (let dy = 0; dy < agg; dy++) {
        const ci = m.cellByKey.get(`${bx + dx}:${by + dy}`);
        if (ci !== undefined && sc.risk[hOff + ci] > bestR) {
          bestR = sc.risk[hOff + ci];
          idx = ci;
        }
      }
    }
  }
  if (idx !== state.rasterHoverIdx) {
    state.rasterHoverIdx = idx;
    lRasterLayer?.redraw();
  }
  const tip = $('tip');
  if (idx >= 0 && tip && ev) {
    const cell = g.cells[idx];
    const street = g.streets[cell[6]] || 'Riga street';
    const kind = rasterClsLabel(cell[2], cell[3]);
    const rv = sc.risk[hOff + idx];
    const tv = sc.temp[hOff + idx] / 4.0;
    const drivers = rasterDriverList(sc.reason[hOff + idx]).slice(0, 3).join(' · ');
    tip.innerHTML = `<b>${esc(street)}</b> · ${esc(kind)}<br>Risk <b>${rv}%</b> · Surface ${esc(fmtTemp(tv))}${drivers ? `<br><span style="opacity:0.85">${esc(drivers)}</span>` : ''}`;
    tip.classList.add('show');
    const tw = tip.offsetWidth, th = tip.offsetHeight;
    tip.style.left = `${Math.max(8, Math.min(innerWidth - tw - 8, ev.clientX + 14))}px`;
    tip.style.top = `${Math.max(8, ev.clientY - th - 12)}px`;
  } else if (tip) {
    tip.classList.remove('show');
  }
}

function initMap() {
  if (typeof L === 'undefined') {
    enableSvgMapFallback();
    return;
  }
  try {
    lMap = L.map('leafletMap', { zoomControl: false, preferCanvas: true }).setView([56.9515, 24.1110], 14);
    window.__peMap = lMap;
    const rp = lMap.createPane('rasterPane');
    rp.style.zIndex = '350';
    rp.style.pointerEvents = 'none';
    L.control.zoom({ position: 'topright' }).addTo(lMap);
    const RasterCls = makeStreetRasterLayer();
    lRasterLayer = new RasterCls().addTo(lMap);
    lSidewalks = L.layerGroup().addTo(lMap);
    lRoutes = L.layerGroup().addTo(lMap);
    lRisk = L.layerGroup().addTo(lMap);
    lAllFleet = L.layerGroup().addTo(lMap);
    lLive = L.layerGroup().addTo(lMap);
    lFleet = L.layerGroup().addTo(lMap);
    state.leafletOk = true;
    updateLeafletTiles();
    lMap.on('mousemove', handleRasterHover);
    lMap.on('mouseout movestart', hideRasterTip);
    setTimeout(() => {
      const imgs = $('leafletMap')?.querySelectorAll('img.leaflet-tile') || [];
      const loaded = Array.from(imgs).some((im) => im.complete && im.naturalWidth > 0);
      if (!loaded) enableSvgMapFallback();
    }, 1800);
  } catch (_) {
    enableSvgMapFallback();
  }
}

function focusMap(lat, lon) {
  if (state.leafletOk && lMap) lMap.setView([lat, lon], 16, { animate: true });
}

function markerHtml(surf, assigned) {
  const hex = surfHex(surf);
  const m = SURFACE_META[surf] || SURFACE_META.unknown;
  const pulse = surf === 'black_ice' && !assigned ? `<span style="position:absolute;inset:-4px;border-radius:50%;border:2px solid ${hex};opacity:.55"></span>` : '';
  return `<div style="position:relative;display:grid;place-items:center;width:18px;height:18px">${pulse}${shapeSvg(m.shape, hex, surf === 'black_ice' ? 14 : 11)}</div>`;
}

function fleetPuckHtml(headingDeg, color) {
  const rot = Math.round((headingDeg || 0) - 90);
  return `<div class="fleet-puck" style="border-color:${color};color:${color}"><svg width="10" height="10" viewBox="0 0 12 12" style="transform:rotate(${rot}deg)"><polygon points="2,2 10.5,6 2,10 4.2,6" fill="currentColor"/></svg></div>`;
}

function renderMapData() {
  renderLegend();
  if (state.leafletOk && lMap) renderLeafletLayers();
  if (!state.leafletOk) renderSvgMap();
}

function renderLegend() {
  const el = $('mapLegend');
  if (!el) return;
  const items = ['black_ice', 'ice_likely', 'obstruction', 'snow', 'slush'];
  let html = items.map((k) => {
    const m = SURFACE_META[k];
    return `<span class="leg-item">${shapeSvg(m.shape, surfHex(k), 10)}${esc(m.short)}</span>`;
  }).join('');
  if (state.layers.risk) {
    const tiers = state.theme === 'dark'
      ? [['#F59E0B55', '<25%'], ['#F2742A66', '25–49%'], ['#E2483477', '50–74%'], ['#DC262688', '75%+']]
      : [['#F59E0B45', '<25%'], ['#F2742A52', '25–49%'], ['#E248345E', '50–74%'], ['#C81E1E70', '75%+']];
    html += `<span class="leg-sep" aria-hidden="true"></span>` + tiers.map(([c, lbl]) =>
      `<span class="leg-item"><span class="leg-sq" style="background:${c}"></span>${lbl}</span>`
    ).join('');
  }
  if (state.layers.sidewalks) {
    const portal = state.sidewalks?.portal_url || 'https://hagberg.pgis.lv/#/lv/dashboard';
    html += `<span class="leg-sep" aria-hidden="true"></span><a class="leg-item leg-link" href="${esc(portal)}" target="_blank" rel="noopener noreferrer" data-tip="SIA Hagberg sidewalk GIS — solid green: reported cleaned, dashed: pending/active"><span class="leg-line" style="background:var(--ok)"></span>Sidewalks &#8599;</a>`;
  }
  el.innerHTML = html;
}

function nearestSidewalk(lat, lon, maxM = 160) {
  const segs = state.sidewalks?.segments || [];
  if (!segs.length || lat == null || lon == null) return null;
  const latN = Number(lat);
  const lonN = Number(lon);
  if (Number.isNaN(latN) || Number.isNaN(lonN)) return null;
  let bestSeg = null;
  let bestD = Infinity;
  for (const seg of segs) {
    const dyMid = (seg.lat - latN) * 111320;
    const dxMid = (seg.lon - lonN) * 60800;
    if (dyMid * dyMid + dxMid * dxMid > 900 * 900) continue;
    for (const part of seg.paths || []) {
      for (const pt of part) {
        const dy = (pt[0] - latN) * 111320;
        const dx = (pt[1] - lonN) * 60800;
        const d = Math.hypot(dy, dx);
        if (d < bestD) {
          bestD = d;
          bestSeg = seg;
        }
      }
    }
  }
  return bestSeg && bestD <= maxM ? { seg: bestSeg, distM: bestD } : null;
}

function lineColor() {
  return state.theme === 'dark' ? '#8FA3B8' : '#3B4A5A';
}

function corridorBadgePt(t, idx) {
  const pts = t.points || [];
  if (!pts.length) return null;
  const inBox = pts.filter(([la, lo]) => la >= 56.942 && la <= 56.963 && lo >= 24.095 && lo <= 24.135);
  const pool = inBox.length >= 4 ? inBox : pts;
  const frac = [0.22, 0.44, 0.64, 0.86][idx % 4];
  return pool[Math.min(pool.length - 1, Math.floor(pool.length * frac))];
}

function isLineVisible(t) {
  if (!t) return true;
  if (t.kind === 'bus' && !state.layers.bus) return false;
  if (t.kind === 'tram' && !state.layers.tram) return false;
  return state.enabledLines.has(t.name);
}

function transitByVehicle(veh) {
  if (!veh) return null;
  return state.transit.find((t) => t.vehicle && (t.vehicle === veh || veh.startsWith(`${t.vehicle}#`))) || null;
}

function modeColor(kind) {
  const dark = state.theme === 'dark';
  if (kind === 'tram') return dark ? '#B4C2D1' : '#334155';
  if (kind === 'trol') return dark ? '#94A3B8' : '#475569';
  return dark ? '#CBD5E1' : '#3B4A5A';
}

function renderRoutePills() {
  const el = $('routePills');
  if (!el || !state.transit.length) return;
  el.innerHTML = state.transit.map((t) => {
    const on = isLineVisible(t);
    const col = lineColor(t);
    return `<button type="button" class="route-pill ${on ? '' : 'off'}" data-line="${esc(t.name)}" title="Toggle ${esc(t.name)}">
      <span class="route-swatch" style="background:${col}"></span>
      <span>${esc(t.short)}</span>
    </button>`;
  }).join('');
  el.querySelectorAll('[data-line]').forEach((b) => {
    b.addEventListener('click', () => {
      const name = b.getAttribute('data-line');
      if (state.enabledLines.has(name)) state.enabledLines.delete(name);
      else state.enabledLines.add(name);
      renderRoutePills();
      renderMapData();
    });
  });
}

function filteredCells() {
  const cells = state.overview?.cells || [];
  return cells.filter((c) => {
    const tr = c.vehicle ? transitByVehicle(c.vehicle) : null;
    if (tr && !isLineVisible(tr)) return false;
    if (state.filterSurface === 'ice') return c.surface === 'black_ice' || c.surface === 'ice_likely';
    if (state.filterSurface === 'snow') return c.surface === 'snow' || c.surface === 'slush';
    if (state.filterSurface === 'calm') return c.surface === 'wet' || c.surface === 'dry';
    if (state.filterSurface !== 'all') return c.surface === state.filterSurface;
    return true;
  });
}

function renderLeafletLayers() {
  if (!lMap || state.view !== 'ops') return;
  lSidewalks?.clearLayers();
  lRoutes.clearLayers();
  lAllFleet?.clearLayers();
  lLive.clearLayers();
  lFleet.clearLayers();
  lRisk.clearLayers();

  const casingCol = state.theme === 'dark' ? '#0B1117' : '#FFFFFF';
  const dark = state.theme === 'dark';

  if (state.layers.sidewalks && lSidewalks && state.sidewalks?.segments) {
    const statusLbl = { cleaned: 'Cleaned', in_progress: 'In progress', pending: 'Pending' };
    for (const seg of state.sidewalks.segments) {
      const st = seg.status || 'cleaned';
      const style = st === 'cleaned'
        ? { color: dark ? '#2DD4BF' : '#15803D', weight: 2.0, opacity: dark ? 0.36 : 0.40, lineCap: 'round' }
        : st === 'in_progress'
          ? { color: dark ? '#FBBF24' : '#D97706', weight: 2.8, opacity: 0.84, dashArray: '5 4', lineCap: 'round' }
          : { color: dark ? '#F87171' : '#DC2626', weight: 2.8, opacity: 0.86, dashArray: '4 4', lineCap: 'round' };
      const tip = `<b>${esc(seg.name)}</b> · ${esc(seg.district)}<br>Hagberg: <b>${esc(statusLbl[st] || st)}</b> · ${seg.tasks || 0} passes`;
      L.polyline(seg.paths, style)
        .bindTooltip(tip, { sticky: true, className: 'pe-ltip' })
        .addTo(lSidewalks);
    }
  }

  let visIdx = 0;
  for (const t of state.transit) {
    if (!isLineVisible(t)) continue;
    const col = lineColor(t);
    L.polyline(t.points, { color: casingCol, weight: 7, opacity: 0.65, lineJoin: 'round', lineCap: 'round', interactive: false }).addTo(lRoutes);
    L.polyline(t.points, { color: col, weight: 4, opacity: 0.84, lineJoin: 'round', lineCap: 'round' })
      .bindTooltip(`<b>${esc(t.name)}</b>`, { sticky: true, className: 'pe-ltip' })
      .addTo(lRoutes);
    if (t.kind === 'tram') {
      L.polyline(t.points, {
        color: dark ? '#CBD5E1' : '#E2E8F0',
        weight: 1.5, opacity: 0.72, dashArray: '4 7', interactive: false,
      }).addTo(lRoutes);
    }
    const anchor = corridorBadgePt(t, visIdx++);
    if (anchor) {
      const badgeIcon = L.divIcon({
        className: '',
        html: `<div class="map-route-badge">${esc(t.short)}</div>`,
        iconSize: [52, 20],
        iconAnchor: [26, 10],
      });
      L.marker(anchor, { icon: badgeIcon, interactive: false, zIndexOffset: 200 }).addTo(lRoutes);
    }
  }

  lRasterLayer?.redraw();

  if (state.layers.risk) {
    const stations = state.stations?.stations || state.risk?.stations || [];
    for (const st of stations) {
      const wxCol = dark ? '#38BDF8' : '#0B63A3';
      const rhTxt = st.rh != null ? `${st.rh}% RH` : '—';
      const wTxt = st.wind_kmh != null ? `${st.wind_kmh} km/h` : '—';
      L.circleMarker([st.lat, st.lon], { radius: 6, color: casingCol, fillColor: wxCol, fillOpacity: 0.9, weight: 2 })
        .bindTooltip(`<b>${esc(st.name)}</b><br>${esc(fmtTemp(st.temp_c))} · ${rhTxt} · ${wTxt}`, { direction: 'top', offset: [0, -6], className: 'pe-ltip' })
        .addTo(lRisk);
    }
  }

  if (state.layers.allFleet && lAllFleet && state.liveFleet?.vehicles) {
    for (const v of state.liveFleet.vehicles) {
      if (v.kind === 'bus' && !state.layers.bus) continue;
      if (v.kind === 'tram' && !state.layers.tram) continue;
      const col = modeColor(v.kind);
      const label = `${v.type_raw || v.kind} ${v.short || v.label}`;
      const sub = v.headsign ? `<br>${esc(v.headsign)}` : '';
      L.circleMarker([v.lat, v.lon], { radius: 3.8, color: casingCol, fillColor: col, fillOpacity: 0.80, weight: 1.2 })
        .bindTooltip(`<b>${esc(label)}</b> · ${Math.round(v.speed_kmh || 0)} km/h${sub}`, { direction: 'top', offset: [0, -5], className: 'pe-ltip' })
        .addTo(lAllFleet);
    }
  }

  if (state.layers.live) {
    const prioMap = new Map();
    for (const p of state.overview?.priorities || []) {
      if (p.site_id) prioMap.set(p.site_id, p);
      if (p.cell) prioMap.set(p.cell, p);
      for (const mc of p.member_cells || []) prioMap.set(mc, p);
    }
    for (const c of filteredCells()) {
      const m = SURFACE_META[c.surface] || SURFACE_META.unknown;
      const haz = m.haz;
      const p = prioMap.get(c.site_id) || prioMap.get(c.cell);
      const assigned = p && p.dispatch_status !== 'open';
      const locName = cleanSiteTitle(p?.site || c.location || c.vehicle_label || '');
      const tip = `<b>${esc(m.label)}</b> · ${esc(fmtTemp(c.surface_temp))}<br>DoLP ${fmtNum(c.gloss)} · ${esc(locName)}`;
      if (haz) {
        const icon = L.divIcon({ className: '', html: markerHtml(c.surface, assigned), iconSize: [18, 18], iconAnchor: [9, 9] });
        L.marker([c.lat, c.lon], { icon })
          .bindTooltip(tip, { direction: 'top', offset: [0, -8], className: 'pe-ltip' })
          .on('click', () => selectByCell(c))
          .addTo(lLive);
      } else if (c.surface === 'dry') {
        L.circleMarker([c.lat, c.lon], { radius: 2.0, stroke: false, fillColor: surfHex('dry'), fillOpacity: 0.22 })
          .on('click', () => selectByCell(c))
          .addTo(lLive);
      } else {
        L.circleMarker([c.lat, c.lon], { radius: 3.1, stroke: false, fillColor: surfHex(c.surface), fillOpacity: 0.40 })
          .bindTooltip(tip, { direction: 'top', offset: [0, -5], className: 'pe-ltip' })
          .on('click', () => selectByCell(c))
          .addTo(lLive);
      }
    }
  }

  if (state.layers.fleet && state.overview?.vehicles) {
    const fleetColor = dark ? '#4DA8DA' : '#0F5C8C';
    for (const v of state.overview.vehicles) {
      const tr = transitByVehicle(v.vehicle);
      if (tr && !isLineVisible(tr)) continue;
      const icon = L.divIcon({
        className: '',
        html: fleetPuckHtml(v.heading, fleetColor),
        iconSize: [20, 20],
        iconAnchor: [10, 10],
      });
      L.marker([v.lat, v.lon], { icon, zIndexOffset: 250 })
        .bindTooltip(`<b>${esc(v.vehicle_label || v.vehicle)}</b> · ${Math.round(v.speed_kmh || 0)} km/h<br>${esc(v.route || '')} · ${esc(fmtTemp(v.surface_temp))}`, { direction: 'top', offset: [0, -10], className: 'pe-ltip' })
        .addTo(lFleet);
    }
  }
}

function renderSvgMap() {
  const svg = $('svgMap');
  if (!svg) return;
  const dark = state.theme === 'dark';
  const riverCol = dark ? '#102233' : '#CFE3F1';
  const parkCol = dark ? '#12221E' : '#DCECE3';
  const txtCol = dark ? '#8296AB' : '#5B6D80';

  const riverPts = [
    [56.941, 24.103], [56.946, 24.100], [56.951, 24.096], [56.956, 24.095], [56.963, 24.093],
    [56.963, 24.088], [56.941, 24.095],
  ].map(([a, b]) => svgProj(a, b).join(',')).join(' ');

  const esp = svgProj(56.9545, 24.1155);
  const routeBadges = [];
  let svgVisIdx = 0;
  const routeLines = state.transit.filter(isLineVisible).map((t) => {
    const col = lineColor(t);
    const poly = t.points.map(([a, b]) => svgProj(a, b).join(',')).join(' ');
    const dash = t.kind === 'tram' ? ' stroke-dasharray="6 6"' : '';
    const bp = corridorBadgePt(t, svgVisIdx++);
    if (bp) {
      const [bx, by] = svgProj(bp[0], bp[1]);
      routeBadges.push(`<g transform="translate(${bx},${by})"><rect x="-24" y="-9" width="48" height="18" rx="5" fill="${dark ? '#1E293B' : '#2B3948'}" stroke="${dark ? '#94A8BE' : '#FFFFFF'}" stroke-width="1.2"/><text x="0" y="3.5" text-anchor="middle" fill="#F8FAFC" font-size="10" font-weight="700" font-family="var(--font-mono)">${esc(t.short)}</text></g>`);
    }
    return `<polyline fill="none" stroke="${col}" stroke-opacity="0.85" stroke-width="3.4" stroke-linecap="round" stroke-linejoin="round"${dash} points="${poly}" data-tip="${esc(t.name)}"/>`;
  }).join('');

  let swLines = '';
  if (state.layers.sidewalks && state.sidewalks?.segments) {
    for (const seg of state.sidewalks.segments) {
      if (seg.lat < MAP_BOUNDS.latMin || seg.lat > MAP_BOUNDS.latMax || seg.lon < MAP_BOUNDS.lonMin || seg.lon > MAP_BOUNDS.lonMax) continue;
      const st = seg.status || 'cleaned';
      const col = st === 'cleaned' ? (dark ? '#2DD4BF' : '#15803D') : st === 'in_progress' ? (dark ? '#FBBF24' : '#D97706') : (dark ? '#F87171' : '#DC2626');
      const op = st === 'cleaned' ? '0.38' : '0.85';
      const dash = st === 'cleaned' ? '' : ' stroke-dasharray="4 4"';
      for (const part of seg.paths || []) {
        const pts = part.map(([a, b]) => svgProj(a, b).join(',')).join(' ');
        swLines += `<polyline fill="none" stroke="${col}" stroke-opacity="${op}" stroke-width="1.8"${dash} points="${pts}" data-tip="${esc(seg.name)} · Hagberg: ${esc(st)}"/>`;
      }
    }
  }

  let out = `
    <polygon points="${riverPts}" fill="${riverCol}"/>
    <rect x="${esp[0] - 26}" y="${esp[1] - 18}" width="52" height="36" rx="8" fill="${parkCol}"/>
    ${swLines}
    ${routeLines}
    ${routeBadges.join('')}
    <text x="${svgProj(56.949, 24.098)[0]}" y="${svgProj(56.949, 24.098)[1]}" fill="${txtCol}" font-size="11" font-weight="600" transform="rotate(-76 ${svgProj(56.949, 24.098)[0]} ${svgProj(56.949, 24.098)[1]})">DAUGAVA</text>
    <text x="${svgProj(56.9445, 24.1005)[0]}" y="${svgProj(56.9445, 24.1005)[1]}" fill="${txtCol}" font-size="10">Akmens tilts</text>
    <text x="${svgProj(56.9560, 24.0975)[0]}" y="${svgProj(56.9560, 24.0975)[1]}" fill="${txtCol}" font-size="10">Vanšu tilts</text>
    <text x="${svgProj(56.9578, 24.1245)[0]}" y="${svgProj(56.9578, 24.1245)[1]}" fill="${txtCol}" font-size="10">Brīvības iela</text>
    <text x="${svgProj(56.9532, 24.1260)[0]}" y="${svgProj(56.9532, 24.1260)[1]}" fill="${txtCol}" font-size="10">K. Barona iela</text>
  `;

  if (state.layers.risk && state.rasterGrid && state.rasterScores?.n_hours && state.rasterMeta?.gx) {
    const g = state.rasterGrid, sc = state.rasterScores, m = state.rasterMeta;
    const N = g.cells.length, h = Math.min(state.hourIdx, sc.n_hours - 1), hOff = h * N;
    const latArr = m.latArr, lonArr = m.lonArr, gxArr = m.gx, gyArr = m.gy, stArr = m.st;
    const wPx = Math.max(1.8, (g.dlon / (MAP_BOUNDS.lonMax - MAP_BOUNDS.lonMin)) * 920 * 0.8);
    const tierFills = [
      dark ? 'rgba(245,158,11,0.26)' : 'rgba(245,158,11,0.22)',
      dark ? 'rgba(242,116,42,0.27)' : 'rgba(242,116,42,0.23)',
      dark ? 'rgba(226,72,52,0.28)' : 'rgba(226,72,52,0.24)',
      dark ? 'rgba(220,38,38,0.30)' : 'rgba(200,30,30,0.25)',
    ];
    const inB = (la, lo) => la >= MAP_BOUNDS.latMin && la <= MAP_BOUNDS.latMax && lo >= MAP_BOUNDS.lonMin && lo <= MAP_BOUNDS.lonMax;
    const runTip = (idx) => {
      if (idx < 0) return '';
      const c = g.cells[idx];
      return `${esc(g.streets[c[6]] || 'Riga street')} · ${sc.risk[hOff + idx]}% · ${esc(fmtTemp(sc.temp[hOff + idx] / 4.0))}`;
    };
    const polylines = [[], [], [], []], dotsSvg = [[], [], [], []];
    let cur = [], curTi = -1, curBestIdx = -1;
    const flush = () => {
      if (cur.length && curTi >= 0) {
        const tip = runTip(curBestIdx);
        if (cur.length >= 2) polylines[curTi].push([cur.join(' '), tip]);
        else dotsSvg[curTi].push([cur[0], tip]);
      }
      cur = [];
    };
    for (let i = 0; i < N; i++) {
      const la = latArr[i], lo = lonArr[i];
      if (!inB(la, lo)) { flush(); continue; }
      const rv = sc.risk[hOff + i];
      const ti = rv >= 75 ? 3 : rv >= 50 ? 2 : rv >= 25 ? 1 : 0;
      const [x, y] = svgProj(la, lo);
      const pt = `${x},${y}`;
      const j = i - 1;
      const chained = j >= 0 && stArr[j] === stArr[i]
        && Math.abs(gxArr[i] - gxArr[j]) <= 1 && Math.abs(gyArr[i] - gyArr[j]) <= 1
        && inB(latArr[j], lonArr[j]);
      if (chained && ti === curTi) {
        cur.push(pt);
        if (curBestIdx < 0 || sc.risk[hOff + i] > sc.risk[hOff + curBestIdx]) curBestIdx = i;
        continue;
      }
      const junction = chained && cur.length ? cur[cur.length - 1] : null;
      flush();
      cur = junction ? [junction, pt] : [pt];
      curTi = ti;
      curBestIdx = i;
    }
    flush();
    for (let ti = 0; ti < 4; ti++) {
      for (const [pts, tip] of polylines[ti]) {
        out += `<polyline fill="none" stroke="${tierFills[ti]}" stroke-width="${wPx.toFixed(1)}" stroke-linecap="round" stroke-linejoin="round" points="${pts}"${tip ? ` data-tip="${tip}"` : ''}/>`;
      }
      for (const [pt, tip] of dotsSvg[ti]) {
        const [x, y] = pt.split(',');
        out += `<circle cx="${x}" cy="${y}" r="${(wPx / 2).toFixed(1)}" fill="${tierFills[ti]}"${tip ? ` data-tip="${tip}"` : ''}/>`;
      }
    }
  }

  if (state.layers.live) {
    const prioMap = new Map();
    for (const p of state.overview?.priorities || []) {
      if (p.site_id) prioMap.set(p.site_id, p);
      if (p.cell) prioMap.set(p.cell, p);
      for (const mc of p.member_cells || []) prioMap.set(mc, p);
    }
    for (const c of filteredCells()) {
      const [x, y] = svgProj(c.lat, c.lon);
      const hex = surfHex(c.surface);
      const m = SURFACE_META[c.surface] || SURFACE_META.unknown;
      const p = prioMap.get(c.site_id) || prioMap.get(c.cell);
      const unassignedIce = c.surface === 'black_ice' && (!p || p.dispatch_status === 'open');
      const tipTxt = `${m.label} · ${fmtTemp(c.surface_temp)} · DoLP ${fmtNum(c.gloss)}`;
      if (unassignedIce) out += `<circle class="pulse-ring" cx="${x}" cy="${y}" r="14" fill="none" stroke="${hex}" stroke-width="2"/>`;
      if (m.shape === 'diamond') {
        out += `<polygon points="${x},${y - 8} ${x + 8},${y} ${x},${y + 8} ${x - 8},${y}" fill="${hex}" stroke="var(--bg-card)" stroke-width="1.5" style="cursor:pointer" data-cell="${esc(c.cell)}" data-tip="${esc(tipTxt)}"/>`;
      } else if (m.shape === 'triangle') {
        out += `<polygon points="${x},${y - 7} ${x + 7},${y + 6} ${x - 7},${y + 6}" fill="${hex}" stroke="var(--bg-card)" stroke-width="1.5" style="cursor:pointer" data-cell="${esc(c.cell)}" data-tip="${esc(tipTxt)}"/>`;
      } else if (m.shape === 'octagon') {
        out += `<polygon points="${x - 3},${y - 6.5} ${x + 3},${y - 6.5} ${x + 6.5},${y - 3} ${x + 6.5},${y + 3} ${x + 3},${y + 6.5} ${x - 3},${y + 6.5} ${x - 6.5},${y + 3} ${x - 6.5},${y - 3}" fill="${hex}" stroke="var(--bg-card)" stroke-width="1.4" style="cursor:pointer" data-cell="${esc(c.cell)}" data-tip="${esc(tipTxt)}"/>`;
      } else if (m.shape === 'square') {
        out += `<rect x="${x - 5.5}" y="${y - 5.5}" width="11" height="11" rx="2" fill="${hex}" stroke="var(--bg-card)" stroke-width="1.2" style="cursor:pointer" data-cell="${esc(c.cell)}" data-tip="${esc(tipTxt)}"/>`;
      } else if (c.surface === 'dry') {
        out += `<circle cx="${x}" cy="${y}" r="2.0" fill="${hex}" fill-opacity="0.22" stroke="none" style="cursor:pointer" data-cell="${esc(c.cell)}"/>`;
      } else {
        out += `<circle cx="${x}" cy="${y}" r="3.2" fill="${hex}" fill-opacity="0.42" stroke="none" style="cursor:pointer" data-cell="${esc(c.cell)}" data-tip="${esc(tipTxt)}"/>`;
      }
    }
  }

  if (state.layers.allFleet && state.liveFleet?.vehicles) {
    for (const v of state.liveFleet.vehicles) {
      if (v.lat < MAP_BOUNDS.latMin || v.lat > MAP_BOUNDS.latMax || v.lon < MAP_BOUNDS.lonMin || v.lon > MAP_BOUNDS.lonMax) continue;
      if (v.kind === 'bus' && !state.layers.bus) continue;
      if (v.kind === 'tram' && !state.layers.tram) continue;
      const [x, y] = svgProj(v.lat, v.lon);
      out += `<circle cx="${x}" cy="${y}" r="3.4" fill="${modeColor(v.kind)}" fill-opacity="0.82" stroke="var(--bg-card)" stroke-width="1" data-tip="${esc((v.type_raw || v.kind) + ' ' + (v.short || v.label))} · ${Math.round(v.speed_kmh || 0)} km/h"/>`;
    }
  }

  if (state.layers.fleet && state.overview?.vehicles) {
    const fleetColor = dark ? '#4DA8DA' : '#0F5C8C';
    for (const v of state.overview.vehicles) {
      const tr = transitByVehicle(v.vehicle);
      if (tr && !isLineVisible(tr)) continue;
      const [x, y] = svgProj(v.lat, v.lon);
      const rot = Math.round((v.heading || 0) - 90);
      out += `
        <g transform="translate(${x},${y})" data-tip="${esc(v.vehicle_label || v.vehicle)} · ${Math.round(v.speed_kmh || 0)} km/h · ${esc(v.route || '')}">
          <circle r="9" fill="var(--bg-card)" stroke="${fleetColor}" stroke-width="2"/>
          <g transform="rotate(${rot})"><polygon points="-3.5,-3 4.5,0 -3.5,3 -1.5,0" fill="${fleetColor}"/></g>
        </g>`;
    }
  }

  svg.innerHTML = out;
  svg.querySelectorAll('[data-cell]').forEach((el) => {
    el.addEventListener('click', () => {
      const cell = (state.overview?.cells || []).find((x) => x.cell === el.getAttribute('data-cell'));
      if (cell) selectByCell(cell);
    });
  });
}

function selectByCell(cell) {
  const p = (state.overview?.priorities || []).find((x) =>
    x.cell === cell.cell ||
    (x.member_cells && x.member_cells.includes(cell.cell)) ||
    (cell.site_id && x.site_id === cell.site_id)
  );
  if (p) {
    state.selectedKey = p.target_key;
    state.railTab = 'queue';
    document.querySelectorAll('[data-rail]').forEach((x) => {
      const on = x.getAttribute('data-rail') === 'queue';
      x.classList.toggle('active', on);
      x.setAttribute('aria-selected', String(on));
    });
    renderRail();
    openEvidence({
      ...p,
      surface: cell.surface || p.surface,
      gloss: cell.gloss ?? p.gloss,
      surface_temp: cell.surface_temp ?? p.surface_temp,
      texture: cell.texture ?? p.texture,
      vehicle_label: cell.vehicle_label || p.vehicle_label,
      vehicle: cell.vehicle || p.vehicle,
      evidence_key: `${p.target_key}:${cell.cell}`,
      _cell_id: cell.cell,
    });
  } else {
    openEvidence(cell);
  }
}

/* ---------- Topbar Summary Pills ---------- */
function renderTopbarSummary() {
  const k = state.overview?.kpis;
  if (!k) return;

  const iceBtn = $('iceAlertPill');
  if (iceBtn) {
    const nIce = k.black_ice_targets || 0;
    const isPressed = state.filterSurface === 'ice';
    iceBtn.classList.toggle('hidden', nIce === 0 && !isPressed);
    iceBtn.setAttribute('aria-pressed', String(isPressed));
    iceBtn.innerHTML = `${shapeSvg('diamond', surfHex('black_ice'), 10)}<span class="tnum">${nIce} Black ice</span>`;
  }

  if ($('statusText')) {
    let label = `Live · ${k.vehicles_online}/${k.vehicles_total}`;
    if (state.sim?.enabled) {
      if (state.sim.paused) label = `Paused · ${k.vehicles_online}/${k.vehicles_total}`;
      else if (state.sim.mode === 'fixture') label = `Fixture · ${k.vehicles_online}/${k.vehicles_total}`;
      else if (state.sim.mode === 'live_gps') {
        label = state.sim.gps_source === 'rigas-satiksme-live'
          ? `Live · ${k.vehicles_online}/${k.vehicles_total}`
          : `Sim · ${k.vehicles_online}/${k.vehicles_total}`;
      }
    }
    $('statusText').textContent = label;
  }
}

function renderStationPills() {
  const chip = $('topbarWxChip');
  if (!chip) return;
  const sts = (state.stations?.stations?.length ? state.stations.stations : state.risk?.stations) || [];
  if (!sts.length) {
    const avgT = state.overview?.kpis?.avg_surface_temp;
    chip.textContent = avgT != null ? `Riga · ${fmtTemp(avgT)}` : 'Riga';
    return;
  }
  const primary = sts[0];
  chip.textContent = `Riga · ${fmtTemp(primary.temp_c)}`;
  const tipLines = sts.map((s) => `${s.name}: ${fmtTemp(s.temp_c)}${s.rh != null ? `, ${s.rh}% RH` : ''}${s.wind_kmh != null ? `, ${s.wind_kmh} km/h` : ''}`);
  chip.setAttribute('data-tip', tipLines.join(' | '));
}

/* ---------- Operations Rail & Compact Sensor Popup ---------- */
function filteredQueue() {
  const list = state.overview?.priorities || [];
  return list.filter((p) => {
    if (state.filterSurface === 'ice' && !['black_ice', 'ice_likely'].includes(p.surface)) return false;
    if (state.filterSurface === 'snow' && !['snow', 'slush'].includes(p.surface)) return false;
    if (state.filterSurface === 'calm') return false;
    if (state.filterSurface !== 'all' && !['ice', 'snow', 'calm'].includes(state.filterSurface) && p.surface !== state.filterSurface) return false;
    if (state.filterStatus === 'unassigned' && p.dispatch_status !== 'open') return false;
    if (state.filterStatus === 'dispatched' && !['dispatched', 'gritted'].includes(p.dispatch_status)) return false;
    return true;
  });
}

function renderRail() {
  const ov = state.overview;
  if (!ov) return;
  const q = filteredQueue();
  if ($('tabQueueN')) $('tabQueueN').textContent = String(ov.priorities.length);
  if ($('tabClearN')) $('tabClearN').textContent = String(ov.clearances.length);
  if ($('tabFleetN')) $('tabFleetN').textContent = String(ov.vehicles.length);

  const body = $('railBody');
  if (!body) return;

  if (state.railTab === 'queue') {
    if ($('railMeta')) $('railMeta').textContent = `${q.length} open`;
    if (!q.length) {
      const hasFilt = state.filterSurface !== 'all' || state.filterStatus !== 'all';
      body.innerHTML = `<div class="empty-state"><span>${hasFilt ? 'No matching hazards.' : 'All monitored corridors clear.'}</span>${hasFilt ? '<button type="button" class="btn" id="emptyReset">Clear filters</button>' : ''}</div>`;
      $('emptyReset')?.addEventListener('click', resetFilters);
      return;
    }
    body.innerHTML = q.map((p) => {
      const pct = Math.max(6, Math.min(100, Number(p.score) || 0));
      const cleanName = cleanSiteTitle(p.site);
      let actionHtml = '';
      let crewHtml = '';
      if (p.dispatch_status === 'open') {
        actionHtml = `<button type="button" class="row-act-btn primary" data-qact="dispatch" data-qkey="${esc(p.target_key)}">Dispatch</button>`;
      } else if (p.dispatch_status === 'dispatched') {
        crewHtml = `<span class="disp-chip dispatched">${esc(shortCrew(p.crew))}</span>`;
        actionHtml = `<button type="button" class="row-act-btn" data-qact="gritted" data-qkey="${esc(p.target_key)}">Verify</button>`;
      } else {
        crewHtml = `<span class="disp-chip gritted">Pass ${p.clear_votes || 0}/3</span>`;
      }
      const tipText = `${p.site}${p.reasons?.length ? ' · ' + p.reasons.join(', ') : ''}`;
      return `
      <div class="list-row ${state.selectedKey === p.target_key ? 'selected' : ''}" role="button" tabindex="0" data-key="${esc(p.target_key)}" data-tip="${esc(tipText)}">
        <div class="row-main">
          <span class="row-title">${esc(cleanName)}</span>
          ${actionHtml}
        </div>
        <div class="row-sub">
          <span style="display:inline-flex;align-items:center;gap:6px">${badgeHtml(p.surface, true)}<span class="mono">${fmtTemp(p.surface_temp)}</span></span>
          ${crewHtml}
        </div>
        <span class="q-track" aria-hidden="true"><span class="q-fill ${esc(p.surface)}" style="width:${pct}%"></span></span>
      </div>`;
    }).join('');

    body.querySelectorAll('[data-qact]').forEach((actBtn) => {
      actBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        const key = actBtn.getAttribute('data-qkey');
        const act = actBtn.getAttribute('data-qact');
        const p = ov.priorities.find((x) => x.target_key === key);
        if (p) sendDispatch(p, act, p.crew || CREWS[0]);
      });
    });
    const openRow = (row) => {
      state.selectedKey = row.getAttribute('data-key');
      const p = ov.priorities.find((x) => x.target_key === state.selectedKey);
      if (p) {
        focusMap(p.lat, p.lon);
        renderRail();
        openEvidence(p);
      }
    };
    body.querySelectorAll('[data-key]').forEach((row) => {
      row.addEventListener('click', () => openRow(row));
      row.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); openRow(row); }
      });
    });
  } else if (state.railTab === 'cleared') {
    if ($('railMeta')) $('railMeta').textContent = `${ov.clearances.length} verified`;
    let contractorHtml = '';
    if (state.sidewalks?.counts) {
      const sc = state.sidewalks.counts;
      const portalUrl = state.sidewalks.portal_url || 'https://hagberg.pgis.lv/#/lv/dashboard';
      const openN = (sc.in_progress || 0) + (sc.pending || 0);
      contractorHtml = `
        <div class="contractor-strip" data-tip="Live SIA Hagberg contractor sidewalk status">
          <div class="contractor-meta">
            <b>Hagberg Sidewalks</b>
            <span class="contractor-sub"><span class="tnum">${sc.cleaned.toLocaleString()}/${sc.total.toLocaleString()}</span> cleaned${openN ? ` &middot; ${openN} active` : ''}</span>
          </div>
          <a class="hagberg-link" href="${esc(portalUrl)}" target="_blank" rel="noopener noreferrer">GIS &#8599;</a>
        </div>`;
    }
    if (!ov.clearances.length) {
      body.innerHTML = `${contractorHtml}<div class="empty-state"><span>Verified clearances appear after 3 clean vehicle passes.</span></div>`;
      return;
    }
    body.innerHTML = contractorHtml + ov.clearances.slice(0, 24).map((c) => {
      const sw = (c.lat != null && c.lon != null) ? nearestSidewalk(c.lat, c.lon, 160) : null;
      const hagTag = sw?.seg?.status === 'cleaned' ? ' &middot; Hagberg &#10003;' : '';
      return `
      <div class="list-row" style="cursor:default">
        <div class="row-main">
          <span class="row-title">${esc(cleanSiteTitle(c.site_name || 'Rīga corridor'))}</span>
          <span class="disp-chip gritted">${esc(c.vehicle_label || 'Tram 1')}</span>
        </div>
        <div class="row-sub">
          <span>${esc((SURFACE_META[c.was] || SURFACE_META.unknown).label)} &rarr; Dry (${c.verified_passes || 3}&times;)${hagTag}</span>
          <span class="mono">${ago(c.cleared_t)}</span>
        </div>
      </div>`;
    }).join('');
  } else {
    if ($('railMeta')) $('railMeta').textContent = `${ov.kpis.vehicles_online} online`;
    if (!ov.vehicles.length) {
      body.innerHTML = `<div class="empty-state"><span>No vehicles reporting yet.</span></div>`;
      return;
    }
    body.innerHTML = ov.vehicles.map((v) => `
      <button type="button" class="list-row" data-lat="${v.lat}" data-lon="${v.lon}">
        <div class="row-main">
          <span class="row-title mono">${esc(v.vehicle_label || v.vehicle)}</span>
          <span class="disp-chip ${v.online ? 'gritted' : ''}">${v.online ? 'Online' : 'Offline'}</span>
        </div>
        <div class="row-sub">
          <span>${esc(v.route || 'Riga loop')}</span>
          <span class="mono">${Math.round(v.speed_kmh || 0)} km/h &middot; ${fmtTemp(v.surface_temp)}</span>
        </div>
      </button>
    `).join('');
    body.querySelectorAll('[data-lat]').forEach((btn) => {
      btn.addEventListener('click', () => focusMap(btn.getAttribute('data-lat'), btn.getAttribute('data-lon')));
    });
  }
}

function closeEvidence() {
  $('evidenceCard')?.classList.add('hidden');
  state.selectedKey = null;
  if (state.overview) renderRail();
}

function _evBucket(surface) {
  if (['black_ice', 'ice_likely', 'frost_risk'].includes(surface)) return 'ice';
  if (surface === 'obstruction') return 'obs';
  if (['snow', 'slush'].includes(surface)) return 'snow';
  return 'clear';
}

function evidenceSlotKey(item) {
  const surf = item.surface || 'black_ice';
  const bucket = _evBucket(surf);
  const cellId = item._cell_id || item.cell || '';
  const cells = [...new Set(
    (state.overview?.cells || [])
      .filter((c) => _evBucket(c.surface) === bucket && c.cell)
      .map((c) => c.cell)
  )].sort();
  let slot = cellId ? cells.indexOf(cellId) : -1;
  if (slot < 0 && item.target_key) {
    const prios = (state.overview?.priorities || [])
      .filter((p) => _evBucket(p.surface) === bucket)
      .map((p) => p.target_key);
    slot = prios.indexOf(item.target_key);
  }
  const base = item.evidence_key || item.target_key || item.cell || item.site || 'dot';
  return slot >= 0 ? `#${slot}:${base}:v2` : `${base}:v2`;
}

async function openEvidence(item) {
  const card = $('evidenceCard');
  if (!card || !item) return;
  card.classList.remove('hidden');
  const surf = item.surface || 'black_ice';
  const title = cleanSiteTitle(item.site || item.location || item.site_name || 'Rīga corridor');
  const stChip = item.readonly
    ? `<span class="disp-chip gritted">Verified</span>`
    : (item.dispatch_status && item.dispatch_status !== 'open'
      ? `<span class="disp-chip ${esc(item.dispatch_status)}">${item.dispatch_status === 'dispatched' ? esc(shortCrew(item.crew)) : `Pass ${item.clear_votes || 0}/3`}</span>`
      : '');
  $('evTitle').textContent = title;
  $('evSub').innerHTML = `${badgeHtml(surf, true)} ${stChip}`;

  const dolpVal = item.gloss != null ? Number(item.gloss) : null;
  const tVal = item.surface_temp != null ? Number(item.surface_temp) : null;
  $('evDolp').textContent = dolpVal != null ? `${dolpVal.toFixed(2)}` : '—';
  $('evTemp').textContent = fmtTemp(tVal);
  $('evVeh').textContent = item.vehicle_label || item.vehicle || 'Sensor';

  const cBox = $('evContractor');
  if (cBox) {
    const swList = state.sidewalks?.segments;
    if (!swList?.length) {
      cBox.classList.add('hidden');
    } else {
      const portalUrl = state.sidewalks.portal_url || 'https://hagberg.pgis.lv/#/lv/dashboard';
      const match = (item.lat != null && item.lon != null) ? nearestSidewalk(item.lat, item.lon, 160) : null;
      const isHaz = !!(SURFACE_META[surf]?.haz);
      let cls = 'ev-contractor';
      let label = 'Hagberg: Roadway / bridge';
      let tip = 'Outside municipal sidewalk contractor polygon (>160m)';
      if (match) {
        const s = match.seg;
        if (s.status === 'cleaned' && isHaz) {
          cls = 'ev-contractor conflict';
          label = `Hagberg: Cleaned · ${surf.includes('ice') ? 'Refreeze' : 'Residual'}`;
          tip = `${s.name} (${s.district}) — contractor logged ${s.tasks || 0} passes (${Math.round(match.distM)}m), PolarEye detects ${SURFACE_META[surf].label}`;
        } else if (s.status === 'cleaned') {
          label = `Hagberg: Cleaned (${s.tasks || 0}×)`;
          tip = `${s.name} · ${s.district}`;
        } else {
          cls = 'ev-contractor conflict';
          label = `Hagberg: ${s.status === 'in_progress' ? 'In progress' : 'Pending'}`;
          tip = `${s.name} · ${s.district}`;
        }
      }
      cBox.className = cls;
      cBox.setAttribute('data-tip', tip);
      cBox.innerHTML = `<span>${esc(label)}</span><a class="hagberg-link" href="${esc(portalUrl)}" target="_blank" rel="noopener noreferrer">GIS &#8599;</a>`;
    }
  }

  const actBox = $('evActions');
  if (item.readonly || !item.target_key) {
    actBox.classList.add('hidden');
  } else {
    actBox.classList.remove('hidden');
    const crewSel = item.crew || CREWS[0];
    $('evCrewSelect').innerHTML = CREWS.map((c) => `<option value="${esc(c)}" ${c === crewSel ? 'selected' : ''}>${esc(c)}</option>`).join('');
    $('evDispatchBtn').onclick = () => sendDispatch(item, 'dispatch', $('evCrewSelect').value);
    $('evGritBtn').onclick = () => sendDispatch(item, 'gritted', $('evCrewSelect').value);
    $('evSnoozeBtn').onclick = () => { closeEvidence(); sendDispatch(item, 'snooze', $('evCrewSelect').value); };
  }

  const reqN = ++state.seqEv;
  const qs = new URLSearchParams({
    surface: surf,
    temp: tVal != null ? String(tVal) : '',
    gloss: dolpVal != null ? String(dolpVal) : '',
    texture: item.texture != null ? String(item.texture) : '',
    key: evidenceSlotKey(item),
    v: '2',
  });
  try {
    const res = await fetch(`/api/evidence?${qs}`);
    if (!res.ok) return;
    const ev = await res.json();
    if (reqN !== state.seqEv) return;
    if (ev.preview && $('evImg')) $('evImg').src = ev.preview;
    if (ev.dolp != null && $('evDolp')) $('evDolp').textContent = `${Number(ev.dolp).toFixed(2)}`;
    if ($('evDolpStat') && (ev.rule_title || ev.led_status)) {
      $('evDolpStat').setAttribute('data-tip', [ev.rule_title, ev.led_status].filter(Boolean).join(' · '));
    }
  } catch (_) {}
}

async function sendDispatch(p, action, crew) {
  const body = {
    target_key: p.target_key || p.name,
    action,
    crew,
    lat: p.lat,
    lon: p.lon,
    surface: p.surface || 'black_ice',
    site_id: p.site_id || p.id || null,
    site_name: p.site || p.name || null,
    cell: p.cell || null,
  };
  try {
    const res = await fetch('/api/dispatch', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    if (!res.ok) throw new Error('dispatch failed');
    const labels = { dispatch: 'Dispatched', gritted: 'Treated (awaiting 3 clean passes)', snooze: 'Snoozed' };
    toast(`${labels[action] || action}: ${cleanSiteTitle(body.target_key)}`);
    if (action === 'snooze') state.selectedKey = null;
    await refreshOverview();
  } catch (_) {
    toast('Could not update dispatch');
  }
}

/* ---------- Navigation, Popovers & Polling ---------- */
function switchView(v) {
  const target = v === 'vision' ? 'vision' : 'ops';
  state.view = target;
  $('viewOps')?.classList.toggle('hidden', target !== 'ops');
  $('viewVision')?.classList.toggle('hidden', target !== 'vision');
  $('opsToolbarGroup')?.classList.toggle('hidden', target !== 'ops');
  $('visToolbarGroup')?.classList.toggle('hidden', target !== 'vision');
  document.querySelectorAll('[data-view]').forEach((b) => {
    const on = b.getAttribute('data-view') === target;
    b.classList.toggle('active', on);
    b.setAttribute('aria-pressed', String(on));
  });
  if (target === 'ops' && lMap) { setTimeout(() => lMap.invalidateSize(), 60); renderMapData(); }
  if (target === 'vision') window.PolarEyeVision?.activate?.();
  closePopovers();
}

function closePopovers() {
  $('tip')?.classList.remove('show');
  $('filterPop')?.classList.add('hidden');
  $('demoPop')?.classList.add('hidden');
  $('layersPop')?.classList.add('hidden');
  $('mobileMenu')?.classList.add('hidden');
  $('filterBtn')?.setAttribute('aria-expanded', 'false');
  $('demoBtn')?.setAttribute('aria-expanded', 'false');
  $('layersBtn')?.setAttribute('aria-expanded', 'false');
  $('menuBtn')?.setAttribute('aria-expanded', 'false');
}

function resetFilters() {
  state.filterSurface = 'all';
  state.filterStatus = 'all';
  renderFilterChips();
  renderTopbarSummary();
  renderRail();
  renderMapData();
}

function renderFilterChips() {
  const surfs = [['all', 'All'], ['ice', 'Ice'], ['obstruction', 'Obstruction'], ['snow', 'Snow & Slush'], ['calm', 'Wet & Dry']];
  if ($('surfChips')) {
    $('surfChips').innerHTML = surfs.map(([k, l]) => `<button type="button" class="chip-btn ${state.filterSurface === k ? 'active' : ''}" data-fs="${k}">${l}</button>`).join('');
    $('surfChips').querySelectorAll('[data-fs]').forEach((b) => {
      b.addEventListener('click', () => {
        state.filterSurface = b.getAttribute('data-fs');
        renderFilterChips();
        renderTopbarSummary();
        renderRail();
        renderMapData();
      });
    });
  }

  const stats = [['all', 'All'], ['unassigned', 'Unassigned'], ['dispatched', 'Dispatched']];
  if ($('statusChips')) {
    $('statusChips').innerHTML = stats.map(([k, l]) => `<button type="button" class="chip-btn ${state.filterStatus === k ? 'active' : ''}" data-fst="${k}">${l}</button>`).join('');
    $('statusChips').querySelectorAll('[data-fst]').forEach((b) => {
      b.addEventListener('click', () => {
        state.filterStatus = b.getAttribute('data-fst');
        renderFilterChips();
        renderRail();
      });
    });
  }

  const activeCount = (state.filterSurface !== 'all' ? 1 : 0) + (state.filterStatus !== 'all' ? 1 : 0);
  if ($('filterLabel')) $('filterLabel').textContent = activeCount ? `Filter (${activeCount})` : 'Filter';
  $('filterBtn')?.classList.toggle('active', activeCount > 0);
}

function renderDemoPop() {
  if (!state.sim?.enabled) return;
  $('demoBtn')?.classList.remove('hidden');
  if ($('simClock')) $('simClock').textContent = state.sim.mode === 'live_gps' ? `${state.sim.fleet_tracked || 0} tracked` : `${Math.round(state.sim.t_sim || 0)}s`;
  if ($('simToggle')) $('simToggle').textContent = state.sim.paused ? 'Resume' : 'Pause';
  $('liveDot')?.classList.toggle('paused', !!state.sim.paused);

  if (state.sim.last_event) $('statusPill')?.setAttribute('data-tip', state.sim.last_event);
  renderTopbarSummary();

  const modes = [
    ['live_gps', 'Live RS GPS', 'use_live_gps'],
    ['demo', 'Sim fleet', 'use_sim_fleet'],
    ['fixture', 'QA Fixture', 'load_fixture'],
  ];
  if ($('simModeChips')) {
    $('simModeChips').innerHTML = modes.map(([m, lbl, cmd]) =>
      `<button type="button" class="chip-btn ${state.sim.mode === m ? 'active' : ''}" data-scmd="${cmd}">${lbl}</button>`
    ).join('');
    $('simModeChips').querySelectorAll('[data-scmd]').forEach((b) => {
      b.addEventListener('click', () => simCmd({ cmd: b.getAttribute('data-scmd') }));
    });
  }

  const speeds = [1, 4, 8, 20];
  if ($('speedChips')) {
    $('speedChips').innerHTML = speeds.map((s) => `<button type="button" class="chip-btn ${Math.round(state.sim.speedup) === s ? 'active' : ''}" data-spd="${s}">${s}&times;</button>`).join('');
    $('speedChips').querySelectorAll('[data-spd]').forEach((b) => {
      b.addEventListener('click', () => simCmd({ cmd: 'speedup', speedup: Number(b.getAttribute('data-spd')) }));
    });
  }
}

async function simCmd(payload) {
  try {
    const res = await fetch('/api/sim', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
    if (!res.ok) throw new Error('sim failed');
    const data = await res.json();
    state.sim = data.sim;
    renderDemoPop();
    if (state.sim?.last_event) toast(state.sim.last_event);
    await Promise.all([refreshOverview(), refreshRisk(), refreshRasterScores(), refreshStations(), refreshLiveFleet()]);
  } catch (_) {
    toast('Simulation command failed');
  }
}

async function refreshRasterGrid() {
  if (state.rasterGrid) return;
  try {
    const res = await fetch('/api/raster/grid');
    if (!res.ok) return;
    const g = await res.json();
    const N = g.cells.length;
    const cellByKey = new Map();
    const latArr = new Float32Array(N);
    const lonArr = new Float32Array(N);
    const gx = new Int32Array(N);
    const gy = new Int32Array(N);
    const st = new Int32Array(N);
    for (let i = 0; i < N; i++) {
      const c = g.cells[i];
      gx[i] = c[0]; gy[i] = c[1]; st[i] = c[6];
      cellByKey.set(`${c[0]}:${c[1]}`, i);
      latArr[i] = g.lat0 + (c[1] + 0.5) * g.dlat;
      lonArr[i] = g.lon0 + (c[0] + 0.5) * g.dlon;
    }
    state.rasterGrid = g;
    state.rasterMeta = { cellByKey, latArr, lonArr, gx, gy, st };
    renderMapData();
  } catch (_) {}
}

async function refreshRasterScores() {
  const n = ++state.seqRaster;
  const w = state.weather;
  const q = new URLSearchParams({ mode: w.mode, event: w.event || '', date: w.date || '', scenario: w.scenario || 'freeze_thaw' });
  try {
    const res = await fetch(`/api/raster/scores?${q}`);
    if (!res.ok) return;
    const data = await res.json();
    if (n !== state.seqRaster) return;
    state.rasterScores = {
      ...data,
      risk: b64ToU8(data.risk_b64),
      temp: b64ToI8(data.temp_b64),
      reason: b64ToU8(data.reason_b64),
    };
    state.rasterRev = (state.rasterRev || 0) + 1;
    renderMapData();
  } catch (_) {}
}

async function refreshOverview() {
  const n = ++state.seqOverview;
  try {
    const res = await fetch('/api/overview?window=3600');
    if (!res.ok) throw new Error('overview');
    const data = await res.json();
    if (n !== state.seqOverview) return;
    state.overview = data;
    $('errorBanner')?.classList.add('hidden');
    $('liveDot')?.classList.remove('err');
    renderAll();
  } catch (_) {
    if (n !== state.seqOverview) return;
    $('errorBanner')?.classList.remove('hidden');
    $('liveDot')?.classList.add('err');
  }
}

async function refreshRisk() {
  const n = ++state.seqRisk;
  const w = state.weather;
  const q = new URLSearchParams({ mode: w.mode, event: w.event || '', date: w.date || '', scope: w.scope || 'region', scenario: w.scenario || 'freeze_thaw' });
  try {
    const res = await fetch(`/api/risk?${q}`);
    if (!res.ok) throw new Error('risk');
    const data = await res.json();
    if (n !== state.seqRisk) return;
    state.risk = data;
    if ($('hourScrub')) $('hourScrub').max = String(Math.max(0, (data.weather?.length || 1) - 1));
    renderStationPills();
    renderMapData();
    refreshRasterScores();
  } catch (_) {}
}

async function refreshStations() {
  const n = ++state.seqStations;
  try {
    const res = await fetch('/api/stations');
    if (!res.ok) return;
    const data = await res.json();
    if (n !== state.seqStations) return;
    state.stations = data;
    renderStationPills();
    renderMapData();
  } catch (_) {}
}

async function refreshLiveFleet() {
  const n = ++state.seqFleet;
  try {
    const res = await fetch('/api/live-fleet');
    if (!res.ok) return;
    const data = await res.json();
    if (n !== state.seqFleet) return;
    state.liveFleet = data;
    if ($('allFleetN')) $('allFleetN').textContent = data.total ? `(${data.total})` : '';
    if (state.layers.allFleet) renderMapData();
  } catch (_) {}
}

async function refreshSidewalks() {
  const n = ++state.seqSidewalks;
  try {
    const res = await fetch('/api/sidewalks');
    if (!res.ok) return;
    const data = await res.json();
    if (n !== state.seqSidewalks) return;
    state.sidewalks = data;
    if ($('sidewalkN') && data.counts) $('sidewalkN').textContent = `(${data.counts.cleaned})`;
    if ($('layersHagbergLink') && data.portal_url) $('layersHagbergLink').href = data.portal_url;
    renderMapData();
    if (state.railTab === 'cleared') renderRail();
  } catch (_) {}
}

async function refreshSim() {
  try {
    const res = await fetch('/api/sim');
    if (res.ok) {
      state.sim = await res.json();
      renderDemoPop();
    }
  } catch (_) {}
}

function renderAll() {
  renderTopbarSummary();
  renderStationPills();
  renderRoutePills();
  renderRail();
  renderMapData();
}

function buildMobileMenu() {
  const items = [
    ['Live Map', () => switchView('ops')],
    ['AI Proof', () => switchView('vision')],
    [state.theme === 'dark' ? 'Light theme' : 'Dark theme', () => applyTheme(state.theme === 'dark' ? 'light' : 'dark')],
    ...(state.view === 'ops' ? [['Filter', () => { closePopovers(); $('filterPop')?.classList.remove('hidden'); }]] : []),
    ...(state.view === 'ops' && state.sim?.enabled ? [['Demo controls', () => { closePopovers(); $('demoPop')?.classList.remove('hidden'); }]] : []),
  ];
  if ($('mobileMenu')) {
    $('mobileMenu').innerHTML = items.map(([lbl], i) => `<button type="button" class="menu-tile" data-mm="${i}">${esc(lbl)}</button>`).join('');
    $('mobileMenu').querySelectorAll('[data-mm]').forEach((b) => {
      b.addEventListener('click', () => { items[+b.getAttribute('data-mm')][1](); closePopovers(); });
    });
  }
}

function wireEvents() {
  document.querySelectorAll('[data-view]').forEach((b) => {
    b.addEventListener('click', () => switchView(b.getAttribute('data-view')));
  });
  document.querySelectorAll('[data-rail]').forEach((b) => {
    b.addEventListener('click', () => {
      state.selectedKey = null;
      state.railTab = b.getAttribute('data-rail');
      document.querySelectorAll('[data-rail]').forEach((x) => {
        const on = x === b;
        x.classList.toggle('active', on);
        x.setAttribute('aria-selected', String(on));
      });
      renderRail();
    });
  });

  $('iceAlertPill')?.addEventListener('click', () => {
    state.filterSurface = state.filterSurface === 'ice' ? 'all' : 'ice';
    state.railTab = 'queue';
    document.querySelectorAll('[data-rail]').forEach((x) => {
      const on = x.getAttribute('data-rail') === 'queue';
      x.classList.toggle('active', on);
      x.setAttribute('aria-selected', String(on));
    });
    renderFilterChips();
    renderTopbarSummary();
    renderRail();
    renderMapData();
  });

  $('themeBtn')?.addEventListener('click', () => applyTheme(state.theme === 'dark' ? 'light' : 'dark'));
  $('filterBtn')?.addEventListener('click', (e) => {
    e.stopPropagation();
    const open = $('filterPop')?.classList.contains('hidden');
    closePopovers();
    if (open) { $('filterPop')?.classList.remove('hidden'); $('filterBtn')?.setAttribute('aria-expanded', 'true'); }
  });
  $('demoBtn')?.addEventListener('click', (e) => {
    e.stopPropagation();
    const open = $('demoPop')?.classList.contains('hidden');
    closePopovers();
    if (open) { $('demoPop')?.classList.remove('hidden'); $('demoBtn')?.setAttribute('aria-expanded', 'true'); }
  });
  $('layersBtn')?.addEventListener('click', (e) => {
    e.stopPropagation();
    const open = $('layersPop')?.classList.contains('hidden');
    closePopovers();
    if (open) { $('layersPop')?.classList.remove('hidden'); $('layersBtn')?.setAttribute('aria-expanded', 'true'); }
  });
  $('evClose')?.addEventListener('click', closeEvidence);
  $('menuBtn')?.addEventListener('click', (e) => {
    e.stopPropagation();
    const open = $('mobileMenu')?.classList.contains('hidden');
    closePopovers();
    if (open) { buildMobileMenu(); $('mobileMenu')?.classList.remove('hidden'); $('menuBtn')?.setAttribute('aria-expanded', 'true'); }
  });
  document.addEventListener('click', (e) => {
    if (!e.target.closest?.('.popover, .mobile-menu, #filterBtn, #demoBtn, #layersBtn, #menuBtn')) closePopovers();
  });
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
      closePopovers();
      if ($('evidenceCard') && !$('evidenceCard').classList.contains('hidden')) closeEvidence();
    }
  });

  $('filterReset')?.addEventListener('click', resetFilters);
  $('retryBtn')?.addEventListener('click', () => { refreshOverview(); refreshRisk(); });
  $('mapFitBtn')?.addEventListener('click', fitRigaMap);
  $('mapRegionBtn')?.addEventListener('click', fitRegionMap);
  $('mapModeBtn')?.addEventListener('click', toggleMapMode);

  if ($('chkRisk')) $('chkRisk').checked = state.layers.risk;
  $('chkBus')?.addEventListener('change', (e) => { state.layers.bus = e.target.checked; renderRoutePills(); renderMapData(); });
  $('chkTram')?.addEventListener('change', (e) => { state.layers.tram = e.target.checked; renderRoutePills(); renderMapData(); });
  $('chkLive')?.addEventListener('change', (e) => { state.layers.live = e.target.checked; renderMapData(); });
  $('chkFleet')?.addEventListener('change', (e) => { state.layers.fleet = e.target.checked; renderMapData(); });
  $('chkAllFleet')?.addEventListener('change', (e) => {
    state.layers.allFleet = e.target.checked;
    if (state.layers.allFleet) refreshLiveFleet();
    else renderMapData();
  });
  $('chkRisk')?.addEventListener('change', (e) => { state.layers.risk = e.target.checked; renderMapData(); });
  if ($('chkSidewalks')) $('chkSidewalks').checked = state.layers.sidewalks;
  $('chkSidewalks')?.addEventListener('change', (e) => { state.layers.sidewalks = e.target.checked; renderMapData(); });
  $('hourScrub')?.addEventListener('input', (e) => {
    state.hourIdx = +e.target.value;
    if (state.hourIdx > 0 && !state.layers.risk) {
      state.layers.risk = true;
      if ($('chkRisk')) $('chkRisk').checked = true;
    }
    const hr = state.risk?.weather?.[state.hourIdx];
    if ($('scrubLabel')) {
      $('scrubLabel').textContent = state.hourIdx === 0 ? 'Now' : (hr ? `${String(hr.hour).padStart(2, '0')}:00` : `+${state.hourIdx}h`);
    }
    renderMapData();
  });

  $('simToggle')?.addEventListener('click', () => simCmd({ cmd: state.sim?.paused ? 'resume' : 'pause' }));
  $('simInjectHotspots')?.addEventListener('click', () => simCmd({ cmd: 'inject_hotspots' }));
  $('simGrit')?.addEventListener('click', () => simCmd({ cmd: 'grit_next' }));
  $('simRefreeze')?.addEventListener('click', () => simCmd({ cmd: 'trigger_refreeze' }));
  $('simReset')?.addEventListener('click', () => simCmd({ cmd: 'reset' }));
}

async function refreshRoutes() {
  try {
    const res = await fetch('/api/transit');
    if (res.ok) {
      state.transit = await res.json();
      state.enabledLines = new Set(state.transit.map((t) => t.name));
      renderRoutePills();
    }
  } catch (_) {}
}

async function boot() {
  initTooltip();
  applyTheme(state.theme);
  initMap();
  renderFilterChips();
  wireEvents();
  await Promise.all([refreshRasterGrid(), refreshRoutes(), refreshSim(), refreshStations(), refreshLiveFleet(), refreshSidewalks(), refreshOverview(), refreshRisk()]);
  setInterval(refreshOverview, 2500);
  setInterval(refreshSim, 3000);
  setInterval(() => { if (state.layers.allFleet) refreshLiveFleet(); }, 6000);
  setInterval(refreshStations, 120000);
  setInterval(refreshRisk, 120000);
  setInterval(refreshSidewalks, 300000);
}

window.PolarEyeApp = {
  switchView,
  refreshOverview,
  toast,
  badgeHtml,
  shapeSvg,
  surfHex,
  fmtTemp,
  getState: () => state,
};

boot();
