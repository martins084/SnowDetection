/* PolarEye AI Proof — Pure Visual Detection Gallery (Zero-Drift SVG Overlays) */
'use strict';

(function () {
  const ROOT_ID = 'viewVision';
  const $v = (id) => document.getElementById(id);
  const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

  const MASK_PALETTE = {
    snowbank:        { fill: 'rgba(56, 189, 248, 0.36)', stroke: '#FFFFFF', halo: 'rgba(14, 116, 144, 0.60)', dot: '#38BDF8', w: 2.2 },
    obstruction:     { fill: 'rgba(251, 146, 60, 0.32)', stroke: '#FFEDD5', halo: 'rgba(154, 52, 18, 0.55)',  dot: '#FB923C', w: 2.1 },
    pavement_damage: { fill: 'rgba(192, 132, 252, 0.36)',stroke: '#F3E8FF', halo: 'rgba(107, 33, 168, 0.55)', dot: '#C084FC', w: 2.2 },
    slush:           { fill: 'rgba(139, 92, 246, 0.25)', stroke: '#DDD6FE', halo: null,                       dot: '#A78BFA', w: 1.6 },
    glossy_ice_risk: { fill: 'rgba(34, 211, 238, 0.30)', stroke: '#A5F3FC', halo: null,                       dot: '#22D3EE', w: 1.8 },
    snow:            { fill: 'rgba(148, 163, 184, 0.20)',stroke: 'rgba(226, 232, 240, 0.72)', halo: null,     dot: '#CBD5E1', w: 1.3 },
    wet:             { fill: 'rgba(56, 189, 248, 0.22)', stroke: '#BAE6FD', halo: null,                       dot: '#38BDF8', w: 1.4 },
    dry:             { fill: 'rgba(52, 211, 153, 0.16)', stroke: '#A7F3D0', halo: null,                       dot: '#34D399', w: 1.3 },
    pedestrian:      { fill: 'rgba(74, 222, 128, 0.26)', stroke: '#BBF7D0', halo: null,                       dot: '#4ADE80', w: 1.8 },
    vehicle:         { fill: 'rgba(148, 163, 184, 0.20)',stroke: '#E2E8F0', halo: null,                       dot: '#94A3B8', w: 1.5 },
  };

  const state = {
    initialized: false,
    loading: false,
    error: '',
    modelVersion: '',
    items: [],
    mode: 'ai',      // 'ai' | 'raw'
    peekRaw: false,  // hold Space to temporarily view Original frame
    lightboxIdx: -1,
    controlsBound: false,
  };

  function styleForItem(key) {
    return MASK_PALETTE[key] || MASK_PALETTE.obstruction;
  }

  function detectionStyle(det) {
    if (det.kind === 'snowbank') return MASK_PALETTE.snowbank;
    if (det.kind === 'slush_patch') return MASK_PALETTE.slush;
    if (det.kind === 'glossy_patch' || det.kind === 'puddle_wet') return MASK_PALETTE.glossy_ice_risk;
    if (det.category === 'pavement_damage') return MASK_PALETTE.pavement_damage;
    if (det.category === 'pedestrian') return MASK_PALETTE.pedestrian;
    if (det.category === 'vehicle') return MASK_PALETTE.vehicle;
    return MASK_PALETTE.obstruction;
  }

  function smoothClosedPathD(pts, natW, natH) {
    if (!pts || pts.length < 3) return '';
    const px = pts.map(([nx, ny]) => [nx * natW, ny * natH]);
    const n = px.length;
    if (n <= 4) {
      return `${px.map(([x, y], i) => `${i === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`).join(' ')} Z`;
    }
    const sx = (px[n - 1][0] + px[0][0]) * 0.5;
    const sy = (px[n - 1][1] + px[0][1]) * 0.5;
    let d = `M${sx.toFixed(1)},${sy.toFixed(1)}`;
    for (let i = 0; i < n; i++) {
      const p0 = px[i];
      const p1 = px[(i + 1) % n];
      const mx = (p0[0] + p1[0]) * 0.5;
      const my = (p0[1] + p1[1]) * 0.5;
      d += ` Q${p0[0].toFixed(1)},${p0[1].toFixed(1)} ${mx.toFixed(1)},${my.toFixed(1)}`;
    }
    return `${d} Z`;
  }

  function overlayMarkup(item) {
    const natW = item.width || 1280;
    const natH = item.height || 800;
    const dets = (item.detections || []).filter((d) => (d.confidence || 0) >= 0.40);
    const hasSnowbankInstance = dets.some((d) => d.kind === 'snowbank' && d.mask_polygon?.length >= 3);

    const parts = [
      `<rect width="${natW}" height="${natH}" fill="rgba(8,13,20,0.08)"/>`,
    ];

    // 1. Ground-constrained surface masks (skip noisy CLIPSeg pothole_crack blobs & trace <25% snow on bare pavement)
    for (const m of item.surface_masks || []) {
      if ((m.confidence || 0) < 0.42) continue;
      if (m.cls === 'pothole_crack') continue;
      if (m.cls === 'snow' && (item.surface_pred?.snow_coverage_pct || 0) < 25) continue;
      if (m.cls === 'snowbank' && hasSnowbankInstance) continue;
      const st = styleForItem(m.cls);
      for (const poly of m.polygons || []) {
        const d = smoothClosedPathD(poly, natW, natH);
        if (!d) continue;
        parts.push(`<path d="${d}" fill="${st.fill}" stroke="${st.stroke}" stroke-width="${st.w}" vector-effect="non-scaling-stroke" stroke-linejoin="round" stroke-dasharray="6 4"/>`);
      }
    }

    // 2. Instance detections: crisp contour polygons, never giant rects over segmented masks
    for (const det of dets) {
      const st = detectionStyle(det);
      if (det.mask_polygon?.length >= 3) {
        const d = smoothClosedPathD(det.mask_polygon, natW, natH);
        if (!d) continue;
        if (st.halo) {
          parts.push(`<path d="${d}" fill="none" stroke="${st.halo}" stroke-width="${st.w + 2.2}" vector-effect="non-scaling-stroke" stroke-linejoin="round"/>`);
        }
        parts.push(`<path d="${d}" fill="${st.fill}" stroke="${st.stroke}" stroke-width="${st.w}" vector-effect="non-scaling-stroke" stroke-linejoin="round"/>`);
      } else if (det.bbox?.length === 4) {
        const [bx, by, bw, bh] = det.bbox;
        parts.push(`<rect x="${(bx * natW).toFixed(1)}" y="${(by * natH).toFixed(1)}" width="${(bw * natW).toFixed(1)}" height="${(bh * natH).toFixed(1)}" rx="6" fill="${st.fill}" stroke="${st.stroke}" stroke-width="${st.w}" vector-effect="non-scaling-stroke"/>`);
      }
    }

    return parts.join('');
  }

  function cardBadges(item) {
    const pills = [];
    const dets = [...(item.detections || [])]
      .filter((d) => (d.confidence || 0) >= 0.40)
      .sort((a, b) => {
        const rank = (c) => (c === 'pavement_damage' ? 3 : c === 'obstruction' ? 2 : c === 'surface_hazard' ? 2 : 1);
        return (rank(b.category) - rank(a.category)) || (b.confidence - a.confidence);
      });

    const seenLbl = new Set();
    for (const d of dets) {
      if (seenLbl.has(d.label)) continue;
      seenLbl.add(d.label);
      const st = detectionStyle(d);
      const pct = Math.round(d.confidence * 100);
      pills.push({ text: `${d.label} ${pct}%`, dot: st.dot });
      if (pills.length >= 2) break;
    }

    const sp = item.surface_pred || {};
    if (pills.length < 2 && sp.top_label) {
      const surfText = sp.top_class === 'snow' && sp.snow_coverage_pct != null
        ? `Snow ${Math.round(sp.snow_coverage_pct)}%`
        : sp.top_label;
      if (!seenLbl.has(surfText)) {
        const st = styleForItem(sp.top_class === 'glossy_ice_risk' ? 'glossy_ice_risk' : sp.top_class);
        pills.push({ text: surfText, dot: st.dot });
      }
    }

    return pills.slice(0, 2);
  }

  function svgSceneHtml(item, preserveAspect, clsName) {
    const natW = item.width || 1280;
    const natH = item.height || 800;
    const hideOv = state.mode === 'raw' || state.peekRaw;
    return `
      <svg class="${clsName}" viewBox="0 0 ${natW} ${natH}" preserveAspectRatio="${preserveAspect}" role="img" aria-label="${esc(item.title)}">
        <image href="${esc(item.filename)}" width="${natW}" height="${natH}"/>
        <g class="proof-overlay-layer ${hideOv ? 'is-hidden' : ''}">
          ${overlayMarkup(item)}
        </g>
      </svg>`;
  }

  function syncModeUi() {
    const showRaw = state.mode === 'raw' || state.peekRaw;
    document.querySelectorAll('#proofModeSeg [data-proof-mode]').forEach((b) => {
      const m = b.getAttribute('data-proof-mode');
      const on = showRaw ? m === 'raw' : m === 'ai';
      b.classList.toggle('active', on);
      b.setAttribute('aria-pressed', String(on));
    });
    document.querySelectorAll('#viewVision .proof-overlay-layer').forEach((g) => {
      g.classList.toggle('is-hidden', showRaw);
    });
  }

  function bindModeControls() {
    if (state.controlsBound) return;
    state.controlsBound = true;

    document.querySelectorAll('#proofModeSeg [data-proof-mode]').forEach((b) => {
      b.addEventListener('click', () => {
        state.mode = b.getAttribute('data-proof-mode') === 'raw' ? 'raw' : 'ai';
        syncModeUi();
      });
    });

    document.addEventListener('keydown', (e) => {
      const root = $v(ROOT_ID);
      if (!root || root.classList.contains('hidden')) return;
      if (e.code === 'Space' && !e.repeat && !['INPUT', 'SELECT', 'TEXTAREA'].includes(document.activeElement?.tagName || '')) {
        e.preventDefault();
        state.peekRaw = true;
        syncModeUi();
      }
      if (state.lightboxIdx >= 0) {
        if (e.key === 'Escape') { state.lightboxIdx = -1; render(); }
        else if (e.key === 'ArrowRight') { state.lightboxIdx = (state.lightboxIdx + 1) % state.items.length; render(); }
        else if (e.key === 'ArrowLeft') { state.lightboxIdx = (state.lightboxIdx - 1 + state.items.length) % state.items.length; render(); }
      }
    });

    document.addEventListener('keyup', (e) => {
      if (e.code === 'Space' && state.peekRaw) {
        state.peekRaw = false;
        syncModeUi();
      }
    });
  }

  async function loadGallery() {
    if (state.loading || state.initialized) return;
    state.loading = true;
    state.error = '';
    render();
    try {
      const res = await fetch('/samples/proof_gallery.json?v=1');
      if (res.ok) {
        const pack = await res.json();
        state.modelVersion = pack.model_version || '';
        state.items = pack.items || [];
      } else {
        // Fallback to live endpoints if bundle not yet built
        const mRes = await fetch('/api/vision/samples');
        if (!mRes.ok) throw new Error('Could not load proof samples');
        const manifest = await mRes.json();
        const out = [];
        for (const s of (manifest.samples || []).slice(0, 8)) {
          const aRes = await fetch('/api/vision/analyze', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ sample_id: s.id }),
          });
          if (!aRes.ok) continue;
          const a = await aRes.json();
          out.push({
            id: s.id,
            filename: s.filename,
            title: s.title,
            width: a.image.width,
            height: a.image.height,
            license: s.license || '',
            source_url: s.source_url || '',
            lighting: a.lighting,
            surface_pred: a.surface_pred,
            surface_masks: a.surface_masks,
            detections: a.detections,
          });
        }
        state.items = out;
      }
      state.initialized = true;
    } catch (err) {
      state.error = err.message || 'Failed to load AI proof gallery';
    } finally {
      state.loading = false;
      render();
    }
  }

  function render() {
    const root = $v(ROOT_ID);
    if (!root) return;
    bindModeControls();

    if (state.loading && !state.items.length) {
      root.innerHTML = `<div class="proof-loading">Loading AI model proof…</div>`;
      return;
    }
    if (state.error && !state.items.length) {
      root.innerHTML = `<div class="proof-loading">${esc(state.error)}</div>`;
      return;
    }

    const lbItem = state.lightboxIdx >= 0 ? state.items[state.lightboxIdx] : null;
    const lbPills = lbItem ? cardBadges(lbItem) : [];

    root.innerHTML = `
      <div class="proof-grid" role="list" aria-label="Winter road and sidewalk model detections">
        ${state.items.map((it, idx) => {
          const pills = cardBadges(it);
          const tip = `${it.title}${state.modelVersion ? ` · PolarEye v2 (${state.modelVersion})` : ''}${it.license ? ` · ${it.license}` : ''}`;
          return `
            <button type="button" class="proof-card" data-proof-idx="${idx}" data-tip="${esc(tip)}" role="listitem">
              ${svgSceneHtml(it, 'xMidYMid slice', 'proof-svg')}
              <div class="proof-badges">
                ${pills.map((p) => `<span class="proof-pill"><span class="proof-pill-dot" style="background:${p.dot}"></span>${esc(p.text)}</span>`).join('')}
              </div>
            </button>`;
        }).join('')}
      </div>
      ${lbItem ? `
        <div class="proof-lightbox" id="proofLightbox" role="dialog" aria-modal="true" aria-label="${esc(lbItem.title)}">
          <div class="proof-lb-stage">
            ${svgSceneHtml(lbItem, 'xMidYMid meet', 'proof-lb-svg')}
            <button type="button" class="proof-lb-nav proof-lb-prev" id="lbPrev" aria-label="Previous image">&lsaquo;</button>
            <button type="button" class="proof-lb-nav proof-lb-next" id="lbNext" aria-label="Next image">&rsaquo;</button>
            <button type="button" class="proof-lb-close" id="lbClose" aria-label="Close lightbox">&times;</button>
          </div>
          <div class="proof-lb-bar">
            <strong style="color:#F8FAFC">${esc(lbItem.title)}</strong>
            ${lbPills.map((p) => `<span class="proof-pill"><span class="proof-pill-dot" style="background:${p.dot}"></span>${esc(p.text)}</span>`).join('')}
            ${lbItem.source_url ? `<a href="${esc(lbItem.source_url)}" target="_blank" rel="noopener noreferrer">Wikimedia &middot; ${esc(lbItem.license)}</a>` : ''}
          </div>
        </div>` : ''}
    `;

    root.querySelectorAll('[data-proof-idx]').forEach((btn) => {
      btn.addEventListener('click', () => {
        state.lightboxIdx = Number(btn.getAttribute('data-proof-idx'));
        render();
      });
    });

    const lb = $v('proofLightbox');
    if (lb) {
      lb.addEventListener('click', (e) => {
        if (e.target === lb || e.target === lb.querySelector('.proof-lb-stage')) {
          state.lightboxIdx = -1;
          render();
        }
      });
      $v('lbClose')?.addEventListener('click', () => { state.lightboxIdx = -1; render(); });
      $v('lbPrev')?.addEventListener('click', (e) => {
        e.stopPropagation();
        state.lightboxIdx = (state.lightboxIdx - 1 + state.items.length) % state.items.length;
        render();
      });
      $v('lbNext')?.addEventListener('click', (e) => {
        e.stopPropagation();
        state.lightboxIdx = (state.lightboxIdx + 1) % state.items.length;
        render();
      });
    }

    syncModeUi();
  }

  window.PolarEyeVision = {
    activate() {
      if (!state.initialized) loadGallery();
      else render();
    },
    onThemeChange() {},
  };
})();
