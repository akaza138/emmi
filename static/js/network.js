/** Live multi-class neural network forward pass and dynamic SVG visualization. */

const NS = 'http://www.w3.org/2000/svg';
const B = 14;
const G = 8;
const OUT_SLOTS = 10;

const CAP = [
  '<b>Step 1 of 4:</b> your drawing becomes 784 pixel values between 0 and 1.',
  '<b>Step 2 of 4:</b> every pixel sends a weighted signal toward each hidden neuron.',
  '<b>Step 3 of 4:</b> ReLU hidden neurons activate on matching strokes and curves.',
  '<b>Step 4 of 4:</b> output scores normalize via Softmax; top 10 candidates are shown above.',
];

const esc = (s) =>
  String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

function svgEl(tag, attrs, parent) {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (parent) parent.append(e);
  return e;
}

export function createNetworkController(els) {
  const {
    svg,
    cap,
    bigd,
    pct,
    conf,
    bar,
    top3,
    plain,
    warn,
    wp,
    tw,
    ta,
    ts,
    modelStatus,
    saveBox,
    labelsList,
  } = els;

  let weights = null;
  let cur = null;
  let currentScope = 'auto';
  let slow = false;
  let timers = [];

  // Build SVG topology (14 input groups -> 8 hidden groups -> 10 dynamic output nodes)
  const X = [60, 290, 490];
  const Y = [
    (i) => 50 + (i * 440) / (B - 1),
    (g) => 50 + (g * 440) / (G - 1),
    (k) => 50 + (k * 440) / (OUT_SLOTS - 1),
  ];
  const eg = svgEl('g', { fill: 'none', 'stroke-linecap': 'round' }, svg);
  const E1 = [];
  const E2 = [];
  const NI = [];
  const NH = [];
  const NO = [];

  for (let b = 0; b < B; b++) {
    for (let g = 0; g < G; g++) {
      E1.push([svgEl('line', { x1: X[0], y1: Y[0](b), x2: X[1], y2: Y[1](g), stroke: 'var(--cara)' }, eg), b, g]);
    }
  }
  for (let g = 0; g < G; g++) {
    for (let k = 0; k < OUT_SLOTS; k++) {
      E2.push([svgEl('line', { x1: X[1], y1: Y[1](g), x2: X[2], y2: Y[2](k), stroke: 'var(--cara)' }, eg), g, k]);
    }
  }

  const hdrInput = svgEl('text', { x: X[0], y: 22, class: 'nt', 'text-anchor': 'middle' }, svg);
  hdrInput.textContent = 'INPUT · 784';
  const hdrHidden = svgEl('text', { x: X[1], y: 22, class: 'nt', 'text-anchor': 'middle' }, svg);
  hdrHidden.textContent = 'HIDDEN · 192';
  const hdrOutput = svgEl('text', { x: X[2], y: 22, class: 'nt', 'text-anchor': 'middle' }, svg);
  hdrOutput.textContent = 'OUTPUT · 60';

  for (let b = 0; b < B; b++) NI.push(svgEl('circle', { cx: X[0], cy: Y[0](b), r: 4 }, svg));
  for (let g = 0; g < G; g++) NH.push(svgEl('circle', { cx: X[1], cy: Y[1](g), r: 4 }, svg));
  for (let k = 0; k < OUT_SLOTS; k++) {
    const c = svgEl('circle', { cx: X[2], cy: Y[2](k), r: 10 }, svg);
    const t = svgEl('text', { x: X[2], y: Y[2](k) + 4, class: 'ot', 'text-anchor': 'middle' }, svg);
    const p = svgEl('text', { x: X[2] + 24, y: Y[2](k) + 4, class: 'pt' }, svg);
    t.textContent = String(k);
    NO.push([c, t, p]);
  }

  function populateDatalist(labels) {
    if (!labelsList) return;
    labelsList.innerHTML = labels.map((l) => `<option value="${esc(l)}"></option>`).join('');
  }

  async function loadWeights() {
    for (const url of ['/static/model/glyph_weights.json', '/static/model/digit_weights.json']) {
      try {
        const res = await fetch(url);
        if (!res.ok) continue;
        const json = await res.json();
        const hidden = json.b1.length;
        const numOut = json.b2.length;
        const w1 = new Float32Array(hidden * 784);
        for (let u = 0; u < hidden; u++) w1.set(json.w1[u], u * 784);
        const b1 = Float32Array.from(json.b1);
        const w2 = new Float32Array(numOut * hidden);
        for (let k = 0; k < numOut; k++) w2.set(json.w2[k], k * hidden);
        const b2 = Float32Array.from(json.b2);

        const labels = json.labels || Array.from({ length: numOut }, (_, i) => String(i));
        const categories = json.categories || Array(numOut).fill('digit');
        const descriptions = json.descriptions || {};

        weights = { hidden, numOut, w1, b1, w2, b2, labels, categories, descriptions, meta: json.meta || {} };
        hdrHidden.textContent = `HIDDEN · ${hidden}`;
        hdrOutput.textContent = `OUTPUT · ${numOut}`;
        populateDatalist(labels);
        if (modelStatus) {
          modelStatus.textContent = weights.meta.name || `784→${hidden}→${numOut} ready`;
        }
        return;
      } catch (err) {
        console.warn('Could not load weights from', url, err);
      }
    }
    if (modelStatus) modelStatus.textContent = 'Weights unavailable';
  }

  function defaultIdleIndices() {
    if (!weights) return Array.from({ length: 10 }, (_, i) => i);
    const { labels, categories } = weights;
    if (labels.length <= OUT_SLOTS) return labels.map((_, i) => i);
    if (currentScope === 'digit' || currentScope === 'alphabet' || currentScope === 'symbol') {
      const matching = [];
      for (let i = 0; i < labels.length && matching.length < OUT_SLOTS; i++) {
        if (categories[i] === currentScope) matching.push(i);
      }
      if (matching.length) return matching;
    }
    const sampleChars = ['0', '1', 'A', 'B', '+', '-', '×', '=', 'π', '∑'];
    const picked = sampleChars.map((ch) => labels.indexOf(ch)).filter((idx) => idx >= 0);
    while (picked.length < OUT_SLOTS) {
      const next = picked.length;
      if (!picked.includes(next)) picked.push(next);
      else break;
    }
    return picked.slice(0, OUT_SLOTS);
  }

  function forward(x, scope = currentScope) {
    if (!weights) return null;
    currentScope = scope;
    const { hidden, numOut, w1, b1, w2, b2, labels, categories } = weights;
    const groupSize = Math.max(1, Math.ceil(hidden / G));
    const h = new Float32Array(hidden);
    const c1 = new Float32Array(B * G);
    const z = new Float32Array(numOut);

    for (let u = 0; u < hidden; u++) {
      let s = b1[u];
      const o = u * 784;
      for (let p = 0; p < 784; p++) {
        const v = x[p];
        if (v > 0.02) s += w1[o + p] * v;
      }
      const act = Math.max(0, s);
      h[u] = act;
      if (act > 0) {
        const g = Math.min(G - 1, Math.floor(u / groupSize));
        for (let p = 0; p < 784; p++) {
          const v = x[p];
          if (v > 0.02) {
            const contrib = w1[o + p] * v;
            if (contrib > 0) c1[(p / 56 | 0) * G + g] += contrib;
          }
        }
      }
    }

    for (let k = 0; k < numOut; k++) {
      if (scope === 'digit' || scope === 'alphabet' || scope === 'symbol') {
        if (categories[k] !== scope) {
          z[k] = -1e9;
          continue;
        }
      }
      let s = b2[k];
      const ko = k * hidden;
      for (let u = 0; u < hidden; u++) {
        const hu = h[u];
        if (hu > 0) s += hu * w2[ko + u];
      }
      z[k] = s;
    }

    const m = Math.max(...z);
    let sum = 0;
    const p = Array.from(z, (v) => {
      const e = v < -1e8 ? 0 : Math.exp(v - m);
      sum += e;
      return e;
    });
    const denom = sum || 1;
    for (let k = 0; k < numOut; k++) p[k] /= denom;

    // Pick top 10 classes to display on the SVG output nodes (or all if <= 10)
    const ranked = p
      .map((prob, idx) => [idx, prob])
      .sort((a, b) => b[1] - a[1]);

    const displayIndices =
      numOut <= OUT_SLOTS ? Array.from({ length: numOut }, (_, i) => i) : ranked.slice(0, OUT_SLOTS).map((r) => r[0]);

    const c2 = new Float32Array(G * OUT_SLOTS);
    displayIndices.forEach((clsIdx, slot) => {
      const ko = clsIdx * hidden;
      for (let u = 0; u < hidden; u++) {
        const hu = h[u];
        if (hu > 0) {
          const t = hu * w2[ko + u];
          if (t > 0) {
            const g = Math.min(G - 1, Math.floor(u / groupSize));
            c2[g * OUT_SLOTS + slot] += t;
          }
        }
      }
    });

    const topIdx = ranked[0][0];
    return {
      x,
      h,
      c1,
      c2,
      p,
      topIdx,
      topLabel: labels[topIdx],
      topCategory: categories[topIdx] || 'glyph',
      displayIndices,
      ranked,
    };
  }

  function updatePanel(c) {
    const empty = !c;
    const p = empty ? 0 : c.p[c.topIdx];
    const pc = Math.round(p * 100);
    bigd.textContent = empty ? '–' : c.topLabel;
    pct.textContent = `${(p * 100).toFixed(1)}%`;
    bar.style.width = `${p * 100}%`;
    conf.textContent = empty
      ? 'Waiting for a drawing'
      : `${c.topCategory} · ${p >= 0.85 ? 'Confident' : p >= 0.6 ? 'Fairly sure' : 'Unsure'}`;

    const topThree = empty ? [] : c.ranked.slice(0, 3);
    top3.innerHTML = topThree
      .map(([idx, prob]) => {
        const lbl = weights.labels[idx];
        return `<span>${esc(lbl)}</span><span>${(prob * 100).toFixed(1)}%</span><div class="bar"><i style="width:${prob * 100}%;background:var(--cara)"></i></div>`;
      })
      .join('');

    if (empty) {
      plain.innerHTML = 'Draw a digit, letter, or symbol on the left. Emmi reads it live.';
    } else {
      const desc =
        weights.descriptions[c.topLabel] || `a handwritten ${c.topCategory} (${c.topLabel})`;
      plain.innerHTML = `<b>In plain words:</b> ${esc(desc)}. Emmi is ${pc}% sure this is <b>${esc(c.topLabel)}</b>.`;
    }

    warn.hidden = empty || p >= 0.6;
    wp.textContent = String(pc);
    if (saveBox) saveBox.hidden = empty;
  }

  function paint(stage) {
    const c = cur;
    const showW = tw.classList.contains('on');
    const showA = ta.classList.contains('on');
    const base = showW ? 0.18 : 0.05;
    const confidence = c ? c.p[c.topIdx] : 0;
    const displayIndices = c ? c.displayIndices : defaultIdleIndices();
    const winSlot = c ? displayIndices.indexOf(c.topIdx) : -1;

    const hidden = weights ? weights.hidden : 192;
    const groupSize = Math.max(1, Math.ceil(hidden / G));
    const mx = (arr) => Math.max(1e-6, ...arr);
    const m1 = c ? mx(c.c1) : 1;
    const m2 = c ? mx(c.c2) : 1;
    const hn = c
      ? Array.from({ length: G }, (_, g) =>
          mx(c.h.slice(g * groupSize, Math.min(hidden, (g + 1) * groupSize)))
        )
      : [];
    const mh = c ? mx(hn) : 1;
    const ia = c
      ? Array.from({ length: B }, (_, b) => {
          let s = 0;
          for (let k = b * 56; k < b * 56 + 56; k++) s += c.x[k];
          return s / 56;
        })
      : [];
    const mi = c ? mx(ia) : 1;

    E1.forEach(([l, b, g]) => {
      const s = c && showA && stage >= 2 ? Math.pow(Math.max(0, c.c1[b * G + g]) / m1, 0.7) : 0;
      l.style.opacity = String(Math.min(1, base + 0.85 * s));
      l.style.strokeWidth = String(0.6 + 2.2 * s);
    });
    E2.forEach(([l, g, slot]) => {
      const s = c && showA && stage >= 4 ? Math.pow(Math.max(0, c.c2[g * OUT_SLOTS + slot]) / m2, 0.7) : 0;
      l.style.opacity = String(Math.min(1, base + 0.9 * s));
      l.style.strokeWidth = String(0.6 + 2.4 * s);
      l.style.stroke = slot === winSlot && s > 0 ? 'var(--cop)' : 'var(--cara)';
    });

    const dot = (n, s) => {
      n.setAttribute('r', String(3.5 + 5 * s));
      n.style.fill = s > 0.08 ? 'var(--cara)' : 'var(--idle)';
      n.style.opacity = String(0.4 + 0.6 * Math.min(1, s * 1.5));
    };

    NI.forEach((n, b) => dot(n, c && stage >= 1 ? ia[b] / mi : 0));
    NH.forEach((n, g) => dot(n, c && stage >= 3 ? hn[g] / mh : 0));
    NO.forEach(([n, t, pEl], slot) => {
      const clsIdx = displayIndices[slot];
      const lbl = weights && clsIdx !== undefined ? weights.labels[clsIdx] : String(slot);
      const prob = c && clsIdx !== undefined ? c.p[clsIdx] : 0;
      const win = c && stage >= 4 && slot === winSlot;

      t.textContent = lbl;
      n.setAttribute('r', String(win ? 15 : 10));
      n.style.fill = win ? 'var(--win)' : 'var(--panel)';
      n.style.stroke = win ? (confidence < 0.6 ? 'var(--gold)' : 'var(--cop)') : 'var(--line)';
      n.style.strokeWidth = String(win ? 2.5 : 1);
      n.style.filter = win ? 'drop-shadow(0 0 8px var(--cop))' : 'none';
      pEl.textContent = c && stage >= 4 ? `${(prob * 100).toFixed(1)}%` : '0.0%';
      pEl.style.fill = win ? 'var(--cop)' : '';
    });

    cap.innerHTML = c
      ? CAP[Math.min(stage, 4) - 1]
      : weights
        ? `Draw a digit, letter, or symbol to start the forward pass (${weights.numOut} classes loaded).`
        : 'Loading trained neural network weights…';

    if (stage >= 4 || !c) updatePanel(c);
  }

  function play() {
    timers.forEach(clearTimeout);
    timers = [];
    if (!slow || !cur) {
      paint(4);
      return;
    }
    [1, 2, 3, 4].forEach((stage, i) => {
      timers.push(setTimeout(() => paint(stage), i * 700));
    });
  }

  function infer(pixels, scope = currentScope) {
    currentScope = scope;
    cur = pixels ? forward(pixels, scope) : null;
    return cur;
  }

  function setScope(scope) {
    currentScope = scope;
  }

  tw.onclick = () => {
    tw.classList.toggle('on');
    paint(4);
  };
  ta.onclick = () => {
    ta.classList.toggle('on');
    paint(4);
  };
  ts.onclick = () => {
    slow = !slow;
    ts.classList.toggle('on', slow);
    play();
  };

  paint(4);

  return {
    loadWeights,
    infer,
    setScope,
    paint,
    play,
    isSlow: () => slow,
    getCurrent: () => cur,
    getLabel: (idx) => (weights && weights.labels[idx] !== undefined ? weights.labels[idx] : String(idx)),
  };
}
