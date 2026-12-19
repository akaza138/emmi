/** Drawing pad capture, stroke cluster auto-detection, bounding-box overlay, and 28x28 normalization. */

const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();

let normCanvas = null;

/** Normalize a white-on-black drawing canvas into a centered 28x28 Float32Array(784). */
export function normalizeTo28x28(src) {
  const W = src.width;
  const H = src.height;
  const d = src.getContext('2d', { willReadFrequently: true }).getImageData(0, 0, W, H).data;
  let x0 = W;
  let y0 = H;
  let x1 = -1;
  let y1 = -1;

  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      if (d[(y * W + x) * 4] > 40) {
        if (x < x0) x0 = x;
        if (x > x1) x1 = x;
        if (y < y0) y0 = y;
        if (y > y1) y1 = y;
      }
    }
  }
  if (x1 < 0) return null;

  const w = x1 - x0 + 1;
  const h = y1 - y0 + 1;
  const scale = 20 / Math.max(w, h);
  const dw = w * scale;
  const dh = h * scale;

  const c = normCanvas || (normCanvas = document.createElement('canvas'));
  c.width = c.height = 28;
  const g = c.getContext('2d', { willReadFrequently: true });
  g.fillStyle = '#000';
  g.fillRect(0, 0, 28, 28);
  g.imageSmoothingEnabled = true;
  g.imageSmoothingQuality = 'high';
  g.drawImage(src, x0, y0, w, h, (28 - dw) / 2, (28 - dh) / 2, dw, dh);

  const p = g.getImageData(0, 0, 28, 28).data;
  const out = new Float32Array(784);
  for (let i = 0; i < 784; i++) {
    out[i] = p[i * 4] / 255;
  }
  return out;
}

/** Draw a 784-element grayscale vector onto a 28x28 <canvas>. */
export function renderPixelsToCanvas(canvas, pixels) {
  const g = canvas.getContext('2d');
  const im = g.createImageData(28, 28);
  for (let i = 0; i < 784; i++) {
    const v = pixels ? Math.round(Math.max(0, Math.min(1, pixels[i])) * 255) : 0;
    im.data[i * 4] = v;
    im.data[i * 4 + 1] = v;
    im.data[i * 4 + 2] = v;
    im.data[i * 4 + 3] = 255;
  }
  g.putImageData(im, 0, 0);
}

export function createDrawingPad({ pad, hint, brush, undoBtn, clearBtn, seenCanvas, onLive, onStrokeEnd }) {
  const pg = pad.getContext('2d');
  const off = document.createElement('canvas');
  const rawCanvas = document.createElement('canvas');
  pad.width = pad.height = 560;
  off.width = off.height = 280;
  rawCanvas.width = rawCanvas.height = 560;

  let strokes = [];
  let currentStroke = null;
  let highlights = [];
  let activeHighlightIdx = -1;

  function drawStrokes(g, col, scale) {
    g.setTransform(scale, 0, 0, scale, 0, 0);
    g.lineCap = 'round';
    g.lineJoin = 'round';
    g.strokeStyle = col;
    for (const s of strokes) {
      g.lineWidth = s.w;
      g.beginPath();
      s.p.forEach((q, idx) => (idx ? g.lineTo(q[0], q[1]) : g.moveTo(q[0], q[1])));
      g.stroke();
    }
  }

  function drawHighlights() {
    if (!highlights.length) return;
    pg.save();
    pg.setTransform(1, 0, 0, 1, 0, 0);
    const activeCol = css('--cop') || '#C95A1C';
    const softCol = 'rgba(168, 102, 31, 0.35)';

    highlights.forEach((item, idx) => {
      const [bx, by, bw, bh] = item.bbox;
      const isAct = idx === activeHighlightIdx;
      pg.strokeStyle = isAct ? activeCol : softCol;
      pg.lineWidth = isAct ? 3 : 1.5;
      pg.setLineDash(isAct ? [] : [5, 4]);
      pg.strokeRect(bx - 3, by - 3, bw + 6, bh + 6);

      if (isAct) {
        pg.setLineDash([]);
        const tag = `#${item.index} ${item.label}`;
        pg.font = '600 14px "JetBrains Mono", monospace';
        const tw = pg.measureText(tag).width + 12;
        const ty = by > 28 ? by - 24 : by + bh + 4;
        const tx = Math.max(4, Math.min(556 - tw, bx));
        pg.fillStyle = activeCol;
        pg.fillRect(tx, ty, tw, 20);
        pg.fillStyle = css('--onpri') || '#FFF8EC';
        pg.fillText(tag, tx + 6, ty + 15);
      }
    });
    pg.restore();
  }

  function paintPad() {
    pg.setTransform(1, 0, 0, 1, 0, 0);
    pg.clearRect(0, 0, 560, 560);
    drawStrokes(pg, css('--ink') || '#5A3A22', 2);
    drawHighlights();
    hint.hidden = strokes.length > 0;
  }

  function setHighlights(items, activeIdx = -1) {
    highlights = Array.isArray(items) ? items : [];
    activeHighlightIdx = activeIdx;
    paintPad();
  }

  function getInput() {
    const o = off.getContext('2d', { willReadFrequently: true });
    o.setTransform(1, 0, 0, 1, 0, 0);
    o.fillStyle = '#000';
    o.fillRect(0, 0, 280, 280);
    drawStrokes(o, '#fff', 1);
    const vec = normalizeTo28x28(off);
    renderPixelsToCanvas(seenCanvas, vec);
    return vec;
  }

  function getRawDataUrl() {
    if (!strokes.length) return null;
    const g = rawCanvas.getContext('2d');
    g.setTransform(1, 0, 0, 1, 0, 0);
    g.fillStyle = '#000';
    g.fillRect(0, 0, 560, 560);
    drawStrokes(g, '#fff', 2);
    return rawCanvas.toDataURL('image/png');
  }

  function setPreviewPixels(pixels) {
    renderPixelsToCanvas(seenCanvas, pixels);
  }

  function _strokeBoxes() {
    return strokes.map((s) => {
      const r = Math.max(4, s.w * 0.5);
      let x0 = Infinity;
      let y0 = Infinity;
      let x1 = -Infinity;
      let y1 = -Infinity;
      for (const [x, y] of s.p) {
        if (x - r < x0) x0 = x - r;
        if (x + r > x1) x1 = x + r;
        if (y - r < y0) y0 = y - r;
        if (y + r > y1) y1 = y + r;
      }
      return { x0, y0, x1, y1 };
    });
  }

  /**
   * Estimate if the pad may contain multiple characters (either separate strokes,
   * characters nested inside a radical roof like '√2ab', or wide cursive strokes like 'ab').
   */
  function needsMultiSegmentation() {
    if (!strokes.length) return false;
    const rawBoxes = _strokeBoxes();
    for (const b of rawBoxes) {
      const w = b.x1 - b.x0;
      const h = b.y1 - b.y0;
      if (h >= 24 && w / h >= 1.12) return true;
    }
    if (strokes.length === 1) return false;

    let boxes = rawBoxes;
    const shouldMerge = (a, b) => {
      const aw = Math.max(1, a.x1 - a.x0);
      const ah = Math.max(1, a.y1 - a.y0);
      const bw = Math.max(1, b.x1 - b.x0);
      const bh = Math.max(1, b.y1 - b.y0);

      // Flat horizontal bars ('=') or tiny dot/bar parts ('÷', 'i', 'π')
      const aFlat = ah / aw < 0.42;
      const bFlat = bh / bw < 0.42;
      const smallPart = Math.min(ah, bh) < 0.34 * Math.max(ah, bh);
      const xOv = Math.min(a.x1, b.x1) - Math.max(a.x0, b.x0);
      const yGap = Math.max(0, Math.max(a.y0, b.y0) - Math.min(a.y1, b.y1));

      if (xOv / Math.min(aw, bw) >= 0.45 && yGap <= Math.max(30, Math.max(ah, bh) * 1.35)) {
        if ((aFlat && bFlat) || smallPart) return true;
      }

      // Non-flat full characters nested under an overhang ('√' over '2') stay separate
      if (a.x0 <= b.x0 && b.x0 > a.x0 + 0.14 * aw && b.y0 > a.y0 + 0.10 * ah && !smallPart) {
        return false;
      }
      if (b.x0 <= a.x0 && a.x0 > b.x0 + 0.14 * bw && a.y0 > b.y0 + 0.10 * bh && !smallPart) {
        return false;
      }

      // 2D touching strokes with roughly aligned centers (e.g. 'A', '4', '+')
      return a.x0 <= b.x1 + 8 && b.x0 <= a.x1 + 8 && a.y0 <= b.y1 + 8 && b.y0 <= a.y1 + 8;
    };

    let merged = true;
    while (merged) {
      merged = false;
      const next = [];
      const used = new Array(boxes.length).fill(false);
      for (let i = 0; i < boxes.length; i++) {
        if (used[i]) continue;
        let cur = { ...boxes[i] };
        used[i] = true;
        let expanded = true;
        while (expanded) {
          expanded = false;
          for (let j = 0; j < boxes.length; j++) {
            if (!used[j] && shouldMerge(cur, boxes[j])) {
              cur = {
                x0: Math.min(cur.x0, boxes[j].x0),
                y0: Math.min(cur.y0, boxes[j].y0),
                x1: Math.max(cur.x1, boxes[j].x1),
                y1: Math.max(cur.y1, boxes[j].y1),
              };
              used[j] = true;
              expanded = true;
              merged = true;
            }
          }
        }
        next.push(cur);
      }
      boxes = next;
    }
    return boxes.length >= 2;
  }

  function pos(e) {
    const r = pad.getBoundingClientRect();
    return [((e.clientX - r.left) * 280) / r.width, ((e.clientY - r.top) * 280) / r.height];
  }

  pad.onpointerdown = (e) => {
    pad.setPointerCapture(e.pointerId);
    highlights = [];
    activeHighlightIdx = -1;
    const q = pos(e);
    currentStroke = { w: +brush.value, p: [q, q.slice()] };
    strokes.push(currentStroke);
    paintPad();
    onLive();
  };

  pad.onpointermove = (e) => {
    if (!currentStroke) return;
    currentStroke.p.push(pos(e));
    paintPad();
    onLive();
  };

  const finishStroke = () => {
    if (!currentStroke) return;
    currentStroke = null;
    onStrokeEnd(true);
  };

  pad.onpointerup = finishStroke;
  pad.onpointercancel = finishStroke;

  undoBtn.onclick = () => {
    strokes.pop();
    highlights = [];
    activeHighlightIdx = -1;
    paintPad();
    onStrokeEnd(false);
  };

  clearBtn.onclick = () => {
    strokes = [];
    highlights = [];
    activeHighlightIdx = -1;
    paintPad();
    onStrokeEnd(false);
  };

  paintPad();
  return {
    paintPad,
    setHighlights,
    getInput,
    getRawDataUrl,
    getStrokes: () => strokes.map((s) => ({ w: s.w, p: s.p.map((q) => [q[0], q[1]]) })),
    setPreviewPixels,
    needsMultiSegmentation,
    hasStrokes: () => strokes.length > 0,
  };
}
