/** Main application bootstrap for Emmi with automatic single/multi-glyph scanning. */

import { api } from './api.js?v=3';
import { createNetworkController } from './network.js?v=3';
import { createDrawingPad } from './pad.js?v=3';
import { initUpload } from './upload.js?v=3';
import { createViewController } from './views.js?v=3';

const $ = (s) => document.querySelector(s);
const esc = (s) =>
  String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

const state = {
  detectedKind: 'glyph', // 'glyph' | 'formula' | 'upload'
  source: 'pad', // 'pad' | 'upload': where the symbols being scanned came from
  lastFormula: null,
  activeSymbolIdx: 0,
  scanning: false,
};

let formulaTimer = null;
let scanTimer = null;

const netCtrl = createNetworkController({
  svg: $('#net'),
  cap: $('#cap'),
  bigd: $('#bigd'),
  pct: $('#pct'),
  conf: $('#conf'),
  bar: $('#bar'),
  top3: $('#top3'),
  plain: $('#plain'),
  warn: $('#warn'),
  wp: $('#wp'),
  tw: $('#tw'),
  ta: $('#ta'),
  ts: $('#ts'),
  modelStatus: $('#modelStatus'),
  saveBox: $('#saveBox'),
  labelsList: $('#glyphLabelsList'),
});

function stopScanPlayback(label = 'Replay') {
  clearInterval(scanTimer);
  scanTimer = null;
  state.scanning = false;
  const playBtn = $('#stepPlay');
  if (playBtn) playBtn.textContent = label;
}

function focusSymbol(idx) {
  const symbols = state.lastFormula?.symbols || [];
  if (!symbols.length) return;
  const clamped = Math.max(0, Math.min(symbols.length - 1, idx));
  state.activeSymbolIdx = clamped;
  const sym = symbols[clamped];

  // Highlight active pill
  const pills = $('#formulaSymbols').querySelectorAll('button');
  pills.forEach((btn, i) => btn.classList.toggle('on', i === clamped));

  // Highlight active bounding box on pad (upload boxes belong to the uploaded image, not the pad)
  if (state.source === 'pad') padCtrl.setHighlights(symbols, clamped);

  // Update counter & 'What the model sees' + SVG forward pass
  $('#stepCounter').textContent = `${clamped + 1} / ${symbols.length} · '${sym.label}'`;
  if (sym.preview_28x28) {
    const vec = Float32Array.from(sym.preview_28x28);
    padCtrl.setPreviewPixels(vec);
    netCtrl.infer(vec, 'auto');
    netCtrl.paint(4);
    if (state.source === 'upload') $('#saveBox').hidden = true; // uploads are saved by the server
  }
}

function startScanPlayback() {
  stopScanPlayback('Pause');
  const symbols = state.lastFormula?.symbols || [];
  if (symbols.length < (state.source === 'upload' ? 1 : 2)) return;

  state.scanning = true;
  let idx = 0;
  focusSymbol(idx);

  if (matchMedia('(prefers-reduced-motion: reduce)').matches) {
    stopScanPlayback('Replay');
    return;
  }

  scanTimer = setInterval(() => {
    idx += 1;
    if (idx >= symbols.length) {
      stopScanPlayback('Replay');
      return;
    }
    focusSymbol(idx);
  }, 750);
}

function resetReadoutForPad() {
  state.source = 'pad';
  $('#recognizedLbl').textContent = 'Recognized';
  $('#formulaLatexLbl').hidden = false;
  $('#formulaLatex').hidden = false;
  $('#formulaExprLbl').textContent = 'Auto-detected expression';
  $('#formulaStepLbl').textContent = 'One letter at a time';
}

function showSingleGlyphMode(animate = true) {
  stopScanPlayback('Replay');
  resetReadoutForPad();
  state.detectedKind = 'glyph';
  state.lastFormula = null;
  padCtrl.setHighlights([], -1);
  $('#glyphReadout').hidden = false;
  $('#formulaReadout').hidden = true;
  $('#passStatus').textContent = 'live forward pass';
  $('#seenCaption').textContent = '784 pixels, auto-identifying as you draw.';

  const vec = padCtrl.getInput();
  netCtrl.infer(vec, 'auto');
  if (animate) netCtrl.play();
  else netCtrl.paint(4);
}

async function runAutoFormulaRecognition() {
  const dataUrl = padCtrl.getRawDataUrl();
  if (!dataUrl) {
    showSingleGlyphMode(false);
    return;
  }

  try {
    const res = await api.predictFormula(dataUrl, 'auto', padCtrl.getStrokes());
    const symbols = res.symbols || [];
    if (symbols.length <= 1) {
      showSingleGlyphMode(true);
      return;
    }

    resetReadoutForPad();
    state.detectedKind = 'formula';
    state.lastFormula = res;
    $('#glyphReadout').hidden = true;
    $('#formulaReadout').hidden = false;
    $('#passStatus').textContent = 'reading 1 letter at a time';
    $('#seenCaption').textContent = 'Current scanned letter (click pills or Next/Prev).';

    $('#formulaExpr').textContent = res.expression || '–';
    $('#formulaLatex').textContent = res.latex || '–';
    $('#formulaConf').textContent = `${((res.confidence || 0) * 100).toFixed(1)}%`;
    $('#formulaNote').textContent = res.note || '';
    $('#saveBox').hidden = !res.expression;

    const symsEl = $('#formulaSymbols');
    symsEl.innerHTML = '';
    symbols.forEach((sym, i) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = `seg-pill mono${i === 0 ? ' on' : ''}`;
      btn.innerHTML = `#${sym.index} <b>${esc(sym.label)}</b> ${(sym.confidence * 100).toFixed(0)}%`;
      btn.onclick = () => {
        stopScanPlayback('Replay');
        focusSymbol(i);
      };
      symsEl.append(btn);
    });

    startScanPlayback();
  } catch (err) {
    $('#formulaNote').textContent = err.message || 'Could not decode expression.';
  }
}

$('#stepPrev').onclick = () => {
  stopScanPlayback('Replay');
  focusSymbol(state.activeSymbolIdx - 1);
};
$('#stepNext').onclick = () => {
  stopScanPlayback('Replay');
  focusSymbol(state.activeSymbolIdx + 1);
};
$('#stepPlay').onclick = () => {
  if (state.scanning) {
    stopScanPlayback('Resume');
  } else {
    startScanPlayback();
  }
};

const padCtrl = createDrawingPad({
  pad: $('#pad'),
  hint: $('#hint'),
  brush: $('#brush'),
  undoBtn: $('#undo'),
  clearBtn: $('#clear'),
  seenCanvas: $('#seen'),
  onLive: () => {
    stopScanPlayback('Replay');
    if (!padCtrl.needsMultiSegmentation() && !netCtrl.isSlow()) {
      showSingleGlyphMode(false);
    }
  },
  onStrokeEnd: () => {
    $('#saveStatus').textContent = '';
    clearTimeout(formulaTimer);
    stopScanPlayback('Replay');
    if (!padCtrl.needsMultiSegmentation()) {
      showSingleGlyphMode(true);
    } else {
      formulaTimer = setTimeout(() => runAutoFormulaRecognition(), 320);
    }
  },
});

const views = createViewController({ padCtrl, netCtrl });

/** Show an analyzed upload in the Recognized panel and scan its characters through the network. */
function showUploadResult(data) {
  stopScanPlayback('Replay');
  clearTimeout(formulaTimer);
  const text = (data.extracted_text || '').trim();
  let expr = text;
  let latex = '';
  if (data.mode === 'math') {
    const lx = text.match(/^LaTeX:\s*(.*)$/m);
    const ex = text.match(/^Expression:\s*(.*)$/m);
    latex = lx ? lx[1].trim() : '';
    expr = ex ? ex[1].trim() : latex || text;
  }
  const symbols = (data.segments || []).filter((sg) => Array.isArray(sg.preview_28x28) && sg.preview_28x28.length === 784);

  state.source = 'upload';
  state.detectedKind = 'upload';
  state.lastFormula = { expression: expr, latex, symbols, confidence: 0 };
  padCtrl.setHighlights([], -1);

  const kind = { notes: 'notes', math: 'math formula', diagram: 'diagram', glyph: 'single glyph' }[data.mode] || data.mode;
  $('#recognizedLbl').textContent = `Recognized · ${kind}`;
  $('#glyphReadout').hidden = true;
  $('#formulaReadout').hidden = false;
  $('#saveBox').hidden = true; // uploads are already saved to history by the server
  $('#formulaExprLbl').textContent = data.mode === 'notes' ? 'Text read from your upload' : 'Read from your upload';
  $('#formulaExpr').textContent = expr || '(nothing legible found)';
  $('#formulaLatexLbl').hidden = !latex;
  $('#formulaLatex').hidden = !latex;
  $('#formulaLatex').textContent = latex || '–';
  const avg = symbols.length ? symbols.reduce((a, sg) => a + (sg.confidence || 0), 0) / symbols.length : 0;
  $('#formulaConf').textContent = symbols.length ? `${(avg * 100).toFixed(1)}%` : '–';
  $('#formulaStepLbl').textContent = 'What the network sees, one character at a time';
  $('#formulaNote').textContent = data.summary || '';
  $('#passStatus').textContent = 'scanning your upload';
  $('#seenCaption').textContent = 'Current character from your upload (click pills or Next/Prev).';

  const symsEl = $('#formulaSymbols');
  symsEl.innerHTML = '';
  symbols.forEach((sym, i) => {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = `seg-pill mono${i === 0 ? ' on' : ''}`;
    btn.innerHTML = `#${i + 1} <b>${esc(sym.label)}</b> ${((sym.confidence || 0) * 100).toFixed(0)}%`;
    btn.onclick = () => {
      stopScanPlayback('Replay');
      focusSymbol(i);
    };
    symsEl.append(btn);
  });
  $('#stepCounter').textContent = symbols.length ? `1 / ${symbols.length}` : '0 / 0';
  if (symbols.length) startScanPlayback();
}

initUpload(
  {
    mainTabs: $('#mainTabs'),
    pDraw: $('#pDraw'),
    pUp: $('#pUp'),
    dropZone: $('#dropZone'),
    dropImg: $('#dropImg'),
    dropPrompt: $('#dropPrompt'),
    fileInput: $('#file'),
    upAnalyze: $('#upAnalyze'),
    upClear: $('#upClear'),
    eUpload: $('#eUpload'),
    upResult: $('#upResult'),
    upModelBadge: $('#upModelBadge'),
    upModeTag: $('#upModeTag'),
    upSummary: $('#upSummary'),
    upExtracted: $('#upExtracted'),
    upSegments: $('#upSegments'),
  },
  { onAnalyzed: showUploadResult }
);

$('#saveSampleBtn').onclick = async () => {
  const btn = $('#saveSampleBtn');
  const statusEl = $('#saveStatus');
  const trueVal = $('#trueLabelInput').value.trim();
  btn.disabled = true;
  statusEl.textContent = 'Saving…';

  try {
    if (state.detectedKind === 'formula' && state.lastFormula && state.lastFormula.expression) {
      const vec = padCtrl.getInput() || new Float32Array(784);
      await api.saveSample({
        predicted_label: state.lastFormula.expression.slice(0, 64),
        confidence: state.lastFormula.confidence || 0,
        top3: [[state.lastFormula.expression.slice(0, 64), state.lastFormula.confidence || 0]],
        pixels: Array.from(vec),
        true_label: trueVal || null,
        source: 'formula',
        note: state.lastFormula.latex || null,
      });
    } else {
      const cur = netCtrl.getCurrent();
      if (!cur) return;
      const top3Pairs = cur.ranked
        .slice(0, 3)
        .map(([idx, prob]) => [netCtrl.getLabel(idx), prob]);

      await api.saveSample({
        predicted_label: cur.topLabel,
        confidence: cur.p[cur.topIdx],
        top3: top3Pairs,
        pixels: Array.from(cur.x),
        true_label: trueVal || null,
        source: 'draw',
      });
    }
    $('#trueLabelInput').value = '';
    statusEl.textContent = 'Saved';
  } catch (err) {
    statusEl.textContent = err.message || 'Save failed';
  } finally {
    btn.disabled = false;
  }
};

async function init() {
  await netCtrl.loadWeights();
  const vec = padCtrl.getInput();
  netCtrl.infer(vec, 'auto');
  window.addEventListener('hashchange', views.route);
  views.route();
}

init();
