/** Views, routing, history gallery, and model info. */

import { api } from './api.js?v=3';
import { renderPixelsToCanvas } from './pad.js?v=3';

const esc = (s) =>
  String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

export function createViewController({ padCtrl, netCtrl }) {
  const $ = (s) => document.querySelector(s);
  const $$ = (s) => [...document.querySelectorAll(s)];

  let historySource = 'all';
  let historyLabel = '';

  async function loadHistory() {
    $('#eHistory').textContent = '';

    try {
      const data = await api.getHistory(historySource, historyLabel);
      const st = data.stats || {};
      const avgPct = typeof st.avg_confidence === 'number' ? `${(st.avg_confidence * 100).toFixed(1)}%` : '0.0%';
      $('#historyStats').innerHTML = `
        <div>Saved samples<b>${st.saved_drawings ?? 0}</b></div>
        <div>Labeled samples<b>${st.labeled_samples ?? 0}</b></div>
        <div>Uploads analyzed<b>${st.saved_uploads ?? 0}</b></div>
        <div>Avg confidence<b>${avgPct}</b></div>
      `;

      const recs = data.recognitions || [];
      const ups = data.uploads || [];
      $('#historyEmpty').hidden = recs.length > 0 || ups.length > 0;

      const grid = $('#historyDrawGrid');
      grid.innerHTML = '';
      for (const r of recs) {
        const card = document.createElement('div');
        card.className = 'sample-card';
        const trueVal = r.true_label === null || r.true_label === undefined ? '' : String(r.true_label);
        const dt = new Date(r.created_at).toLocaleString(undefined, {
          month: 'short',
          day: 'numeric',
          hour: '2-digit',
          minute: '2-digit',
        });

        card.innerHTML = `
          <div class="sample-top">
            <canvas width="28" height="28" aria-label="Saved glyph ${esc(r.predicted_label)}"></canvas>
            <div style="min-width:0">
              <div class="sample-digit">${esc(r.predicted_label)}</div>
              <div class="mono muted-sm">${esc(r.source)} · ${(r.confidence * 100).toFixed(1)}%</div>
              <div class="mono muted-sm">${esc(dt)}</div>
            </div>
          </div>
          <div class="sample-actions">
            <input type="text" list="glyphLabelsList" maxlength="64" value="${esc(trueVal)}" placeholder="True label" aria-label="True label">
            <button class="b b-sm" type="button">Delete</button>
          </div>
        `;
        renderPixelsToCanvas(card.querySelector('canvas'), r.pixels);

        const inp = card.querySelector('input');
        inp.onchange = async () => {
          const val = inp.value.trim();
          if (val === trueVal) return;
          try {
            await api.updateSampleLabel(r.id, { true_label: val === '' ? null : val });
            loadHistory();
          } catch (err) {
            $('#eHistory').textContent = err.message;
          }
        };

        card.querySelector('button').onclick = async () => {
          try {
            await api.deleteSample(r.id);
            loadHistory();
          } catch (err) {
            $('#eHistory').textContent = err.message;
          }
        };

        grid.append(card);
      }

      const upList = $('#historyUploadList');
      upList.innerHTML = '';
      for (const u of ups) {
        const item = document.createElement('div');
        item.className = 'upload-item';
        const dt = new Date(u.created_at).toLocaleString(undefined, {
          month: 'short',
          day: 'numeric',
          hour: '2-digit',
          minute: '2-digit',
        });
        item.innerHTML = `
          <div class="upload-item-head">
            <div>
              <strong>${esc(u.filename)}</strong>
              <span class="chip mono" style="margin-left:8px;padding:2px 8px;font-size:12px">${esc(u.mode)}</span>
            </div>
            <div class="nav">
              <span class="mono muted-sm">${esc(dt)}</span>
              <button class="b b-sm" type="button">Delete</button>
            </div>
          </div>
          <div class="muted-sm">${esc(u.model_name)} — ${esc(u.summary)}</div>
          <pre class="well mono up-text">${esc(u.extracted_text)}</pre>
        `;
        item.querySelector('button').onclick = async () => {
          try {
            await api.deleteUpload(u.id);
            loadHistory();
          } catch (err) {
            $('#eHistory').textContent = err.message;
          }
        };
        upList.append(item);
      }
    } catch (err) {
      $('#eHistory').textContent = err.message || 'Could not load history.';
    }
  }

  async function loadHowInfo() {
    try {
      const info = await api.getModelInfo();
      const dm = info.digit_model || {};
      $('#howModelName').textContent = info.adapter_name || 'Emmi Model';
      $('#howModelDesc').textContent = info.description || '';
      $('#howArch').textContent = dm.architecture || '784 → 192 → 60';
      $('#howAcc').textContent =
        typeof dm.val_accuracy === 'number' ? `${(dm.val_accuracy * 100).toFixed(1)}%` : '–';
      $('#howAdapterNote').textContent = info.is_custom
        ? 'Custom model adapter active: glyphs, formulas, and uploads are routed to your model.'
        : info.integration_hint || 'Built-in multi-glyph adapter active.';
    } catch {
      $('#howAdapterNote').textContent = 'Could not fetch live model info from server.';
    }
  }

  // History filters
  $$('#historySourceTabs button').forEach((b) => {
    b.onclick = () => {
      historySource = b.dataset.src || 'all';
      $$('#historySourceTabs button').forEach((x) => x.classList.toggle('on', x === b));
      loadHistory();
    };
  });
  $('#historyLabelFilter').onchange = (e) => {
    historyLabel = e.target.value.trim();
    loadHistory();
  };

  function route() {
    let h = location.hash.slice(1) || 'draw';
    if (!['draw', 'history', 'how'].includes(h)) h = 'draw';

    $$('.view').forEach((v) => {
      v.hidden = v.id !== `v-${h}`;
    });
    $$('.nav-route').forEach((a) => {
      a.classList.toggle('on', a.dataset.route === h);
    });

    if (h === 'history') loadHistory();
    if (h === 'how') loadHowInfo();
    if (h === 'draw') {
      padCtrl.paintPad();
      netCtrl.paint(4);
    }
  }

  return { route };
}
