/** Upload tab interactions: drag-and-drop and automatic content analysis. */

import { api } from './api.js?v=3';

const esc = (s) =>
  String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

export function initUpload(els, { onAnalyzed }) {
  const {
    mainTabs,
    pDraw,
    pUp,
    dropZone,
    dropImg,
    dropPrompt,
    fileInput,
    upAnalyze,
    upClear,
    eUpload,
    upResult,
    upModelBadge,
    upModeTag,
    upSummary,
    upExtracted,
    upSegments,
  } = els;

  let selectedFile = null;
  let objectUrl = null;

  function setMainTab(tab) {
    mainTabs.querySelectorAll('button').forEach((b) => {
      const on = b.dataset.t === tab;
      b.classList.toggle('on', on);
      b.setAttribute('aria-selected', on ? 'true' : 'false');
    });
    pDraw.hidden = tab !== 'draw';
    pUp.hidden = tab === 'draw';
  }

  mainTabs.querySelectorAll('button').forEach((b) => {
    b.onclick = () => setMainTab(b.dataset.t);
  });

  function clearPreviewUrl() {
    if (objectUrl) {
      URL.revokeObjectURL(objectUrl);
      objectUrl = null;
    }
  }

  function showFile(file) {
    clearPreviewUrl();
    selectedFile = file || null;
    eUpload.textContent = '';
    upResult.hidden = true;
    upAnalyze.disabled = !selectedFile;
    upClear.hidden = !selectedFile;

    if (!selectedFile) {
      dropImg.innerHTML = '';
      dropPrompt.innerHTML = 'Drop JPG, PNG or PDF, or <u>browse</u>';
      return;
    }

    if (selectedFile.type.startsWith('image/')) {
      objectUrl = URL.createObjectURL(selectedFile);
      dropImg.innerHTML = `<img alt="Uploaded file preview" src="${objectUrl}">`;
      dropPrompt.textContent = `${selectedFile.name} (${Math.max(1, Math.round(selectedFile.size / 1024))} KB)`;
    } else {
      dropImg.innerHTML = `<div class="chip" style="margin-bottom:8px">PDF document</div>`;
      dropPrompt.textContent = `${selectedFile.name} (${Math.max(1, Math.round(selectedFile.size / 1024))} KB)`;
    }
  }

  fileInput.onchange = (e) => {
    const f = e.target.files?.[0];
    if (f) showFile(f);
  };

  upClear.onclick = () => {
    fileInput.value = '';
    showFile(null);
  };

  dropZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropZone.classList.add('dragover');
  });
  dropZone.addEventListener('dragleave', () => dropZone.classList.remove('dragover'));
  dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropZone.classList.remove('dragover');
    const f = e.dataTransfer?.files?.[0];
    if (f) showFile(f);
  });

  upAnalyze.onclick = async () => {
    if (!selectedFile) return;
    eUpload.textContent = '';
    upAnalyze.disabled = true;
    const prevLabel = upAnalyze.textContent;
    upAnalyze.textContent = 'Analyzing…';

    try {
      const fd = new FormData();
      fd.append('file', selectedFile);
      fd.append('mode', 'auto');
      const data = await api.analyzeUpload(fd);

      if (data.preview_data_url && !selectedFile.type.startsWith('image/')) {
        dropImg.innerHTML = `<img alt="PDF page 1 preview" src="${data.preview_data_url}">`;
      }
      upModelBadge.textContent = data.model_name;
      upModeTag.textContent = `detected: ${data.mode}`;
      upSummary.textContent = data.summary;
      upExtracted.textContent = data.extracted_text || '(empty)';

      if (Array.isArray(data.segments) && data.segments.length > 0) {
        upSegments.innerHTML =
          '<span class="muted-sm" style="width:100%">Character by character (what the network panel scans):</span>' +
          data.segments
          .slice(0, 24)
          .map(
            (s) =>
              `<span class="seg-pill mono">#${s.index} <b>${esc(s.label)}</b> ${(s.confidence * 100).toFixed(0)}%</span>`
          )
          .join('');
      } else {
        upSegments.innerHTML = '';
      }

      upResult.hidden = false;
      if (onAnalyzed) onAnalyzed(data);
    } catch (err) {
      eUpload.textContent = err.message || 'Analysis failed.';
    } finally {
      upAnalyze.textContent = prevLabel;
      upAnalyze.disabled = !selectedFile;
    }
  };
}
