/** Fetch helpers for Emmi backend APIs. */

// Site owner: open the site once as /?admin=YOUR_TOKEN to unlock editing and deleting history.
const ADMIN_KEY = 'emmiAdminToken';
try {
  const q = new URLSearchParams(location.search);
  if (q.has('admin')) {
    localStorage.setItem(ADMIN_KEY, q.get('admin'));
    q.delete('admin');
    const rest = q.toString();
    history.replaceState(null, '', location.pathname + (rest ? `?${rest}` : '') + location.hash);
  }
} catch {
  /* storage unavailable: history stays read-only */
}

function adminToken() {
  try {
    return localStorage.getItem(ADMIN_KEY) || '';
  } catch {
    return '';
  }
}

// Free hosting puts the server to sleep when idle; the first request can take ~a minute.
let wakeToast = null;
function showWaking(on) {
  if (on && !wakeToast) {
    wakeToast = document.createElement('div');
    wakeToast.setAttribute('role', 'status');
    wakeToast.textContent = 'Waking up the server, this can take up to a minute…';
    wakeToast.style.cssText =
      'position:fixed;left:50%;bottom:20px;transform:translateX(-50%);z-index:9999;padding:10px 16px;' +
      'border-radius:8px;background:#111;color:#fff;font:14px system-ui,sans-serif;opacity:.92';
    document.body.append(wakeToast);
  } else if (!on && wakeToast) {
    wakeToast.remove();
    wakeToast = null;
  }
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function fetchWithWake(url, opts) {
  const waits = [2000, 4000, 8000, 15000, 30000];
  for (let i = 0; ; i++) {
    let res = null;
    try {
      res = await fetch(url, opts);
    } catch (err) {
      if (i >= waits.length) throw err;
    }
    if (res && ![502, 503, 504].includes(res.status)) {
      showWaking(false);
      return res;
    }
    if (i >= waits.length) {
      showWaking(false);
      return res;
    }
    showWaking(true);
    await sleep(waits[i]);
  }
}

export async function apiRequest(url, options = {}) {
  const opts = { ...options };
  if (opts.body && !(opts.body instanceof FormData) && typeof opts.body === 'object') {
    opts.headers = { 'Content-Type': 'application/json', ...(opts.headers || {}) };
    opts.body = JSON.stringify(opts.body);
  }
  const method = (opts.method || 'GET').toUpperCase();
  if ((method === 'PATCH' || method === 'DELETE') && adminToken()) {
    opts.headers = { ...(opts.headers || {}), 'X-Emmi-Admin': adminToken() };
  }

  const res = await fetchWithWake(url, opts);
  let data = null;
  const ct = res.headers.get('content-type') || '';
  if (ct.includes('application/json')) {
    data = await res.json().catch(() => null);
  } else {
    data = await res.text().catch(() => null);
  }

  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    if (data && typeof data === 'object') {
      if (typeof data.detail === 'string') {
        msg = data.detail;
      } else if (Array.isArray(data.detail) && data.detail[0]?.msg) {
        msg = data.detail[0].msg;
      }
    }
    const err = new Error(msg);
    err.status = res.status;
    err.data = data;
    throw err;
  }
  return data;
}

export const api = {
  saveSample: (payload) => apiRequest('/api/recognitions', { method: 'POST', body: payload }),
  getHistory: (source = 'all', label = '') => {
    const params = new URLSearchParams({ source });
    if (label !== '') params.set('label', String(label));
    return apiRequest(`/api/recognitions/history?${params.toString()}`);
  },
  updateSampleLabel: (id, payload) =>
    apiRequest(`/api/recognitions/${id}`, { method: 'PATCH', body: payload }),
  deleteSample: (id) => apiRequest(`/api/recognitions/${id}`, { method: 'DELETE' }),
  deleteUpload: (id) => apiRequest(`/api/recognitions/uploads/${id}`, { method: 'DELETE' }),
  analyzeUpload: (formData) => apiRequest('/api/upload/analyze', { method: 'POST', body: formData }),
  predictFormula: (imageDataUrl, scope = 'formula', strokes = null) =>
    apiRequest('/api/model/predict-formula', {
      method: 'POST',
      body: { image_data_url: imageDataUrl, scope, strokes },
    }),
  getModelInfo: () => apiRequest('/api/model/info'),
};
