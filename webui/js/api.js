const STORAGE_KEY_API_BASE = 'rkllama_api_base';

export function getDefaultApiBase() {
  const { protocol, hostname, origin } = window.location;
  // When served over HTTP/HTTPS (e.g. Docker Compose Nginx proxy on :8081 or reverse proxy),
  // default to same-origin so API calls work without CORS or exposing port 8080 externally.
  if (protocol === 'http:' || protocol === 'https:') {
    return origin;
  }
  const safeHost = hostname || 'localhost';
  return `http://${safeHost}:8080`;
}

export function getApiBase() {
  const stored = localStorage.getItem(STORAGE_KEY_API_BASE);
  if (stored && stored.trim()) {
    return stored.trim().replace(/\/+$/, '');
  }
  return getDefaultApiBase();
}

export function setApiBase(url) {
  const trimmed = (url || '').trim().replace(/\/+$/, '');
  if (!trimmed) {
    localStorage.removeItem(STORAGE_KEY_API_BASE);
    return getDefaultApiBase();
  }
  localStorage.setItem(STORAGE_KEY_API_BASE, trimmed);
  return trimmed;
}

export function resetApiBase() {
  localStorage.removeItem(STORAGE_KEY_API_BASE);
  return getDefaultApiBase();
}

async function parseResponseBody(res) {
  const text = await res.text();
  if (!text) return {};
  try {
    return JSON.parse(text);
  } catch {
    return { message: text, error: text };
  }
}

async function requestJson(path, options = {}) {
  const res = await fetch(`${getApiBase()}${path}`, options);
  const data = await parseResponseBody(res);
  if (!res.ok) {
    const errMsg = data.error || data.message || `HTTP ${res.status} ${res.statusText}`;
    const err = new Error(errMsg);
    err.status = res.status;
    err.data = data;
    throw err;
  }
  return data;
}

export async function fetchVersion(timeoutMs = 3000) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await requestJson('/api/version', { signal: controller.signal });
  } finally {
    clearTimeout(timer);
  }
}

export async function fetchAllModels() {
  const data = await requestJson('/api/tags');
  return Array.isArray(data.models) ? data.models : [];
}

export async function fetchRunningModels() {
  const data = await requestJson('/api/ps');
  return Array.isArray(data.models) ? data.models : [];
}

export async function fetchModelDetails(modelName) {
  return requestJson('/api/show', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ name: modelName })
  });
}

export async function fetchNpuStatus(timeoutMs = 4000) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await requestJson('/api/npu/status', { signal: controller.signal });
  } finally {
    clearTimeout(timer);
  }
}

export async function loadModelApi(modelName, { numCtx, forceReload } = {}) {
  const payload = { model_name: modelName };
  if (numCtx !== undefined && numCtx !== null) {
    payload.num_ctx = Number(numCtx);
  }
  if (forceReload) {
    payload.force_reload = true;
  }
  return requestJson('/load_model', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload)
  });
}

export async function unloadModelApi(modelName) {
  return requestJson('/unload_model', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ model_name: modelName })
  });
}

export async function unloadAllModelsApi() {
  return requestJson('/unload_models', {
    method: 'POST'
  });
}

export async function deleteModelApi(modelName) {
  return requestJson('/rm', {
    method: 'DELETE',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ model: modelName })
  });
}

export async function startPullModelApi({ model, modelName }) {
  const body = { model };
  if (modelName) body.model_name = modelName;
  return fetch(`${getApiBase()}/pull`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body)
  });
}

export async function fetchPullProgress() {
  return requestJson('/pull/progress');
}

export async function pausePullModelApi(modelName) {
  return requestJson('/pull/pause', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ model: modelName })
  });
}

export async function resumePullModelApi(modelName) {
  return requestJson('/pull/resume', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ model: modelName })
  });
}

export async function cancelPullModelApi(modelName) {
  return requestJson('/pull/cancel', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ model: modelName })
  });
}

export async function streamChatApi(payload, signal) {
  return fetch(`${getApiBase()}/api/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
    signal
  });
}

export async function abortInferenceApi(modelName) {
  try {
    await fetch(`${getApiBase()}/api/abort`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(modelName ? { model: modelName } : {})
    });
  } catch {
    // Best-effort server-side abort; ignore network failure
  }
}

export async function initUploadApi(payload) {
  return requestJson('/api/upload/init', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload)
  });
}

export async function uploadChunkApi(uploadId, fileId, offset, blob, signal) {
  const qs = new URLSearchParams({
    file: fileId,
    offset: String(offset)
  });
  return requestJson(`/api/upload/${encodeURIComponent(uploadId)}/chunk?${qs.toString()}`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/octet-stream' },
    body: blob,
    signal
  });
}

export async function completeUploadApi(uploadId) {
  return requestJson(`/api/upload/${encodeURIComponent(uploadId)}/complete`, {
    method: 'POST'
  });
}

export async function getUploadSessionApi(uploadId) {
  return requestJson(`/api/upload/${encodeURIComponent(uploadId)}`);
}

export async function listUploadSessionsApi() {
  const data = await requestJson('/api/upload/sessions');
  return Array.isArray(data.sessions) ? data.sessions : [];
}

export async function cancelUploadApi(uploadId) {
  return requestJson(`/api/upload/${encodeURIComponent(uploadId)}`, {
    method: 'DELETE'
  });
}
