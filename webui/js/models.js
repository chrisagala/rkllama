import {
  fetchAllModels,
  fetchRunningModels,
  fetchModelDetails,
  loadModelApi,
  unloadModelApi,
  unloadAllModelsApi,
  deleteModelApi,
  startPullModelApi,
  fetchPullProgress,
  pausePullModelApi,
  resumePullModelApi,
  cancelPullModelApi
} from './api.js';
import {
  escapeHtml,
  icons,
  formatBytes,
  formatEta,
  formatTimestamp,
  showToast,
  openConfirmModal,
  openDetailsModal
} from './ui.js';
import { checkServerStatus } from './telemetry.js';

let allModelsCache = [];
let runningModelsCache = [];
let runningModelNames = new Set();
const busyModels = new Set();
let isUnloadingAll = false;
let isRefreshing = false;
let refreshTimer = null;

// Download tracking state
let downloadPollTimer = null;
let prevDownloads = {};
const downloadSpeedState = {}; // modelName -> { bytes, time, speedBps }
const dismissedDownloads = new Set();

let onSelectChatModel = null;
let onModelsListUpdated = null;

/**
 * Parse a pasted HuggingFace URL or repo/file string into { repo, file, alias }.
 */
export function parseHuggingFaceInput(raw) {
  const value = (raw || '').trim();
  if (!value) return null;

  // Match full HuggingFace URL: https://huggingface.co/owner/repo/(blob|resolve)/branch/path/to/file.rkllm
  const urlMatch = value.match(
    /^https?:\/\/(?:www\.)?huggingface\.co\/([^/\s]+\/[^/\s]+)\/(?:blob|resolve)\/[^/\s]+\/(.+?)(?:\?.*)?$/i
  );
  if (urlMatch) {
    const repo = urlMatch[1];
    const file = decodeURIComponent(urlMatch[2]);
    const alias = suggestAliasFromFilename(file);
    return { repo, file, alias };
  }

  // Match repo URL without file: https://huggingface.co/owner/repo
  const repoOnlyMatch = value.match(
    /^https?:\/\/(?:www\.)?huggingface\.co\/([^/\s]+\/[^/\s]+)\/?$/i
  );
  if (repoOnlyMatch) {
    return { repo: repoOnlyMatch[1], file: null, alias: null };
  }

  // Match direct shorthand: owner/repo/file.rkllm (or .gguf)
  const parts = value.split('/').filter(Boolean);
  if (parts.length >= 3 && /\.(rkllm|gguf)$/i.test(parts[parts.length - 1])) {
    const repo = `${parts[0]}/${parts[1]}`;
    const file = parts.slice(2).join('/');
    return { repo, file, alias: suggestAliasFromFilename(file) };
  }

  return null;
}

export function suggestAliasFromFilename(file) {
  const base = file.split('/').pop().replace(/\.(rkllm|gguf)$/i, '');
  const paramMatch = base.match(/(\d+(?:\.\d+)?)[bB]/);
  const cleaned = base
    .toLowerCase()
    .replace(/[-_]?rk35\d\d.*/i, '')
    .replace(/[-_]?w\d+a\d+.*/i, '')
    .replace(/[-_]?opt-\d+.*/i, '')
    .replace(/[^a-z0-9.-]+/g, '-')
    .replace(/^-+|-+$/g, '');
  if (!cleaned) return '';
  if (paramMatch && !cleaned.includes(':')) {
    const sizeTag = `${paramMatch[1].toLowerCase()}b`;
    const withoutSize = cleaned.replace(new RegExp(`[-_]?${paramMatch[1]}b`, 'i'), '').replace(/^-+|-+$/g, '');
    if (withoutSize) return `${withoutSize}:${sizeTag}`;
  }
  return cleaned.slice(0, 48);
}

function renderRunningModels() {
  const container = document.getElementById('runningModels');
  const statLoaded = document.getElementById('statLoaded');
  const unloadAllBtn = document.getElementById('unloadAllBtn');
  if (!container) return;

  runningModelNames = new Set(runningModelsCache.map((m) => m.name));
  if (statLoaded) statLoaded.textContent = String(runningModelsCache.length);

  if (unloadAllBtn) {
    if (runningModelsCache.length > 0) {
      unloadAllBtn.classList.remove('hidden');
      unloadAllBtn.disabled = isUnloadingAll;
      unloadAllBtn.innerHTML = isUnloadingAll
        ? `${icons.spinner}<span>Unloading...</span>`
        : `${icons.unload}<span>Unload All</span>`;
    } else {
      unloadAllBtn.classList.add('hidden');
    }
  }

  if (runningModelsCache.length === 0) {
    container.innerHTML = `
      <div class="flex flex-col items-center justify-center text-center p-8 border border-dashed border-neutral-200 dark:border-neutral-800 rounded-xl text-neutral-400 dark:text-neutral-500">
        <div class="w-8 h-8 mb-2 flex items-center justify-center text-neutral-400 dark:text-neutral-500">
          ${icons.activity}
        </div>
        <div class="font-semibold text-neutral-700 dark:text-neutral-300 text-sm">No models loaded</div>
        <div class="text-xs mt-0.5">Load a model below or send a chat message to auto-load onto the NPU</div>
      </div>`;
    return;
  }

  container.innerHTML = runningModelsCache.map((m) => {
    const safeName = escapeHtml(m.name);
    const paramSize = escapeHtml(m.details?.parameter_size || '?');
    const quant = escapeHtml(m.details?.quantization_level || '?');
    const ctxLen = Number(m.context_length || 0);
    const ctxLabel = ctxLen > 0 ? (ctxLen >= 1024 && ctxLen % 1024 === 0 ? `${ctxLen / 1024}K ctx` : `${ctxLen} ctx`) : '';
    const loadedAt = m.loaded_at ? formatTimestamp(m.loaded_at) : '';
    const loadedBy = m.loaded_by && m.loaded_by !== 'unknown' ? escapeHtml(m.loaded_by) : '';
    const isBusy = busyModels.has(m.name) || isUnloadingAll;

    return `
      <div class="flex flex-col sm:flex-row sm:items-center justify-between gap-3 p-4 bg-neutral-50 dark:bg-zinc-950/40 border border-neutral-200/70 dark:border-neutral-800/70 rounded-xl transition-all duration-200 hover:border-indigo-500/40 dark:hover:border-indigo-400/30">
        <div class="flex items-center gap-3 min-w-0">
          <div class="w-10 h-10 rounded-lg border border-emerald-500/30 text-emerald-600 dark:text-emerald-400 flex items-center justify-center shrink-0 bg-emerald-50/60 dark:bg-emerald-950/20">
            ${icons.sparkles}
          </div>
          <div class="min-w-0">
            <div class="flex items-center gap-2 min-w-0">
              <div class="font-semibold text-neutral-900 dark:text-neutral-100 truncate text-sm" title="${safeName}">${safeName}</div>
              <span class="inline-flex items-center gap-1 text-[10px] px-2 py-0.5 rounded-full bg-emerald-100 dark:bg-emerald-950/50 text-emerald-700 dark:text-emerald-300 font-semibold border border-emerald-200/70 dark:border-emerald-800/60 shrink-0">
                <span class="w-1.5 h-1.5 rounded-full bg-emerald-500"></span>Active
              </span>
            </div>
            <div class="flex items-center gap-2 mt-1.5 flex-wrap">
              <span class="inline-flex items-center gap-1 text-[10px] px-2 py-0.5 rounded bg-white dark:bg-zinc-900 text-neutral-600 dark:text-neutral-400 border border-neutral-200/70 dark:border-neutral-800/70 font-medium">${icons.disk} ${formatBytes(m.size)}</span>
              <span class="inline-flex items-center gap-1 text-[10px] px-2 py-0.5 rounded bg-white dark:bg-zinc-900 text-neutral-600 dark:text-neutral-400 border border-neutral-200/70 dark:border-neutral-800/70 font-medium">${icons.wrench} ${paramSize}</span>
              <span class="inline-flex items-center gap-1 text-[10px] px-2 py-0.5 rounded bg-white dark:bg-zinc-900 text-neutral-600 dark:text-neutral-400 border border-neutral-200/70 dark:border-neutral-800/70 font-medium">${icons.cpu} ${quant}</span>
              ${ctxLabel ? `<span class="inline-flex items-center gap-1 text-[10px] px-2 py-0.5 rounded bg-indigo-50/70 dark:bg-indigo-950/40 text-indigo-700 dark:text-indigo-300 border border-indigo-200/70 dark:border-indigo-900/50 font-semibold">${escapeHtml(ctxLabel)}</span>` : ''}
              ${loadedAt ? `<span class="inline-flex items-center gap-1 text-[10px] text-neutral-500 dark:text-neutral-400">${icons.clock} ${escapeHtml(loadedAt)}</span>` : ''}
              ${loadedBy ? `<span class="inline-flex items-center text-[10px] px-1.5 py-0.5 rounded bg-neutral-200/60 dark:bg-zinc-800 text-neutral-600 dark:text-neutral-400 font-medium">via ${loadedBy}</span>` : ''}
            </div>
          </div>
        </div>
        <div class="flex items-center gap-2 shrink-0 justify-end">
          <button type="button" data-action="chat" data-model="${safeName}" ${isBusy ? 'disabled' : ''} class="px-2.5 py-1.5 bg-neutral-900 hover:bg-neutral-800 dark:bg-white dark:hover:bg-neutral-100 text-white dark:text-neutral-950 rounded-lg text-xs font-semibold transition-colors duration-200 active:scale-95 disabled:opacity-50 flex items-center gap-1 shadow-sm">
            ${icons.chat}
            <span>Chat</span>
          </button>
          <button type="button" data-action="unload" data-model="${safeName}" ${isBusy ? 'disabled' : ''} class="px-2.5 py-1.5 bg-white dark:bg-zinc-900 hover:bg-neutral-100 dark:hover:bg-zinc-800 border border-neutral-200 dark:border-neutral-800 text-neutral-700 dark:text-neutral-300 rounded-lg text-xs font-semibold transition-colors duration-200 active:scale-95 disabled:opacity-50 flex items-center gap-1 shadow-sm">
            ${isBusy ? icons.spinner : icons.unload}
            <span>${isBusy ? 'Working...' : 'Unload'}</span>
          </button>
        </div>
      </div>`;
  }).join('');
}

function getFilteredAndSortedModels() {
  const query = (document.getElementById('modelSearchInput')?.value || '').trim().toLowerCase();
  const sortBy = document.getElementById('modelSortSelect')?.value || 'name-asc';

  let list = allModelsCache.filter((m) => {
    if (!query) return true;
    const hay = [
      m.name,
      m.details?.format,
      m.details?.parameter_size,
      m.details?.quantization_level
    ]
      .filter(Boolean)
      .join(' ')
      .toLowerCase();
    return hay.includes(query);
  });

  list = [...list].sort((a, b) => {
    switch (sortBy) {
      case 'name-desc':
        return (b.name || '').localeCompare(a.name || '');
      case 'size-desc':
        return (b.size || 0) - (a.size || 0);
      case 'size-asc':
        return (a.size || 0) - (b.size || 0);
      case 'format':
        return (a.details?.format || '').localeCompare(b.details?.format || '') || (a.name || '').localeCompare(b.name || '');
      case 'name-asc':
      default:
        return (a.name || '').localeCompare(b.name || '');
    }
  });

  return list;
}

function renderAllModels() {
  const container = document.getElementById('allModels');
  const statTotal = document.getElementById('statTotal');
  const countBadge = document.getElementById('modelCountBadge');
  if (!container) return;

  if (statTotal) statTotal.textContent = String(allModelsCache.length);

  const filtered = getFilteredAndSortedModels();
  if (countBadge) {
    countBadge.textContent = filtered.length === allModelsCache.length
      ? `${allModelsCache.length}`
      : `${filtered.length} / ${allModelsCache.length}`;
  }

  if (allModelsCache.length === 0) {
    container.innerHTML = `
      <div class="flex flex-col items-center justify-center text-center p-8 border border-dashed border-neutral-200 dark:border-neutral-800 rounded-xl text-neutral-400 dark:text-neutral-500">
        <div class="w-8 h-8 mb-2 flex items-center justify-center text-neutral-400 dark:text-neutral-500">
          ${icons.disk}
        </div>
        <div class="font-semibold text-neutral-700 dark:text-neutral-300 text-sm">No models found</div>
        <div class="text-xs mt-0.5">Pull a model from HuggingFace to get started</div>
      </div>`;
    return;
  }

  if (filtered.length === 0) {
    container.innerHTML = `
      <div class="flex flex-col items-center justify-center text-center p-6 border border-dashed border-neutral-200 dark:border-neutral-800 rounded-xl text-neutral-400 dark:text-neutral-500">
        <div class="font-semibold text-neutral-700 dark:text-neutral-300 text-sm">No matching models</div>
        <div class="text-xs mt-0.5">Try clearing your search filter</div>
      </div>`;
    return;
  }

  container.innerHTML = filtered.map((m) => {
    const safeName = escapeHtml(m.name);
    const isLoaded = runningModelNames.has(m.name);
    const isBusy = busyModels.has(m.name);
    const format = (m.details?.format || 'rkllm').toUpperCase();
    const isGguf = format === 'GGUF';
    const paramSize = escapeHtml(m.details?.parameter_size || '?');
    const quant = escapeHtml(m.details?.quantization_level || '?');
    const hasVision = Boolean(m.modalities?.vision);
    const hasAudio = Boolean(m.modalities?.audio);

    return `
      <div class="flex flex-col sm:flex-row sm:items-center justify-between gap-3 p-4 bg-neutral-50 dark:bg-zinc-950/40 border border-neutral-200/70 dark:border-neutral-800/70 rounded-xl transition-all duration-200 hover:border-indigo-500/40 dark:hover:border-indigo-400/30">
        <div class="flex items-center gap-3 min-w-0">
          <div class="w-10 h-10 rounded-lg border border-neutral-200 dark:border-neutral-800 text-neutral-500 dark:text-neutral-400 flex items-center justify-center shrink-0 bg-white dark:bg-zinc-900">
            ${isGguf ? icons.terminal : icons.activity}
          </div>
          <div class="min-w-0">
            <div class="flex items-center gap-2 min-w-0">
              <div class="font-semibold text-neutral-900 dark:text-neutral-100 truncate text-sm" title="${safeName}">${safeName}</div>
              ${isLoaded
                ? `<span class="inline-flex items-center gap-1 text-[10px] px-2 py-0.5 rounded-full bg-emerald-100 dark:bg-emerald-950/50 text-emerald-700 dark:text-emerald-300 font-semibold border border-emerald-200/70 dark:border-emerald-800/60 shrink-0">Loaded</span>`
                : `<span class="inline-flex items-center text-[10px] px-2 py-0.5 rounded-full bg-neutral-200/70 dark:bg-zinc-800 text-neutral-600 dark:text-neutral-400 font-semibold shrink-0">Idle</span>`
              }
            </div>
            <div class="flex items-center gap-2 mt-1.5 flex-wrap">
              <span class="inline-flex items-center gap-1 text-[10px] px-2 py-0.5 rounded bg-white dark:bg-zinc-900 text-neutral-600 dark:text-neutral-400 border border-neutral-200/70 dark:border-neutral-800/70 font-medium">${icons.disk} ${formatBytes(m.size)}</span>
              <span class="inline-flex items-center gap-1 text-[10px] px-2 py-0.5 rounded bg-white dark:bg-zinc-900 text-neutral-600 dark:text-neutral-400 border border-neutral-200/70 dark:border-neutral-800/70 font-medium">${icons.wrench} ${paramSize}</span>
              <span class="inline-flex items-center gap-1 text-[10px] px-2 py-0.5 rounded bg-white dark:bg-zinc-900 text-neutral-600 dark:text-neutral-400 border border-neutral-200/70 dark:border-neutral-800/70 font-medium">${icons.cpu} ${quant}</span>
              <span class="inline-flex items-center text-[10px] px-2 py-0.5 rounded bg-white dark:bg-zinc-900 text-neutral-600 dark:text-neutral-400 border border-neutral-200/70 dark:border-neutral-800/70 font-semibold">${escapeHtml(format)}</span>
              ${hasVision ? `<span class="inline-flex items-center gap-1 text-[10px] px-2 py-0.5 rounded bg-indigo-50/80 dark:bg-indigo-950/40 text-indigo-700 dark:text-indigo-300 border border-indigo-200/70 dark:border-indigo-900/50 font-semibold">Vision</span>` : ''}
              ${hasAudio ? `<span class="inline-flex items-center gap-1 text-[10px] px-2 py-0.5 rounded bg-emerald-50/80 dark:bg-emerald-950/40 text-emerald-700 dark:text-emerald-300 border border-emerald-200/70 dark:border-emerald-900/50 font-semibold">Audio</span>` : ''}
            </div>
          </div>
        </div>
        <div class="flex items-center gap-1.5 shrink-0 justify-end">
          <button type="button" data-action="details" data-model="${safeName}" title="Inspect model details" aria-label="Model details for ${safeName}" class="p-1.5 bg-white dark:bg-zinc-900 hover:bg-neutral-100 dark:hover:bg-zinc-800 border border-neutral-200 dark:border-neutral-800 text-neutral-600 dark:text-neutral-400 rounded-lg transition-colors duration-200 active:scale-95">
            ${icons.info}
          </button>
          ${isLoaded
            ? `<button type="button" data-action="chat" data-model="${safeName}" ${isBusy ? 'disabled' : ''} class="px-2.5 py-1.5 bg-neutral-900 hover:bg-neutral-800 dark:bg-white dark:hover:bg-neutral-100 text-white dark:text-neutral-950 rounded-lg text-xs font-semibold transition-colors duration-200 active:scale-95 disabled:opacity-50 flex items-center gap-1 shadow-sm">
                 ${icons.chat}<span>Chat</span>
               </button>
               <button type="button" data-action="unload" data-model="${safeName}" ${isBusy ? 'disabled' : ''} class="px-2.5 py-1.5 bg-white dark:bg-zinc-900 hover:bg-neutral-100 dark:hover:bg-zinc-800 border border-neutral-200 dark:border-neutral-800 text-neutral-700 dark:text-neutral-300 rounded-lg text-xs font-semibold transition-colors duration-200 active:scale-95 disabled:opacity-50 flex items-center gap-1 shadow-sm">
                 ${isBusy ? icons.spinner : icons.unload}<span>${isBusy ? 'Working...' : 'Unload'}</span>
               </button>`
            : `<button type="button" data-action="load" data-model="${safeName}" ${isBusy ? 'disabled' : ''} class="px-2.5 py-1.5 bg-neutral-900 hover:bg-neutral-800 dark:bg-white dark:hover:bg-neutral-100 text-white dark:text-neutral-950 rounded-lg text-xs font-semibold transition-colors duration-200 active:scale-95 disabled:opacity-50 flex items-center gap-1 shadow-sm">
                 ${isBusy ? icons.spinner : icons.play}<span>${isBusy ? 'Loading...' : 'Load'}</span>
               </button>`
          }
          <button type="button" data-action="delete" data-model="${safeName}" ${isBusy ? 'disabled' : ''} title="Delete model" aria-label="Delete ${safeName}" class="p-1.5 bg-rose-50 hover:bg-rose-100 dark:bg-rose-950/30 dark:hover:bg-rose-950/50 text-rose-600 dark:text-rose-400 border border-rose-200/70 dark:border-rose-900/40 rounded-lg transition-colors duration-200 active:scale-95 disabled:opacity-50">
            ${icons.trash}
          </button>
        </div>
      </div>`;
  }).join('');
}

async function handleLoadModel(name) {
  if (busyModels.has(name)) return;
  busyModels.add(name);
  renderAllModels();
  renderRunningModels();
  showToast(`Loading ${name} into NPU...`, 'info');
  try {
    const data = await loadModelApi(name);
    showToast(data.message || `${name} loaded`, 'success');
  } catch (err) {
    showToast(`Load failed: ${err.message}`, 'error');
  } finally {
    busyModels.delete(name);
    await refreshAll();
  }
}

async function handleUnloadModel(name) {
  if (busyModels.has(name)) return;
  busyModels.add(name);
  renderAllModels();
  renderRunningModels();
  showToast(`Unloading ${name} from NPU...`, 'info');
  try {
    const data = await unloadModelApi(name);
    showToast(data.message || `${name} unloaded`, 'success');
  } catch (err) {
    showToast(`Unload failed: ${err.message}`, 'error');
  } finally {
    busyModels.delete(name);
    await refreshAll();
  }
}

async function handleUnloadAllModels() {
  if (isUnloadingAll || runningModelsCache.length === 0) return;
  openConfirmModal({
    title: 'Unload All Models',
    text: `Unload all ${runningModelsCache.length} running model(s) from the NPU?`,
    confirmLabel: 'Unload All',
    danger: false,
    onConfirm: async () => {
      isUnloadingAll = true;
      renderRunningModels();
      showToast('Unloading all models from NPU...', 'info');
      try {
        const data = await unloadAllModelsApi();
        showToast(data.message || 'All models unloaded', 'success');
      } catch (err) {
        showToast(`Unload all failed: ${err.message}`, 'error');
      } finally {
        isUnloadingAll = false;
        await refreshAll();
      }
    }
  });
}

function handleConfirmDelete(name) {
  openConfirmModal({
    title: 'Delete Model',
    text: `Are you sure you want to permanently delete "${name}"? This will remove all model files and cannot be undone.`,
    confirmLabel: 'Delete',
    danger: true,
    onConfirm: async () => {
      busyModels.add(name);
      renderAllModels();
      showToast(`Deleting ${name}...`, 'info');
      try {
        const data = await deleteModelApi(name);
        showToast(data.message || `${name} deleted`, 'success');
      } catch (err) {
        showToast(`Delete failed: ${err.message}`, 'error');
      } finally {
        busyModels.delete(name);
        await refreshAll();
      }
    }
  });
}

async function handleInspectModel(name) {
  openDetailsModal(
    `Model: ${name}`,
    `<div class="flex items-center gap-2 text-sm text-neutral-500 dark:text-neutral-400 py-6 justify-center">${icons.spinner}<span>Loading model details...</span></div>`
  );
  try {
    const data = await fetchModelDetails(name);
    const details = data.details || {};
    const localModel = allModelsCache.find((m) => m.name === name);
    const sizeText = localModel ? formatBytes(localModel.size) : '—';

    const modalitiesList = ['Text'];
    if (data.modalities?.vision) modalitiesList.push('Vision');
    if (data.modalities?.audio) modalitiesList.push('Audio');

    const metaItems = [
      ['Format', details.format || 'rkllm'],
      ['Family', details.family || '—'],
      ['Parameters', details.parameter_size || '—'],
      ['Quantization', details.quantization_level || '—'],
      ['Tokenizer', data.tokenizer_source || details.tokenizer_source || '—'],
      ['Modalities', modalitiesList.join(' + ')],
      ['File Size', sizeText],
      ['License', data.license ? data.license.slice(0, 60) : '—']
    ];

    const gridHtml = metaItems.map(([k, v]) => `
      <div class="p-3 rounded-xl bg-neutral-50 dark:bg-zinc-950/60 border border-neutral-200/70 dark:border-neutral-800/70">
        <div class="text-[10px] font-semibold uppercase tracking-wider text-neutral-400 dark:text-neutral-500">${escapeHtml(k)}</div>
        <div class="text-sm font-semibold text-neutral-900 dark:text-neutral-100 mt-0.5 truncate" title="${escapeHtml(v)}">${escapeHtml(v)}</div>
      </div>
    `).join('');

    const systemSection = data.system
      ? `<div>
           <div class="text-xs font-semibold uppercase tracking-wider text-neutral-400 dark:text-neutral-500 mb-1.5">System Prompt</div>
           <pre class="p-3 rounded-xl bg-neutral-50 dark:bg-zinc-950 border border-neutral-200/70 dark:border-neutral-800/70 text-xs font-mono text-neutral-700 dark:text-neutral-300 whitespace-pre-wrap max-h-32 overflow-y-auto">${escapeHtml(data.system)}</pre>
         </div>`
      : '';

    const modelfileSection = data.modelfile
      ? `<div>
           <div class="text-xs font-semibold uppercase tracking-wider text-neutral-400 dark:text-neutral-500 mb-1.5">Modelfile</div>
           <pre class="p-3 rounded-xl bg-neutral-50 dark:bg-zinc-950 border border-neutral-200/70 dark:border-neutral-800/70 text-xs font-mono text-neutral-700 dark:text-neutral-300 whitespace-pre-wrap max-h-52 overflow-y-auto">${escapeHtml(data.modelfile)}</pre>
         </div>`
      : '';

    const bodyHtml = `
      <div class="flex flex-col gap-4">
        <div class="grid grid-cols-2 sm:grid-cols-3 gap-2.5">${gridHtml}</div>
        ${systemSection}
        ${modelfileSection}
      </div>
    `;
    document.getElementById('detailsModalBody').innerHTML = bodyHtml;
  } catch (err) {
    document.getElementById('detailsModalBody').innerHTML = `
      <div class="flex items-center gap-2 text-rose-600 dark:text-rose-400 text-sm py-4">
        ${icons.warning}
        <span>Failed to load details: ${escapeHtml(err.message)}</span>
      </div>`;
  }
}

// ── Downloads & Pull Logic ──
function setPullButtonBusy(busy) {
  const btn = document.getElementById('pullBtn');
  if (!btn) return;
  btn.disabled = busy;
  btn.innerHTML = busy
    ? `${icons.spinner}<span>Pulling...</span>`
    : `${icons.download}<span>Pull Model</span>`;
}

function updateDownloadSpeed(modelName, info) {
  const now = Date.now();
  const prev = downloadSpeedState[modelName];
  if (!prev) {
    downloadSpeedState[modelName] = { bytes: info.downloaded_bytes || 0, time: now, speedBps: 0 };
    return;
  }
  const dt = (now - prev.time) / 1000;
  const db = (info.downloaded_bytes || 0) - prev.bytes;
  if (dt >= 0.4 && db >= 0) {
    const instant = db / dt;
    const smoothed = prev.speedBps > 0 ? prev.speedBps * 0.6 + instant * 0.4 : instant;
    downloadSpeedState[modelName] = { bytes: info.downloaded_bytes || 0, time: now, speedBps: smoothed };
  }
}

function renderDownloads(downloads) {
  const section = document.getElementById('downloadsSection');
  const container = document.getElementById('downloadsList');
  if (!section || !container) return;

  // Detect state transitions from downloading -> completed/paused/failed
  for (const [modelName, info] of Object.entries(downloads)) {
    const prevInfo = prevDownloads[modelName];
    if (info.status === 'downloading') {
      dismissedDownloads.delete(modelName);
      updateDownloadSpeed(modelName, info);
    }
    if (prevInfo && prevInfo.status === 'downloading' && info.status === 'completed') {
      showToast(`Model "${modelName}" pulled successfully!`, 'success');
      document.getElementById('pullForm')?.reset();
      delete downloadSpeedState[modelName];
      refreshAll();
    } else if (prevInfo && prevInfo.status === 'downloading' && info.status === 'paused') {
      showToast(`Download paused for "${modelName}" (${info.progress || 0}% saved)`, 'info');
      delete downloadSpeedState[modelName];
    } else if (prevInfo && prevInfo.status === 'downloading' && info.status === 'failed') {
      showToast(`Pull failed for "${modelName}": ${info.error || 'Unknown error'}`, 'error');
      delete downloadSpeedState[modelName];
      refreshAll();
    }
  }

  prevDownloads = JSON.parse(JSON.stringify(downloads));

  const visibleEntries = Object.entries(downloads).filter(
    ([name, info]) =>
      info.status === 'downloading' ||
      info.status === 'paused' ||
      !dismissedDownloads.has(name)
  );
  const hasActive = Object.values(downloads).some((info) => info.status === 'downloading');

  setPullButtonBusy(hasActive);

  if (visibleEntries.length === 0) {
    section.classList.add('hidden');
    stopDownloadPolling();
    return;
  }

  section.classList.remove('hidden');

  container.innerHTML = visibleEntries.map(([modelName, info]) => {
    const safeName = escapeHtml(modelName);
    const pct = Math.min(100, Math.max(0, Number(info.progress || 0)));
    const canResume = Boolean(info.resumable !== false && info.repo && info.file);

    if (info.status === 'downloading') {
      const speed = downloadSpeedState[modelName]?.speedBps || 0;
      const speedText = speed > 0 ? `${(speed / (1024 * 1024)).toFixed(1)} MB/s` : '';
      const remainingBytes = Math.max(0, (info.total_bytes || 0) - (info.downloaded_bytes || 0));
      const etaText = speed > 1024 ? formatEta(remainingBytes / speed) : '';
      const resumedBadge = info.resumed_from_bytes > 0
        ? `<span class="text-[10px] font-semibold px-1.5 py-0.5 rounded-md bg-indigo-100 dark:bg-indigo-950/60 text-indigo-700 dark:text-indigo-300 shrink-0">Resumed</span>`
        : '';

      return `
        <div class="p-4 bg-neutral-50 dark:bg-zinc-950/40 border border-neutral-200/70 dark:border-neutral-800/70 rounded-xl flex flex-col gap-2">
          <div class="flex justify-between items-center gap-2 min-w-0">
            <div class="flex items-center gap-2 min-w-0">
              <span class="font-semibold text-neutral-900 dark:text-neutral-100 text-sm truncate" title="${safeName}">${safeName}</span>
              ${resumedBadge}
            </div>
            <div class="flex items-center gap-2 shrink-0">
              <span class="text-xs font-bold text-indigo-600 dark:text-indigo-400">${pct}%</span>
              <button type="button" data-action="pause-download" data-model="${safeName}" class="p-1 text-neutral-600 dark:text-neutral-300 hover:bg-neutral-200/70 dark:hover:bg-neutral-800 rounded-lg transition-colors" title="Pause download" aria-label="Pause download">${icons.pause}</button>
            </div>
          </div>
          <div class="w-full h-1.5 bg-neutral-200 dark:bg-zinc-800 rounded-full overflow-hidden">
            <div class="h-full bg-gradient-to-r from-violet-600 to-indigo-600 rounded-full transition-all duration-200" style="width: ${pct}%"></div>
          </div>
          <div class="flex justify-between items-center gap-2 text-[11px] text-neutral-500 dark:text-neutral-400 font-medium flex-wrap">
            <span>${formatBytes(info.downloaded_bytes)} / ${formatBytes(info.total_bytes)}</span>
            <span>${[speedText, etaText ? `ETA ${etaText}` : ''].filter(Boolean).join(' · ')}</span>
          </div>
        </div>`;
    }

    if (info.status === 'paused') {
      const pauseReason = info.error ? escapeHtml(info.error) : 'Paused — partial download saved';
      return `
        <div class="p-4 bg-amber-50/60 dark:bg-amber-950/20 border border-amber-200/70 dark:border-amber-900/40 rounded-xl flex flex-col gap-2">
          <div class="flex justify-between items-center gap-2 min-w-0">
            <span class="font-semibold text-amber-900 dark:text-amber-200 text-sm truncate" title="${safeName}">${safeName}</span>
            <div class="flex items-center gap-1.5 shrink-0">
              <span class="text-xs font-bold text-amber-700 dark:text-amber-300">${pct}%</span>
              ${canResume ? `<button type="button" data-action="resume-download" data-model="${safeName}" class="inline-flex items-center gap-1 px-2 py-1 text-[11px] font-semibold text-amber-900 dark:text-amber-100 bg-amber-200/70 dark:bg-amber-900/50 hover:bg-amber-300/70 dark:hover:bg-amber-800/60 rounded-lg transition-colors" title="Resume download">${icons.play}<span>Resume</span></button>` : ''}
              <button type="button" data-action="cancel-download" data-model="${safeName}" class="p-1 text-amber-700 dark:text-amber-300 hover:bg-amber-200/60 dark:hover:bg-amber-900/40 rounded-lg transition-colors" title="Discard partial download" aria-label="Discard partial download">${icons.trash}</button>
            </div>
          </div>
          <div class="w-full h-1.5 bg-amber-200/70 dark:bg-amber-950/60 rounded-full overflow-hidden">
            <div class="h-full bg-amber-500 dark:bg-amber-400 rounded-full transition-all duration-200" style="width: ${pct}%"></div>
          </div>
          <div class="flex justify-between items-center gap-2 text-[11px] text-amber-800/80 dark:text-amber-300/80 font-medium flex-wrap">
            <span>${formatBytes(info.downloaded_bytes)} / ${formatBytes(info.total_bytes)}</span>
            <span>${pauseReason}</span>
          </div>
        </div>`;
    }

    if (info.status === 'completed') {
      return `
        <div class="p-3.5 bg-emerald-50/60 dark:bg-emerald-950/20 border border-emerald-200/70 dark:border-emerald-900/40 rounded-xl flex items-center justify-between gap-3">
          <div class="min-w-0">
            <div class="font-semibold text-emerald-800 dark:text-emerald-300 text-sm truncate">${safeName}</div>
            <div class="text-[11px] text-emerald-700/80 dark:text-emerald-400/80">Download complete (${formatBytes(info.total_bytes)})</div>
          </div>
          <button type="button" data-action="dismiss-download" data-model="${safeName}" class="p-1 text-emerald-700 dark:text-emerald-300 hover:bg-emerald-200/50 dark:hover:bg-emerald-900/40 rounded-lg" aria-label="Dismiss">${icons.close}</button>
        </div>`;
    }

    const savedNote = info.downloaded_bytes > 0
      ? ` · ${formatBytes(info.downloaded_bytes)} / ${formatBytes(info.total_bytes)} (${pct}%) saved`
      : '';

    return `
      <div class="p-3.5 bg-rose-50/60 dark:bg-rose-950/20 border border-rose-200/70 dark:border-rose-900/40 rounded-xl flex items-center justify-between gap-3">
        <div class="min-w-0">
          <div class="font-semibold text-rose-800 dark:text-rose-300 text-sm truncate">${safeName}</div>
          <div class="text-[11px] text-rose-700/90 dark:text-rose-400/90 break-words">Failed: ${escapeHtml(info.error || 'Unknown error')}${savedNote}</div>
        </div>
        <div class="flex items-center gap-1.5 shrink-0">
          ${canResume ? `<button type="button" data-action="resume-download" data-model="${safeName}" class="inline-flex items-center gap-1 px-2 py-1 text-[11px] font-semibold text-rose-900 dark:text-rose-100 bg-rose-200/70 dark:bg-rose-900/50 hover:bg-rose-300/70 dark:hover:bg-rose-800/60 rounded-lg transition-colors" title="Resume download">${icons.play}<span>Resume</span></button>` : ''}
          <button type="button" data-action="cancel-download" data-model="${safeName}" class="p-1 text-rose-700 dark:text-rose-300 hover:bg-rose-200/50 dark:hover:bg-rose-900/40 rounded-lg transition-colors" title="Discard partial download" aria-label="Discard">${icons.trash}</button>
        </div>
      </div>`;
  }).join('');

  if (hasActive) {
    startDownloadPolling();
  } else {
    stopDownloadPolling();
  }
}

export async function checkActiveDownloads() {
  try {
    const downloads = await fetchPullProgress();
    renderDownloads(downloads || {});
  } catch {
    // Ignore transient errors while server is offline
  }
}

function startDownloadPolling() {
  if (downloadPollTimer) return;
  downloadPollTimer = setInterval(() => {
    if (!document.hidden) {
      checkActiveDownloads();
    }
  }, 1000);
}

function stopDownloadPolling() {
  if (downloadPollTimer) {
    clearInterval(downloadPollTimer);
    downloadPollTimer = null;
  }
}

async function handlePullSubmit(e) {
  e.preventDefault();
  const repoInput = document.getElementById('pullRepo');
  const fileInput = document.getElementById('pullFile');
  const nameInput = document.getElementById('pullName');

  const repo = repoInput.value.trim();
  const file = fileInput.value.trim();
  const alias = nameInput.value.trim();

  if (!repo || !file) {
    showToast('Please fill in both repository and filename', 'error');
    return;
  }

  setPullButtonBusy(true);

  try {
    const res = await startPullModelApi({
      model: `${repo}/${file}`,
      modelName: alias || undefined
    });

    if (!res.ok) {
      const text = await res.text();
      showToast(text || `Pull failed (HTTP ${res.status})`, 'error');
      setPullButtonBusy(false);
      return;
    }

    let toastMsg = `Started downloading ${alias || file}`;
    if (res.body) {
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      const { value } = await reader.read();
      const firstChunk = value ? decoder.decode(value) : '';
      const firstLine = firstChunk.split('\n')[0]?.trim() || '';

      if (firstLine.startsWith('Error')) {
        reader.cancel().catch(() => {});
        showToast(firstLine, 'error');
        setPullButtonBusy(false);
        return;
      }
      if (firstLine.startsWith('Resuming') || firstLine.includes('already downloaded')) {
        toastMsg = firstLine;
      }
      // Let background download thread finish while we poll /pull/progress
      reader.cancel().catch(() => {});
    }

    showToast(toastMsg, 'info');
    await checkActiveDownloads();
  } catch (err) {
    showToast(`Pull failed: ${err.message}`, 'error');
    setPullButtonBusy(false);
  }
}

export async function refreshAll() {
  if (isRefreshing) return;
  isRefreshing = true;

  try {
    const online = await checkServerStatus();
    if (!online) {
      const statTotal = document.getElementById('statTotal');
      const statLoaded = document.getElementById('statLoaded');
      if (statTotal) statTotal.textContent = '—';
      if (statLoaded) statLoaded.textContent = '—';
      return;
    }

    const [allModels, runningModels] = await Promise.all([
      fetchAllModels().catch(() => []),
      fetchRunningModels().catch(() => [])
    ]);

    allModelsCache = allModels;
    runningModelsCache = runningModels;

    renderRunningModels();
    renderAllModels();

    if (onModelsListUpdated) {
      onModelsListUpdated(allModelsCache, runningModelNames, runningModelsCache);
    }

    if (!downloadPollTimer) {
      checkActiveDownloads();
    }
  } finally {
    isRefreshing = false;
  }
}

function scheduleNextModelsRefresh() {
  clearTimeout(refreshTimer);
  if (document.hidden) return;
  refreshTimer = setTimeout(async () => {
    await refreshAll();
    scheduleNextModelsRefresh();
  }, 15000);
}

export function initModelsManager({ onChatModel, onModelsUpdated } = {}) {
  onSelectChatModel = onChatModel || null;
  onModelsListUpdated = onModelsUpdated || null;

  // Delegated click handler for Running Models & All Models
  const handleModelCardClick = (e) => {
    const btn = e.target.closest('button[data-action]');
    if (!btn) return;
    const action = btn.dataset.action;
    const model = btn.dataset.model;
    if (!model) return;

    switch (action) {
      case 'chat':
        if (onSelectChatModel) onSelectChatModel(model);
        break;
      case 'load':
        handleLoadModel(model);
        break;
      case 'unload':
        handleUnloadModel(model);
        break;
      case 'details':
        handleInspectModel(model);
        break;
      case 'delete':
        handleConfirmDelete(model);
        break;
    }
  };

  document.getElementById('runningModels')?.addEventListener('click', handleModelCardClick);
  document.getElementById('allModels')?.addEventListener('click', handleModelCardClick);

  document.getElementById('downloadsList')?.addEventListener('click', async (e) => {
    const btn = e.target.closest('button[data-action]');
    if (!btn) return;
    const action = btn.dataset.action;
    const model = btn.dataset.model;
    if (!model) return;

    if (action === 'dismiss-download') {
      dismissedDownloads.add(model);
      renderDownloads(prevDownloads);
      return;
    }

    if (action === 'pause-download') {
      btn.disabled = true;
      try {
        await pausePullModelApi(model);
        await checkActiveDownloads();
      } catch (err) {
        showToast(`Failed to pause "${model}": ${err.message}`, 'error');
        btn.disabled = false;
      }
      return;
    }

    if (action === 'resume-download') {
      btn.disabled = true;
      try {
        delete downloadSpeedState[model];
        const res = await resumePullModelApi(model);
        showToast(res.message || `Resuming download for "${model}"`, 'info');
        await checkActiveDownloads();
      } catch (err) {
        showToast(`Failed to resume "${model}": ${err.message}`, 'error');
        btn.disabled = false;
      }
      return;
    }

    if (action === 'cancel-download') {
      btn.disabled = true;
      try {
        await cancelPullModelApi(model);
        delete downloadSpeedState[model];
        dismissedDownloads.delete(model);
        showToast(`Discarded partial download for "${model}"`, 'info');
        await checkActiveDownloads();
      } catch (err) {
        showToast(`Failed to discard "${model}": ${err.message}`, 'error');
        btn.disabled = false;
      }
    }
  });

  // Search & Sort controls
  document.getElementById('modelSearchInput')?.addEventListener('input', renderAllModels);
  document.getElementById('modelSortSelect')?.addEventListener('change', renderAllModels);

  // Header buttons
  document.getElementById('unloadAllBtn')?.addEventListener('click', handleUnloadAllModels);
  document.getElementById('refreshRunningBtn')?.addEventListener('click', () => refreshAll());
  document.getElementById('refreshAllBtn')?.addEventListener('click', () => refreshAll());

  // Pull form + HF URL smart parsing
  document.getElementById('pullForm')?.addEventListener('submit', handlePullSubmit);

  const repoInput = document.getElementById('pullRepo');
  const fileInput = document.getElementById('pullFile');
  const nameInput = document.getElementById('pullName');

  const tryAutoParseHf = () => {
    const parsed = parseHuggingFaceInput(repoInput.value);
    if (!parsed) return;
    repoInput.value = parsed.repo;
    if (parsed.file && fileInput) {
      fileInput.value = parsed.file;
    }
    if (parsed.alias && nameInput && !nameInput.value.trim()) {
      nameInput.value = parsed.alias;
    }
    showToast('Parsed HuggingFace URL into repository & filename', 'info');
  };

  repoInput?.addEventListener('paste', () => setTimeout(tryAutoParseHf, 0));
  repoInput?.addEventListener('change', tryAutoParseHf);

  // Quick presets via event delegation
  document.getElementById('presetButtons')?.addEventListener('click', (e) => {
    const btn = e.target.closest('button[data-repo]');
    if (!btn) return;
    if (repoInput) repoInput.value = btn.dataset.repo || '';
    if (fileInput) fileInput.value = btn.dataset.file || '';
    if (nameInput) nameInput.value = btn.dataset.name || '';
    showToast(`Preset loaded for ${btn.dataset.name || btn.dataset.repo}`, 'info');
  });

  // Visibility-aware periodic refresh
  refreshAll().then(scheduleNextModelsRefresh);
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) {
      clearTimeout(refreshTimer);
      refreshTimer = null;
    } else {
      refreshAll().then(scheduleNextModelsRefresh);
    }
  });
}
