import {
  initUploadApi,
  uploadChunkApi,
  completeUploadApi,
  getUploadSessionApi,
  cancelUploadApi
} from './api.js';
import {
  escapeHtml,
  icons,
  formatBytes,
  formatEta,
  showToast
} from './ui.js';
import { suggestAliasFromFilename } from './models.js';

const DEFAULT_CHUNK_SIZE = 16 * 1024 * 1024;
const MAX_CHUNK_RETRIES = 3;

const VOCAB_FILES = new Set([
  'tokenizer.json',
  'tokenizer.model',
  'vocab.json',
  'spiece.model',
  'sentencepiece.bpe.model',
  'tiktoken.model'
]);

// Active & recent browser upload jobs keyed by uploadId
const uploadJobs = new Map();
let selectedWeightFile = null;
let onUploadCompleteCallback = null;

function setUploadButtonBusy(busy) {
  const btn = document.getElementById('uploadBtn');
  if (!btn) return;
  btn.disabled = busy;
  btn.innerHTML = busy
    ? `${icons.spinner}<span>Uploading...</span>`
    : `${icons.upload}<span>Upload Model</span>`;
}

function switchSourceTab(mode) {
  const pullTab = document.getElementById('sourceTabPull');
  const uploadTab = document.getElementById('sourceTabUpload');
  const pullPanel = document.getElementById('pullPanel');
  const uploadPanel = document.getElementById('uploadPanel');

  const activeCls =
    'inline-flex items-center justify-center gap-1.5 px-3 py-2 rounded-lg text-xs font-semibold bg-white dark:bg-zinc-800 text-neutral-900 dark:text-white shadow-sm transition-all duration-200';
  const inactiveCls =
    'inline-flex items-center justify-center gap-1.5 px-3 py-2 rounded-lg text-xs font-semibold text-neutral-500 dark:text-neutral-400 hover:text-neutral-900 dark:hover:text-white transition-all duration-200';

  if (mode === 'upload') {
    if (uploadTab) {
      uploadTab.className = activeCls;
      uploadTab.setAttribute('aria-selected', 'true');
    }
    if (pullTab) {
      pullTab.className = inactiveCls;
      pullTab.setAttribute('aria-selected', 'false');
    }
    pullPanel?.classList.add('hidden');
    uploadPanel?.classList.remove('hidden');
    uploadPanel?.classList.add('flex');
  } else {
    if (pullTab) {
      pullTab.className = activeCls;
      pullTab.setAttribute('aria-selected', 'true');
    }
    if (uploadTab) {
      uploadTab.className = inactiveCls;
      uploadTab.setAttribute('aria-selected', 'false');
    }
    uploadPanel?.classList.add('hidden');
    uploadPanel?.classList.remove('flex');
    pullPanel?.classList.remove('hidden');
  }
}

function updateTokenizerModeUi() {
  const mode = document.getElementById('uploadTokenizerMode')?.value || 'embedded';
  const embeddedNote = document.getElementById('uploadTokenizerEmbeddedNote');
  const hfWrap = document.getElementById('uploadTokenizerHfWrap');
  const localWrap = document.getElementById('uploadTokenizerLocalWrap');
  const copyWrap = document.getElementById('uploadTokenizerCopyWrap');

  const toggle = (el, show, flex = true) => {
    if (!el) return;
    if (show) {
      el.classList.remove('hidden');
      if (flex) el.classList.add('flex');
    } else {
      el.classList.add('hidden');
      if (flex) el.classList.remove('flex');
    }
  };

  toggle(embeddedNote, mode === 'embedded', false);
  toggle(hfWrap, mode === 'hf', true);
  toggle(localWrap, mode === 'local', true);
  toggle(copyWrap, mode === 'copy', true);
}

function handleSelectedWeightFile(file) {
  const metaEl = document.getElementById('uploadSelectedFileMeta');
  const labelEl = document.getElementById('uploadDropzoneLabel');
  const nameInput = document.getElementById('uploadModelName');
  const tokSection = document.getElementById('uploadTokenizerSection');

  if (!file) {
    selectedWeightFile = null;
    metaEl?.classList.add('hidden');
    if (labelEl) {
      labelEl.innerHTML =
        'Drop your <span class="font-semibold text-neutral-900 dark:text-white">.rkllm</span> or <span class="font-semibold text-neutral-900 dark:text-white">.gguf</span> file here, or <span class="text-indigo-600 dark:text-indigo-400 font-semibold">browse</span>';
    }
    tokSection?.classList.remove('hidden');
    return;
  }

  if (!/\.(rkllm|gguf)$/i.test(file.name)) {
    showToast('Please select a .rkllm or .gguf model file', 'error');
    return;
  }

  selectedWeightFile = file;
  const isGguf = /\.gguf$/i.test(file.name);
  const fmt = isGguf ? 'GGUF' : 'RKLLM';

  if (labelEl) {
    labelEl.textContent = file.name;
  }
  if (metaEl) {
    metaEl.textContent = `${fmt} · ${formatBytes(file.size)}`;
    metaEl.classList.remove('hidden');
  }
  if (nameInput && !nameInput.value.trim()) {
    const suggested = suggestAliasFromFilename(file.name);
    if (suggested) {
      nameInput.value = suggested;
    }
  }
  if (tokSection) {
    if (isGguf) {
      tokSection.classList.add('hidden');
    } else {
      tokSection.classList.remove('hidden');
    }
  }
}

function updateCompanionVisionVisibility() {
  const input = document.getElementById('uploadCompanionFiles');
  const visionFields = document.getElementById('uploadVisionFields');
  if (!input || !visionFields) return;
  const hasRknn = Array.from(input.files || []).some((f) => /\.rknn$/i.test(f.name));
  if (hasRknn) {
    visionFields.classList.remove('hidden');
    visionFields.classList.add('flex');
  } else {
    visionFields.classList.add('hidden');
    visionFields.classList.remove('flex');
  }
}

function updateTokenizerFilesSummary() {
  const input = document.getElementById('uploadTokenizerFiles');
  const summary = document.getElementById('uploadTokenizerFilesSummary');
  if (!input || !summary) return;
  const files = Array.from(input.files || []);
  if (files.length === 0) {
    summary.textContent = 'Select tokenizer.json, tokenizer_config.json, chat_template.jinja, tokenizer.model, etc.';
    return;
  }
  const hasVocab = files.some((f) => VOCAB_FILES.has(f.name));
  const names = files.map((f) => f.name).join(', ');
  summary.textContent = hasVocab
    ? `${files.length} file(s) ready: ${names}`
    : `${files.length} file(s) selected (warning: include tokenizer.json or tokenizer.model): ${names}`;
}

export function updateUploadExistingModels(models) {
  const select = document.getElementById('uploadCopyTokenizerModel');
  if (!select) return;
  const current = select.value;
  const rkllmModels = (models || []).filter((m) => (m.details?.format || 'rkllm').toLowerCase() === 'rkllm');
  select.innerHTML =
    '<option value="">Select installed model...</option>' +
    rkllmModels
      .map((m) => `<option value="${escapeHtml(m.name)}">${escapeHtml(m.name)}</option>`)
      .join('');
  if (current && rkllmModels.some((m) => m.name === current)) {
    select.value = current;
  }
}

function renderUploads() {
  const section = document.getElementById('uploadsSection');
  const container = document.getElementById('uploadsList');
  if (!section || !container) return;

  const jobs = Array.from(uploadJobs.values());
  const hasActive = jobs.some((j) => j.status === 'uploading' || j.status === 'finalizing');
  setUploadButtonBusy(hasActive);

  if (jobs.length === 0) {
    section.classList.add('hidden');
    return;
  }

  section.classList.remove('hidden');

  container.innerHTML = jobs.map((job) => {
    const safeId = escapeHtml(job.uploadId);
    const safeName = escapeHtml(job.modelName);
    const pct = job.totalBytes > 0 ? Math.min(100, Math.round((job.uploadedBytes / job.totalBytes) * 100)) : 100;

    if (job.status === 'uploading' || job.status === 'finalizing') {
      const speedText = job.speedBps > 0 ? `${(job.speedBps / (1024 * 1024)).toFixed(1)} MB/s` : '';
      const remaining = Math.max(0, job.totalBytes - job.uploadedBytes);
      const etaText = job.speedBps > 1024 ? formatEta(remaining / job.speedBps) : '';
      const statusRight =
        job.status === 'finalizing'
          ? 'Finalizing...'
          : [speedText, etaText ? `ETA ${etaText}` : ''].filter(Boolean).join(' · ');

      return `
        <div class="p-4 bg-neutral-50 dark:bg-zinc-950/40 border border-neutral-200/70 dark:border-neutral-800/70 rounded-xl flex flex-col gap-2">
          <div class="flex justify-between items-center gap-2 min-w-0">
            <span class="font-semibold text-neutral-900 dark:text-neutral-100 text-sm truncate" title="${safeName}">${safeName}</span>
            <div class="flex items-center gap-1.5 shrink-0">
              <span class="text-xs font-bold text-indigo-600 dark:text-indigo-400">${pct}%</span>
              ${job.status === 'uploading' ? `<button type="button" data-upload-action="pause" data-upload-id="${safeId}" class="p-1 text-neutral-600 dark:text-neutral-300 hover:bg-neutral-200/70 dark:hover:bg-neutral-800 rounded-lg transition-colors" title="Pause upload" aria-label="Pause upload">${icons.pause}</button>` : ''}
              <button type="button" data-upload-action="cancel" data-upload-id="${safeId}" class="p-1 text-neutral-500 hover:text-rose-600 dark:text-neutral-400 dark:hover:text-rose-400 hover:bg-neutral-200/70 dark:hover:bg-neutral-800 rounded-lg transition-colors" title="Cancel upload" aria-label="Cancel upload">${icons.trash}</button>
            </div>
          </div>
          <div class="w-full h-1.5 bg-neutral-200 dark:bg-zinc-800 rounded-full overflow-hidden">
            <div class="h-full bg-gradient-to-r from-violet-600 to-indigo-600 rounded-full transition-all duration-200" style="width: ${pct}%"></div>
          </div>
          <div class="flex justify-between items-center gap-2 text-[11px] text-neutral-500 dark:text-neutral-400 font-medium flex-wrap">
            <span>${formatBytes(job.uploadedBytes)} / ${formatBytes(job.totalBytes)}</span>
            <span>${escapeHtml(statusRight)}</span>
          </div>
        </div>`;
    }

    if (job.status === 'paused') {
      return `
        <div class="p-4 bg-amber-50/60 dark:bg-amber-950/20 border border-amber-200/70 dark:border-amber-900/40 rounded-xl flex flex-col gap-2">
          <div class="flex justify-between items-center gap-2 min-w-0">
            <span class="font-semibold text-amber-900 dark:text-amber-200 text-sm truncate" title="${safeName}">${safeName}</span>
            <div class="flex items-center gap-1.5 shrink-0">
              <span class="text-xs font-bold text-amber-700 dark:text-amber-300">${pct}%</span>
              <button type="button" data-upload-action="resume" data-upload-id="${safeId}" class="inline-flex items-center gap-1 px-2 py-1 text-[11px] font-semibold text-amber-900 dark:text-amber-100 bg-amber-200/70 dark:bg-amber-900/50 hover:bg-amber-300/70 dark:hover:bg-amber-800/60 rounded-lg transition-colors" title="Resume upload">${icons.play}<span>Resume</span></button>
              <button type="button" data-upload-action="cancel" data-upload-id="${safeId}" class="p-1 text-amber-700 dark:text-amber-300 hover:bg-amber-200/60 dark:hover:bg-amber-900/40 rounded-lg transition-colors" title="Discard upload" aria-label="Discard upload">${icons.trash}</button>
            </div>
          </div>
          <div class="w-full h-1.5 bg-amber-200/70 dark:bg-amber-950/60 rounded-full overflow-hidden">
            <div class="h-full bg-amber-500 dark:bg-amber-400 rounded-full transition-all duration-200" style="width: ${pct}%"></div>
          </div>
          <div class="flex justify-between items-center gap-2 text-[11px] text-amber-800/80 dark:text-amber-300/80 font-medium flex-wrap">
            <span>${formatBytes(job.uploadedBytes)} / ${formatBytes(job.totalBytes)}</span>
            <span>Paused</span>
          </div>
        </div>`;
    }

    if (job.status === 'completed') {
      return `
        <div class="p-3.5 bg-emerald-50/60 dark:bg-emerald-950/20 border border-emerald-200/70 dark:border-emerald-900/40 rounded-xl flex items-center justify-between gap-3">
          <div class="min-w-0">
            <div class="font-semibold text-emerald-800 dark:text-emerald-300 text-sm truncate">${safeName}</div>
            <div class="text-[11px] text-emerald-700/80 dark:text-emerald-400/80">Upload complete (${formatBytes(job.totalBytes)})</div>
          </div>
          <button type="button" data-upload-action="dismiss" data-upload-id="${safeId}" class="p-1 text-emerald-700 dark:text-emerald-300 hover:bg-emerald-200/50 dark:hover:bg-emerald-900/40 rounded-lg" aria-label="Dismiss">${icons.close}</button>
        </div>`;
    }

    return `
      <div class="p-3.5 bg-rose-50/60 dark:bg-rose-950/20 border border-rose-200/70 dark:border-rose-900/40 rounded-xl flex items-center justify-between gap-3">
        <div class="min-w-0">
          <div class="font-semibold text-rose-800 dark:text-rose-300 text-sm truncate">${safeName}</div>
          <div class="text-[11px] text-rose-700/90 dark:text-rose-400/90 break-words">Failed: ${escapeHtml(job.error || 'Unknown error')}</div>
        </div>
        <div class="flex items-center gap-1.5 shrink-0">
          <button type="button" data-upload-action="resume" data-upload-id="${safeId}" class="inline-flex items-center gap-1 px-2 py-1 text-[11px] font-semibold text-rose-900 dark:text-rose-100 bg-rose-200/70 dark:bg-rose-900/50 hover:bg-rose-300/70 dark:hover:bg-rose-800/60 rounded-lg transition-colors" title="Retry upload">${icons.play}<span>Retry</span></button>
          <button type="button" data-upload-action="cancel" data-upload-id="${safeId}" class="p-1 text-rose-700 dark:text-rose-300 hover:bg-rose-200/50 dark:hover:bg-rose-900/40 rounded-lg transition-colors" title="Discard upload" aria-label="Discard">${icons.trash}</button>
        </div>
      </div>`;
  }).join('');
}

async function runUploadJob(job) {
  job.status = 'uploading';
  job.error = null;
  job.abortController = new AbortController();
  job.lastSpeedSample = { bytes: job.uploadedBytes, time: Date.now() };
  renderUploads();

  try {
    // Sync server-confirmed offsets when resuming
    const session = await getUploadSessionApi(job.uploadId);
    let syncedUploaded = 0;
    for (const item of job.fileItems) {
      const serverFile = session.files?.[item.fileId];
      item.offset = serverFile ? Number(serverFile.received_bytes || 0) : 0;
      syncedUploaded += item.offset;
    }
    job.uploadedBytes = syncedUploaded;
    job.lastSpeedSample = { bytes: job.uploadedBytes, time: Date.now() };
    renderUploads();

    for (const item of job.fileItems) {
      while (item.offset < item.file.size) {
        if (job.status !== 'uploading') return;

        const end = Math.min(item.offset + job.chunkSize, item.file.size);
        const chunkBlob = item.file.slice(item.offset, end);
        let uploaded = false;
        let lastErr = null;

        for (let attempt = 1; attempt <= MAX_CHUNK_RETRIES; attempt++) {
          try {
            const res = await uploadChunkApi(
              job.uploadId,
              item.fileId,
              item.offset,
              chunkBlob,
              job.abortController.signal
            );
            item.offset = Number(res.received_bytes);
            job.uploadedBytes = Number(res.uploaded_bytes);

            const now = Date.now();
            const dt = (now - job.lastSpeedSample.time) / 1000;
            const db = job.uploadedBytes - job.lastSpeedSample.bytes;
            if (dt >= 0.3 && db >= 0) {
              const instant = db / dt;
              job.speedBps = job.speedBps > 0 ? job.speedBps * 0.6 + instant * 0.4 : instant;
              job.lastSpeedSample = { bytes: job.uploadedBytes, time: now };
            }

            renderUploads();
            uploaded = true;
            break;
          } catch (err) {
            if (err.name === 'AbortError' || job.status !== 'uploading') {
              return;
            }
            lastErr = err;
            if (attempt < MAX_CHUNK_RETRIES) {
              await new Promise((r) => setTimeout(r, 800 * attempt));
            }
          }
        }

        if (!uploaded) {
          throw lastErr || new Error('Chunk upload failed');
        }
      }
    }

    job.status = 'finalizing';
    renderUploads();

    const completed = await completeUploadApi(job.uploadId);
    job.status = 'completed';
    job.uploadedBytes = job.totalBytes;
    job.speedBps = 0;
    renderUploads();

    showToast(
      `Uploaded "${completed.model}" (${completed.format.toUpperCase()}, ${completed.tokenizer_source} tokenizer)`,
      'success'
    );
    resetUploadForm();
    if (onUploadCompleteCallback) {
      await onUploadCompleteCallback();
    }
  } catch (err) {
    if (err.name === 'AbortError' || job.status === 'paused' || job.status === 'cancelled') {
      return;
    }
    job.status = 'failed';
    job.error = err.message || 'Upload failed';
    job.speedBps = 0;
    renderUploads();
    showToast(`Upload failed for "${job.modelName}": ${job.error}`, 'error');
  }
}

function resetUploadForm() {
  document.getElementById('uploadForm')?.reset();
  selectedWeightFile = null;
  handleSelectedWeightFile(null);
  updateTokenizerModeUi();
  updateCompanionVisionVisibility();
  updateTokenizerFilesSummary();
}

async function handleUploadSubmit(e) {
  e.preventDefault();

  if (!selectedWeightFile) {
    showToast('Please select a .rkllm or .gguf model file to upload', 'error');
    return;
  }

  const modelName = (document.getElementById('uploadModelName')?.value || '').trim();
  if (!modelName) {
    showToast('Please specify a local model name (alias)', 'error');
    return;
  }

  const isGguf = /\.gguf$/i.test(selectedWeightFile.name);
  const overwrite = Boolean(document.getElementById('uploadOverwrite')?.checked);
  const tokenizerMode = isGguf ? 'embedded' : (document.getElementById('uploadTokenizerMode')?.value || 'embedded');
  const hfRepo = tokenizerMode === 'hf' ? (document.getElementById('uploadHfRepo')?.value || '').trim() : '';
  const copyFrom = tokenizerMode === 'copy' ? (document.getElementById('uploadCopyTokenizerModel')?.value || '').trim() : '';
  const tokFiles = tokenizerMode === 'local' ? Array.from(document.getElementById('uploadTokenizerFiles')?.files || []) : [];

  if (tokenizerMode === 'hf' && !hfRepo) {
    showToast('Please enter a HuggingFace repository ID or switch tokenizer mode to Embedded', 'error');
    return;
  }
  if (tokenizerMode === 'local' && tokFiles.length === 0) {
    showToast('Please select local tokenizer files or switch tokenizer mode to Embedded', 'error');
    return;
  }
  if (tokenizerMode === 'copy' && !copyFrom) {
    showToast('Please pick an existing model to copy the tokenizer from', 'error');
    return;
  }

  const companionFiles = Array.from(document.getElementById('uploadCompanionFiles')?.files || []);
  const modelfileInput = document.getElementById('uploadModelfile');
  const customModelfile = modelfileInput?.files?.[0] || null;

  const fileItems = [{ role: 'weight', file: selectedWeightFile, filename: selectedWeightFile.name }];
  for (const cf of companionFiles) {
    const role = /\.rknn$/i.test(cf.name) ? 'encoder' : 'companion';
    const fname = cf.name.toLowerCase() === 'config.ini' ? 'config.ini' : cf.name;
    fileItems.push({ role, file: cf, filename: fname });
  }
  for (const tf of tokFiles) {
    fileItems.push({ role: 'tokenizer', file: tf, filename: tf.name });
  }
  if (customModelfile) {
    fileItems.push({ role: 'modelfile', file: customModelfile, filename: 'Modelfile' });
  }

  const modelfileOptions = {};
  const numCtx = document.getElementById('uploadNumCtx')?.value?.trim();
  const sysPrompt = document.getElementById('uploadSystemPrompt')?.value?.trim();
  const enableThinking = document.getElementById('uploadEnableThinking')?.checked;
  if (numCtx) modelfileOptions.num_ctx = Number(numCtx);
  if (sysPrompt) modelfileOptions.system = sysPrompt;
  if (enableThinking) modelfileOptions.enable_thinking = true;

  const visionMap = [
    ['uploadImageWidth', 'image_width'],
    ['uploadImageHeight', 'image_height'],
    ['uploadNImageTokens', 'n_image_tokens'],
    ['uploadImgStart', 'img_start'],
    ['uploadImgEnd', 'img_end'],
    ['uploadImgContent', 'img_content'],
    ['uploadAudioStart', 'audio_start'],
    ['uploadAudioEnd', 'audio_end'],
    ['uploadAudioContent', 'audio_content']
  ];
  for (const [id, key] of visionMap) {
    const val = document.getElementById(id)?.value?.trim();
    if (val) modelfileOptions[key] = val;
  }

  setUploadButtonBusy(true);

  try {
    const initPayload = {
      model_name: modelName,
      huggingface_path: hfRepo,
      copy_tokenizer_from: copyFrom,
      overwrite,
      chunk_size: DEFAULT_CHUNK_SIZE,
      modelfile_options: modelfileOptions,
      files: fileItems.map((item) => ({
        role: item.role,
        filename: item.filename,
        size: item.file.size
      }))
    };

    const session = await initUploadApi(initPayload);
    const totalBytes = fileItems.reduce((sum, item) => sum + item.file.size, 0);

    const job = {
      uploadId: session.upload_id,
      modelName: session.model_name,
      chunkSize: Number(session.chunk_size || DEFAULT_CHUNK_SIZE),
      totalBytes,
      uploadedBytes: 0,
      speedBps: 0,
      status: 'uploading',
      error: null,
      abortController: null,
      lastSpeedSample: { bytes: 0, time: Date.now() },
      fileItems: fileItems.map((item) => ({
        fileId: `${item.role}:${item.filename}`,
        file: item.file,
        offset: 0
      }))
    };

    uploadJobs.set(job.uploadId, job);
    renderUploads();
    showToast(`Uploading "${job.modelName}" (${formatBytes(totalBytes)})...`, 'info');
    await runUploadJob(job);
  } catch (err) {
    setUploadButtonBusy(false);
    showToast(`Could not start upload: ${err.message}`, 'error');
  }
}

export function initModelUploader({ onUploadComplete } = {}) {
  onUploadCompleteCallback = onUploadComplete || null;

  document.getElementById('sourceTabPull')?.addEventListener('click', () => switchSourceTab('pull'));
  document.getElementById('sourceTabUpload')?.addEventListener('click', () => switchSourceTab('upload'));

  const dropzone = document.getElementById('uploadDropzone');
  const fileInput = document.getElementById('uploadModelFile');

  dropzone?.addEventListener('click', () => fileInput?.click());
  fileInput?.addEventListener('change', () => {
    const f = fileInput.files?.[0] || null;
    handleSelectedWeightFile(f);
  });

  if (dropzone) {
    const setDragActive = (active) => {
      if (active) {
        dropzone.classList.add('border-indigo-500', 'bg-indigo-50/40', 'dark:bg-indigo-950/20');
      } else {
        dropzone.classList.remove('border-indigo-500', 'bg-indigo-50/40', 'dark:bg-indigo-950/20');
      }
    };

    dropzone.addEventListener('dragover', (e) => {
      e.preventDefault();
      setDragActive(true);
    });
    dropzone.addEventListener('dragleave', () => setDragActive(false));
    dropzone.addEventListener('drop', (e) => {
      e.preventDefault();
      setDragActive(false);
      const dropped = e.dataTransfer?.files?.[0] || null;
      if (dropped) {
        handleSelectedWeightFile(dropped);
      }
    });
  }

  document.getElementById('uploadTokenizerMode')?.addEventListener('change', updateTokenizerModeUi);
  document.getElementById('uploadCompanionFiles')?.addEventListener('change', updateCompanionVisionVisibility);
  document.getElementById('uploadTokenizerFiles')?.addEventListener('change', updateTokenizerFilesSummary);
  document.getElementById('uploadForm')?.addEventListener('submit', handleUploadSubmit);

  document.getElementById('uploadsList')?.addEventListener('click', async (e) => {
    const btn = e.target.closest('button[data-upload-action]');
    if (!btn) return;
    const action = btn.dataset.uploadAction;
    const uploadId = btn.dataset.uploadId;
    const job = uploadJobs.get(uploadId);
    if (!job) return;

    if (action === 'pause') {
      job.status = 'paused';
      job.speedBps = 0;
      job.abortController?.abort();
      renderUploads();
      showToast(`Paused upload for "${job.modelName}"`, 'info');
      return;
    }

    if (action === 'resume') {
      showToast(`Resuming upload for "${job.modelName}"...`, 'info');
      await runUploadJob(job);
      return;
    }

    if (action === 'cancel') {
      job.status = 'cancelled';
      job.abortController?.abort();
      try {
        await cancelUploadApi(uploadId);
      } catch {
        // Ignore if already removed on server
      }
      uploadJobs.delete(uploadId);
      renderUploads();
      showToast(`Cancelled upload for "${job.modelName}"`, 'info');
      return;
    }

    if (action === 'dismiss') {
      uploadJobs.delete(uploadId);
      renderUploads();
    }
  });

  updateTokenizerModeUi();
}
