import { streamChatApi, abortInferenceApi, loadModelApi } from './api.js';
import { escapeHtml, icons, showToast, copyTextToClipboard } from './ui.js';
import { renderMessageHtml } from './markdown.js';

const STORAGE_KEY_HISTORY = 'rkllama_chat_history_v1';
const STORAGE_KEY_PARAMS = 'rkllama_chat_params_v1';

const DEFAULT_PARAMS = {
  system: '',
  enable_thinking: false,
  temperature: 0.7,
  top_p: 0.9,
  top_k: 40,
  repeat_penalty: 1.1,
  max_new_tokens: 2048,
  num_ctx: 4096,
  strip_thinking_history: true,
  context_overflow_strategy: 'trim'
};

let chatHistory = []; // [{ role: 'user'|'assistant', content: string, metrics?: object }]
let chatParams = { ...DEFAULT_PARAMS };
let runningModelContexts = new Map(); // modelName -> loaded context_length
let lastContextState = {
  usedTokens: 0,
  maxContextLen: null,
  trimmedMessages: 0,
  truncated: false
};
let isGenerating = false;
let chatAbortController = null;
let activeModelName = null;
let elapsedTimer = null;
let autoScrollPinned = true;
let isExpanded = false;
let onAfterGeneration = null;

function loadPersistedState() {
  try {
    const savedParams = JSON.parse(localStorage.getItem(STORAGE_KEY_PARAMS) || 'null');
    if (savedParams && typeof savedParams === 'object') {
      chatParams = { ...DEFAULT_PARAMS, ...savedParams };
    }
  } catch {
    chatParams = { ...DEFAULT_PARAMS };
  }

  try {
    const savedHistory = JSON.parse(localStorage.getItem(STORAGE_KEY_HISTORY) || 'null');
    if (Array.isArray(savedHistory)) {
      chatHistory = savedHistory.filter(
        (m) => m && (m.role === 'user' || m.role === 'assistant') && typeof m.content === 'string'
      );
    }
  } catch {
    chatHistory = [];
  }
}

function saveHistory() {
  try {
    localStorage.setItem(STORAGE_KEY_HISTORY, JSON.stringify(chatHistory.slice(-60)));
  } catch {
    // Ignore storage quota errors
  }
}

function saveParams() {
  try {
    localStorage.setItem(STORAGE_KEY_PARAMS, JSON.stringify(chatParams));
  } catch {
    // Ignore storage quota errors
  }
}

function syncParamsToDom() {
  const setVal = (id, val) => {
    const el = document.getElementById(id);
    if (el) el.value = String(val);
  };
  const setText = (id, val) => {
    const el = document.getElementById(id);
    if (el) el.textContent = String(val);
  };

  setVal('paramSystemPrompt', chatParams.system);
  const thinkToggle = document.getElementById('paramEnableThinking');
  if (thinkToggle) thinkToggle.checked = Boolean(chatParams.enable_thinking);

  setVal('paramTemperature', chatParams.temperature);
  setText('paramTemperatureVal', Number(chatParams.temperature).toFixed(2));
  setVal('paramTopP', chatParams.top_p);
  setText('paramTopPVal', Number(chatParams.top_p).toFixed(2));
  setVal('paramTopK', chatParams.top_k);
  setVal('paramRepeatPenalty', chatParams.repeat_penalty);
  setText('paramRepeatPenaltyVal', Number(chatParams.repeat_penalty).toFixed(2));
  setVal('paramMaxTokens', chatParams.max_new_tokens);
  setVal('paramNumCtx', chatParams.num_ctx);
  const stripToggle = document.getElementById('paramStripThinking');
  if (stripToggle) stripToggle.checked = chatParams.strip_thinking_history !== false;
  setVal('paramOverflowStrategy', chatParams.context_overflow_strategy || 'trim');
  updateLoadedCtxIndicator();
  updateContextMeter();
}

function readParamsFromDom() {
  const num = (id, fallback) => {
    const v = Number(document.getElementById(id)?.value);
    return Number.isFinite(v) ? v : fallback;
  };
  chatParams = {
    system: document.getElementById('paramSystemPrompt')?.value || '',
    enable_thinking: Boolean(document.getElementById('paramEnableThinking')?.checked),
    temperature: num('paramTemperature', DEFAULT_PARAMS.temperature),
    top_p: num('paramTopP', DEFAULT_PARAMS.top_p),
    top_k: Math.max(1, Math.round(num('paramTopK', DEFAULT_PARAMS.top_k))),
    repeat_penalty: num('paramRepeatPenalty', DEFAULT_PARAMS.repeat_penalty),
    max_new_tokens: Math.max(16, Math.round(num('paramMaxTokens', DEFAULT_PARAMS.max_new_tokens))),
    num_ctx: Math.max(256, Math.round(num('paramNumCtx', DEFAULT_PARAMS.num_ctx))),
    strip_thinking_history: document.getElementById('paramStripThinking')?.checked !== false,
    context_overflow_strategy: document.getElementById('paramOverflowStrategy')?.value || 'trim'
  };
  saveParams();
  updateLoadedCtxIndicator();
  updateContextMeter();
}

function getSelectedModelName() {
  return document.getElementById('chatModelSelect')?.value || '';
}

function updateLoadedCtxIndicator() {
  const badge = document.getElementById('loadedNumCtxBadge');
  const applyBtn = document.getElementById('applyNumCtxBtn');
  const modelName = getSelectedModelName();
  const loadedCtx = modelName ? runningModelContexts.get(modelName) : null;

  if (badge) {
    if (loadedCtx && loadedCtx > 0) {
      badge.textContent = `Loaded: ${loadedCtx.toLocaleString()}`;
      badge.classList.remove('hidden');
    } else {
      badge.classList.add('hidden');
    }
  }

  if (applyBtn) {
    if (loadedCtx && loadedCtx > 0 && Number(chatParams.num_ctx) !== Number(loadedCtx)) {
      applyBtn.classList.remove('hidden');
    } else {
      applyBtn.classList.add('hidden');
    }
  }
}

function deriveContextFromHistory() {
  for (let i = chatHistory.length - 1; i >= 0; i--) {
    const m = chatHistory[i]?.metrics;
    if (m && (m.prompt_eval_count || m.eval_count)) {
      return {
        usedTokens: Number(m.prompt_eval_count || 0) + Number(m.eval_count || 0),
        maxContextLen: m.context_length || null,
        trimmedMessages: Number(m.context_trimmed_messages || 0),
        truncated: Boolean(m.context_truncated)
      };
    }
  }
  return { usedTokens: 0, maxContextLen: null, trimmedMessages: 0, truncated: false };
}

function updateContextMeter() {
  const textEl = document.getElementById('chatContextText');
  const barEl = document.getElementById('chatContextBar');
  const noticeEl = document.getElementById('chatContextNotice');
  if (!textEl || !barEl) return;

  const modelName = getSelectedModelName();
  const loadedCtx = modelName ? runningModelContexts.get(modelName) : null;
  const maxCtx = Number(loadedCtx || lastContextState.maxContextLen || chatParams.num_ctx || 4096);
  const used = Math.max(0, Number(lastContextState.usedTokens || 0));
  const pct = maxCtx > 0 ? Math.min(100, Math.round((used / maxCtx) * 100)) : 0;

  textEl.textContent = `Context: ${used.toLocaleString()} / ${maxCtx.toLocaleString()} tok (${pct}%)`;
  barEl.style.width = `${pct}%`;

  barEl.classList.remove('bg-indigo-500', 'bg-amber-500', 'bg-rose-500');
  if (pct >= 90) {
    barEl.classList.add('bg-rose-500');
  } else if (pct >= 70) {
    barEl.classList.add('bg-amber-500');
  } else {
    barEl.classList.add('bg-indigo-500');
  }

  if (noticeEl) {
    const notices = [];
    if (lastContextState.trimmedMessages > 0) {
      notices.push(`Auto-trimmed ${lastContextState.trimmedMessages} older msg${lastContextState.trimmedMessages > 1 ? 's' : ''}`);
    }
    if (lastContextState.truncated) {
      notices.push('Input truncated to fit');
    }
    if (notices.length > 0) {
      noticeEl.textContent = notices.join(' · ');
      noticeEl.classList.remove('hidden');
    } else {
      noticeEl.classList.add('hidden');
    }
  }
}

async function handleApplyNumCtxReload() {
  const modelName = getSelectedModelName();
  const applyBtn = document.getElementById('applyNumCtxBtn');
  if (!modelName || !applyBtn) return;

  readParamsFromDom();
  const targetCtx = Number(chatParams.num_ctx);
  if (!Number.isFinite(targetCtx) || targetCtx < 256) {
    showToast('Context length must be at least 256 tokens', 'error');
    return;
  }

  applyBtn.disabled = true;
  const origText = applyBtn.textContent;
  applyBtn.textContent = 'Reloading...';
  try {
    await loadModelApi(modelName, { numCtx: targetCtx, forceReload: true });
    runningModelContexts.set(modelName, targetCtx);
    lastContextState.maxContextLen = targetCtx;
    showToast(`Reloaded "${modelName}" with ${targetCtx.toLocaleString()} context`, 'success');
    updateLoadedCtxIndicator();
    updateContextMeter();
    if (onAfterGeneration) {
      onAfterGeneration();
    }
  } catch (err) {
    showToast(`Failed to reload "${modelName}": ${err.message}`, 'error');
  } finally {
    applyBtn.disabled = false;
    applyBtn.textContent = origText;
  }
}

export function updateChatModelDropdown(models, runningNames = new Set(), runningModels = []) {
  const dropdown = document.getElementById('chatModelSelect');
  if (!dropdown) return;
  const previous = dropdown.value;

  runningModelContexts = new Map();
  if (Array.isArray(runningModels)) {
    for (const rm of runningModels) {
      if (rm && rm.name && rm.context_length) {
        runningModelContexts.set(rm.name, Number(rm.context_length));
      }
    }
  }

  const optionsHtml = [
    '<option value="" disabled>Select a model to chat...</option>',
    ...models.map((m) => {
      const safeName = escapeHtml(m.name);
      const fmt = escapeHtml((m.details?.format || 'rkllm').toUpperCase());
      const loadedCtx = runningModelContexts.get(m.name);
      const ctxTag = loadedCtx ? ` · ${loadedCtx >= 1024 && loadedCtx % 1024 === 0 ? `${loadedCtx / 1024}K` : loadedCtx} ctx` : '';
      const loadedTag = runningNames.has(m.name) ? ` · Loaded${ctxTag}` : '';
      return `<option value="${safeName}">${safeName} (${fmt}${loadedTag})</option>`;
    })
  ].join('');

  dropdown.innerHTML = optionsHtml;

  if (previous && models.some((m) => m.name === previous)) {
    dropdown.value = previous;
  } else if (runningNames.size > 0) {
    const firstRunning = models.find((m) => runningNames.has(m.name));
    if (firstRunning) dropdown.value = firstRunning.name;
    else dropdown.selectedIndex = 0;
  } else {
    dropdown.selectedIndex = 0;
  }

  updateLoadedCtxIndicator();
  updateContextMeter();
}

export function selectChatModel(modelName) {
  const dropdown = document.getElementById('chatModelSelect');
  if (dropdown) {
    dropdown.value = modelName;
  }
  updateLoadedCtxIndicator();
  updateContextMeter();
  document.getElementById('chatInput')?.focus();
  showToast(`Model "${modelName}" selected`, 'info');
}

function isNearBottom(el) {
  return el.scrollHeight - el.scrollTop - el.clientHeight < 70;
}

function scrollToBottomIfPinned(force = false) {
  const container = document.getElementById('chatMessages');
  if (!container) return;
  if (force || autoScrollPinned) {
    container.scrollTop = container.scrollHeight;
    updateScrollButtonVisibility();
  }
}

function updateScrollButtonVisibility() {
  const container = document.getElementById('chatMessages');
  const btn = document.getElementById('chatScrollBottomBtn');
  if (!container || !btn) return;
  if (isNearBottom(container)) {
    btn.classList.add('hidden');
  } else {
    btn.classList.remove('hidden');
  }
}

function buildMetricsHtml(metrics) {
  if (!metrics) return '';
  let evalSeconds = null;
  if (metrics.eval_duration && metrics.eval_duration > 0) {
    // RKLLM C++ perf stats report generate_time in ms (<1e6), while Ollama/GGUF reports ns (>=1e6)
    evalSeconds = metrics.eval_duration >= 1e6
      ? metrics.eval_duration / 1e9
      : metrics.eval_duration / 1e3;
  }
  const tokPerSec =
    evalSeconds && evalSeconds > 0 && metrics.eval_count
      ? (metrics.eval_count / evalSeconds).toFixed(1)
      : '—';
  const totalSec =
    metrics.total_duration && metrics.total_duration > 0
      ? (metrics.total_duration / 1e9).toFixed(2)
      : '—';
  const loadSec =
    metrics.load_duration && metrics.load_duration > 5e7
      ? `${(metrics.load_duration / 1e9).toFixed(2)}s`
      : null;
  const promptTokens =
    metrics.prompt_eval_count !== undefined && metrics.prompt_eval_count !== null
      ? String(metrics.prompt_eval_count)
      : '—';
  const genTokens =
    metrics.eval_count !== undefined && metrics.eval_count !== null
      ? String(metrics.eval_count)
      : '—';

  return `
    <div class="mt-3 pt-2 border-t border-neutral-200/70 dark:border-neutral-800/70 flex flex-wrap gap-x-3.5 gap-y-1 text-[10px] font-medium text-neutral-500 dark:text-neutral-400">
      <span>Generated: <strong class="text-neutral-700 dark:text-neutral-200">${escapeHtml(genTokens)} tok</strong></span>
      <span>Prompt: <strong class="text-neutral-700 dark:text-neutral-200">${escapeHtml(promptTokens)} tok</strong></span>
      <span>Speed: <strong class="text-neutral-700 dark:text-neutral-200">${escapeHtml(tokPerSec)} t/s</strong></span>
      ${loadSec ? `<span>Load: <strong class="text-neutral-700 dark:text-neutral-200">${escapeHtml(loadSec)}</strong></span>` : ''}
      <span>Total: <strong class="text-neutral-700 dark:text-neutral-200">${escapeHtml(totalSec)}s</strong></span>
    </div>`;
}

function buildMessageActionsHtml(role, index, isLastAssistant) {
  const regenerateBtn = isLastAssistant
    ? `<button type="button" data-action="regenerate" class="inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-[11px] text-neutral-500 hover:text-neutral-900 dark:text-neutral-400 dark:hover:text-white hover:bg-neutral-200/60 dark:hover:bg-zinc-800 transition-colors" title="Regenerate response">${icons.refresh}<span>Regenerate</span></button>`
    : '';
  return `
    <div class="flex items-center gap-1 mt-1 ${role === 'user' ? 'justify-end' : 'justify-start'} opacity-70 hover:opacity-100 transition-opacity">
      <button type="button" data-action="copy-msg" data-index="${index}" class="inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-[11px] text-neutral-500 hover:text-neutral-900 dark:text-neutral-400 dark:hover:text-white hover:bg-neutral-200/60 dark:hover:bg-zinc-800 transition-colors" title="Copy message">${icons.copy}<span>Copy</span></button>
      ${regenerateBtn}
    </div>`;
}

function renderEmptyStateHtml() {
  return `
    <div class="flex-1 flex flex-col items-center justify-center text-center p-8 text-neutral-400 dark:text-neutral-500" id="chatEmptyState">
      <div class="w-10 h-10 mb-2 flex items-center justify-center text-neutral-400 dark:text-neutral-500">
        <svg xmlns="http://www.w3.org/2000/svg" width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>
      </div>
      <div class="font-semibold text-neutral-700 dark:text-neutral-300 text-sm">Model Playground</div>
      <div class="text-xs mt-1 max-w-xs mx-auto leading-relaxed">Select a model and start chatting to test NPU inference directly. Supports Markdown, code copy, and collapsible reasoning blocks.</div>
    </div>`;
}

function renderFullChatHistory() {
  const container = document.getElementById('chatMessages');
  if (!container) return;

  if (chatHistory.length === 0) {
    container.innerHTML = renderEmptyStateHtml();
    return;
  }

  container.innerHTML = '';
  const lastAssistantIdx = (() => {
    for (let i = chatHistory.length - 1; i >= 0; i--) {
      if (chatHistory[i].role === 'assistant') return i;
    }
    return -1;
  })();

  chatHistory.forEach((msg, idx) => {
    appendChatMessageElement(msg.role, msg.content, {
      metrics: msg.metrics || null,
      historyIndex: idx,
      isLastAssistant: idx === lastAssistantIdx && !isGenerating
    });
  });

  scrollToBottomIfPinned(true);
}

function appendChatMessageElement(role, content, { isLoading = false, metrics = null, historyIndex = -1, isLastAssistant = false } = {}) {
  const container = document.getElementById('chatMessages');
  if (!container) return null;

  document.getElementById('chatEmptyState')?.remove();

  const msgId = `msg-${Date.now()}-${Math.random().toString(36).slice(2, 9)}`;
  const isUser = role === 'user';

  const wrapper = document.createElement('div');
  wrapper.className = `flex gap-3 max-w-[90%] min-w-0 ${isUser ? 'self-end flex-row-reverse' : 'self-start'}`;
  wrapper.id = msgId;

  const avatar = document.createElement('div');
  avatar.className = 'w-7 h-7 rounded-full border border-neutral-200 dark:border-neutral-800 flex items-center justify-center shrink-0 bg-white dark:bg-zinc-900 text-neutral-500 dark:text-neutral-400 mt-0.5';
  avatar.innerHTML = isUser ? icons.user : icons.sparkles;

  const col = document.createElement('div');
  col.className = 'flex flex-col min-w-0 flex-1';

  const bubble = document.createElement('div');
  bubble.className = isUser
    ? 'user-bubble p-3.5 rounded-2xl text-sm leading-relaxed min-w-0 bg-neutral-900 text-white dark:bg-white dark:text-neutral-950 rounded-tr-none shadow-sm font-medium'
    : 'assistant-bubble p-3.5 rounded-2xl text-sm leading-relaxed min-w-0 bg-neutral-50 dark:bg-zinc-950 border border-neutral-200/70 dark:border-neutral-800/70 text-neutral-800 dark:text-neutral-200 rounded-tl-none shadow-sm';
  bubble.dataset.role = 'bubble';

  if (isLoading) {
    bubble.innerHTML = `
      <div class="flex items-center gap-2 text-neutral-500 dark:text-neutral-400">
        ${icons.spinner}
        <span class="text-xs font-medium">Loading model / thinking... <span data-role="elapsed">0.0s</span></span>
      </div>`;
  } else {
    bubble.innerHTML = renderMessageHtml(content) + (metrics ? buildMetricsHtml(metrics) : '');
  }

  col.appendChild(bubble);

  if (!isLoading && historyIndex >= 0) {
    const actionsHolder = document.createElement('div');
    actionsHolder.dataset.role = 'actions';
    actionsHolder.innerHTML = buildMessageActionsHtml(role, historyIndex, isLastAssistant);
    col.appendChild(actionsHolder);
  }

  wrapper.appendChild(avatar);
  wrapper.appendChild(col);
  container.appendChild(wrapper);

  scrollToBottomIfPinned();
  return msgId;
}

function updateAssistantBubble(msgId, content, { isStreaming = false, metrics = null, historyIndex = -1, isLastAssistant = false } = {}) {
  const wrapper = document.getElementById(msgId);
  if (!wrapper) return;
  const bubble = wrapper.querySelector('[data-role="bubble"]');
  if (!bubble) return;

  bubble.innerHTML = renderMessageHtml(content, { isStreaming }) + (metrics ? buildMetricsHtml(metrics) : '');

  if (!isStreaming && historyIndex >= 0) {
    let actionsHolder = wrapper.querySelector('[data-role="actions"]');
    if (!actionsHolder) {
      actionsHolder = document.createElement('div');
      actionsHolder.dataset.role = 'actions';
      bubble.parentElement.appendChild(actionsHolder);
    }
    actionsHolder.innerHTML = buildMessageActionsHtml('assistant', historyIndex, isLastAssistant);
  }

  scrollToBottomIfPinned();
}

function updateAssistantError(msgId, errorText) {
  const wrapper = document.getElementById(msgId);
  if (!wrapper) return;
  const bubble = wrapper.querySelector('[data-role="bubble"]');
  if (!bubble) return;

  bubble.innerHTML = `
    <div class="text-rose-600 dark:text-rose-400 font-medium flex items-start gap-2 text-xs">
      ${icons.warning}
      <span>${escapeHtml(errorText)}</span>
    </div>`;
  scrollToBottomIfPinned(true);
}

function setSubmitButtonState(generating) {
  const container = document.getElementById('chatSubmitBtnContainer');
  if (!container) return;

  if (generating) {
    container.innerHTML = `
      <button type="button" id="chatStopBtn" class="px-4 py-2.5 bg-rose-600 hover:bg-rose-700 dark:bg-rose-600 dark:hover:bg-rose-500 text-white rounded-xl flex items-center justify-center transition-all duration-150 active:scale-95 shadow-sm font-semibold gap-1.5 shrink-0 text-sm">
        ${icons.stop}
        <span>Stop</span>
      </button>`;
    document.getElementById('chatStopBtn')?.addEventListener('click', abortChatGeneration);
  } else {
    container.innerHTML = `
      <button type="submit" class="px-4 py-2.5 bg-neutral-900 dark:bg-white hover:bg-neutral-800 dark:hover:bg-neutral-100 text-white dark:text-neutral-950 rounded-xl flex items-center justify-center transition-all duration-150 active:scale-95 shadow-sm font-semibold shrink-0 text-sm">
        Send
      </button>`;
  }
}

function stopElapsedTimer() {
  if (elapsedTimer) {
    clearInterval(elapsedTimer);
    elapsedTimer = null;
  }
}

export async function abortChatGeneration() {
  if (!isGenerating) return;
  const modelToAbort = activeModelName;
  if (chatAbortController) {
    chatAbortController.abort();
    chatAbortController = null;
  }
  // Explicitly signal server to abort NPU inference immediately (even mid-prefill)
  if (modelToAbort) {
    abortInferenceApi(modelToAbort);
  }
  showToast('Stopping generation...', 'info');
}

function autoResizeTextarea(el) {
  if (!el) return;
  el.style.height = 'auto';
  el.style.height = `${Math.min(el.scrollHeight, 160)}px`;
}

async function runGeneration(modelName, { userText = null, isRegenerate = false } = {}) {
  if (isGenerating) return;

  const chatInput = document.getElementById('chatInput');
  let pushedUserTurn = false;

  if (!isRegenerate) {
    chatHistory.push({ role: 'user', content: userText });
    pushedUserTurn = true;
    saveHistory();
    renderFullChatHistory();
    if (chatInput) {
      chatInput.value = '';
      autoResizeTextarea(chatInput);
    }
  } else {
    renderFullChatHistory();
  }

  autoScrollPinned = true;
  const assistantMsgId = appendChatMessageElement('assistant', '', { isLoading: true });

  isGenerating = true;
  activeModelName = modelName;
  chatAbortController = new AbortController();
  setSubmitButtonState(true);

  const startedAt = performance.now();
  stopElapsedTimer();
  elapsedTimer = setInterval(() => {
    const el = document.getElementById(assistantMsgId)?.querySelector('[data-role="elapsed"]');
    if (el) {
      el.textContent = `${((performance.now() - startedAt) / 1000).toFixed(1)}s`;
    }
  }, 100);

  let assistantText = '';
  let hasStarted = false;
  let finalMetrics = null;
  let succeeded = false;

  const apiMessages = chatHistory.map(({ role, content }) => ({ role, content }));
  const payload = {
    model: modelName,
    messages: apiMessages,
    stream: true,
    enable_thinking: Boolean(chatParams.enable_thinking),
    options: {
      temperature: chatParams.temperature,
      top_p: chatParams.top_p,
      top_k: chatParams.top_k,
      repeat_penalty: chatParams.repeat_penalty,
      max_new_tokens: chatParams.max_new_tokens,
      num_ctx: chatParams.num_ctx,
      strip_thinking_history: chatParams.strip_thinking_history !== false,
      context_overflow_strategy: chatParams.context_overflow_strategy || 'trim'
    }
  };
  if (chatParams.system && chatParams.system.trim()) {
    payload.system = chatParams.system.trim();
  }

  try {
    const res = await streamChatApi(payload, chatAbortController.signal);

    if (!res.ok) {
      let errMsg = `Request failed (HTTP ${res.status})`;
      try {
        const errData = await res.json();
        errMsg = errData.error || errData.message || errMsg;
      } catch {
        // fallback to status message
      }
      stopElapsedTimer();
      updateAssistantError(assistantMsgId, errMsg);
      if (pushedUserTurn) {
        const failedTurn = chatHistory.pop();
        saveHistory();
        if (chatInput && failedTurn) {
          chatInput.value = failedTurn.content;
          autoResizeTextarea(chatInput);
        }
      }
      return;
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n');
      buffer = lines.pop() || '';

      for (const line of lines) {
        if (!line.trim()) continue;
        try {
          const data = JSON.parse(line);
          if (data.error) {
            stopElapsedTimer();
            updateAssistantError(assistantMsgId, typeof data.error === 'string' ? data.error : (data.error.message || 'Inference error'));
            return;
          }
          if (data.message && data.message.content) {
            if (!hasStarted) {
              hasStarted = true;
              stopElapsedTimer();
            }
            assistantText += data.message.content;
            updateAssistantBubble(assistantMsgId, assistantText, { isStreaming: true });
          }
          if (data.done) {
            finalMetrics = {
              total_duration: data.total_duration,
              load_duration: data.load_duration,
              prompt_eval_count: data.prompt_eval_count,
              prompt_eval_duration: data.prompt_eval_duration,
              eval_count: data.eval_count,
              eval_duration: data.eval_duration,
              context_length: data.context_length,
              context_trimmed_messages: data.context_trimmed_messages || 0,
              context_truncated: Boolean(data.context_truncated)
            };
          }
        } catch (parseErr) {
          console.error('Error parsing chat stream line:', parseErr);
        }
      }
    }

    // Flush any remaining buffered JSON line
    if (buffer.trim()) {
      try {
        const data = JSON.parse(buffer);
        if (data.message?.content) {
          assistantText += data.message.content;
        }
        if (data.done) {
          finalMetrics = {
            total_duration: data.total_duration,
            load_duration: data.load_duration,
            prompt_eval_count: data.prompt_eval_count,
            prompt_eval_duration: data.prompt_eval_duration,
            eval_count: data.eval_count,
            eval_duration: data.eval_duration,
            context_length: data.context_length,
            context_trimmed_messages: data.context_trimmed_messages || 0,
            context_truncated: Boolean(data.context_truncated)
          };
        }
      } catch {
        // ignore trailing partial chunk
      }
    }

    succeeded = true;
    if (finalMetrics) {
      lastContextState = {
        usedTokens: Number(finalMetrics.prompt_eval_count || 0) + Number(finalMetrics.eval_count || 0),
        maxContextLen: finalMetrics.context_length || runningModelContexts.get(modelName) || chatParams.num_ctx,
        trimmedMessages: Number(finalMetrics.context_trimmed_messages || 0),
        truncated: Boolean(finalMetrics.context_truncated)
      };
      updateContextMeter();
      if (lastContextState.trimmedMessages > 0) {
        showToast(
          `Trimmed ${lastContextState.trimmedMessages} older message${lastContextState.trimmedMessages > 1 ? 's' : ''} to fit context`,
          'info'
        );
      }
    }
    if (assistantText) {
      chatHistory.push({
        role: 'assistant',
        content: assistantText,
        metrics: finalMetrics
      });
      saveHistory();
    }
  } catch (err) {
    stopElapsedTimer();
    if (err.name === 'AbortError') {
      if (assistantText.trim()) {
        chatHistory.push({ role: 'assistant', content: assistantText });
        saveHistory();
        succeeded = true;
      } else {
        updateAssistantBubble(assistantMsgId, '*(Generation stopped)*', { isStreaming: false });
      }
    } else {
      updateAssistantError(assistantMsgId, `Connection error: ${err.message}`);
      if (pushedUserTurn) {
        const failedTurn = chatHistory.pop();
        saveHistory();
        if (chatInput && failedTurn) {
          chatInput.value = failedTurn.content;
          autoResizeTextarea(chatInput);
        }
      }
    }
  } finally {
    stopElapsedTimer();
    isGenerating = false;
    activeModelName = null;
    chatAbortController = null;
    setSubmitButtonState(false);

    if (succeeded) {
      renderFullChatHistory();
    }
    if (onAfterGeneration) {
      onAfterGeneration();
    }
  }
}

async function handleChatSubmit(e) {
  if (e) e.preventDefault();
  if (isGenerating) return;

  const select = document.getElementById('chatModelSelect');
  const chatInput = document.getElementById('chatInput');
  const modelName = select?.value || '';
  const text = (chatInput?.value || '').trim();

  if (!modelName) {
    showToast('Please select a model to chat with', 'error');
    select?.focus();
    return;
  }
  if (!text) return;

  await runGeneration(modelName, { userText: text });
}

async function handleRegenerate() {
  if (isGenerating || chatHistory.length === 0) return;
  const select = document.getElementById('chatModelSelect');
  const modelName = select?.value || '';
  if (!modelName) {
    showToast('Please select a model first', 'error');
    return;
  }

  // Remove the trailing assistant reply and re-run on the existing user prompt
  if (chatHistory[chatHistory.length - 1].role === 'assistant') {
    chatHistory.pop();
    saveHistory();
  }
  if (chatHistory.length === 0 || chatHistory[chatHistory.length - 1].role !== 'user') {
    return;
  }
  await runGeneration(modelName, { isRegenerate: true });
}

function clearChat() {
  if (isGenerating) {
    abortChatGeneration();
  }
  chatHistory = [];
  lastContextState = { usedTokens: 0, maxContextLen: null, trimmedMessages: 0, truncated: false };
  saveHistory();
  renderFullChatHistory();
  updateContextMeter();
  showToast('Chat playground cleared', 'info');
}

function exportChatMarkdown() {
  if (chatHistory.length === 0) {
    showToast('No messages to export', 'info');
    return;
  }
  const model = document.getElementById('chatModelSelect')?.value || 'rkllama';
  const lines = [
    `# RKLLama Chat Export (${model})`,
    `_Exported ${new Date().toLocaleString()}_`,
    ''
  ];
  for (const msg of chatHistory) {
    lines.push(`## ${msg.role === 'user' ? 'User' : 'Assistant'}`);
    lines.push('');
    lines.push(msg.content);
    lines.push('');
  }
  const blob = new Blob([lines.join('\n')], { type: 'text/markdown;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `rkllama-chat-${Date.now()}.md`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
  showToast('Chat exported as Markdown', 'success');
}

function toggleExpandPlayground() {
  const leftPane = document.getElementById('leftPane');
  const rightPane = document.getElementById('rightPane');
  const expandBtn = document.getElementById('chatExpandBtn');
  if (!leftPane || !rightPane) return;

  isExpanded = !isExpanded;
  if (isExpanded) {
    leftPane.classList.add('hidden');
    rightPane.classList.remove('lg:col-span-7');
    rightPane.classList.add('lg:col-span-12');
    if (expandBtn) expandBtn.querySelector('span').textContent = 'Split View';
  } else {
    leftPane.classList.remove('hidden');
    rightPane.classList.remove('lg:col-span-12');
    rightPane.classList.add('lg:col-span-7');
    if (expandBtn) expandBtn.querySelector('span').textContent = 'Expand';
  }
}

export function resetExpandedLayoutIfNeeded() {
  if (isExpanded) {
    toggleExpandPlayground();
  }
}

export function initChatPlayground({ onGenerationComplete } = {}) {
  onAfterGeneration = onGenerationComplete || null;
  loadPersistedState();
  lastContextState = deriveContextFromHistory();
  syncParamsToDom();
  renderFullChatHistory();

  // Form submit & auto-resize textarea
  const chatForm = document.getElementById('chatForm');
  const chatInput = document.getElementById('chatInput');
  chatForm?.addEventListener('submit', handleChatSubmit);

  chatInput?.addEventListener('input', () => autoResizeTextarea(chatInput));
  chatInput?.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      if (!isGenerating) {
        chatForm?.dispatchEvent(new Event('submit', { cancelable: true, bubbles: true }));
      }
    } else if (e.key === 'Escape' && isGenerating) {
      abortChatGeneration();
    }
  });

  // Smart auto-scroll tracking
  const messagesEl = document.getElementById('chatMessages');
  messagesEl?.addEventListener('scroll', () => {
    autoScrollPinned = isNearBottom(messagesEl);
    updateScrollButtonVisibility();
  });

  document.getElementById('chatScrollBottomBtn')?.addEventListener('click', () => {
    autoScrollPinned = true;
    scrollToBottomIfPinned(true);
  });

  // Delegated clicks inside chat messages (copy code block, copy message, regenerate)
  messagesEl?.addEventListener('click', async (e) => {
    const btn = e.target.closest('button[data-action]');
    if (!btn) return;

    const action = btn.dataset.action;
    if (action === 'copy-code') {
      const codeEl = btn.closest('div')?.parentElement?.querySelector('pre code');
      if (!codeEl) return;
      try {
        await copyTextToClipboard(codeEl.textContent || '');
        const original = btn.innerHTML;
        btn.innerHTML = `${icons.check}<span>Copied</span>`;
        setTimeout(() => { btn.innerHTML = original; }, 1500);
      } catch {
        showToast('Failed to copy code', 'error');
      }
    } else if (action === 'copy-msg') {
      const idx = Number(btn.dataset.index);
      const msg = chatHistory[idx];
      if (!msg) return;
      try {
        await copyTextToClipboard(msg.content);
        showToast('Message copied to clipboard', 'success');
      } catch {
        showToast('Failed to copy message', 'error');
      }
    } else if (action === 'regenerate') {
      handleRegenerate();
    }
  });

  // Header toolbar controls
  document.getElementById('chatClearBtn')?.addEventListener('click', clearChat);
  document.getElementById('chatExportBtn')?.addEventListener('click', exportChatMarkdown);
  document.getElementById('chatExpandBtn')?.addEventListener('click', toggleExpandPlayground);

  const settingsToggleBtn = document.getElementById('chatSettingsToggleBtn');
  const settingsPanel = document.getElementById('chatSettingsPanel');
  settingsToggleBtn?.addEventListener('click', () => {
    settingsPanel?.classList.toggle('hidden');
  });

  // Parameter inputs sync
  const bindRange = (inputId, valId) => {
    const el = document.getElementById(inputId);
    const valEl = document.getElementById(valId);
    el?.addEventListener('input', () => {
      if (valEl) valEl.textContent = Number(el.value).toFixed(2);
      readParamsFromDom();
    });
  };
  bindRange('paramTemperature', 'paramTemperatureVal');
  bindRange('paramTopP', 'paramTopPVal');
  bindRange('paramRepeatPenalty', 'paramRepeatPenaltyVal');

  ['paramSystemPrompt', 'paramEnableThinking', 'paramTopK', 'paramMaxTokens', 'paramNumCtx', 'paramStripThinking', 'paramOverflowStrategy'].forEach((id) => {
    document.getElementById(id)?.addEventListener('change', readParamsFromDom);
  });
  document.getElementById('paramNumCtx')?.addEventListener('input', readParamsFromDom);
  document.getElementById('chatModelSelect')?.addEventListener('change', () => {
    updateLoadedCtxIndicator();
    updateContextMeter();
  });
  document.getElementById('applyNumCtxBtn')?.addEventListener('click', handleApplyNumCtxReload);

  document.getElementById('chatParamsResetBtn')?.addEventListener('click', () => {
    chatParams = { ...DEFAULT_PARAMS };
    saveParams();
    syncParamsToDom();
    showToast('Chat parameters reset to defaults', 'info');
  });
}
