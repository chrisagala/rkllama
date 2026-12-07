import {
  fetchVersion,
  fetchNpuStatus,
  getApiBase,
  setApiBase,
  resetApiBase
} from './api.js';
import { showToast } from './ui.js';

let npuTimer = null;
let npuInFlight = false;
let onEndpointChangedCallback = null;

function getLoadColorClass(percent) {
  if (percent >= 80) return 'bg-rose-500';
  if (percent >= 50) return 'bg-amber-500';
  return 'bg-emerald-500';
}

function getLoadTextClass(percent) {
  if (percent >= 80) return 'text-rose-600 dark:text-rose-400';
  if (percent >= 50) return 'text-amber-600 dark:text-amber-400';
  return 'text-neutral-800 dark:text-white';
}

export async function checkServerStatus() {
  const el = document.getElementById('serverStatus');
  const dot = el?.querySelector('.status-dot');
  const label = el?.querySelector('.status-label');
  const versionEl = document.getElementById('statVersion');

  try {
    const data = await fetchVersion(3000);
    if (el && label) {
      el.className = 'inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-medium border border-emerald-500/30 text-emerald-700 dark:text-emerald-300 bg-emerald-50/70 dark:bg-emerald-950/30 transition-all duration-300';
      if (dot) dot.className = 'status-dot w-1.5 h-1.5 rounded-full bg-emerald-500';
      label.textContent = `Online · v${data.version || '?'}`;
    }
    if (versionEl) versionEl.textContent = `v${data.version || '?'}`;
    return true;
  } catch {
    if (el && label) {
      el.className = 'inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-medium border border-rose-300 dark:border-rose-900/50 text-rose-600 dark:text-rose-400 bg-rose-50/70 dark:bg-rose-950/20 transition-all duration-300';
      if (dot) dot.className = 'status-dot w-1.5 h-1.5 rounded-full bg-rose-500 animate-pulse';
      label.textContent = 'Offline';
    }
    if (versionEl) versionEl.textContent = '—';
    return false;
  }
}

export async function pollNpuStatusOnce() {
  if (npuInFlight) return;
  npuInFlight = true;

  const loadEl = document.getElementById('statNpuLoad');
  const freqEl = document.getElementById('statNpuFreq');
  const tempEl = document.getElementById('statNpuTemp');
  const coresEl = document.getElementById('statNpuCores');
  const core0Bar = document.getElementById('npuCore0Bar');
  const core1Bar = document.getElementById('npuCore1Bar');
  const core2Bar = document.getElementById('npuCore2Bar');

  const ramUsageEl = document.getElementById('statRamUsage');
  const ramPctEl = document.getElementById('statRamPercent');
  const ramTotalEl = document.getElementById('statRamTotal');
  const ramBarEl = document.getElementById('statRamBar');

  const platformEl = document.getElementById('statPlatform');
  const governorEl = document.getElementById('statGovernor');

  try {
    const data = await fetchNpuStatus(4000);

    if (data.platform && platformEl) {
      platformEl.textContent = String(data.platform).toUpperCase();
    }
    if (governorEl) {
      const gov = data.governor && data.governor !== 'unknown' ? data.governor : '';
      governorEl.textContent = gov ? `Gov: ${gov}` : 'NPU Ready';
    }

    if (data.supported && data.load) {
      const c0 = Number(data.load.core0 || 0);
      const c1 = Number(data.load.core1 || 0);
      const c2 = Number(data.load.core2 || 0);
      const avg = Math.round((c0 + c1 + c2) / 3);

      if (loadEl) {
        loadEl.textContent = `${avg}%`;
        loadEl.className = `text-xl font-bold shrink-0 ${getLoadTextClass(avg)}`;
      }
      if (freqEl) {
        freqEl.textContent = data.frequency_hz
          ? `${(data.frequency_hz / 1e9).toFixed(1)} GHz`
          : '';
      }
      if (tempEl) {
        if (typeof data.temperature_c === 'number') {
          tempEl.textContent = `${data.temperature_c.toFixed(1)}°C`;
          tempEl.classList.remove('hidden');
        } else {
          tempEl.textContent = '';
          tempEl.classList.add('hidden');
        }
      }
      if (coresEl) {
        coresEl.textContent = `C0 ${c0}% · C1 ${c1}% · C2 ${c2}%`;
      }
      [
        [core0Bar, c0],
        [core1Bar, c1],
        [core2Bar, c2]
      ].forEach(([bar, val]) => {
        if (bar) {
          bar.style.width = `${Math.min(100, Math.max(0, val))}%`;
          bar.className = `h-full rounded-full transition-all duration-300 ${getLoadColorClass(val)}`;
        }
      });
    } else {
      if (loadEl) {
        loadEl.textContent = 'N/A';
        loadEl.className = 'text-xl font-bold text-neutral-500 dark:text-neutral-400 shrink-0';
      }
      if (freqEl) freqEl.textContent = '';
      if (tempEl) {
        if (typeof data.temperature_c === 'number') {
          tempEl.textContent = `${data.temperature_c.toFixed(1)}°C`;
          tempEl.classList.remove('hidden');
        } else {
          tempEl.textContent = '';
          tempEl.classList.add('hidden');
        }
      }
      if (coresEl) coresEl.textContent = 'NPU sysfs unavailable';
      [core0Bar, core1Bar, core2Bar].forEach((bar) => {
        if (bar) bar.style.width = '0%';
      });
    }

    if (data.ram && typeof data.ram.total === 'number') {
      const usedGB = (data.ram.used / (1024 ** 3)).toFixed(1);
      const totalGB = (data.ram.total / (1024 ** 3)).toFixed(1);
      const pct = Math.round(data.ram.percent || 0);

      if (ramUsageEl) ramUsageEl.textContent = `${usedGB} GB`;
      if (ramPctEl) ramPctEl.textContent = `${pct}%`;
      if (ramTotalEl) ramTotalEl.textContent = `of ${totalGB} GB`;
      if (ramBarEl) {
        ramBarEl.style.width = `${Math.min(100, Math.max(0, pct))}%`;
        ramBarEl.className = `h-full rounded-full transition-all duration-300 ${getLoadColorClass(pct)}`;
      }
    } else {
      if (ramUsageEl) ramUsageEl.textContent = '—';
      if (ramPctEl) ramPctEl.textContent = '';
      if (ramTotalEl) ramTotalEl.textContent = 'RAM unavailable';
      if (ramBarEl) ramBarEl.style.width = '0%';
    }
  } catch {
    if (loadEl) {
      loadEl.textContent = '—';
      loadEl.className = 'text-xl font-bold text-neutral-800 dark:text-white shrink-0';
    }
    if (freqEl) freqEl.textContent = '';
    if (tempEl) tempEl.classList.add('hidden');
    if (coresEl) coresEl.textContent = 'Telemetry offline';
    if (ramUsageEl) ramUsageEl.textContent = '—';
    if (ramPctEl) ramPctEl.textContent = '';
    if (ramTotalEl) ramTotalEl.textContent = 'Telemetry offline';
    if (ramBarEl) ramBarEl.style.width = '0%';
  } finally {
    npuInFlight = false;
  }
}

function scheduleNextNpuPoll() {
  clearTimeout(npuTimer);
  if (document.hidden) return;
  npuTimer = setTimeout(async () => {
    await pollNpuStatusOnce();
    scheduleNextNpuPoll();
  }, 3000);
}

export function startTelemetryPolling() {
  pollNpuStatusOnce().then(scheduleNextNpuPoll);

  document.addEventListener('visibilitychange', () => {
    if (document.hidden) {
      clearTimeout(npuTimer);
      npuTimer = null;
    } else {
      pollNpuStatusOnce().then(scheduleNextNpuPoll);
    }
  });
}

export function initApiSettingsPopover({ onEndpointChanged } = {}) {
  onEndpointChangedCallback = onEndpointChanged || null;
  const btn = document.getElementById('apiSettingsBtn');
  const popover = document.getElementById('apiSettingsPopover');
  const input = document.getElementById('apiBaseInput');
  const saveBtn = document.getElementById('apiSettingsSaveBtn');
  const resetBtn = document.getElementById('apiSettingsResetBtn');

  if (!btn || !popover || !input) return;

  const closePopover = () => popover.classList.add('hidden');

  btn.addEventListener('click', (e) => {
    e.stopPropagation();
    const isHidden = popover.classList.contains('hidden');
    if (isHidden) {
      input.value = getApiBase();
      popover.classList.remove('hidden');
      input.focus();
      input.select();
    } else {
      closePopover();
    }
  });

  document.addEventListener('click', (e) => {
    if (!popover.classList.contains('hidden') && !popover.contains(e.target) && e.target !== btn) {
      closePopover();
    }
  });

  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && !popover.classList.contains('hidden')) {
      closePopover();
    }
  });

  const applyEndpoint = async (newBase) => {
    const updated = setApiBase(newBase);
    input.value = updated;
    closePopover();
    const online = await checkServerStatus();
    if (online) {
      showToast(`Connected to ${updated}`, 'success');
    } else {
      showToast(`Saved endpoint ${updated} (server unreachable)`, 'error');
    }
    await pollNpuStatusOnce();
    if (onEndpointChangedCallback) onEndpointChangedCallback();
  };

  saveBtn?.addEventListener('click', () => {
    const val = input.value.trim();
    if (val && !/^https?:\/\//i.test(val)) {
      showToast('API URL must start with http:// or https://', 'error');
      return;
    }
    applyEndpoint(val);
  });

  input.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') {
      e.preventDefault();
      saveBtn?.click();
    }
  });

  resetBtn?.addEventListener('click', async () => {
    const def = resetApiBase();
    input.value = def;
    closePopover();
    showToast(`Reset API endpoint to ${def}`, 'info');
    await checkServerStatus();
    await pollNpuStatusOnce();
    if (onEndpointChangedCallback) onEndpointChangedCallback();
  });
}
