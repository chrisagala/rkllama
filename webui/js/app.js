import { toggleTheme, initModals } from './ui.js';
import { startTelemetryPolling, initApiSettingsPopover } from './telemetry.js';
import { initModelsManager, refreshAll } from './models.js';
import { initModelUploader, updateUploadExistingModels } from './upload.js';
import {
  initChatPlayground,
  updateChatModelDropdown,
  selectChatModel,
  resetExpandedLayoutIfNeeded
} from './chat.js';

function switchTab(tab) {
  const tabBtnModels = document.getElementById('tabBtnModels');
  const tabBtnChat = document.getElementById('tabBtnChat');
  const tabContentModels = document.getElementById('tabContentModels');
  const tabContentChat = document.getElementById('tabContentChat');

  const activeCls =
    'px-4 py-2 text-sm font-semibold border-b-2 border-indigo-600 dark:border-indigo-400 text-neutral-900 dark:text-white transition-all duration-200 active:scale-[0.98] flex items-center gap-2';
  const inactiveCls =
    'px-4 py-2 text-sm font-semibold border-b-2 border-transparent text-neutral-500 hover:text-neutral-900 dark:hover:text-white transition-all duration-200 active:scale-[0.98] flex items-center gap-2';

  if (tab === 'chat') {
    if (tabBtnChat) tabBtnChat.className = activeCls;
    if (tabBtnModels) tabBtnModels.className = inactiveCls;
    tabContentChat?.classList.remove('hidden');
    tabContentChat?.classList.add('flex');
    tabContentModels?.classList.add('hidden');
    if (window.location.hash !== '#chat') {
      history.replaceState(null, '', '#chat');
    }
  } else {
    resetExpandedLayoutIfNeeded();
    if (tabBtnModels) tabBtnModels.className = activeCls;
    if (tabBtnChat) tabBtnChat.className = inactiveCls;
    tabContentModels?.classList.remove('hidden');
    tabContentChat?.classList.add('hidden');
    tabContentChat?.classList.remove('flex');
    if (window.location.hash === '#chat') {
      history.replaceState(null, '', '#models');
    }
  }
}

function bootstrap() {
  // Theme toggle
  document.getElementById('themeToggleBtn')?.addEventListener('click', toggleTheme);

  // Tab navigation
  document.getElementById('tabBtnModels')?.addEventListener('click', () => switchTab('models'));
  document.getElementById('tabBtnChat')?.addEventListener('click', () => switchTab('chat'));

  // Accessible modals
  initModals();

  // API settings popover
  initApiSettingsPopover({
    onEndpointChanged: () => refreshAll()
  });

  // Chat Playground
  initChatPlayground({
    onGenerationComplete: () => refreshAll()
  });

  // Models Manager & Pull panel
  initModelsManager({
    onChatModel: (modelName) => {
      switchTab('chat');
      selectChatModel(modelName);
    },
    onModelsUpdated: (models, runningNames, runningModels) => {
      updateChatModelDropdown(models, runningNames, runningModels);
      updateUploadExistingModels(models);
    }
  });

  // Custom Local Model Uploader
  initModelUploader({
    onUploadComplete: () => refreshAll()
  });

  // Live NPU / RAM / Thermal telemetry
  startTelemetryPolling();

  // Restore active tab from hash if present
  if (window.location.hash === '#chat') {
    switchTab('chat');
  }
}

document.addEventListener('DOMContentLoaded', bootstrap);
