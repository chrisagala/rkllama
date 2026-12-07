import { escapeHtml, icons } from './ui.js';

/**
 * Split text into segments of normal markdown and <think>...</think> reasoning blocks.
 * Handles unclosed <think> blocks gracefully during live streaming.
 */
function splitThinkingSegments(raw) {
  const segments = [];
  const lower = raw.toLowerCase();
  let cursor = 0;

  while (cursor < raw.length) {
    const startIdx = lower.indexOf('<think>', cursor);
    if (startIdx === -1) {
      const rest = raw.slice(cursor);
      if (rest) segments.push({ type: 'text', content: rest });
      break;
    }

    if (startIdx > cursor) {
      segments.push({ type: 'text', content: raw.slice(cursor, startIdx) });
    }

    const contentStart = startIdx + '<think>'.length;
    const endIdx = lower.indexOf('</think>', contentStart);
    if (endIdx === -1) {
      // Unclosed thinking block (still streaming)
      segments.push({
        type: 'think',
        content: raw.slice(contentStart),
        closed: false
      });
      break;
    } else {
      segments.push({
        type: 'think',
        content: raw.slice(contentStart, endIdx),
        closed: true
      });
      cursor = endIdx + '</think>'.length;
    }
  }

  return segments;
}

/**
 * Render inline markdown on already HTML-escaped text.
 */
function renderInline(escaped) {
  const inlineCodeTokens = [];
  let text = escaped.replace(/`([^`\n]+)`/g, (_, code) => {
    const idx = inlineCodeTokens.length;
    inlineCodeTokens.push(`<code class="inline-code">${code}</code>`);
    return `\u0000IC${idx}\u0000`;
  });

  // Safe http(s) links: [label](https://...)
  text = text.replace(
    /\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g,
    '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>'
  );

  // Bold + italic, bold, italic, strikethrough
  text = text.replace(/\*\*\*(.+?)\*\*\*/g, '<strong><em>$1</em></strong>');
  text = text.replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>');
  text = text.replace(/__(.+?)__/g, '<strong>$1</strong>');
  text = text.replace(/(^|[\s(])\*([^*\n]+)\*(?=[\s).,!?;:]|$)/g, '$1<em>$2</em>');
  text = text.replace(/~~(.+?)~~/g, '<del>$1</del>');

  // Restore inline code tokens
  text = text.replace(/\u0000IC(\d+)\u0000/g, (_, idx) => inlineCodeTokens[Number(idx)] || '');
  return text;
}

function isTableSeparator(line) {
  return /^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$/.test(line);
}

function parseTableRow(line) {
  const trimmed = line.trim().replace(/^\|/, '').replace(/\|$/, '');
  return trimmed.split('|').map((cell) => cell.trim());
}

/**
 * Render block-level markdown on raw text (excluding fenced code blocks).
 */
function renderMarkdownBlocks(rawText) {
  const escaped = escapeHtml(rawText);
  const lines = escaped.split('\n');
  const out = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];

    // Skip blank lines
    if (!line.trim()) {
      i++;
      continue;
    }

    // Horizontal rule
    if (/^\s*([-*_])\1{2,}\s*$/.test(line)) {
      out.push('<hr>');
      i++;
      continue;
    }

    // Heading (# .. ####)
    const headingMatch = line.match(/^(#{1,4})\s+(.+)$/);
    if (headingMatch) {
      const level = headingMatch[1].length;
      out.push(`<h${level}>${renderInline(headingMatch[2].trim())}</h${level}>`);
      i++;
      continue;
    }

    // Markdown table
    if (line.includes('|') && i + 1 < lines.length && isTableSeparator(lines[i + 1])) {
      const headers = parseTableRow(line);
      i += 2;
      const bodyRows = [];
      while (i < lines.length && lines[i].includes('|') && lines[i].trim() !== '') {
        bodyRows.push(parseTableRow(lines[i]));
        i++;
      }
      const thead = `<thead><tr>${headers.map((h) => `<th>${renderInline(h)}</th>`).join('')}</tr></thead>`;
      const tbody = bodyRows.length
        ? `<tbody>${bodyRows.map((row) => `<tr>${row.map((cell) => `<td>${renderInline(cell)}</td>`).join('')}</tr>`).join('')}</tbody>`
        : '';
      out.push(`<table>${thead}${tbody}</table>`);
      continue;
    }

    // Blockquote (escaped '>' becomes '&gt;')
    if (/^\s*&gt;\s?/.test(line)) {
      const quoteLines = [];
      while (i < lines.length && /^\s*&gt;\s?/.test(lines[i])) {
        quoteLines.push(renderInline(lines[i].replace(/^\s*&gt;\s?/, '')));
        i++;
      }
      out.push(`<blockquote>${quoteLines.join('<br>')}</blockquote>`);
      continue;
    }

    // Unordered list
    if (/^\s*[-*+]\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^\s*[-*+]\s+/.test(lines[i])) {
        items.push(`<li>${renderInline(lines[i].replace(/^\s*[-*+]\s+/, ''))}</li>`);
        i++;
      }
      out.push(`<ul>${items.join('')}</ul>`);
      continue;
    }

    // Ordered list
    if (/^\s*\d+\.\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
        items.push(`<li>${renderInline(lines[i].replace(/^\s*\d+\.\s+/, ''))}</li>`);
        i++;
      }
      out.push(`<ol>${items.join('')}</ol>`);
      continue;
    }

    // Regular paragraph (preserve single newlines as <br>)
    const paraLines = [];
    while (
      i < lines.length &&
      lines[i].trim() !== '' &&
      !/^(#{1,4})\s+/.test(lines[i]) &&
      !/^\s*[-*+]\s+/.test(lines[i]) &&
      !/^\s*\d+\.\s+/.test(lines[i]) &&
      !/^\s*&gt;\s?/.test(lines[i]) &&
      !/^\s*([-*_])\1{2,}\s*$/.test(lines[i]) &&
      !(lines[i].includes('|') && i + 1 < lines.length && isTableSeparator(lines[i + 1]))
    ) {
      paraLines.push(renderInline(lines[i]));
      i++;
    }
    out.push(`<p>${paraLines.join('<br>')}</p>`);
  }

  return out.join('');
}

function renderMarkdownWithCodeFences(text) {
  // Split on fenced code blocks ```lang\n...\n```
  const parts = text.split('```');
  const htmlParts = [];

  for (let i = 0; i < parts.length; i++) {
    if (i % 2 === 0) {
      if (parts[i]) {
        htmlParts.push(renderMarkdownBlocks(parts[i]));
      }
    } else {
      const rawBlock = parts[i];
      const lines = rawBlock.split('\n');
      let language = '';
      if (
        lines.length > 1 &&
        lines[0].trim().length > 0 &&
        lines[0].trim().length <= 20 &&
        /^[a-zA-Z0-9#+. _-]+$/.test(lines[0].trim())
      ) {
        language = lines[0].trim();
        lines.shift();
      }
      const codeContent = lines.join('\n').replace(/^\n+|\n+$/g, '');
      const escapedCode = escapeHtml(codeContent);
      const safeLang = escapeHtml(language || 'code');

      htmlParts.push(
        `<div class="my-2.5 rounded-xl border border-neutral-200 dark:border-neutral-800 overflow-hidden font-mono text-xs">` +
          `<div class="bg-neutral-100 dark:bg-zinc-800/90 px-3 py-1.5 text-neutral-500 dark:text-neutral-400 border-b border-neutral-200 dark:border-neutral-800 flex justify-between items-center">` +
            `<span class="font-semibold tracking-tight">${safeLang}</span>` +
            `<button type="button" data-action="copy-code" class="inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-[11px] font-sans font-medium hover:bg-neutral-200/70 dark:hover:bg-zinc-700/70 text-neutral-600 dark:text-neutral-300 transition-colors">` +
              `${icons.copy}<span>Copy</span>` +
            `</button>` +
          `</div>` +
          `<pre class="p-3 bg-neutral-50 dark:bg-zinc-950 text-neutral-800 dark:text-zinc-200 overflow-x-auto leading-relaxed"><code>${escapedCode}</code></pre>` +
        `</div>`
      );
    }
  }

  return htmlParts.join('');
}

/**
 * Render assistant or user message into safe HTML with Markdown & collapsible <think> support.
 */
export function renderMessageHtml(rawContent, { isStreaming = false } = {}) {
  if (!rawContent) return '';

  const segments = splitThinkingSegments(rawContent);
  const html = segments.map((seg) => {
    if (seg.type === 'think') {
      const body = escapeHtml(seg.content.trim());
      const openAttr = !seg.closed && isStreaming ? ' open' : '';
      const label = !seg.closed && isStreaming
        ? `<span class="inline-block w-1.5 h-1.5 rounded-full bg-indigo-500 animate-pulse"></span><span>Thinking...</span>`
        : `<span>Thought process</span>`;
      const chevron = `<svg class="thinking-chevron w-3 h-3 opacity-60 shrink-0" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="9 18 15 12 9 6"/></svg>`;
      return (
        `<details class="thinking-block"${openAttr}>` +
          `<summary class="text-neutral-600 dark:text-neutral-300">${chevron}${label}</summary>` +
          `<div class="thinking-body text-neutral-600 dark:text-neutral-400">${body || '...'}</div>` +
        `</details>`
      );
    }
    return renderMarkdownWithCodeFences(seg.content);
  }).join('');

  return `<div class="prose-chat">${html}</div>`;
}
