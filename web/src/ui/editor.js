// @ts-check

/** Render synchronized line numbers in the editor gutter and mark any error line.
 *  @param {HTMLElement} gutterEl @param {string} text @param {number | null} errorLine */
export function renderLineNumbers(gutterEl, text, errorLine) {
  const lineCount = Math.max(1, text.split('\n').length);
  const frag = document.createDocumentFragment();
  for (let line = 1; line <= lineCount; line++) {
    const span = document.createElement('span');
    span.className = 'line-num';
    if (errorLine === line) {
      span.classList.add('is-error');
      span.title = `Error on line ${line}`;
    }
    span.textContent = String(line);
    frag.appendChild(span);
  }
  gutterEl.replaceChildren(frag);
}

/** Render parse or runtime errors in the editor alert panel.
 *  @param {HTMLElement} panelEl
 *  @param {{ line?: number, col?: number, message: string } | null} error
 *  @param {string} sourceText
 *  @param {(line: number, col: number) => void} [onJump] */
export function renderError(panelEl, error, sourceText, onJump) {
  if (!error) {
    panelEl.hidden = true;
    panelEl.replaceChildren();
    return;
  }

  panelEl.hidden = false;
  const header = document.createElement('div');
  header.className = 'error-header';

  const title = document.createElement('strong');
  title.textContent = error.line != null
    ? `Line ${error.line}, Col ${error.col ?? 1}: `
    : 'Error: ';

  const msg = document.createElement('span');
  msg.textContent = error.message;
  header.append(title, msg);

  const children = [header];

  if (error.line != null) {
    const lines = sourceText.split('\n');
    const lineText = lines[error.line - 1];
    if (lineText !== undefined) {
      const col = Math.max(1, error.col ?? 1);
      const snippet = document.createElement('pre');
      snippet.className = 'error-snippet';
      const prefix = `${String(error.line).padStart(3, ' ')} | `;
      const pointer = `${' '.repeat(prefix.length + Math.min(col - 1, lineText.length))}^`;
      snippet.textContent = `${prefix}${lineText}\n${pointer}`;
      children.push(snippet);
    }

    if (onJump) {
      const jumpBtn = document.createElement('button');
      jumpBtn.type = 'button';
      jumpBtn.className = 'btn-link error-jump';
      jumpBtn.textContent = `Go to line ${error.line}`;
      jumpBtn.addEventListener('click', () => onJump(error.line ?? 1, error.col ?? 1));
      children.push(jumpBtn);
    }
  }

  panelEl.replaceChildren(...children);
}

/** Move editor selection to the given 1-based line and column.
 *  @param {HTMLTextAreaElement} textarea @param {number} line @param {number} col */
export function jumpToLine(textarea, line, col) {
  const lines = textarea.value.split('\n');
  const clampedLine = Math.max(1, Math.min(line, lines.length));
  let offset = 0;
  for (let i = 0; i < clampedLine - 1; i++) offset += lines[i].length + 1;
  const lineLen = lines[clampedLine - 1].length;
  const start = offset + Math.max(0, Math.min(col - 1, lineLen));
  const end = offset + lineLen;
  textarea.focus();
  textarea.setSelectionRange(start, end);
}

/** Sum declared `qreg` sizes in QASM source so opt-in requests can be confirmed.
 *  @param {string} source @returns {number | null} */
export function estimateDeclaredQubits(source) {
  const stripped = source.replace(/\/\/[^\n]*/g, '');
  let total = 0;
  let found = false;
  for (const stmt of stripped.split(';')) {
    const match = /^\s*qreg\s+[A-Za-z_][A-Za-z0-9_]*\s*\[\s*(\d+)\s*\]\s*$/.exec(stmt);
    if (!match) continue;
    const size = Number.parseInt(match[1], 10);
    if (!Number.isFinite(size) || size < 1) return null;
    total += size;
    found = true;
  }
  return found ? total : null;
}

/** Manages the QASM editor textarea, line-number gutter, error marker, and error bar.
 *  @param {{
 *    panel: HTMLElement,
 *    shell: HTMLElement,
 *    textarea: HTMLTextAreaElement,
 *    lineNumbers: HTMLElement,
 *    errorPanel: HTMLElement,
 *  }} els
 *  @param {{ onInput?: () => void, onRunShortcut?: () => void }} [callbacks] */
export function createEditor(els, callbacks = {}) {
  /** @type {number | null} */
  let activeErrorLine = null;

  const syncLineNumbers = () => {
    renderLineNumbers(els.lineNumbers, els.textarea.value, activeErrorLine);
    els.lineNumbers.scrollTop = els.textarea.scrollTop;
  };

  /** @param {{ line?: number, col?: number, message: string } | null} error @param {string} [sourceText] */
  const showError = (error, sourceText = els.textarea.value) => {
    if (!error) {
      activeErrorLine = null;
      els.shell.classList.remove('is-error');
      els.textarea.removeAttribute('aria-invalid');
      syncLineNumbers();
      renderError(els.errorPanel, null, sourceText);
      return;
    }
    activeErrorLine = error.line ?? null;
    if (activeErrorLine !== null) {
      els.shell.classList.add('is-error');
      els.textarea.setAttribute('aria-invalid', 'true');
    } else {
      els.shell.classList.remove('is-error');
      els.textarea.removeAttribute('aria-invalid');
    }
    syncLineNumbers();
    renderError(els.errorPanel, error, sourceText, (l, c) => jumpToLine(els.textarea, l, c));
  };

  const onInput = () => {
    if (activeErrorLine !== null) {
      showError(null);
    } else {
      syncLineNumbers();
    }
    callbacks.onInput?.();
  };

  const onScroll = () => {
    els.lineNumbers.scrollTop = els.textarea.scrollTop;
  };

  /** @param {KeyboardEvent} e */
  const onKeyDown = (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
      e.preventDefault();
      callbacks.onRunShortcut?.();
    }
  };

  els.textarea.addEventListener('input', onInput);
  els.textarea.addEventListener('scroll', onScroll);
  els.textarea.addEventListener('keydown', onKeyDown);

  return {
    getValue: () => els.textarea.value,
    /** @param {string} text */
    setValue(text) {
      els.textarea.value = text;
      showError(null, text);
    },
    /** @param {boolean} visible */
    setVisible(visible) {
      els.panel.hidden = !visible;
    },
    /** Show a non-QASM error in the shared error bar (visible even in Benchmark mode).
     *  @param {string} message */
    showRuntimeError(message) {
      showError({ message });
    },
    clearError() {
      showError(null);
    },
    showError,
    syncLineNumbers,
  };
}

/** @typedef {ReturnType<typeof createEditor>} Editor */
