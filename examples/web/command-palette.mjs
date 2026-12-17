/** Fast fuzzy-searchable Quick Command Palette (Ctrl+K / Cmd+K).
 *
 * Pure ES module: fuzzy scoring & filtering have zero DOM dependencies for
 * direct Node.js unit testing, while `initCommandPalette` wires keyboard
 * navigation (↑/↓/Enter/Escape) to the workbench `<dialog>`.
 */

/** Score how well a query matches a command entry (0 = no match, higher = better). */
export function scoreCommandMatch(query, cmd) {
  const q = String(query ?? "").trim().toLowerCase();
  if (!q) return 1;
  const label = String(cmd?.label ?? "").toLowerCase();
  const category = String(cmd?.category ?? "").toLowerCase();
  const keywords = Array.isArray(cmd?.keywords) ? cmd.keywords.join(" ").toLowerCase() : String(cmd?.keywords ?? "").toLowerCase();
  const haystack = `${label} ${category} ${keywords}`.trim();
  if (!haystack) return 0;

  if (label === q) return 1000;
  if (label.startsWith(q)) return 850 - (label.length - q.length) * 0.5;
  const labelIdx = label.indexOf(q);
  if (labelIdx >= 0) return 700 - labelIdx * 2;
  const hayIdx = haystack.indexOf(q);
  if (hayIdx >= 0) return 520 - hayIdx;

  // Multi-token AND match (e.g. "opt water", "ai skill").
  const tokens = q.split(/\s+/).filter(Boolean);
  if (tokens.length > 1 && tokens.every(tok => haystack.includes(tok))) {
    return 440 + tokens.length * 15;
  }

  // Ordered subsequence fuzzy match against label or haystack.
  let qi = 0;
  let score = 0;
  let streak = 0;
  for (let i = 0; i < haystack.length && qi < q.length; i++) {
    if (haystack[i] === q[qi]) {
      qi += 1;
      streak += 1;
      score += 10 + streak * 4 + (i === 0 || haystack[i - 1] === " " ? 12 : 0);
    } else {
      streak = 0;
    }
  }
  return qi === q.length ? Math.max(10, score) : 0;
}

/** Filter and rank commands by fuzzy match score (stable tie-breaking by original order). */
export function filterCommands(commands, query = "") {
  const list = Array.isArray(commands) ? commands : [];
  const q = String(query ?? "").trim();
  if (!q) return list.filter(c => !c.disabled);
  return list
    .filter(c => !c.disabled)
    .map((cmd, index) => ({cmd, index, score: scoreCommandMatch(q, cmd)}))
    .filter(item => item.score > 0)
    .sort((a, b) => (b.score - a.score) || (a.index - b.index))
    .map(item => item.cmd);
}

/** Bind the Quick Command Palette dialog and global Cmd/Ctrl+K hotkey. */
export function initCommandPalette({getCommands, tr}) {
  const dialog = document.getElementById("command-palette-dialog");
  const input = document.getElementById("command-palette-input");
  const listEl = document.getElementById("command-palette-list");
  const emptyEl = document.getElementById("command-palette-empty");
  const triggerBtn = document.getElementById("open-command-palette");
  const closeBtn = document.getElementById("command-palette-close");

  if (!dialog || !input || !listEl) {
    return {open: () => {}, close: () => {}, isOpen: () => false};
  }

  let filtered = [];
  let activeIdx = 0;

  function renderList() {
    filtered = filterCommands(getCommands(), input.value);
    if (activeIdx >= filtered.length) activeIdx = Math.max(0, filtered.length - 1);
    listEl.replaceChildren();
    if (emptyEl) emptyEl.hidden = filtered.length > 0;

    filtered.forEach((cmd, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "cmd-item";
      btn.setAttribute("role", "option");
      btn.setAttribute("aria-selected", idx === activeIdx ? "true" : "false");
      btn.dataset.cmdIndex = String(idx);

      const main = document.createElement("span");
      main.className = "cmd-item-main";
      const cat = document.createElement("span");
      cat.className = "cmd-item-cat";
      cat.textContent = cmd.category || "";
      const lbl = document.createElement("span");
      lbl.className = "cmd-item-label";
      lbl.textContent = cmd.label || "";
      main.append(cat, lbl);
      btn.append(main);

      if (cmd.shortcut) {
        const kbd = document.createElement("kbd");
        kbd.className = "cmd-item-kbd";
        kbd.textContent = cmd.shortcut;
        btn.append(kbd);
      }

      btn.addEventListener("mouseenter", () => {
        activeIdx = idx;
        syncActiveVisual();
      });
      btn.addEventListener("click", () => executeIndex(idx));
      listEl.append(btn);
    });
  }

  function syncActiveVisual() {
    const items = listEl.querySelectorAll(".cmd-item");
    items.forEach((el, idx) => {
      el.setAttribute("aria-selected", idx === activeIdx ? "true" : "false");
      if (idx === activeIdx) el.scrollIntoView?.({block: "nearest"});
    });
  }

  function executeIndex(idx) {
    const cmd = filtered[idx];
    if (!cmd) return;
    close();
    try {
      cmd.run?.();
    } catch {
      // Command handlers surface their own status messages.
    }
  }

  function open() {
    if (dialog.open) return;
    input.value = "";
    activeIdx = 0;
    renderList();
    dialog.showModal();
    input.focus();
  }

  function close() {
    if (dialog.open) dialog.close();
  }

  triggerBtn?.addEventListener("click", open);
  closeBtn?.addEventListener("click", close);
  dialog.addEventListener("click", event => {
    if (event.target === dialog) close();
  });
  input.addEventListener("input", () => {
    activeIdx = 0;
    renderList();
  });
  input.addEventListener("keydown", event => {
    if (event.key === "ArrowDown") {
      event.preventDefault();
      if (filtered.length) {
        activeIdx = (activeIdx + 1) % filtered.length;
        syncActiveVisual();
      }
    } else if (event.key === "ArrowUp") {
      event.preventDefault();
      if (filtered.length) {
        activeIdx = (activeIdx - 1 + filtered.length) % filtered.length;
        syncActiveVisual();
      }
    } else if (event.key === "Enter") {
      event.preventDefault();
      executeIndex(activeIdx);
    } else if (event.key === "Escape") {
      event.preventDefault();
      close();
    }
  });

  document.addEventListener("keydown", event => {
    if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k" && !event.shiftKey && !event.altKey) {
      event.preventDefault();
      if (dialog.open) close();
      else open();
    }
  });

  return {
    open,
    close,
    isOpen: () => Boolean(dialog.open),
    refresh: () => { if (dialog.open) renderList(); },
    tr,
  };
}
