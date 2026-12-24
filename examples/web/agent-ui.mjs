/** Collapsible AI Copilot Drawer, Persistent Chat History, QC Skills Modal & BYOK Settings UI.
 *
 * Keeps all Copilot DOM wiring, XSS-safe markdown rendering, multi-thread
 * localStorage chat persistence, on-demand QC skills management, inline
 * tool-call cards, confirmation prompts, and BYOK provider configuration
 * cleanly separated from ``app.mjs``.
 */

import {
  AGENT_DEFAULT_MAX_STEPS,
  AGENT_PROVIDER_PRESETS,
  AgentRateLimitError,
  clearAgentApiKey,
  fetchAvailableModels,
  getAgentProviderPreset,
  isAgentConfigured,
  isFreeCommunityConfig,
  loadAgentConfig,
  runAgentTurn,
  saveAgentConfig,
  testAgentConnection,
} from "./agent.mjs";
import {
  createThread,
  deleteThread,
  deriveThreadTitle,
  filterThreads,
  formatThreadAsMarkdown,
  loadActiveThreadId,
  loadAgentThreads,
  renameThread,
  saveActiveThreadId,
  saveAgentThreads,
  upsertThread,
} from "./agent-history.mjs";
import {
  deleteCustomSkill,
  formatSkillsPromptIndex,
  getAllQcSkills,
  setSkillEnabled,
  upsertCustomSkill,
} from "./agent-skills.mjs";

export const AGENT_DRAWER_PREF_KEY = "gqc.agentDrawerPref";

const byId = id => document.getElementById(id);

/** Render lightweight Markdown safely into DOM nodes without ever using innerHTML. */
export function renderSafeMarkdown(text, doc = document) {
  const frag = doc.createDocumentFragment();
  const raw = String(text ?? "").replace(/\r\n/g, "\n");
  const fenceParts = raw.split(/```/);

  const appendInline = (parent, line) => {
    // Tokenize inline `code` and **bold** spans safely.
    const tokenRe = /(`[^`]+`|\*\*[^*]+\*\*)/g;
    let last = 0;
    let match;
    while ((match = tokenRe.exec(line)) !== null) {
      if (match.index > last) {
        parent.append(doc.createTextNode(line.slice(last, match.index)));
      }
      const tok = match[0];
      if (tok.startsWith("`")) {
        const code = doc.createElement("code");
        code.textContent = tok.slice(1, -1);
        parent.append(code);
      } else {
        const strong = doc.createElement("strong");
        strong.textContent = tok.slice(2, -2);
        parent.append(strong);
      }
      last = match.index + tok.length;
    }
    if (last < line.length) {
      parent.append(doc.createTextNode(line.slice(last)));
    }
  };

  for (let i = 0; i < fenceParts.length; i++) {
    const part = fenceParts[i];
    if (i % 2 === 1) {
      const newlineIdx = part.indexOf("\n");
      const codeBody = newlineIdx >= 0 ? part.slice(newlineIdx + 1) : part;
      const pre = doc.createElement("pre");
      const code = doc.createElement("code");
      code.textContent = codeBody.replace(/\n$/, "");
      pre.append(code);
      frag.append(pre);
      continue;
    }
    const lines = part.split("\n");
    let ul = null;
    const flushList = () => {
      if (ul) {
        frag.append(ul);
        ul = null;
      }
    };
    const splitTableRow = rowLine => rowLine.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map(c => c.trim());
    const isTableSeparator = rowLine => /^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$/.test(rowLine);

    for (let liIdx = 0; liIdx < lines.length; liIdx++) {
      const line = lines[liIdx];
      const trimmed = line.trim();
      if (!trimmed) {
        flushList();
        continue;
      }
      // GitHub-flavored pipe table: header row + separator row + 0..N data rows.
      if (trimmed.includes("|") && liIdx + 1 < lines.length && isTableSeparator(lines[liIdx + 1])) {
        flushList();
        const table = doc.createElement("table");
        table.className = "agent-md-table";
        const thead = doc.createElement("thead");
        const headRow = doc.createElement("tr");
        for (const cellText of splitTableRow(trimmed)) {
          const th = doc.createElement("th");
          appendInline(th, cellText);
          headRow.append(th);
        }
        thead.append(headRow);
        table.append(thead);
        const tbody = doc.createElement("tbody");
        liIdx += 2;
        while (liIdx < lines.length && lines[liIdx].trim().includes("|")) {
          const trEl = doc.createElement("tr");
          for (const cellText of splitTableRow(lines[liIdx])) {
            const td = doc.createElement("td");
            appendInline(td, cellText);
            trEl.append(td);
          }
          tbody.append(trEl);
          liIdx += 1;
        }
        liIdx -= 1;
        table.append(tbody);
        frag.append(table);
        continue;
      }
      const heading = trimmed.match(/^(#{1,3})\s+(.*)$/);
      if (heading) {
        flushList();
        const h = doc.createElement("p");
        h.className = "agent-md-heading";
        appendInline(h, heading[2]);
        frag.append(h);
        continue;
      }
      const bullet = trimmed.match(/^[-*•]\s+(.*)$/);
      if (bullet) {
        if (!ul) ul = doc.createElement("ul");
        const li = doc.createElement("li");
        appendInline(li, bullet[1]);
        ul.append(li);
        continue;
      }
      flushList();
      const p = doc.createElement("p");
      appendInline(p, line);
      frag.append(p);
    }
    flushList();
  }
  return frag;
}

function summarizeToolResult(name, status, result) {
  if (status === "declined") return "declined";
  if (status === "error" || result?.error) return `error: ${String(result?.error || "failed").slice(0, 100)}`;
  if (!result || typeof result !== "object") return "ok";
  if (name === "set_molecule" && result.formula) {
    return `${result.formula} (${result.atomCount} atoms)`;
  }
  if (name === "measure_geometry" && result.value !== undefined) {
    return `${result.atoms?.join("-") || result.kind}: ${result.value} ${result.unit}`;
  }
  if (name === "list_available_methods") {
    const count = Number.isFinite(result.totalMatching)
      ? result.totalMatching
      : (Array.isArray(result.methods) ? result.methods.length : 0);
    return `${count} methods`;
  }
  if (name === "list_qc_skills" && Array.isArray(result.skills)) {
    return `${result.skills.length} skills`;
  }
  if (name === "load_qc_skill" && result.title) {
    return result.title;
  }
  if (name === "edit_geometry_and_symmetry" && result.action) {
    return result.pointGroup ? `${result.action} (${result.pointGroup})` : result.action;
  }
  if (name === "configure_calculation" && result.method) {
    return `${result.method}${result.basis ? ` / ${result.basis}` : ""}`;
  }
  if (name === "run_calculation" && Number.isFinite(result.energyEh)) {
    const vib = result.vibrations ? `, ${result.vibrations.imaginaryCount} imag` : "";
    return `${result.energyEh.toFixed(6)} Eh${vib}`;
  }
  if (name === "visualize_result" && result.view) {
    return result.label || result.view;
  }
  if (name === "compare_history") {
    return `${result.count ?? 0} runs`;
  }
  if (name === "get_workbench_state" && result.molecule) {
    return `${result.molecule.formula || "molecule"} (${result.molecule.atomCount} atoms)`;
  }
  return "ok";
}

function triggerMarkdownDownload(filename, text) {
  const blob = new Blob([text], {type: "text/markdown;charset=utf-8"});
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

/** Initialize and bind the AI Copilot drawer, persistent chat history, QC skills modal & BYOK settings. */
export function initAgentUi({tools, getSnapshot, getLang, tr, getFormula}) {
  const toggleBtn = byId("toggle-agent");
  const mobileFabBtn = byId("mobile-agent-fab");
  const drawer = byId("agent-drawer");
  const backdrop = byId("agent-backdrop");
  const closeBtn = byId("agent-close");
  const settingsBtn = byId("agent-open-settings");
  const skillsBtn = byId("agent-open-skills");
  const threadsBtn = byId("agent-toggle-threads");
  const newChatBtn = byId("agent-new-chat");
  const clearBtn = byId("agent-clear");
  const configBanner = byId("agent-config-banner");
  const configBannerBtn = byId("agent-banner-setup");
  const byokBanner = byId("agent-byok-banner");
  const byokBannerText = byId("agent-byok-banner-text");
  const byokBannerBtn = byId("agent-byok-setup");
  const providerBadge = byId("agent-provider-badge");
  const messagesEl = byId("agent-messages");
  const emptyEl = byId("agent-empty");
  const quickChipsEl = byId("agent-quick-prompts");
  const form = byId("agent-form");
  const inputEl = byId("agent-input");
  const sendBtn = byId("agent-send");
  const stopBtn = byId("agent-stop");

  // Chat history panel elements
  const threadsPanel = byId("agent-threads-panel");
  const threadsSearch = byId("agent-threads-search");
  const threadsList = byId("agent-threads-list");
  const threadsEmpty = byId("agent-threads-empty");
  const threadsCountBadge = byId("agent-threads-count");
  const exportMdBtn = byId("agent-export-md");
  const clearAllThreadsBtn = byId("agent-threads-clear-all");

  // Settings dialog elements
  const dialog = byId("agent-settings-dialog");
  const dialogClose = byId("agent-settings-close");
  const providerSelect = byId("agent-provider");
  const baseUrlInput = byId("agent-base-url");
  const modelInput = byId("agent-model");
  const modelDatalist = byId("agent-model-list");
  const fetchModelsBtn = byId("agent-fetch-models");
  const apiKeyInput = byId("agent-api-key");
  const toggleKeyBtn = byId("agent-toggle-key");
  const keyStorageSelect = byId("agent-key-storage");
  const approvalSelect = byId("agent-approval-mode");
  const maxStepsInput = byId("agent-max-steps");
  const providerDocsLink = byId("agent-provider-docs");
  const testBtn = byId("agent-test-connection");
  const clearKeyBtn = byId("agent-clear-key");
  const saveBtn = byId("agent-save-settings");
  const settingsStatus = byId("agent-settings-status");

  // Skills dialog elements
  const skillsDialog = byId("agent-skills-dialog");
  const skillsCloseBtn = byId("agent-skills-close");
  const skillsListEl = byId("agent-skills-list");
  const skillForm = byId("agent-skill-form");
  const skillEditIdInput = byId("agent-skill-edit-id");
  const skillTitleInput = byId("agent-skill-title");
  const skillSummaryInput = byId("agent-skill-summary");
  const skillTagsInput = byId("agent-skill-tags");
  const skillContentInput = byId("agent-skill-content");
  const skillResetBtn = byId("agent-skill-reset");
  const skillStatusEl = byId("agent-skill-status");

  if (!drawer || !toggleBtn || !form) {
    return {
      refreshLabels: () => {},
      isOpen: () => false,
      setOpen: () => {},
      openAndSend: () => {},
      openSkillsModal: () => {},
      newThread: () => {},
    };
  }

  let config = loadAgentConfig();
  let threads = loadAgentThreads();
  let activeThread = null;
  let conversation = []; // OpenAI-format messages (user, assistant, tool)
  let running = false;
  let activeAbort = null;
  let drawerOpen = false;
  let threadsPanelOpen = false;
  let pendingConfirmResolve = null;
  const activeContinueButtons = new Set();

  function invalidateContinueButtons() {
    for (const btn of activeContinueButtons) {
      btn.disabled = true;
    }
    activeContinueButtons.clear();
  }

  function currentFormulaSafe() {
    try {
      return String(getFormula?.() || "").trim();
    } catch {
      return "";
    }
  }

  function persistCurrentThread() {
    if (!activeThread || !conversation.length) return;
    const firstUser = conversation.find(m => m.role === "user")?.content ?? "";
    const formula = activeThread.formula || currentFormulaSafe();
    const title = activeThread.customTitle
      ? activeThread.title
      : deriveThreadTitle(firstUser, formula);
    activeThread = {
      ...activeThread,
      title,
      formula,
      updatedAt: Date.now(),
      messages: conversation.slice(),
    };
    threads = saveAgentThreads(upsertThread(threads, activeThread));
    saveActiveThreadId(activeThread.id);
    renderThreadsList();
  }

  function renderConversationMessages() {
    messagesEl.replaceChildren();
    const toolResultById = new Map();
    for (const msg of conversation) {
      if (msg.role === "tool" && msg.tool_call_id) {
        let parsed = null;
        try {
          parsed = JSON.parse(msg.content);
        } catch {
          parsed = {raw: msg.content};
        }
        toolResultById.set(msg.tool_call_id, parsed);
      }
    }
    for (const msg of conversation) {
      if (msg.role === "user") {
        appendUserBubble(msg.content, {scroll: false});
      } else if (msg.role === "assistant") {
        const hasReasoning = typeof msg.reasoning === "string" && msg.reasoning.trim().length > 0;
        if (msg.content || hasReasoning) {
          const {bubble, body} = createAssistantBubble({scroll: false});
          if (hasReasoning) {
            const card = createReasoningCard({
              text: msg.reasoning,
              thinkingMs: msg.thinkingMs,
              open: false,
              done: true,
            });
            bubble.insertBefore(card.details, body);
          }
          if (msg.content) {
            body.replaceChildren(renderSafeMarkdown(msg.content));
          }
        }
        if (Array.isArray(msg.tool_calls)) {
          for (const tc of msg.tool_calls) {
            const name = tc.function?.name || "tool";
            let args = {};
            try {
              args = tc.function?.arguments ? JSON.parse(tc.function.arguments) : {};
            } catch {
              args = {raw: tc.function?.arguments || ""};
            }
            const card = createToolCard(name, args, {scroll: false});
            const res = toolResultById.get(tc.id);
            const status = res?.declined ? "declined" : res?.error ? "error" : "ok";
            card.update(status, res ?? {ok: true}, {scroll: false});
          }
        }
      }
    }
    scrollMessagesToBottom({force: true});
    syncHeaderAndBanner();
  }

  function loadThreadIntoView(thread) {
    if (running) activeAbort?.abort();
    if (!thread) {
      activeThread = createThread({formula: currentFormulaSafe()});
      conversation = [];
      saveActiveThreadId(null);
    } else {
      activeThread = {...thread, customTitle: Boolean(thread.title)};
      conversation = Array.isArray(thread.messages) ? thread.messages.slice() : [];
      saveActiveThreadId(thread.id);
    }
    renderConversationMessages();
    invalidateContinueButtons();
    renderThreadsList();
  }

  function startNewThread() {
    if (running) activeAbort?.abort();
    invalidateContinueButtons();
    activeThread = createThread({formula: currentFormulaSafe()});
    activeThread.customTitle = false;
    conversation = [];
    saveActiveThreadId(null);
    setThreadsPanelOpen(false);
    renderConversationMessages();
    renderThreadsList();
    inputEl?.focus();
  }

  function setThreadsPanelOpen(open) {
    threadsPanelOpen = Boolean(open);
    if (threadsPanel) threadsPanel.hidden = !threadsPanelOpen;
    if (threadsBtn) threadsBtn.setAttribute("aria-expanded", String(threadsPanelOpen));
    if (threadsPanelOpen) {
      renderThreadsList();
      threadsSearch?.focus();
    }
  }

  function renderThreadsList() {
    if (threadsCountBadge) {
      threadsCountBadge.textContent = String(threads.length);
      threadsCountBadge.hidden = threads.length === 0;
    }
    if (exportMdBtn) exportMdBtn.disabled = conversation.length === 0;
    if (clearAllThreadsBtn) clearAllThreadsBtn.disabled = threads.length === 0;
    if (!threadsList) return;
    const q = threadsSearch?.value || "";
    const items = filterThreads(threads, q);
    threadsList.replaceChildren();
    if (threadsEmpty) threadsEmpty.hidden = items.length > 0;

    for (const thread of items) {
      const row = document.createElement("div");
      row.className = "agent-thread-item";
      row.dataset.active = String(activeThread?.id === thread.id);
      row.dataset.threadId = thread.id;

      const selectBtn = document.createElement("button");
      selectBtn.type = "button";
      selectBtn.className = "agent-thread-select";
      const titleSpan = document.createElement("span");
      titleSpan.className = "agent-thread-title";
      titleSpan.textContent = thread.title || tr("agentUntitledThread");
      const metaSpan = document.createElement("span");
      metaSpan.className = "agent-thread-meta";
      const msgCount = (thread.messages || []).filter(m => m.role === "user" || (m.role === "assistant" && m.content)).length;
      const dateStr = new Date(thread.updatedAt).toLocaleDateString(getLang() === "zh" ? "zh-CN" : "en-US", {
        month: "short",
        day: "numeric",
      });
      metaSpan.textContent = [thread.formula, tr("agentThreadMsgCount", {count: msgCount}), dateStr]
        .filter(Boolean)
        .join(" · ");
      selectBtn.append(titleSpan, metaSpan);
      selectBtn.addEventListener("click", () => {
        loadThreadIntoView(thread);
        setThreadsPanelOpen(false);
      });

      const ops = document.createElement("div");
      ops.className = "agent-thread-ops";
      const renameBtn = document.createElement("button");
      renameBtn.type = "button";
      renameBtn.className = "quiet icon-btn agent-thread-op";
      renameBtn.title = tr("agentRenameThread");
      renameBtn.setAttribute("aria-label", tr("agentRenameThread"));
      renameBtn.textContent = "✎";
      renameBtn.addEventListener("click", evt => {
        evt.stopPropagation();
        const nextTitle = globalThis.prompt?.(tr("agentRenamePrompt"), thread.title || "");
        if (!nextTitle || !nextTitle.trim()) return;
        threads = saveAgentThreads(renameThread(threads, thread.id, nextTitle));
        if (activeThread?.id === thread.id) {
          activeThread = {...activeThread, title: nextTitle.trim(), customTitle: true};
        }
        renderThreadsList();
      });

      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "quiet icon-btn agent-thread-op danger";
      delBtn.title = tr("agentDeleteThread");
      delBtn.setAttribute("aria-label", tr("agentDeleteThread"));
      delBtn.textContent = "×";
      delBtn.addEventListener("click", evt => {
        evt.stopPropagation();
        threads = saveAgentThreads(deleteThread(threads, thread.id));
        if (activeThread?.id === thread.id) {
          if (threads.length) loadThreadIntoView(threads[0]);
          else startNewThread();
        } else {
          renderThreadsList();
        }
      });

      ops.append(renameBtn, delBtn);
      row.append(selectBtn, ops);
      threadsList.append(row);
    }
  }

  function resetSkillForm() {
    if (skillEditIdInput) skillEditIdInput.value = "";
    if (skillTitleInput) skillTitleInput.value = "";
    if (skillSummaryInput) skillSummaryInput.value = "";
    if (skillTagsInput) skillTagsInput.value = "";
    if (skillContentInput) skillContentInput.value = "";
    if (skillStatusEl) skillStatusEl.textContent = "";
  }

  function renderSkillsDialog() {
    if (!skillsListEl) return;
    const isZh = getLang() === "zh";
    const allSkills = getAllQcSkills({includeDisabled: true});
    skillsListEl.replaceChildren();

    for (const skill of allSkills) {
      const card = document.createElement("div");
      card.className = "agent-skill-card";
      card.dataset.skillId = skill.id;
      card.dataset.enabled = String(skill.enabled);

      const head = document.createElement("div");
      head.className = "agent-skill-head";

      const toggleLabel = document.createElement("label");
      toggleLabel.className = "agent-skill-toggle";
      const checkbox = document.createElement("input");
      checkbox.type = "checkbox";
      checkbox.checked = skill.enabled;
      checkbox.addEventListener("change", () => {
        setSkillEnabled(skill.id, checkbox.checked);
        card.dataset.enabled = String(checkbox.checked);
      });
      const titleStrong = document.createElement("strong");
      titleStrong.textContent = isZh ? skill.titleZh : skill.titleEn;
      const badge = document.createElement("span");
      badge.className = "agent-skill-badge";
      badge.textContent = skill.builtin ? tr("agentSkillBuiltinBadge") : tr("agentSkillCustomBadge");
      toggleLabel.append(checkbox, titleStrong, badge);

      const headOps = document.createElement("div");
      headOps.className = "agent-skill-ops";
      if (!skill.builtin) {
        const editBtn = document.createElement("button");
        editBtn.type = "button";
        editBtn.className = "quiet";
        editBtn.textContent = tr("agentSkillEditButton");
        editBtn.addEventListener("click", () => {
          if (skillEditIdInput) skillEditIdInput.value = skill.id;
          if (skillTitleInput) skillTitleInput.value = skill.titleEn;
          if (skillSummaryInput) skillSummaryInput.value = skill.summaryEn;
          if (skillTagsInput) skillTagsInput.value = (skill.tags || []).join(", ");
          if (skillContentInput) skillContentInput.value = skill.contentEn;
          skillTitleInput?.focus();
        });
        const delBtn = document.createElement("button");
        delBtn.type = "button";
        delBtn.className = "quiet danger";
        delBtn.textContent = tr("agentSkillDeleteButton");
        delBtn.addEventListener("click", () => {
          deleteCustomSkill(skill.id);
          renderSkillsDialog();
          if (skillStatusEl) {
            skillStatusEl.dataset.error = "false";
            skillStatusEl.textContent = tr("agentSkillDeletedStatus");
          }
        });
        headOps.append(editBtn, delBtn);
      }
      head.append(toggleLabel, headOps);

      const summaryP = document.createElement("p");
      summaryP.className = "input-detail agent-skill-summary";
      summaryP.textContent = isZh ? skill.summaryZh : skill.summaryEn;

      const preview = document.createElement("details");
      preview.className = "agent-skill-preview";
      const previewSummary = document.createElement("summary");
      previewSummary.textContent = `${tr("agentSkillPreviewLabel")} (${skill.id})`;
      const previewBody = document.createElement("div");
      previewBody.className = "agent-skill-body";
      previewBody.replaceChildren(renderSafeMarkdown(isZh ? skill.contentZh : skill.contentEn));
      preview.append(previewSummary, previewBody);

      card.append(head, summaryP, preview);
      skillsListEl.append(card);
    }
  }

  function openSkillsModal() {
    resetSkillForm();
    renderSkillsDialog();
    skillsDialog?.showModal?.();
  }

  function shortProviderDisplayName(providerId) {
    if (providerId === "kilo-free") return "Kilo Gateway";
    if (providerId === "ovh-free") return "OVHcloud AI";
    const preset = getAgentProviderPreset(providerId);
    if (preset.id === "custom") return "Custom";
    return preset.label;
  }

  function refreshProviderOptionLabels() {
    if (!providerSelect) return;
    const isZh = getLang() === "zh";
    const prevValue = providerSelect.value || config.provider;
    const byokPresets = AGENT_PROVIDER_PRESETS.filter(p => !p.isFreeCommunity);
    const freePresets = AGENT_PROVIDER_PRESETS.filter(p => p.isFreeCommunity);
    const groups = [];
    const buildGroup = (label, list) => {
      if (!list.length) return;
      const og = document.createElement("optgroup");
      og.label = label;
      for (const preset of list) {
        const opt = document.createElement("option");
        opt.value = preset.id;
        opt.textContent = isZh ? (preset.labelZh || preset.label) : preset.label;
        og.append(opt);
      }
      groups.push(og);
    };
    // Put BYOK providers first (strongly recommended for stability & research privacy),
    // with rate-limited free-trial community endpoints clearly grouped below.
    buildGroup(tr("agentProviderGroupByok"), byokPresets);
    buildGroup(tr("agentProviderGroupFree"), freePresets);
    providerSelect.replaceChildren(...groups);
    if (prevValue && providerSelect.querySelector(`option[value="${CSS.escape(prevValue)}"]`)) {
      providerSelect.value = prevValue;
    }
  }
  refreshProviderOptionLabels();

  function syncSettingsFormFromConfig() {
    if (!providerSelect) return;
    providerSelect.value = config.provider;
    baseUrlInput.value = config.baseUrl;
    modelInput.value = config.model;
    apiKeyInput.value = config.apiKey;
    keyStorageSelect.value = config.keyStorage;
    approvalSelect.value = config.approvalMode;
    maxStepsInput.value = String(config.maxSteps);
    syncProviderDocsLink(config.provider);
  }

  function syncProviderDocsLink(providerId) {
    if (!providerDocsLink) return;
    const preset = getAgentProviderPreset(providerId);
    if (preset.docsUrl) {
      providerDocsLink.href = preset.docsUrl;
      providerDocsLink.hidden = false;
    } else {
      providerDocsLink.hidden = true;
    }
  }

  function syncHeaderAndBanner() {
    const configured = isAgentConfigured(config);
    const isFree = isFreeCommunityConfig(config);
    if (configBanner) configBanner.hidden = configured;
    if (byokBanner) {
      const showByokRec = configured && isFree;
      byokBanner.hidden = !showByokRec;
      if (showByokRec && byokBannerText) {
        byokBannerText.textContent = tr("agentByokBannerText", {
          provider: shortProviderDisplayName(config.provider),
        });
      }
    }
    if (providerBadge) {
      if (configured && isFree) {
        providerBadge.textContent = tr("agentFreeTrialBadge", {
          provider: shortProviderDisplayName(config.provider),
        });
        providerBadge.dataset.configured = "true";
        providerBadge.dataset.free = "true";
      } else if (configured) {
        const preset = getAgentProviderPreset(config.provider);
        providerBadge.textContent = `${preset.id === "custom" ? "Custom" : preset.id} · ${config.model}`;
        providerBadge.dataset.configured = "true";
        providerBadge.dataset.free = "false";
      } else {
        providerBadge.textContent = tr("agentNotConfiguredBadge");
        providerBadge.dataset.configured = "false";
        providerBadge.dataset.free = "false";
      }
    }
    if (emptyEl) emptyEl.hidden = conversation.length > 0;
    if (sendBtn) sendBtn.disabled = running;
    if (stopBtn) stopBtn.hidden = !running;
    if (inputEl) inputEl.disabled = running;
    if (exportMdBtn) exportMdBtn.disabled = conversation.length === 0;
  }

  function setOpen(open, {persist = true, focus = true} = {}) {
    drawerOpen = Boolean(open);
    drawer.hidden = !drawerOpen;
    if (backdrop) backdrop.hidden = !drawerOpen;
    document.body.dataset.agentOpen = drawerOpen ? "true" : "false";
    toggleBtn.setAttribute("aria-expanded", drawerOpen ? "true" : "false");
    mobileFabBtn?.setAttribute("aria-expanded", drawerOpen ? "true" : "false");
    if (persist) {
      try {
        localStorage.setItem(AGENT_DRAWER_PREF_KEY, drawerOpen ? "open" : "closed");
      } catch {
        // Ignore private browsing storage restrictions.
      }
    }
    if (drawerOpen) {
      syncHeaderAndBanner();
      if (focus) inputEl?.focus();
    } else {
      setThreadsPanelOpen(false);
    }
  }

  let autoScrollPinned = true;

  function isNearScrollBottom(el, threshold = 48) {
    if (!el) return true;
    return (el.scrollHeight - el.scrollTop - el.clientHeight) <= threshold;
  }

  messagesEl?.addEventListener("scroll", () => {
    autoScrollPinned = isNearScrollBottom(messagesEl, 48);
  }, {passive: true});

  function scrollMessagesToBottom({force = false} = {}) {
    if (!messagesEl) return;
    if (force) autoScrollPinned = true;
    if (force || autoScrollPinned) {
      messagesEl.scrollTop = messagesEl.scrollHeight;
    }
  }

  function appendUserBubble(text, {scroll = true} = {}) {
    const bubble = document.createElement("div");
    bubble.className = "agent-msg agent-msg-user";
    const body = document.createElement("div");
    body.className = "agent-msg-body";
    body.textContent = text;
    bubble.append(body);
    messagesEl.append(bubble);
    if (scroll) scrollMessagesToBottom({force: true});
    return bubble;
  }

  function createThinkDots() {
    const wrap = document.createElement("span");
    wrap.className = "agent-think-dots";
    wrap.setAttribute("aria-hidden", "true");
    for (let i = 0; i < 3; i++) {
      const dot = document.createElement("span");
      wrap.append(dot);
    }
    return wrap;
  }

  function createThinkingPill() {
    const el = document.createElement("div");
    el.className = "agent-thinking-indicator";
    el.setAttribute("role", "status");
    const dots = createThinkDots();
    const label = document.createElement("span");
    label.className = "agent-thinking-label";
    label.textContent = tr("agentThinkingLive", {seconds: "0.0"});
    el.append(dots, label);
    let overrideText = "";
    return {
      el,
      setElapsed(secStr) {
        if (!overrideText) {
          label.textContent = tr("agentThinkingLive", {seconds: secStr});
        }
      },
      setStatusText(text) {
        overrideText = String(text ?? "");
        if (overrideText) label.textContent = overrideText;
      },
      clearStatusText() {
        overrideText = "";
      },
    };
  }

  function createReasoningCard({text = "", thinkingMs = null, open = true, done = false} = {}) {
    const details = document.createElement("details");
    details.className = "agent-reasoning";
    details.open = Boolean(open);
    details.dataset.done = done ? "true" : "false";
    const summary = document.createElement("summary");
    summary.className = "agent-reasoning-summary";
    const dots = createThinkDots();
    const label = document.createElement("span");
    label.className = "agent-reasoning-label";
    if (done) {
      label.textContent = Number.isFinite(thinkingMs) && thinkingMs > 0
        ? tr("agentThoughtFor", {seconds: (thinkingMs / 1000).toFixed(1)})
        : tr("agentReasoningLabel");
      dots.hidden = true;
    } else {
      label.textContent = tr("agentThinkingLive", {seconds: "0.0"});
    }
    const chevron = document.createElement("span");
    chevron.className = "agent-reasoning-chevron";
    chevron.setAttribute("aria-hidden", "true");
    chevron.textContent = "▾";
    summary.append(dots, label, chevron);

    const body = document.createElement("div");
    body.className = "agent-reasoning-body";
    body.textContent = text;
    details.append(summary, body);
    return {
      details,
      body,
      setElapsed(secStr) {
        if (details.dataset.done !== "true") {
          label.textContent = tr("agentThinkingLive", {seconds: secStr});
        }
      },
      setText(nextText) {
        const stick = isNearScrollBottom(body, 36);
        body.textContent = nextText;
        if (stick) body.scrollTop = body.scrollHeight;
      },
      finish(secStr) {
        details.dataset.done = "true";
        details.open = false;
        dots.hidden = true;
        label.textContent = tr("agentThoughtFor", {seconds: secStr});
      },
    };
  }

  function createAssistantBubble({scroll = true} = {}) {
    const bubble = document.createElement("div");
    bubble.className = "agent-msg agent-msg-assistant";
    const body = document.createElement("div");
    body.className = "agent-msg-body";
    bubble.append(body);
    messagesEl.append(bubble);
    if (scroll) scrollMessagesToBottom();
    return {bubble, body};
  }

  function openByokSettings({preferByokPreset = false} = {}) {
    syncSettingsFormFromConfig();
    if (preferByokPreset && isFreeCommunityConfig(config) && providerSelect) {
      const recommended = getAgentProviderPreset("deepseek");
      providerSelect.value = recommended.id;
      baseUrlInput.value = recommended.baseUrl;
      modelInput.value = recommended.defaultModel;
      syncProviderDocsLink(recommended.id);
    }
    if (settingsStatus) settingsStatus.textContent = "";
    dialog?.showModal?.();
    if (preferByokPreset && apiKeyInput) {
      apiKeyInput.focus();
    }
  }

  function appendErrorNotice(text) {
    const note = document.createElement("div");
    note.className = "agent-msg agent-msg-error";
    note.textContent = text;
    messagesEl.append(note);
    scrollMessagesToBottom();
  }

  function appendRateLimitNotice(err) {
    const card = document.createElement("div");
    card.className = "agent-msg agent-msg-error agent-rate-limit-card";
    const msg = document.createElement("p");
    msg.className = "agent-rate-limit-text";
    const retryHint = Number.isFinite(err?.retryAfterSec) && err.retryAfterSec > 0
      ? tr("agentRateLimitRetryHint", {seconds: Math.ceil(err.retryAfterSec)})
      : "";
    msg.textContent = err?.isFreeCommunity
      ? tr("agentRateLimitFreeExhausted", {retryHint})
      : tr("agentRateLimitByokExhausted", {status: err?.status || 429, retryHint});
    const actions = document.createElement("div");
    actions.className = "agent-rate-limit-actions";
    const byokBtn = document.createElement("button");
    byokBtn.type = "button";
    byokBtn.className = "primary";
    byokBtn.textContent = tr("agentRateLimitConfigureBtn");
    byokBtn.addEventListener("click", () => openByokSettings({preferByokPreset: true}));
    actions.append(byokBtn);
    card.append(msg, actions);
    messagesEl.append(card);
    scrollMessagesToBottom({force: true});
  }

  function createToolCard(name, args, {scroll = true} = {}) {
    const details = document.createElement("details");
    details.className = "agent-tool-card";
    details.dataset.status = "running";
    const summary = document.createElement("summary");
    const nameSpan = document.createElement("span");
    nameSpan.className = "agent-tool-name";
    nameSpan.textContent = name;
    const statusSpan = document.createElement("span");
    statusSpan.className = "agent-tool-summary";
    statusSpan.textContent = tr("agentToolRunning");
    summary.append(nameSpan, statusSpan);
    const pre = document.createElement("pre");
    pre.className = "agent-tool-payload";
    pre.textContent = JSON.stringify({args}, null, 2);
    details.append(summary, pre);
    messagesEl.append(details);
    if (scroll) scrollMessagesToBottom();
    return {
      update(status, result, {scroll: doScroll = true} = {}) {
        details.dataset.status = status;
        statusSpan.textContent = summarizeToolResult(name, status, result);
        pre.textContent = JSON.stringify({args, result}, null, 2);
        if (doScroll) scrollMessagesToBottom();
      },
    };
  }

  function promptInlineConfirmation({name, args, reason}) {
    return new Promise(resolve => {
      const card = document.createElement("div");
      card.className = "agent-confirm-card";
      const title = document.createElement("p");
      title.className = "agent-confirm-title";
      title.textContent = tr("agentConfirmTitle", {tool: name});
      const detail = document.createElement("p");
      detail.className = "agent-confirm-reason";
      detail.textContent = reason === "approval_mode_always"
        ? tr("agentConfirmAlwaysReason", {args: JSON.stringify(args)})
        : reason;
      const actions = document.createElement("div");
      actions.className = "agent-confirm-actions";
      const approveBtn = document.createElement("button");
      approveBtn.type = "button";
      approveBtn.className = "primary";
      approveBtn.textContent = tr("agentConfirmApprove");
      const declineBtn = document.createElement("button");
      declineBtn.type = "button";
      declineBtn.className = "quiet";
      declineBtn.textContent = tr("agentConfirmDecline");

      const finish = approved => {
        pendingConfirmResolve = null;
        approveBtn.disabled = true;
        declineBtn.disabled = true;
        card.dataset.decision = approved ? "approved" : "declined";
        resolve(approved);
      };
      pendingConfirmResolve = finish;
      approveBtn.addEventListener("click", () => finish(true));
      declineBtn.addEventListener("click", () => finish(false));
      actions.append(approveBtn, declineBtn);
      card.append(title, detail, actions);
      messagesEl.append(card);
      scrollMessagesToBottom({force: true});
    });
  }

  function appendStepLimitNotice(maxSteps) {
    const card = document.createElement("div");
    card.className = "agent-confirm-card";
    const title = document.createElement("p");
    title.className = "agent-confirm-title";
    title.textContent = tr("agentStepLimitReached", {steps: maxSteps});
    const actions = document.createElement("div");
    actions.className = "agent-confirm-actions";
    const contBtn = document.createElement("button");
    contBtn.type = "button";
    contBtn.className = "primary";
    contBtn.textContent = tr("agentContinueSteps", {steps: config.maxSteps});
    activeContinueButtons.add(contBtn);
    contBtn.addEventListener("click", async () => {
      contBtn.disabled = true;
      const outcome = await continueTurn();
      // Re-enable only if the continuation failed before executing any tool side effects.
      if (!outcome?.ok && !outcome?.anyToolExecuted && activeContinueButtons.has(contBtn)) {
        contBtn.disabled = false;
      } else {
        activeContinueButtons.delete(contBtn);
      }
    });
    actions.append(contBtn);
    card.append(title, actions);
    messagesEl.append(card);
    scrollMessagesToBottom();
  }

  async function executeTurnLoop(requestHistory) {
    running = true;
    activeAbort = new AbortController();
    syncHeaderAndBanner();

    let currentBubble = null;
    let currentText = "";
    let currentReasoning = "";
    let thinkingPill = null;
    let reasoningCard = null;
    let thinkStarted = 0;
    let thinkTimer = null;
    let thinkingFinished = false;
    let anyToolExecuted = false;
    const toolCards = new Map();

    const stopThinkTimer = () => {
      if (thinkTimer !== null) {
        clearInterval(thinkTimer);
        thinkTimer = null;
      }
    };

    const elapsedSecondsStr = () => Math.max(0.1, (performance.now() - thinkStarted) / 1000).toFixed(1);

    const finishThinkingVisual = (overrideMs = null) => {
      if (thinkingFinished) return;
      thinkingFinished = true;
      stopThinkTimer();
      const secStr = Number.isFinite(overrideMs) && overrideMs > 0
        ? Math.max(0.1, overrideMs / 1000).toFixed(1)
        : elapsedSecondsStr();
      if (thinkingPill) {
        thinkingPill.el.remove();
        thinkingPill = null;
      }
      if (reasoningCard) {
        reasoningCard.finish(secStr);
      }
    };

    try {
      const res = await runAgentTurn({
        config,
        messages: requestHistory,
        getSnapshot,
        getSkillsIndex: lang => formatSkillsPromptIndex(getAllQcSkills({includeDisabled: false}), lang),
        tools,
        lang: getLang(),
        maxSteps: config.maxSteps,
        signal: activeAbort.signal,
        requireConfirmation: promptInlineConfirmation,
        onEvent(evt) {
          if (evt.type === "assistant-start") {
            stopThinkTimer();
            currentBubble = createAssistantBubble();
            currentText = "";
            currentReasoning = "";
            reasoningCard = null;
            thinkingFinished = false;
            thinkStarted = performance.now();
            thinkingPill = createThinkingPill();
            currentBubble.bubble.insertBefore(thinkingPill.el, currentBubble.body);
            thinkTimer = setInterval(() => {
              const secStr = ((performance.now() - thinkStarted) / 1000).toFixed(1);
              thinkingPill?.setElapsed(secStr);
              reasoningCard?.setElapsed(secStr);
            }, 100);
            scrollMessagesToBottom();
          } else if (evt.type === "rate-limit") {
            const noticeText = evt.kind === "failover"
              ? tr("agentRateLimitFailover", {provider: shortProviderDisplayName(evt.toProvider)})
              : tr("agentRateLimitRetrying", {seconds: Math.max(1, Math.round((evt.delayMs || 2500) / 1000))});
            thinkingPill?.setStatusText(noticeText);
            scrollMessagesToBottom();
          } else if (evt.type === "reasoning-delta") {
            thinkingPill?.clearStatusText();
            if (!currentBubble) currentBubble = createAssistantBubble();
            currentReasoning += evt.delta;
            if (!reasoningCard) {
              if (thinkingPill) {
                thinkingPill.el.remove();
                thinkingPill = null;
              }
              reasoningCard = createReasoningCard({text: currentReasoning, open: true, done: false});
              reasoningCard.setElapsed(((performance.now() - thinkStarted) / 1000).toFixed(1));
              currentBubble.bubble.insertBefore(reasoningCard.details, currentBubble.body);
            } else {
              reasoningCard.setText(currentReasoning);
            }
            scrollMessagesToBottom();
          } else if (evt.type === "text-delta") {
            if (!currentBubble) currentBubble = createAssistantBubble();
            finishThinkingVisual();
            currentText += evt.delta;
            currentBubble.body.textContent = currentText;
            scrollMessagesToBottom();
          } else if (evt.type === "assistant-done") {
            finishThinkingVisual(evt.thinkingMs);
            if (evt.reasoning && !reasoningCard && currentBubble) {
              reasoningCard = createReasoningCard({
                text: evt.reasoning,
                thinkingMs: evt.thinkingMs,
                open: false,
                done: true,
              });
              currentBubble.bubble.insertBefore(reasoningCard.details, currentBubble.body);
            }
            if (evt.content) {
              if (!currentBubble) currentBubble = createAssistantBubble();
              currentBubble.body.replaceChildren(renderSafeMarkdown(evt.content));
              scrollMessagesToBottom();
            } else if (!evt.reasoning && !currentReasoning && currentBubble) {
              // Silent tool-only step without reasoning or text: remove placeholder bubble cleanly.
              currentBubble.bubble.remove();
            }
            currentBubble = null;
            currentText = "";
            currentReasoning = "";
            reasoningCard = null;
            thinkingPill = null;
          } else if (evt.type === "tool-start") {
            anyToolExecuted = true;
            toolCards.set(evt.callId, createToolCard(evt.name, evt.args));
          } else if (evt.type === "tool-done") {
            toolCards.get(evt.callId)?.update(evt.status, evt.result);
          } else if (evt.type === "step-limit") {
            appendStepLimitNotice(evt.maxSteps);
          }
        },
      });
      conversation.push(...res.turnMessages);
      persistCurrentThread();
      return {ok: true, anyToolExecuted};
    } catch (err) {
      finishThinkingVisual();
      if (currentBubble && !currentText && !currentReasoning) {
        currentBubble.bubble.remove();
      }
      if (err?.name === "AbortError") {
        appendErrorNotice(tr("agentStopped"));
      } else if (err instanceof AgentRateLimitError || err?.code === "RATE_LIMIT") {
        appendRateLimitNotice(err);
      } else {
        appendErrorNotice(tr("agentErrorPrefix", {message: err?.message || String(err)}));
      }
      persistCurrentThread();
      return {ok: false, anyToolExecuted};
    } finally {
      stopThinkTimer();
      running = false;
      activeAbort = null;
      if (pendingConfirmResolve) pendingConfirmResolve(false);
      syncHeaderAndBanner();
    }
  }

  async function continueTurn() {
    if (running || !conversation.length) return {ok: false, anyToolExecuted: false};
    return await executeTurnLoop(conversation.slice());
  }

  async function sendPrompt(text) {
    const trimmed = String(text ?? "").trim();
    if (!trimmed || running) return;
    if (!isAgentConfigured(config)) {
      // Preserve the drafted prompt in the input box so the user can hit Send immediately after configuring BYOK.
      if (inputEl && !inputEl.value.trim()) inputEl.value = trimmed;
      syncSettingsFormFromConfig();
      if (settingsStatus) {
        settingsStatus.textContent = tr("agentNeedConfigHint");
        settingsStatus.dataset.error = "true";
      }
      dialog?.showModal?.();
      return;
    }

    if (!activeThread) {
      activeThread = createThread({formula: currentFormulaSafe()});
      activeThread.customTitle = false;
    }
    invalidateContinueButtons();
    const userMsg = {role: "user", content: trimmed};
    conversation.push(userMsg);
    appendUserBubble(trimmed);
    persistCurrentThread();
    if (inputEl) inputEl.value = "";
    await executeTurnLoop(conversation.slice());
  }

  function openAndSend(text) {
    const trimmed = String(text ?? "").trim();
    setOpen(true, {persist: true, focus: !trimmed});
    if (trimmed) {
      void sendPrompt(trimmed);
    }
  }

  function readFormConfig() {
    return {
      provider: providerSelect.value,
      baseUrl: baseUrlInput.value.trim(),
      model: modelInput.value.trim(),
      apiKey: apiKeyInput.value.trim(),
      keyStorage: keyStorageSelect.value,
      approvalMode: approvalSelect.value,
      maxSteps: Number(maxStepsInput.value) || AGENT_DEFAULT_MAX_STEPS,
      temperature: config.temperature ?? 0.2,
    };
  }

  // Event bindings
  toggleBtn.addEventListener("click", () => setOpen(!drawerOpen, {persist: true}));
  mobileFabBtn?.addEventListener("click", () => setOpen(true, {persist: true}));
  closeBtn?.addEventListener("click", () => setOpen(false, {persist: true}));
  backdrop?.addEventListener("click", () => setOpen(false, {persist: true}));
  threadsBtn?.addEventListener("click", () => setThreadsPanelOpen(!threadsPanelOpen));
  newChatBtn?.addEventListener("click", startNewThread);
  threadsSearch?.addEventListener("input", renderThreadsList);
  exportMdBtn?.addEventListener("click", () => {
    if (!activeThread || !conversation.length) return;
    const md = formatThreadAsMarkdown({...activeThread, messages: conversation}, getLang());
    const safeSlug = (activeThread.title || "copilot-chat").replace(/[^\w\u4e00-\u9fff-]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 40) || "copilot-chat";
    triggerMarkdownDownload(`generativeqc-${safeSlug}.md`, md);
  });
  clearAllThreadsBtn?.addEventListener("click", () => {
    threads = saveAgentThreads([]);
    startNewThread();
  });

  skillsBtn?.addEventListener("click", openSkillsModal);
  skillsCloseBtn?.addEventListener("click", () => skillsDialog?.close?.());
  skillsDialog?.addEventListener("click", event => {
    if (event.target === skillsDialog) skillsDialog.close();
  });
  skillResetBtn?.addEventListener("click", resetSkillForm);
  skillForm?.addEventListener("submit", event => {
    event.preventDefault();
    try {
      const saved = upsertCustomSkill({
        id: skillEditIdInput?.value || "",
        title: skillTitleInput?.value || "",
        summary: skillSummaryInput?.value || "",
        tags: skillTagsInput?.value || "custom",
        content: skillContentInput?.value || "",
      });
      resetSkillForm();
      renderSkillsDialog();
      if (skillStatusEl && saved) {
        skillStatusEl.dataset.error = "false";
        skillStatusEl.textContent = tr("agentSkillSavedStatus", {title: saved.titleEn});
      }
    } catch (err) {
      if (skillStatusEl) {
        skillStatusEl.dataset.error = "true";
        skillStatusEl.textContent = err?.message || String(err);
      }
    }
  });

  settingsBtn?.addEventListener("click", () => openByokSettings({preferByokPreset: false}));
  configBannerBtn?.addEventListener("click", () => openByokSettings({preferByokPreset: false}));
  byokBannerBtn?.addEventListener("click", () => openByokSettings({preferByokPreset: true}));
  dialogClose?.addEventListener("click", () => dialog?.close?.());
  dialog?.addEventListener("click", event => {
    if (event.target === dialog) dialog.close();
  });

  providerSelect?.addEventListener("change", () => {
    const preset = getAgentProviderPreset(providerSelect.value);
    if (preset.id !== "custom") {
      baseUrlInput.value = preset.baseUrl;
      modelInput.value = preset.defaultModel;
    }
    syncProviderDocsLink(preset.id);
    if (settingsStatus) settingsStatus.textContent = "";
  });

  toggleKeyBtn?.addEventListener("click", () => {
    if (!apiKeyInput) return;
    const masked = apiKeyInput.type === "password";
    apiKeyInput.type = masked ? "text" : "password";
    toggleKeyBtn.setAttribute("aria-pressed", masked ? "true" : "false");
  });

  clearKeyBtn?.addEventListener("click", () => {
    clearAgentApiKey();
    apiKeyInput.value = "";
    config = {...config, apiKey: ""};
    syncHeaderAndBanner();
    if (settingsStatus) {
      settingsStatus.dataset.error = "false";
      settingsStatus.textContent = tr("agentKeyCleared");
    }
  });

  fetchModelsBtn?.addEventListener("click", async () => {
    const candidate = readFormConfig();
    if (settingsStatus) {
      settingsStatus.dataset.error = "false";
      settingsStatus.textContent = tr("agentFetchingModels");
    }
    fetchModelsBtn.disabled = true;
    try {
      const ids = await fetchAvailableModels(candidate);
      if (modelDatalist) {
        modelDatalist.replaceChildren();
        for (const id of ids) {
          const opt = document.createElement("option");
          opt.value = id;
          modelDatalist.append(opt);
        }
      }
      if (ids.length && (!modelInput.value.trim() || !ids.includes(modelInput.value.trim()))) {
        modelInput.value = ids[0];
      }
      if (settingsStatus) {
        settingsStatus.dataset.error = "false";
        settingsStatus.textContent = tr("agentFetchModelsOk", {count: ids.length});
      }
    } catch (err) {
      if (settingsStatus) {
        settingsStatus.dataset.error = "true";
        settingsStatus.textContent = tr("agentFetchModelsFailed", {message: err?.message || String(err)});
      }
    } finally {
      fetchModelsBtn.disabled = false;
    }
  });

  testBtn?.addEventListener("click", async () => {
    const candidate = readFormConfig();
    if (settingsStatus) {
      settingsStatus.dataset.error = "false";
      settingsStatus.textContent = tr("agentTestingConnection");
    }
    testBtn.disabled = true;
    try {
      const res = await testAgentConnection(candidate);
      if (settingsStatus) {
        settingsStatus.dataset.error = "false";
        settingsStatus.textContent = tr("agentTestOk", {
          model: res.model,
          ms: Math.round(res.latencyMs),
        });
      }
    } catch (err) {
      if (settingsStatus) {
        settingsStatus.dataset.error = "true";
        settingsStatus.textContent = tr("agentTestFailed", {message: err?.message || String(err)});
      }
    } finally {
      testBtn.disabled = false;
    }
  });

  saveBtn?.addEventListener("click", () => {
    const next = readFormConfig();
    config = saveAgentConfig(next);
    syncHeaderAndBanner();
    dialog?.close?.();
  });

  clearBtn?.addEventListener("click", () => {
    if (running) activeAbort?.abort();
    invalidateContinueButtons();
    if (activeThread) {
      threads = saveAgentThreads(deleteThread(threads, activeThread.id));
    }
    startNewThread();
  });

  stopBtn?.addEventListener("click", () => {
    activeAbort?.abort();
    if (pendingConfirmResolve) pendingConfirmResolve(false);
  });

  form.addEventListener("submit", event => {
    event.preventDefault();
    sendPrompt(inputEl.value);
  });

  inputEl?.addEventListener("keydown", event => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      sendPrompt(inputEl.value);
    }
  });

  quickChipsEl?.addEventListener("click", event => {
    const chip = event.target.closest("[data-agent-prompt-key]");
    if (!chip || running) return;
    const promptKey = chip.dataset.agentPromptKey;
    sendPrompt(tr(promptKey));
  });

  document.addEventListener("keydown", event => {
    if (event.key === "Escape" && drawerOpen && !dialog?.open && !skillsDialog?.open) {
      event.preventDefault();
      setOpen(false, {persist: true});
    }
  });

  // Restore the most recent active thread automatically across page reload.
  const savedActiveId = loadActiveThreadId();
  const initialThread = (savedActiveId && threads.find(t => t.id === savedActiveId)) || threads[0] || null;
  if (initialThread && initialThread.messages.length) {
    loadThreadIntoView(initialThread);
  } else {
    activeThread = createThread({formula: currentFormulaSafe()});
    activeThread.customTitle = false;
    renderThreadsList();
  }

  syncSettingsFormFromConfig();
  syncHeaderAndBanner();

  // Wide desktop smart-open (>= 1440px) only on first visit when user has never toggled/closed it.
  let savedPref = null;
  try {
    savedPref = localStorage.getItem(AGENT_DRAWER_PREF_KEY);
  } catch {
    savedPref = null;
  }
  if (globalThis.innerWidth >= 1440 && (savedPref === null || savedPref === "open")) {
    setOpen(true, {persist: false, focus: false});
  }

  return {
    isOpen: () => drawerOpen,
    setOpen,
    openAndSend,
    openSkillsModal,
    newThread: startNewThread,
    refreshLabels: () => {
      refreshProviderOptionLabels();
      syncHeaderAndBanner();
      renderThreadsList();
      if (skillsDialog?.open) renderSkillsDialog();
    },
  };
}
