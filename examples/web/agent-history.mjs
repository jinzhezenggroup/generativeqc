/** Persistent multi-thread AI Copilot chat history store.
 *
 * Pure ES module with zero DOM dependencies: stores conversations exclusively
 * in local browser storage with bounded thread/payload caps and quota-safe
 * pruning so nothing is ever uploaded to any server.
 */

export const AGENT_THREADS_KEY = "gqc.web.agent.threads.v1";
export const AGENT_ACTIVE_THREAD_KEY = "gqc.web.agent.activeThread.v1";
export const AGENT_MAX_THREADS = 50;
export const AGENT_MAX_MESSAGES_PER_THREAD = 120;
const MAX_TOOL_CONTENT_CHARS = 12000;
const MAX_REASONING_CHARS = 16000;

/** Generate a collision-resistant local thread ID. */
export function makeThreadId(now = Date.now()) {
  const rand = Math.random().toString(36).slice(2, 8);
  return `chat-${now.toString(36)}-${rand}`;
}

/** Derive a concise thread title from the first user prompt and optional molecule formula. */
export function deriveThreadTitle(firstUserPrompt, formula = "", maxLen = 42) {
  const cleanPrompt = String(firstUserPrompt ?? "").replace(/\s+/g, " ").trim();
  const cleanFormula = String(formula ?? "").trim();
  if (!cleanPrompt) {
    return cleanFormula ? `${cleanFormula} · Chat` : "New Chat";
  }
  const hasFormula = cleanFormula && cleanPrompt.toLowerCase().includes(cleanFormula.toLowerCase());
  const prefix = cleanFormula && !hasFormula ? `${cleanFormula} · ` : "";
  const combined = `${prefix}${cleanPrompt}`;
  if (combined.length <= maxLen) return combined;
  return `${combined.slice(0, Math.max(8, maxLen - 1)).trimEnd()}…`;
}

/** Sanitize and bound one message for safe JSON persistence. */
function sanitizeMessage(msg) {
  if (!msg || typeof msg !== "object" || !msg.role) return null;
  const role = String(msg.role);
  if (!["user", "assistant", "tool"].includes(role)) return null;
  let content = typeof msg.content === "string" ? msg.content : "";
  if (role === "tool" && content.length > MAX_TOOL_CONTENT_CHARS) {
    content = `${content.slice(0, MAX_TOOL_CONTENT_CHARS)}…`;
  }
  const out = {role, content};
  if (role === "assistant" && typeof msg.reasoning === "string" && msg.reasoning.trim()) {
    out.reasoning = msg.reasoning.length > MAX_REASONING_CHARS
      ? `${msg.reasoning.slice(0, MAX_REASONING_CHARS)}…`
      : msg.reasoning;
    if (Number.isFinite(msg.thinkingMs) && msg.thinkingMs > 0) {
      out.thinkingMs = Math.round(msg.thinkingMs);
    }
  }
  if (role === "assistant" && Array.isArray(msg.tool_calls) && msg.tool_calls.length) {
    out.tool_calls = msg.tool_calls.map((tc, i) => ({
      id: String(tc?.id || `call_${i}`),
      type: "function",
      function: {
        name: String(tc?.function?.name || ""),
        arguments: typeof tc?.function?.arguments === "string"
          ? tc.function.arguments
          : JSON.stringify(tc?.function?.arguments ?? {}),
      },
    }));
  }
  if (role === "tool") {
    if (msg.tool_call_id) out.tool_call_id = String(msg.tool_call_id);
    if (msg.name) out.name = String(msg.name);
  }
  return out;
}

/** Normalize a raw thread object loaded from storage or constructed in memory. */
export function normalizeThread(raw) {
  if (!raw || typeof raw !== "object") return null;
  const id = String(raw.id || "").trim() || makeThreadId();
  const createdAt = Number.isFinite(raw.createdAt) ? raw.createdAt : Date.now();
  const updatedAt = Number.isFinite(raw.updatedAt) ? raw.updatedAt : createdAt;
  const formula = typeof raw.formula === "string" ? raw.formula.trim().slice(0, 40) : "";
  const rawMsgs = Array.isArray(raw.messages) ? raw.messages : [];
  const messages = rawMsgs
    .map(sanitizeMessage)
    .filter(Boolean)
    .slice(-AGENT_MAX_MESSAGES_PER_THREAD);
  const firstUser = messages.find(m => m.role === "user")?.content ?? "";
  const title = typeof raw.title === "string" && raw.title.trim()
    ? raw.title.trim().slice(0, 80)
    : deriveThreadTitle(firstUser, formula);
  return {id, title, formula, createdAt, updatedAt, messages};
}

/** Create a fresh empty or pre-populated thread object. */
export function createThread({id, title = "", formula = "", messages = [], now = Date.now()} = {}) {
  return normalizeThread({
    id: id || makeThreadId(now),
    title,
    formula,
    createdAt: now,
    updatedAt: now,
    messages,
  });
}

/** Load persisted chat threads sorted newest-first. */
export function loadAgentThreads(store = globalThis.localStorage) {
  try {
    const raw = store?.getItem?.(AGENT_THREADS_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed
      .map(normalizeThread)
      .filter(Boolean)
      .sort((a, b) => b.updatedAt - a.updatedAt)
      .slice(0, AGENT_MAX_THREADS);
  } catch {
    return [];
  }
}

/** Persist chat threads with bounded count and quota-overflow pruning of oldest threads. */
export function saveAgentThreads(threads, store = globalThis.localStorage) {
  const normalized = (Array.isArray(threads) ? threads : [])
    .map(normalizeThread)
    .filter(Boolean)
    .sort((a, b) => b.updatedAt - a.updatedAt)
    .slice(0, AGENT_MAX_THREADS);

  if (!store?.setItem) return normalized;
  let candidate = normalized;
  while (candidate.length >= 0) {
    try {
      store.setItem(AGENT_THREADS_KEY, JSON.stringify(candidate));
      return candidate;
    } catch {
      if (candidate.length <= 1) {
        // Last resort: drop verbose tool payloads on the single remaining thread.
        if (candidate.length === 1) {
          const compact = {
            ...candidate[0],
            messages: candidate[0].messages.map(m => (m.role === "tool" ? {...m, content: "{}"} : m)),
          };
          try {
            store.setItem(AGENT_THREADS_KEY, JSON.stringify([compact]));
            return [compact];
          } catch {
            return [];
          }
        }
        return [];
      }
      // Drop the oldest quarter of threads to fit within localStorage quota.
      candidate = candidate.slice(0, Math.max(1, Math.floor(candidate.length * 0.75)));
    }
  }
  return candidate;
}

export function loadActiveThreadId(store = globalThis.localStorage) {
  try {
    return store?.getItem?.(AGENT_ACTIVE_THREAD_KEY) || null;
  } catch {
    return null;
  }
}

export function saveActiveThreadId(id, store = globalThis.localStorage) {
  try {
    if (id) store?.setItem?.(AGENT_ACTIVE_THREAD_KEY, String(id));
    else store?.removeItem?.(AGENT_ACTIVE_THREAD_KEY);
  } catch {
    // Ignore storage quota or private-browsing errors.
  }
}

/** Insert or update a thread and return a newly sorted, bounded thread list. */
export function upsertThread(threads, thread) {
  const norm = normalizeThread(thread);
  if (!norm) return Array.isArray(threads) ? threads.slice() : [];
  const next = (Array.isArray(threads) ? threads : []).filter(t => t.id !== norm.id);
  next.push(norm);
  return next.sort((a, b) => b.updatedAt - a.updatedAt).slice(0, AGENT_MAX_THREADS);
}

/** Rename a thread by ID and return the updated list. */
export function renameThread(threads, id, newTitle) {
  const clean = String(newTitle ?? "").trim().slice(0, 80);
  if (!clean) return Array.isArray(threads) ? threads.slice() : [];
  return (Array.isArray(threads) ? threads : []).map(t => (
    t.id === id ? {...t, title: clean, updatedAt: Date.now()} : t
  )).sort((a, b) => b.updatedAt - a.updatedAt);
}

/** Remove a thread by ID and return the updated list. */
export function deleteThread(threads, id) {
  return (Array.isArray(threads) ? threads : []).filter(t => t.id !== id);
}

/** Filter threads by title, molecular formula, or message body. */
export function filterThreads(threads, query = "") {
  const list = Array.isArray(threads) ? threads : [];
  const q = String(query ?? "").trim().toLowerCase();
  if (!q) return list;
  return list.filter(t => {
    if ((t.title || "").toLowerCase().includes(q)) return true;
    if ((t.formula || "").toLowerCase().includes(q)) return true;
    return (t.messages || []).some(m => (
      (m.role === "user" || m.role === "assistant") &&
      String(m.content || "").toLowerCase().includes(q)
    ));
  });
}

/** Export a conversation thread as clean, publication-friendly Markdown (preserving tables). */
export function formatThreadAsMarkdown(thread, lang = "zh") {
  const isZh = lang === "zh";
  const norm = normalizeThread(thread);
  if (!norm) return "";
  const lines = [];
  lines.push(`# ${norm.title || (isZh ? "AI 计算化学对话" : "AI Copilot Conversation")}`);
  lines.push("");
  if (norm.formula) {
    lines.push(isZh ? `- **分子**: ${norm.formula}` : `- **Molecule**: ${norm.formula}`);
  }
  lines.push(isZh
    ? `- **更新时间**: ${new Date(norm.updatedAt).toISOString()}`
    : `- **Updated**: ${new Date(norm.updatedAt).toISOString()}`);
  lines.push("");

  // Map tool_call_id -> tool result content for concise tool-call annotations.
  const toolResults = new Map();
  for (const m of norm.messages) {
    if (m.role === "tool" && m.tool_call_id) {
      toolResults.set(m.tool_call_id, m.content);
    }
  }

  for (const m of norm.messages) {
    if (m.role === "user") {
      lines.push(isZh ? "## 用户" : "## User");
      lines.push("");
      lines.push(m.content.trim());
      lines.push("");
    } else if (m.role === "assistant") {
      if (m.reasoning && m.reasoning.trim()) {
        const secLabel = Number.isFinite(m.thinkingMs) && m.thinkingMs > 0
          ? ` (${(m.thinkingMs / 1000).toFixed(1)} s)`
          : "";
        lines.push(`<details><summary>${isZh ? "思考过程" : "Reasoning"}${secLabel}</summary>`);
        lines.push("");
        lines.push(m.reasoning.trim());
        lines.push("");
        lines.push("</details>");
        lines.push("");
      }
      if (m.content && m.content.trim()) {
        lines.push(isZh ? "## AI 助手" : "## AI Copilot");
        lines.push("");
        lines.push(m.content.trim());
        lines.push("");
      }
      if (Array.isArray(m.tool_calls) && m.tool_calls.length) {
        lines.push(isZh ? "### 工具调用记录" : "### Tool Calls");
        for (const tc of m.tool_calls) {
          const name = tc.function?.name || "tool";
          const args = tc.function?.arguments || "{}";
          const resRaw = toolResults.get(tc.id) || "";
          const resPreview = resRaw.length > 240 ? `${resRaw.slice(0, 240)}…` : resRaw;
          lines.push(`- \`${name}(${args})\`${resPreview ? ` → \`${resPreview}\`` : ""}`);
        }
        lines.push("");
      }
    }
  }
  return lines.join("\n").trim() + "\n";
}
