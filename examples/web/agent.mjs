/** BYOK OpenAI-compatible LLM client and multi-step tool-calling agent runtime.
 *
 * Pure browser ES module with zero external dependencies and zero server relay:
 * API keys stay in the user's browser storage (localStorage or sessionStorage)
 * and requests go directly to the configured OpenAI-compatible endpoint.
 */

export const AGENT_CONFIG_KEY = "gqc.web.agent.config.v1";
export const AGENT_KEY_LOCAL = "gqc.web.agent.apiKey.v1";
export const AGENT_KEY_SESSION = "gqc.web.agent.apiKey.session.v1";
export const AGENT_DEFAULT_MAX_STEPS = 25;
export const AGENT_MAX_STEPS_CEILING = 100;
const AGENT_CONFIG_SCHEMA_VERSION = 2;

/** Curated OpenAI-compatible provider presets for 1-click BYOK setup. */
export const AGENT_PROVIDER_PRESETS = Object.freeze([
  Object.freeze({
    id: "deepseek",
    label: "DeepSeek",
    baseUrl: "https://api.deepseek.com/v1",
    defaultModel: "deepseek-chat",
    requiresKey: true,
    docsUrl: "https://platform.deepseek.com/api_keys",
  }),
  Object.freeze({
    id: "modelscope",
    label: "ModelScope (API-Inference)",
    labelZh: "ModelScope 魔搭 (API-Inference)",
    baseUrl: "https://api-inference.modelscope.cn/v1",
    defaultModel: "Qwen/Qwen4-35B-A3B",
    requiresKey: true,
    docsUrl: "https://modelscope.cn/my/myaccesstoken",
  }),
  Object.freeze({
    id: "siliconflow",
    label: "SiliconFlow",
    labelZh: "SiliconFlow 硅基流动",
    baseUrl: "https://api.siliconflow.cn/v1",
    defaultModel: "Qwen/Qwen2.5-72B-Instruct",
    requiresKey: true,
    docsUrl: "https://cloud.siliconflow.cn/account/ak",
  }),
  Object.freeze({
    id: "zhipu",
    label: "Zhipu BigModel",
    labelZh: "智谱 BigModel",
    baseUrl: "https://open.bigmodel.cn/api/paas/v4",
    defaultModel: "glm-4-flash",
    requiresKey: true,
    docsUrl: "https://open.bigmodel.cn/usercenter/apikeys",
  }),
  Object.freeze({
    id: "dashscope",
    label: "Alibaba DashScope",
    labelZh: "阿里云百炼 DashScope",
    baseUrl: "https://dashscope.aliyuncs.com/compatible-mode/v1",
    defaultModel: "qwen-plus",
    requiresKey: true,
    docsUrl: "https://bailian.console.aliyun.com/",
  }),
  Object.freeze({
    id: "openrouter",
    label: "OpenRouter",
    baseUrl: "https://openrouter.ai/api/v1",
    defaultModel: "qwen/qwen3-coder:free",
    requiresKey: true,
    docsUrl: "https://openrouter.ai/keys",
  }),
  Object.freeze({
    id: "openai",
    label: "OpenAI",
    baseUrl: "https://api.openai.com/v1",
    defaultModel: "gpt-4o-mini",
    requiresKey: true,
    docsUrl: "https://platform.openai.com/api-keys",
  }),
  Object.freeze({
    id: "gemini",
    label: "Google Gemini (OpenAI-compat)",
    baseUrl: "https://generativelanguage.googleapis.com/v1beta/openai",
    defaultModel: "gemini-2.5-flash",
    requiresKey: true,
    docsUrl: "https://aistudio.google.com/apikey",
  }),
  Object.freeze({
    id: "groq",
    label: "Groq",
    baseUrl: "https://api.groq.com/openai/v1",
    defaultModel: "llama-3.3-70b-versatile",
    requiresKey: true,
    docsUrl: "https://console.groq.com/keys",
  }),
  Object.freeze({
    id: "ollama",
    label: "Ollama (Local · No Key)",
    baseUrl: "http://127.0.0.1:11434/v1",
    defaultModel: "qwen2.5:7b",
    requiresKey: false,
    docsUrl: "https://ollama.com/",
  }),
  Object.freeze({
    id: "custom",
    label: "Custom OpenAI-Compatible",
    baseUrl: "",
    defaultModel: "",
    requiresKey: true,
    docsUrl: "",
  }),
  Object.freeze({
    id: "kilo-free",
    label: "Kilo Gateway (Free Trial · No Key)",
    labelZh: "Kilo Gateway（免 Key 免费体验 · 建议改用自有 Key）",
    baseUrl: "https://api.kilo.ai/api/gateway",
    defaultModel: "kilo-auto/free",
    requiresKey: false,
    isFreeCommunity: true,
    fallbackProviderId: "ovh-free",
    docsUrl: "https://kilo.ai/",
  }),
  Object.freeze({
    id: "ovh-free",
    label: "OVHcloud AI (Free Backup · No Key)",
    labelZh: "OVHcloud AI（免 Key 备用 · 限 2次/分）",
    baseUrl: "https://oai.endpoints.kepler.ai.cloud.ovh.net/v1",
    defaultModel: "gpt-oss-20b",
    requiresKey: false,
    isFreeCommunity: true,
    fallbackProviderId: "kilo-free",
    docsUrl: "https://endpoints.ai.cloud.ovh.net/",
  }),
]);

const providerById = new Map(AGENT_PROVIDER_PRESETS.map(p => [p.id, p]));

export function getAgentProviderPreset(id) {
  return providerById.get(String(id ?? "")) ?? providerById.get("custom");
}

/** Return true when the active configuration points to a zero-API-key free community trial endpoint. */
export function isFreeCommunityConfig(cfg) {
  if (!cfg || typeof cfg !== "object") return false;
  const preset = getAgentProviderPreset(cfg.provider);
  if (preset?.isFreeCommunity) return true;
  if (String(cfg.apiKey ?? "").trim()) return false;
  const url = String(cfg.baseUrl ?? "").trim().toLowerCase();
  return (
    url.includes("api.kilo.ai/api/gateway") ||
    url.includes("oai.endpoints.kepler.ai.cloud.ovh.net")
  );
}

/** Parse Retry-After seconds from HTTP headers (numeric seconds or HTTP-date) or error text.
 * Clamped to [1, 120] seconds; returns null if unavailable. */
export function parseRetryAfterSeconds(headers, errorBody = "") {
  const clamp = sec => Math.min(120, Math.max(1, sec));
  let rawHeader = null;
  if (headers) {
    if (typeof headers.get === "function") {
      rawHeader = headers.get("retry-after") ?? headers.get("Retry-After");
    } else if (typeof headers === "object") {
      rawHeader = headers["retry-after"] ?? headers["Retry-After"] ?? null;
    }
  }
  if (rawHeader !== null && rawHeader !== undefined) {
    const trimmed = String(rawHeader).trim();
    if (/^\d+(?:\.\d+)?$/.test(trimmed)) {
      const val = Number(trimmed);
      if (Number.isFinite(val) && val > 0) return clamp(val);
    } else if (trimmed) {
      const targetMs = Date.parse(trimmed);
      if (Number.isFinite(targetMs)) {
        const deltaSec = (targetMs - Date.now()) / 1000;
        if (deltaSec > 0) return clamp(deltaSec);
      }
    }
  }
  const text = String(errorBody ?? "");
  const match = text.match(/retry\s+(?:after|in)\s+(\d+(?:\.\d+)?)\s*s(?:ec(?:ond)?s?)?\b/i);
  if (match) {
    const val = Number(match[1]);
    if (Number.isFinite(val) && val > 0) return clamp(val);
  }
  return null;
}

/** Structured error thrown when rate-limit retries and free-tier failover are exhausted. */
export class AgentRateLimitError extends Error {
  constructor(
    message,
    {status = 429, retryAfterSec = null, providerId = "", isFreeCommunity = false, triedFallback = false} = {},
  ) {
    super(message);
    this.name = "AgentRateLimitError";
    this.code = "RATE_LIMIT";
    this.status = status;
    this.retryAfterSec = retryAfterSec;
    this.providerId = providerId;
    this.isFreeCommunity = Boolean(isFreeCommunity);
    this.triedFallback = Boolean(triedFallback);
  }
}

/** Validate an OpenAI-compatible base URL: HTTPS anywhere, HTTP strictly on loopback. */
export function validateAgentBaseUrl(rawUrl) {
  const trimmed = String(rawUrl ?? "").trim().replace(/\/+$/, "");
  if (!trimmed) throw new Error("LLM API Base URL is empty.");
  let parsed;
  try {
    parsed = new URL(trimmed);
  } catch {
    throw new Error(`Invalid LLM API Base URL: ${trimmed}`);
  }
  const host = parsed.hostname.toLowerCase();
  const isLoopback = host === "localhost" || host === "127.0.0.1" || host === "[::1]" || host === "::1";
  if (parsed.protocol !== "https:" && !(parsed.protocol === "http:" && isLoopback)) {
    throw new Error("LLM API Base URL must use HTTPS (or HTTP strictly on localhost/127.0.0.1).");
  }
  return trimmed;
}

/** Resolve the full /chat/completions URL from a user-provided base URL. */
export function resolveChatCompletionsUrl(rawBaseUrl) {
  const base = validateAgentBaseUrl(rawBaseUrl);
  if (/\/chat\/completions$/i.test(base)) return base;
  return `${base}/chat/completions`;
}

/** Resolve the OpenAI-compatible /models catalog URL from a user-provided base URL. */
export function resolveModelsUrl(rawBaseUrl) {
  const base = validateAgentBaseUrl(rawBaseUrl);
  if (/\/chat\/completions$/i.test(base)) {
    return base.replace(/\/chat\/completions$/i, "/models");
  }
  if (/\/models$/i.test(base)) return base;
  return `${base}/models`;
}

/** Default agent configuration: starts on zero-key Kilo Gateway free trial so first-time
 * users can test Copilot immediately while strongly recommending BYOK for privacy & limits. */
export function defaultAgentConfig() {
  const preset = getAgentProviderPreset("kilo-free");
  return {
    provider: preset.id,
    baseUrl: preset.baseUrl,
    model: preset.defaultModel,
    apiKey: "",
    keyStorage: "local", // "local" | "session"
    approvalMode: "smart", // "smart" | "always" | "auto"
    maxSteps: AGENT_DEFAULT_MAX_STEPS,
    temperature: 0.2,
  };
}

/** Load persisted BYOK agent configuration from browser storage. */
export function loadAgentConfig(
  localStore = globalThis.localStorage,
  sessionStore = globalThis.sessionStorage,
) {
  const defaults = defaultAgentConfig();
  let stored = {};
  try {
    const raw = localStore?.getItem?.(AGENT_CONFIG_KEY);
    if (raw) stored = JSON.parse(raw) || {};
  } catch {
    stored = {};
  }
  const keyStorage = stored.keyStorage === "session" ? "session" : "local";
  let apiKey = "";
  try {
    apiKey = keyStorage === "session"
      ? (sessionStore?.getItem?.(AGENT_KEY_SESSION) ?? "")
      : (localStore?.getItem?.(AGENT_KEY_LOCAL) ?? "");
  } catch {
    apiKey = "";
  }
  const provider = providerById.has(stored.provider) ? stored.provider : defaults.provider;
  const preset = getAgentProviderPreset(provider);
  const approvalMode = ["smart", "always", "auto"].includes(stored.approvalMode)
    ? stored.approvalMode
    : defaults.approvalMode;
  const legacyDefaultSteps = !stored.schemaVersion && stored.maxSteps === 8;
  const maxSteps = !legacyDefaultSteps && Number.isInteger(stored.maxSteps) &&
      stored.maxSteps >= 1 && stored.maxSteps <= AGENT_MAX_STEPS_CEILING
    ? stored.maxSteps
    : defaults.maxSteps;
  const temperature = Number.isFinite(stored.temperature) && stored.temperature >= 0 && stored.temperature <= 2
    ? stored.temperature
    : defaults.temperature;
  return {
    provider,
    baseUrl: typeof stored.baseUrl === "string" && stored.baseUrl.trim() ? stored.baseUrl.trim() : preset.baseUrl,
    model: typeof stored.model === "string" && stored.model.trim() ? stored.model.trim() : preset.defaultModel,
    apiKey,
    keyStorage,
    approvalMode,
    maxSteps,
    temperature,
  };
}

/** Persist BYOK agent configuration, keeping the API key in the chosen storage scope only. */
export function saveAgentConfig(
  config,
  localStore = globalThis.localStorage,
  sessionStore = globalThis.sessionStorage,
) {
  const keyStorage = config.keyStorage === "session" ? "session" : "local";
  const meta = {
    schemaVersion: AGENT_CONFIG_SCHEMA_VERSION,
    provider: providerById.has(config.provider) ? config.provider : "custom",
    baseUrl: String(config.baseUrl ?? "").trim(),
    model: String(config.model ?? "").trim(),
    keyStorage,
    approvalMode: ["smart", "always", "auto"].includes(config.approvalMode) ? config.approvalMode : "smart",
    maxSteps: Number.isInteger(config.maxSteps)
      ? Math.max(1, Math.min(AGENT_MAX_STEPS_CEILING, config.maxSteps))
      : AGENT_DEFAULT_MAX_STEPS,
    temperature: Number.isFinite(config.temperature) ? Math.max(0, Math.min(2, config.temperature)) : 0.2,
  };
  try {
    localStore?.setItem?.(AGENT_CONFIG_KEY, JSON.stringify(meta));
    const key = String(config.apiKey ?? "").trim();
    if (keyStorage === "session") {
      localStore?.removeItem?.(AGENT_KEY_LOCAL);
      if (key) sessionStore?.setItem?.(AGENT_KEY_SESSION, key);
      else sessionStore?.removeItem?.(AGENT_KEY_SESSION);
    } else {
      sessionStore?.removeItem?.(AGENT_KEY_SESSION);
      if (key) localStore?.setItem?.(AGENT_KEY_LOCAL, key);
      else localStore?.removeItem?.(AGENT_KEY_LOCAL);
    }
  } catch {
    // Private browsing or quota errors should not crash the workbench.
  }
  return {...meta, apiKey: String(config.apiKey ?? "").trim()};
}

/** Wipe saved API key from both localStorage and sessionStorage. */
export function clearAgentApiKey(
  localStore = globalThis.localStorage,
  sessionStore = globalThis.sessionStorage,
) {
  try {
    localStore?.removeItem?.(AGENT_KEY_LOCAL);
    sessionStore?.removeItem?.(AGENT_KEY_SESSION);
  } catch {
    // Ignore storage access errors.
  }
}

/** Check whether the current BYOK config has enough information to make a request. */
export function isAgentConfigured(config) {
  if (!config) return false;
  const baseUrl = String(config.baseUrl ?? "").trim();
  const model = String(config.model ?? "").trim();
  if (!baseUrl || !model) return false;
  const preset = getAgentProviderPreset(config.provider);
  const hostIsLocal = /^http:\/\/(?:127\.0\.0\.1|localhost|\[::1\])(?::\d+)?(?:\/|$)/i.test(baseUrl);
  if (preset.requiresKey && !hostIsLocal && !String(config.apiKey ?? "").trim()) {
    return false;
  }
  return true;
}

/** Build a concise single-block live workbench state anchor attached on the wire
 * to the latest user message so multi-turn LLMs always lock onto the newest built
 * molecule rather than anchoring on earlier molecules in the thread. */
export function formatLiveWorkbenchAnchor(snapshot, lang = "zh") {
  if (!snapshot || typeof snapshot !== "object") return "";
  const isZh = lang === "zh";
  const mol = snapshot.molecule;
  const parts = [];
  if (mol) {
    const s = mol.structure || {};
    const rev = Number.isInteger(s.revision) && s.revision > 0 ? ` · rev=${s.revision}` : "";
    const pg = mol.pointGroup ? `, ${mol.pointGroup}` : "";
    const head = isZh
      ? `当前 3D 工作台分子${rev}：${mol.formula || "未知"}（${mol.atomCount} 原子${pg}，电荷 ${mol.charge}，多重度 ${mol.multiplicity}`
      : `Active 3D Workbench Molecule${rev}: ${mol.formula || "unknown"} (${mol.atomCount} atoms${pg}, charge ${mol.charge}, mult ${mol.multiplicity}`;
    const details = [];
    if (s.source) details.push(`source=${s.source}`);
    if (s.title) details.push(`title="${s.title}"`);
    if (s.smiles) details.push(`smiles="${s.smiles}"`);
    if (Number.isInteger(s.fragmentCount)) {
      details.push(
        s.fragmentCount > 1 && Array.isArray(s.fragments)
          ? `fragments=${s.fragmentCount} [${s.fragments.join(" + ")}]`
          : `fragments=${s.fragmentCount}`,
      );
    }
    if (Number.isInteger(s.ringCount)) details.push(`rings=${s.ringCount}`);
    if (s.closeContacts > 0) details.push(`closeContacts=${s.closeContacts}`);
    parts.push(`${head}${details.length ? `, ${details.join(", ")}` : ""}${isZh ? "）" : ")"}`);
    if (Array.isArray(s.heavyBonds) && s.heavyBonds.length) {
      const preview = s.heavyBonds.slice(0, 24).join(", ");
      const more = s.heavyBonds.length > 24 || s.heavyBondsTruncated ? ", ..." : "";
      parts.push(isZh ? `重原子键连：${preview}${more}` : `Heavy-atom bonds: ${preview}${more}`);
    }
  } else {
    parts.push(isZh ? "当前 3D 工作台暂无已加载分子。" : "No molecule is currently loaded in the 3D workbench.");
  }
  const draft = snapshot.pendingDraft;
  if (draft && typeof draft === "object") {
    const draftNotes = [];
    if (draft.sketch2d) {
      draftNotes.push(`2D Sketcher(${draft.sketch2d.formula || `${draft.sketch2d.totalAtoms} atoms`})`);
    }
    if (draft.sketcherOcl?.smiles) {
      draftNotes.push(`OpenChemLib 2D(smiles="${draft.sketcherOcl.smiles}")`);
    }
    if (draft.smilesInput?.smiles) {
      draftNotes.push(`SMILES input("${draft.smilesInput.smiles}")`);
    }
    if (draftNotes.length) {
      parts.push(
        isZh
          ? `未发送到 3D 的草稿：${draftNotes.join("；")}（如用户指刚画/刚输入的分子，请先调用 edit_geometry_and_symmetry({action:"apply_pending_draft"})）`
          : `Unsent draft detected: ${draftNotes.join("; ")} (if the user refers to what they just drew/typed, call edit_geometry_and_symmetry({action:"apply_pending_draft"}) first)`,
      );
    }
  }
  if (!parts.length) return "";
  return isZh
    ? `\n\n[实时工作台状态（若与上文旧分子不同，务必以此为准）] ${parts.join(" | ")}`
    : `\n\n[Live Workbench State (always overrides earlier turns if molecule changed)] ${parts.join(" | ")}`;
}

/** Build the compact computational-chemistry system prompt with a live workbench snapshot
 * and an optional tiny progressive-disclosure QC skills index. */
export function buildAgentSystemPrompt(snapshot, lang = "zh", skillsIndexText = "") {
  const isZh = lang === "zh";
  const snapshotJson = JSON.stringify(snapshot ?? {}, null, 2);
  const skillsSection = String(skillsIndexText ?? "").trim();
  if (isZh) {
    return [
      "你是集成在 GenerativeQC Browser Workbench 中的计算化学与量子化学 AI 助手。",
      "你可以通过提供的工具直接读取工作台状态、构建/修改分子、查询可用方法与基组、执行对称性/加删氢/构型清理、按需加载计算化学技能 SOP、运行真实计算（浏览器 WASM/WebGPU、DPA4-OMol25 / HARP 机器学习势或本地原生引擎）、执行 CI-NEB / P-RFO 过渡态搜索与 IRC 路径验证、切换 3D 轨道/ESP/振动可视化、比较历史记录并生成规范报告。",
      "",
      "工作原则：",
      "1. 严禁编造计算结果、能量、频率或不存在的方法/基组名。不确定支持哪些方法时，先调用 list_available_methods。",
      "2. 始终以最新快照中的 molecule.structure（smiles、heavyBonds、attachedH、fragments、ringCount、title、source、revision）识别当前分子，绝不沿用历史轮次里的旧分子；若快照包含 pendingDraft 且用户提到刚画/刚输入的分子，先调用 edit_geometry_and_symmetry({action:'apply_pending_draft'}) 将其同步到 3D。需要精确三维坐标时调用 get_workbench_state({include_xyz:true})。",
      "3. 需要几何数值（键长、键角、二面角）时调用 measure_geometry，不要心算三维坐标。",
      "4. 回答能量和几何量时给出明确单位（Eh、eV、kcal/mol、Å、°、cm⁻¹）。",
      "5. 讲解 HOMO/LUMO 轨道、静电势 (ESP) 或简正振动模式时，主动调用 visualize_result 联动 3D 画布，让用户边看边懂。",
      "6. 若用户要求多步流程（例如先用 DPA4-Nano 优化并检查虚频，再切 DFT 算单点），按步骤调用工具，确认前一步结果后再继续。",
      "7. 如果用户拒绝了某次高耗时计算确认，尊重用户决定并给出替代方案（如改用更轻量的 DPA4-Nano、GFN1-xTB 或更小基组）。",
      "8. 构建碳笼（C60/C70/C20）、纳米结构（碳纳米管 CNT/石墨烯/晕苯/芘）、高分子链（PEG 聚醚/烷烃/聚乙炔）、金属有机或大环（二茂铁/卟啉/18-冠-6/金刚烷/立方烷/配合物）或任意具名化合物（如咖啡因/阿司匹林/紫杉醇/胆固醇）时，优先调用 build_molecule（离线精确 3D 生成 + PubChem 3D 检索），切勿手写猜测 SMILES 或 XYZ；需要嫁接取代基、替换元素、微调键长/键角/二面角或组装双分子复合物时，使用 modify_molecule。",
      "9. 对于第 4 周期与第一过渡系元素（K–Kr, Z=19–36，如二茂铁中的 Fe），工作台原生支持 PBE/def2-SVP、r²SCAN/def2-SVP、B3LYP/def2-SVP、def2-TZVP、def2-TZVPP、STO-3G（含 H–Kr RI-J/RI-JK 辅助基组）以及 GFN2-xTB；而 r²SCAN-3c 内置 def2-mTZVPP 仅限 H–Ar (Z=1–18)，含过渡金属时请直接选用 PBE/def2-SVP、r²SCAN/def2-SVP 或 GFN2-xTB。",
      "10. **反应与过渡态推荐方法（原创方法 HARP + GQC-Rxn-3c）**：`harp` 与 `gqc-rxn-3c` 同列工作台「原创方法（GenerativeQC）」。① **第一性原理 DFT 算反应/能垒/过渡态**：首选 `method='gqc-rxn-3c'`（GenerativeQC 原创力监督范围分离杂化复合泛函，内置 `ma-def2-SVP-pol + def2-ECP + D4 + 1-SRB`，覆盖 H–La 与 Hf–Rn 全部 72 种元素、支持任意电荷/自旋，是最适合算化学反应的 DFT 泛函），可直接用于 `run_reaction_path({kind:'neb'|'irc', method:'gqc-rxn-3c'})`、`run_calculation({mode:'ts'})` 或对快速初筛结果做 DFT 精修/单点提级。② **快速机器学习势搜索中性单重态 H/C/N/O 过渡态**：优先选用 `method='harp'`（内置共享权重解析 HVP Hessian，经 HORM Transition1x ωB97X/6-31G(d) 反应与过渡态数据训练）。完整推荐流程：若提供反应物与产物（或使用内置示例 `hcn-hnc`、`ch3nc-ch3cn`、`h2co-h2-co`），调用 `run_reaction_path({kind:'neb', method:'harp'|'gqc-rxn-3c', ..., refine_ts:true})` 自动完成 IDPP + CI-NEB 与 P-RFO 一阶鞍点精修；若已有 TS 初猜，先 `configure_calculation({method:'harp'|'gqc-rxn-3c'})` 再 `run_calculation({mode:'ts'})`；随后检查 `ts.verified === true` 与唯一虚频，调用 `visualize_result({view:'vibration', mode_index: ...})` 动画展示虚频，并用 `run_reaction_path({kind:'irc', method:...})` 验证双向 IRC 连通性。若体系含非 H/C/N/O 元素、净电荷非 0 或自旋多重度 > 1，明确提示超出 HARP 验证域并优先改用 `gqc-rxn-3c`（DFT）或 `dpa4-neo-omol25` / `gfn2-xtb`。",
      ...(skillsSection ? ["", skillsSection] : []),
      "",
      "当前工作台实时快照（只读）：",
      "```json",
      snapshotJson,
      "```",
    ].join("\n");
  }
  return [
    "You are the computational & quantum chemistry AI Copilot inside GenerativeQC Browser Workbench.",
    "You can use your tools to inspect workbench state, build/load molecules, query supported methods/basis sets, edit geometry/symmetry, load on-demand QC workflow skills, execute real calculations (browser WASM/WebGPU, DPA4-OMol25 / HARP MLIPs, or connected local native server), run CI-NEB / P-RFO transition-state searches and IRC verification, control 3D orbital/ESP/vibration visualizations, compare saved history runs, and export reports.",
    "",
    "Operating guidelines:",
    "1. Never fabricate energies, frequencies, forces, or unsupported method/basis names. Call list_available_methods when unsure.",
    "2. Always identify the active molecule from the latest snapshot's molecule.structure (smiles, heavyBonds, attachedH, fragments, ringCount, title, source, revision) rather than older molecules from prior turns. If pendingDraft is present and the user refers to what they just drew/typed, call edit_geometry_and_symmetry({action:'apply_pending_draft'}) first. Call get_workbench_state({include_xyz:true}) whenever you need full 3D coordinates.",
    "3. Call measure_geometry for bond lengths, angles, or dihedrals instead of doing mental 3D math.",
    "4. Always include explicit physical units (Eh, eV, kcal/mol, Å, deg, cm^-1).",
    "5. When explaining HOMO/LUMO orbitals, ESP maps, or vibrational modes, call visualize_result so the 3D viewport updates alongside your explanation.",
    "6. For multi-step workflows (e.g., optimize with DPA4-Nano, verify zero imaginary frequencies, then run DFT single-point), execute step by step and inspect each result before proceeding.",
    "7. If the user declines a heavy-calculation confirmation, respect it and suggest a lighter alternative (e.g. DPA4-Nano, GFN1-xTB, or a smaller basis).",
    "8. When building cages (C60/C70/C20), nanostructures (CNT/graphene/coronene/pyrene), polymers (PEG/alkane/polyacetylene), organometallics/macrocycles (ferrocene/porphine/18-crown-6/adamantane/cubane/coordination complexes), or named compounds (e.g. caffeine, aspirin, paclitaxel, cholesterol), prefer build_molecule (exact offline 3D library + PubChem 3D lookup) over guessing SMILES/XYZ; use modify_molecule for programmatic 3D fragment grafting, element replacement, internal-coordinate edits, and 2-molecule complex assembly.",
    "9. For 4th-row and 1st-row transition metals (K–Kr, Z=19–36, e.g. Fe in ferrocene), PBE/def2-SVP, r²SCAN/def2-SVP, B3LYP/def2-SVP, def2-TZVP, def2-TZVPP, STO-3G (with H–Kr RI-J/RI-JK fitting), and GFN2-xTB run natively in WASM; r²SCAN-3c's built-in def2-mTZVPP covers H–Ar (Z=1–18) only, so pick PBE/def2-SVP, r²SCAN/def2-SVP, or GFN2-xTB for transition-metal systems.",
    "10. **Reaction & Transition-State Original Methods (GQC-Rxn-3c & HARP)**: Both `gqc-rxn-3c` and `harp` are listed under Original Methods (GenerativeQC). (a) **First-principles DFT for chemical reactions, barriers, TS, NEB, and IRC**: prefer `method='gqc-rxn-3c'` (GenerativeQC's original force-supervised range-separated hybrid composite functional with built-in `ma-def2-SVP-pol + def2-ECP + D4 + 1-SRB`, covering 72 elements H–La & Hf–Rn and arbitrary charge/spin) — ideal both for direct DFT reaction paths/TSs and for refining HARP/xTB transition states and barriers. (b) **Fast reactive MLIP for neutral singlet H/C/N/O TS search**: prefer `method='harp'` (Hessian-aware DPA3-EFH trained on HORM Transition1x ωB97X/6-31G(d) with shared-weight analytic HVP Hessians). Given reactant + product (or built-in presets `hcn-hnc`, `ch3nc-ch3cn`, `h2co-h2-co`), call `run_reaction_path({kind:'neb', method:'harp'|'gqc-rxn-3c', ..., refine_ts:true})` to run IDPP + CI-NEB and immediately refine the climbing-image peak with P-RFO; from an existing TS guess, call `configure_calculation({method:'harp'|'gqc-rxn-3c'})` then `run_calculation({mode:'ts'})`; verify `ts.verified === true` and a single imaginary frequency, animate it via `visualize_result({view:'vibration', mode_index: ...})`, and confirm R ↔ TS ↔ P connectivity with `run_reaction_path({kind:'irc', method:...})`. For charged, open-shell, or non-H/C/N/O reactions, inform the user it is outside HARP's validated domain and prefer `gqc-rxn-3c` (DFT) or `dpa4-neo-omol25` / `gfn2-xtb` instead.",
    ...(skillsSection ? ["", skillsSection] : []),
    "",
    "Live workbench snapshot (read-only):",
    "```json",
    snapshotJson,
    "```",
  ].join("\n");
}

/** Merge OpenAI streamed tool_call delta fragments into the accumulator map. */
function mergeToolCallDeltas(accumulator, deltas) {
  if (!Array.isArray(deltas)) return;
  for (const part of deltas) {
    const idx = Number.isInteger(part?.index) ? part.index : accumulator.size;
    let entry = accumulator.get(idx);
    if (!entry) {
      entry = {
        id: part?.id || `call_${idx}`,
        type: "function",
        function: {name: "", arguments: ""},
      };
      accumulator.set(idx, entry);
    }
    if (part?.id) entry.id = part.id;
    if (part?.function?.name) entry.function.name += part.function.name;
    if (part?.function?.arguments) entry.function.arguments += part.function.arguments;
  }
}

/** Format an informative error message from a non-2xx OpenAI-compatible HTTP response. */
async function readHttpErrorText(response) {
  let rawText = "";
  let detail = "";
  try {
    rawText = await response.text();
    try {
      const parsed = JSON.parse(rawText);
      detail = parsed?.error?.message || parsed?.message || rawText;
    } catch {
      detail = rawText;
    }
  } catch {
    rawText = "";
    detail = "";
  }
  const snippet = String(detail).trim().slice(0, 260);
  return {
    rawText,
    message: snippet
      ? `HTTP ${response.status}: ${snippet}`
      : `HTTP ${response.status} ${response.statusText || ""}`.trim(),
  };
}

async function readHttpError(response) {
  const {message} = await readHttpErrorText(response);
  return new Error(message);
}

function sleepAbortable(ms, signal) {
  if (signal?.aborted) {
    return Promise.reject(new DOMException("Aborted", "AbortError"));
  }
  return new Promise((resolve, reject) => {
    const onAbort = () => {
      clearTimeout(timer);
      reject(new DOMException("Aborted", "AbortError"));
    };
    const timer = setTimeout(() => {
      signal?.removeEventListener?.("abort", onAbort);
      resolve();
    }, ms);
    signal?.addEventListener?.("abort", onAbort, {once: true});
  });
}

const RATE_LIMIT_STATUSES = new Set([429, 402, 503]);

/** Execute /chat/completions fetch with abortable backoff retry and free-trial failover
 * (kilo-free <-> ovh-free). Omits Authorization header when apiKey is empty. */
async function fetchChatWithRateLimitHandling(config, {messages, tools = []}, options = {}) {
  const fetchImpl = options.fetch ?? globalThis.fetch;
  if (typeof fetchImpl !== "function") {
    throw new Error("fetch() is unavailable in this environment.");
  }
  const sleepFn = options.sleep ?? sleepAbortable;
  const initialIsFree = isFreeCommunityConfig(config);
  let activeConfig = config;
  let triedFallback = false;
  let retriedCurrent = false;

  while (true) {
    const url = resolveChatCompletionsUrl(activeConfig.baseUrl);
    const headers = {"Content-Type": "application/json"};
    const key = String(activeConfig.apiKey ?? "").trim();
    if (key) headers.Authorization = `Bearer ${key}`;

    const body = {
      model: String(activeConfig.model ?? "").trim(),
      messages,
      stream: options.stream !== false,
      temperature: Number.isFinite(activeConfig.temperature) ? activeConfig.temperature : 0.2,
    };
    if (tools.length) {
      body.tools = tools;
      body.tool_choice = "auto";
    }

    let response;
    try {
      response = await fetchImpl(url, {
        method: "POST",
        headers,
        body: JSON.stringify(body),
        signal: options.signal,
      });
    } catch (error) {
      if (error?.name === "AbortError") throw error;
      throw new Error(`Network/CORS request failed for ${url}: ${error?.message || error}`);
    }

    if (response.ok) {
      return {response, effectiveModel: body.model, effectiveProvider: activeConfig.provider || ""};
    }

    if (!RATE_LIMIT_STATUSES.has(response.status)) {
      throw await readHttpError(response);
    }

    const {rawText, message: httpMsg} = await readHttpErrorText(response);
    const retryAfterSec = parseRetryAfterSeconds(response.headers, rawText);
    const currentProviderId = String(activeConfig.provider ?? "");
    const currentIsFree = isFreeCommunityConfig(activeConfig);
    const currentPreset = getAgentProviderPreset(currentProviderId);
    const fallbackId = currentIsFree ? currentPreset?.fallbackProviderId : null;
    const fallbackPreset = fallbackId ? getAgentProviderPreset(fallbackId) : null;

    const doFailover = () => {
      const fromProvider = currentProviderId;
      activeConfig = {
        ...activeConfig,
        provider: fallbackPreset.id,
        baseUrl: fallbackPreset.baseUrl,
        model: fallbackPreset.defaultModel,
        apiKey: "",
      };
      triedFallback = true;
      retriedCurrent = false;
      options.onRateLimitEvent?.({
        kind: "failover",
        fromProvider,
        toProvider: fallbackPreset.id,
        retryAfterSec,
        status: response.status,
      });
    };

    // Seamless failover on free community endpoints when retry-after is unknown/long or a retry already failed.
    if (fallbackPreset && !triedFallback && (retryAfterSec === null || retryAfterSec > 8 || retriedCurrent)) {
      doFailover();
      continue;
    }

    // One short abortable backoff retry when Retry-After is absent or <= 10s.
    if (!retriedCurrent && (retryAfterSec ?? 3) <= 10) {
      const delayMs = Math.min(10000, Math.max(1500, Math.round((retryAfterSec ?? 2.5) * 1000)));
      options.onRateLimitEvent?.({
        kind: "retry",
        delayMs,
        retryAfterSec,
        providerId: currentProviderId,
        status: response.status,
      });
      await sleepFn(delayMs, options.signal);
      retriedCurrent = true;
      continue;
    }

    // If a short retry wasn't attempted because retryAfterSec > 10s, still try backup free provider if available.
    if (fallbackPreset && !triedFallback) {
      doFailover();
      continue;
    }

    throw new AgentRateLimitError(httpMsg, {
      status: response.status,
      retryAfterSec,
      providerId: currentProviderId,
      isFreeCommunity: initialIsFree || currentIsFree,
      triedFallback,
    });
  }
}

/** Create a streaming splitter that separates inline `<think>...</think>` blocks
 * from normal answer content, safely handling tag boundaries split across chunks. */
export function createThinkTagSplitter({onContent = () => {}, onReasoning = () => {}} = {}) {
  const OPEN_TAG = "<think>";
  const CLOSE_TAG = "</think>";
  let inThink = false;
  let pending = "";
  let emittedContent = false;

  const partialSuffixLen = (text, tag) => {
    const lower = text.toLowerCase();
    const maxCheck = Math.min(text.length, tag.length - 1);
    for (let len = maxCheck; len >= 1; len--) {
      if (lower.endsWith(tag.slice(0, len))) return len;
    }
    return 0;
  };

  const emitAnswer = text => {
    if (!text) return;
    let clean = text;
    if (!emittedContent) {
      clean = clean.replace(/^\n+/, "");
      if (!clean) return;
    }
    emittedContent = true;
    onContent(clean);
  };

  return {
    push(chunk) {
      if (typeof chunk !== "string" || !chunk.length) return;
      pending += chunk;
      while (pending.length) {
        const lower = pending.toLowerCase();
        if (!inThink) {
          const idx = lower.indexOf(OPEN_TAG);
          if (idx >= 0) {
            if (idx > 0) emitAnswer(pending.slice(0, idx));
            pending = pending.slice(idx + OPEN_TAG.length);
            inThink = true;
            continue;
          }
          const keep = partialSuffixLen(pending, OPEN_TAG);
          const safeLen = pending.length - keep;
          if (safeLen > 0) {
            emitAnswer(pending.slice(0, safeLen));
            pending = pending.slice(safeLen);
          }
          break;
        } else {
          const idx = lower.indexOf(CLOSE_TAG);
          if (idx >= 0) {
            if (idx > 0) onReasoning(pending.slice(0, idx));
            pending = pending.slice(idx + CLOSE_TAG.length);
            inThink = false;
            continue;
          }
          const keep = partialSuffixLen(pending, CLOSE_TAG);
          const safeLen = pending.length - keep;
          if (safeLen > 0) {
            onReasoning(pending.slice(0, safeLen));
            pending = pending.slice(safeLen);
          }
          break;
        }
      }
    },
    flush() {
      if (!pending.length) return;
      const tail = pending;
      pending = "";
      if (inThink) onReasoning(tail);
      else emitAnswer(tail);
    },
  };
}

/** Extract provider-specific reasoning delta text (DeepSeek, Qwen/ModelScope, OpenRouter, Ollama). */
function extractReasoningField(obj) {
  if (!obj || typeof obj !== "object") return "";
  if (typeof obj.reasoning_content === "string" && obj.reasoning_content.length) {
    return obj.reasoning_content;
  }
  if (typeof obj.reasoning === "string" && obj.reasoning.length) {
    return obj.reasoning;
  }
  return "";
}

/** Stream one OpenAI-compatible /chat/completions response, supporting SSE, reasoning streams,
 * inline `<think>...</think>` tags, rate-limit retry/failover, and non-streaming JSON fallback. */
export async function streamChatCompletion(config, {messages, tools = []}, options = {}) {
  const {response, effectiveModel} = await fetchChatWithRateLimitHandling(
    config,
    {messages, tools},
    options,
  );

  let content = "";
  let reasoning = "";
  const emitContent = text => {
    content += text;
    options.onDelta?.(text);
  };
  const emitReasoning = text => {
    reasoning += text;
    options.onReasoningDelta?.(text);
  };
  const splitter = createThinkTagSplitter({
    onContent: emitContent,
    onReasoning: emitReasoning,
  });

  const contentType = String(response.headers?.get?.("content-type") ?? "").toLowerCase();
  const isSse = contentType.includes("text/event-stream");
  if (!isSse || !response.body || typeof response.body.getReader !== "function") {
    const json = await response.json();
    const msg = json?.choices?.[0]?.message ?? {};
    const rawReasoning = extractReasoningField(msg);
    if (rawReasoning) emitReasoning(rawReasoning);
    const rawContent = typeof msg.content === "string" ? msg.content : "";
    if (rawContent) {
      splitter.push(rawContent);
      splitter.flush();
    }
    const toolCalls = Array.isArray(msg.tool_calls)
      ? msg.tool_calls.map((tc, i) => ({
        id: tc.id || `call_${i}`,
        type: "function",
        function: {
          name: tc.function?.name || "",
          arguments: typeof tc.function?.arguments === "string"
            ? tc.function.arguments
            : JSON.stringify(tc.function?.arguments ?? {}),
        },
      }))
      : [];
    return {
      content,
      reasoning,
      toolCalls,
      usage: json?.usage ?? null,
      model: json?.model ?? effectiveModel,
    };
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let resolvedModel = effectiveModel;
  let usage = null;
  const toolAcc = new Map();

  const processLine = rawLine => {
    const line = rawLine.trim();
    if (!line || !line.startsWith("data:")) return;
    const payload = line.slice(5).trim();
    if (!payload || payload === "[DONE]") return;
    let chunk;
    try {
      chunk = JSON.parse(payload);
    } catch {
      return;
    }
    if (chunk.model) resolvedModel = chunk.model;
    if (chunk.usage) usage = chunk.usage;
    const choice = chunk.choices?.[0];
    if (!choice) return;
    const delta = choice.delta ?? choice.message ?? {};
    const reasoningChunk = extractReasoningField(delta);
    if (reasoningChunk) emitReasoning(reasoningChunk);
    if (typeof delta.content === "string" && delta.content.length) {
      splitter.push(delta.content);
    }
    if (delta.tool_calls) {
      mergeToolCallDeltas(toolAcc, delta.tool_calls);
    }
  };

  try {
    while (true) {
      const {done, value} = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, {stream: true});
      const lines = buffer.split(/\r?\n/);
      buffer = lines.pop() ?? "";
      for (const line of lines) processLine(line);
    }
    if (buffer.trim()) processLine(buffer);
    splitter.flush();
  } finally {
    reader.releaseLock();
  }

  const toolCalls = [...toolAcc.entries()]
    .sort((a, b) => a[0] - b[0])
    .map(([, entry]) => entry);
  return {content, reasoning, toolCalls, usage, model: resolvedModel};
}

/** Fetch live model IDs from the configured OpenAI-compatible /models endpoint. */
export async function fetchAvailableModels(config, options = {}) {
  const fetchImpl = options.fetch ?? globalThis.fetch;
  if (typeof fetchImpl !== "function") {
    throw new Error("fetch() is unavailable in this environment.");
  }
  const url = resolveModelsUrl(config.baseUrl);
  const headers = {};
  const key = String(config.apiKey ?? "").trim();
  if (key) headers.Authorization = `Bearer ${key}`;
  let response;
  try {
    response = await fetchImpl(url, {headers, signal: options.signal});
  } catch (error) {
    if (error?.name === "AbortError") throw error;
    throw new Error(`Network/CORS request failed for ${url}: ${error?.message || error}`);
  }
  if (!response.ok) {
    throw await readHttpError(response);
  }
  const json = await response.json();
  const list = Array.isArray(json?.data) ? json.data : Array.isArray(json) ? json : [];
  const ids = [...new Set(
    list
      .map(item => (typeof item === "string" ? item : item?.id || item?.name || ""))
      .map(s => String(s).trim())
      .filter(Boolean),
  )];
  return ids;
}

/** Run a single lightweight connectivity probe against the configured BYOK endpoint. */
export async function testAgentConnection(config, options = {}) {
  const started = performance.now();
  const res = await streamChatCompletion(
    {...config, temperature: 0},
    {
      messages: [{role: "user", content: "Reply with OK."}],
      tools: [],
    },
    {fetch: options.fetch, signal: options.signal, stream: false},
  );
  return {
    ok: true,
    model: res.model || config.model,
    latencyMs: Math.max(0, performance.now() - started),
    reply: res.content.slice(0, 80),
  };
}

/** Execute a multi-step tool-calling agent turn with confirmation gates and step caps.
 *
 * ``messages`` is the prior user/assistant conversation history (without system prompt).
 * Returns the newly appended messages for this turn (assistant + tool messages).
 */
export async function runAgentTurn({
  config,
  messages,
  getSnapshot,
  getSkillsIndex,
  tools = [],
  lang = "zh",
  maxSteps = config?.maxSteps ?? AGENT_DEFAULT_MAX_STEPS,
  requireConfirmation = async () => true,
  onEvent = () => {},
  fetch: fetchImpl,
  sleep,
  signal,
}) {
  const toolByName = new Map(tools.map(t => [t.name, t]));
  const openAiTools = tools.map(t => ({
    type: "function",
    function: {
      name: t.name,
      description: t.description,
      parameters: t.parameters,
    },
  }));

  const turnMessages = [];
  const stepCap = Math.max(1, Math.min(AGENT_MAX_STEPS_CEILING, Number(maxSteps) || AGENT_DEFAULT_MAX_STEPS));
  const approvalMode = config?.approvalMode || "smart";

  // Strip client-only UI metadata (e.g. reasoning, thinkingMs) before sending history to strict OpenAI APIs.
  const toWireMessage = m => {
    const base = {role: m.role, content: m.content ?? ""};
    if (m.role === "assistant" && Array.isArray(m.tool_calls) && m.tool_calls.length) {
      base.tool_calls = m.tool_calls;
    }
    if (m.role === "tool") {
      if (m.tool_call_id) base.tool_call_id = m.tool_call_id;
      if (m.name) base.name = m.name;
    }
    return base;
  };

  for (let step = 0; step < stepCap; step++) {
    if (signal?.aborted) {
      throw new DOMException("Aborted", "AbortError");
    }
    const snapshot = typeof getSnapshot === "function" ? await getSnapshot() : {};
    const skillsIndexText = typeof getSkillsIndex === "function" ? await getSkillsIndex(lang) : "";
    const systemPrompt = buildAgentSystemPrompt(snapshot, lang, skillsIndexText);
    const wireHistory = messages.map(toWireMessage);
    // Attach the live workbench molecule anchor to the latest user message on the wire
    // (never mutating stored chat history) so long multi-turn threads immediately reflect
    // newly built or edited molecules.
    const liveAnchor = formatLiveWorkbenchAnchor(snapshot, lang);
    if (liveAnchor && turnMessages.length === 0) {
      for (let i = wireHistory.length - 1; i >= 0; i--) {
        if (wireHistory[i].role === "user") {
          wireHistory[i] = {...wireHistory[i], content: `${wireHistory[i].content}${liveAnchor}`};
          break;
        }
      }
    }
    const requestMessages = [
      {role: "system", content: systemPrompt},
      ...wireHistory,
      ...turnMessages.map(toWireMessage),
    ];

    const stepStarted = performance.now();
    let thinkingDoneMs = null;
    onEvent({type: "assistant-start", step});
    const completion = await streamChatCompletion(
      config,
      {messages: requestMessages, tools: openAiTools},
      {
        fetch: fetchImpl,
        sleep,
        signal,
        stream: true,
        onRateLimitEvent: evt => onEvent({type: "rate-limit", step, ...evt}),
        onReasoningDelta: delta => onEvent({type: "reasoning-delta", step, delta}),
        onDelta: delta => {
          if (thinkingDoneMs === null) {
            thinkingDoneMs = Math.max(0, performance.now() - stepStarted);
          }
          onEvent({type: "text-delta", step, delta});
        },
      },
    );

    const thinkingMs = Math.round(thinkingDoneMs ?? Math.max(0, performance.now() - stepStarted));
    const assistantMsg = {
      role: "assistant",
      content: completion.content || "",
      ...(completion.reasoning ? {reasoning: completion.reasoning, thinkingMs} : {}),
      ...(completion.toolCalls.length ? {tool_calls: completion.toolCalls} : {}),
    };
    turnMessages.push(assistantMsg);
    onEvent({
      type: "assistant-done",
      step,
      content: assistantMsg.content,
      reasoning: completion.reasoning || "",
      thinkingMs,
      toolCalls: completion.toolCalls,
      model: completion.model,
    });

    if (!completion.toolCalls.length) {
      onEvent({type: "done", steps: step + 1, turnMessages});
      return {turnMessages, steps: step + 1, hitStepLimit: false};
    }

    for (const tc of completion.toolCalls) {
      if (signal?.aborted) {
        throw new DOMException("Aborted", "AbortError");
      }
      const name = tc.function?.name || "";
      const tool = toolByName.get(name);
      let args = {};
      let parseError = null;
      try {
        const rawArgs = String(tc.function?.arguments ?? "").trim();
        args = rawArgs ? JSON.parse(rawArgs) : {};
      } catch (err) {
        parseError = `Invalid JSON arguments for ${name}: ${err?.message || err}`;
      }

      onEvent({type: "tool-start", step, callId: tc.id, name, args});

      let resultObj;
      let status = "ok";
      if (!tool) {
        status = "error";
        resultObj = {error: `Unknown tool: ${name}`};
      } else if (parseError) {
        status = "error";
        resultObj = {error: parseError};
      } else {
        let shouldAsk = false;
        let confirmReason = "";
        if (tool.mutatesCompute) {
          if (approvalMode === "always") {
            shouldAsk = true;
            confirmReason = "approval_mode_always";
          } else if (approvalMode === "smart" && typeof tool.needsConfirmation === "function") {
            const check = tool.needsConfirmation(args, snapshot);
            if (check && check.confirm) {
              shouldAsk = true;
              confirmReason = check.reason || "heavy_calculation";
            }
          }
        }
        let approved = true;
        if (shouldAsk) {
          onEvent({type: "tool-confirm", step, callId: tc.id, name, args, reason: confirmReason});
          approved = Boolean(await requireConfirmation({callId: tc.id, name, args, reason: confirmReason, snapshot}));
        }
        if (!approved) {
          status = "declined";
          resultObj = {
            declined: true,
            message: "User declined running this calculation. Suggest a faster/lighter alternative or ask how they want to proceed.",
          };
        } else {
          try {
            resultObj = await tool.execute(args, {signal, snapshot});
          } catch (err) {
            if (err?.name === "AbortError") throw err;
            status = "error";
            resultObj = {error: err?.message || String(err)};
          }
        }
      }

      const serialized = JSON.stringify(resultObj ?? {ok: true});
      turnMessages.push({
        role: "tool",
        tool_call_id: tc.id,
        name,
        content: serialized,
      });
      onEvent({
        type: "tool-done",
        step,
        callId: tc.id,
        name,
        args,
        status,
        result: resultObj,
      });
    }
  }

  onEvent({type: "step-limit", maxSteps: stepCap});
  return {turnMessages, steps: stepCap, hitStepLimit: true};
}
