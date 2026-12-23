import assert from "node:assert/strict";
import {
  AGENT_DEFAULT_MAX_STEPS,
  AGENT_MAX_STEPS_CEILING,
  AGENT_PROVIDER_PRESETS,
  AgentRateLimitError,
  buildAgentSystemPrompt,
  clearAgentApiKey,
  createThinkTagSplitter,
  defaultAgentConfig,
  fetchAvailableModels,
  formatLiveWorkbenchAnchor,
  getAgentProviderPreset,
  isAgentConfigured,
  isFreeCommunityConfig,
  loadAgentConfig,
  parseRetryAfterSeconds,
  resolveChatCompletionsUrl,
  resolveModelsUrl,
  runAgentTurn,
  saveAgentConfig,
  streamChatCompletion,
  testAgentConnection,
  validateAgentBaseUrl,
} from "./agent.mjs";
import {
  EV_PER_HARTREE,
  KCAL_PER_HARTREE,
  KJ_PER_HARTREE,
  compareHistoryRuns,
  createWorkbenchTools,
  estimateCalculationCost,
  formatMarkdownReport,
  measureGeometry,
  registerExternalAgentBridge,
  summarizeMoleculeStructure,
} from "./agent-tools.mjs";
import {
  AGENT_MAX_THREADS,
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
  AGENT_CUSTOM_SKILLS_KEY,
  BUILTIN_QC_SKILLS,
  deleteCustomSkill,
  formatSkillsPromptIndex,
  getAllQcSkills,
  listQcSkillsIndex,
  loadQcSkillContent,
  setSkillEnabled,
  upsertCustomSkill,
} from "./agent-skills.mjs";
import {filterCommands, scoreCommandMatch} from "./command-palette.mjs";
import {translations} from "./i18n.mjs";

function makeMemoryStorage() {
  const map = new Map();
  return {
    getItem: k => (map.has(k) ? map.get(k) : null),
    setItem: (k, v) => map.set(k, String(v)),
    removeItem: k => map.delete(k),
    _map: map,
  };
}

function makeSseResponse(events) {
  const enc = new TextEncoder();
  const stream = new ReadableStream({
    start(controller) {
      for (const evt of events) {
        controller.enqueue(enc.encode(evt));
      }
      controller.close();
    },
  });
  return new Response(stream, {
    status: 200,
    headers: {"Content-Type": "text/event-stream"},
  });
}

// 1. Provider presets, URL validation, and storage isolation.
assert.ok(AGENT_PROVIDER_PRESETS.length >= 10);
assert.equal(
  AGENT_PROVIDER_PRESETS.some(p => /[\u4e00-\u9fff]/.test(p.label)),
  false,
  "English provider preset labels must not leak CJK characters",
);
assert.equal(getAgentProviderPreset("ollama").requiresKey, false);
assert.equal(validateAgentBaseUrl("https://api.deepseek.com/v1/"), "https://api.deepseek.com/v1");
assert.equal(validateAgentBaseUrl("http://127.0.0.1:11434/v1"), "http://127.0.0.1:11434/v1");
assert.equal(validateAgentBaseUrl("http://localhost:8080/v1"), "http://localhost:8080/v1");
assert.throws(() => validateAgentBaseUrl("http://evil.example/v1"), /HTTPS/);
assert.throws(() => validateAgentBaseUrl(""), /empty/);
assert.equal(
  resolveChatCompletionsUrl("https://api.deepseek.com/v1"),
  "https://api.deepseek.com/v1/chat/completions",
);
assert.equal(
  resolveChatCompletionsUrl("https://api.deepseek.com/v1/chat/completions"),
  "https://api.deepseek.com/v1/chat/completions",
);
assert.equal(
  resolveModelsUrl("https://api-inference.modelscope.cn/v1"),
  "https://api-inference.modelscope.cn/v1/models",
);
assert.equal(
  resolveModelsUrl("https://api.deepseek.com/v1/chat/completions"),
  "https://api.deepseek.com/v1/models",
);
const fetchedModels = await fetchAvailableModels(
  {baseUrl: "https://api-inference.modelscope.cn/v1", apiKey: "ms-test"},
  {
    fetch: async () => new Response(JSON.stringify({
      data: [{id: "Qwen/Qwen4-35B-A3B"}, {id: "Qwen/Qwen3.8-27B"}, {id: "Qwen/Qwen4-35B-A3B"}],
    }), {status: 200, headers: {"Content-Type": "application/json"}}),
  },
);
assert.deepEqual(fetchedModels, ["Qwen/Qwen4-35B-A3B", "Qwen/Qwen3.8-27B"]);

assert.equal(defaultAgentConfig().provider, "kilo-free");
assert.equal(isAgentConfigured(defaultAgentConfig()), true);
assert.equal(
  isAgentConfigured({provider: "deepseek", baseUrl: "https://api.deepseek.com/v1", model: "deepseek-chat", apiKey: ""}),
  false,
);
assert.equal(
  isAgentConfigured({provider: "deepseek", baseUrl: "https://api.deepseek.com/v1", model: "deepseek-chat", apiKey: "sk-test"}),
  true,
);
assert.equal(
  isAgentConfigured({provider: "ollama", baseUrl: "http://127.0.0.1:11434/v1", model: "qwen2.5:7b", apiKey: ""}),
  true,
);

const localStore = makeMemoryStorage();
const sessionStore = makeMemoryStorage();
saveAgentConfig(
  {provider: "deepseek", baseUrl: "https://api.deepseek.com/v1", model: "deepseek-chat", apiKey: "sk-local", keyStorage: "local", approvalMode: "smart", maxSteps: 6},
  localStore,
  sessionStore,
);
assert.equal(loadAgentConfig(localStore, sessionStore).apiKey, "sk-local");
assert.equal(sessionStore._map.size, 0);

// Switching to session storage removes the key from localStorage.
saveAgentConfig(
  {provider: "deepseek", baseUrl: "https://api.deepseek.com/v1", model: "deepseek-chat", apiKey: "sk-sess", keyStorage: "session", approvalMode: "always", maxSteps: 5},
  localStore,
  sessionStore,
);
const loadedSess = loadAgentConfig(localStore, sessionStore);
assert.equal(loadedSess.apiKey, "sk-sess");
assert.equal(loadedSess.keyStorage, "session");
assert.equal(loadedSess.approvalMode, "always");
assert.equal(loadedSess.maxSteps, 5);
assert.equal(localStore.getItem("gqc.web.agent.apiKey.v1"), null);

clearAgentApiKey(localStore, sessionStore);
assert.equal(loadAgentConfig(localStore, sessionStore).apiKey, "");

// Legacy v1 default maxSteps=8 migrates cleanly to the new default (25); explicit v2 values stay preserved.
assert.equal(AGENT_DEFAULT_MAX_STEPS, 25);
assert.equal(AGENT_MAX_STEPS_CEILING, 100);
const legacyStore = makeMemoryStorage();
legacyStore.setItem("gqc.web.agent.config.v1", JSON.stringify({provider: "deepseek", maxSteps: 8}));
assert.equal(loadAgentConfig(legacyStore, makeMemoryStorage()).maxSteps, 25);
saveAgentConfig({...defaultAgentConfig(), maxSteps: 60}, legacyStore, makeMemoryStorage());
assert.equal(loadAgentConfig(legacyStore, makeMemoryStorage()).maxSteps, 60);

// 2. Exact geometry math (distance, bond angle, IUPAC dihedral).
const h2oNumbers = [8, 1, 1];
const h2oCoords = [0, 0.1173, 0, -0.7572, -0.4692, 0, 0.7572, -0.4692, 0];
const ohDist = measureGeometry(h2oNumbers, h2oCoords, [1, 2]);
assert.equal(ohDist.kind, "distance");
assert.equal(ohDist.unit, "Å");
assert.ok(Math.abs(ohDist.value - 0.957774) < 1e-4, `Unexpected O-H distance: ${ohDist.value}`);

const hohAngle = measureGeometry(h2oNumbers, h2oCoords, [2, 1, 3]);
assert.equal(hohAngle.kind, "angle");
assert.ok(Math.abs(hohAngle.value - 104.47) < 0.1, `Unexpected H-O-H angle: ${hohAngle.value}`);

// Dihedral check: +90 deg and 180 deg trans.
const dih90 = measureGeometry([6, 6, 6, 6], [0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 1], [1, 2, 3, 4]);
assert.equal(dih90.kind, "dihedral");
assert.ok(Math.abs(Math.abs(dih90.value) - 90.0) < 1e-3, `Expected ±90 deg, got ${dih90.value}`);
const dihTrans = measureGeometry([6, 6, 6, 6], [0, 1, 0, 0, 0, 0, 1, 0, 0, 1, -1, 0], [1, 2, 3, 4]);
assert.ok(Math.abs(Math.abs(dihTrans.value) - 180.0) < 1e-3, `Expected ±180 deg, got ${dihTrans.value}`);
assert.throws(() => measureGeometry(h2oNumbers, h2oCoords, [1, 1]), /Duplicate/);
assert.throws(() => measureGeometry(h2oNumbers, h2oCoords, [1, 9]), /out of range/);

// 3. Cost estimation for "smart" confirmation mode.
assert.equal(
  estimateCalculationCost({mode: "optimize"}, {molecule: {atomCount: 9}, config: {method: "dpa4-nano-omol25"}}).confirm,
  false,
  "Fast DPA4 MLIP optimization should not require confirmation in smart mode",
);
assert.equal(
  estimateCalculationCost({mode: "single_point"}, {molecule: {atomCount: 3}, config: {method: "ccsd(t)", basis: "def2-svp"}}).confirm,
  true,
  "CCSD(T) must require confirmation in smart mode",
);
assert.equal(
  estimateCalculationCost({mode: "optimize"}, {molecule: {atomCount: 9}, config: {method: "pbe", basis: "def2-tzvp"}}).confirm,
  true,
  "Large-basis DFT optimization on 9 atoms must require confirmation",
);

// 4. History ΔE comparison & Markdown report generation.
const comp = compareHistoryRuns([
  {id: "r1", title: "cis", formula: "C₂H₂Cl₂", method: "pbe", basis: "def2-svp", energy: -100.0},
  {id: "r2", title: "trans", formula: "C₂H₂Cl₂", method: "pbe", basis: "def2-svp", energy: -100.01},
]);
assert.equal(comp.count, 2);
assert.equal(comp.referenceId, "r2");
const cisRow = comp.entries.find(e => e.id === "r1");
assert.ok(Math.abs(cisRow.deltaEh - 0.01) < 1e-8);
assert.ok(Math.abs(cisRow.deltaEv - 0.01 * EV_PER_HARTREE) < 1e-4);
assert.ok(Math.abs(cisRow.deltaKcalMol - 0.01 * KCAL_PER_HARTREE) < 1e-2);
assert.ok(Math.abs(cisRow.deltaKjMol - 0.01 * KJ_PER_HARTREE) < 1e-2);

const mdReport = formatMarkdownReport(
  {
    molecule: {formula: "H₂O", atomCount: 3, charge: 0, multiplicity: 1, pointGroup: "C2v"},
    lastResult: {method: "pbe", basis: "def2-svp", energyEh: -76.3321, homoLumoGapEv: 6.45, dipoleDebye: 1.85, vibrations: {modeCount: 3, imaginaryCount: 0}},
  },
  "Xu et al., GenerativeQC (2026).",
  "en",
);
assert.match(mdReport, /H₂O/);
assert.match(mdReport, /-76\.33210000 Eh/);
assert.match(mdReport, /6\.4500 eV/);

// 5. SSE streaming + chunked tool_calls assembly + non-streaming testAgentConnection.
{
  const deltas = [];
  const sseFetch = async () => makeSseResponse([
    `data: ${JSON.stringify({model: "mock-llm", choices: [{delta: {content: "Checking "}}]})}\n\n`,
    `data: ${JSON.stringify({choices: [{delta: {content: "molecule."}}]})}\n\n`,
    `data: ${JSON.stringify({choices: [{delta: {tool_calls: [{index: 0, id: "call_1", function: {name: "measure_", arguments: '{"atom_'}}]}}]})}\n\n`,
    `data: ${JSON.stringify({choices: [{delta: {tool_calls: [{index: 0, function: {name: "geometry", arguments: 'indices":[1,2]}'}}]}}]})}\n\n`,
    "data: [DONE]\n\n",
  ]);
  const res = await streamChatCompletion(
    {baseUrl: "https://api.example.com/v1", model: "mock-llm", apiKey: "sk-1"},
    {messages: [{role: "user", content: "Measure O-H"}]},
    {fetch: sseFetch, onDelta: d => deltas.push(d)},
  );
  assert.equal(deltas.join(""), "Checking molecule.");
  assert.equal(res.content, "Checking molecule.");
  assert.equal(res.toolCalls.length, 1);
  assert.equal(res.toolCalls[0].function.name, "measure_geometry");
  assert.deepEqual(JSON.parse(res.toolCalls[0].function.arguments), {atom_indices: [1, 2]});

  const probe = await testAgentConnection(
    {baseUrl: "https://api.example.com/v1", model: "mock-llm", apiKey: "sk-1"},
    {
      fetch: async () => new Response(JSON.stringify({
        model: "mock-llm",
        choices: [{message: {role: "assistant", content: "OK"}}],
      }), {status: 200, headers: {"Content-Type": "application/json"}}),
    },
  );
  assert.equal(probe.ok, true);
  assert.equal(probe.reply, "OK");
}

// 6. Full multi-step tool-calling loop: fast MLIP auto-run + heavy CCSD(T) confirmation decline + malformed JSON recovery.
{
  const state = {
    molecule: {formula: "H₂O", atomCount: 3, charge: 0, multiplicity: 1},
    config: {method: "dpa4-nano-omol25", basis: null},
    backend: {mode: "wasm", device: "wasm-mt-4"},
    lastResult: null,
  };
  const executed = [];
  const controller = {
    getState: async () => state,
    getMoleculeGeometry: async () => ({numbers: h2oNumbers, coordinates: h2oCoords}),
    setMolecule: async args => {
      executed.push(["set_molecule", args]);
      state.molecule = {formula: "C₂H₆O", atomCount: 9, charge: 0, multiplicity: 1};
      return {ok: true, ...state.molecule};
    },
    listMethods: async () => ({backend: "wasm", methods: [{id: "dpa4-nano-omol25", category: "mlip", forces: true, builtinBasis: true}], availableBasisSets: ["def2-svp"]}),
    configureCalculation: async args => {
      executed.push(["configure_calculation", args]);
      if (args.method) state.config.method = args.method;
      if (args.basis) state.config.basis = args.basis;
      return {ok: true, method: state.config.method, basis: state.config.basis};
    },
    runCalculation: async args => {
      executed.push(["run_calculation", args]);
      state.lastResult = {method: state.config.method, energyEh: -154.92, vibrations: {modeCount: 21, imaginaryCount: 0}};
      return {ok: true, ...state.lastResult};
    },
    visualizeResult: async args => ({ok: true, view: args.view}),
    highlightAtoms: async idx => ({ok: true, highlighted: idx}),
    getHistoryRecords: async () => [],
    exportReport: async fmt => ({format: fmt, content: "report"}),
    editGeometryAndSymmetry: async args => ({ok: true, action: args.action, pointGroup: "C2v"}),
    buildMolecule: async args => ({
      ok: true,
      source: args.template || args.name === "C60" ? "builtin_3d" : "pubchem_3d",
      formula: args.template === "c60" || args.name === "C60" ? "C60" : "C8H10N4O2",
      atomCount: args.template === "c60" || args.name === "C60" ? 60 : 24,
      pointGroup: args.template === "c60" || args.name === "C60" ? "Ih" : "Cs",
    }),
    modifyMolecule: async args => ({ok: true, op: args.op, formula: "C7H8", atomCount: 15}),
    runExcitedStates: async args => ({ok: true, model: args.method === "tda" ? "TDA" : "TD-DFT (RPA)", states: [{state: 1, energyEv: 7.42, oscillatorStrength: 0.041}]}),
    runSpectroscopyProperties: async args => ({ok: true, property: args.property, isotropicBohr3: 9.75}),
    runMultiwfnAnalysis: async args => ({ok: true, analysis: args.analysis, pairs: [{atoms: [1, 2], mayer: 0.96}]}),
    runReactionPath: async args => {
      if (args.kind === "irc" && !args._hasTs) throw new Error("IRC requires a converged transition state with an imaginary mode.");
      return {ok: true, kind: args.kind, forwardBarrierKcalMol: 32.1};
    },
  };
  const tools = createWorkbenchTools(controller);

  // Also test external window.gqcAgent + WebMCP navigator.modelContext registration.
  const webMcpRegistered = [];
  const fakeGlobal = {
    navigator: {
      modelContext: {
        registerTool: def => webMcpRegistered.push(def.name),
      },
    },
  };
  const bridge = registerExternalAgentBridge(tools, controller, fakeGlobal);
  assert.equal(fakeGlobal.gqcAgent, bridge);
  assert.equal(bridge.listTools().length, 19);
  assert.equal(webMcpRegistered.length, 19);
  assert.ok(webMcpRegistered.includes("generativeqc_run_calculation"));
  assert.ok(webMcpRegistered.includes("generativeqc_build_molecule"));
  assert.ok(webMcpRegistered.includes("generativeqc_modify_molecule"));
  assert.ok(webMcpRegistered.includes("generativeqc_list_qc_skills"));
  assert.ok(webMcpRegistered.includes("generativeqc_load_qc_skill"));
  assert.ok(webMcpRegistered.includes("generativeqc_edit_geometry_and_symmetry"));
  assert.ok(webMcpRegistered.includes("generativeqc_run_excited_states"));
  assert.ok(webMcpRegistered.includes("generativeqc_run_spectroscopy_properties"));
  assert.ok(webMcpRegistered.includes("generativeqc_run_multiwfn_analysis"));
  assert.ok(webMcpRegistered.includes("generativeqc_run_reaction_path"));
  const buildSchema = bridge.listTools().find(t => t.name === "build_molecule")?.parameters?.properties ?? {};
  assert.ok(buildSchema.template?.enum?.includes("c60") && buildSchema.template?.enum?.includes("peg") && buildSchema.template?.enum?.includes("ferrocene"));
  const modSchema = bridge.listTools().find(t => t.name === "modify_molecule")?.parameters?.properties ?? {};
  assert.ok(modSchema.op?.enum?.includes("graft_fragment") && modSchema.op?.enum?.includes("assemble_complex"));
  const builtC60 = await bridge.callTool("build_molecule", {template: "c60"});
  assert.equal(builtC60.formula, "C60");
  assert.equal(builtC60.pointGroup, "Ih");
  const modRes = await bridge.callTool("modify_molecule", {op: "graft_fragment", atom_index: 2, fragment: "phenyl"});
  assert.equal(modRes.ok, true);
  assert.equal(modRes.op, "graft_fragment");
  const directMeasure = await bridge.callTool("measure_geometry", {atom_indices: [1, 2]});
  assert.equal(directMeasure.kind, "distance");
  const directSkillList = await bridge.callTool("list_qc_skills", {});
  assert.equal(directSkillList.count, 6);
  const directSkillLoad = await bridge.callTool("load_qc_skill", {skill_id: "ts-neb-irc-workflow"});
  assert.match(directSkillLoad.instructions, /IRC/);
  const directSym = await bridge.callTool("edit_geometry_and_symmetry", {action: "detect_symmetry"});
  assert.equal(directSym.pointGroup, "C2v");
  const cfgProps = bridge.listTools().find(t => t.name === "configure_calculation")?.parameters?.properties ?? {};
  const cfgSchema = cfgProps.accuracy_preset?.enum ?? [];
  assert.ok(cfgSchema.includes("mlip"), "configure_calculation must expose 'mlip' AI Fast preset");
  assert.ok(cfgProps.solvent?.enum?.includes("water") && cfgProps.solvent?.enum?.includes("custom"), "configure_calculation must expose C-PCM solvents");
  assert.ok(cfgProps.task?.enum?.includes("ts"), "configure_calculation must expose 'ts' task hint");
  const runModes = bridge.listTools().find(t => t.name === "run_calculation")?.parameters?.properties?.mode?.enum ?? [];
  assert.ok(runModes.includes("ts"), "run_calculation must support mode='ts'");
  const editActions = bridge.listTools().find(t => t.name === "edit_geometry_and_symmetry")?.parameters?.properties?.action?.enum ?? [];
  assert.ok(editActions.includes("open_builder_studio") && editActions.includes("open_diagram_si") && editActions.includes("open_reaction_dialog") && editActions.includes("check_stability"));
  const reportFormats = bridge.listTools().find(t => t.name === "export_report")?.parameters?.properties?.format?.enum ?? [];
  assert.ok(reportFormats.includes("gqc_json") && reportFormats.includes("share_url"));
  const tddftRes = await bridge.callTool("run_excited_states", {n_roots: 4, method: "rpa", spin: "singlet"});
  assert.equal(tddftRes.ok, true);
  assert.equal(tddftRes.states[0].energyEv, 7.42);
  const polRes = await bridge.callTool("run_spectroscopy_properties", {property: "polarizability"});
  assert.equal(polRes.isotropicBohr3, 9.75);
  const mwfnRes = await bridge.callTool("run_multiwfn_analysis", {analysis: "bond_orders"});
  assert.equal(mwfnRes.pairs[0].mayer, 0.96);
  const nebRes = await bridge.callTool("run_reaction_path", {kind: "neb", preset: "hcn-hnc", images: 5, max_iter: 10});
  assert.equal(nebRes.forwardBarrierKcalMol, 32.1);
  await assert.rejects(() => bridge.callTool("run_reaction_path", {kind: "irc"}), /imaginary mode/i);

  let turnCall = 0;
  const confirmedCalls = [];
  const mockFetch = async () => {
    turnCall += 1;
    if (turnCall === 1) {
      // Step 1: set ethanol + run fast DPA4 optimization (should auto-run without confirmation).
      return makeSseResponse([
        `data: ${JSON.stringify({choices: [{delta: {tool_calls: [
          {index: 0, id: "c1", function: {name: "set_molecule", arguments: '{"smiles":"CCO"}'}},
          {index: 1, id: "c2", function: {name: "run_calculation", arguments: '{"mode":"optimize"}'}},
        ]}}]})}\n\n`,
        "data: [DONE]\n\n",
      ]);
    }
    if (turnCall === 2) {
      // Step 2: switch to CCSD(T) and try running (must trigger confirmation -> declined), plus malformed JSON.
      state.config.method = "ccsd(t)";
      return makeSseResponse([
        `data: ${JSON.stringify({choices: [{delta: {tool_calls: [
          {index: 0, id: "c3", function: {name: "run_calculation", arguments: '{"mode":"single_point"}'}},
          {index: 1, id: "c4", function: {name: "measure_geometry", arguments: '{bad json'}},
        ]}}]})}\n\n`,
        "data: [DONE]\n\n",
      ]);
    }
    return makeSseResponse([
      `data: ${JSON.stringify({choices: [{delta: {content: "Ethanol optimized at -154.92 Eh with 0 imaginary modes; CCSD(T) was skipped."}}]})}\n\n`,
      "data: [DONE]\n\n",
    ]);
  };

  const events = [];
  const out = await runAgentTurn({
    config: {baseUrl: "https://api.example.com/v1", model: "mock", apiKey: "sk-x", approvalMode: "smart", maxSteps: 6},
    messages: [{role: "user", content: "Build ethanol and optimize"}],
    getSnapshot: () => controller.getState(),
    tools,
    lang: "en",
    fetch: mockFetch,
    requireConfirmation: async req => {
      confirmedCalls.push(req.name);
      return false; // Decline heavy CCSD(T)
    },
    onEvent: evt => events.push(evt),
  });

  assert.equal(out.hitStepLimit, false);
  assert.equal(out.steps, 3);
  assert.deepEqual(confirmedCalls, ["run_calculation"], "Only heavy CCSD(T) run should prompt confirmation");
  assert.equal(executed.filter(e => e[0] === "run_calculation").length, 1, "Declined CCSD(T) must not execute");
  const toolDoneEvents = events.filter(e => e.type === "tool-done");
  assert.equal(toolDoneEvents.find(e => e.callId === "c3")?.status, "declined");
  assert.equal(toolDoneEvents.find(e => e.callId === "c4")?.status, "error");

  // Step limit guardrail test.
  const limited = await runAgentTurn({
    config: {baseUrl: "https://api.example.com/v1", model: "mock", apiKey: "sk-x", approvalMode: "auto", maxSteps: 1},
    messages: [{role: "user", content: "Loop"}],
    getSnapshot: () => controller.getState(),
    tools,
    fetch: async () => makeSseResponse([
      `data: ${JSON.stringify({choices: [{delta: {tool_calls: [{index: 0, id: "loop1", function: {name: "get_workbench_state", arguments: "{}"}}]}}]})}\n\n`,
      "data: [DONE]\n\n",
    ]),
  });
  assert.equal(limited.hitStepLimit, true);
  assert.equal(limited.steps, 1);
}

// 7. System prompt includes snapshot + progressive-disclosure QC skills index + EN/ZH i18n parity check.
const skillsIndexPrompt = formatSkillsPromptIndex(BUILTIN_QC_SKILLS, "en");
assert.match(skillsIndexPrompt, /method-basis-selection/);
assert.match(skillsIndexPrompt, /troubleshooting/);
assert.match(buildAgentSystemPrompt({molecule: {formula: "H₂O"}}, "zh", skillsIndexPrompt), /H₂O/);
assert.match(buildAgentSystemPrompt({molecule: {formula: "H₂O"}}, "en", skillsIndexPrompt), /ts-neb-irc-workflow/);
const zhAgentKeys = Object.keys(translations.zh).filter(k => k.startsWith("agent")).sort();
const enAgentKeys = Object.keys(translations.en).filter(k => k.startsWith("agent")).sort();
assert.ok(zhAgentKeys.length >= 60);
assert.deepEqual(zhAgentKeys, enAgentKeys, "ZH and EN i18n agent* keys must match exactly");

// 8. Multi-thread persistent AI chat history: CRUD, search, quota pruning, Markdown export.
{
  const histStore = makeMemoryStorage();
  assert.equal(deriveThreadTitle("Analyze HOMO orbital", "H₂O"), "H₂O · Analyze HOMO orbital");
  assert.equal(deriveThreadTitle("H₂O vibrational frequencies", "H₂O"), "H₂O vibrational frequencies");

  const t1 = createThread({
    id: "t-water",
    formula: "H₂O",
    now: 1000,
    messages: [
      {role: "user", content: "Optimize water and show HOMO"},
      {
        role: "assistant",
        content: "| Prop | Value |\n| --- | --- |\n| Energy | -76.33 Eh |",
        tool_calls: [{id: "tc1", type: "function", function: {name: "run_calculation", arguments: '{"mode":"optimize"}'}}],
      },
      {role: "tool", tool_call_id: "tc1", name: "run_calculation", content: '{"energyEh":-76.33}'},
    ],
  });
  const t2 = createThread({
    id: "t-benzene",
    formula: "C₆H₆",
    now: 2000,
    messages: [{role: "user", content: "Check benzene D6h symmetry"}],
  });
  let list = saveAgentThreads(upsertThread(upsertThread([], t1), t2), histStore);
  saveActiveThreadId("t-benzene", histStore);
  assert.equal(loadActiveThreadId(histStore), "t-benzene");

  const reloaded = loadAgentThreads(histStore);
  assert.equal(reloaded.length, 2);
  assert.equal(reloaded[0].id, "t-benzene", "Most recent thread should sort first");
  assert.equal(filterThreads(reloaded, "homo").length, 1);
  assert.equal(filterThreads(reloaded, "C₆H₆").length, 1);

  list = saveAgentThreads(renameThread(reloaded, "t-water", "Water Orbital Study"), histStore);
  assert.equal(list.find(t => t.id === "t-water")?.title, "Water Orbital Study");

  const md = formatThreadAsMarkdown(list.find(t => t.id === "t-water"), "en");
  assert.match(md, /# Water Orbital Study/);
  assert.match(md, /\| Energy \| -76\.33 Eh \|/);
  assert.match(md, /run_calculation/);

  list = saveAgentThreads(deleteThread(list, "t-benzene"), histStore);
  assert.equal(list.length, 1);

  // Max-thread cap (50) check.
  let many = [];
  for (let i = 0; i < AGENT_MAX_THREADS + 12; i++) {
    many = upsertThread(many, createThread({id: `bulk-${i}`, now: 5000 + i, messages: [{role: "user", content: `Prompt ${i}`}]}));
  }
  const capped = saveAgentThreads(many, histStore);
  assert.equal(capped.length, AGENT_MAX_THREADS);
  assert.equal(capped[0].id, `bulk-${AGENT_MAX_THREADS + 11}`);
}

// 9. On-demand QC Skills: 6 built-in skills, toggle enable/disable, custom skill CRUD.
{
  const skillStore = makeMemoryStorage();
  assert.equal(BUILTIN_QC_SKILLS.length, 6);
  const expectedIds = [
    "method-basis-selection",
    "ts-neb-irc-workflow",
    "wavefunction-analysis",
    "thermo-solvation",
    "spectra-excited",
    "troubleshooting",
  ];
  assert.deepEqual(BUILTIN_QC_SKILLS.map(s => s.id), expectedIds);
  for (const s of BUILTIN_QC_SKILLS) {
    assert.equal(/[\u4e00-\u9fff]/.test(s.titleEn + s.summaryEn + s.contentEn), false, `EN skill ${s.id} leaked CJK`);
  }

  // Toggle off a built-in skill and verify it disappears from enabled index & load.
  setSkillEnabled("troubleshooting", false, skillStore);
  assert.equal(listQcSkillsIndex({lang: "en", store: skillStore}).count, 5);
  assert.ok(loadQcSkillContent("troubleshooting", {lang: "en", store: skillStore}).error);
  setSkillEnabled("troubleshooting", true, skillStore);
  assert.equal(listQcSkillsIndex({lang: "en", store: skillStore}).count, 6);

  // Custom skill CRUD persisted in gqc.agentCustomSkills.
  const created = upsertCustomSkill({
    title: "Catalysis Group SOP",
    summary: "Standard Pd-catalyst DFT workflow",
    tags: "catalysis, pd",
    content: "1. Optimize at PBE-D3(BJ)/def2-SVP.\n2. Single-point at wB97M-V/def2-TZVP.",
  }, skillStore);
  assert.ok(created && created.id.startsWith("custom-"));
  assert.ok(skillStore.getItem(AGENT_CUSTOM_SKILLS_KEY)?.includes("Catalysis Group SOP"));
  assert.equal(getAllQcSkills({store: skillStore}).length, 7);
  const loadedCustom = loadQcSkillContent(created.id, {lang: "en", store: skillStore});
  assert.match(loadedCustom.instructions, /def2-TZVP/);
  assert.equal(deleteCustomSkill("method-basis-selection", skillStore), false, "Built-in skills cannot be deleted");
  assert.equal(deleteCustomSkill(created.id, skillStore), true);
  assert.equal(getAllQcSkills({store: skillStore}).length, 6);
}

// 10. Quick Command Palette fuzzy matching & ranking.
{
  const cmds = [
    {id: "opt", category: "Tools", label: "Run Geometry Optimization", keywords: ["optimize", "opt", "优化"]},
    {id: "skills", category: "AI", label: "Open QC Skills Library", keywords: ["skills", "sop", "技能"]},
    {id: "benz", category: "Molecule", label: "Benzene C6H6", keywords: ["benzene", "苯"]},
    {id: "disabled", category: "Tools", label: "Disabled Action", disabled: true},
  ];
  assert.equal(filterCommands(cmds, "").length, 3, "Disabled commands must be filtered out");
  assert.equal(filterCommands(cmds, "skill")[0].id, "skills");
  assert.equal(filterCommands(cmds, "苯")[0].id, "benz");
  assert.equal(filterCommands(cmds, "geo opt")[0].id, "opt");
  assert.ok(scoreCommandMatch("opt", cmds[0]) > scoreCommandMatch("rgo", cmds[0]));
  assert.equal(filterCommands(cmds, "zzzz-no-match").length, 0);
}

// 11. Streaming reasoning capture (reasoning_content, reasoning, split <think> tags),
// wire-message stripping, and chat-history reasoning persistence.
{
  // (a) Direct chunk-split <think>...</think> splitter test.
  let splitReason = "";
  let splitAnswer = "";
  const splitter = createThinkTagSplitter({
    onReasoning: d => { splitReason += d; },
    onContent: d => { splitAnswer += d; },
  });
  for (const ch of ["<thi", "nk>Step 1: check ", "spin.\n</thi", "nk>\n\nFinal answer."]) {
    splitter.push(ch);
  }
  splitter.flush();
  assert.equal(splitReason, "Step 1: check spin.\n");
  assert.equal(splitAnswer, "Final answer.");

  // (b) SSE delta.reasoning_content (DeepSeek / Qwen / ModelScope).
  const r1Deltas = [];
  const c1Deltas = [];
  const resR1 = await streamChatCompletion(
    {baseUrl: "https://api.example.com/v1", model: "deepseek-reasoner", apiKey: "sk-1"},
    {messages: [{role: "user", content: "Explain water geometry"}]},
    {
      fetch: async () => makeSseResponse([
        `data: ${JSON.stringify({choices: [{delta: {reasoning_content: "Check H-O-H "}}]})}\n\n`,
        `data: ${JSON.stringify({choices: [{delta: {reasoning_content: "angle ~104.5 deg."}}]})}\n\n`,
        `data: ${JSON.stringify({choices: [{delta: {content: "Water is bent."}}]})}\n\n`,
        "data: [DONE]\n\n",
      ]),
      onReasoningDelta: d => r1Deltas.push(d),
      onDelta: d => c1Deltas.push(d),
    },
  );
  assert.equal(r1Deltas.join(""), "Check H-O-H angle ~104.5 deg.");
  assert.equal(resR1.reasoning, "Check H-O-H angle ~104.5 deg.");
  assert.equal(c1Deltas.join(""), "Water is bent.");
  assert.equal(resR1.content, "Water is bent.");

  // (c) SSE delta.reasoning (OpenRouter / Ollama).
  const resOr = await streamChatCompletion(
    {baseUrl: "https://api.example.com/v1", model: "qwen3", apiKey: "sk-1"},
    {messages: [{role: "user", content: "Hi"}]},
    {
      fetch: async () => makeSseResponse([
        `data: ${JSON.stringify({choices: [{delta: {reasoning: "Thinking via OpenRouter."}}]})}\n\n`,
        `data: ${JSON.stringify({choices: [{delta: {content: "Hello!"}}]})}\n\n`,
        "data: [DONE]\n\n",
      ]),
    },
  );
  assert.equal(resOr.reasoning, "Thinking via OpenRouter.");
  assert.equal(resOr.content, "Hello!");

  // (d) Non-streaming JSON fallback with message.reasoning_content & <think> tag.
  const resJson = await streamChatCompletion(
    {baseUrl: "https://api.example.com/v1", model: "mock", apiKey: "sk-1"},
    {messages: [{role: "user", content: "Test"}]},
    {
      stream: false,
      fetch: async () => new Response(JSON.stringify({
        model: "mock",
        choices: [{message: {role: "assistant", reasoning_content: "Part A. ", content: "<think>Part B.</think>\nDone."}}],
      }), {status: 200, headers: {"Content-Type": "application/json"}}),
    },
  );
  assert.equal(resJson.reasoning, "Part A. Part B.");
  assert.equal(resJson.content, "Done.");

  // (e) runAgentTurn emits reasoning-delta, stores reasoning in turnMessages, and strips it from outgoing wire payloads.
  let sentBody = null;
  const turnEvts = [];
  const turnRes = await runAgentTurn({
    config: {baseUrl: "https://api.example.com/v1", model: "deepseek-reasoner", apiKey: "sk-1"},
    messages: [
      {role: "user", content: "Prior question"},
      {role: "assistant", content: "Prior answer", reasoning: "Client-only thought", thinkingMs: 1200},
      {role: "user", content: "Next question"},
    ],
    getSnapshot: () => ({}),
    tools: [],
    onEvent: e => turnEvts.push(e),
    fetch: async (_url, init) => {
      sentBody = JSON.parse(init.body);
      return makeSseResponse([
        `data: ${JSON.stringify({choices: [{delta: {reasoning_content: "Deep analysis."}}]})}\n\n`,
        `data: ${JSON.stringify({choices: [{delta: {content: "Concise reply."}}]})}\n\n`,
        "data: [DONE]\n\n",
      ]);
    },
  });
  assert.equal(sentBody.messages.some(m => "reasoning" in m || "thinkingMs" in m), false, "Wire API payload must not include client-only reasoning metadata");
  assert.ok(turnEvts.some(e => e.type === "reasoning-delta" && e.delta === "Deep analysis."));
  assert.equal(turnRes.turnMessages[0].reasoning, "Deep analysis.");
  assert.equal(turnRes.turnMessages[0].content, "Concise reply.");

  // (f) agent-history.mjs persists reasoning + thinkingMs and exports <details> in Markdown.
  const rStore = makeMemoryStorage();
  const rThread = createThread({
    id: "t-reason",
    formula: "H₂O",
    messages: [
      {role: "user", content: "Explain dipole"},
      {role: "assistant", content: "Water has a 1.85 D dipole.", reasoning: "Lone pairs on O break symmetry.", thinkingMs: 2400},
    ],
  });
  saveAgentThreads([rThread], rStore);
  const [loadedR] = loadAgentThreads(rStore);
  assert.equal(loadedR.messages[1].reasoning, "Lone pairs on O break symmetry.");
  assert.equal(loadedR.messages[1].thinkingMs, 2400);
  const rMd = formatThreadAsMarkdown(loadedR, "en");
  assert.match(rMd, /<details><summary>Reasoning \(2\.4 s\)<\/summary>/);
  assert.match(rMd, /Lone pairs on O break symmetry\./);
}

// 12. Molecule structural summary, pending draft awareness, and multi-turn live anchor injection.
{
  // (a) Ethanol heavy-atom connectivity + attachedH + ringCount=0 + fragmentCount=1.
  const ethNums = [6, 6, 8, 1, 1, 1, 1, 1, 1];
  const ethCoords = [
    -1.18, -0.23, 0.0,
    0.25, 0.25, 0.0,
    1.13, -0.87, 0.0,
    -1.85, 0.63, 0.0,
    -1.39, -0.84, 0.88,
    -1.39, -0.84, -0.88,
    0.46, 0.86, 0.88,
    0.46, 0.86, -0.88,
    2.03, -0.53, 0.0,
  ];
  const ethSummary = summarizeMoleculeStructure(ethNums, ethCoords, {
    title: "SMILES: CCO · Å",
    smiles: "CCO",
    source: "smiles",
    revision: 3,
  });
  assert.equal(ethSummary.heavyAtomCount, 3);
  assert.equal(ethSummary.hydrogenCount, 6);
  assert.equal(ethSummary.fragmentCount, 1);
  assert.equal(ethSummary.ringCount, 0);
  assert.deepEqual(ethSummary.heavyBonds, ["C1-C2", "C2-O3"]);
  assert.deepEqual(ethSummary.attachedH, {C1: 3, C2: 2, O3: 1});
  assert.equal(ethSummary.smiles, "CCO");
  assert.equal(ethSummary.source, "smiles");
  assert.equal(ethSummary.revision, 3);

  // (b) Water dimer detects 2 fragments + per-fragment Hill formulas.
  const dimerNums = [8, 1, 1, 8, 1, 1];
  const dimerCoords = [
    0.0, 0.0, 0.0, 0.76, 0.59, 0.0, -0.76, 0.59, 0.0,
    3.0, 0.0, 0.0, 3.76, 0.59, 0.0, 2.24, 0.59, 0.0,
  ];
  const dimerSummary = summarizeMoleculeStructure(dimerNums, dimerCoords, {source: "complex_assembler"});
  assert.equal(dimerSummary.fragmentCount, 2);
  assert.deepEqual(dimerSummary.fragments, ["H₂O", "H₂O"]);
  assert.equal(dimerSummary.ringCount, 0);

  // (c) Close-contact detection flags overlapping built atoms (< 0.5 Å).
  const clashSummary = summarizeMoleculeStructure([6, 6], [0, 0, 0, 0.2, 0, 0]);
  assert.equal(clashSummary.closeContacts, 1);

  // (d) Live workbench anchor includes structure + unsent 2D draft notice, and runAgentTurn attaches it
  // onto the wire copy of the last user message without mutating stored conversation history.
  const liveSnap = {
    molecule: {
      formula: "C2H6O",
      atomCount: 9,
      charge: 0,
      multiplicity: 1,
      pointGroup: "Cs",
      structure: ethSummary,
    },
    pendingDraft: {
      sketch2d: {formula: "C6H6", heavyCount: 6, totalAtoms: 12, charge: 0},
    },
  };
  const anchorZh = formatLiveWorkbenchAnchor(liveSnap, "zh");
  assert.match(anchorZh, /C2H6O/);
  assert.match(anchorZh, /C1-C2, C2-O3/);
  assert.match(anchorZh, /smiles="CCO"/);
  assert.match(anchorZh, /apply_pending_draft/);

  const historyMsgs = [
    {role: "user", content: "算一下水分子"},
    {role: "assistant", content: "H2O 能量为 -74.96 Eh"},
    {role: "user", content: "帮我优化刚搭的这个分子"},
  ];
  let wirePayload = null;
  await runAgentTurn({
    config: {baseUrl: "https://api.example.com/v1", model: "mock", apiKey: "sk-1"},
    messages: historyMsgs,
    getSnapshot: () => liveSnap,
    tools: [],
    lang: "zh",
    fetch: async (_url, init) => {
      wirePayload = JSON.parse(init.body);
      return makeSseResponse([
        `data: ${JSON.stringify({choices: [{delta: {content: "收到，看到当前是乙醇 C2H6O。"}}]})}\n\n`,
        "data: [DONE]\n\n",
      ]);
    },
  });
  // Stored user message must remain untouched.
  assert.equal(historyMsgs[2].content, "帮我优化刚搭的这个分子");
  // Wire last user message must include the live C2H6O anchor + pendingDraft cue.
  const wireLastUser = wirePayload.messages[wirePayload.messages.length - 1];
  assert.equal(wireLastUser.role, "user");
  assert.match(wireLastUser.content, /C2H6O/);
  assert.match(wireLastUser.content, /C1-C2, C2-O3/);
  assert.match(wireLastUser.content, /apply_pending_draft/);

  // (e) edit_geometry_and_symmetry exposes apply_pending_draft in its tool schema.
  const draftTools = createWorkbenchTools({
    getState: async () => liveSnap,
    editGeometryAndSymmetry: async args => ({ok: true, applied: "sketch2d", ...args}),
  });
  const editTool = draftTools.find(t => t.name === "edit_geometry_and_symmetry");
  assert.ok(editTool.parameters.properties.action.enum.includes("apply_pending_draft"));
  const draftRes = await editTool.execute({action: "apply_pending_draft"});
  assert.equal(draftRes.applied, "sketch2d");
}

// 13. Phase-profile & WebGPU diagnostic breakdown i18n parity & placeholder consistency.
{
  const phaseKeys = [
    "phaseProfileSummaryTitle",
    "phaseProfileSummaryRij",
    "phaseProfileSummaryRijGpu",
    "phaseProfileSummaryXc",
    "phaseProfileSummaryXcGpu",
    "phaseProfileSummaryDiag",
    "phaseProfileSummaryGemm",
    "phaseProfileSummaryPrep",
    "phaseProfileAccelLabel",
    "phaseProfileAccelCpu",
    "phaseProfileAccelWebGpu",
    "phaseProfileModePrefix",
    "phaseProfileRowRij",
    "phaseProfileRowXc",
    "phaseProfileRowLinalg",
    "phaseProfileRowPrep",
    "phaseProfileGpuCalls",
    "phaseProfileCalls",
    "phaseProfileGpuPrep",
    "phaseProfileRijDims",
    "phaseProfileXcProposal",
    "phaseProfileXcAnchor",
    "phaseProfileXcDelta",
    "phaseProfileXcFallback",
    "phaseProfileDiagDetail",
    "phaseProfileGemmDetail",
    "phaseProfileRijPrepSub",
  ];
  const extractPlaceholders = s => [...String(s).matchAll(/\{(\w+)\}/g)].map(m => m[1]).sort();
  for (const key of phaseKeys) {
    const zh = translations.zh[key];
    const en = translations.en[key];
    assert.equal(typeof zh, "string", `missing zh key ${key}`);
    assert.equal(typeof en, "string", `missing en key ${key}`);
    assert.ok(!/[\u3400-\u9fff]/.test(en), `CJK leaked into en.${key}: ${en}`);
    assert.deepEqual(
      extractPlaceholders(zh),
      extractPlaceholders(en),
      `placeholder mismatch on ${key}`,
    );
  }
}

// 14. P0/P1 scientific correctness & first-screen UX i18n parity & honesty checks.
{
  const p0p1Keys = [
    "calcActivityAria",
    "calcActivityAriaEst",
    "heroValueProp",
    "heroStripAria",
    "qsChipWater",
    "qsChipEthanol",
    "qsChipBenzene",
    "qsChipAi",
    "uiModeToggleAria",
    "uiModeSimple",
    "uiModePro",
    "statusInputChanged",
    "staleResultBanner",
    "minimalBasisWarning",
    "vibrationCostAutoGrid",
    "vibFreqOnlyTitle",
    "vibNoIrIntensityNote",
    "thermoSigmaLabel",
    "thermoSigmaModeAria",
    "thermoSigmaAuto",
    "thermoSigmaAutoResolved",
    "thermoSigmaManual",
    "thermoSigmaValueAria",
    "costEstimateBadge",
    "elapsedWithEst",
    "catCommonMethods",
    "catResearchMethods",
  ];
  const extractPlaceholders = s => [...String(s).matchAll(/\{(\w+)\}/g)].map(m => m[1]).sort();
  for (const key of p0p1Keys) {
    const zh = translations.zh[key];
    const en = translations.en[key];
    assert.equal(typeof zh, "string", `missing zh key ${key}`);
    assert.equal(typeof en, "string", `missing en key ${key}`);
    assert.ok(!/[\u3400-\u9fff]/.test(en), `CJK leaked into en.${key}: ${en}`);
    assert.deepEqual(
      extractPlaceholders(zh),
      extractPlaceholders(en),
      `placeholder mismatch on ${key}`,
    );
  }
  // Honest labeling: GFN2-xTB Ethanol quick-start must not claim IR intensities, and
  // progress aria-label must not claim "total duration unknown".
  assert.doesNotMatch(translations.zh.qsEthanolTitle, /IR/);
  assert.doesNotMatch(translations.en.qsEthanolTitle, /\bIR\b/);
  assert.doesNotMatch(translations.zh.calcActivityAria, /总时间未知/);
  assert.doesNotMatch(translations.en.calcActivityAria, /unknown/i);
}

// 15. Zero-API-key free trial presets (kilo-free & ovh-free), Retry-After parsing,
// abortable backoff retry, automatic failover, and structured AgentRateLimitError.
{
  const kilo = getAgentProviderPreset("kilo-free");
  const ovh = getAgentProviderPreset("ovh-free");
  assert.equal(kilo.id, "kilo-free");
  assert.equal(kilo.baseUrl, "https://api.kilo.ai/api/gateway");
  assert.equal(kilo.defaultModel, "kilo-auto/free");
  assert.equal(kilo.requiresKey, false);
  assert.equal(kilo.isFreeCommunity, true);
  assert.equal(kilo.fallbackProviderId, "ovh-free");
  assert.equal(resolveChatCompletionsUrl(kilo.baseUrl), "https://api.kilo.ai/api/gateway/chat/completions");

  assert.equal(ovh.id, "ovh-free");
  assert.equal(ovh.baseUrl, "https://oai.endpoints.kepler.ai.cloud.ovh.net/v1");
  assert.equal(ovh.defaultModel, "gpt-oss-20b");
  assert.equal(ovh.requiresKey, false);
  assert.equal(ovh.isFreeCommunity, true);
  assert.equal(ovh.fallbackProviderId, "kilo-free");
  assert.equal(
    resolveChatCompletionsUrl(ovh.baseUrl),
    "https://oai.endpoints.kepler.ai.cloud.ovh.net/v1/chat/completions",
  );

  assert.equal(isFreeCommunityConfig(defaultAgentConfig()), true);
  assert.equal(isFreeCommunityConfig({provider: "ovh-free", baseUrl: ovh.baseUrl, model: ovh.defaultModel, apiKey: ""}), true);
  assert.equal(isFreeCommunityConfig({provider: "custom", baseUrl: kilo.baseUrl, model: "m", apiKey: ""}), true);
  assert.equal(isFreeCommunityConfig({provider: "custom", baseUrl: kilo.baseUrl, model: "m", apiKey: "sk-own"}), false);
  assert.equal(isFreeCommunityConfig({provider: "deepseek", baseUrl: "https://api.deepseek.com/v1", model: "deepseek-chat", apiKey: "sk-own"}), false);
  assert.equal(isFreeCommunityConfig({provider: "ollama", baseUrl: "http://127.0.0.1:11434/v1", model: "qwen2.5:7b", apiKey: ""}), false);

  // parseRetryAfterSeconds: numeric header, clamping, HTTP-date, body fallback, absent.
  assert.equal(parseRetryAfterSeconds(new Headers({"Retry-After": "4"})), 4);
  assert.equal(parseRetryAfterSeconds({"retry-after": "0.2"}), 1);
  assert.equal(parseRetryAfterSeconds({"Retry-After": "999"}), 120);
  const futureDate = new Date(Date.now() + 15_000).toUTCString();
  const parsedDate = parseRetryAfterSeconds(new Headers({"Retry-After": futureDate}));
  assert.ok(parsedDate >= 10 && parsedDate <= 20, `expected ~15s from HTTP-date, got ${parsedDate}`);
  assert.equal(parseRetryAfterSeconds(new Headers(), "Rate limit exceeded, please retry in 7.5 sec"), 7.5);
  assert.equal(parseRetryAfterSeconds(new Headers(), "Try again; retry after 200 seconds"), 120);
  assert.equal(parseRetryAfterSeconds(new Headers(), "Rate limit exceeded"), null);

  // Omitted Authorization header when apiKey is empty on kilo-free.
  let capturedAuth = "SENTINEL";
  await streamChatCompletion(
    defaultAgentConfig(),
    {messages: [{role: "user", content: "hi"}]},
    {
      stream: false,
      fetch: async (_url, init) => {
        capturedAuth = init.headers.Authorization;
        return new Response(JSON.stringify({choices: [{message: {content: "ok"}}]}), {
          status: 200,
          headers: {"Content-Type": "application/json"},
        });
      },
    },
  );
  assert.equal(capturedAuth, undefined, "Authorization header must be omitted when apiKey is empty");

  // 429 + Retry-After: 1 -> automatic retry succeeds on same provider and fires retry event.
  let retryCalls = 0;
  const retryEvents = [];
  const retrySleeps = [];
  const retryRes = await streamChatCompletion(
    defaultAgentConfig(),
    {messages: [{role: "user", content: "test retry"}]},
    {
      stream: false,
      sleep: async ms => { retrySleeps.push(ms); },
      onRateLimitEvent: evt => retryEvents.push(evt),
      fetch: async () => {
        retryCalls += 1;
        if (retryCalls === 1) {
          return new Response(JSON.stringify({error: {message: "Too many requests"}}), {
            status: 429,
            headers: {"Retry-After": "1"},
          });
        }
        return new Response(JSON.stringify({choices: [{message: {content: "recovered after retry"}}]}), {
          status: 200,
          headers: {"Content-Type": "application/json"},
        });
      },
    },
  );
  assert.equal(retryCalls, 2);
  assert.equal(retryRes.content, "recovered after retry");
  assert.equal(retryEvents.length, 1);
  assert.equal(retryEvents[0].kind, "retry");
  assert.equal(retryEvents[0].retryAfterSec, 1);
  assert.equal(retrySleeps[0], 1500);

  // 429 on kilo-free (no Retry-After) -> seamless failover to ovh-free (gpt-oss-20b) succeeds!
  const failoverUrls = [];
  const failoverModels = [];
  const failoverEvents = [];
  const failoverRes = await streamChatCompletion(
    defaultAgentConfig(),
    {messages: [{role: "user", content: "test failover"}]},
    {
      stream: false,
      sleep: async () => {},
      onRateLimitEvent: evt => failoverEvents.push(evt),
      fetch: async (url, init) => {
        failoverUrls.push(url);
        failoverModels.push(JSON.parse(init.body).model);
        if (url.includes("api.kilo.ai")) {
          return new Response(JSON.stringify({error: {message: "Free quota temporarily busy"}}), {status: 429});
        }
        return new Response(JSON.stringify({
          model: "gpt-oss-20b",
          choices: [{message: {content: "served by ovh backup"}}],
        }), {status: 200, headers: {"Content-Type": "application/json"}});
      },
    },
  );
  assert.equal(failoverRes.content, "served by ovh backup");
  assert.equal(failoverRes.model, "gpt-oss-20b");
  assert.deepEqual(failoverUrls, [
    "https://api.kilo.ai/api/gateway/chat/completions",
    "https://oai.endpoints.kepler.ai.cloud.ovh.net/v1/chat/completions",
  ]);
  assert.deepEqual(failoverModels, ["kilo-auto/free", "gpt-oss-20b"]);
  assert.equal(failoverEvents.length, 1);
  assert.equal(failoverEvents[0].kind, "failover");
  assert.equal(failoverEvents[0].fromProvider, "kilo-free");
  assert.equal(failoverEvents[0].toProvider, "ovh-free");

  // 429 on BOTH kilo-free and ovh-free -> throws structured AgentRateLimitError!
  await assert.rejects(
    () => streamChatCompletion(
      defaultAgentConfig(),
      {messages: [{role: "user", content: "both rate limited"}]},
      {
        stream: false,
        sleep: async () => {},
        fetch: async () => new Response(JSON.stringify({error: {message: "Busy"}}), {
          status: 429,
          headers: {"Retry-After": "30"},
        }),
      },
    ),
    err => {
      assert.ok(err instanceof AgentRateLimitError);
      assert.equal(err.code, "RATE_LIMIT");
      assert.equal(err.status, 429);
      assert.equal(err.retryAfterSec, 30);
      assert.equal(err.isFreeCommunity, true);
      assert.equal(err.triedFallback, true);
      return true;
    },
  );

  // AbortSignal cancels an active backoff wait immediately.
  const abortCtrl = new AbortController();
  const abortPromise = streamChatCompletion(
    {provider: "deepseek", baseUrl: "https://api.deepseek.com/v1", model: "deepseek-chat", apiKey: "sk-1"},
    {messages: [{role: "user", content: "abort during retry"}]},
    {
      stream: false,
      signal: abortCtrl.signal,
      onRateLimitEvent: () => abortCtrl.abort(),
      fetch: async () => new Response("rate limited", {status: 429, headers: {"Retry-After": "5"}}),
    },
  );
  await assert.rejects(() => abortPromise, err => err?.name === "AbortError");

  // New i18n keys: 100% ZH/EN parity, matching placeholders, 0 leaked CJK in EN.
  const freeTrialKeys = [
    "agentByokBannerText",
    "agentByokBannerBtn",
    "agentFreeTrialBadge",
    "agentProviderGroupByok",
    "agentProviderGroupFree",
    "agentRateLimitRetrying",
    "agentRateLimitFailover",
    "agentRateLimitFreeExhausted",
    "agentRateLimitByokExhausted",
    "agentRateLimitRetryHint",
    "agentRateLimitConfigureBtn",
  ];
  const extractPlaceholders = s => [...String(s).matchAll(/\{(\w+)\}/g)].map(m => m[1]).sort();
  for (const key of freeTrialKeys) {
    const zh = translations.zh[key];
    const en = translations.en[key];
    assert.equal(typeof zh, "string", `missing zh key ${key}`);
    assert.equal(typeof en, "string", `missing en key ${key}`);
    assert.ok(!/[\u3400-\u9fff]/.test(en), `CJK leaked into en.${key}: ${en}`);
    assert.deepEqual(extractPlaceholders(zh), extractPlaceholders(en), `placeholder mismatch on ${key}`);
  }

  // 12. HARP TS search integration in AI Copilot prompt, skills, tools, cost guard, and Markdown report.
  const harpPromptZh = buildAgentSystemPrompt({molecule: {formula: "HCN"}}, "zh");
  const harpPromptEn = buildAgentSystemPrompt({molecule: {formula: "HCN"}}, "en");
  assert.match(harpPromptZh, /HARP.*refine_ts/s);
  assert.match(harpPromptEn, /HARP.*refine_ts/s);
  const tsSkillEn = loadQcSkillContent("ts-neb-irc-workflow", {lang: "en"});
  assert.match(tsSkillEn.instructions, /harp/i);
  assert.match(tsSkillEn.instructions, /analytic HVP/i);

  // HARP cost gate: <= 12 atoms TS runs smoothly in smart mode; > 12 atoms asks confirmation mentioning HVP.
  assert.equal(
    estimateCalculationCost({mode: "ts", method: "harp"}, {molecule: {atomCount: 6}}).confirm,
    false,
  );
  const bigHarpTs = estimateCalculationCost({mode: "ts", method: "harp"}, {molecule: {atomCount: 15}});
  assert.equal(bigHarpTs.confirm, true);
  assert.match(bigHarpTs.reason, /HVP/);

  // run_reaction_path forwards method='harp', preset='h2co-h2-co', and refine_ts=true.
  let seenRxnArgs = null;
  const harpTools = createWorkbenchTools({
    async runReactionPath(args) {
      seenRxnArgs = args;
      return {
        ok: true,
        kind: args.kind,
        method: args.method,
        peakIndex: 3,
        forwardBarrierKcalMol: 82.5,
        refinedTs: {ok: true, ts: {verified: true, imaginaryFreqCm1: -1920.4, hessianMethod: "analytic-hvp"}},
      };
    },
  });
  const rxnTool = harpTools.find(t => t.name === "run_reaction_path");
  assert.ok(rxnTool.parameters.properties.method);
  assert.ok(rxnTool.parameters.properties.refine_ts);
  assert.ok(rxnTool.parameters.properties.preset.enum.includes("h2co-h2-co"));
  const rxnOut = await rxnTool.execute({kind: "neb", method: "harp", preset: "h2co-h2-co", refine_ts: true});
  assert.equal(seenRxnArgs.method, "harp");
  assert.equal(seenRxnArgs.refine_ts, true);
  assert.equal(rxnOut.refinedTs.ts.verified, true);

  // formatMarkdownReport prints TS verification and analytic HVP Hessian badge.
  const tsReport = formatMarkdownReport({
    molecule: {formula: "HCN", atomCount: 3, charge: 0, multiplicity: 1},
    lastResult: {
      method: "harp",
      energyEh: -93.12345678,
      ts: {verified: true, status: "first_order_saddle", imaginaryFreqCm1: -1150.2, hessianMethod: "analytic-hvp"},
      vibrations: {modeCount: 3, imaginaryCount: 1},
    },
  }, "", "en");
  assert.match(tsReport, /Verified 1st-order saddle/);
  assert.match(tsReport, /1150\.2i cm⁻¹/);
  assert.match(tsReport, /analytic HVP Hessian/);
}

console.log("agent-unit-test passed");
