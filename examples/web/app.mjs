import {parseXYZ, formatXYZ, elements, moleculeView, bondPosition} from "./molecule.mjs";
import {exampleOrbital, parseCube, surfacePoints, writeOrbitalCube} from "./cube.mjs";
import {extractIsosurface} from "./marching-cubes.mjs";
import {groupMethods, chooseMethod, unavailableReason, methodCategory, matchesMethodFilter, supportsScfDf} from "./methods.mjs";
import {makeJobLog} from "./job-log.mjs";
import {extraBases, packBasis, parseBasis} from "./basis.mjs";
import {orbitalRows} from "./orbitals.mjs";
import {translations} from "./i18n.mjs";

const byId = id => document.getElementById(id);
const xyz = byId("xyz"), method = byId("method"), basis = byId("basis"), charge = byId("charge");
const multiplicity = byId("multiplicity"), checkbox = byId("with-forces"), status = byId("job-status");
const vibrationToggle = byId("with-vibrations"), temperature = byId("vibration-temperature");
const modePicker = byId("vibration-mode"), vibrationPlayer = byId("play-vibration");
const engine = byId("engine"), run = byId("run"), optimize = byId("optimize"), cancel = byId("cancel");
const retryWasm = byId("retry-wasm"), wasmProgress = byId("wasm-progress");
const activity = byId("calculation-activity"), elapsed = byId("calculation-elapsed");
const file = byId("file"), viewport = byId("viewport"), slider = byId("isovalue"), grid = byId("grid");
const smiles = byId("smiles"), element = byId("element"), editMode = byId("edit-mode");
const basisFile = byId("basis-file"), basisRepresentation = byId("basis-representation");
const auxiliaryBasis = byId("auxiliary-basis"), useScfDf = byId("use-scf-df");
const methodFilter = byId("method-filter"), retryBasis = byId("retry-basis");
const maxScfIter = byId("max-scf-iter"), maxOptSteps = byId("max-opt-steps");
const energyTol = byId("energy-tol"), densityTol = byId("density-tol");
const langToggle = byId("lang-toggle");
const renderModeButton = byId("render-mode");
const engineTag = byId("engine-tag");
const view = moleculeView(byId("molecule"), editAt, () => Number(element.value));
const presets = {
  water: "3\nWater · Å\nO 0 0.1173 0\nH -0.7572 -0.4692 0\nH 0.7572 -0.4692 0\n",
  methane: "5\nMethane · Å\nC 0 0 0\nH 0.629 0.629 0.629\nH -0.629 -0.629 0.629\nH -0.629 0.629 -0.629\nH 0.629 -0.629 -0.629\n",
  ammonia: "4\nAmmonia · Å\nN 0 0 0.116\nH 0.940 0 -0.270\nH -0.470 0.814 -0.270\nH -0.470 -0.814 -0.270\n",
  oh: "2\nHydroxyl radical · Å\nO 0 0 0\nH 0.970 0 0\n",
  ethanol: "9\nEthanol · Å\nC -0.421 -0.256 0.000\nC 1.076 -0.025 0.000\nO -1.084 0.996 0.000\nH -0.713 -0.822 0.890\nH -0.713 -0.822 -0.890\nH 1.564 -0.999 0.000\nH 1.387 0.525 0.890\nH 1.387 0.525 -0.890\nH -2.036 0.840 0.000\n",
  benzene: "12\nBenzene · Å\n" + [["C", 1.397], ["H", 2.479]].flatMap(([sym, r]) =>
    Array.from({length: 6}, (_, i) => {
      const a = i * Math.PI / 3;
      return `${sym} ${(r * Math.cos(a)).toFixed(6)} ${(r * Math.sin(a)).toFixed(6)} 0.000000`;
    })).join("\n") + "\n",
};
const sessionKey = "gqc.web.session.v1";
const langKey = "gqc.web.lang";
let worker, ready = false, active, nextId = 0, model, result, previousResult, cube, surface, surfaceMesh;
let resultJobId, pendingOrbital, cachedWasm, wasmThreads = 1;
let smilesWorker, importing = false, catalog = new Map(), bases = [], defaultBasis, selection = [];
let preferredMethod = "pbe", lastMenuKey, logText;
let customBasis, basisError;
const parsedPresets = new Map();
const loadingPresets = new Set();
const undo = [], redo = [];
let lastCommittedSnapshot, xyzUndoTimer;
let surfaceTimer;
let elapsedTimer;
let vibrationFrame, vibrationRequest;
let currentLang = "zh";

function readStorage(key) {
  try { return globalThis.localStorage?.getItem(key) ?? null; } catch { return null; }
}
function writeStorage(key, value) {
  try { globalThis.localStorage?.setItem(key, value); } catch { /* Private browsing or quota. */ }
}

function applyLanguage(lang) {
  currentLang = lang === "en" ? "en" : "zh";
  document.documentElement.lang = currentLang === "en" ? "en" : "zh-CN";
  const dict = translations[currentLang];
  for (const node of document.querySelectorAll("[data-i18n]")) {
    const key = node.dataset.i18n;
    if (dict[key]) node.textContent = dict[key];
  }
  methodFilter.placeholder = dict.methodFilterPlaceholder;
  langToggle.textContent = dict.langButton;
}

function persistSession() {
  writeStorage(sessionKey, JSON.stringify({
    xyz: xyz.value, charge: charge.value, multiplicity: multiplicity.value,
    method: preferredMethod, basis: defaultBasis, grid: grid.value,
  }));
}

function message(text, error = false) {
  status.textContent = text; status.dataset.error = error;
}

function updateElapsed() {
  if (!active) return;
  const seconds = Math.floor((performance.now() - active.started) / 1000);
  elapsed.textContent = `已用 ${seconds < 60 ? `${seconds} 秒` : `${Math.floor(seconds / 60)} 分 ${seconds % 60} 秒`}`;
}

function calculationProgress({phase, count}) {
  if (phase === "geometry") active.evaluation = count;
  if (phase === "vibrations") active.vibrationStep = count;
  if (phase === "scf" && active.vibrationStep !== undefined) {
    const total = 6 * active.job.numbers.length;
    const prefix = active.vibrationStep === 0 ? "正在检查中心几何的解析力" :
      `正在计算振动频率 · 位移 ${active.vibrationStep}/${total}`;
    message(`${prefix}（SCF 第 ${count} 轮）· ${active.job.method.toUpperCase()}…`);
    return;
  }
  const stage = {
    auxiliary: "正在加载辅助基组",
    geometry: "正在评估试探几何",
    preparation: "正在准备基组、积分或网格",
    electronic: "正在计算电子结构，首轮可能较慢",
    scf: `已完成 SCF 第 ${count} 轮，正在继续电子计算`,
    forces: "正在计算解析力",
    results: "正在整理结果",
    vibrations: count === 0 ? "正在检查中心几何的解析力" :
      `正在计算振动频率 · 位移 ${count}/${6 * active.job.numbers.length}`,
  }[phase];
  if (!stage) return;
  const geometry = active.evaluation ? ` · 几何评估 ${active.evaluation}` : "";
  message(`${stage} · ${active.job.method.toUpperCase()}${geometry}…`);
}

function buttons() {
  const busy = Boolean(active || importing);
  const spin = Number(multiplicity.value);
  const validSpin = Number.isInteger(spin) && spin >= 1;
  const group = catalog.get(method.value);
  const selected = validSpin ? chooseMethod(group, spin) : undefined;
  run.disabled = !model || !ready || busy || !selected?.cpu || (usesExternalBasis() && !pickedBasis());
  optimize.disabled = run.disabled || !selected?.forces;
  cancel.hidden = !active;
  activity.hidden = !active;
  if (active && elapsedTimer === undefined) {
    updateElapsed();
    elapsedTimer = setInterval(updateElapsed, 1000);
  } else if (!active && elapsedTimer !== undefined) {
    clearInterval(elapsedTimer); elapsedTimer = undefined;
  }
  for (const control of [xyz, charge, multiplicity, file, grid, smiles, editMode, methodFilter,
    maxScfIter, maxOptSteps, energyTol, densityTol, byId("sample-cube"),
    byId("import-smiles"), ...document.querySelectorAll("[data-preset]")]) control.disabled = busy;
  method.disabled = busy || !ready;
  checkbox.disabled = busy || !selected?.cpu || !selected.forces;
  vibrationToggle.disabled = checkbox.disabled;
  temperature.disabled = vibrationToggle.disabled || !vibrationToggle.checked;
  const vibrationCost = byId("vibration-cost");
  vibrationCost.hidden = temperature.disabled && !active?.job.vibrationTemperature;
  if (!vibrationCost.hidden) {
    const dftLowGrid = group?.dft && Number(grid.value) < 4;
    vibrationCost.textContent = dftLowGrid
      ? "使用解析力做中心差分，每个原子需额外评估 6 次；建议先优化结构，DFT 振动建议将网格提升至 4 以上以降低网格噪声。"
      : "使用解析力做中心差分，每个原子需额外评估 6 次；建议优化后分析。";
  }
  editMode.disabled = busy || Boolean(vibrationFrame);
  basis.disabled = busy || !ready || method.value === "gfn2-xtb" || Boolean(selected?.basis);
  basisFile.disabled = basisRepresentation.disabled = basis.disabled;
  const canScfDf = supportsScfDf(group, selected);
  useScfDf.disabled = busy || !ready || !canScfDf;
  auxiliaryBasis.disabled = busy || !ready || !(selected?.auxiliary || (canScfDf && useScfDf.checked));
  element.disabled = busy || !["add", "replace"].includes(editMode.value);
  byId("undo").disabled = busy || !undo.length;
  byId("redo").disabled = busy || !redo.length;
  byId("save-xyz").disabled = !model;
  byId("stop-smiles").hidden = !importing;
  byId("import-smiles").hidden = importing;
}

function syncMethod() {
  const spin = Number(multiplicity.value);
  const mode = !Number.isInteger(spin) || spin < 1 ? "invalid" : spin === 1 ? "restricted" : "unrestricted";
  const filter = methodFilter.value.trim();
  const menuKey = `${mode}\0${filter.toLowerCase()}`;
  if (catalog.size && mode !== "invalid" && menuKey !== lastMenuKey) {
    lastMenuKey = menuKey;
    const categoryOrder = [
      ["featured", "常用方法"],
      ["wavefunction", "波函数 / 半经验"],
      ["dft", "命名 DFT 泛函"],
      ["libxc", "LibXC 泛函"],
    ];
    const groups = new Map(categoryOrder.map(([key, label]) => {
      const optgroup = document.createElement("optgroup");
      optgroup.label = label;
      return [key, optgroup];
    }));
    const excluded = new Map();
    for (const group of catalog.values()) {
      const entry = chooseMethod(group, spin);
      if (entry?.cpu) {
        if (matchesMethodFilter(group, entry, filter)) {
          groups.get(methodCategory(group, entry)).append(new Option(group.label, group.id));
        }
      } else {
        const reason = unavailableReason(entry);
        if (!excluded.has(reason)) excluded.set(reason, []);
        excluded.get(reason).push(group.label);
      }
    }
    const populated = [...groups.values()].filter(optgroup => optgroup.children.length);
    if (populated.length) {
      method.replaceChildren(...populated);
      if (method.querySelector(`option[value="${CSS.escape(preferredMethod)}"]`)) method.value = preferredMethod;
      else if (method.querySelector('option[value="pbe"]')) method.value = "pbe";
    } else {
      method.replaceChildren(new Option("无匹配方法", ""));
    }
    const unavailableCount = [...excluded.values()].reduce((count, list) => count + list.length, 0);
    byId("unavailable-methods").hidden = !unavailableCount;
    byId("unavailable-summary").textContent = `为什么有些方法不能运行？（${unavailableCount} 项含别名）`;
    byId("unavailable-list").textContent = [...excluded].map(([reason, names]) =>
      `${reason}（${names.length}）\n${names.join(" · ")}`).join("\n\n");
  }
  const group = catalog.get(method.value);
  const selected = mode === "invalid" ? undefined : chooseMethod(group, spin);
  byId("dft-options").hidden = !group?.dft;
  const canScfDf = supportsScfDf(group, selected);
  byId("scf-df-option").hidden = !canScfDf;
  const showAux = Boolean(selected?.auxiliary || (canScfDf && useScfDf.checked));
  byId("auxiliary-controls").hidden = !showAux;
  if (showAux) {
    byId("auxiliary-label").textContent = selected?.auxiliary ? "相关拟合辅助基组" : "SCF 密度拟合辅助基组";
    byId("auxiliary-detail").textContent = selected?.auxiliary
      ? "只拟合 CCSD(T) 的相关积分；RHF 参考态不做密度拟合。"
      : "使用原生 CPU 密度拟合（RI/DF）加速较大体系；若所选泛函不支持 CPU DF，求解器会直接报错提示。";
  }
  const basisChoices = !catalog.size ? [] : method.value === "gfn2-xtb" ? [""] : selected?.basis ? [selected.basis] :
    [...bases, ...extraBases.keys(), ...(customBasis ? ["local-bse"] : [])];
  if (Array.from(basis.options, option => option.value).join("\0") !== basisChoices.join("\0")) {
    basis.replaceChildren(...basisChoices.map(name => new Option(name === "local-bse" ? `${customBasis.name}（本地）` :
      extraBases.get(name) ?? (name || "方法内置"), name)));
    if (basisChoices.includes(defaultBasis)) basis.value = defaultBasis;
  }
  const reference = selected?.name.toUpperCase().replace("WB97M", "ωB97M");
  const explanation = mode === "invalid" ? "自旋多重度必须是大于等于 1 的整数。"
    : !selected?.forces ? "此自旋实现只支持能量。" : selected.basis ? `方法固定基组：${selected.basis}。`
      : method.value === "wb97m-v" ? "包含自洽 VV10；默认网格可能很慢，可停止或显式调整网格。" : "";
  const switched = group && mode !== "invalid" && !filter && preferredMethod !== method.value
    ? `原选方法在当前自旋不可用，暂用 ${group.label}。` : "";
  byId("method-detail").textContent = mode === "invalid" ? explanation
    : group ? [reference ?? group.label, explanation, switched].filter(Boolean).join(" · ") : "";
  byId("basis-controls").hidden = Boolean(selected?.basis) || method.value === "gfn2-xtb";
  showBasisStatus();
  buttons();
}

function usesExternalBasis() { return extraBases.has(basis.value) || basis.value === "local-bse"; }

function pickedBasis() { return basis.value === "local-bse" ? customBasis : parsedPresets.get(basis.value); }

/** The presets are same-origin; the custom file itself is never sent to the server. */
async function showBasisStatus() {
  const choice = basis.value, external = usesExternalBasis();
  const detail = byId("basis-detail");
  byId("basis-representation-control").hidden = !external;
  detail.hidden = !external;
  if (!external) return;
  if (extraBases.has(choice) && !parsedPresets.has(choice) && !loadingPresets.has(choice) && basisError?.choice !== choice) {
    loadingPresets.add(choice);
    detail.textContent = "正在加载基组数据…";
    try {
      const response = await fetch(new URL(`./basis-data/${choice}.json`, import.meta.url));
      if (!response.ok) throw new Error("预置基组加载失败。");
      parsedPresets.set(choice, parseBasis(await response.text()));
    } catch (error) { basisError = {choice, message: error.message}; }
    loadingPresets.delete(choice);
    if (basis.value === choice) { showBasisStatus(); buttons(); }
    return;
  }
  const data = pickedBasis();
  const hasError = Boolean(basisError?.choice === choice && !data);
  retryBasis.hidden = !hasError;
  detail.dataset.error = hasError;
  detail.textContent = data ? `BSE 数据版本 ${data.version} · ${choice === "local-bse" ? `${data.elements.size} 种元素` : "预置 H–Ar；其他元素可导入完整 JSON"} · ` +
    ((basisRepresentation.value || data.representation) === "spherical" ? "球谐" : (basisRepresentation.value || data.representation) === "cartesian" ? "笛卡尔" : "请选择轨道表示")
    : hasError ? basisError.message : "正在加载基组数据…";
}

/** Source both runnable choices and unavailable reasons from this Worker build. */
function loadCatalog(data) {
  catalog = groupMethods(data.methods); bases = data.bases;
  defaultBasis ??= bases.find(name => name.toLowerCase() === "sto-3g") ?? bases[0];
  lastMenuKey = undefined;
  syncMethod();
}

function syncRenderModeButton() {
  const activeMode = view.renderer();
  renderModeButton.textContent = activeMode === "webgl2" ? "WebGL2" : "2D";
  renderModeButton.disabled = !view.hasWebGL();
  renderModeButton.setAttribute("aria-pressed", String(activeMode === "webgl2"));
}

function draw() {
  // Keep the final forces in the report, but leave the optimized geometry uncluttered.
  const forceVectors = result?.optimized ? undefined : result?.forces;
  if (vibrationFrame) {
    view.set(vibrationFrame, undefined, undefined, [], null);
    byId("view-tag").textContent = `振动模式 · ${modePicker.selectedOptions[0].textContent}`;
    return;
  }
  view.set(model, forceVectors, surface, selection, surfaceMesh);
  byId("view-tag").textContent = cube ? (cube.orbital?.label ?? (cube.example ? "H 2p_z · 解析示例"
    : view.renderer() === "webgl2" ? "CUBE · 3D 等值面网格" : "CUBE · 等值点预览"))
    : forceVectors ? "BALL & STICK · FORCE VECTORS" : "BALL & STICK";
}

/** Stop the preview without applying displaced coordinates to the editor. */
function stopVibration() {
  if (!vibrationFrame) return;
  cancelAnimationFrame(vibrationRequest);
  vibrationFrame = undefined;
  vibrationPlayer.textContent = "播放";
  vibrationPlayer.setAttribute("aria-pressed", "false");
  editorMode();
}

/** Animate an exaggerated signed mode; playback speed is not physical. */
function playVibration() {
  if (vibrationFrame) { stopVibration(); return; }
  if (!result?.vibrations?.modes.length) return;
  selectCube(null);
  const {numbers, coordinates, vibrations} = result;
  vibrationFrame = {numbers, coordinates: coordinates.slice()};
  view.holdFit();
  view.setMode("rotate");
  byId("view-help").textContent = "振动预览 · 拖动旋转 · 停止后可编辑";
  vibrationPlayer.textContent = "停止动画";
  vibrationPlayer.setAttribute("aria-pressed", "true");
  buttons();
  const start = performance.now();
  const amplitude = byId("vibration-amplitude");
  let modeIndex, direction, maximum;
  const animate = now => {
    if (modeIndex !== modePicker.value) {
      modeIndex = modePicker.value;
      direction = vibrations.modes[Number(modeIndex)].displacements;
      maximum = 0;
      for (let axis = 0; axis < direction.length; axis += 3)
        maximum = Math.max(maximum, Math.hypot(direction[axis], direction[axis + 1], direction[axis + 2]));
    }
    const factor = Number(amplitude.value) * Math.sin((now - start) * Math.PI / 750) / (maximum || 1);
    coordinates.forEach((value, index) => { vibrationFrame.coordinates[index] = value + factor * direction[index]; });
    draw();
    vibrationRequest = requestAnimationFrame(animate);
  };
  vibrationRequest = requestAnimationFrame(animate);
}

/** Keep modes visible when an unstable spectrum precludes thermochemistry. */
function showVibrations() {
  stopVibration();
  const vibrations = result?.vibrations, error = result?.vibrationError;
  const hint = byId("vibration-status"), thermoOutput = byId("vibration-thermo");
  byId("vibration-results").hidden = !vibrations && !error;
  byId("vibration-controls").hidden = !vibrations?.modes.length;
  thermoOutput.hidden = !vibrations?.thermo;
  modePicker.replaceChildren();
  hint.dataset.error = Boolean(error);
  if (!vibrations) { hint.textContent = error ? `振动分析未完成：${error}` : ""; return; }
  const {modes, thermo, temperatureK, asymmetry, stationary, maxForceEhBohr, forceToleranceEhBohr} = vibrations;
  modes.forEach(({frequencyCm1}, index) => modePicker.add(new Option(
    `${index + 1} · ${Math.abs(frequencyCm1).toFixed(2)}${frequencyCm1 < 0 ? "i" : ""} cm⁻¹`, index)));
  hint.textContent = `${modes.length} 个模式 · ${temperatureK} K · Hessian 差分不对称度 ${asymmetry.toExponential(1)} Eₕ/Bohr²。` +
    (!stationary ? ` 投影曲率（非平稳几何）：最大力 ${maxForceEhBohr.toExponential(2)} Eₕ/Bohr 超过阈值 ${forceToleranceEhBohr.toExponential(2)}，未给出振动热力学。` :
      thermo ? "" : " 有虚频、软模或数值超出范围，未给出振动热力学。") +
    (modes.length ? " 播放速度和振幅仅用于显示。" : "");
  if (thermo) {
    const thermoLines = [
      "振动贡献",
      `零点能 ZPE       ${thermo.zpeKJMol.toFixed(5)} kJ/mol`,
      `内能 U_vib      ${thermo.internalKJMol.toFixed(5)} kJ/mol`,
      `Helmholtz A_vib ${thermo.helmholtzKJMol.toFixed(5)} kJ/mol`,
      `熵 S_vib        ${thermo.entropyJMolK.toFixed(5)} J/(mol·K)`,
      `定容热容 Cv_vib ${thermo.cvJMolK.toFixed(5)} J/(mol·K)`,
    ];
    if (Number.isFinite(thermo.enthalpyCorrectionKJMol) && Number.isFinite(thermo.gibbsCorrectionKJMol)) {
      const kjPerEh = 2625.4996394798254;
      thermoLines.push(
        "",
        `理想气体 RRHO 热力学（${temperatureK} K, 1 atm, σ = ${thermo.symmetryNumber}）`,
        `总熵 S_total    ${thermo.totalEntropyJMolK.toFixed(5)} J/(mol·K)`,
        `焓修正 H_corr   ${thermo.enthalpyCorrectionKJMol.toFixed(5)} kJ/mol   H = ${(result.energy + thermo.enthalpyCorrectionKJMol / kjPerEh).toFixed(8)} Eₕ`,
        `自由能 G_corr   ${thermo.gibbsCorrectionKJMol.toFixed(5)} kJ/mol   G = ${(result.energy + thermo.gibbsCorrectionKJMol / kjPerEh).toFixed(8)} Eₕ`,
      );
    }
    thermoOutput.textContent = thermoLines.join("\n");
  }
}

function showOrbitals() {
  pendingOrbital = undefined;
  if (cube?.orbital) selectCube(null);
  const spectrum = result?.orbitals, tables = byId("orbital-tables"), hint = byId("orbital-status");
  tables.replaceChildren(); tables.removeAttribute("aria-busy");
  byId("orbital-results").hidden = !result;
  hint.textContent = !spectrum ? "本次计算未返回 HF / KS 分子轨道。" : spectrum.canSample
    ? "点击任一轨道预览三维等值图，无需重跑 SCF。" : "能级已列出；轨道网格目前支持最高 f 壳层。";
  hint.dataset.error = false;
  if (!spectrum) return;
  const evPerHartree = 27.211386245988;
  spectrum.channels.forEach((channel, spin) => {
    const spinLabel = spectrum.channels.length === 1 ? "" : ["α", "β"][spin];
    const table = document.createElement("table");
    table.createCaption().textContent = spinLabel ? `${spinLabel} 自旋` : "共享空间轨道";
    const header = table.createTHead().insertRow();
    for (const name of ["轨道", "占据电子", "能量 / Eₕ", "能量 / eV"]) {
      const cell = document.createElement("th"); cell.textContent = name; cell.scope = "col"; header.append(cell);
    }
    const body = table.createTBody();
    for (const {index, energy, electrons, frontier} of orbitalRows(spectrum, spin)) {
      const row = body.insertRow(), choice = row.insertCell();
      const name = `MO ${index + 1}${frontier ? ` · ${frontier}` : ""}`;
      if (spectrum.canSample) {
        const button = document.createElement("button");
        button.type = "button"; button.className = "quiet orbital-choice"; button.textContent = name;
        button.dataset.spin = spin; button.dataset.orbital = index;
        button.setAttribute("aria-pressed", "false");
        button.setAttribute("aria-label", spinLabel ? `${spinLabel} ${name}` : name);
        button.addEventListener("click", () => previewOrbital(button, spin, index,
          `${spinLabel ? `${spinLabel} · ` : ""}${name}`));
        choice.append(button);
      } else choice.textContent = name;
      for (const value of [electrons, energy.toFixed(8), (energy * evPerHartree).toFixed(4)]) {
        row.insertCell().textContent = value;
      }
    }
    tables.append(table);
  });
}

function previewOrbital(button, spin, index, label) {
  if (pendingOrbital || !ready || active || !result?.orbitals?.canSample) return;
  pendingOrbital = {id: ++nextId, button, label, spin, index};
  byId("orbital-tables").setAttribute("aria-busy", "true");
  byId("orbital-status").dataset.error = false;
  byId("orbital-status").textContent = `正在采样 ${label} 的 WASM FP64 网格…`;
  worker.postMessage({type: "orbital", id: pendingOrbital.id, jobId: resultJobId, spin, index});
}

function showResult() {
  const container = byId("metrics");
  container.replaceChildren();
  byId("download").disabled = !result;
  byId("download-json").hidden = !result?.optimized;
  byId("force-results").hidden = !result?.forces;
  showVibrations();
  showOrbitals();
  if (!result) {
    const hint = document.createElement("p");
    hint.className = "placeholder"; hint.textContent = "运行计算后，结果在这里显示。";
    container.append(hint); draw(); return;
  }
  const data = [
    ["总能量 · Eₕ", result.energy.toFixed(9)],
    [result.optimized ? "优化步数" : "迭代次数", result.iterations],
    [result.optimized ? "最大力 · Eₕ/Bohr" : "收敛残差", result.residual.toExponential(2)],
  ];
  for (const [label, value] of data) {
    const card = document.createElement("div"), key = document.createElement("small"), number = document.createElement("strong");
    key.textContent = label; number.textContent = value; card.append(key, number); container.append(card);
  }
  if (result.forces) byId("forces").textContent = result.numbers.map((number, index) =>
    `${String(index + 1).padStart(2)} ${elements[number].padEnd(2)}  ${result.forces.slice(3 * index, 3 * index + 3).map(value => value.toExponential(7).padStart(14)).join(" ")}`
  ).join("\n");
  draw();
}

function recordLog(job, started, state, result, error) {
  logText = makeJobLog(job, {result, duration: (performance.now() - started) / 1000, state, error});
  byId("job-log").textContent = logText;
  byId("log-results").hidden = false;
}

function selectCube(input) {
  if (input) stopVibration();
  clearTimeout(surfaceTimer);
  cube = input; surface = undefined; surfaceMesh = null;
  byId("surface-controls").hidden = !cube;
  byId("orbital-phase").hidden = byId("download-cube").hidden = !cube?.orbital;
  if (!cube?.orbital) byId("orbital-tables").querySelector('[aria-pressed="true"]')?.setAttribute("aria-pressed", "false");
  if (cube) refreshSurface();
  else draw();
}

function refreshSurface() {
  if (!cube) return;
  const value = Math.max(cube.maximum, -cube.minimum) * (Number(slider.value) / 100) ** 2;
  byId("iso-label").textContent = `${cube.minimum < 0 ? "±" : ""}${value.toPrecision(3)}`;
  if (view.renderer() === "webgl2") {
    surfaceMesh = extractIsosurface(cube, value);
    surface = undefined;
  } else {
    surfaceMesh = null;
    surface = surfacePoints(cube, value);
  }
  draw();
}

function updateGeometry(clearCube = true) {
  const detail = byId("input-detail");
  result = null;
  clearSelection();
  try {
    model = parseXYZ(xyz.value);
    detail.textContent = `${model.numbers.length} 个原子 · 坐标单位 Å`;
    detail.dataset.error = "false";
  } catch (error) {
    model = undefined; detail.textContent = error.message; detail.dataset.error = "true";
  }
  if (clearCube) selectCube(null);
  showResult(); syncMethod();
}

function clearSelection() {
  selection = [];
  byId("measurement").textContent = "";
}

/** Only adjust the default spin when the edited electron count makes the current value impossible. */
function repairSpin() {
  if (!model || !charge.checkValidity()) return;
  const electrons = electronCount(model.numbers, Number(charge.value));
  const spin = Number(multiplicity.value);
  if (!spin || spin > electrons + 1 || (electrons + spin) % 2 === 0) {
    multiplicity.value = electrons % 2 === 0 ? "1" : "2";
  }
  syncMethod();
}

function electronCount(numbers, chargeValue) {
  const data = pickedBasis();
  return numbers.reduce((sum, number) => sum + number - (data?.elements.get(number)?.core ?? 0), -chargeValue);
}

function snapshotState(keepView = false) {
  return {xyz: xyz.value, charge: charge.value, spin: multiplicity.value, keepView};
}

function commitGeometrySnapshot() {
  clearTimeout(xyzUndoTimer);
  xyzUndoTimer = undefined;
  lastCommittedSnapshot = snapshotState();
}

function rememberGeometry(keepView = false) {
  clearTimeout(xyzUndoTimer);
  xyzUndoTimer = undefined;
  undo.push(snapshotState(keepView));
  redo.length = 0;
  if (undo.length > 30) undo.shift();
}

function atomPoint(atomIndex) {
  return model.coordinates.slice(3 * atomIndex, 3 * atomIndex + 3);
}

function formatMeasurement(picked) {
  const unit = atom => `${elements[model.numbers[atom]]}${atom + 1}`;
  if (picked.length === 1) return `${unit(picked[0])}：请选择第 2 个原子（测距/键角/二面角）。`;
  const vec = (a, b) => [0, 1, 2].map(axis => b[axis] - a[axis]);
  const dot = (u, v) => u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
  const cross = (u, v) => [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
  const norm = u => Math.hypot(u[0], u[1], u[2]);
  if (picked.length === 2) {
    const [left, right] = picked;
    const dist = norm(vec(atomPoint(left), atomPoint(right)));
    return `${unit(left)} – ${unit(right)}：${dist.toFixed(4)} Å`;
  }
  if (picked.length === 3) {
    const [a, b, c] = picked;
    const u = vec(atomPoint(b), atomPoint(a)), v = vec(atomPoint(b), atomPoint(c));
    const denom = norm(u) * norm(v);
    const angle = denom > 1e-12 ? Math.acos(Math.max(-1, Math.min(1, dot(u, v) / denom))) * 180 / Math.PI : NaN;
    return `${unit(a)} – ${unit(b)} – ${unit(c)}：${Number.isFinite(angle) ? `${angle.toFixed(2)}°` : "—"}`;
  }
  const [a, b, c, d] = picked;
  const b1 = vec(atomPoint(a), atomPoint(b));
  const b2 = vec(atomPoint(b), atomPoint(c));
  const b3 = vec(atomPoint(c), atomPoint(d));
  const n1 = cross(b1, b2), n2 = cross(b2, b3);
  const b2Norm = norm(b2);
  if (norm(n1) < 1e-12 || norm(n2) < 1e-12 || b2Norm < 1e-12) {
    return `${unit(a)} – ${unit(b)} – ${unit(c)} – ${unit(d)}：共线（二面角无定义）`;
  }
  const m1 = cross(n1, b2.map(v => v / b2Norm));
  const dihedral = Math.atan2(dot(m1, n2), dot(n1, n2)) * 180 / Math.PI;
  return `${unit(a)} – ${unit(b)} – ${unit(c)} – ${unit(d)}：${dihedral.toFixed(2)}°`;
}

function editAt({index, point, target, moved, dragged}) {
  if (active || importing) return;
  const mode = editMode.value, number = Number(element.value);
  if (mode === "move" ? index === undefined || !dragged : mode !== "add" && (index === undefined || dragged)) return;
  if (mode === "measure") {
    if (selection.length >= 4 || selection.includes(index)) clearSelection();
    selection.push(index);
    byId("measurement").textContent = formatMeasurement(selection);
    draw(); return;
  }
  const numbers = [...(model?.numbers ?? [])], coordinates = [...(model?.coordinates ?? [])];
  if (mode === "add") {
    numbers.push(number);
    coordinates.push(...(index === undefined ? point : bondPosition(model, index, number, dragged ? target : undefined)));
  } else if (mode === "move") coordinates.splice(index * 3, 3, ...moved);
  else if (mode === "replace") numbers[index] = number;
  else if (mode === "delete") { numbers.splice(index, 1); coordinates.splice(index * 3, 3); }
  rememberGeometry(true); view.holdFit();
  xyz.value = numbers.length ? formatXYZ(numbers, coordinates, "Edited · Å") : "";
  commitGeometrySnapshot();
  updateGeometry(); repairSpin(); persistSession();
}

function importSmiles(text) {
  if (active || importing || !text.trim()) return;
  const current = smilesWorker ??= new Worker(new URL("./smiles-worker.mjs", import.meta.url), {type: "module"});
  importing = true; buttons(); message("正在本机生成三维构象…");
  current.onmessage = ({data}) => {
    if (current !== smilesWorker) return;
    importing = false;
    if (data.error) { buttons(); message(data.error, true); return; }
    rememberGeometry();
    const {numbers, coordinates, charge: formalCharge, relaxed} = data.result;
    xyz.value = formatXYZ(numbers, coordinates, "OpenChemLib 3D · Å");
    charge.value = formalCharge; multiplicity.value = "1";
    commitGeometrySnapshot();
    updateGeometry(); repairSpin(); view.reset(); persistSession();
    message(relaxed ? "已生成 3D · 显式氢 · MMFF94 预优化" : "已生成 3D · 未完成 MMFF94 预优化，可运行结构优化。");
  };
  current.onerror = () => {
    if (current !== smilesWorker) return;
    current.terminate(); smilesWorker = undefined; importing = false; buttons();
    message("SMILES 构象 Worker 加载失败。", true);
  };
  current.postMessage(text);
}

function initialize(reuseCompiled = false) {
  const canReuse = Boolean(reuseCompiled && cachedWasm?.compiledModule && cachedWasm?.glueUrl);
  ready = false; buttons();
  engine.textContent = "WASM 初始化中"; engine.dataset.state = "loading";
  wasmProgress.hidden = true;
  retryWasm.hidden = true; retryWasm.onclick = () => initialize(false);
  message(canReuse ? "正在快速重启计算 Worker（复用已编译 WASM）…" : "正在启动计算 Worker…");
  let current;
  try {
    const workerUrl = new URL(canReuse ? "./worker.mjs?reuse=1" : "./worker.mjs", import.meta.url);
    current = new Worker(workerUrl, {type: "module"});
  } catch (error) {
    showStartupFailure(error.message); return;
  }
  worker = current;
  let timer, stage = "计算 Worker 启动";
  const failed = reason => {
    if (current !== worker) return;
    clearTimeout(timer);
    current.terminate(); worker = undefined;
    if (canReuse) cachedWasm = undefined;
    if (active) recordLog(active.job, active.started, "Failed", undefined, reason);
    active = undefined;
    if (pendingOrbital) {
      pendingOrbital = undefined; byId("orbital-tables").removeAttribute("aria-busy");
      byId("orbital-status").dataset.error = true;
      byId("orbital-status").textContent = "轨道采样失败：WASM Worker 已停止。";
    }
    showStartupFailure(reason);
  };
  // A slow transfer can continue as long as it is making progress.
  const watch = seconds => {
    clearTimeout(timer);
    timer = setTimeout(() => failed(`${stage}超时。检查网络或浏览器设置后重试。`), seconds * 1000);
  };
  watch(30);
  current.onmessage = ({data}) => {
    if (current !== worker) return;
    if (!ready && data.type === "startup") {
      stage = {runtime: "计算脚本加载", download: "WASM 下载", compile: "WASM 编译",
        instantiate: "WASM 初始化"}[data.stage];
      watch(data.stage === "compile" || data.stage === "instantiate" ? 60 : 30);
      const downloading = data.stage === "download";
      wasmProgress.hidden = !downloading;
      let detail = "";
      if (downloading) {
        const received = (data.bytes / 1048576).toFixed(1);
        if (data.total) {
          // The network stage is not finished until the Worker consumes the stream.
          const percent = Math.min(99, Math.floor(100 * data.bytes / data.total));
          wasmProgress.value = percent;
          detail = ` · ${received} / ${(data.total / 1048576).toFixed(1)} MiB (${percent}%)`;
        } else {
          wasmProgress.removeAttribute("value");
          if (data.bytes) detail = ` · 已收到 ${received} MiB`;
        }
      }
      engine.textContent = stage;
      message(`正在进行：${stage}${detail}…`);
      return;
    }
    if (!ready && data.type === "startup-error") { failed(`${stage}失败：${data.message}`); return; }
    if (data.type === "ready") {
      clearTimeout(timer);
      wasmThreads = Number.isInteger(data.threads) && data.threads > 0 ? data.threads : 1;
      engineTag.textContent = wasmThreads > 1
        ? `CPU / WASM32 SIMD · ${wasmThreads} 线程 / FP64`
        : "CPU / WASM32 SIMD / FP64";
      if (data.compiledModule && data.glueUrl) {
        cachedWasm = {compiledModule: data.compiledModule, glueUrl: data.glueUrl};
      }
      try { loadCatalog(data.catalog); }
      catch (error) { failed(`计算方法列表加载失败：${error.message}`); return; }
      ready = true; engine.textContent = wasmThreads > 1 ? `WASM 已就绪 (${wasmThreads}T)` : "WASM 已就绪";
      engine.dataset.state = "ready";
      message(canReuse ? "已取消，计算引擎已就绪" : "可计算 · 不发送分子数据");
      buttons(); return;
    }
    if (data.type === "orbital" || data.type === "orbital-error") {
      if (data.id !== pendingOrbital?.id) return;
      const {button, label, spin, index} = pendingOrbital;
      pendingOrbital = undefined;
      byId("orbital-tables").removeAttribute("aria-busy");
      const hint = byId("orbital-status");
      if (data.type === "orbital-error") {
        hint.textContent = data.message; hint.dataset.error = true; return;
      }
      byId("orbital-tables").querySelector('[aria-pressed="true"]')?.setAttribute("aria-pressed", "false");
      button.setAttribute("aria-pressed", "true");
      hint.textContent = `正在显示 ${label} · ${data.volume.sizes.join(" × ")} 网格`;
      selectCube({...data.volume, orbital: {label, spin, index}});
      return;
    }
    if (!active || data.id !== active.id) return;
    if (data.type === "job-progress") { calculationProgress(data); return; }
    if (data.type !== "result" && data.type !== "error") return;
    const {job, started} = active;
    active = undefined; previousResult = undefined; buttons();
    if (data.type === "error") {
      recordLog(job, started, "Failed", undefined, data.message);
      const memoryError = /^(?:std::bad_alloc|WASM memory limit reached\.|CPU integral tensor extent overflows size_t|packed (?:spherical ERI capacity exceeded|ERI (?:byte|triangular) count overflow))$/.test(data.message);
      message(memoryError ? "当前分子和基组超出网页版 WASM 的计算内存或积分索引限制。可先试较小的基组；若要保持原方法和基组，请用桌面版。" : data.message, true);
      return;
    }
    resultJobId = data.id;
    result = {...data.result, method: job.method, basis: job.method === "gfn2-xtb" ? null : job.basis, grid: job.grid,
      numbers: job.numbers, charge: job.charge, multiplicity: job.multiplicity};
    if (result.optimized) {
      rememberGeometry(); clearSelection();
      xyz.value = formatXYZ(result.numbers, result.coordinates, "Optimized · Å");
      commitGeometrySnapshot();
      model = parseXYZ(xyz.value); selectCube(null); buttons(); persistSession();
    }
    recordLog(job, started, "Converged", result);
    showResult(); message(`已收敛 · WASM ${result.wasmSeconds.toFixed(2)} 秒 · 总计 ${((performance.now() - started) / 1000).toFixed(2)} 秒`);
  };
  current.onerror = event => {
    event.preventDefault();
    failed(event.message || (ready ? "计算 Worker 意外停止。" : `${stage}失败。检查网络或浏览器设置后重试。`));
  };
  if (canReuse) {
    current.postMessage({type: "init", compiledModule: cachedWasm.compiledModule, glueUrl: cachedWasm.glueUrl});
  }
}

function showStartupFailure(reason) {
  ready = false; buttons();
  wasmProgress.hidden = true;
  engine.textContent = "WASM 不可用"; engine.dataset.state = "error";
  message(reason, true);
  retryWasm.hidden = false;
}

function submit(geometry) {
  if (!model || !ready || active || importing) return;
  if (!charge.checkValidity() || !multiplicity.checkValidity() || !charge.value || !multiplicity.value) {
    message("请输入有效的整数电荷和自旋多重度。", true); return;
  }
  const group = catalog.get(method.value);
  const selected = chooseMethod(group, Number(multiplicity.value));
  if (!selected?.cpu || (geometry && !selected.forces)) return;
  if (group.dft && !grid.checkValidity()) { message("DFT 网格级别必须是 0–9 的整数。", true); return; }
  const job = {...model, method: selected.name, basis: basis.value, charge: Number(charge.value),
    multiplicity: Number(multiplicity.value), withForces: selected.forces && checkbox.checked, optimize: geometry,
    wasmThreads,
    ...(group.dft ? {grid: Number(grid.value)} : {})};
  if (vibrationToggle.checked && !vibrationToggle.disabled) {
    const kelvin = temperature.valueAsNumber;
    if (!Number.isFinite(kelvin) || kelvin <= 0) { message("请输入大于 0 K 的温度。", true); return; }
    job.vibrationTemperature = kelvin;
  }
  if (selected.auxiliary) {
    job.auxiliaryBasis = auxiliaryBasis.value;
    job.scfDensityFitting = false;
  } else if (supportsScfDf(group, selected) && useScfDf.checked) {
    job.auxiliaryBasis = auxiliaryBasis.value;
    job.scfDensityFitting = true;
  }
  const solverOptions = {};
  if (maxScfIter.value.trim()) {
    const val = Number(maxScfIter.value);
    if (!Number.isInteger(val) || val < 1 || val > 2000) { message("最大 SCF 迭代必须是 1–2000 的整数。", true); return; }
    solverOptions.maxScfIterations = val;
  }
  if (maxOptSteps.value.trim()) {
    const val = Number(maxOptSteps.value);
    if (!Number.isInteger(val) || val < 1 || val > 500) { message("优化最大步数必须是 1–500 的整数。", true); return; }
    solverOptions.maxOptSteps = val;
  }
  if (energyTol.value.trim()) {
    const val = Number(energyTol.value);
    if (!Number.isFinite(val) || val <= 0 || val >= 1) { message("能量收敛阈值必须是 (0, 1) 之间的正数。", true); return; }
    solverOptions.energyTolerance = val;
  }
  if (densityTol.value.trim()) {
    const val = Number(densityTol.value);
    if (!Number.isFinite(val) || val <= 0 || val >= 1) { message("密度收敛阈值必须是 (0, 1) 之间的正数。", true); return; }
    solverOptions.densityTolerance = val;
  }
  if (Object.keys(solverOptions).length) job.solverOptions = solverOptions;
  if (usesExternalBasis()) {
    const data = pickedBasis();
    if (!data) return;
    try {
      const packed = packBasis(data, model.numbers, basisRepresentation.value);
      job.basis = extraBases.get(basis.value) ?? data.name;
      job.basisData = packed.data;
      job.basisRepresentation = packed.representation;
      job.basisVersion = data.version;
    } catch (error) { message(error.message, true); return; }
  }
  const electrons = electronCount(job.numbers, job.charge);
  if (electrons < 1 || job.multiplicity > electrons + 1 || (electrons + job.multiplicity) % 2 === 0) {
    message("电子数和自旋多重度不匹配。", true); return;
  }
  previousResult = result;
  result = null; showResult();
  active = {job, id: ++nextId, started: performance.now()};
  buttons();
  message(`${geometry ? "正在本机优化结构" : "正在本机计算"} · ${job.method.toUpperCase()}…`);
  worker.postMessage({job, id: active.id});
}

async function open(input) {
  if (!input || active || importing) return;
  try {
    const text = await input.text();
    if (active || importing) return;
    if (/\.smi(les)?$/i.test(input.name)) {
      smiles.value = text.trim().split(/\s+/, 1)[0]; importSmiles(smiles.value); return;
    }
    if (/\.cub(e)?$/i.test(input.name)) {
      const volume = parseCube(text);
      rememberGeometry();
      xyz.value = formatXYZ(volume.numbers, volume.coordinates, "From Cube · Å");
      commitGeometrySnapshot();
      updateGeometry(); selectCube(volume);
    } else {
      parseXYZ(text); rememberGeometry(); xyz.value = text;
      commitGeometrySnapshot();
      updateGeometry();
    }
    repairSpin(); persistSession();
    message(`已打开 ${input.name}`);
  } catch (error) { message(error.message, true); }
}

document.querySelectorAll("[data-preset]").forEach(button => button.addEventListener("click", () => {
  rememberGeometry();
  const radical = button.dataset.preset === "oh";
  xyz.value = presets[button.dataset.preset]; charge.value = "0";
  multiplicity.value = radical ? "2" : "1";
  commitGeometrySnapshot();
  updateGeometry(); persistSession();
}));
xyz.addEventListener("input", () => {
  if (lastCommittedSnapshot && lastCommittedSnapshot.xyz !== xyz.value && !xyzUndoTimer) {
    undo.push(lastCommittedSnapshot);
    redo.length = 0;
    if (undo.length > 30) undo.shift();
  }
  clearTimeout(xyzUndoTimer);
  xyzUndoTimer = setTimeout(() => {
    xyzUndoTimer = undefined;
    lastCommittedSnapshot = snapshotState();
  }, 800);
  updateGeometry(); repairSpin(); persistSession();
});
for (const control of [method, basis, basisRepresentation, charge, multiplicity, grid]) control.addEventListener("change", () => {
  if (control === method && method.value) preferredMethod = method.value;
  if (control === basis) { defaultBasis = basis.value; basisError = undefined; basisRepresentation.value = ""; }
  if (control === charge || control === basis) repairSpin();
  result = null; showResult(); syncMethod(); persistSession();
});
for (const control of [charge, multiplicity, grid]) control.addEventListener("input", () => {
  if (control === charge) repairSpin();
  syncMethod();
});
methodFilter.addEventListener("input", syncMethod);
useScfDf.addEventListener("change", syncMethod);
retryBasis.addEventListener("click", () => {
  basisError = undefined;
  showBasisStatus();
  buttons();
});
langToggle.addEventListener("click", () => {
  applyLanguage(currentLang === "zh" ? "en" : "zh");
  writeStorage(langKey, currentLang);
});
basisFile.addEventListener("change", async () => {
  const input = basisFile.files[0];
  basisFile.value = "";
  if (!input || active || importing) return;
  try {
    if (input.size > 64 * 1024 * 1024) throw new Error("基组文件超过 64 MiB 的导入限制。");
    const text = await input.text();
    if (active || importing || basisFile.disabled) return;
    customBasis = parseBasis(text, input.name);
    const existing = basis.querySelector('option[value="local-bse"]');
    if (existing) existing.textContent = `${customBasis.name}（本地）`;
    defaultBasis = "local-bse";
    basisRepresentation.value = "";
    syncMethod(); basis.value = defaultBasis;
    result = null; showResult(); syncMethod(); repairSpin();
    message(`已导入 ${customBasis.name} · 数据仅在本机使用。`);
  } catch (error) { message(error.message, true); }
});
byId("smiles-form").addEventListener("submit", event => { event.preventDefault(); importSmiles(smiles.value); });
byId("stop-smiles").addEventListener("click", () => {
  smilesWorker?.terminate(); smilesWorker = undefined; importing = false; buttons(); message("已停止构象生成。");
});
element.replaceChildren(...elements.slice(1).map((symbol, index) => new Option(symbol, index + 1)));
element.value = "6";
function editorMode() {
  const instructions = {move: "拖原子移动 · 拖空白旋转 · 滚轮/双指缩放", rotate: "拖动旋转 · 滚轮/双指缩放 · 可拖入文件", add: "点空白放置；从已有原子拖出可预览新键",
    replace: "点击原子替换元素", delete: "点击原子删除", measure: "依次点选 2/3/4 个原子测距、键角或二面角"};
  viewport.dataset.mode = editMode.value;
  byId("view-help").textContent = instructions[editMode.value];
  view.setMode(editMode.value); clearSelection(); draw(); buttons();
}
editMode.addEventListener("change", editorMode);
vibrationToggle.addEventListener("change", buttons);
vibrationPlayer.addEventListener("click", playVibration);
byId("undo").addEventListener("click", () => {
  const previous = undo.pop();
  if (!previous) return;
  redo.push(snapshotState(previous.keepView));
  xyz.value = previous.xyz; charge.value = previous.charge; multiplicity.value = previous.spin;
  commitGeometrySnapshot();
  if (previous.keepView) view.holdFit();
  updateGeometry(); persistSession();
});
byId("redo").addEventListener("click", () => {
  const next = redo.pop();
  if (!next) return;
  undo.push(snapshotState(next.keepView));
  xyz.value = next.xyz; charge.value = next.charge; multiplicity.value = next.spin;
  commitGeometrySnapshot();
  if (next.keepView) view.holdFit();
  updateGeometry(); persistSession();
});
run.addEventListener("click", () => submit(false));
optimize.addEventListener("click", () => submit(true));
cancel.addEventListener("click", () => {
  if (!active) return;
  recordLog(active.job, active.started, "Cancelled");
  worker.terminate(); active = undefined;
  if (previousResult) {
    result = previousResult;
    previousResult = undefined;
    showResult();
  }
  message("已取消，正在重启 Worker…");
  initialize(true);
});
byId("reset-view").addEventListener("click", view.reset);
renderModeButton.addEventListener("click", () => {
  view.setRenderer(view.renderer() === "webgl2" ? "2d" : "webgl2");
  syncRenderModeButton();
  if (cube) refreshSurface();
  else draw();
});
byId("sample-cube").addEventListener("click", () => {
  rememberGeometry();
  const volume = {...exampleOrbital(), example: true};
  xyz.value = formatXYZ(volume.numbers, volume.coordinates, "Analytic H 2p_z example · Å");
  charge.value = "0"; multiplicity.value = "2";
  commitGeometrySnapshot();
  updateGeometry(); slider.value = "58"; selectCube(volume);
  message("解析氢原子 2p_z 轨道示例，不是 SCF 计算输出。");
});
slider.addEventListener("input", () => {
  clearTimeout(surfaceTimer); surfaceTimer = setTimeout(refreshSurface, 80);
});
byId("clear-cube").addEventListener("click", () => selectCube(null));
byId("download-cube").addEventListener("click", () => {
  if (!cube?.orbital || !result) return;
  const {label, spin, index} = cube.orbital;
  const suffix = result.orbitals.channels.length === 1 ? "" : ["-alpha", "-beta"][spin];
  download(writeOrbitalCube(cube, `${result.method.toUpperCase()} ${result.basis} ${label}`),
    `generativeqc-mo-${index + 1}${suffix}.cube`, "text/plain");
});
file.addEventListener("change", () => { open(file.files[0]); file.value = ""; });
viewport.addEventListener("dragover", event => { event.preventDefault(); viewport.dataset.drop = "true"; });
viewport.addEventListener("dragleave", () => { viewport.dataset.drop = "false"; });
viewport.addEventListener("drop", event => { event.preventDefault(); viewport.dataset.drop = "false"; open(event.dataTransfer.files[0]); });
function download(data, name, type) {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([data], {type}));
  link.download = name;
  link.click(); setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}
function resultJsonPayload() {
  return JSON.stringify({...result, units: {coordinates: "angstrom", energy: "hartree", forces: "hartree/bohr"}}, null, 2);
}
byId("save-xyz").addEventListener("click", () => download(formatXYZ(model.numbers, model.coordinates), "geometry.xyz", "text/plain"));
byId("download-log").addEventListener("click", () => download(logText, "generativeqc.log", "text/plain;charset=utf-8"));
byId("download-json").addEventListener("click", () => {
  if (!result) return;
  download(resultJsonPayload(), "generativeqc-result.json", "application/json");
});
byId("download").addEventListener("click", () => {
  const data = result.optimized ? formatXYZ(result.numbers, result.coordinates, `${result.method} · ${result.energy} E_h · Å`)
    : resultJsonPayload();
  download(data, result.optimized ? "optimized.xyz" : "generativeqc-result.json", result.optimized ? "text/plain" : "application/json");
});

const savedLang = readStorage(langKey);
if (savedLang) applyLanguage(savedLang);
const savedSession = readStorage(sessionKey);
let restored = false;
if (savedSession) {
  try {
    const data = JSON.parse(savedSession);
    if (typeof data?.xyz === "string" && data.xyz.trim()) {
      xyz.value = data.xyz;
      if (data.charge !== undefined) charge.value = String(data.charge);
      if (data.multiplicity !== undefined) multiplicity.value = String(data.multiplicity);
      if (typeof data.method === "string" && data.method) preferredMethod = data.method;
      if (typeof data.basis === "string" && data.basis) defaultBasis = data.basis;
      if (data.grid !== undefined) grid.value = String(data.grid);
      restored = true;
    }
  } catch { /* Ignore corrupted local storage. */ }
}
if (!restored) xyz.value = presets.water;
commitGeometrySnapshot();
syncRenderModeButton();
updateGeometry(); editorMode(); initialize();
