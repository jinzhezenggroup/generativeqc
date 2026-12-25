import {parseXYZ, formatXYZ, elements, moleculeView, bondPosition} from "./molecule.mjs";
import {annotationKey, computeAnnotation} from "./pub-view.mjs";
import {createTrajectoryPlayer, formatMultiFrameXYZ, parseMultiFrameXYZ} from "./trajectory.mjs";
import {
  FRAGMENTS,
  assembleComplex,
  attachFragment,
  buildCoordinationTemplate,
  getComplexPreset,
  inferAdjacency,
  measureSelection,
  replaceElement,
  setBondAngle,
  setBondLength,
  setDihedralAngle,
  suggestComplexOffset,
} from "./builder.mjs";
import {convert2dGraphTo3d, createSketcher2D} from "./sketcher2d.mjs";
import {
  addHydrogens,
  detectPointGroup,
  removeHydrogens,
  rotationalSymmetryNumber,
  symmetrizeGeometry,
} from "./symmetry.mjs";
import {
  buildScanCoordinateValues,
  buildScanGeometry,
  deduplicateConformers,
  detectRotatableBonds,
  exportConformersXyz,
  exportScanCsv,
  exportScanXyz,
  generateInitialConformers,
  parseAtomIndices,
  renderPesScanSvg,
  summarizeScan,
} from "./scan-conformers.mjs";
import {
  exportReactionPathXyz,
  interpolateIdpp,
  loadReactionPreset,
  renderReactionProfileSvg,
  runCiNeb,
  runIrc,
  validateReactionEndpoints,
} from "./reaction-path.mjs";
import {
  availableNmrNuclei,
  computeEcdCurve,
  computeNmrCurve,
  computeUvVisCurve,
  formatTransitionSummary,
  renderEcdSvg,
  renderNmrSvg,
  renderRamanSvg,
  renderUvVisSvg,
} from "./spectra-excited.mjs";
import {geometryToOpenChemLibMolecule} from "./smiles.mjs";
import {exampleOrbital, parseCube, surfacePoints, writeOrbitalCube} from "./cube.mjs";
import {extractIsosurface} from "./marching-cubes.mjs";
import {
  groupMethods,
  chooseMethod,
  organizeMethods,
  supportsScfDf,
  shouldDefaultScfDf,
  recommendedAuxiliaryBasis,
  isBuiltinBasisMethod,
  isMlipMethod,
  formatReferenceName,
  buildReactionMethodChoices,
} from "./methods.mjs";
import {
  MLIP_PREOPT_PRIORITY,
  assessMlipDomain,
  buildMlipCatalogEntries,
  findCachedMlipModelId,
  getMlipPreset,
} from "./mlip-loader.mjs";
import {
  ACCURACY_PRESET_ORDER,
  estimateCalculationCost,
  isMinimalBasis,
  recommendedVibrationGrid,
  resolveAccuracyPreset,
} from "./presets.mjs";
import {
  deduplicateVertices,
  defaultEspRange,
  mapEspToVertexColors,
} from "./properties.mjs";
import {
  buildPlaneSpec,
  exportCanvasPng,
  extractNciSurface,
  nciGridSpec,
  renderNciScatterCanvas,
  renderPlaneCanvas,
} from "./realspace.mjs";
import {
  autoDetectFragments,
  extractDualDescriptorSurface,
  extractIgmhSurface,
  igmhGridSpec,
  parseFragmentRange,
  renderIgmhScatterCanvas,
} from "./multiwfn-kit.mjs";
import {makeJobLog} from "./job-log.mjs";
import {PRIMARY_BIBTEX, PRIMARY_CITATION_TEXT, buildCitationMetadata} from "./citation.mjs";
import {
  extraBases,
  extendedBuiltinBases,
  buildBasisChoices,
  inferBasisRepresentation,
  isAuxiliaryBasis,
  isExternalBasisChoice,
  packBasis,
  parseBasis,
  validateBasisElementCoverage,
} from "./basis.mjs";
import {orbitalRows} from "./orbitals.mjs";
import {
  checkServerHealth,
  executeRemoteJob,
  fetchServerCatalog,
  normalizeServerUrl,
  parseBackendHash,
  probeLocalEngine,
} from "./remote-engine.mjs";
import {
  ENERGY_UNITS,
  decodeShareHash,
  encodeShareHash,
  formatEnergy,
  homoLumoGapEv,
  renderConvergenceSvg,
  renderSpectrumSvg,
} from "./charts.mjs";
import {computeHillFormula, createHistoryStore} from "./history-store.mjs";
import {decideSwUpdateAction, readReloadGuard, writeReloadGuard} from "./pwa-update.mjs";
import {WASM_CACHE_NAME, pruneStaleWasmCache} from "./wasm-package.mjs";
import {
  KJ_PER_EH,
  KCAL_PER_KJ,
  computeTemperatureSweep,
  computeThermochemistry,
  formatThermoSweepCsv,
  parseTemperatureList,
  scaleVibrationalModes,
} from "./thermo.mjs";
import {
  KCAL_PER_EH,
  analyzeEspSurface,
  computeDosCurves,
  computeMoComposition,
  renderDosSvg,
} from "./wavefunction-analysis.mjs";
import {
  formatGjfInput,
  formatMolden,
  formatOrcaInput,
  parseFchk,
  parseGjfInput,
  parseMolden,
  parseOrcaInput,
} from "./interop-formats.mjs";
import {WEBGPU_XC_CTRL_BYTES, createWebGpuXcResponder} from "./webgpu-xc-worker.mjs";
import {
  SOLVENTS,
  CUSTOM_SOLVENT_ID,
  resolveSolventConfig,
  formatSolventLabel,
  formatSolvationModel,
} from "./solvation.mjs";
import {
  DEMO_REACTION_PROFILES,
  componentFromHistoryRecord,
  evaluateReactionProfile,
  renderReactionDiagramSvg,
  svgToHiDpiPngBlob,
} from "./reaction-diagram.mjs";
import {
  decodeCompressedShareHash,
  encodeCompressedShareHash,
  exportGqcArchive,
  generateSupportingInfo,
  importGqcArchive,
} from "./si-export.mjs";
import {
  diagnoseInput,
  diagnosePostCalculation,
  nudgeAlongImaginaryMode,
} from "./qc-diagnostics.mjs";
import {translations, t} from "./i18n.mjs";
import {
  createWorkbenchTools,
  formatMarkdownReport,
  registerExternalAgentBridge,
  summarizeMoleculeStructure,
} from "./agent-tools.mjs";
import {initAgentUi} from "./agent-ui.mjs";
import {listQcSkillsIndex, loadQcSkillContent} from "./agent-skills.mjs";
import {
  STRUCTURE_TEMPLATE_IDS,
  generateStructure,
  lookupPubChem3d,
  resolveBuiltinStructureQuery,
} from "./structure-gen.mjs";
import {initCommandPalette} from "./command-palette.mjs";

const SHELL_CACHE_PREFIX = "generativeqc-shell-";
const DEFAULT_SHELL_CACHE_NAME = "generativeqc-shell-dev";
const byId = id => document.getElementById(id);
const xyz = byId("xyz"), method = byId("method"), basis = byId("basis"), charge = byId("charge");
const multiplicity = byId("multiplicity"), spinReference = byId("spin-reference"), checkbox = byId("with-forces"), status = byId("job-status");
const casscfRow = byId("casscf-row"), casscfElectrons = byId("casscf-electrons"), casscfOrbitals = byId("casscf-orbitals");
const activeSpinMode = () => spinReference?.value || "auto";
const activeCasscfSpace = () => ({
  activeElectrons: Math.max(0, Math.round(Number(casscfElectrons?.value) || 0)),
  activeOrbitals: Math.max(0, Math.round(Number(casscfOrbitals?.value) || 0)),
});
const solventRow = byId("solvent-row"), solventSelect = byId("solvent-select");
const solventEpsilonField = byId("solvent-epsilon-field"), solventEpsilon = byId("solvent-epsilon");
const solvationNote = byId("solvation-note");
const vibrationToggle = byId("with-vibrations"), temperature = byId("vibration-temperature");
const modePicker = byId("vibration-mode"), vibrationPlayer = byId("play-vibration");
const engine = byId("engine"), engineLabel = byId("engine-label");
const run = byId("run"), optimize = byId("optimize"), optimizeTs = byId("optimize-ts"), cancel = byId("cancel");
const retryWasm = byId("retry-wasm"), wasmProgress = byId("wasm-progress");
const activity = byId("calculation-activity"), elapsed = byId("calculation-elapsed");
const setupFooter = byId("setup-footer");
const globalProgressBar = byId("global-progress-bar");
const globalProgressFill = globalProgressBar?.querySelector(".global-progress-fill");
const viewportActivityPill = byId("viewport-activity-pill");
const viewportActivityText = byId("viewport-activity-text");
const viewportActivityElapsed = byId("viewport-activity-elapsed");
const viewportActivityStop = byId("viewport-activity-stop");
const file = byId("file"), viewport = byId("viewport"), slider = byId("isovalue"), grid = byId("grid");
const smiles = byId("smiles"), element = byId("element"), workspace = byId("workspace");
const editModeButtons = [...document.querySelectorAll("[data-edit-mode]")];
const elementQuickButtons = [...document.querySelectorAll("[data-element]")];
const fragmentQuickButtons = [...document.querySelectorAll("[data-fragment]")];
const subPalette = byId("sub-palette");
const expandViewButton = byId("expand-view"), cleanGeometryButton = byId("clean-geometry");
const pointGroupBadge = byId("point-group-badge");
const symmetrizeButton = byId("symmetrize-geometry");
const addHydrogensButton = byId("add-hydrogens");
const removeHydrogensButton = byId("remove-hydrogens");
const openScanDialogButton = byId("open-scan-dialog");
const openDiagramSiButton = byId("open-diagram-si");
const diagramDialog = byId("diagram-si-dialog");
const diagramDialogClose = byId("diagram-dialog-close");
const diagramTabButtons = [...document.querySelectorAll("[data-diagram-tab]")];
const diagramTabPanels = [...document.querySelectorAll("[data-diagram-panel]")];
const qcDiagnosticsPanel = byId("qc-diagnostics-panel");
const postDiagnosticsPanel = byId("post-diagnostics-panel");
const stabilityBar = byId("stability-bar");
const checkStabilityButton = byId("check-stability");
const stabilityStatus = byId("stability-status");
const shareBanner = byId("share-banner");
const shareBannerText = byId("share-banner-text");
const shareBannerDismiss = byId("share-banner-dismiss");
const scanDialog = byId("scan-conformer-dialog");
const scanDialogClose = byId("scan-dialog-close");
const scanTabButtons = [...document.querySelectorAll("[data-scan-tab]")];
const scanTabPanels = [...document.querySelectorAll("[data-scan-panel]")];
const scanAtomsInput = byId("scan-atoms");
const scanStartInput = byId("scan-start");
const scanEndInput = byId("scan-end");
const scanStepsInput = byId("scan-steps");
const scanModeSelect = byId("scan-mode");
const scanUnitSelect = byId("scan-unit");
const scanCoordHint = byId("scan-coord-hint");
const scanRunButton = byId("scan-run");
const scanStopButton = byId("scan-stop");
const scanSendPeakTsButton = byId("scan-send-peak-ts");
const scanExportXyzButton = byId("scan-export-xyz");
const scanExportCsvButton = byId("scan-export-csv");
const scanProgressBar = byId("scan-progress");
const scanStatusEl = byId("scan-status");
const scanChartBox = byId("scan-chart-box");
const scanSummaryEl = byId("scan-summary");
const confBondsInfo = byId("conf-bonds-info");
const confMethodSelect = byId("conf-method");
const confCountInput = byId("conf-count");
const confTempInput = byId("conf-temp");
const confRunButton = byId("conf-run");
const confStopButton = byId("conf-stop");
const confExportXyzButton = byId("conf-export-xyz");
const confProgressBar = byId("conf-progress");
const confStatusEl = byId("conf-status");
const confTableBox = byId("conf-table-box");
const tsResultBanner = byId("ts-result-banner");
const tsStatusBadge = byId("ts-status-badge");
const tsImagFreqEl = byId("ts-imag-freq");
const tsSummaryDetailEl = byId("ts-summary-detail");
const tsAnimateImagButton = byId("ts-animate-imag");
const tsRunIrcButton = byId("ts-run-irc");
const openReactionDialogButton = byId("open-reaction-dialog");
const reactionDialog = byId("reaction-path-dialog");
const reactionDialogClose = byId("rxn-dialog-close");
const rxnTabButtons = [...document.querySelectorAll("[data-rxn-tab]")];
const rxnTabPanels = [...document.querySelectorAll("[data-rxn-panel]")];
const rxnPresetButtons = [...document.querySelectorAll("[data-rxn-preset]")];
const nebReactantXyz = byId("neb-reactant-xyz");
const nebProductXyz = byId("neb-product-xyz");
const nebUseCurrentR = byId("neb-use-current-r");
const nebUseCurrentP = byId("neb-use-current-p");
const nebMethodSelect = byId("neb-method");
const nebImagesInput = byId("neb-images");
const nebMaxIterInput = byId("neb-max-iter");
const nebRunButton = byId("neb-run");
const nebStopButton = byId("neb-stop");
const nebRefineTsButton = byId("neb-refine-ts");
const nebExportXyzButton = byId("neb-export-xyz");
const nebProgressBar = byId("neb-progress");
const nebStatusEl = byId("neb-status");
const nebChartBox = byId("neb-chart-box");
const nebSummaryEl = byId("neb-summary");
const ircSourceInfo = byId("irc-source-info");
const ircMethodSelect = byId("irc-method");
const ircStepsInput = byId("irc-steps");
const ircStepSizeInput = byId("irc-step-size");
const ircRunButton = byId("irc-run");
const ircStopButton = byId("irc-stop");
const ircPlayButton = byId("irc-play");
const ircExportXyzButton = byId("irc-export-xyz");
const ircProgressBar = byId("irc-progress");
const ircStatusEl = byId("irc-status");
const ircChartBox = byId("irc-chart-box");
const ircSummaryEl = byId("irc-summary");
let activeEditMode = "move", activeFragment = "methyl";
const geomEditor = byId("geom-editor"), geomLabel = byId("geom-label");
const geomSlider = byId("geom-slider"), geomValue = byId("geom-value"), geomUnit = byId("geom-unit");
const sketcherDialog = byId("sketcher-dialog"), sketcherHost = byId("sketcher-host");
const sketcherSmiles = byId("sketcher-smiles");
const openBuilderStudioButton = byId("open-builder-studio");
const builderStudioDialog = byId("builder-studio-dialog"), builderStudioClose = byId("builder-studio-close");
const studioTabButtons = [...document.querySelectorAll("[data-builder-tab]")];
const studioTabPanels = [...document.querySelectorAll("[data-builder-panel]")];
const sketch2dCanvas = byId("sketch2d-canvas"), sketch2dInfo = byId("sketch2d-info");
const sketch2dUndoBtn = byId("sketch2d-undo"), sketch2dRedoBtn = byId("sketch2d-redo"), sketch2dClearBtn = byId("sketch2d-clear");
const sketch2dSend3dBtn = byId("sketch2d-send-3d"), sketch2dSendXtbBtn = byId("sketch2d-send-xtb");
const studioGeomAtoms = byId("studio-geom-atoms"), studioGeomReadout = byId("studio-geom-readout");
const studioGeomSlider = byId("studio-geom-slider"), studioGeomValue = byId("studio-geom-value"), studioGeomUnit = byId("studio-geom-unit");
const studioTargetAtom = byId("studio-target-atom"), studioTargetAtomDesc = byId("studio-target-atom-desc");
const complexGuestPreset = byId("complex-guest-preset"), complexGuestCharge = byId("complex-guest-charge");
const complexCustomXyz = byId("complex-custom-xyz"), complexAutoPlaceBtn = byId("complex-auto-place");
const complexSummaryEl = byId("complex-summary"), complexMergeBtn = byId("complex-merge");
const complexSliderIds = ["dx", "dy", "dz", "rx", "ry", "rz"];
const engineDialog = byId("engine-dialog"), engineDialogClose = byId("engine-dialog-close");
const openEngineFromSolver = byId("open-engine-from-solver");
const engineCardWasm = byId("engine-card-wasm"), engineCardRemote = byId("engine-card-remote");
const selectBackendWasm = byId("select-backend-wasm"), selectBackendRemote = byId("select-backend-remote");
const wasmRuntimeSummary = byId("wasm-runtime-summary");
const webgpuAccelToggle = byId("webgpu-accel-toggle");
const webgpuStatusEl = byId("webgpu-status"), webgpuDetailEl = byId("webgpu-detail");
const offlineCacheStatus = byId("offline-cache-status"), offlineCacheDetail = byId("offline-cache-detail");
const downloadOfflinePackButton = byId("download-offline-pack"), installPwaButton = byId("install-pwa");
const checkUpdatesButton = byId("check-updates");
const clearOfflineCacheButton = byId("clear-offline-cache"), offlineActionFeedback = byId("offline-action-feedback");
const updateBanner = byId("update-banner"), applyUpdateButton = byId("apply-update");
const copyServerCmdButton = byId("copy-server-cmd"), serverLaunchCmd = byId("server-launch-cmd");
const toggleHistoryButton = byId("toggle-history"), historyCountBadge = byId("history-count-badge");
const historySidebar = byId("history-sidebar"), historyBackdrop = byId("history-backdrop");
const historyCloseButton = byId("history-close"), historyNewButton = byId("history-new");
const historySearchInput = byId("history-search"), historyListEl = byId("history-list");
const historyEmptyEl = byId("history-empty"), historyExportButton = byId("history-export");
const historyClearAllButton = byId("history-clear-all");
const basisFile = byId("basis-file"), basisRepresentation = byId("basis-representation");
const auxiliaryBasis = byId("auxiliary-basis"), useScfDf = byId("use-scf-df");
const methodFilter = byId("method-filter"), methodFilterCount = byId("method-filter-count"), retryBasis = byId("retry-basis");
const mlipControls = byId("mlip-controls"), mlipMirror = byId("mlip-mirror"), mlipCustomUrl = byId("mlip-custom-url");
const mlipLoadButton = byId("mlip-load"), mlipFiles = byId("mlip-files"), mlipClearCacheButton = byId("mlip-clear-cache");
const mlipProgress = byId("mlip-progress"), mlipStatus = byId("mlip-status");
const maxScfIter = byId("max-scf-iter"), maxOptSteps = byId("max-opt-steps");
const energyTol = byId("energy-tol"), densityTol = byId("density-tol"), optForceTol = byId("opt-force-tol");
const useXtbPreOpt = byId("use-xtb-preopt");
const mlipPreOptOption = byId("mlip-preopt-option"), useMlipPreOpt = byId("use-mlip-preopt"), mlipPreOptLabel = byId("mlip-preopt-label");
const accuracyPresetButtons = [...document.querySelectorAll("[data-accuracy-preset]")];
const accuracyPresetSummary = byId("accuracy-preset-summary");
const accuracyPresetNote = byId("accuracy-preset-note");
const accuracyPresetWarning = byId("accuracy-preset-warning");
const computeBackend = byId("compute-backend"), remoteServerConfig = byId("remote-server-config");
const remoteUrl = byId("remote-url"), remoteToken = byId("remote-token");
const remoteConnect = byId("remote-connect"), detectLocalEngine = byId("detect-local-engine");
const remoteStatus = byId("remote-status");
const langToggle = byId("lang-toggle");
const themeToggle = byId("theme-toggle");
const inputTabButtons = [...document.querySelectorAll("[data-input-tab]")];
const inputTabPanels = [...document.querySelectorAll("[data-input-panel]")];
const presetConfigToggle = byId("preset-config-toggle");
const methodAdvancedDrawer = byId("method-advanced-drawer");
const resultTabButtons = [...document.querySelectorAll("[data-result-tab]")];
const resultTabPanels = [...document.querySelectorAll("[data-result-panel]")];
const propertyEmptyEl = byId("property-empty");
const vibrationEmptyEl = byId("vibration-empty");
const spectraEmptyEl = byId("spectra-empty");
const spectraWorkbenchEl = byId("spectra-workbench");
const detailsEmptyEl = byId("details-empty");
const tddftRootsSelect = byId("tddft-roots");
const tddftModelSelect = byId("tddft-model");
const tddftSpinSelect = byId("tddft-spin");
const runTddftButton = byId("run-tddft");
const tddftStatusEl = byId("tddft-status");
const tddftViewBar = byId("tddft-view-bar");
const tddftSpectrumKindSelect = byId("tddft-spectrum-kind");
const tddftXAxisSelect = byId("tddft-xaxis");
const tddftFwhmSlider = byId("tddft-fwhm");
const tddftFwhmLabel = byId("tddft-fwhm-label");
const exportTddftSvgButton = byId("export-tddft-svg");
const tddftChartEl = byId("tddft-chart");
const tddftTableEl = byId("tddft-table");
const runPolButton = byId("run-polarizability");
const polStatusEl = byId("polarizability-status");
const polBoxEl = byId("polarizability-box");
const runNmrButton = byId("run-nmr");
const nmrNucleusSelect = byId("nmr-nucleus");
const nmrModeSelect = byId("nmr-mode");
const exportNmrSvgButton = byId("export-nmr-svg");
const nmrStatusEl = byId("nmr-status");
const nmrChartEl = byId("nmr-chart");
const nmrTableEl = byId("nmr-table");
const ramanControlsEl = byId("raman-controls");
const runRamanButton = byId("run-raman");
const vibSpectrumModeSelect = byId("vib-spectrum-mode");
const ramanStatusEl = byId("raman-status");
const renderModeButton = byId("render-mode");
const toggleLabelsButton = byId("toggle-labels");
const viewStyleSelect = byId("view-style");
const viewBgSelect = byId("view-bg");
const pinAnnotationButton = byId("pin-annotation");
const clearAnnotationsButton = byId("clear-annotations");
const trajectoryBar = byId("trajectory-bar");
const trajPlayButton = byId("traj-play");
const trajPrevButton = byId("traj-prev");
const trajSlider = byId("traj-slider");
const trajNextButton = byId("traj-next");
const trajSpeedSelect = byId("traj-speed");
const trajReadout = byId("traj-readout");
const trajUseFrameButton = byId("traj-use-frame");
const trajExportButton = byId("traj-export");
const energyUnit = byId("energy-unit");
const engineTag = byId("engine-tag");
const showEspButton = byId("show-esp-surface");
const showDensityButton = byId("show-density-surface");
const showSpinButton = byId("show-spin-surface");
const showNciButton = byId("show-nci-surface");
const realspaceResults = byId("realspace-results");
const realspaceFieldSelect = byId("realspace-field");
const realspaceMoWrap = byId("realspace-mo-wrap");
const realspaceMoSelect = byId("realspace-mo");
const realspacePlaneSelect = byId("realspace-plane");
const realspaceAtomRow = byId("realspace-atom-row");
const realspaceAtomSelects = [byId("realspace-a0"), byId("realspace-a1"), byId("realspace-a2")];
const realspaceResSelect = byId("realspace-res");
const realspaceOffsetSlider = byId("realspace-offset");
const realspaceOffsetLabel = byId("realspace-offset-label");
const realspaceContoursToggle = byId("realspace-contours");
const runRealspacePlaneButton = byId("run-realspace-plane");
const exportRealspacePngButton = byId("export-realspace-png");
const realspacePlaneStatus = byId("realspace-plane-status");
const realspacePlaneCanvas = byId("realspace-plane-canvas");
const runRealspaceNciButton = byId("run-realspace-nci");
const nciIsoSlider = byId("nci-iso");
const nciIsoLabel = byId("nci-iso-label");
const nciRhoCutSlider = byId("nci-rho-cut");
const nciRhoLabel = byId("nci-rho-label");
const exportNciPngButton = byId("export-nci-png");
const realspaceNciStatus = byId("realspace-nci-status");
const realspaceNciCanvas = byId("realspace-nci-canvas");
const toggleDipoleButton = byId("toggle-dipole-arrow");
const toggleBondOrdersButton = byId("toggle-bond-orders");
const toggleQtaimPathsButton = byId("toggle-qtaim-paths");
const toggleChargeButton = byId("toggle-charge-color");
const chargeSchemeSelect = byId("charge-scheme");
const multiwfnResults = byId("multiwfn-results");
const runMwfnBoButton = byId("run-mwfn-bond-orders");
const mwfnBoMetricSelect = byId("mwfn-bo-metric");
const mwfnBo3dToggle = byId("mwfn-bo-3d-toggle");
const mwfnBoStatus = byId("mwfn-bo-status");
const mwfnBoTable = byId("mwfn-bo-table");
const runMwfnChargesButton = byId("run-mwfn-charges");
const mwfnChargesStatus = byId("mwfn-charges-status");
const mwfnChargesTable = byId("mwfn-charges-table");
const runMwfnQtaimButton = byId("run-mwfn-qtaim");
const mwfnQtaim3dToggle = byId("mwfn-qtaim-3d-toggle");
const mwfnQtaimStatus = byId("mwfn-qtaim-status");
const mwfnQtaimTable = byId("mwfn-qtaim-table");
const mwfnIgmhFragAInput = byId("mwfn-igmh-frag-a");
const mwfnIgmhAutoButton = byId("mwfn-igmh-auto");
const runMwfnIgmhButton = byId("run-mwfn-igmh");
const mwfnIgmhIsoSlider = byId("mwfn-igmh-iso");
const mwfnIgmhIsoLabel = byId("mwfn-igmh-iso-label");
const exportIgmhPngButton = byId("export-igmh-png");
const mwfnIgmhStatus = byId("mwfn-igmh-status");
const mwfnIgmhCanvas = byId("mwfn-igmh-canvas");
const mwfnIgmhAtoms = byId("mwfn-igmh-atoms");
const mwfnCdftModeSelect = byId("mwfn-cdft-mode");
const runMwfnCdftButton = byId("run-mwfn-cdft");
const showMwfnDualDescButton = byId("show-mwfn-dual-desc");
const mwfnCdftStatus = byId("mwfn-cdft-status");
const mwfnCdftGlobal = byId("mwfn-cdft-global");
const mwfnCdftTable = byId("mwfn-cdft-table");
const espLegend = byId("esp-legend");
const espRangeSlider = byId("esp-range");
const espMinLabel = byId("esp-min-label");
const espMaxLabel = byId("esp-max-label");
const espStatus = byId("esp-status");
const toggleModeArrowsButton = byId("toggle-mode-arrows");
const irDisplayControls = byId("ir-display-controls");
const irFwhmSlider = byId("ir-fwhm");
const irFwhmLabel = byId("ir-fwhm-label");
const irTransmittanceToggle = byId("ir-transmittance");
const exportGjfButton = byId("export-gjf");
const exportInpButton = byId("export-inp");
const exportMoldenButton = byId("export-molden");
const toggleEspExtremaButton = byId("toggle-esp-extrema");
const espAnalysisBox = byId("esp-analysis");
const moCompositionBox = byId("mo-composition");
const dosBox = byId("dos-box");
const dosChart = byId("dos-chart");
const dosShapeSelect = byId("dos-shape");
const dosFwhmSlider = byId("dos-fwhm");
const dosFwhmLabel = byId("dos-fwhm-label");
const thermoControlsBox = byId("thermo-controls");
const thermoModeSelect = byId("thermo-mode");
const thermoCutoffInput = byId("thermo-cutoff");
const thermoScaleInput = byId("thermo-scale");
const thermoStdStateSelect = byId("thermo-std-state");
const thermoSigmaModeSelect = byId("thermo-sigma-mode");
const thermoSigmaInput = byId("thermo-sigma");
const thermoTempsInput = byId("thermo-temps");
const thermoExportCsvButton = byId("thermo-export-csv");
const thermoSweepTable = byId("thermo-sweep-table");
const minimalBasisWarningEl = byId("minimal-basis-warning");
const costEstimateBadgeEl = byId("cost-estimate-badge");
const staleResultBannerEl = byId("stale-result-banner");
const vibrationIrNoteEl = byId("vibration-ir-note");
const calculationProgressEl = byId("calculation-progress");
const outputPanelEl = document.querySelector(".output");
const uiModeButtons = [...document.querySelectorAll("[data-ui-mode]")];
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
const themeKey = "gqc.theme";
const remoteUrlKey = "gqc.web.remoteUrl";
const webgpuAccelKey = "gqc.webgpuAccel";
const uiModeKey = "gqc.uiMode";
let activeUiMode = "simple";
let resultStale = false;
let userLockedLowVibGrid = false;
let vibAutoUpgradedGrid = false;
let methodDrawerExpanded = true;
let activeInputTab = "presets";
let activeResultTab = "overview";
let worker, ready = false, active, nextId = 0, model, atomCharges = null, result, previousResult, cube, surface, surfaceMesh;
let resultJobId, lastJobBasisData, pendingOrbital, pendingDensity, pendingEsp, cachedDensityVolume, espVertexData;
let pendingPlane, pendingNci, cachedPlaneResult, cachedNciResult, realspacePopulatedJobId;
let pendingOrbitalBasis, cachedOrbitalBasis = null, selectedMoForComp = null, espAnalysis = null, espStatusSpec = null;
let pendingTddft, pendingNto, pendingPol, pendingNmr, pendingRaman;
let tddftData = null, polData = null, nmrData = null;
let tddftStatusSpec = null, polStatusSpec = null, nmrStatusSpec = null, ramanStatusSpec = null;
let lastTddftSvg = "", lastNmrSvg = "";
let lastCompletedJobPayload = null;
let pendingBondOrders, pendingAdvCharges, pendingQtaim, pendingIgmh, pendingCdft, pendingDualDesc;
let cachedBondOrders, cachedAdvCharges, cachedQtaim, cachedIgmh, cachedCdft;
let showBondOrders3d = false, showQtaim3d = false;
let pendingStability, stabilityResult = null, lastJobError = null, lastSubmittedJob = null, shareBannerSpec = null, siFeedbackSpec = null;
const pendingStabilityWaiters = [];
function settleStabilityWaiters(err, value) {
  while (pendingStabilityWaiters.length) {
    const waiter = pendingStabilityWaiters.shift();
    if (err) waiter.reject(err);
    else waiter.resolve(value);
  }
}
const pendingAnalysisWaiters = new Map();
function waitForAnalysis(channel) {
  return new Promise((resolve, reject) => {
    const list = pendingAnalysisWaiters.get(channel) ?? [];
    list.push({resolve, reject});
    pendingAnalysisWaiters.set(channel, list);
  });
}
function settleAnalysisWaiters(channel, err, value) {
  const list = pendingAnalysisWaiters.get(channel);
  if (!list?.length) return;
  pendingAnalysisWaiters.delete(channel);
  for (const waiter of list) {
    if (err) waiter.reject(err);
    else waiter.resolve(value);
  }
}
function rejectAllAnalysisWaiters(message = "Analysis interrupted by a new calculation.") {
  for (const channel of [...pendingAnalysisWaiters.keys()]) {
    settleAnalysisWaiters(channel, new Error(message));
  }
}
let diagramProfile = structuredClone(DEMO_REACTION_PROFILES.sn2);
let activeDiagramTab = "diagram";
let showDipoleArrow = false, colorByCharge = false, showModeArrows = false, showEspExtrema = true;
let irFwhm = 40, irTransmittance = false, dosShape = "gaussian", dosFwhm = 0.5;
let lastThermoSweepRows = [];
const thermoConfig = {
  mode: "rrho",
  cutoffCm1: 100,
  scaleFactor: 1.0,
  standardState: "gas1atm",
  sigmaMode: "auto",
  sigmaManual: 1,
  tempsText: "298.15, 323.15, 373.15, 473.15",
};
let cachedWasm, wasmThreads = 1, disableThreads = false, wasmStartupTelemetry = null;
let wasmReady = false, wasmCatalogData = null;
let webgpuAccelEnabled = true;
const webgpuXcState = {
  probing: true,
  available: false,
  sabReady: false,
  reason: "",
  adapterLabel: "",
  host: "",
  profile: null,
};
let webgpuXcWorker = null;
let webgpuXcMainResponder = null;
let webgpuXcCtrlSab = null;
let webgpuXcDataSab = null;
let backendMode = "wasm", remoteReady = false, remoteDevice = "cpu", remoteAbort = null, remoteStatusSpec = null;
let scfDfUserOverride = null, auxBasisUserOverride = false;
let activeAccuracyPreset = "custom", applyingAccuracyPreset = false;
let smilesWorker, importing = false, catalog = new Map(), bases = [], defaultBasis, selection = [];
let pendingImportPromise = null;
let sketch2dDirty = false;
const activeMoleculeMeta = {source: "preset", title: "", smiles: "", revision: 0, armed: false, lastXyz: ""};

function extractXyzTitle(rawText) {
  const lines = String(rawText ?? "").trimStart().split(/\r?\n/);
  if (lines.length >= 2 && /^\d+$/.test(lines[0].trim())) {
    return lines[1].trim().slice(0, 120);
  }
  return "";
}

function markMoleculeMeta({source = "", smiles: nextSmiles = "", title = ""} = {}) {
  if (source) activeMoleculeMeta.source = source;
  activeMoleculeMeta.smiles = String(nextSmiles ?? "").trim();
  if (title) activeMoleculeMeta.title = String(title).trim().slice(0, 120);
  activeMoleculeMeta.armed = true;
}

async function waitForPendingImport(timeoutMs = 4000) {
  const pending = pendingImportPromise;
  if (!pending || !importing) return;
  await Promise.race([
    pending.catch(() => {}),
    new Promise(resolve => setTimeout(resolve, timeoutMs)),
  ]);
}

function getPendingDraftSummary() {
  const draft = {};
  if (sketch2dDirty && sketch2dCtrl?.graph?.atoms?.length > 0) {
    const summary = sketch2dCtrl.graph.summary();
    draft.sketch2d = {
      formula: summary.formula || "",
      heavyCount: summary.heavyCount,
      totalAtoms: summary.totalAtoms,
      charge: summary.totalCharge,
    };
  }
  if (sketcherDialog?.open && sketcherEditor && !sketcherEditor.isDestroyed) {
    try {
      const oclMol = sketcherEditor.getMolecule();
      if (oclMol?.getAllAtoms?.() > 0) {
        const smi = oclMol.toSmiles?.() || "";
        if (smi && smi !== activeMoleculeMeta.smiles) {
          draft.sketcherOcl = {smiles: smi};
        }
      }
    } catch { /* Ignore transient sketcher state. */ }
  }
  const typedSmiles = String(smiles?.value ?? "").trim();
  if (typedSmiles && typedSmiles !== activeMoleculeMeta.smiles) {
    draft.smilesInput = {smiles: typedSmiles};
  }
  return Object.keys(draft).length ? draft : null;
}
let pinnedAnnotations = [], trajectoryDisplayFrame = null, suppressTrajectoryClear = false;
let sketcherRuntime, sketcherEditor;
let preferredMethod = "pbe", lastMenuKey, logText, methodInteractedWhileFiltered = false;
let customBasis, customBasisRawText, basisError, geometryErrorSpec, orbitalStatusSpec;
const parsedPresets = new Map();
const presetRawTexts = new Map();
const loadingPresets = new Map();
const mlipLoaded = new Map();
let cachedMlipModelId = null;
let mlipBusy = false;
let mlipStatusSpec = null;
const undo = [], redo = [], runHistory = [];
const historyStore = createHistoryStore();
let savedHistory = [], activeHistoryId = null, historySidebarOpen = false, historyRenderSeq = 0;
let deferredInstallPrompt = null, offlineFeedbackSpec = null, swRegistration = null, lastSwUpdateCheckAt = 0;
let selectedUnit = "eh";
let lastCommittedSnapshot, xyzUndoTimer;
let surfaceTimer;
let elapsedTimer;
let vibrationFrame, vibrationRequest;
let currentLang = "zh";
let batchTask = null;
let activeScanTab = "pes";
let scanState = {atoms: [], points: [], activeIndex: -1, unit: "kcal", numbers: []};
let conformerState = {results: [], activeRank: -1, numbers: [], temperatureK: 298.15};
let activeRxnTab = "neb";
let nebState = {numbers: [], images: [], energies: [], relativeKcal: [], climbingIndex: -1, activeIndex: -1, methodGroupId: "", charge: 0, multiplicity: 1, forwardBarrierKcal: 0, reverseBarrierKcal: 0, reactionEnergyKcal: 0};
let ircState = {numbers: [], points: [], tsIndex: -1, activeIndex: -1, forwardDeltaKcal: 0, backwardDeltaKcal: 0, playTimer: null};
let lastStatusSpec, lastEngineSpec = {state: "page-loading", key: "enginePageLoading"};
const pendingJobWaiters = [];
let agentUi = null;

function settleJobWaiters(error, payload) {
  while (pendingJobWaiters.length) {
    const waiter = pendingJobWaiters.shift();
    if (error) waiter.reject(error);
    else waiter.resolve(payload);
  }
}
const tr = (key, vars) => t(currentLang, key, vars);

function readStorage(key) {
  try { return globalThis.localStorage?.getItem(key) ?? null; } catch { return null; }
}
function writeStorage(key, value) {
  try { globalThis.localStorage?.setItem(key, value); } catch { /* Private browsing or quota. */ }
}

function setEngineLabel(text) {
  if (engineLabel) engineLabel.textContent = text;
  else engine.textContent = text;
}

function isWebGpuEffective() {
  return Boolean(webgpuAccelEnabled && webgpuXcState.available);
}

function isIosDevice() {
  const nav = typeof navigator !== "undefined" ? navigator : null;
  const ua = String(nav?.userAgent ?? "");
  return /iPhone|iPad|iPod/i.test(ua) || (/Macintosh/i.test(ua) && Number(nav?.maxTouchPoints ?? 0) > 1);
}

function syncWebGpuUi() {
  if (webgpuAccelToggle) {
    webgpuAccelToggle.checked = webgpuAccelEnabled;
    webgpuAccelToggle.disabled = !webgpuXcState.probing && !webgpuXcState.available;
  }
  if (!webgpuStatusEl || !webgpuDetailEl) return;
  if (webgpuXcState.probing) {
    webgpuStatusEl.textContent = tr("webgpuStatusProbing");
    webgpuStatusEl.dataset.ready = "false";
    webgpuDetailEl.textContent = "";
    return;
  }
  if (!webgpuXcState.available) {
    const reason = webgpuXcState.reason;
    const errDetail = webgpuXcState.error ? `: ${webgpuXcState.error.slice(0, 80)}` : "";
    webgpuStatusEl.textContent = tr(
      reason === "fallback-adapter" ? "webgpuStatusFallbackAdapter" : "webgpuStatusUnavailable",
    );
    webgpuStatusEl.dataset.ready = "false";
    if (reason === "no-webgpu" && isIosDevice()) {
      webgpuDetailEl.textContent = tr("webgpuDetailIosNoWebgpu");
    } else if (reason && reason !== "no-webgpu" && reason !== "fallback-adapter") {
      webgpuDetailEl.textContent = `${tr("webgpuDetailUnavailable")}${tr("webgpuDetailReasonSuffix", {reason: `${reason}${errDetail}`})}`;
    } else {
      webgpuDetailEl.textContent = tr("webgpuDetailUnavailable");
    }
    return;
  }
  if (!webgpuAccelEnabled) {
    webgpuStatusEl.textContent = tr("webgpuStatusDisabled");
    webgpuStatusEl.dataset.ready = "false";
    webgpuDetailEl.textContent = tr("webgpuDetailDisabled");
    return;
  }
  const adapter = webgpuXcState.adapterLabel || "WebGPU";
  if (!webgpuXcState.sabReady) {
    webgpuStatusEl.textContent = tr("webgpuStatusNoSab", {adapter});
    webgpuStatusEl.dataset.ready = "true";
    webgpuDetailEl.textContent = tr("webgpuDetailNoSab");
    return;
  }
  webgpuStatusEl.textContent = tr("webgpuStatusActive", {adapter});
  webgpuStatusEl.dataset.ready = "true";
  webgpuDetailEl.textContent = tr(webgpuXcState.profile?.isMobile ? "webgpuDetailMobile" : "webgpuDetailReady");
}

function attachWebGpuXcToWorker(targetWorker) {
  if (!targetWorker) return;
  if (webgpuXcState.available && webgpuXcState.sabReady && webgpuXcCtrlSab && webgpuXcDataSab &&
      (webgpuXcWorker || webgpuXcMainResponder) && typeof MessageChannel === "function") {
    const channel = new MessageChannel();
    if (webgpuXcWorker) {
      webgpuXcWorker.postMessage(
        {type: "attach-port", ctrlSab: webgpuXcCtrlSab, dataSab: webgpuXcDataSab},
        [channel.port1],
      );
    } else if (webgpuXcMainResponder) {
      webgpuXcMainResponder.attachPort(channel.port1, webgpuXcCtrlSab, webgpuXcDataSab);
    }
    targetWorker.postMessage(
      {
        type: "webgpu-xc-channel",
        ctrlSab: webgpuXcCtrlSab,
        dataSab: webgpuXcDataSab,
        enabled: webgpuAccelEnabled,
        adapterLabel: webgpuXcState.adapterLabel,
      },
      [channel.port2],
    );
  } else {
    targetWorker.postMessage({type: "webgpu-config", enabled: webgpuAccelEnabled});
  }
}

function finalizeWebGpuXcInit({available, reason, error, adapterLabel, host, profile}) {
  const canSab = Boolean(self.crossOriginIsolated && typeof SharedArrayBuffer === "function");
  webgpuXcState.probing = false;
  webgpuXcState.available = Boolean(available);
  webgpuXcState.reason = String(reason || "");
  webgpuXcState.error = String(error || "");
  webgpuXcState.adapterLabel = String(adapterLabel || "");
  webgpuXcState.host = String(host || "");
  webgpuXcState.profile = profile ?? null;
  webgpuXcState.sabReady = Boolean(available && canSab);
  if (webgpuXcState.sabReady) {
    const dataBytes = profile?.sharedBufferBytes ?? 16 * 1024 * 1024;
    if (!webgpuXcCtrlSab) webgpuXcCtrlSab = new SharedArrayBuffer(WEBGPU_XC_CTRL_BYTES);
    if (!webgpuXcDataSab || webgpuXcDataSab.byteLength !== dataBytes) {
      webgpuXcDataSab = new SharedArrayBuffer(dataBytes);
    }
  }
  attachWebGpuXcToWorker(worker);
  updateEngineBadge();
}

async function initMainThreadWebGpuFallback() {
  try {
    const responder = await createWebGpuXcResponder({
      allowFallbackAdapter: false,
      onDeviceLost: () => {
        webgpuXcState.available = false;
        webgpuXcState.sabReady = false;
        webgpuXcState.reason = "device-lost";
        updateEngineBadge();
      },
    });
    if (responder.available) {
      webgpuXcMainResponder = responder;
      finalizeWebGpuXcInit({
        available: true,
        reason: "ok",
        error: "",
        adapterLabel: responder.adapterLabel,
        host: "main",
        profile: responder.profile,
      });
      return;
    }
    finalizeWebGpuXcInit({
      available: false,
      reason: responder.reason,
      error: responder.error ?? "",
      adapterLabel: responder.adapterLabel,
      host: "",
      profile: null,
    });
  } catch (err) {
    finalizeWebGpuXcInit({
      available: false,
      reason: "init-error",
      error: err?.message ?? String(err),
      adapterLabel: "",
      host: "",
      profile: null,
    });
  }
}

function initWebGpuXcHost() {
  const saved = readStorage(webgpuAccelKey);
  webgpuAccelEnabled = saved !== "0";
  if (webgpuAccelToggle) webgpuAccelToggle.checked = webgpuAccelEnabled;
  syncWebGpuUi();

  const hasWindowGpu = typeof navigator !== "undefined" && Boolean(navigator.gpu);
  if (typeof Worker === "function") {
    try {
      // Spawn top-level sibling Dedicated Worker (NO nested Worker, iOS Safari safe).
      const gpuWorker = new Worker(new URL("./webgpu-xc-worker.mjs", import.meta.url), {type: "module"});
      webgpuXcWorker = gpuWorker;
      gpuWorker.onmessage = ({data}) => {
        if (gpuWorker !== webgpuXcWorker) return;
        if (data?.type === "webgpu-xc-ready") {
          if (data.available) {
            finalizeWebGpuXcInit(data);
            return;
          }
          // Safari/WebKit fallback: Dedicated Workers can expose navigator.gpu yet fail
          // requestAdapter()/requestDevice() while window.navigator.gpu succeeds. Fall back
          // to hosting the async responder on main thread for any non-fallback-adapter failure.
          gpuWorker.terminate();
          webgpuXcWorker = null;
          if (hasWindowGpu && data.reason !== "fallback-adapter") {
            initMainThreadWebGpuFallback();
          } else {
            finalizeWebGpuXcInit(data);
          }
          return;
        }
        if (data?.type === "webgpu-xc-lost") {
          webgpuXcState.available = false;
          webgpuXcState.sabReady = false;
          webgpuXcState.reason = "device-lost";
          updateEngineBadge();
        }
      };
      gpuWorker.onerror = () => {
        if (gpuWorker !== webgpuXcWorker) return;
        gpuWorker.terminate();
        webgpuXcWorker = null;
        if (hasWindowGpu) initMainThreadWebGpuFallback();
        else finalizeWebGpuXcInit({available: false, reason: "worker-error", adapterLabel: "", host: "", profile: null});
      };
      gpuWorker.postMessage({type: "init", allowFallbackAdapter: false});
      return;
    } catch {
      webgpuXcWorker = null;
    }
  }
  if (hasWindowGpu) {
    initMainThreadWebGpuFallback();
  } else {
    finalizeWebGpuXcInit({available: false, reason: "no-webgpu", adapterLabel: "", host: "", profile: null});
  }
}

function syncEngineDialogCards() {
  if (!engineCardWasm || !engineCardRemote) return;
  const isRemote = backendMode === "remote";
  engineCardWasm.dataset.active = String(!isRemote);
  engineCardRemote.dataset.active = String(isRemote);
  if (selectBackendWasm) {
    selectBackendWasm.textContent = tr(!isRemote ? "engineActiveBadge" : "engineUseWasm");
    selectBackendWasm.disabled = Boolean(active) || !isRemote;
  }
  if (selectBackendRemote) {
    selectBackendRemote.textContent = tr(isRemote ? "engineActiveBadge" : "engineUseRemote");
    selectBackendRemote.disabled = Boolean(active) || isRemote;
  }
  if (wasmRuntimeSummary) {
    const webgpu = tr(isWebGpuEffective() ? "webgpuAvailableLabel" : "webgpuFallbackLabel");
    wasmRuntimeSummary.textContent = wasmThreads > 1
      ? tr("wasmRuntimeSummary", {threads: wasmThreads, webgpu})
      : tr("wasmRuntimeSingle", {webgpu});
  }
  syncWebGpuUi();
}

function updateEngineBadge() {
  setEngineLabel(tr(lastEngineSpec.key, lastEngineSpec.vars));
  if (lastEngineSpec.state) engine.dataset.state = lastEngineSpec.state;
  if (backendMode === "remote") {
    engineTag.textContent = tr("remoteEngineTag", {device: remoteDevice.toUpperCase()});
  } else if (isWebGpuEffective()) {
    engineTag.textContent = wasmThreads > 1
      ? tr("engineTagThreadsWebGpu", {threads: wasmThreads})
      : tr("engineTagSingleWebGpu");
  } else {
    engineTag.textContent = wasmThreads > 1
      ? tr("engineTagThreads", {threads: wasmThreads})
      : tr("engineTagSingle");
  }
  syncEngineDialogCards();
}

function setRemoteStatus(spec) {
  remoteStatusSpec = spec;
  if (!remoteStatus) return;
  remoteStatus.dataset.error = String(Boolean(spec?.error));
  remoteStatus.textContent = !spec ? "" : spec.key ? tr(spec.key, spec.vars) : spec.raw;
}

function applyLanguage(lang) {
  currentLang = lang === "en" ? "en" : "zh";
  document.documentElement.lang = currentLang === "en" ? "en" : "zh-CN";
  const dict = translations[currentLang];
  for (const node of document.querySelectorAll("[data-i18n]")) {
    const key = node.dataset.i18n;
    if (dict[key]) node.textContent = dict[key];
  }
  for (const node of document.querySelectorAll("[data-i18n-placeholder]")) {
    const key = node.dataset.i18nPlaceholder;
    if (dict[key]) node.placeholder = dict[key];
  }
  for (const node of document.querySelectorAll("[data-i18n-title]")) {
    const key = node.dataset.i18nTitle;
    if (dict[key]) node.title = dict[key];
  }
  for (const node of document.querySelectorAll("[data-i18n-aria]")) {
    const key = node.dataset.i18nAria;
    if (dict[key]) node.setAttribute("aria-label", dict[key]);
  }
  langToggle.textContent = dict.langButton;
  updateEngineBadge();
  if (remoteStatusSpec) setRemoteStatus(remoteStatusSpec);
  if (lastStatusSpec) {
    status.textContent = lastStatusSpec.render();
    status.dataset.error = lastStatusSpec.error;
  }
  syncProgressChrome();
  const detail = byId("input-detail");
  if (model) {
    detail.textContent = tr("atomCount", {count: model.numbers.length});
  } else if (geometryErrorSpec) {
    detail.textContent = geometryErrorSpec.key
      ? tr(geometryErrorSpec.key, geometryErrorSpec.vars)
      : geometryErrorSpec.raw;
  }
  if (selection.length && model) {
    byId("measurement").textContent = formatMeasurement(selection);
  }
  syncExpandButton();
  updateSketcherSmiles();
  if (sketch2dCtrl) updateSketch2dStatus(sketch2dCtrl.graph.summary());
  if (builderStudioDialog?.open) {
    if (activeBuilderTab === "geom3d") syncStudioTargetAtomDesc();
    else if (activeBuilderTab === "complex") updateComplexPreview();
  }
  if (lastCitationFeedbackKey) {
    const fb = byId("citation-feedback");
    if (fb && !fb.hidden) fb.textContent = tr(lastCitationFeedbackKey);
  }
  lastMenuKey = undefined;
  if (catalog.size) {
    if (activeAccuracyPreset !== "custom") applyAccuracyPreset(activeAccuracyPreset);
    else syncMethod();
  } else {
    showBasisStatus();
    buttons();
  }
  refreshResultLabels();
  redrawRealspaceCanvases();
  renderHistorySidebar();
  refreshOfflineCacheStatus();
  syncMethodDrawer();
  syncPreOptControls();
  if (offlineFeedbackSpec && offlineActionFeedback) {
    offlineActionFeedback.textContent = tr(offlineFeedbackSpec.key, offlineFeedbackSpec.vars);
  }
  if (vibrationFrame) {
    byId("view-help").textContent = tr("viewHelpVibration");
    vibrationPlayer.textContent = tr("stopVibration");
  } else if (model) {
    const savedSelection = selection.slice();
    editorMode();
    if (savedSelection.length) {
      selection = savedSelection;
      byId("measurement").textContent = formatMeasurement(selection);
      draw();
    }
  }
  syncGeomEditor();
  syncAnnotationControls();
  renderTrajectoryBar(trajectoryPlayer.state());
  renderMlipControls();
  populateSolventOptions();
  refreshScanDialogLabels();
  renderCostEstimateBadge();
  syncStaleResultUi();
  agentUi?.refreshLabels?.();
  if (active) updateElapsed();
}

function populateSolventOptions() {
  if (!solventSelect) return;
  const previous = solventSelect.value || "none";
  const isEn = currentLang === "en";
  const options = SOLVENTS.map(entry => {
    const label = entry.id === "none"
      ? (isEn ? entry.labelEn : entry.labelZh)
      : `${isEn ? entry.labelEn : entry.labelZh} (ε=${entry.dielectric >= 10 ? entry.dielectric.toFixed(2) : entry.dielectric.toFixed(3)})`;
    return new Option(label, entry.id);
  });
  options.push(new Option(tr("solventCustomOption"), CUSTOM_SOLVENT_ID));
  solventSelect.replaceChildren(...options);
  solventSelect.value = solventSelect.querySelector(`option[value="${CSS.escape(previous)}"]`) ? previous : "none";
  syncSolventControls();
}

function syncSolventControls() {
  if (!solventSelect || !solventEpsilonField || !solventRow) return;
  const isCustom = solventSelect.value === CUSTOM_SOLVENT_ID;
  solventEpsilonField.hidden = !isCustom;
  solventRow.dataset.custom = String(isCustom);
}

function persistSession() {
  writeStorage(sessionKey, JSON.stringify({
    xyz: xyz.value, charge: charge.value, multiplicity: multiplicity.value,
    method: preferredMethod, basis: defaultBasis, grid: grid.value,
    accuracyPreset: activeAccuracyPreset,
    xtbPreOpt: useXtbPreOpt.checked,
    solvent: solventSelect?.value || "none",
    solventEpsilon: solventEpsilon?.value || "",
    mlipPreOpt: useMlipPreOpt ? useMlipPreOpt.checked : true,
    thermoSigmaMode: thermoConfig.sigmaMode,
    thermoSigmaManual: thermoConfig.sigmaManual,
  }));
}

function applyUiMode(mode, {persist = false} = {}) {
  activeUiMode = mode === "pro" ? "pro" : "simple";
  if (workspace) workspace.classList.toggle("workspace-simple-mode", activeUiMode === "simple");
  syncRadioGroup(uiModeButtons, btn => btn.dataset.uiMode === activeUiMode);
  if (persist) writeStorage(uiModeKey, activeUiMode);
}

function syncStaleResultUi() {
  const showBanner = Boolean(resultStale && result && !active);
  if (outputPanelEl) outputPanelEl.classList.toggle("is-stale", showBanner);
  if (staleResultBannerEl) staleResultBannerEl.hidden = !showBanner;
  if (status) status.dataset.stale = String(Boolean(resultStale && !active));
}

/** Immediately invalidate stale "已收敛" status whenever any molecular or calculation
 * input changes while idle, without destroying previous non-geometry results. */
function markInputsStale({clearResult = false} = {}) {
  const hadPriorOutput = Boolean(
    result ||
    lastStatusSpec?.key === "convergedStatus" ||
    lastStatusSpec?.key === "remoteConvergedStatus" ||
    lastStatusSpec?.key === "historyRestoredStatus",
  );
  if (clearResult && result) {
    result = null;
  }
  if (!active && !importing && hadPriorOutput) {
    resultStale = true;
    messageKey("statusInputChanged");
  }
  syncStaleResultUi();
}

function clearResultStale() {
  resultStale = false;
  syncStaleResultUi();
}

function computeCurrentCostEstimate({optimize: isOpt = false, tsMode = false} = {}) {
  if (!model?.numbers?.length) return null;
  const group = catalog.get(method.value);
  const methodId = method.value || preferredMethod || "pbe";
  const basisName = isBuiltinBasisMethod(methodId) ? "" : (basis.value || defaultBasis || "def2-svp");
  return estimateCalculationCost({
    atomCount: model.numbers.length,
    basisName,
    methodId,
    grid: group?.dft ? (Number(grid.value) || 3) : 1,
    optimize: Boolean(isOpt || tsMode),
    withForces: Boolean(checkbox.checked),
    withVibrations: Boolean((vibrationToggle.checked && !vibrationToggle.disabled) || tsMode),
    tsMode: Boolean(tsMode),
    threads: wasmThreads,
    webgpu: isWebGpuEffective(),
  });
}

function renderCostEstimateBadge() {
  if (!costEstimateBadgeEl) return;
  if (!model?.numbers?.length || !ready || active) {
    costEstimateBadgeEl.hidden = true;
    costEstimateBadgeEl.textContent = "";
    return;
  }
  const est = computeCurrentCostEstimate({optimize: false, tsMode: false});
  if (!est) {
    costEstimateBadgeEl.hidden = true;
    costEstimateBadgeEl.textContent = "";
    return;
  }
  const range = currentLang === "zh" ? est.rangeTextZh : est.rangeTextEn;
  const mem = Math.max(1, Math.round(est.estimatedMemoryMb || 0));
  costEstimateBadgeEl.textContent = tr("costEstimateBadge", {range, mem});
  costEstimateBadgeEl.hidden = false;
}

/** Auto-upgrade DFT grid to >= 4 when Vibrations or TS is enabled so the UI never
 * contradicts its own grid-convergence warning. Respects explicit user downgrade locks. */
function maybeAutoUpgradeVibGrid({forTs = false} = {}) {
  const group = catalog.get(method.value);
  if (!group?.dft || userLockedLowVibGrid) return false;
  const currentGrid = Number(grid.value);
  if (!Number.isFinite(currentGrid)) return false;
  const target = recommendedVibrationGrid(method.value, currentGrid);
  if (Number.isFinite(target) && target > currentGrid && (forTs || vibrationToggle.checked)) {
    grid.value = String(target);
    vibAutoUpgradedGrid = true;
    return true;
  }
  return false;
}

function formatLocalizedError(error) {
  if (error?.code && translations.zh[error.code]) return tr(error.code, error.vars);
  return error?.message || String(error);
}

function message(text, error = false) {
  lastStatusSpec = undefined;
  status.textContent = text; status.dataset.error = error;
  syncProgressChrome();
}

function messageRender(render, error = false) {
  lastStatusSpec = {render, error};
  status.textContent = render(); status.dataset.error = error;
  syncProgressChrome();
}

function messageKey(key, vars, error = false) {
  messageRender(() => tr(key, vars), error);
}

function setOrbitalStatus(spec) {
  orbitalStatusSpec = spec;
  const hint = byId("orbital-status");
  hint.dataset.error = Boolean(spec?.error);
  if (spec?.backend) hint.dataset.backend = spec.backend;
  else delete hint.dataset.backend;
  hint.textContent = !spec ? "" : spec.key ? tr(spec.key, spec.vars) : spec.raw;
}

function updateElapsed() {
  if (!active) return;
  const seconds = Math.floor((performance.now() - active.started) / 1000);
  const elapsedText = seconds < 60
    ? tr("elapsedSeconds", {seconds})
    : tr("elapsedMinutes", {minutes: Math.floor(seconds / 60), seconds: seconds % 60});
  const est = active.estimate;
  if (est) {
    const range = currentLang === "zh" ? est.rangeTextZh : est.rangeTextEn;
    elapsed.textContent = tr("elapsedWithEst", {elapsed: elapsedText, range});
    if (calculationProgressEl) {
      calculationProgressEl.setAttribute("aria-label", tr("calcActivityAriaEst", {range}));
    }
  } else {
    elapsed.textContent = elapsedText;
  }
  syncProgressChrome();
}

// Keep the top global ribbon, run-footer running state, and 3D viewport activity pill
// synchronized from one single source of truth across WASM/MLIP downloads and calculations.
function syncProgressChrome() {
  const mainActive = Boolean(active && !active.isBatchStep);
  const batchActive = Boolean(batchTask);
  const runningCalc = mainActive || batchActive;
  const wasmDownloading = Boolean(wasmProgress && !wasmProgress.hidden);
  const mlipDownloading = Boolean(mlipProgress && !mlipProgress.hidden);
  const scanRunning = Boolean(batchTask?.kind === "scan" && scanProgressBar && !scanProgressBar.hidden);
  const confRunning = Boolean(batchTask?.kind === "conformers" && confProgressBar && !confProgressBar.hidden);
  const nebRunning = Boolean(batchTask?.kind === "neb" && nebProgressBar && !nebProgressBar.hidden);
  const ircRunning = Boolean(batchTask?.kind === "irc" && ircProgressBar && !ircProgressBar.hidden);

  if (setupFooter) setupFooter.dataset.running = String(runningCalc);
  if (status) status.dataset.running = String(runningCalc);

  if (globalProgressBar) {
    let showGlobal = false;
    let percent = null;
    if (mlipDownloading) {
      showGlobal = true;
      if (mlipProgress.hasAttribute("value")) percent = Number(mlipProgress.value || 0);
    } else if (nebRunning) {
      showGlobal = true;
      if (nebProgressBar.hasAttribute("value")) {
        percent = (100 * Number(nebProgressBar.value || 0)) / Math.max(1, Number(nebProgressBar.max || 1));
      }
    } else if (ircRunning) {
      showGlobal = true;
      if (ircProgressBar.hasAttribute("value")) {
        percent = (100 * Number(ircProgressBar.value || 0)) / Math.max(1, Number(ircProgressBar.max || 1));
      }
    } else if (scanRunning) {
      showGlobal = true;
      percent = (100 * Number(scanProgressBar.value || 0)) / Math.max(1, Number(scanProgressBar.max || 1));
    } else if (confRunning) {
      showGlobal = true;
      percent = (100 * Number(confProgressBar.value || 0)) / Math.max(1, Number(confProgressBar.max || 1));
    } else if (wasmDownloading) {
      showGlobal = true;
      if (wasmProgress.hasAttribute("value")) percent = Number(wasmProgress.value || 0);
    } else if (mainActive) {
      showGlobal = true;
      const vibStep = active?.vibrationStep;
      const nAtoms = active?.job?.numbers?.length || 0;
      if (vibStep > 0 && nAtoms > 0) {
        percent = Math.min(98, (100 * vibStep) / (6 * nAtoms));
      }
    }

    globalProgressBar.hidden = !showGlobal;
    globalProgressBar.setAttribute("aria-hidden", String(!showGlobal));
    if (showGlobal) {
      if (percent !== null && Number.isFinite(percent)) {
        const clamped = Math.max(4, Math.min(100, Math.round(percent)));
        globalProgressBar.dataset.indeterminate = "false";
        globalProgressBar.setAttribute("aria-valuenow", String(clamped));
        if (globalProgressFill) globalProgressFill.style.width = `${clamped}%`;
      } else {
        globalProgressBar.dataset.indeterminate = "true";
        globalProgressBar.removeAttribute("aria-valuenow");
        if (globalProgressFill) globalProgressFill.style.width = "";
      }
    } else {
      globalProgressBar.removeAttribute("aria-valuenow");
      if (globalProgressFill) globalProgressFill.style.width = "0%";
    }
  }

  if (viewportActivityPill) {
    viewportActivityPill.hidden = !runningCalc;
    viewportActivityPill.dataset.clickable = String(Boolean(batchTask?.kind === "neb" || batchTask?.kind === "irc"));
    if (runningCalc) {
      if (viewportActivityText) {
        let liveText = status?.textContent || "";
        if (batchTask?.kind === "neb" && nebStatusEl?.textContent) liveText = nebStatusEl.textContent;
        else if (batchTask?.kind === "irc" && ircStatusEl?.textContent) liveText = ircStatusEl.textContent;
        else if (batchTask?.kind === "scan" && scanStatusEl?.textContent) liveText = scanStatusEl.textContent;
        else if (batchTask?.kind === "conformers" && confStatusEl?.textContent) liveText = confStatusEl.textContent;
        viewportActivityText.textContent = liveText;
      }
      if (viewportActivityElapsed) {
        if (mainActive) {
          viewportActivityElapsed.textContent = elapsed?.textContent || "";
        } else if (nebRunning && nebProgressBar.hasAttribute("value")) {
          viewportActivityElapsed.textContent = nebProgressBar.max === 100 && mlipDownloading
            ? `${nebProgressBar.value}%`
            : `${nebProgressBar.value}/${nebProgressBar.max}`;
        } else if (ircRunning && ircProgressBar.hasAttribute("value")) {
          viewportActivityElapsed.textContent = ircProgressBar.max === 100 && mlipDownloading
            ? `${ircProgressBar.value}%`
            : `${ircProgressBar.value}/${ircProgressBar.max}`;
        } else if (scanRunning) {
          viewportActivityElapsed.textContent = `${scanProgressBar.value}/${scanProgressBar.max}`;
        } else if (confRunning) {
          viewportActivityElapsed.textContent = `${confProgressBar.value}/${confProgressBar.max}`;
        } else {
          viewportActivityElapsed.textContent = "";
        }
      }
    } else {
      if (viewportActivityText) viewportActivityText.textContent = "";
      if (viewportActivityElapsed) viewportActivityElapsed.textContent = "";
    }
  }
}

function calculationProgress({phase, count, detail}) {
  if (phase === "mlip-preopt") {
    const model = detail || "DPA4";
    messageRender(() => count > 0 ? tr("progMlipPreOptStep", {model, count}) : tr("progMlipPreOpt", {model}));
    return;
  }
  if (phase === "mlip-preopt-fallback") {
    const model = detail || "DPA4";
    messageRender(() => tr("progMlipPreOptFallback", {model}));
    return;
  }
  if (phase === "xtb-preopt") {
    messageRender(() => count > 0 ? tr("progXtbPreOptStep", {count}) : tr("progXtbPreOpt"));
    return;
  }
  if (phase === "xtb-preopt-fallback") {
    messageRender(() => tr("progXtbPreOptFallback"));
    return;
  }
  if (phase === "stage2-opt") {
    const methodName = active.job.method.toUpperCase();
    messageRender(() => `${tr("progStage2Opt")} · ${methodName}…`);
    return;
  }
  if (phase === "mlip-load") {
    messageRender(() => tr("progMlipLoad"));
    return;
  }
  if (phase === "ts-hessian") {
    const rawDetail = String(detail ?? "");
    const [totalStr, hessKind] = rawDetail.includes("|") ? rawDetail.split("|") : [rawDetail, ""];
    const total = Number.isFinite(Number(totalStr)) && Number(totalStr) > 0
      ? Number(totalStr)
      : Math.max(1, 3 * (active.job.numbers.length - 1));
    const methodName = active.job.method.toUpperCase();
    const key = hessKind === "central-fd" ? "progTsHessianFd" : "progTsHessian";
    messageRender(() => `${tr(key, {count, total})} · ${methodName}…`);
    return;
  }
  if (phase === "geometry") active.evaluation = count;
  if (phase === "vibrations") active.vibrationStep = count;
  const methodName = active.job.method.toUpperCase();
  const atomCount = active.job.numbers.length;
  const evaluation = active.evaluation;
  const vibrationStep = active.vibrationStep;
  if (phase === "scf" && vibrationStep !== undefined) {
    const total = 6 * atomCount;
    messageRender(() => {
      const prefix = vibrationStep === 0 ? tr("progVibCenter") :
        tr("progVibStep", {count: vibrationStep, total});
      return tr("progVibScf", {prefix, count, method: methodName});
    });
    return;
  }
  const knownPhases = new Set(["auxiliary", "geometry", "preparation", "electronic", "scf", "forces", "results", "vibrations"]);
  if (!knownPhases.has(phase)) return;
  messageRender(() => {
    const stage = {
      auxiliary: tr("progAuxiliary"),
      geometry: tr("progGeometry"),
      preparation: tr("progPreparation"),
      electronic: tr("progElectronic"),
      scf: tr("progScf", {count}),
      forces: tr("progForces"),
      results: tr("progResults"),
      vibrations: count === 0 ? tr("progVibCenter") :
        tr("progVibStep", {count, total: 6 * atomCount}),
    }[phase];
    const geometry = evaluation ? tr("progGeometrySuffix", {count: evaluation}) : "";
    return `${stage} · ${methodName}${geometry}…`;
  });
}

function buttons() {
  const busy = Boolean(active || importing || batchTask);
  const mainActive = Boolean(active && !active.isBatchStep);
  const spin = Number(multiplicity.value);
  const validSpin = Number.isInteger(spin) && spin >= 1;
  const group = catalog.get(method.value);
  const selected = validSpin ? chooseMethod(group, spin, activeSpinMode()) : undefined;
  run.disabled = !model || !ready || busy || !selected?.cpu || (usesExternalBasis() && !pickedBasis());
  optimize.disabled = run.disabled || !selected?.forces;
  if (optimizeTs) optimizeTs.disabled = optimize.disabled || (model?.numbers?.length ?? 0) < 2;
  cancel.hidden = !mainActive;
  activity.hidden = !mainActive;
  if (mainActive && elapsedTimer === undefined) {
    updateElapsed();
    elapsedTimer = setInterval(updateElapsed, 1000);
  } else if (!mainActive && elapsedTimer !== undefined) {
    clearInterval(elapsedTimer); elapsedTimer = undefined;
    elapsed.textContent = "";
  }
  syncProgressChrome();
  for (const control of [xyz, charge, multiplicity, spinReference, file, grid, smiles,
    maxScfIter, maxOptSteps, energyTol, densityTol, optForceTol, computeBackend, remoteUrl, remoteToken, remoteConnect, detectLocalEngine,
    byId("sample-cube"), byId("import-smiles"), byId("open-sketcher"), byId("open-sketcher-view"), openBuilderStudioButton,
    ...document.querySelectorAll("[data-preset]")]) if (control) control.disabled = busy;
  const solventDisabled = busy || isMlipMethod(method.value);
  if (solventSelect) solventSelect.disabled = solventDisabled;
  if (solventEpsilon) solventEpsilon.disabled = solventDisabled;
  syncEngineDialogCards();
  for (const btn of accuracyPresetButtons) btn.disabled = busy || !ready;
  methodFilter.disabled = busy || !ready;
  method.disabled = busy || !ready || !method.value;
  checkbox.disabled = busy || !selected?.cpu || !selected.forces;
  useXtbPreOpt.disabled = busy || !ready || !selected?.cpu || !selected?.forces || isBuiltinBasisMethod(method.value);
  syncPreOptControls();
  vibrationToggle.disabled = checkbox.disabled;
  temperature.disabled = vibrationToggle.disabled || !vibrationToggle.checked;
  const vibrationCost = byId("vibration-cost");
  vibrationCost.hidden = temperature.disabled && !active?.job.vibrationTemperature;
  if (!vibrationCost.hidden) {
    const dftLowGrid = group?.dft && Number(grid.value) < 4;
    if (dftLowGrid) {
      vibrationCost.textContent = tr("vibrationCostLowGrid");
    } else if (group?.dft && vibAutoUpgradedGrid) {
      vibrationCost.textContent = tr("vibrationCostAutoGrid", {grid: grid.value});
    } else {
      vibrationCost.textContent = tr("vibrationCost");
    }
  }
  renderCostEstimateBadge();
  const editDisabled = busy || Boolean(vibrationFrame);
  for (const btn of editModeButtons) btn.disabled = editDisabled;
  basis.disabled = busy || !ready || isBuiltinBasisMethod(method.value) || Boolean(selected?.basis);
  basisFile.disabled = basisRepresentation.disabled = basis.disabled;
  const canScfDf = supportsScfDf(group, selected);
  useScfDf.disabled = busy || !ready || !canScfDf;
  if (casscfRow) {
    const isCasscf = method.value === "casscf";
    casscfRow.hidden = !isCasscf;
    if (casscfElectrons) casscfElectrons.disabled = busy || !ready || !isCasscf;
    if (casscfOrbitals) casscfOrbitals.disabled = busy || !ready || !isCasscf;
  }
  auxiliaryBasis.disabled = busy || !ready || !(selected?.auxiliary || (canScfDf && useScfDf.checked));
  const elementDisabled = editDisabled || !["add", "replace"].includes(activeEditMode);
  element.disabled = elementDisabled;
  for (const btn of elementQuickButtons) btn.disabled = elementDisabled;
  const fragmentDisabled = editDisabled || activeEditMode !== "fragment";
  for (const btn of fragmentQuickButtons) btn.disabled = fragmentDisabled;
  cleanGeometryButton.disabled = busy || !model || model.numbers.length < 2;
  if (symmetrizeButton) symmetrizeButton.disabled = busy || !model || model.numbers.length < 2;
  if (addHydrogensButton) addHydrogensButton.disabled = busy || !model;
  if (removeHydrogensButton) removeHydrogensButton.disabled = busy || !model || !model.numbers.includes(1);
  const rxnRunning = Boolean(batchTask?.kind === "neb" || batchTask?.kind === "irc");
  if (openScanDialogButton) openScanDialogButton.disabled = busy || !model || model.numbers.length < 2;
  if (openReactionDialogButton) openReactionDialogButton.disabled = (!rxnRunning && busy) || !ready;
  syncScanDialogButtons();
  syncReactionDialogButtons();
  byId("undo").disabled = busy || !undo.length;
  byId("redo").disabled = busy || !redo.length;
  byId("save-xyz").disabled = !model;
  byId("copy-xyz").disabled = !model;
  byId("share-link").disabled = !model;
  if (trajUseFrameButton) trajUseFrameButton.disabled = busy;
  byId("save-png").disabled = !model;
  byId("stop-smiles").hidden = !importing;
  byId("import-smiles").hidden = importing;
  if (mlipLoadButton) {
    const mlipDisabled = busy || mlipBusy || !ready;
    mlipLoadButton.disabled = mlipDisabled;
    mlipMirror.disabled = mlipDisabled;
    mlipCustomUrl.disabled = mlipDisabled;
    mlipFiles.disabled = mlipDisabled;
    mlipClearCacheButton.disabled = mlipDisabled;
  }
}

function formatMlipMirrorLabel(mirror) {
  if (mirror === "auto") return tr("mlipMirrorAuto");
  if (mirror === "modelscope") return tr("mlipMirrorModelScope");
  if (mirror === "hf-mirror") return tr("mlipMirrorHfCn");
  if (mirror === "custom") return tr("mlipMirrorCustom");
  if (mirror === "cache") return tr("mlipMirrorCache");
  return "Hugging Face";
}

function activeCachedMlipId() {
  for (const id of MLIP_PREOPT_PRIORITY) {
    if (mlipLoaded.has(id)) return id;
  }
  return cachedMlipModelId;
}

function shortMlipLabel(modelId) {
  const preset = getMlipPreset(modelId);
  return preset ? preset.label.replace(/\s*\(OMol25\)$/i, "") : modelId;
}

function syncPreOptControls() {
  if (!mlipPreOptOption || !useMlipPreOpt || !mlipPreOptLabel) return;
  const cachedId = activeCachedMlipId();
  const canUseMlipPreOpt = Boolean(
    cachedId &&
    backendMode === "wasm" &&
    !useXtbPreOpt.disabled &&
    useXtbPreOpt.checked,
  );
  mlipPreOptOption.hidden = !canUseMlipPreOpt;
  useMlipPreOpt.disabled = !canUseMlipPreOpt;
  if (cachedId) {
    mlipPreOptLabel.textContent = tr("mlipPreOptLabelNamed", {model: shortMlipLabel(cachedId)});
  }
}

async function refreshCachedMlipState() {
  const found = await findCachedMlipModelId();
  if (found === cachedMlipModelId) return;
  cachedMlipModelId = found;
  syncPreOptControls();
  if (activeAccuracyPreset !== "custom" && catalog.size) {
    applyAccuracyPreset(activeAccuracyPreset);
  }
}

function formatMlipProgressText(modelId, p) {
  const preset = getMlipPreset(modelId);
  const label = preset?.label || String(modelId || "MLIP");
  const mirrorLabel = formatMlipMirrorLabel(p?.mirror);
  if (p?.stage === "manifest") {
    return tr("mlipLoadingManifest", {label, mirror: mirrorLabel});
  }
  if (p?.stage === "verify" || p?.stage === "instantiate") {
    return tr("mlipVerifying", {label});
  }
  const totalMb = (Math.max(1, p?.total || 0) / 1048576).toFixed(2);
  const loadedMb = ((p?.loaded || 0) / 1048576).toFixed(2);
  const pct = p?.total > 0 ? Math.min(99, Math.floor((100 * p.loaded) / p.total)) : 0;
  return tr("mlipDownloading", {
    label, mirror: mirrorLabel, loaded: loadedMb, total: totalMb, percent: pct,
  });
}

function mirrorMlipProgressIntoBatchDialog(kind, modelId, payload) {
  if (!batchTask) return;
  const target =
    batchTask.kind === "neb" ? {bar: nebProgressBar, status: nebStatusEl}
    : batchTask.kind === "irc" ? {bar: ircProgressBar, status: ircStatusEl}
    : batchTask.kind === "scan" ? {bar: scanProgressBar, status: scanStatusEl}
    : batchTask.kind === "conformers" ? {bar: confProgressBar, status: confStatusEl}
    : null;
  if (!target?.status) return;
  if (kind === "progress") {
    target.status.dataset.error = "false";
    target.status.textContent = formatMlipProgressText(modelId, payload);
    if (target.bar) {
      target.bar.hidden = false;
      if (payload?.stage === "download" && payload?.total > 0) {
        target.bar.max = 100;
        target.bar.value = Math.min(99, Math.floor((100 * payload.loaded) / payload.total));
      } else {
        target.bar.removeAttribute("value");
      }
    }
  } else if (kind === "loaded") {
    target.status.dataset.error = "false";
    const label = getMlipPreset(modelId)?.label || String(modelId || "MLIP");
    target.status.textContent = tr(
      batchTask.kind === "irc" ? "ircModelReadyComputing" : "nebModelReadyComputing",
      {method: label},
    );
    if (target.bar) {
      target.bar.hidden = false;
      target.bar.removeAttribute("value");
    }
  } else if (kind === "error") {
    target.status.dataset.error = "true";
    target.status.textContent = tr("mlipError", {message: payload?.message || "unknown error"});
  }
}

function renderMlipControls() {
  if (!mlipControls) return;
  const modelId = method.value;
  const preset = isMlipMethod(modelId) ? getMlipPreset(modelId) : null;
  mlipControls.hidden = !preset;
  if (!preset) return;
  mlipCustomUrl.hidden = mlipMirror.value !== "custom";
  const loaded = mlipLoaded.get(modelId);
  mlipLoadButton.textContent = tr(loaded ? "mlipReloadButton" : "mlipLoadButton");
  mlipStatus.dataset.error = "false";
  if (mlipStatusSpec && (!mlipStatusSpec.modelId || mlipStatusSpec.modelId === modelId)) {
    if (mlipStatusSpec.error) {
      mlipStatus.dataset.error = "true";
      mlipStatus.textContent = tr("mlipError", {message: mlipStatusSpec.message});
      return;
    }
    if (mlipStatusSpec.cleared) {
      mlipStatus.textContent = tr("mlipCacheCleared");
      return;
    }
    if (mlipStatusSpec.loadingLocal) {
      mlipStatus.textContent = tr("mlipLoadingLocal");
      return;
    }
    if (mlipStatusSpec.progress) {
      mlipStatus.textContent = formatMlipProgressText(modelId, mlipStatusSpec.progress);
      return;
    }
  }
  const domainStatus = assessMlipDomain(preset, {
    numbers: model?.numbers ?? [],
    charge: Number(charge?.value) || 0,
    multiplicity: Number(multiplicity?.value) || 1,
  });
  const domainNote = domainStatus.inDomain ? "" : tr("mlipDomainAdvisory", {label: preset.label});
  const gpuNote = preset.recommendWebGpu ? tr("mlipWebGpuRecommended") : "";
  if (loaded) {
    const dtype = loaded.manifest?.weight_storage_dtype ?? loaded.manifest?.weights?.dtype ?? "float32";
    if (loaded.source === "local") {
      mlipStatus.textContent = tr("mlipLoadedLocal", {dtype}) + domainNote;
    } else {
      const sourceLabel = formatMlipMirrorLabel(loaded.source);
      mlipStatus.textContent = tr("mlipLoadedRemote", {
        source: sourceLabel,
        cache: loaded.cacheHit ? tr("mlipCacheTag") : "",
        dtype,
      }) + domainNote;
    }
    return;
  }
  mlipStatus.textContent = tr("mlipNotLoaded", {
    size: preset.approxSizeMb,
    params: preset.paramsLabel,
    elements: preset.elementsLabel,
    level: preset.trainingLevel,
    license: preset.license,
  }) + gpuNote + domainNote;
}

function syncMethod() {
  const spin = Number(multiplicity.value);
  const spinMode = activeSpinMode();
  const mode = !Number.isInteger(spin) || spin < 1 ? "invalid"
    : spinMode === "unrestricted" ? "unrestricted"
    : spin === 1 ? "restricted" : "unrestricted";
  const filter = methodFilter.value.trim();
  const menuKey = `${mode}\0${spinMode}\0${filter.toLowerCase()}\0${currentLang}`;
  if (catalog.size && mode !== "invalid" && menuKey !== lastMenuKey) {
    lastMenuKey = menuKey;
    const commonMethodOrder = [
      "gfn2-xtb", "gfn1-xtb", "r2scan-3c",
      "pbe", "pbe-d3(bj)", "pbe-d4", "pbe-d4(bj-eeq-atm)",
      "b3lyp", "b3lyp-d3(bj)", "pbe0", "wb97m-v",
      "hf", "mp2", "ccsd", "ccsd(t)", "df-ccsd(t)",
    ];
    const commonMethodRank = new Map(commonMethodOrder.map((id, idx) => [id, idx]));
    const {buckets, matchCount, totalRunnable, unavailable} = organizeMethods(catalog, spin, filter, currentLang, spinMode);
    const originalItems = [...buckets.original];
    const mlipItems = [...buckets.mlip];
    const allOrdered = [
      ...buckets.featured,
      ...buckets.wavefunction,
      ...buckets.dft,
      ...buckets.libxc,
      ...buckets.libxcComponent,
    ];
    const commonItems = [];
    const researchItems = [];
    for (const item of allOrdered) {
      if (commonMethodRank.has(item.group.id)) commonItems.push(item);
      else researchItems.push(item);
    }
    commonItems.sort((a, b) => commonMethodRank.get(a.group.id) - commonMethodRank.get(b.group.id));
    const populated = [];
    for (const [label, items] of [
      [tr("catOriginalMethods"), originalItems],
      [tr("catMlip"), mlipItems],
      [tr("catCommonMethods"), commonItems],
      [tr("catResearchMethods"), researchItems],
    ]) {
      if (!items.length) continue;
      const optgroup = document.createElement("optgroup");
      optgroup.label = label;
      for (const {group} of items) optgroup.append(new Option(group.label, group.id));
      populated.push(optgroup);
    }
    if (populated.length) {
      method.replaceChildren(...populated);
      if (method.querySelector(`option[value="${CSS.escape(preferredMethod)}"]`)) method.value = preferredMethod;
      else if (method.querySelector('option[value="pbe"]')) method.value = "pbe";
    } else {
      method.replaceChildren(new Option(tr("noMatchingMethod"), ""));
    }
    if (filter) {
      methodFilterCount.hidden = false;
      methodFilterCount.textContent = tr("methodFilterCount", {match: matchCount, total: totalRunnable});
      methodFilterCount.dataset.error = String(matchCount === 0);
    } else {
      methodFilterCount.hidden = true;
      methodFilterCount.textContent = "";
      methodFilterCount.dataset.error = "false";
    }
    const unavailableCount = [...unavailable.values()].reduce((count, list) => count + list.length, 0);
    byId("unavailable-methods").hidden = !unavailableCount;
    byId("unavailable-summary").textContent = tr("unavailableSummary", {count: unavailableCount});
    byId("unavailable-list").textContent = [...unavailable].map(([reason, names]) =>
      `${reason} (${names.length})\n${names.join(" · ")}`).join("\n\n");
  }
  const group = catalog.get(method.value);
  const selected = mode === "invalid" ? undefined : chooseMethod(group, spin, spinMode);
  byId("dft-options").hidden = !group?.dft;
  const basisChoices = !catalog.size ? [] : isBuiltinBasisMethod(method.value) ? [""] : selected?.basis ? [selected.basis] :
    buildBasisChoices(bases, Boolean(customBasis));
  const basisLabel = name => name === "local-bse" ? tr("basisLocal", {name: customBasis.name}) :
    extraBases.get(name) ?? (name || tr("basisBuiltin"));
  const desiredBasisKey = basisChoices.map(name => `${name}=${basisLabel(name)}`).join("\0");
  if (Array.from(basis.options, option => `${option.value}=${option.textContent}`).join("\0") !== desiredBasisKey) {
    const previous = basis.value;
    basis.replaceChildren(...basisChoices.map(name => new Option(basisLabel(name), name)));
    if (basisChoices.includes(previous)) basis.value = previous;
    else if (basisChoices.includes(defaultBasis)) basis.value = defaultBasis;
  }
  const canScfDf = supportsScfDf(group, selected);
  byId("scf-df-option").hidden = !canScfDf;
  const effectiveBasis = selected?.basis || basis.value;
  if (canScfDf && scfDfUserOverride === null) {
    useScfDf.checked = shouldDefaultScfDf(group, selected, effectiveBasis);
  }
  const showAux = Boolean(selected?.auxiliary || (canScfDf && useScfDf.checked));
  const auxControlsEl = byId("auxiliary-controls");
  auxControlsEl.hidden = !showAux;
  auxControlsEl.dataset.required = String(Boolean(selected?.auxiliary));
  if (showAux) {
    const isCorrelationAux = Boolean(selected?.auxiliary);
    const maxZ = model?.numbers?.length ? Math.max(...model.numbers) : 18;
    const recommendedAux = recommendedAuxiliaryBasis(group, effectiveBasis, {
      correlation: isCorrelationAux,
      maxAtomicNumber: maxZ,
    });
    for (const opt of auxiliaryBasis.options) {
      // Correlation fitting (DF-CCSD(T)) requires -rifit sets, never Coulomb/JK-only sets.
      const isScfOnly = opt.value === "def2-universal-jfit" || opt.value === "def2-universal-jkfit";
      opt.disabled = isCorrelationAux && isScfOnly;
    }
    if (!auxBasisUserOverride || auxiliaryBasis.selectedOptions[0]?.disabled) {
      if (auxiliaryBasis.querySelector(`option[value="${CSS.escape(recommendedAux)}"]`)) {
        auxiliaryBasis.value = recommendedAux;
      }
    }
    byId("auxiliary-label").textContent = tr(isCorrelationAux ? "auxLabelCorr" : "auxLabelScf");
    byId("auxiliary-detail").textContent = tr(isCorrelationAux ? "auxDetailCorr" : "auxDetailScf");
  }
  const reference = formatReferenceName(selected?.name);
  const explanation = mode === "invalid" ? tr("spinInvalid")
    : !group && filter ? tr("methodFilterEmpty")
      : !selected?.forces ? tr("methodEnergyOnly")
        : method.value === "gqc-rxn-3c"
          ? [selected.basis ? tr("methodFixedBasis", {basis: selected.basis}) : "", tr("methodGqcRxn3cNote")].filter(Boolean).join(" ")
          : selected.basis ? tr("methodFixedBasis", {basis: selected.basis})
            : method.value === "harp" ? tr("methodHarpNote")
              : method.value === "wb97m-v" ? tr("methodWb97mvNote") : "";
  const switched = group && mode !== "invalid" && !filter && preferredMethod !== method.value
    ? tr("methodSwitched", {label: group.label}) : "";
  const filterHint = group && mode !== "invalid" && filter && preferredMethod !== method.value
    ? tr("methodFilterHint") : "";
  const methodDetail = byId("method-detail");
  methodDetail.dataset.error = String(mode === "invalid" || (!group && Boolean(filter)));
  methodDetail.textContent = mode === "invalid" || (!group && filter) ? explanation
    : group ? [reference || group.label, explanation, switched, filterHint].filter(Boolean).join(" · ") : "";
  byId("basis-controls").hidden = Boolean(selected?.basis) || isBuiltinBasisMethod(method.value);
  if (minimalBasisWarningEl) {
    const showMinimalWarn = Boolean(
      !isBuiltinBasisMethod(method.value) && !selected?.basis && basis.value && isMinimalBasis(basis.value),
    );
    minimalBasisWarningEl.hidden = !showMinimalWarn;
  }
  showBasisStatus();
  renderMlipControls();
  renderPreFlightDiagnostics();
  buttons();
}

function usesExternalBasis() { return isExternalBasisChoice(basis.value, bases); }

function pickedBasis() { return basis.value === "local-bse" ? customBasis : parsedPresets.get(basis.value); }

/** The presets are same-origin; the custom file itself is never sent to the server. */
async function showBasisStatus() {
  const choice = basis.value, external = usesExternalBasis();
  const detail = byId("basis-detail");
  byId("basis-representation-control").hidden = !external;
  detail.hidden = !external;
  if (!external) return;
  if (extraBases.has(choice) && !parsedPresets.has(choice) && basisError?.choice !== choice) {
    if (loadingPresets.has(choice)) {
      await loadingPresets.get(choice);
      return;
    }
    detail.textContent = tr("basisLoading");
    const loadPromise = (async () => {
      try {
        const response = await fetch(new URL(`./basis-data/${choice}.json`, import.meta.url));
        if (!response.ok) {
          basisError = {choice, key: "basisPresetFailed"};
        } else {
          const rawText = await response.text();
          presetRawTexts.set(choice, rawText);
          parsedPresets.set(choice, parseBasis(rawText));
        }
      } catch (error) { basisError = {choice, message: error.message}; }
      loadingPresets.delete(choice);
      if (basis.value === choice) { showBasisStatus(); buttons(); }
    })();
    loadingPresets.set(choice, loadPromise);
    await loadPromise;
    return;
  }
  const data = pickedBasis();
  const hasError = Boolean(basisError?.choice === choice && !data);
  retryBasis.hidden = !hasError;
  detail.dataset.error = hasError;
  if (data) {
    const rep = inferBasisRepresentation(data, model?.numbers ?? [], basisRepresentation.value);
    const repLabel = rep === "spherical" ? tr("basisRepSpherical")
      : rep === "cartesian" ? tr("basisRepCartesian") : tr("basisRepSelect");
    const coverage = choice === "local-bse"
      ? tr("basisCoverageLocal", {count: data.elements.size})
      : tr("basisCoveragePreset");
    detail.textContent = tr("basisDetail", {version: data.version, coverage, rep: repLabel});
  } else {
    detail.textContent = hasError ? (basisError.key ? tr(basisError.key) : basisError.message) : tr("basisLoading");
  }
}

function syncAccuracyPresetPills() {
  syncRadioGroup(accuracyPresetButtons, btn => btn.dataset.accuracyPreset === activeAccuracyPreset);
}

function renderAccuracyPresetMessages(resolved) {
  const showSummary = Boolean(resolved?.summaryText);
  accuracyPresetSummary.hidden = !showSummary;
  accuracyPresetSummary.textContent = resolved?.summaryText ?? "";
  const showNote = Boolean(resolved?.domainNote);
  accuracyPresetNote.hidden = !showNote;
  accuracyPresetNote.textContent = resolved?.domainNote ?? "";
  const showWarning = Boolean(resolved?.sizeWarning);
  accuracyPresetWarning.hidden = !showWarning;
  accuracyPresetWarning.textContent = resolved?.sizeWarning ?? "";
}

function syncMethodDrawer() {
  if (!methodAdvancedDrawer || !presetConfigToggle) return;
  const isCustom = activeAccuracyPreset === "custom";
  presetConfigToggle.hidden = isCustom;
  const showDrawer = isCustom || methodDrawerExpanded;
  methodAdvancedDrawer.hidden = !showDrawer;
  presetConfigToggle.setAttribute("aria-expanded", String(showDrawer));
  presetConfigToggle.textContent = tr(showDrawer ? "presetConfigCollapse" : "presetConfigExpand");
}

function setCustomAccuracyPreset() {
  if (applyingAccuracyPreset || activeAccuracyPreset === "custom") return;
  activeAccuracyPreset = "custom";
  methodDrawerExpanded = true;
  syncAccuracyPresetPills();
  renderAccuracyPresetMessages(null);
  syncMethodDrawer();
}

/** Apply a transparent accuracy preset tier without hiding underlying controls.
 * Re-evaluates automatically when molecule, charge, spin, or backend changes. */
function applyAccuracyPreset(presetId, {persist = false, collapseDrawer = false} = {}) {
  const normalized = ACCURACY_PRESET_ORDER.includes(presetId) ? presetId : "custom";
  activeAccuracyPreset = normalized;
  if (normalized === "custom") methodDrawerExpanded = true;
  else if (collapseDrawer) methodDrawerExpanded = false;
  syncAccuracyPresetPills();
  syncMethodDrawer();
  if (normalized === "custom") {
    renderAccuracyPresetMessages(null);
    if (persist) persistSession();
    return;
  }
  const resolved = resolveAccuracyPreset({
    presetId: normalized,
    numbers: model?.numbers ?? [],
    charge: Number(charge.value) || 0,
    multiplicity: Number(multiplicity.value) || 1,
    task: "optimize",
    computeBackend: backendMode,
    catalog,
    bases,
    lang: currentLang,
    cachedMlipId: activeCachedMlipId(),
    preOptEngine: useMlipPreOpt?.checked !== false ? "auto" : "xtb",
  });
  applyingAccuracyPreset = true;
  try {
    if (resolved.method) {
      preferredMethod = resolved.method;
      if (methodFilter.value.trim()) methodFilter.value = "";
    }
    if (resolved.grid !== null && resolved.grid !== undefined) {
      grid.value = String(resolved.grid);
    }
    optForceTol.value = resolved.optForceTol ? String(resolved.optForceTol) : "";
    useXtbPreOpt.checked = Boolean(resolved.useXtbPreOpt);
    scfDfUserOverride = resolved.dfMode && resolved.dfMode !== "none";
    auxBasisUserOverride = false;
    if (resolved.basis) {
      defaultBasis = resolved.basis;
      basisError = undefined;
      basisRepresentation.value = "";
    }
    lastMenuKey = undefined;
    syncMethod();
    if (resolved.method && method.querySelector(`option[value="${CSS.escape(resolved.method)}"]`)) {
      method.value = resolved.method;
      clearReactionMethodUserSelection();
    }
    if (resolved.basis && basis.querySelector(`option[value="${CSS.escape(resolved.basis)}"]`)) {
      basis.value = resolved.basis;
    }
    useScfDf.checked = Boolean(resolved.dfMode && resolved.dfMode !== "none");
    if (resolved.auxBasis && auxiliaryBasis.querySelector(`option[value="${CSS.escape(resolved.auxBasis)}"]`)) {
      auxiliaryBasis.value = resolved.auxBasis;
    }
    syncMethod();
    if (vibrationToggle.checked) maybeAutoUpgradeVibGrid();
  } finally {
    applyingAccuracyPreset = false;
  }
  renderAccuracyPresetMessages(resolved);
  if (persist) persistSession();
}

/** Source both runnable choices and unavailable reasons from this Worker build. */
function loadCatalog(data) {
  const methodsList = Array.isArray(data.methods) ? data.methods : [];
  const existingNames = new Set(methodsList.map(entry => entry?.name));
  const mergedMethods = [
    ...methodsList,
    ...buildMlipCatalogEntries().filter(entry => !existingNames.has(entry.name)),
  ];
  catalog = groupMethods(mergedMethods);
  bases = data.bases.filter(name => !isAuxiliaryBasis(name));
  defaultBasis ??= bases.find(name => name.toLowerCase() === "def2-svp")
    ?? bases.find(name => name.toLowerCase() === "sto-3g")
    ?? bases[0];
  lastMenuKey = undefined;
  if (activeAccuracyPreset !== "custom") applyAccuracyPreset(activeAccuracyPreset);
  else syncMethod();
}

function setButtonLabel(button, text) {
  const label = button.querySelector(".btn-label");
  if (label) label.textContent = text;
  else button.textContent = text;
}

function syncRenderModeButton() {
  const activeMode = view.renderer();
  setButtonLabel(renderModeButton, activeMode === "webgl2" ? "WebGL2" : "2D");
  renderModeButton.disabled = !view.hasWebGL();
  renderModeButton.setAttribute("aria-pressed", String(activeMode === "webgl2"));
}

function buildEspOverlayMarkers() {
  if (!showEspExtrema || cube?.surfaceKind !== "esp" || !espAnalysis) return null;
  const markers = [];
  const topMin = espAnalysis.minima.slice(0, 6);
  const topMax = espAnalysis.maxima.slice(0, 6);
  topMin.forEach((m, idx) => {
    markers.push({
      position: m.position,
      kind: "min",
      global: idx === 0,
      label: idx < 2 ? `${m.valueKcal.toFixed(1)}` : "",
    });
  });
  topMax.forEach((m, idx) => {
    markers.push({
      position: m.position,
      kind: "max",
      global: idx === 0,
      label: idx < 2 ? `+${m.valueKcal.toFixed(1)}` : "",
    });
  });
  return markers.length ? markers : null;
}

const isCurrentCache = entry => Boolean(entry && resultJobId !== undefined && entry.jobId === resultJobId);

function currentOverlays() {
  const props = result?.properties;
  const scheme = chargeSchemeSelect?.value || "mulliken";
  const adv = isCurrentCache(cachedAdvCharges) ? cachedAdvCharges.data : null;
  let charges = null;
  if (colorByCharge && props) {
    if (scheme === "lowdin" && props.lowdinCharges?.length) charges = props.lowdinCharges;
    else if (scheme === "hirshfeld" && adv?.hirshfeld?.length) charges = adv.hirshfeld;
    else if (scheme === "adch" && adv?.adch?.length) charges = adv.adch;
    else if (scheme === "chelpg" && adv?.chelpg?.length) charges = adv.chelpg;
    else if (scheme === "resp" && adv?.resp?.length) charges = adv.resp;
    else charges = props.mullikenCharges;
  }
  const modes = result?.vibrations?.modes;
  const modeDisplacements = showModeArrows && modes?.length
    ? modes[Number(modePicker.value) || 0]?.displacements
    : null;
  const boPairs = isCurrentCache(cachedBondOrders)
    ? cachedBondOrders.data.pairs
    : (Array.isArray(props?.mayerBondOrders)
      ? props.mayerBondOrders.map(p => ({a: p.a, b: p.b, mayer: p.order, wiberg: p.order}))
      : null);
  const qtaimData = isCurrentCache(cachedQtaim) ? cachedQtaim.data : null;
  return {
    dipoleDebye: showDipoleArrow && props?.dipoleDebye ? props.dipoleDebye : null,
    charges,
    colorByCharge: Boolean(charges),
    modeDisplacements,
    espMarkers: buildEspOverlayMarkers(),
    showBondOrders: Boolean(showBondOrders3d && boPairs?.length),
    bondOrders: boPairs,
    bondOrderMetric: mwfnBoMetricSelect?.value || "mayer",
    showQtaim: Boolean(showQtaim3d && qtaimData?.criticalPoints?.length),
    qtaim: qtaimData,
  };
}

function renderTrajectoryBar(state) {
  if (!trajectoryBar) return;
  const visible = state.length > 1;
  trajectoryBar.hidden = !visible;
  if (!visible) return;
  trajSlider.max = String(state.length - 1);
  trajSlider.value = String(state.index);
  trajPlayButton.textContent = tr(state.playing ? "trajPause" : "trajPlay");
  trajPlayButton.setAttribute("aria-pressed", String(state.playing));
  if (Number.isFinite(state.deltaKcalMol)) {
    const sign = state.deltaKcalMol >= 0 ? "+" : "";
    trajReadout.textContent = tr("trajStepDelta", {
      step: state.index + 1,
      total: state.length,
      delta: `${sign}${state.deltaKcalMol.toFixed(2)}`,
    });
  } else {
    trajReadout.textContent = tr("trajStepReadout", {
      step: state.index + 1,
      total: state.length,
    });
  }
}

const trajectoryPlayer = createTrajectoryPlayer({
  onFrame(frame, state) {
    if (state.length <= 1) {
      trajectoryDisplayFrame = null;
      return;
    }
    stopVibration();
    trajectoryDisplayFrame = {numbers: state.numbers, coordinates: frame.coordinates};
    view.holdFit();
    draw();
  },
  onState(state) {
    renderTrajectoryBar(state);
  },
});

function clearTrajectory() {
  trajectoryDisplayFrame = null;
  trajectoryPlayer.clear();
}

function syncAnnotationControls() {
  if (model && pinnedAnnotations.length) {
    pinnedAnnotations = pinnedAnnotations.filter(atoms => computeAnnotation(model, atoms));
  } else if (!model) {
    pinnedAnnotations = [];
  }
  view.setAnnotations(pinnedAnnotations);
  if (pinAnnotationButton) {
    const canPin = Boolean(model && selection.length >= 2 && selection.length <= 4 && computeAnnotation(model, selection));
    pinAnnotationButton.hidden = !canPin;
  }
  if (clearAnnotationsButton) {
    clearAnnotationsButton.hidden = pinnedAnnotations.length === 0;
    if (pinnedAnnotations.length > 0) {
      clearAnnotationsButton.textContent = tr("clearAnnotationsCount", {count: pinnedAnnotations.length});
    }
  }
}

function draw() {
  // Keep the final forces in the report, but leave the optimized geometry uncluttered.
  const forceVectors = result?.optimized || trajectoryDisplayFrame ? undefined : result?.forces;
  const overlays = currentOverlays();
  if (vibrationFrame) {
    view.set(vibrationFrame, undefined, undefined, [], null, {
      ...overlays,
      dipoleDebye: null,
    });
    byId("view-tag").textContent = tr("viewTagVibration", {mode: modePicker.selectedOptions[0].textContent});
    return;
  }
  const activeModel = trajectoryDisplayFrame ?? model;
  view.set(activeModel, forceVectors, surface, selection, surfaceMesh, overlays);
  const surfaceTag = cube?.surfaceKind === "esp" ? tr("viewTagEsp")
    : cube?.surfaceKind === "density" ? tr("viewTagDensity")
    : cube?.surfaceKind === "spin" ? tr("viewTagSpinDensity")
    : cube?.surfaceKind === "nci" ? tr("viewTagNci")
    : cube?.surfaceKind === "igmh" ? tr("viewTagIgmh")
    : cube?.surfaceKind === "dual" ? tr("viewTagDualDesc")
    : cube?.orbital?.label ?? (cube?.example ? tr("viewTagSampleOrbital")
      : view.renderer() === "webgl2" ? tr("viewTagCube3d") : tr("viewTagCubePoints"));
  const styleTag = view.style() === "stick" ? tr("viewTagStick")
    : view.style() === "cpk" ? tr("viewTagCpk") : "BALL & STICK";
  byId("view-tag").textContent = cube ? surfaceTag
    : forceVectors ? `${styleTag} · FORCE VECTORS` : styleTag;
}

/** Stop the preview without applying displaced coordinates to the editor. */
function stopVibration() {
  if (!vibrationFrame) return;
  cancelAnimationFrame(vibrationRequest);
  vibrationFrame = undefined;
  vibrationPlayer.textContent = tr("playVibration");
  vibrationPlayer.setAttribute("aria-pressed", "false");
  editorMode();
}

/** Animate an exaggerated signed mode; playback speed is not physical. */
function playVibration() {
  if (vibrationFrame) { stopVibration(); return; }
  if (!result?.vibrations?.modes.length) return;
  trajectoryPlayer.pause();
  selectCube(null);
  const {numbers, coordinates, vibrations} = result;
  vibrationFrame = {numbers, coordinates: coordinates.slice()};
  view.holdFit();
  view.setMode("rotate");
  byId("view-help").textContent = tr("viewHelpVibration");
  vibrationPlayer.textContent = tr("stopVibration");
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

function detectAutoSymmetryNumber() {
  const backendSigma = Number(result?.vibrations?.thermo?.symmetryNumber);
  const pgInfo = result?.numbers?.length && result?.coordinates?.length
    ? detectPointGroup(result.numbers, result.coordinates)
    : null;
  const pgLabel = pgInfo?.pointGroup ?? "C1";
  const pgSigma = Number.isInteger(pgInfo?.symmetryNumber) && pgInfo.symmetryNumber >= 1
    ? pgInfo.symmetryNumber
    : rotationalSymmetryNumber(pgLabel);
  // Prefer an explicitly detected > 1 backend symmetry number; otherwise derive σ
  // from the detected molecular point group so symmetric molecules (e.g. H2O C2v σ=2,
  // CH4 Td σ=12, C6H6 D6h σ=12) never fall back to σ=1.
  const sigma = Number.isInteger(backendSigma) && backendSigma > 1
    ? backendSigma
    : Math.max(1, Math.round(Number(pgSigma) || 1));
  return {sigma, pointGroup: pgLabel};
}

function readThermoOptions(defaultTempK, autoSigma = null) {
  const mode = ["rrho", "grimme", "truhlar"].includes(thermoConfig.mode) ? thermoConfig.mode : "rrho";
  const cutoffCm1 = Number.isFinite(thermoConfig.cutoffCm1) && thermoConfig.cutoffCm1 > 0
    ? Math.min(1000, Math.max(1, thermoConfig.cutoffCm1)) : 100;
  const scaleFactor = Number.isFinite(thermoConfig.scaleFactor) && thermoConfig.scaleFactor > 0
    ? Math.min(1.5, Math.max(0.5, thermoConfig.scaleFactor)) : 1.0;
  const standardState = thermoConfig.standardState === "sol1M" ? "sol1M" : "gas1atm";
  const temperatureK = Number.isFinite(defaultTempK) && defaultTempK > 0 ? defaultTempK : 298.15;
  const resolvedAuto = Number.isInteger(autoSigma) && autoSigma >= 1
    ? autoSigma
    : detectAutoSymmetryNumber().sigma;
  const symmetryNumber = thermoConfig.sigmaMode === "manual"
    ? Math.min(60, Math.max(1, Math.round(Number(thermoConfig.sigmaManual) || 1)))
    : resolvedAuto;
  return {mode, cutoffCm1, scaleFactor, standardState, temperatureK, symmetryNumber};
}

function thermoInputFromResult() {
  const vibrations = result?.vibrations;
  if (!vibrations?.modes?.length || !result?.numbers?.length || !result?.coordinates?.length) return null;
  const {sigma} = detectAutoSymmetryNumber();
  return {
    frequenciesCm1: vibrations.modes.map(m => m.frequencyCm1),
    numbers: result.numbers,
    coordinates: result.coordinates,
    multiplicity: result.multiplicity ?? 1,
    energyEh: result.energy,
    symmetryNumber: sigma,
  };
}

/** Return a shallow snapshot of `result` whose thermochemistry reflects active UI controls
 * (including manual rotational symmetry number σ, QRRHO mode, scale factor, and std state). */
function resultSnapshotWithActiveThermo(res) {
  if (!res || res !== result) return res;
  const vibrations = res.vibrations;
  if (!vibrations || (!vibrations.thermo && !vibrations.stationary)) return res;
  const input = thermoInputFromResult();
  if (!input) return res;
  const {sigma: autoSigma} = detectAutoSymmetryNumber();
  const opts = readThermoOptions(vibrations.temperatureK, autoSigma);
  const computed = computeThermochemistry(input, opts);
  if (!computed) return res;
  return {
    ...res,
    vibrations: {
      ...vibrations,
      thermo: {
        ...(vibrations.thermo ?? {}),
        zpeKJMol: computed.zpeKJMol,
        enthalpyCorrectionKJMol: computed.enthalpyCorrectionKJMol,
        gibbsCorrectionKJMol: computed.gibbsCorrectionKJMol,
        symmetryNumber: computed.symmetryNumber,
      },
    },
  };
}

function refreshVibrationModePickerLabels() {
  const modes = result?.vibrations?.modes;
  if (!modes?.length || modePicker.options.length !== modes.length) return;
  const scale = readThermoOptions().scaleFactor;
  const scaled = scaleVibrationalModes(modes, scale);
  scaled.forEach(({frequencyCm1, irIntensityKmMol}, index) => {
    const irPart = Number.isFinite(irIntensityKmMol) ? ` (${irIntensityKmMol.toFixed(1)} km/mol)` : "";
    modePicker.options[index].textContent =
      `${index + 1} · ${Math.abs(frequencyCm1).toFixed(2)}${frequencyCm1 < 0 ? "i" : ""} cm⁻¹${irPart}`;
  });
}

function renderThermoSweepTable(input, opts) {
  if (!thermoSweepTable) return;
  lastThermoSweepRows = [];
  if (!input) {
    thermoSweepTable.hidden = true;
    thermoSweepTable.replaceChildren();
    return;
  }
  const temps = parseTemperatureList(thermoConfig.tempsText);
  if (!temps.includes(opts.temperatureK)) temps.unshift(opts.temperatureK);
  const uniqueTemps = [...new Set(temps)].sort((a, b) => a - b);
  const rows = computeTemperatureSweep(input, uniqueTemps, opts);
  lastThermoSweepRows = rows;
  if (!rows.length) {
    thermoSweepTable.hidden = true;
    thermoSweepTable.replaceChildren();
    return;
  }
  const table = document.createElement("table");
  table.createCaption().textContent = tr("thermoSweepCaption");
  const head = table.createTHead().insertRow();
  for (const label of [
    tr("thermoColT"),
    tr("thermoColZpe"),
    tr("thermoColHcorr"),
    tr("thermoColGcorr"),
    tr("thermoColS"),
    tr("thermoColCv"),
    tr("thermoColH"),
    tr("thermoColG"),
  ]) {
    const th = document.createElement("th");
    th.scope = "col";
    th.textContent = label;
    head.append(th);
  }
  const body = table.createTBody();
  for (const r of rows) {
    const trEl = body.insertRow();
    const cells = [
      r.temperatureK.toFixed(2),
      r.zpeKJMol.toFixed(3),
      r.enthalpyCorrectionKJMol.toFixed(3),
      r.gibbsCorrectionKJMol.toFixed(3),
      r.totalEntropyJMolK.toFixed(3),
      r.totalCvJMolK.toFixed(3),
      Number.isFinite(r.enthalpyEh) ? r.enthalpyEh.toFixed(6) : "—",
      Number.isFinite(r.gibbsEh) ? r.gibbsEh.toFixed(6) : "—",
    ];
    for (const c of cells) trEl.insertCell().textContent = c;
  }
  thermoSweepTable.replaceChildren(table);
  thermoSweepTable.hidden = false;
}

/** Update translated vibration summary, thermochemistry, and button text without resetting playback or selection. */
function renderVibrationLabels() {
  const vibrations = result?.vibrations, error = result?.vibrationError;
  const hint = byId("vibration-status"), thermoOutput = byId("vibration-thermo");
  vibrationPlayer.textContent = tr(vibrationFrame ? "stopVibration" : "playVibration");
  hint.dataset.error = Boolean(error);
  if (!vibrations) {
    hint.textContent = error ? tr("vibFailed", {error}) : "";
    if (thermoControlsBox) thermoControlsBox.hidden = true;
    if (thermoSweepTable) { thermoSweepTable.hidden = true; thermoSweepTable.replaceChildren(); }
    return;
  }
  const {modes, thermo, temperatureK, asymmetry, stationary, maxForceEhBohr, forceToleranceEhBohr} = vibrations;
  hint.textContent = tr("vibSummary", {modes: modes.length, temp: temperatureK, asym: asymmetry.toExponential(1)}) +
    (!stationary ? tr("vibNonStationary", {maxForce: maxForceEhBohr.toExponential(2), tol: forceToleranceEhBohr.toExponential(2)}) :
      thermo ? "" : tr("vibNoThermo")) +
    (modes.length ? tr("vibDisplayNote") : "");
  const input = thermoInputFromResult();
  const canComputeThermo = Boolean(input && (thermo || stationary));
  if (thermoControlsBox) thermoControlsBox.hidden = !canComputeThermo;
  if (thermoCutoffInput) thermoCutoffInput.disabled = thermoConfig.mode === "rrho";
  const {sigma: autoSigma, pointGroup: autoPg} = detectAutoSymmetryNumber();
  if (thermoSigmaModeSelect) {
    thermoSigmaModeSelect.value = thermoConfig.sigmaMode === "manual" ? "manual" : "auto";
    const autoOpt = thermoSigmaModeSelect.querySelector('option[value="auto"]');
    if (autoOpt) {
      autoOpt.textContent = tr("thermoSigmaAutoResolved", {pg: autoPg, sigma: autoSigma});
    }
  }
  if (thermoSigmaInput) {
    thermoSigmaInput.hidden = thermoConfig.sigmaMode !== "manual";
    if (document.activeElement !== thermoSigmaInput) {
      thermoSigmaInput.value = String(thermoConfig.sigmaManual || autoSigma);
    }
  }
  if (canComputeThermo) {
    const opts = readThermoOptions(temperatureK, autoSigma);
    const computed = computeThermochemistry(input, opts);
    if (computed) {
      const modelLabel = opts.mode === "grimme" ? tr("thermoModeGrimme")
        : opts.mode === "truhlar" ? tr("thermoModeTruhlar") : tr("thermoModeRrho");
      const stateLabel = opts.standardState === "sol1M" ? tr("thermoStdSol") : tr("thermoStdGas");
      const thermoLines = [
        tr("thermoVibHeader"),
        `${tr("thermoZpe")} ${computed.zpeKJMol.toFixed(5)} kJ/mol`,
        `${tr("thermoUvib")}${computed.internalKJMol.toFixed(5)} kJ/mol`,
        `${tr("thermoAvib")}${computed.helmholtzKJMol.toFixed(5)} kJ/mol`,
        `${tr("thermoSvib")}${computed.entropyJMolK.toFixed(5)} J/(mol·K)`,
        `${tr("thermoCvvib")}${computed.cvJMolK.toFixed(5)} J/(mol·K)`,
        "",
        tr("thermoCustomHeader", {
          model: modelLabel,
          temp: opts.temperatureK.toFixed(2),
          state: stateLabel,
          scale: opts.scaleFactor.toFixed(3),
          cutoff: opts.cutoffCm1.toFixed(0),
          sigma: computed.symmetryNumber,
        }),
        `${tr("thermoStotal")}${computed.totalEntropyJMolK.toFixed(5)} J/(mol·K)`,
        `${tr("thermoHcorr")}${computed.enthalpyCorrectionKJMol.toFixed(5)} kJ/mol   H = ${(result.energy + computed.enthalpyCorrectionKJMol / KJ_PER_EH).toFixed(8)} Eₕ`,
        `${tr("thermoGcorr")}${computed.gibbsCorrectionKJMol.toFixed(5)} kJ/mol   G = ${(result.energy + computed.gibbsCorrectionKJMol / KJ_PER_EH).toFixed(8)} Eₕ`,
      ];
      if (computed.concGibbsShiftKJMol > 0) {
        thermoLines.push(tr("thermoStdStateDelta", {
          delta: (computed.concGibbsShiftKJMol * KCAL_PER_KJ).toFixed(3),
        }));
      }
      thermoOutput.textContent = thermoLines.join("\n");
      thermoOutput.hidden = false;
      renderThermoSweepTable(input, opts);
      return;
    }
  }
  thermoOutput.hidden = !thermo;
  renderThermoSweepTable(null, {});
}

/** Render clickable vibrational / broadened IR spectrum inside vibration panel. */
function renderVibrationSpectrum() {
  const container = byId("vibration-spectrum");
  const modes = result?.vibrations?.modes;
  if (!modes?.length) {
    container.hidden = true;
    container.innerHTML = "";
    if (vibrationIrNoteEl) { vibrationIrNoteEl.hidden = true; vibrationIrNoteEl.textContent = ""; }
    return;
  }
  const scaledModes = scaleVibrationalModes(modes, readThermoOptions().scaleFactor);
  const activeIndex = Number(modePicker.value) || 0;
  const hasIr = scaledModes.some(m => Number.isFinite(m.irIntensityKmMol));
  const hasRaman = scaledModes.some(m => Number.isFinite(m.ramanActivityAng4Amu));
  const canRaman = Boolean(!result?.remoteBackend && result?.orbitals?.channels?.length === 1 && result?.orbitals?.canSample && modes.length > 0);
  if (ramanControlsEl) ramanControlsEl.hidden = !canRaman && !hasRaman;
  if (vibSpectrumModeSelect) vibSpectrumModeSelect.hidden = !hasRaman;
  const showRaman = Boolean(hasRaman && vibSpectrumModeSelect?.value === "raman");
  if (irDisplayControls) irDisplayControls.hidden = showRaman || !hasIr;
  container.innerHTML = showRaman
    ? renderRamanSvg(scaledModes, activeIndex, {fwhm: irFwhm})
    : renderSpectrumSvg(scaledModes, activeIndex, {
      spectrumAria: tr("spectrumAria"),
      freqOnlyLabel: tr("vibFreqOnlyTitle"),
      freqOnlyAria: tr("vibFreqOnlyTitle"),
      fwhm: irFwhm,
      transmittance: irTransmittance,
      irAxisLabel: tr(irTransmittance ? "irAxisTransmittance" : "irAxisAbsorbance"),
    });
  container.hidden = false;
  if (vibrationIrNoteEl) {
    const showNoIrNote = !showRaman && !hasIr;
    vibrationIrNoteEl.hidden = !showNoIrNote;
    vibrationIrNoteEl.textContent = showNoIrNote ? tr("vibNoIrIntensityNote") : "";
  }
  container.querySelectorAll("[data-mode-index]").forEach(node => {
    const pick = () => {
      modePicker.value = node.dataset.modeIndex;
      renderVibrationSpectrum();
      if (!vibrationFrame) playVibration();
      else draw();
    };
    node.addEventListener("click", pick);
    node.addEventListener("keydown", event => {
      if (event.key === "Enter" || event.key === " ") { event.preventDefault(); pick(); }
    });
  });
}

/** Keep modes visible when an unstable spectrum precludes thermochemistry. */
function showVibrations() {
  stopVibration();
  const vibrations = result?.vibrations, error = result?.vibrationError;
  byId("vibration-results").hidden = !vibrations && !error;
  byId("vibration-controls").hidden = !vibrations?.modes.length;
  byId("vibration-thermo").hidden = !vibrations?.thermo;
  modePicker.replaceChildren();
  if (vibrations) {
    const scaled = scaleVibrationalModes(vibrations.modes, readThermoOptions().scaleFactor);
    scaled.forEach(({frequencyCm1, irIntensityKmMol}, index) => {
      const irPart = Number.isFinite(irIntensityKmMol) ? ` (${irIntensityKmMol.toFixed(1)} km/mol)` : "";
      modePicker.add(new Option(
        `${index + 1} · ${Math.abs(frequencyCm1).toFixed(2)}${frequencyCm1 < 0 ? "i" : ""} cm⁻¹${irPart}`,
        index,
      ));
    });
  }
  renderVibrationSpectrum();
  renderVibrationLabels();
}

/** Refresh orbital table captions, headers, and status text in place without disturbing sampling or cube state. */
function refreshOrbitalLabels() {
  if (orbitalStatusSpec) setOrbitalStatus(orbitalStatusSpec);
  const spectrum = result?.orbitals;
  if (!spectrum) return;
  const headers = [tr("orbitalColMo"), tr("orbitalColOcc"), tr("orbitalColEh"), tr("orbitalColEv")];
  byId("orbital-tables").querySelectorAll("table").forEach((table, spin) => {
    const spinLabel = spectrum.channels.length === 1 ? "" : ["α", "β"][spin];
    if (table.caption) {
      table.caption.textContent = spinLabel ? tr("orbitalSpinCaption", {spin: spinLabel}) : tr("orbitalSharedCaption");
    }
    table.querySelectorAll("thead th").forEach((cell, idx) => {
      if (headers[idx] !== undefined) cell.textContent = headers[idx];
    });
  });
}

function defaultMoSelection() {
  const spectrum = result?.orbitals;
  if (!spectrum?.channels?.length) return null;
  const ch = spectrum.channels[0];
  const homo = Math.max(0, Math.min((ch.occupied || 1) - 1, (ch.energies?.length || 1) - 1));
  const spinLabel = spectrum.channels.length === 1 ? "" : "α · ";
  const suffix = ch.occupied > 0 && homo === ch.occupied - 1 ? " · HOMO" : "";
  return {spin: 0, index: homo, label: `${spinLabel}MO ${homo + 1}${suffix}`};
}

function activeOrbitalBasis() {
  return cachedOrbitalBasis && resultJobId !== undefined && cachedOrbitalBasis.jobId === resultJobId
    ? cachedOrbitalBasis.basis
    : null;
}

function renderMoComposition() {
  if (!moCompositionBox) return;
  const basis = activeOrbitalBasis();
  if (!basis || !result?.numbers?.length) {
    moCompositionBox.hidden = true;
    moCompositionBox.replaceChildren();
    return;
  }
  const sel = selectedMoForComp ?? defaultMoSelection();
  if (!sel) {
    moCompositionBox.hidden = true;
    moCompositionBox.replaceChildren();
    return;
  }
  const comp = computeMoComposition(basis, result.numbers, {spin: sel.spin, moIndex: sel.index});
  if (!comp) {
    moCompositionBox.hidden = true;
    moCompositionBox.replaceChildren();
    return;
  }
  const head = document.createElement("div");
  head.className = "mo-comp-head";
  const title = document.createElement("span");
  title.className = "mo-comp-title";
  title.textContent = tr("moCompTitle", {label: sel.label});
  const note = document.createElement("span");
  note.className = "mo-comp-note";
  note.textContent = tr(comp.method === "mulliken" ? "moCompMethodNoteMulliken" : "moCompMethodNote");
  head.append(title, note);

  const shells = document.createElement("div");
  shells.className = "mo-shell-chips";
  const shellCaption = document.createElement("span");
  shellCaption.className = "mo-comp-note";
  shellCaption.textContent = `${tr("moCompShellLabel")}:`;
  shells.append(shellCaption);
  for (const shellName of ["s", "p", "d", "f"]) {
    const pct = comp.byShell?.[shellName] ?? 0;
    if (Math.abs(pct) < 0.05) continue;
    const chip = document.createElement("span");
    chip.className = "mo-shell-chip";
    chip.textContent = `${shellName} ${pct.toFixed(2)}%`;
    shells.append(chip);
  }

  const bars = document.createElement("div");
  bars.className = "mo-atom-bars";
  for (const atom of comp.byAtom.slice(0, 12)) {
    if (Math.abs(atom.percent) < 0.1) continue;
    const row = document.createElement("div");
    row.className = "mo-atom-row";
    const lbl = document.createElement("span");
    const topSub = ["s", "p", "d", "f"]
      .filter(s => Math.abs(atom.byShell?.[s] ?? 0) >= 0.5)
      .map(s => `${s} ${atom.byShell[s].toFixed(1)}%`)
      .join(", ");
    lbl.textContent = `${atom.symbol}${atom.atomIndex + 1}`;
    if (topSub) lbl.title = topSub;
    const track = document.createElement("div");
    track.className = "mo-atom-track";
    const fill = document.createElement("div");
    fill.className = "mo-atom-fill";
    fill.style.width = `${Math.min(100, Math.max(0, atom.percent)).toFixed(1)}%`;
    track.append(fill);
    const pct = document.createElement("span");
    pct.style.textAlign = "right";
    pct.textContent = `${atom.percent.toFixed(2)}%`;
    row.append(lbl, track, pct);
    bars.append(row);
  }
  const nodes = [head, shells, bars];
  if (Array.isArray(comp.byBasisShell) && comp.byBasisShell.length) {
    const details = document.createElement("details");
    details.className = "mo-shell-details";
    const summary = document.createElement("summary");
    summary.textContent = tr("moCompBasisShellSummary");
    const tbl = document.createElement("table");
    const thead = tbl.createTHead().insertRow();
    for (const h of [tr("moCompColShell"), tr("moCompColType"), tr("moCompColAtom"), tr("moCompColPct")]) {
      const th = document.createElement("th");
      th.scope = "col";
      th.textContent = h;
      thead.append(th);
    }
    const tbody = tbl.createTBody();
    for (const sh of comp.byBasisShell.slice(0, 24)) {
      const r = tbody.insertRow();
      r.insertCell().textContent = String(sh.shellIndex);
      r.insertCell().textContent = sh.shell.toUpperCase();
      r.insertCell().textContent = sh.label;
      r.insertCell().textContent = `${sh.percent.toFixed(2)}%`;
    }
    details.append(summary, tbl);
    nodes.push(details);
  }
  moCompositionBox.replaceChildren(...nodes);
  moCompositionBox.hidden = false;
}

function renderDosSpectrum() {
  if (!dosBox || !dosChart) return;
  const spectrum = result?.orbitals;
  if (!spectrum?.channels?.length) {
    dosBox.hidden = true;
    dosChart.innerHTML = "";
    return;
  }
  const basis = activeOrbitalBasis();
  const dos = computeDosCurves(basis ?? spectrum, result?.numbers, {
    fwhmEv: dosFwhm,
    lineShape: dosShape,
  });
  if (!dos) {
    dosBox.hidden = true;
    dosChart.innerHTML = "";
    return;
  }
  dosChart.innerHTML = renderDosSvg(dos, {
    dosAria: tr("dosAria"),
    xAxisLabel: tr("dosAxisEnergy"),
    tdosLabel: tr("dosTotalLabel"),
    gapPrefix: tr("dosGapLabel"),
  });
  dosBox.hidden = false;
}

function syncMoldenExportButton() {
  if (!exportMoldenButton) return;
  const hasBasis = Boolean(activeOrbitalBasis() && result?.numbers?.length);
  exportMoldenButton.hidden = !hasBasis;
}

function requestOrbitalBasisForCurrentJob() {
  if (!ready || active || !result?.orbitals?.canSample || result?.remoteBackend || resultJobId === undefined) return;
  if (activeOrbitalBasis()) {
    syncMoldenExportButton();
    renderMoComposition();
    renderDosSpectrum();
    return;
  }
  pendingOrbitalBasis = {id: ++nextId, jobId: resultJobId};
  worker.postMessage({type: "orbital-basis", id: pendingOrbitalBasis.id, jobId: resultJobId});
}

function showOrbitals() {
  pendingOrbital = undefined;
  selectedMoForComp = null;
  if (cube?.orbital) selectCube(null);
  const spectrum = result?.orbitals, tables = byId("orbital-tables");
  tables.replaceChildren(); tables.removeAttribute("aria-busy");
  byId("orbital-results").hidden = !result;
  setOrbitalStatus({key: !spectrum ? "orbitalNone" : spectrum.canSample ? "orbitalClickHint" : "orbitalNoSample"});
  syncMoldenExportButton();
  renderMoComposition();
  renderDosSpectrum();
  if (!spectrum) return;
  const evPerHartree = 27.211386245988;
  spectrum.channels.forEach((channel, spin) => {
    const spinLabel = spectrum.channels.length === 1 ? "" : ["α", "β"][spin];
    const table = document.createElement("table");
    table.createCaption().textContent = spinLabel ? tr("orbitalSpinCaption", {spin: spinLabel}) : tr("orbitalSharedCaption");
    const header = table.createTHead().insertRow();
    for (const name of [tr("orbitalColMo"), tr("orbitalColOcc"), tr("orbitalColEh"), tr("orbitalColEv")]) {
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
  selectedMoForComp = {spin, index, label};
  renderMoComposition();
  if (pendingOrbital || !ready || active || !result?.orbitals?.canSample) return;
  if (cube?.surfaceKind) slider.value = "16";
  pendingOrbital = {id: ++nextId, button, label, spin, index};
  byId("orbital-tables").setAttribute("aria-busy", "true");
  setOrbitalStatus({key: "orbitalSampling", vars: {label}});
  worker.postMessage({type: "orbital", id: pendingOrbital.id, jobId: resultJobId, spin, index});
}

function renderConvergence() {
  const box = byId("convergence-chart");
  if (!result) {
    box.hidden = true;
    box.innerHTML = "";
    return;
  }
  const svg = renderConvergenceSvg(result, {
    energy: tr("chartEnergyLabel"),
    maxForce: tr("chartMaxForceLabel"),
    densityRms: tr("chartDensityRmsLabel"),
    optSteps: tr("chartOptStepsLabel"),
    scfCycles: tr("chartScfCyclesLabel"),
  });
  box.innerHTML = svg;
  box.hidden = !svg;
}

function renderHistory() {
  const panel = byId("history-results");
  const container = byId("history-table");
  byId("history-summary").textContent = tr("historySummary", {count: runHistory.length});
  panel.hidden = !runHistory.length;
  container.replaceChildren();
  syncResultTabBadges();
  if (!runHistory.length) return;
  const unitSpec = ENERGY_UNITS[selectedUnit] ?? ENERGY_UNITS.eh;
  const minEnergy = Math.min(...runHistory.map(row => row.energy));
  const table = document.createElement("table");
  const head = table.createTHead().insertRow();
  for (const label of [
    tr("historyColMethod"),
    tr("historyColSpin"),
    tr("historyColEnergy", {unit: unitSpec.symbol}),
    tr("historyColDelta"),
    tr("historyColGap"),
    tr("historyColTime"),
  ]) {
    const th = document.createElement("th");
    th.scope = "col";
    th.textContent = label;
    head.append(th);
  }
  const body = table.createTBody();
  for (const entry of runHistory) {
    const row = body.insertRow();
    const deltaKcal = (entry.energy - minEnergy) * ENERGY_UNITS.kcal.factor;
    const cells = [
      `${formatReferenceName(entry.method)} / ${entry.basis ?? tr("basisBuiltin")}`,
      `${entry.charge} / ${entry.multiplicity}`,
      formatEnergy(entry.energy, selectedUnit),
      deltaKcal.toFixed(2),
      entry.gapEv !== null ? entry.gapEv.toFixed(2) : "—",
      entry.wasmSeconds.toFixed(2),
    ];
    for (const text of cells) row.insertCell().textContent = text;
  }
  container.append(table);
}

let lastPhaseProfileResultRef = null;

function formatPhaseSummaryMs(ms) {
  const value = Number.isFinite(ms) ? Math.max(0, ms) : 0;
  if (value >= 100) return `${(value / 1000).toFixed(1)}s`;
  if (value > 0 && value < 0.5) return "<1ms";
  return `${Math.round(value)}ms`;
}

function formatPhaseDetailMs(ms) {
  const value = Number.isFinite(ms) ? Math.max(0, ms) : 0;
  if (value >= 1000) return `${(value / 1000).toFixed(2)} s`;
  if (value > 0 && value < 0.5) return "<1 ms";
  return `${Math.round(value)} ms`;
}

function ensurePhaseProfileDetails() {
  let details = byId("phase-profile-details");
  if (details) return details;
  const metricsEl = byId("metrics");
  if (!metricsEl?.parentElement) return null;
  details = document.createElement("details");
  details.id = "phase-profile-details";
  details.className = "phase-profile-details";
  details.hidden = true;
  const anchor = solvationNote && solvationNote.parentElement === metricsEl.parentElement
    ? solvationNote
    : metricsEl;
  anchor.insertAdjacentElement("afterend", details);
  return details;
}

/**
 * Render a compact, collapsed-by-default performance & WebGPU diagnostic breakdown
 * directly beneath the overview metrics whenever timing or WebGPU telemetry is present.
 * Uses pure DOM creation (textContent only) and preserves open state on language toggle.
 */
function renderPhaseProfile() {
  const details = ensurePhaseProfileDetails();
  if (!details) return;
  const diag = result?.diagnostics;
  const prof = diag?.phaseProfile ?? null;
  const num = v => (Number.isFinite(Number(v)) ? Math.max(0, Number(v)) : 0);
  const intNum = v => Math.round(num(v));

  const prepMs = num(prof?.prepMs);
  const rijPrepMs = num(prof?.rijPrepMs);
  const rijGpuPrepMs = num(prof?.rijGpuPrepMs);
  const rijBuildMs = num(prof?.rijBuildMs);
  const rijCalls = intNum(prof?.rijCalls);
  const rijGpuCalls = intNum(prof?.rijGpuCalls);
  const rijNbf = intNum(prof?.rijNbf);
  const rijNaux = intNum(prof?.rijNaux);
  const xcTotalMs = num(prof?.xcTotalMs);
  const xcCalls = intNum(prof?.xcCalls);
  const eigMs = num(prof?.eigMs);
  const eigCalls = intNum(prof?.eigCalls);
  const gemmMs = num(prof?.gemmMs);
  const gemmCalls = intNum(prof?.gemmCalls);

  const webgpuXcCalls = intNum(diag?.webgpuXcCalls);
  const webgpuXcSeconds = num(diag?.webgpuXcSeconds);
  const webgpuXcProposalCalls = intNum(diag?.webgpuXcProposalCalls);
  const webgpuXcDsAnchorCalls = intNum(diag?.webgpuXcDsAnchorCalls);
  const webgpuXcDeltaPolishCalls = intNum(diag?.webgpuXcDeltaPolishCalls);
  const webgpuXcCpuFallbackCalls = intNum(diag?.webgpuXcCpuFallbackCalls);
  const webgpuXcMode = typeof diag?.webgpuXcMode === "string" ? diag.webgpuXcMode.trim() : "";

  const hasPhaseData = Boolean(
    prof && (
      prepMs > 0 || rijPrepMs > 0 || rijGpuPrepMs > 0 || rijBuildMs > 0 || rijCalls > 0 ||
      xcTotalMs > 0 || xcCalls > 0 || eigMs > 0 || eigCalls > 0 || gemmMs > 0 || gemmCalls > 0
    )
  );
  const hasWebGpuTelemetry = webgpuXcCalls > 0 || webgpuXcCpuFallbackCalls > 0;

  if (!result || (!hasPhaseData && !hasWebGpuTelemetry)) {
    details.hidden = true;
    details.open = false;
    details.replaceChildren();
    lastPhaseProfileResultRef = null;
    return;
  }

  const preserveOpen = result === lastPhaseProfileResultRef;
  const wasOpen = preserveOpen ? details.open : false;
  lastPhaseProfileResultRef = result;

  const summaryParts = [tr("phaseProfileSummaryTitle")];
  const xcEffectiveMs = xcTotalMs > 0 ? xcTotalMs : (webgpuXcSeconds > 0 ? webgpuXcSeconds * 1000 : 0);

  if (rijCalls > 0 || rijBuildMs > 0 || rijGpuPrepMs > 0) {
    const rijTime = formatPhaseSummaryMs(rijBuildMs > 0 ? rijBuildMs : rijGpuPrepMs);
    if (rijGpuCalls > 0) {
      summaryParts.push(tr("phaseProfileSummaryRijGpu", {
        time: rijTime,
        gpu: rijGpuCalls,
        total: Math.max(rijCalls, rijGpuCalls),
      }));
    } else {
      summaryParts.push(tr("phaseProfileSummaryRij", {time: rijTime}));
    }
  }

  if (xcCalls > 0 || xcEffectiveMs > 0 || webgpuXcCalls > 0) {
    const xcTime = formatPhaseSummaryMs(xcEffectiveMs);
    if (webgpuXcCalls > 0) {
      summaryParts.push(tr("phaseProfileSummaryXcGpu", {
        time: xcTime,
        gpu: webgpuXcCalls,
        total: Math.max(xcCalls, webgpuXcCalls),
      }));
    } else {
      summaryParts.push(tr("phaseProfileSummaryXc", {time: xcTime}));
    }
  }

  if (eigCalls > 0 || eigMs > 0) {
    summaryParts.push(tr("phaseProfileSummaryDiag", {time: formatPhaseSummaryMs(eigMs)}));
  }

  if (summaryParts.length === 1 && (gemmCalls > 0 || gemmMs > 0)) {
    summaryParts.push(tr("phaseProfileSummaryGemm", {time: formatPhaseSummaryMs(gemmMs)}));
  }
  if (summaryParts.length === 1 && (prepMs > 0 || rijPrepMs > 0)) {
    summaryParts.push(tr("phaseProfileSummaryPrep", {time: formatPhaseSummaryMs(prepMs || rijPrepMs)}));
  }

  const summary = document.createElement("summary");
  summary.className = "phase-profile-summary";
  summary.textContent = summaryParts.join(" · ");

  const body = document.createElement("div");
  body.className = "phase-profile-body";

  // Acceleration badge row: show active GPU adapter & XC execution mode, or CPU FP64.
  const usedGpu = rijGpuCalls > 0 || webgpuXcCalls > 0 || Boolean(diag?.webgpuAdapter);
  const adapterName = (typeof diag?.webgpuAdapter === "string" && diag.webgpuAdapter.trim())
    || (usedGpu && webgpuXcState.adapterLabel ? webgpuXcState.adapterLabel.trim() : "");
  const accelRow = document.createElement("div");
  accelRow.className = "phase-profile-accel";

  const accelLabel = document.createElement("span");
  accelLabel.className = "phase-profile-key";
  accelLabel.textContent = tr("phaseProfileAccelLabel");
  accelRow.append(accelLabel);

  const accelBadge = document.createElement("span");
  accelBadge.className = "phase-profile-badge";
  accelBadge.dataset.accel = usedGpu ? "webgpu" : "cpu";
  accelBadge.textContent = usedGpu
    ? (adapterName && adapterName.toLowerCase() !== "webgpu"
      ? tr("phaseProfileAccelWebGpu", {adapter: adapterName})
      : "WebGPU")
    : tr("phaseProfileAccelCpu");
  accelRow.append(accelBadge);

  if (webgpuXcMode) {
    const modePill = document.createElement("span");
    modePill.className = "phase-profile-mode";
    modePill.textContent = tr("phaseProfileModePrefix", {mode: webgpuXcMode});
    accelRow.append(modePill);
  }
  body.append(accelRow);

  const grid = document.createElement("div");
  grid.className = "phase-profile-grid";

  const addRow = (labelText, detailParts) => {
    const filtered = detailParts.filter(Boolean);
    if (!filtered.length) return;
    const row = document.createElement("div");
    row.className = "phase-profile-row";
    const keyEl = document.createElement("span");
    keyEl.className = "phase-profile-key";
    keyEl.textContent = labelText;
    const valEl = document.createElement("span");
    valEl.className = "phase-profile-val";
    valEl.textContent = filtered.join(" · ");
    row.append(keyEl, valEl);
    grid.append(row);
  };

  if (rijCalls > 0 || rijBuildMs > 0 || rijGpuPrepMs > 0) {
    const rijParts = [formatPhaseDetailMs(rijBuildMs > 0 ? rijBuildMs : rijGpuPrepMs)];
    if (rijGpuCalls > 0) {
      rijParts.push(tr("phaseProfileGpuCalls", {gpu: rijGpuCalls, total: Math.max(rijCalls, rijGpuCalls)}));
    } else if (rijCalls > 0) {
      rijParts.push(tr("phaseProfileCalls", {total: rijCalls}));
    }
    if (rijGpuPrepMs > 0) {
      rijParts.push(tr("phaseProfileGpuPrep", {time: formatPhaseDetailMs(rijGpuPrepMs)}));
    }
    if (rijNbf > 0 && rijNaux > 0) {
      rijParts.push(tr("phaseProfileRijDims", {nbf: rijNbf, naux: rijNaux}));
    }
    addRow(tr("phaseProfileRowRij"), rijParts);
  }

  if (xcCalls > 0 || xcEffectiveMs > 0 || webgpuXcCalls > 0 || webgpuXcCpuFallbackCalls > 0) {
    const xcParts = [formatPhaseDetailMs(xcEffectiveMs)];
    if (webgpuXcCalls > 0) {
      xcParts.push(tr("phaseProfileGpuCalls", {gpu: webgpuXcCalls, total: Math.max(xcCalls, webgpuXcCalls)}));
    } else if (xcCalls > 0) {
      xcParts.push(tr("phaseProfileCalls", {total: xcCalls}));
    }
    if (webgpuXcProposalCalls > 0) {
      xcParts.push(tr("phaseProfileXcProposal", {count: webgpuXcProposalCalls}));
    }
    if (webgpuXcDsAnchorCalls > 0) {
      xcParts.push(tr("phaseProfileXcAnchor", {count: webgpuXcDsAnchorCalls}));
    }
    if (webgpuXcDeltaPolishCalls > 0) {
      xcParts.push(tr("phaseProfileXcDelta", {count: webgpuXcDeltaPolishCalls}));
    }
    if (webgpuXcCpuFallbackCalls > 0) {
      xcParts.push(tr("phaseProfileXcFallback", {count: webgpuXcCpuFallbackCalls}));
    }
    addRow(tr("phaseProfileRowXc"), xcParts);
  }

  if (eigCalls > 0 || eigMs > 0 || gemmCalls > 0 || gemmMs > 0) {
    const laParts = [];
    if (eigCalls > 0 || eigMs > 0) {
      laParts.push(tr("phaseProfileDiagDetail", {time: formatPhaseDetailMs(eigMs), calls: eigCalls}));
    }
    if (gemmCalls > 0 || gemmMs > 0) {
      laParts.push(tr("phaseProfileGemmDetail", {time: formatPhaseDetailMs(gemmMs), calls: gemmCalls}));
    }
    addRow(tr("phaseProfileRowLinalg"), laParts);
  }

  if (prepMs > 0 || rijPrepMs > 0) {
    const prepParts = [];
    if (prepMs > 0) prepParts.push(formatPhaseDetailMs(prepMs));
    if (rijPrepMs > 0) {
      prepParts.push(tr("phaseProfileRijPrepSub", {time: formatPhaseDetailMs(rijPrepMs)}));
    }
    addRow(tr("phaseProfileRowPrep"), prepParts);
  }

  body.append(grid);
  details.replaceChildren(summary, body);
  details.open = wasOpen;
  details.hidden = false;
}

function renderMetrics() {
  const container = byId("metrics");
  const meta = byId("result-meta");
  const quickStart = byId("quick-start-cards");
  container.replaceChildren();
  if (solvationNote) {
    solvationNote.hidden = true;
    solvationNote.textContent = "";
  }
  if (!result) {
    meta.hidden = true;
    meta.textContent = "";
    if (quickStart) quickStart.hidden = false;
    const hint = document.createElement("p");
    hint.className = "placeholder"; hint.textContent = tr("resultsPlaceholder");
    container.append(hint);
    renderPhaseProfile();
    return;
  }
  if (quickStart) quickStart.hidden = true;
  const unitSpec = ENERGY_UNITS[selectedUnit] ?? ENERGY_UNITS.eh;
  const backendLabel = result.remoteBackend
    ? (result.serverDevice ? `Server/${result.serverDevice.toUpperCase()}` : "Server")
    : "WASM";
  const solv = result.solvation ?? result.diagnostics?.solvation ?? null;
  let metaText = result.auxiliaryBasis
    ? tr("resultMetaDf", {
      method: formatReferenceName(result.method),
      basis: result.basis ?? tr("basisBuiltin"),
      aux: result.auxiliaryBasis,
      charge: result.charge,
      spin: result.multiplicity,
      backend: backendLabel,
      wasm: result.wasmSeconds.toFixed(2),
    })
    : tr("resultMetaBackend", {
      method: formatReferenceName(result.method),
      basis: result.basis ?? tr("basisBuiltin"),
      charge: result.charge,
      spin: result.multiplicity,
      backend: backendLabel,
      wasm: result.wasmSeconds.toFixed(2),
    });
  if (solv) {
    metaText += ` · ${formatSolventLabel(solv.solvent, solv.dielectric, currentLang)}`;
  }
  meta.textContent = metaText;
  meta.hidden = false;
  const data = result.importedWavefunction ? [] : [
    [tr(solv ? "metricSolutionEnergyUnit" : "metricEnergyUnit", {unit: unitSpec.symbol}), formatEnergy(result.energy, selectedUnit), null],
    [tr(result.optimized ? "metricOptSteps" : "metricIterations"), result.iterations, null],
    [tr(result.optimized ? "metricMaxForce" : "metricResidual"), result.residual.toExponential(2), null],
  ];
  if (solv) {
    const dgKcal = Number.isFinite(solv.energyKcalMol) ? `${solv.energyKcalMol.toFixed(2)} kcal/mol` : "—";
    const dgHa = Number.isFinite(solv.energyHartree) ? `${solv.energyHartree.toFixed(6)} Eₕ` : null;
    const qSurf = Number.isFinite(solv.surfaceCharge)
      ? `${solv.surfaceCharge >= 0 ? "+" : ""}${solv.surfaceCharge.toFixed(4)}`
      : "—";
    data.push([tr("metricSolvationEnergy"), dgKcal, dgHa]);
    data.push([tr("metricCavityArea"), Number.isFinite(solv.areaAng2) ? solv.areaAng2.toFixed(2) : "—", null]);
    data.push([tr("metricCavityVolume"), Number.isFinite(solv.volumeAng3) ? solv.volumeAng3.toFixed(2) : "—", null]);
    data.push([tr("metricSurfaceCharge"), qSurf, null]);
    if (solvationNote) {
      solvationNote.textContent = tr("solvationSummaryNote", {
        model: formatSolvationModel(solv.model, currentLang),
        solvent: formatSolventLabel(solv.solvent, solv.dielectric, currentLang),
        tesserae: solv.tesseraCount ?? 0,
      });
      solvationNote.hidden = false;
    }
  }
  const gap = homoLumoGapEv(result.orbitals);
  if (gap) data.push([tr("metricGap"), gap.gapEv.toFixed(3), null]);
  if (Number.isFinite(result.properties?.dipoleNormDebye)) {
    data.push([tr("metricDipole"), result.properties.dipoleNormDebye.toFixed(3), null]);
  }
  if (Number.isFinite(result.properties?.sSquared) && (result.orbitals?.channels?.length === 2 || Math.abs(result.properties.spinContamination ?? 0) > 1e-4)) {
    const s2 = result.properties.sSquared;
    const exact = result.properties.sSquaredExact;
    const contam = result.properties.spinContamination ?? (s2 - exact);
    data.push([tr("metricSpinSquared"), s2.toFixed(4), `S(S+1)=${exact.toFixed(2)} (Δ${contam >= 0 ? "+" : ""}${contam.toFixed(4)})`]);
  }
  if (result.diagnostics?.casscf) {
    const cas = result.diagnostics.casscf;
    data.push([tr("metricCasscfSpace"), `(${cas.activeElectrons},${cas.activeOrbitals})`,
      `${cas.determinants} det · <S²>=${Number(cas.spinSquared ?? 0).toFixed(4)}`]);
    if (Array.isArray(cas.naturalOccupations) && cas.naturalOccupations.length) {
      data.push([tr("metricCasscfNo"),
        cas.naturalOccupations.map(v => Number(v).toFixed(2)).join(", "),
        cas.naturalOccupations.map((v, i) => `NO${i + 1}=${Number(v).toFixed(3)}`).join(" ")]);
    }
  }
  for (const [label, value, sub] of data) {
    const card = document.createElement("div"), key = document.createElement("small"), number = document.createElement("strong");
    key.textContent = label; number.textContent = value;
    card.append(key, number);
    if (sub) {
      const subEl = document.createElement("span");
      subEl.className = "metric-sub";
      subEl.textContent = sub;
      card.append(subEl);
    }
    container.append(card);
  }
  renderPhaseProfile();
}

function syncOverlayBar() {
  const props = result?.properties;
  const bar = byId("property-overlay-bar");
  if (!bar) return;
  bar.hidden = !props;
  if (!props) return;
  const canLocalSample = !result.remoteBackend && ready && !active && resultJobId !== undefined;
  showEspButton.hidden = !props.canSampleEsp;
  showDensityButton.hidden = !props.canSampleDensity;
  showSpinButton.hidden = !props.canSampleSpinDensity;
  if (showNciButton) {
    showNciButton.hidden = !props.canSampleDensity;
    showNciButton.disabled = !canLocalSample || Boolean(pendingNci);
    showNciButton.setAttribute("aria-pressed", String(cube?.surfaceKind === "nci"));
  }
  showEspButton.disabled = !canLocalSample || Boolean(pendingDensity || pendingEsp);
  showDensityButton.disabled = !canLocalSample || Boolean(pendingDensity || pendingEsp);
  showSpinButton.disabled = !canLocalSample || Boolean(pendingDensity || pendingEsp);
  showEspButton.setAttribute("aria-pressed", String(cube?.surfaceKind === "esp"));
  showDensityButton.setAttribute("aria-pressed", String(cube?.surfaceKind === "density"));
  showSpinButton.setAttribute("aria-pressed", String(cube?.surfaceKind === "spin"));
  toggleDipoleButton.setAttribute("aria-pressed", String(showDipoleArrow));
  if (toggleBondOrdersButton) toggleBondOrdersButton.setAttribute("aria-pressed", String(showBondOrders3d));
  if (toggleQtaimPathsButton) {
    toggleQtaimPathsButton.hidden = !props.canSampleDensity;
    toggleQtaimPathsButton.disabled = !canLocalSample || Boolean(pendingQtaim);
    toggleQtaimPathsButton.setAttribute("aria-pressed", String(showQtaim3d));
  }
  toggleChargeButton.setAttribute("aria-pressed", String(colorByCharge));
  if (toggleModeArrowsButton) toggleModeArrowsButton.setAttribute("aria-pressed", String(showModeArrows));
  syncRealspacePanel();
  syncMultiwfnPanel();
}

function resetRealspaceUi() {
  pendingPlane = undefined;
  pendingNci = undefined;
  cachedPlaneResult = undefined;
  cachedNciResult = undefined;
  realspacePopulatedJobId = undefined;
  if (realspacePlaneCanvas) realspacePlaneCanvas.hidden = true;
  if (realspaceNciCanvas) realspaceNciCanvas.hidden = true;
  if (exportRealspacePngButton) exportRealspacePngButton.disabled = true;
  if (exportNciPngButton) exportNciPngButton.disabled = true;
  if (realspacePlaneStatus) realspacePlaneStatus.textContent = "";
  if (realspaceNciStatus) realspaceNciStatus.textContent = "";
  resetMultiwfnUi();
}

function realspaceFieldTitle(fieldKind) {
  if (fieldKind === 0) return tr("rsFieldRho");
  if (fieldKind === 1) return tr("rsFieldElf");
  if (fieldKind === 2) return tr("rsFieldLol");
  if (fieldKind === 3) return tr("rsFieldEsp");
  if (fieldKind === 5) return tr("rsFieldLaplacian");
  return tr("rsFieldMo");
}

function redrawRealspaceCanvases() {
  const darkTheme = document.documentElement.dataset.theme === "dark";
  if (cachedPlaneResult && realspacePlaneCanvas && !realspacePlaneCanvas.hidden) {
    renderPlaneCanvas(
      realspacePlaneCanvas,
      cachedPlaneResult.planeSpec,
      cachedPlaneResult.values,
      cachedPlaneResult.fieldKind,
      {
        showContours: Boolean(realspaceContoursToggle?.checked ?? true),
        darkTheme,
      },
    );
    if (realspacePlaneStatus && realspacePlaneStatus.dataset.error !== "true") {
      realspacePlaneStatus.textContent = tr("realspacePlaneReady", {
        field: realspaceFieldTitle(cachedPlaneResult.fieldKind),
        grid: `${cachedPlaneResult.planeSpec.nx}×${cachedPlaneResult.planeSpec.ny}`,
        ms: (cachedPlaneResult.elapsedMs ?? 0).toFixed(1),
        min: cachedPlaneResult.minStr ?? "—",
        max: cachedPlaneResult.maxStr ?? "—",
      });
    }
  }
  if (cachedNciResult && realspaceNciCanvas && !realspaceNciCanvas.hidden) {
    const rdgIso = Number(nciIsoSlider?.value ?? 0.5);
    renderNciScatterCanvas(
      realspaceNciCanvas,
      cachedNciResult.nciData.rdg,
      cachedNciResult.nciData.signLambda2Rho,
      {
        rdgIso,
        darkTheme,
        labels: {
          xAxis: "sign(λ₂)ρ (a.u.)",
          yAxis: "RDG",
          attract: tr("nciLegendAttract"),
          vdw: tr("nciLegendVdw"),
          steric: tr("nciLegendSteric"),
        },
      },
    );
    if (realspaceNciStatus && realspaceNciStatus.dataset.error !== "true") {
      const verts = cachedNciResult.lastVertexCount ?? 0;
      const ms = (cachedNciResult.elapsedMs ?? 0).toFixed(1);
      realspaceNciStatus.textContent = verts > 0
        ? tr("nciReady", {grid: cachedNciResult.nciData.sizes.join("×"), verts, ms})
        : tr("nciEmptyLobe", {ms});
    }
  }
  redrawIgmhCanvas();
}

// ---- Multiwfn-Killer Wavefunction Analysis Suite ----
function resetMultiwfnUi() {
  pendingBondOrders = pendingAdvCharges = pendingQtaim = pendingIgmh = pendingCdft = pendingDualDesc = undefined;
  cachedBondOrders = cachedAdvCharges = cachedQtaim = cachedIgmh = cachedCdft = undefined;
  showQtaim3d = false;
  if (mwfnBoStatus) mwfnBoStatus.textContent = "";
  if (mwfnBoTable) mwfnBoTable.replaceChildren();
  if (mwfnChargesStatus) mwfnChargesStatus.textContent = "";
  if (mwfnChargesTable) mwfnChargesTable.replaceChildren();
  if (mwfnQtaimStatus) mwfnQtaimStatus.textContent = "";
  if (mwfnQtaimTable) mwfnQtaimTable.replaceChildren();
  if (mwfnIgmhStatus) mwfnIgmhStatus.textContent = "";
  if (mwfnIgmhCanvas) mwfnIgmhCanvas.hidden = true;
  if (mwfnIgmhAtoms) mwfnIgmhAtoms.replaceChildren();
  if (exportIgmhPngButton) exportIgmhPngButton.disabled = true;
  if (mwfnCdftStatus) mwfnCdftStatus.textContent = "";
  if (mwfnCdftGlobal) { mwfnCdftGlobal.hidden = true; mwfnCdftGlobal.replaceChildren(); }
  if (mwfnCdftTable) mwfnCdftTable.replaceChildren();
}

function syncMultiwfnPanel() {
  if (!multiwfnResults) return;
  const props = result?.properties;
  const available = Boolean(props?.canSampleDensity && !result?.remoteBackend && resultJobId !== undefined);
  multiwfnResults.hidden = !available;
  if (!available) return;
  const canLocal = ready && !active && resultJobId !== undefined;
  if (runMwfnBoButton) runMwfnBoButton.disabled = !canLocal || Boolean(pendingBondOrders);
  if (mwfnBo3dToggle) mwfnBo3dToggle.setAttribute("aria-pressed", String(showBondOrders3d));
  if (runMwfnChargesButton) runMwfnChargesButton.disabled = !canLocal || Boolean(pendingAdvCharges);
  if (runMwfnQtaimButton) runMwfnQtaimButton.disabled = !canLocal || Boolean(pendingQtaim);
  if (mwfnQtaim3dToggle) {
    mwfnQtaim3dToggle.disabled = !canLocal || Boolean(pendingQtaim);
    mwfnQtaim3dToggle.setAttribute("aria-pressed", String(showQtaim3d));
  }
  const hasTwoAtoms = (result?.numbers?.length ?? 0) >= 2;
  if (mwfnIgmhFragAInput && !mwfnIgmhFragAInput.value && hasTwoAtoms) {
    const auto = autoDetectFragments(result.numbers, result.coordinates);
    mwfnIgmhFragAInput.value = auto.rangeA;
  }
  if (mwfnIgmhAutoButton) mwfnIgmhAutoButton.disabled = !hasTwoAtoms;
  if (runMwfnIgmhButton) {
    runMwfnIgmhButton.disabled = !canLocal || !hasTwoAtoms || Boolean(pendingIgmh);
    runMwfnIgmhButton.setAttribute("aria-pressed", String(cube?.surfaceKind === "igmh"));
  }
  if (runMwfnCdftButton) runMwfnCdftButton.disabled = !canLocal || Boolean(pendingCdft);
  if (showMwfnDualDescButton) {
    showMwfnDualDescButton.disabled = !canLocal || Boolean(pendingDualDesc);
    showMwfnDualDescButton.setAttribute("aria-pressed", String(cube?.surfaceKind === "dual"));
  }
}

function renderBondOrdersPanel() {
  if (!mwfnBoTable || !mwfnBoStatus) return;
  mwfnBoTable.replaceChildren();
  if (!isCurrentCache(cachedBondOrders) || !result) return;
  const {data, elapsedMs} = cachedBondOrders;
  mwfnBoStatus.dataset.error = "false";
  mwfnBoStatus.textContent = tr("mwfnBoReady", {pairs: data.pairs.length, ms: elapsedMs.toFixed(1)});
  if (data.pairs.length) {
    const table = document.createElement("table");
    const head = table.createTHead().insertRow();
    for (const col of [tr("mwfnBoColPair"), tr("mwfnBoColDist"), tr("mwfnBoColMayer"), tr("mwfnBoColWiberg")]) {
      const th = document.createElement("th"); th.scope = "col"; th.textContent = col; head.append(th);
    }
    const body = table.createTBody();
    for (const p of data.pairs) {
      const row = body.insertRow();
      row.insertCell().textContent = `${elements[result.numbers[p.a]]}${p.a + 1} – ${elements[result.numbers[p.b]]}${p.b + 1}`;
      row.insertCell().textContent = p.distanceAngstrom.toFixed(3);
      row.insertCell().textContent = p.mayer.toFixed(4);
      row.insertCell().textContent = p.wiberg.toFixed(4);
    }
    mwfnBoTable.append(table);
  }
  if (data.atoms?.length) {
    const vTable = document.createElement("table");
    vTable.createCaption().textContent = tr("mwfnBoValenceCaption");
    const head = vTable.createTHead().insertRow();
    const cols = [tr("mwfnBoColAtom"), tr("mwfnBoColMayerVal"), tr("mwfnBoColWibergVal")];
    if (data.unrestricted) cols.push(tr("mwfnBoColFreeVal"));
    for (const col of cols) {
      const th = document.createElement("th"); th.scope = "col"; th.textContent = col; head.append(th);
    }
    const body = vTable.createTBody();
    for (const a of data.atoms) {
      const row = body.insertRow();
      row.insertCell().textContent = `${elements[a.atomicNumber]}${a.atomIndex + 1}`;
      row.insertCell().textContent = a.mayerValence.toFixed(3);
      row.insertCell().textContent = a.wibergValence.toFixed(3);
      if (data.unrestricted) row.insertCell().textContent = a.freeValence.toFixed(3);
    }
    mwfnBoTable.append(vTable);
  }
}

function renderAdvancedChargesPanel() {
  if (!mwfnChargesTable || !mwfnChargesStatus) return;
  mwfnChargesTable.replaceChildren();
  if (!isCurrentCache(cachedAdvCharges) || !result) return;
  const {data, elapsedMs} = cachedAdvCharges;
  const props = result.properties ?? {};
  mwfnChargesStatus.dataset.error = "false";
  mwfnChargesStatus.textContent = tr("mwfnChargesReady", {
    dipErr: data.adchDipoleErrorDebye.toExponential(2),
    rrms: data.chelpgRrms.toFixed(4),
    pts: data.espGridPoints,
    ms: elapsedMs.toFixed(1),
  });
  const table = document.createElement("table");
  const head = table.createTHead().insertRow();
  for (const col of [tr("mwfnChargesColAtom"), "Mulliken", "Löwdin", "Hirshfeld", "ADCH", "CHELPG", "RESP"]) {
    const th = document.createElement("th"); th.scope = "col"; th.textContent = col; head.append(th);
  }
  const body = table.createTBody();
  const fmt = v => Number.isFinite(v) ? `${v >= 0 ? "+" : ""}${v.toFixed(3)}` : "—";
  for (let i = 0; i < result.numbers.length; ++i) {
    const row = body.insertRow();
    row.insertCell().textContent = `${elements[result.numbers[i]]}${i + 1}`;
    const vals = [
      props.mullikenCharges?.[i],
      props.lowdinCharges?.[i],
      data.hirshfeld?.[i],
      data.adch?.[i],
      data.chelpg?.[i],
      data.resp?.[i],
    ];
    for (const q of vals) {
      const td = row.insertCell();
      td.textContent = fmt(q);
      if (Number.isFinite(q)) {
        if (q < -0.05) td.className = "charge-neg";
        else if (q > 0.05) td.className = "charge-pos";
      }
    }
  }
  mwfnChargesTable.append(table);
}

function renderQtaimPanel() {
  if (!mwfnQtaimTable || !mwfnQtaimStatus) return;
  mwfnQtaimTable.replaceChildren();
  if (!isCurrentCache(cachedQtaim) || !result) return;
  const {data, elapsedMs} = cachedQtaim;
  mwfnQtaimStatus.dataset.error = "false";
  mwfnQtaimStatus.textContent = tr("mwfnQtaimReady", {
    bcp: data.bcpCount,
    rcp: data.rcpCount,
    ms: elapsedMs.toFixed(1),
  });
  if (!data.criticalPoints?.length) return;
  const table = document.createElement("table");
  const head = table.createTHead().insertRow();
  for (const col of [
    tr("mwfnQtaimColType"), tr("mwfnQtaimColAtoms"), tr("mwfnQtaimColRho"),
    tr("mwfnQtaimColLap"), tr("mwfnQtaimColEllip"), tr("mwfnQtaimColG"),
    tr("mwfnQtaimColV"), tr("mwfnQtaimColH"), tr("mwfnQtaimColEhb"),
  ]) {
    const th = document.createElement("th"); th.scope = "col"; th.textContent = col; head.append(th);
  }
  const body = table.createTBody();
  const atomLbl = idx => (idx >= 0 && idx < result.numbers.length) ? `${elements[result.numbers[idx]]}${idx + 1}` : "—";
  for (const cp of data.criticalPoints) {
    const row = body.insertRow();
    row.insertCell().textContent = cp.kind;
    row.insertCell().textContent = cp.kind === "BCP" && cp.atomA >= 0 && cp.atomB >= 0
      ? `${atomLbl(cp.atomA)} – ${atomLbl(cp.atomB)}`
      : "—";
    row.insertCell().textContent = cp.rho.toFixed(4);
    row.insertCell().textContent = cp.laplacian.toFixed(4);
    row.insertCell().textContent = Number.isFinite(cp.ellipticity) ? cp.ellipticity.toFixed(3) : "—";
    row.insertCell().textContent = cp.kineticG.toFixed(4);
    row.insertCell().textContent = cp.potentialV.toFixed(4);
    row.insertCell().textContent = cp.energyH.toFixed(4);
    row.insertCell().textContent = cp.espinosaHbKcalMol !== null && Number.isFinite(cp.espinosaHbKcalMol)
      ? cp.espinosaHbKcalMol.toFixed(2)
      : "—";
  }
  mwfnQtaimTable.append(table);
}

function redrawIgmhCanvas() {
  if (!isCurrentCache(cachedIgmh) || !mwfnIgmhCanvas || mwfnIgmhCanvas.hidden) return;
  const darkTheme = document.documentElement.dataset.theme === "dark";
  const dgIso = Number(mwfnIgmhIsoSlider?.value ?? 0.008);
  renderIgmhScatterCanvas(mwfnIgmhCanvas, cachedIgmh.igmhData.dgInter, cachedIgmh.igmhData.signLambda2Rho, {
    dgIso,
    darkTheme,
    labels: {
      xAxis: "sign(λ₂)ρ (a.u.)",
      yAxis: "δgⁱⁿᵗᵉʳ",
      attract: tr("nciLegendAttract"),
      vdw: tr("nciLegendVdw"),
      steric: tr("nciLegendSteric"),
    },
  });
  if (mwfnIgmhStatus && mwfnIgmhStatus.dataset.error !== "true") {
    const verts = cachedIgmh.lastVertexCount ?? 0;
    const ms = (cachedIgmh.elapsedMs ?? 0).toFixed(1);
    mwfnIgmhStatus.textContent = verts > 0
      ? tr("mwfnIgmhReady", {maxDg: cachedIgmh.igmhData.stats.maxDgInter.toFixed(4), verts, ms})
      : tr("mwfnIgmhEmptyLobe", {ms});
  }
}

function renderIgmhAtomTable() {
  if (!mwfnIgmhAtoms) return;
  mwfnIgmhAtoms.replaceChildren();
  if (!isCurrentCache(cachedIgmh) || !result) return;
  const pcts = cachedIgmh.igmhData.stats?.atomPercent ?? [];
  const flags = cachedIgmh.fragAFlags ?? [];
  const rows = pcts.map((pct, idx) => ({idx, pct, frag: flags[idx] ? "A" : "B"}))
    .sort((a, b) => b.pct - a.pct);
  const table = document.createElement("table");
  table.createCaption().textContent = tr("mwfnIgmhAtomCaption");
  const head = table.createTHead().insertRow();
  for (const col of [tr("mwfnIgmhColAtom"), tr("mwfnIgmhColFrag"), tr("mwfnIgmhColPct")]) {
    const th = document.createElement("th"); th.scope = "col"; th.textContent = col; head.append(th);
  }
  const body = table.createTBody();
  const maxPct = Math.max(1, rows[0]?.pct ?? 1);
  for (const item of rows) {
    const row = body.insertRow();
    row.insertCell().textContent = `${elements[result.numbers[item.idx]]}${item.idx + 1}`;
    row.insertCell().textContent = item.frag;
    const cell = row.insertCell();
    const track = document.createElement("span");
    track.className = "mwfn-bar-track";
    const fill = document.createElement("span");
    fill.className = "mwfn-bar-fill";
    fill.style.width = `${Math.min(100, (item.pct / maxPct) * 100).toFixed(1)}%`;
    track.append(fill);
    cell.append(track, document.createTextNode(`${item.pct.toFixed(1)}%`));
  }
  mwfnIgmhAtoms.append(table);
}

function applyCachedIgmhSurface() {
  if (!isCurrentCache(cachedIgmh)) return;
  const dgIso = Number(mwfnIgmhIsoSlider?.value ?? 0.008);
  if (mwfnIgmhIsoLabel) mwfnIgmhIsoLabel.textContent = dgIso.toFixed(3);
  const {igmhData} = cachedIgmh;
  const mesh = extractIgmhSurface(igmhData, {dgIso, colorRange: 0.035});
  stopVibration();
  clearTimeout(surfaceTimer);
  pendingEsp = undefined;
  espVertexData = undefined;
  cube = {surfaceKind: "igmh", sizes: igmhData.sizes, origin: igmhData.origin, minimum: 0, maximum: igmhData.stats.maxDgInter};
  surface = undefined;
  surfaceMesh = mesh;
  byId("surface-controls").hidden = true;
  espLegend.hidden = true;
  cachedIgmh.lastVertexCount = mesh.vertexCount;
  if (mwfnIgmhStatus) mwfnIgmhStatus.dataset.error = "false";
  if (mwfnIgmhCanvas) mwfnIgmhCanvas.hidden = false;
  if (exportIgmhPngButton) exportIgmhPngButton.disabled = false;
  redrawIgmhCanvas();
  renderIgmhAtomTable();
  syncOverlayBar();
  draw();
}

function renderCdftPanel() {
  if (!mwfnCdftTable || !mwfnCdftGlobal || !mwfnCdftStatus) return;
  mwfnCdftTable.replaceChildren();
  mwfnCdftGlobal.replaceChildren();
  if (!isCurrentCache(cachedCdft) || !result) {
    mwfnCdftGlobal.hidden = true;
    return;
  }
  const {data, elapsedMs} = cachedCdft;
  const atomLbl = idx => `${elements[result.numbers[idx]]}${idx + 1}`;
  mwfnCdftStatus.dataset.error = "false";
  mwfnCdftStatus.textContent = tr("mwfnCdftReady", {
    mode: tr(data.exact3State ? "mwfnCdftMode3State" : "mwfnCdftModeFmo"),
    nuc: atomLbl(data.topNucAttackAtom),
    elec: atomLbl(data.topElecAttackAtom),
    ms: elapsedMs.toFixed(1),
  });
  const stats = [
    ["IP (eV)", data.ipEv.toFixed(2)],
    ["EA (eV)", data.eaEv.toFixed(2)],
    ["μ (eV)", data.muEv.toFixed(2)],
    ["η (eV)", data.etaEv.toFixed(2)],
    ["S (eV⁻¹)", data.softnessInvEv.toFixed(3)],
    ["ω (eV)", data.electrophilicityEv.toFixed(2)],
    ["N_Nu (eV)", data.nucleophilicityEv.toFixed(2)],
  ];
  for (const [k, v] of stats) {
    const box = document.createElement("div");
    box.className = "mwfn-stat";
    const sm = document.createElement("small"); sm.textContent = k;
    const st = document.createElement("strong"); st.textContent = v;
    box.append(sm, st);
    mwfnCdftGlobal.append(box);
  }
  mwfnCdftGlobal.hidden = false;

  const table = document.createElement("table");
  const head = table.createTHead().insertRow();
  for (const col of [
    tr("mwfnCdftColAtom"), tr("mwfnCdftColFp"), tr("mwfnCdftColFm"),
    tr("mwfnCdftColF0"), tr("mwfnCdftColDf"), tr("mwfnCdftColOmegaP"),
  ]) {
    const th = document.createElement("th"); th.scope = "col"; th.textContent = col; head.append(th);
  }
  const body = table.createTBody();
  const sorted = [...data.atoms].sort((a, b) => Math.abs(b.dualDesc) - Math.abs(a.dualDesc));
  for (const a of sorted) {
    const row = body.insertRow();
    const atomCell = row.insertCell();
    atomCell.textContent = `${elements[a.atomicNumber]}${a.atomIndex + 1}`;
    if (a.atomIndex === data.topNucAttackAtom) {
      const badge = document.createElement("span");
      badge.className = "mwfn-badge mwfn-badge-nuc";
      badge.textContent = tr("mwfnCdftBadgeNuc");
      atomCell.append(badge);
    }
    if (a.atomIndex === data.topElecAttackAtom) {
      const badge = document.createElement("span");
      badge.className = "mwfn-badge mwfn-badge-elec";
      badge.textContent = tr("mwfnCdftBadgeElec");
      atomCell.append(badge);
    }
    row.insertCell().textContent = a.fPlus.toFixed(4);
    row.insertCell().textContent = a.fMinus.toFixed(4);
    row.insertCell().textContent = a.fZero.toFixed(4);
    const dfCell = row.insertCell();
    dfCell.textContent = `${a.dualDesc >= 0 ? "+" : ""}${a.dualDesc.toFixed(4)}`;
    if (a.dualDesc > 0.05) dfCell.className = "charge-pos";
    else if (a.dualDesc < -0.05) dfCell.className = "charge-neg";
    row.insertCell().textContent = a.localOmegaPlus.toFixed(3);
  }
  mwfnCdftTable.append(table);
}

function requestBondOrders({enable3d = false} = {}) {
  if (!ready || active || pendingBondOrders || resultJobId === undefined) return;
  if (isCurrentCache(cachedBondOrders)) {
    if (enable3d) showBondOrders3d = true;
    renderBondOrdersPanel();
    syncOverlayBar();
    draw();
    return;
  }
  pendingBondOrders = {id: ++nextId, enable3d};
  if (mwfnBoStatus) { mwfnBoStatus.dataset.error = "false"; mwfnBoStatus.textContent = tr("mwfnBoRunning"); }
  syncOverlayBar();
  worker.postMessage({type: "bond-orders", id: pendingBondOrders.id, jobId: resultJobId});
}

function requestAdvancedCharges({activateColor = false} = {}) {
  if (!ready || active || pendingAdvCharges || resultJobId === undefined) return;
  if (isCurrentCache(cachedAdvCharges)) {
    if (activateColor) colorByCharge = true;
    renderAdvancedChargesPanel();
    syncOverlayBar();
    draw();
    return;
  }
  pendingAdvCharges = {id: ++nextId, activateColor};
  if (mwfnChargesStatus) { mwfnChargesStatus.dataset.error = "false"; mwfnChargesStatus.textContent = tr("mwfnChargesRunning"); }
  syncOverlayBar();
  worker.postMessage({type: "advanced-charges", id: pendingAdvCharges.id, jobId: resultJobId});
}

function requestQtaim({enable3d = true} = {}) {
  if (!ready || active || pendingQtaim || resultJobId === undefined) return;
  if (isCurrentCache(cachedQtaim)) {
    if (enable3d) showQtaim3d = true;
    renderQtaimPanel();
    syncOverlayBar();
    draw();
    return;
  }
  pendingQtaim = {id: ++nextId, enable3d};
  if (mwfnQtaimStatus) { mwfnQtaimStatus.dataset.error = "false"; mwfnQtaimStatus.textContent = tr("mwfnQtaimRunning"); }
  syncOverlayBar();
  worker.postMessage({type: "qtaim", id: pendingQtaim.id, jobId: resultJobId});
}

function requestIgmh() {
  if (!ready || active || pendingIgmh || resultJobId === undefined || !result?.coordinates) return;
  let flags;
  try {
    const raw = mwfnIgmhFragAInput?.value?.trim();
    if (!raw) {
      const auto = autoDetectFragments(result.numbers, result.coordinates);
      flags = auto.flags;
      if (mwfnIgmhFragAInput) mwfnIgmhFragAInput.value = auto.rangeA;
    } else {
      flags = parseFragmentRange(raw, result.numbers.length);
    }
  } catch (err) {
    if (mwfnIgmhStatus) { mwfnIgmhStatus.dataset.error = "true"; mwfnIgmhStatus.textContent = err.message; }
    return;
  }
  const gridSpec = igmhGridSpec(result.coordinates, flags, 42);
  pendingIgmh = {id: ++nextId, fragAFlags: flags, gridSpec};
  if (mwfnIgmhStatus) {
    mwfnIgmhStatus.dataset.error = "false";
    mwfnIgmhStatus.textContent = tr("mwfnIgmhSampling", {grid: gridSpec.sizes.join("×")});
  }
  syncOverlayBar();
  worker.postMessage({type: "sample-igmh", id: pendingIgmh.id, jobId: resultJobId, fragAFlags: Array.from(flags), gridSpec});
}

function requestCdft() {
  if (!ready || active || pendingCdft || resultJobId === undefined || !result) return;
  const exact3State = mwfnCdftModeSelect?.value === "3state";
  pendingCdft = {id: ++nextId, exact3State};
  if (mwfnCdftStatus) {
    mwfnCdftStatus.dataset.error = "false";
    mwfnCdftStatus.textContent = tr(exact3State ? "mwfnCdftRunning3State" : "mwfnCdftRunningFmo");
  }
  syncOverlayBar();
  const jobCopy = exact3State && lastCompletedJobPayload
    ? {...lastCompletedJobPayload, coordinates: result.coordinates}
    : null;
  worker.postMessage({
    type: "cdft",
    id: pendingCdft.id,
    jobId: resultJobId,
    exact3State,
    job: jobCopy,
    energyNHa: result.energy ?? 0,
  });
}

function requestDualDescriptor() {
  if (!ready || active || pendingDualDesc || resultJobId === undefined || !result) return;
  if (cube?.surfaceKind === "dual") { selectCube(null); return; }
  const use3State = Boolean(isCurrentCache(cachedCdft) && cachedCdft.data?.exact3State);
  pendingDualDesc = {id: ++nextId, use3State};
  if (mwfnCdftStatus) {
    mwfnCdftStatus.dataset.error = "false";
    mwfnCdftStatus.textContent = tr("mwfnCdftDualSampling");
  }
  syncOverlayBar();
  worker.postMessage({type: "sample-dual-descriptor", id: pendingDualDesc.id, jobId: resultJobId, use3State});
}

function syncRealspacePanel() {
  if (!realspaceResults) return;
  const props = result?.properties;
  const available = Boolean(props?.canSampleDensity && !result?.remoteBackend && resultJobId !== undefined);
  realspaceResults.hidden = !available;
  if (!available) return;

  if (realspacePopulatedJobId !== resultJobId) {
    realspacePopulatedJobId = resultJobId;
    const nums = result.numbers ?? [];
    for (let s = 0; s < realspaceAtomSelects.length; ++s) {
      const sel = realspaceAtomSelects[s];
      if (!sel) continue;
      sel.replaceChildren();
      nums.forEach((z, idx) => {
        const opt = document.createElement("option");
        opt.value = String(idx);
        const sym = elements[z] || String(z);
        opt.textContent = `${idx + 1}: ${sym}`;
        sel.appendChild(opt);
      });
      if (nums.length > s) sel.value = String(s);
    }
    if (realspaceMoSelect) {
      realspaceMoSelect.replaceChildren();
      const ch = result.orbitals?.channels?.[0];
      if (ch?.energies?.length) {
        const occ = ch.occupied ?? 0;
        ch.energies.forEach((e, idx) => {
          const opt = document.createElement("option");
          opt.value = String(idx);
          const tag = idx === occ - 1 ? " (HOMO)" : idx === occ ? " (LUMO)" : "";
          opt.textContent = `#${idx + 1}${tag} · ${(e * 27.211386245988).toFixed(2)} eV`;
          realspaceMoSelect.appendChild(opt);
        });
        realspaceMoSelect.value = String(Math.max(0, occ - 1));
      }
    }
  }

  const canLocalSample = ready && !active && resultJobId !== undefined;
  const fieldKind = Number(realspaceFieldSelect?.value ?? 1);
  if (realspaceMoWrap) realspaceMoWrap.hidden = fieldKind !== 4;
  if (realspaceAtomRow) realspaceAtomRow.hidden = (realspacePlaneSelect?.value !== "3atom");
  if (runRealspacePlaneButton) runRealspacePlaneButton.disabled = !canLocalSample || Boolean(pendingPlane);
  if (runRealspaceNciButton) {
    runRealspaceNciButton.disabled = !canLocalSample || Boolean(pendingNci);
    runRealspaceNciButton.setAttribute("aria-pressed", String(cube?.surfaceKind === "nci"));
  }
}

function requestRealspacePlane() {
  if (!ready || active || pendingPlane || resultJobId === undefined || !result?.coordinates) return;
  const fieldKind = Number(realspaceFieldSelect?.value ?? 1);
  const orbitalIndex = Number(realspaceMoSelect?.value ?? 0);
  const preset = realspacePlaneSelect?.value ?? "xy";
  const res = Number(realspaceResSelect?.value ?? 80);
  const offsetAngstrom = Number(realspaceOffsetSlider?.value ?? 0);
  const atomIndices = realspaceAtomSelects.map((sel, i) => Number(sel?.value ?? i));
  const planeSpec = buildPlaneSpec(result.numbers, result.coordinates, {
    preset,
    atomIndices,
    offsetAngstrom,
    nx: res,
    ny: res,
  });
  pendingPlane = {id: ++nextId, fieldKind, orbitalIndex, planeSpec};
  if (realspacePlaneStatus) {
    realspacePlaneStatus.textContent = tr("realspacePlaneSampling", {
      field: realspaceFieldTitle(fieldKind),
      grid: `${res}×${res}`,
    });
    realspacePlaneStatus.dataset.error = "false";
  }
  syncRealspacePanel();
  worker.postMessage({
    type: "sample-plane",
    id: pendingPlane.id,
    jobId: resultJobId,
    planeSpec,
    fieldKind,
    orbitalIndex,
  });
}

function applyCachedNciSurface(elapsedMs = cachedNciResult?.elapsedMs ?? 0) {
  if (!cachedNciResult) return;
  const rdgIso = Number(nciIsoSlider?.value ?? 0.5);
  const rhoCutoff = Number(nciRhoCutSlider?.value ?? 0.05);
  if (nciIsoLabel) nciIsoLabel.textContent = rdgIso.toFixed(2);
  if (nciRhoLabel) nciRhoLabel.textContent = rhoCutoff.toFixed(2);
  const {nciData} = cachedNciResult;
  const mesh = extractNciSurface(nciData, {rdgIso, rhoCutoff, colorRange: 0.035});
  stopVibration();
  clearTimeout(surfaceTimer);
  pendingEsp = undefined;
  espVertexData = undefined;
  cube = {surfaceKind: "nci", sizes: nciData.sizes, origin: nciData.origin, minimum: 0, maximum: 1};
  surface = undefined;
  surfaceMesh = mesh;
  byId("surface-controls").hidden = true;
  espLegend.hidden = true;
  cachedNciResult.lastVertexCount = mesh.vertexCount;
  if (realspaceNciStatus) realspaceNciStatus.dataset.error = "false";
  if (realspaceNciCanvas) {
    realspaceNciCanvas.hidden = false;
    redrawRealspaceCanvases();
  }
  if (exportNciPngButton) exportNciPngButton.disabled = false;
  syncOverlayBar();
  draw();
}

function requestRealspaceNci({toggleOff = false} = {}) {
  if (!ready || active || pendingNci || resultJobId === undefined || !result?.coordinates) return;
  if (toggleOff && cube?.surfaceKind === "nci") {
    selectCube(null);
    return;
  }
  if (cachedNciResult?.jobId === resultJobId) {
    applyCachedNciSurface();
    return;
  }
  const gridSpec = nciGridSpec(result.coordinates, 48);
  pendingNci = {id: ++nextId, gridSpec};
  if (realspaceNciStatus) {
    realspaceNciStatus.dataset.error = "false";
    realspaceNciStatus.textContent = tr("nciSampling", {grid: gridSpec.sizes.join("×")});
  }
  syncOverlayBar();
  worker.postMessage({
    type: "sample-nci",
    id: pendingNci.id,
    jobId: resultJobId,
    gridSpec,
  });
}

function renderProperties() {
  const panel = byId("property-results");
  const dipoleEl = byId("property-dipole");
  const tablesEl = byId("property-tables");
  const props = result?.properties;
  syncOverlayBar();
  if (!panel || !props) {
    if (panel) panel.hidden = true;
    if (dipoleEl) dipoleEl.textContent = "";
    if (tablesEl) tablesEl.replaceChildren();
    renderEspAnalysis();
    return;
  }
  panel.hidden = false;
  const [dx, dy, dz] = props.dipoleDebye ?? [0, 0, 0];
  const [ax, ay, az] = props.dipoleAu ?? [0, 0, 0];
  dipoleEl.textContent = tr("dipoleSummary", {
    norm: (props.dipoleNormDebye ?? 0).toFixed(4),
    x: dx.toFixed(3), y: dy.toFixed(3), z: dz.toFixed(3),
    ax: ax.toFixed(4), ay: ay.toFixed(4), az: az.toFixed(4),
  }) + (props.originDependent ? tr("dipoleOriginNote") : "")
    + (Number.isFinite(props.sSquared) && (result?.orbitals?.channels?.length === 2 || Math.abs(props.spinContamination ?? 0) > 1e-4)
      ? " · " + tr("spinExpectationSummary", {
        s2: props.sSquared.toFixed(4),
        exact: props.sSquaredExact.toFixed(2),
        contam: `${(props.spinContamination ?? 0) >= 0 ? "+" : ""}${(props.spinContamination ?? 0).toFixed(4)}`,
      }) + (Math.abs(props.spinContamination ?? 0) > 0.05 ? tr("spinContamWarning") : "")
      : "");

  tablesEl.replaceChildren();
  const hasSpin = Array.isArray(props.mullikenSpin) && props.mullikenSpin.length === result.numbers.length;
  const hasLowdin = Array.isArray(props.lowdinCharges) && props.lowdinCharges.length === result.numbers.length;
  if (Array.isArray(props.mullikenCharges) && props.mullikenCharges.length === result.numbers.length) {
    const table = document.createElement("table");
    table.createCaption().textContent = tr("chargeTableCaption");
    const head = table.createTHead().insertRow();
    const cols = [tr("chargeColAtom"), tr("chargeColMulliken")];
    if (hasLowdin) cols.push(tr("chargeColLowdin"));
    if (hasSpin) cols.push(tr("chargeColSpin"));
    for (const col of cols) {
      const th = document.createElement("th"); th.scope = "col"; th.textContent = col; head.append(th);
    }
    const body = table.createTBody();
    const formatSigned = val => (Number.isFinite(val) ? `${val >= 0 ? "+" : ""}${val.toFixed(4)}` : "—");
    for (let i = 0; i < result.numbers.length; ++i) {
      const row = body.insertRow();
      row.insertCell().textContent = `${elements[result.numbers[i]]}${i + 1}`;
      const mCell = row.insertCell();
      const mq = props.mullikenCharges[i];
      mCell.textContent = formatSigned(mq);
      if (mq < -0.05) mCell.className = "charge-neg";
      else if (mq > 0.05) mCell.className = "charge-pos";
      if (hasLowdin) {
        const lCell = row.insertCell();
        const lq = props.lowdinCharges[i];
        lCell.textContent = formatSigned(lq);
        if (lq < -0.05) lCell.className = "charge-neg";
        else if (lq > 0.05) lCell.className = "charge-pos";
      }
      if (hasSpin) row.insertCell().textContent = formatSigned(props.mullikenSpin[i]);
    }
    tablesEl.append(table);
  }
  if (Array.isArray(props.mayerBondOrders) && props.mayerBondOrders.length) {
    const table = document.createElement("table");
    table.createCaption().textContent = tr("bondTableCaption");
    const head = table.createTHead().insertRow();
    for (const col of [tr("bondColPair"), tr("bondColOrder")]) {
      const th = document.createElement("th"); th.scope = "col"; th.textContent = col; head.append(th);
    }
    const body = table.createTBody();
    for (const {a, b, order} of props.mayerBondOrders) {
      const row = body.insertRow();
      row.insertCell().textContent = `${elements[result.numbers[a]]}${a + 1} – ${elements[result.numbers[b]]}${b + 1}`;
      row.insertCell().textContent = Number.isFinite(order) ? order.toFixed(3) : "—";
    }
    tablesEl.append(table);
  }
}

function renderEspAnalysis() {
  if (!espAnalysisBox) return;
  if (!espAnalysis) {
    espAnalysisBox.hidden = true;
    espAnalysisBox.replaceChildren();
    return;
  }
  const s = espAnalysis.stats;
  const heading = document.createElement("h3");
  heading.className = "esp-analysis-title";
  heading.textContent = tr("espAnalysisTitle");

  const gridEl = document.createElement("div");
  gridEl.className = "esp-stats-grid";
  const cards = [
    [tr("espStatAreaTotal"), `${s.totalAreaAng2.toFixed(2)}`],
    [tr("espStatAreaPosNeg"), `${s.positiveAreaAng2.toFixed(2)} / ${s.negativeAreaAng2.toFixed(2)}`],
    [tr("espStatVmin"), `${s.minKcal.toFixed(2)} (${s.minAu.toFixed(4)} a.u.)`],
    [tr("espStatVmax"), `+${s.maxKcal.toFixed(2)} (${s.maxAu.toFixed(4)} a.u.)`],
    [tr("espStatMeanPosNeg"), `+${s.meanPosKcal.toFixed(2)} / ${s.meanNegKcal.toFixed(2)}`],
    [tr("espStatPi"), `${s.piKcal.toFixed(2)}`],
    [tr("espStatSigmaTot"), `${s.sigmaTotSqKcal2.toFixed(1)}`],
    [tr("espStatNu"), `${s.nu.toFixed(4)}`],
  ];
  for (const [label, val] of cards) {
    const card = document.createElement("div");
    card.className = "esp-stat-card";
    const small = document.createElement("small");
    small.textContent = label;
    const strong = document.createElement("strong");
    strong.textContent = val;
    card.append(small, strong);
    gridEl.append(card);
  }

  const nodes = [heading, gridEl];
  const combinedExtrema = [
    ...espAnalysis.minima.slice(0, 5),
    ...espAnalysis.maxima.slice(0, 5),
  ];
  if (combinedExtrema.length) {
    const wrap = document.createElement("div");
    wrap.className = "esp-extrema-wrap";
    const table = document.createElement("table");
    table.createCaption().textContent = tr("espExtremaTableCaption");
    const head = table.createTHead().insertRow();
    for (const col of [tr("espColKind"), tr("espColKcal"), tr("espColAu"), tr("espColCoord")]) {
      const th = document.createElement("th");
      th.scope = "col";
      th.textContent = col;
      head.append(th);
    }
    const body = table.createTBody();
    for (const pt of combinedExtrema) {
      const row = body.insertRow();
      const kindCell = row.insertCell();
      kindCell.className = pt.kind === "min" ? "esp-min-badge" : "esp-max-badge";
      kindCell.textContent = tr(pt.kind === "min" ? "espKindMin" : "espKindMax");
      row.insertCell().textContent = `${pt.valueKcal >= 0 ? "+" : ""}${pt.valueKcal.toFixed(2)}`;
      row.insertCell().textContent = `${pt.valueAu >= 0 ? "+" : ""}${pt.valueAu.toFixed(5)}`;
      row.insertCell().textContent = pt.position.map(v => v.toFixed(3)).join(", ");
    }
    wrap.append(table);
    nodes.push(wrap);
  }
  espAnalysisBox.replaceChildren(...nodes);
  espAnalysisBox.hidden = false;
}

function setEspStatus(spec) {
  espStatusSpec = spec;
  if (!espStatus) return;
  espStatus.dataset.error = String(Boolean(spec?.error));
  espStatus.textContent = !spec ? "" : spec.key ? tr(spec.key, spec.vars) : spec.raw;
}

function isClosedShellResponseEligible() {
  return Boolean(
    result &&
    !result.remoteBackend &&
    resultJobId !== undefined &&
    result.orbitals?.canSample &&
    result.orbitals?.channels?.length === 1,
  );
}

function setSpectraStatus(el, spec) {
  if (!el) return;
  if (!spec) {
    el.textContent = "";
    el.dataset.error = "false";
    return;
  }
  const vars = spec.vars ? {...spec.vars} : undefined;
  if (vars?.kindKey) vars.kind = tr(vars.kindKey);
  if (vars?.spinKey) vars.spin = tr(vars.spinKey);
  el.textContent = spec.text ?? tr(spec.key, vars);
  el.dataset.error = String(Boolean(spec.error));
}

function renderTddftView() {
  if (!tddftChartEl || !tddftTableEl) return;
  setSpectraStatus(tddftStatusEl, tddftStatusSpec);
  const states = tddftData?.states;
  if (!states?.length) {
    if (tddftViewBar) tddftViewBar.hidden = true;
    tddftChartEl.hidden = true;
    tddftChartEl.innerHTML = "";
    tddftTableEl.hidden = true;
    tddftTableEl.replaceChildren();
    lastTddftSvg = "";
    return;
  }
  if (tddftViewBar) tddftViewBar.hidden = false;
  const kind = tddftSpectrumKindSelect?.value === "ecd" ? "ecd" : "uvvis";
  const xAxis = tddftXAxisSelect?.value === "ev" ? "ev" : "nm";
  const fwhmEv = Number(tddftFwhmSlider?.value) || 0.4;
  if (tddftFwhmLabel) tddftFwhmLabel.textContent = fwhmEv.toFixed(2);
  if (kind === "ecd") {
    const curve = computeEcdCurve(states, {fwhmEv, xAxis});
    lastTddftSvg = renderEcdSvg(curve);
  } else {
    const curve = computeUvVisCurve(states, {fwhmEv, xAxis});
    lastTddftSvg = renderUvVisSvg(curve);
  }
  tddftChartEl.innerHTML = lastTddftSvg;
  tddftChartEl.hidden = !lastTddftSvg;

  const table = document.createElement("table");
  const head = table.createTHead().insertRow();
  for (const col of [
    tr("tddftColState"),
    tr("tddftColEv"),
    tr("tddftColNm"),
    tr("tddftColOsc"),
    tr("tddftColRot"),
    tr("tddftColHe"),
    tr("tddftColTrans"),
    tr("tddftColNto"),
  ]) {
    const th = document.createElement("th");
    th.scope = "col";
    th.textContent = col;
    head.append(th);
  }
  const body = table.createTBody();
  const prefix = tddftData.triplet ? "T" : "S";
  states.forEach((s, idx) => {
    const row = body.insertRow();
    row.insertCell().textContent = `${prefix}${s.index}`;
    row.insertCell().textContent = Number.isFinite(s.energyEv) ? s.energyEv.toFixed(3) : "—";
    row.insertCell().textContent = s.wavelengthNm > 0 ? s.wavelengthNm.toFixed(1) : "—";
    row.insertCell().textContent = Number.isFinite(s.oscillatorStrength) ? s.oscillatorStrength.toFixed(4) : "—";
    row.insertCell().textContent = Number.isFinite(s.rotatoryStrengthCgs40) ? s.rotatoryStrengthCgs40.toFixed(2) : "—";
    const heCell = row.insertCell();
    const he = s.holeElectron;
    if (he && Number.isFinite(he.sr)) {
      const badge = document.createElement("span");
      badge.className = "ct-badge";
      badge.dataset.kind = he.classification === "CT" ? "CT" : "LE";
      badge.textContent = he.classification === "CT" ? "CT" : "LE";
      heCell.append(
        document.createTextNode(`${he.dAngstrom.toFixed(2)} Å / ${he.sr.toFixed(2)} / ${he.tAngstrom.toFixed(2)} `),
        badge,
      );
    } else {
      heCell.textContent = "—";
    }
    row.insertCell().textContent = formatTransitionSummary(s.transitions, tddftData.nocc, 2);
    const ntoCell = row.insertCell();
    if (Array.isArray(s.ntoWeights) && s.ntoWeights.length) {
      const grp = document.createElement("span");
      grp.className = "nto-btn-group";
      const holeBtn = document.createElement("button");
      holeBtn.type = "button";
      holeBtn.className = "quiet nto-btn";
      holeBtn.textContent = tr("btnHoleNto");
      holeBtn.dataset.ntoState = String(idx);
      holeBtn.dataset.ntoKind = "0";
      holeBtn.addEventListener("click", () => requestNtoSurface(idx, 0, s.ntoWeights[0]));
      const elecBtn = document.createElement("button");
      elecBtn.type = "button";
      elecBtn.className = "quiet nto-btn";
      elecBtn.textContent = tr("btnElecNto");
      elecBtn.dataset.ntoState = String(idx);
      elecBtn.dataset.ntoKind = "1";
      elecBtn.addEventListener("click", () => requestNtoSurface(idx, 1, s.ntoWeights[0]));
      grp.append(holeBtn, elecBtn);
      ntoCell.append(grp);
    } else {
      ntoCell.textContent = "—";
    }
  });
  tddftTableEl.replaceChildren(table);
  tddftTableEl.hidden = false;
}

function renderPolarizabilityView() {
  if (!polBoxEl) return;
  setSpectraStatus(polStatusEl, polStatusSpec);
  if (!polData) {
    polBoxEl.hidden = true;
    polBoxEl.replaceChildren();
    return;
  }
  const summary = document.createElement("div");
  summary.className = "pol-summary-row";
  summary.textContent = `ᾱ = ${polData.isotropicBohr3.toFixed(4)} Bohr³ (${polData.isotropicAng3.toFixed(4)} Å³) · Δα = ${polData.anisotropyBohr3.toFixed(4)} Bohr³ (${polData.anisotropyAng3.toFixed(4)} Å³)`;
  const table = document.createElement("table");
  const head = table.createTHead().insertRow();
  for (const label of ["α (Bohr³)", "X", "Y", "Z"]) {
    const th = document.createElement("th");
    th.scope = "col";
    th.textContent = label;
    head.append(th);
  }
  const body = table.createTBody();
  ["X", "Y", "Z"].forEach((axis, r) => {
    const row = body.insertRow();
    row.insertCell().textContent = axis;
    for (let c = 0; c < 3; ++c) {
      row.insertCell().textContent = polData.tensorBohr3[r][c].toFixed(4);
    }
  });
  polBoxEl.replaceChildren(summary, table);
  polBoxEl.hidden = false;
}

function renderNmrView() {
  if (!nmrChartEl || !nmrTableEl) return;
  setSpectraStatus(nmrStatusEl, nmrStatusSpec);
  const atoms = nmrData?.atoms;
  if (!atoms?.length) {
    if (nmrNucleusSelect) nmrNucleusSelect.hidden = true;
    if (nmrModeSelect) nmrModeSelect.hidden = true;
    if (exportNmrSvgButton) exportNmrSvgButton.hidden = true;
    nmrChartEl.hidden = true;
    nmrChartEl.innerHTML = "";
    nmrTableEl.hidden = true;
    nmrTableEl.replaceChildren();
    lastNmrSvg = "";
    return;
  }
  const nuclei = availableNmrNuclei(atoms);
  if (nmrNucleusSelect) {
    const prev = nmrNucleusSelect.value;
    nmrNucleusSelect.replaceChildren();
    for (const nuc of nuclei) nmrNucleusSelect.add(new Option(nuc.label, nuc.id));
    if (nuclei.some(n => n.id === prev)) nmrNucleusSelect.value = prev;
    nmrNucleusSelect.hidden = !nuclei.length;
  }
  if (nmrModeSelect) nmrModeSelect.hidden = false;
  if (exportNmrSvgButton) exportNmrSvgButton.hidden = !nuclei.length;

  const useShift = nmrModeSelect?.value !== "shielding";
  if (nuclei.length && nmrNucleusSelect?.value) {
    const curve = computeNmrCurve(atoms, {nucleus: nmrNucleusSelect.value, useShift});
    lastNmrSvg = renderNmrSvg(curve);
    nmrChartEl.innerHTML = lastNmrSvg;
    nmrChartEl.hidden = !lastNmrSvg;
  } else {
    lastNmrSvg = "";
    nmrChartEl.hidden = true;
    nmrChartEl.innerHTML = "";
  }

  const table = document.createElement("table");
  const head = table.createTHead().insertRow();
  for (const col of [
    tr("nmrColAtom"),
    tr("nmrColShift"),
    tr("nmrColIso"),
    tr("nmrColDia"),
    tr("nmrColPara"),
    tr("nmrColAniso"),
  ]) {
    const th = document.createElement("th");
    th.scope = "col";
    th.textContent = col;
    head.append(th);
  }
  const body = table.createTBody();
  for (const a of atoms) {
    const row = body.insertRow();
    const sym = elements[a.atomicNumber] ?? `Z${a.atomicNumber}`;
    row.insertCell().textContent = `${sym}${a.atomIndex + 1}`;
    row.insertCell().textContent = Number.isFinite(a.shiftPpm) ? a.shiftPpm.toFixed(2) : "—";
    row.insertCell().textContent = a.isotropicPpm.toFixed(2);
    row.insertCell().textContent = a.diamagneticPpm.toFixed(2);
    row.insertCell().textContent = a.paramagneticPpm.toFixed(2);
    row.insertCell().textContent = a.anisotropyPpm.toFixed(2);
  }
  nmrTableEl.replaceChildren(table);
  nmrTableEl.hidden = false;
}

function renderSpectraPanel() {
  const eligible = isClosedShellResponseEligible();
  if (spectraEmptyEl) {
    spectraEmptyEl.hidden = eligible;
    spectraEmptyEl.textContent = result && !eligible
      ? tr("spectraClosedShellOnly")
      : tr("tabSpectraEmpty");
  }
  if (spectraWorkbenchEl) spectraWorkbenchEl.hidden = !eligible;
  const busy = Boolean(active || pendingTddft || pendingNto || pendingPol || pendingNmr || pendingRaman);
  if (runTddftButton) runTddftButton.disabled = !eligible || !ready || busy;
  if (runPolButton) runPolButton.disabled = !eligible || !ready || busy;
  if (runNmrButton) runNmrButton.disabled = !eligible || !ready || busy;
  if (runRamanButton) runRamanButton.disabled = !eligible || !ready || busy || !result?.vibrations?.modes?.length;
  if (ramanStatusEl) {
    ramanStatusEl.hidden = !ramanStatusSpec;
    setSpectraStatus(ramanStatusEl, ramanStatusSpec);
  }
  renderTddftView();
  renderPolarizabilityView();
  renderNmrView();
}

function requestNtoSurface(stateIndex, kind, weight) {
  if (!isClosedShellResponseEligible() || !ready || active || pendingNto) return;
  pendingNto = {id: ++nextId, stateIndex, kind, weight: weight ?? 0};
  tddftStatusSpec = {
    key: "ntoSampling",
    vars: {state: stateIndex + 1, kindKey: kind === 0 ? "ntoHoleName" : "ntoElecName"},
  };
  renderSpectraPanel();
  worker.postMessage({type: "nto", id: pendingNto.id, jobId: resultJobId, stateIndex, kind, pairIndex: 0});
}

/** Re-render translated result labels on language change without resetting cube or vibration state. */
function refreshResultLabels() {
  renderTsBanner();
  renderMetrics();
  renderProperties();
  renderEspAnalysis();
  if (espStatusSpec) setEspStatus(espStatusSpec);
  renderBondOrdersPanel();
  renderAdvancedChargesPanel();
  renderQtaimPanel();
  renderIgmhAtomTable();
  redrawIgmhCanvas();
  renderCdftPanel();
  renderConvergence();
  renderVibrationSpectrum();
  renderVibrationLabels();
  refreshOrbitalLabels();
  renderMoComposition();
  renderDosSpectrum();
  renderSpectraPanel();
  renderHistory();
  renderPreFlightDiagnostics();
  renderPostDiagnostics();
  renderStabilityBar();
  if (shareBannerSpec) renderShareBanner();
  if (siFeedbackSpec) setSiFeedback(siFeedbackSpec);
  if (diagramDialog?.open) renderDiagramStudio();
  draw();
}

function syncResultTabBadges() {
  const hasProps = Boolean(result?.properties);
  const hasVib = Boolean(result?.vibrations || result?.vibrationError);
  const hasSpectra = Boolean(tddftData || polData || nmrData || isClosedShellResponseEligible());
  const hasDetails = Boolean(result?.forces || logText || runHistory.length);
  const availability = {
    overview: Boolean(result),
    orbitals: Boolean(result?.orbitals),
    properties: hasProps,
    vibrations: hasVib,
    spectra: hasSpectra,
    details: hasDetails,
  };
  for (const btn of resultTabButtons) {
    const key = btn.dataset.resultTab;
    btn.dataset.hasData = String(Boolean(availability[key]));
  }
  if (propertyEmptyEl) propertyEmptyEl.hidden = hasProps;
  if (vibrationEmptyEl) vibrationEmptyEl.hidden = hasVib;
  if (detailsEmptyEl) detailsEmptyEl.hidden = hasDetails;
}

function selectResultTab(tabId) {
  if (!tabId) return;
  activeResultTab = tabId;
  for (const btn of resultTabButtons) {
    btn.setAttribute("aria-selected", String(btn.dataset.resultTab === tabId));
  }
  for (const panel of resultTabPanels) {
    panel.hidden = panel.dataset.resultPanel !== tabId;
  }
}

function selectInputTab(tabId) {
  if (!tabId) return;
  activeInputTab = tabId;
  for (const btn of inputTabButtons) {
    btn.setAttribute("aria-selected", String(btn.dataset.inputTab === tabId));
  }
  for (const panel of inputTabPanels) {
    panel.hidden = panel.dataset.inputPanel !== tabId;
  }
}

function applyTheme(nextTheme, {persist = false} = {}) {
  const theme = nextTheme === "dark" ? "dark" : "light";
  document.documentElement.dataset.theme = theme;
  const meta = document.querySelector('meta[name="theme-color"]');
  if (meta) meta.setAttribute("content", theme === "dark" ? "#0d1411" : "#eef2ec");
  if (themeToggle) themeToggle.setAttribute("aria-pressed", String(theme === "dark"));
  if (persist) writeStorage(themeKey, theme);
  redrawRealspaceCanvases();
}

function showResult() {
  byId("download").disabled = !result;
  byId("download-json").hidden = !result?.optimized;
  const interpretBtn = byId("agent-interpret-result");
  if (interpretBtn) interpretBtn.disabled = !result;
  byId("force-results").hidden = !result?.forces;
  showVibrations();
  showOrbitals();
  renderTsBanner();
  renderMetrics();
  renderProperties();
  renderConvergence();
  renderSpectraPanel();
  renderHistory();
  renderPostDiagnostics();
  renderStabilityBar();
  if (result?.forces) byId("forces").textContent = result.numbers.map((number, index) =>
    `${String(index + 1).padStart(2)} ${elements[number].padEnd(2)}  ${result.forces.slice(3 * index, 3 * index + 3).map(value => value.toExponential(7).padStart(14)).join(" ")}`
  ).join("\n");
  syncResultTabBadges();
  draw();
}

let lastCitationFeedbackKey = null;

function recordLog(job, started, state, result, error) {
  logText = makeJobLog(job, {result, duration: (performance.now() - started) / 1000, state, error});
  byId("job-log").textContent = logText;
  byId("log-results").hidden = false;
  syncResultTabBadges();
}

function applyEspColorScale() {
  if (!espVertexData || !surfaceMesh?.positive?.vertexCount || cube?.surfaceKind !== "esp") return;
  const bound = Number(espRangeSlider.value) / 1000;
  espMinLabel.textContent = `−${bound.toFixed(3)}`;
  espMaxLabel.textContent = `+${bound.toFixed(3)}`;
  const colors = mapEspToVertexColors(espVertexData.uniqueValues, espVertexData.indexOf, -bound, bound);
  // Create a shallow wrapper object so WebGL detects the changed mesh reference and re-uploads vertex colors.
  surfaceMesh = {
    ...surfaceMesh,
    positive: {...surfaceMesh.positive, colors},
    positiveColor: [1, 1, 1, 0.78],
  };
  draw();
}

function requestEspOnCurrentMesh() {
  if (!surfaceMesh?.positive?.vertexCount || !ready || active || resultJobId === undefined) return;
  const {uniquePositions, indexOf} = deduplicateVertices(surfaceMesh.positive.positions);
  // Keep a copy because uniquePositions.buffer is transferred to the worker below.
  const uniquePositionsCopy = new Float64Array(uniquePositions);
  const count = uniquePositions.length / 3;
  pendingEsp = {
    id: ++nextId,
    indexOf,
    uniquePositions: uniquePositionsCopy,
    positions: surfaceMesh.positive.positions,
    count,
  };
  espLegend.hidden = false;
  setEspStatus({key: "espEvaluating", vars: {count}});
  syncOverlayBar();
  worker.postMessage({type: "esp", id: pendingEsp.id, jobId: resultJobId, positions: uniquePositions},
    [uniquePositions.buffer]);
}

function requestDensitySurface(surfaceKind) {
  if (!ready || active || pendingDensity || pendingEsp || resultJobId === undefined || !result?.properties) return;
  const mode = surfaceKind === "spin" ? 1 : 0;
  // Toggle off if already displaying this exact surface kind.
  if (cube?.surfaceKind === surfaceKind) { selectCube(null); return; }
  // Reuse the cached total-density grid when switching between Density and ESP Surface.
  if (mode === 0 && cachedDensityVolume?.jobId === resultJobId) {
    slider.value = "34"; // 0.002 e/Bohr^3 GaussView standard vdW/ESP envelope
    selectCube({...cachedDensityVolume.volume, surfaceKind});
    return;
  }
  pendingDensity = {id: ++nextId, mode, surfaceKind};
  espLegend.hidden = surfaceKind !== "esp";
  if (surfaceKind === "esp") {
    setEspStatus({key: "espSamplingDensity"});
  }
  syncOverlayBar();
  worker.postMessage({type: "density", id: pendingDensity.id, jobId: resultJobId, mode});
}

function selectCube(input) {
  if (input) stopVibration();
  clearTimeout(surfaceTimer);
  pendingEsp = undefined;
  espVertexData = undefined;
  if (!input || input.surfaceKind !== "esp") {
    espAnalysis = null;
    renderEspAnalysis();
  }
  cube = input; surface = undefined; surfaceMesh = null;
  byId("surface-controls").hidden = !cube;
  byId("orbital-phase").hidden = !(cube?.orbital || cube?.surfaceKind === "spin" || cube?.surfaceKind === "dual");
  byId("download-cube").hidden = !(cube?.orbital || cube?.surfaceKind === "density" || cube?.surfaceKind === "spin" || cube?.surfaceKind === "esp" || cube?.surfaceKind === "dual");
  espLegend.hidden = cube?.surfaceKind !== "esp";
  if (espLegend.hidden) setEspStatus(null);
  if (!cube?.orbital) byId("orbital-tables").querySelector('[aria-pressed="true"]')?.setAttribute("aria-pressed", "false");
  syncOverlayBar();
  if (cube) refreshSurface();
  else draw();
}

function refreshSurface() {
  if (!cube) return;
  let value;
  if (cube.surfaceKind === "density" || cube.surfaceKind === "esp" || cube.surfaceKind === "spin") {
    // Logarithmic scale across [0.0002, 0.2] e/Bohr^3 (slider=34 -> 0.002 standard ESP/vdW surface).
    value = 0.0002 * Math.pow(1000, (Number(slider.value) - 1) / 99);
  } else if (cube.surfaceKind === "dual") {
    value = 0.0004 * Math.pow(200, (Number(slider.value) - 1) / 99);
  } else {
    value = Math.max(cube.maximum, -cube.minimum) * (Number(slider.value) / 100) ** 2;
  }
  byId("iso-label").textContent = `${cube.minimum < 0 ? "±" : ""}${value.toPrecision(3)}`;
  if (view.renderer() === "webgl2") {
    if (cube.surfaceKind === "dual") {
      surfaceMesh = extractDualDescriptorSurface(cube, value);
    } else {
      surfaceMesh = extractIsosurface(cube, value);
      if (cube.surfaceKind === "density") {
        surfaceMesh = {...surfaceMesh, positiveColor: [0.35, 0.72, 0.62, 0.56]};
      }
    }
    surface = undefined;
    if (cube.surfaceKind === "esp") {
      espVertexData = undefined;
      draw();
      requestEspOnCurrentMesh();
      return;
    }
  } else {
    surfaceMesh = null;
    surface = surfacePoints(cube, value);
  }
  draw();
}

function updateGeometry(clearCube = true, nextAtomCharges = null) {
  const detail = byId("input-detail");
  const prevCount = model?.numbers?.length ?? 0;
  markInputsStale({clearResult: true});
  if (!suppressTrajectoryClear) clearTrajectory();
  cachedOrbitalBasis = null;
  pendingOrbitalBasis = undefined;
  selectedMoForComp = null;
  espAnalysis = null;
  clearSelection();
  try {
    model = parseXYZ(xyz.value);
    atomCharges = Array.isArray(nextAtomCharges) && nextAtomCharges.length === model.numbers.length
      ? nextAtomCharges.slice()
      : null;
    geometryErrorSpec = undefined;
    detail.textContent = tr("atomCount", {count: model.numbers.length});
    detail.dataset.error = "false";
  } catch (error) {
    model = undefined;
    atomCharges = null;
    geometryErrorSpec = error?.code && translations.zh[error.code]
      ? {key: error.code, vars: error.vars}
      : {raw: error.message};
    detail.textContent = formatLocalizedError(error);
    detail.dataset.error = "true";
  }
  const rawXyz = String(xyz.value ?? "");
  if (activeMoleculeMeta.armed) {
    activeMoleculeMeta.armed = false;
  } else if (rawXyz !== activeMoleculeMeta.lastXyz) {
    // Geometry changed via a path without explicit SMILES metadata (preset, file drop,
    // undo/redo, conformer/history load); clear stale SMILES so Agent never sees old tags.
    activeMoleculeMeta.smiles = "";
    activeMoleculeMeta.source = "workbench";
  }
  activeMoleculeMeta.lastXyz = rawXyz;
  activeMoleculeMeta.revision += 1;
  activeMoleculeMeta.title = extractXyzTitle(rawXyz);
  if (!model || model.numbers.length !== prevCount) pinnedAnnotations = [];
  syncAnnotationControls();
  if (clearCube) selectCube(null);
  updatePointGroupBadge();
  showResult();
  if (activeAccuracyPreset !== "custom" && catalog.size) applyAccuracyPreset(activeAccuracyPreset);
  else syncMethod();
}

function syncGeomEditor() {
  if (activeEditMode !== "measure" || !model || selection.length < 2) {
    geomEditor.hidden = true;
    return;
  }
  const measured = measureSelection(model, selection);
  if (!measured) {
    geomEditor.hidden = true;
    return;
  }
  geomEditor.hidden = false;
  geomLabel.textContent = tr(
    measured.kind === "distance" ? "geomDistanceLabel"
      : measured.kind === "angle" ? "geomAngleLabel" : "geomDihedralLabel",
  );
  geomUnit.textContent = measured.unit;
  if (measured.kind === "distance") {
    geomValue.min = "0.2";
    geomValue.max = "50";
    geomValue.step = "any";
    geomValue.value = measured.value.toFixed(4);
    if (geomSlider) {
      geomSlider.min = "0.5";
      geomSlider.max = "5.0";
      geomSlider.step = "0.01";
      geomSlider.value = String(Math.max(0.5, Math.min(5.0, measured.value)));
    }
  } else if (measured.kind === "angle") {
    geomValue.min = "2";
    geomValue.max = "179";
    geomValue.step = "any";
    geomValue.value = measured.value.toFixed(2);
    if (geomSlider) {
      geomSlider.min = "30";
      geomSlider.max = "179";
      geomSlider.step = "0.5";
      geomSlider.value = String(Math.max(30, Math.min(179, measured.value)));
    }
  } else {
    geomValue.min = "-180";
    geomValue.max = "180";
    geomValue.step = "any";
    geomValue.value = measured.value.toFixed(2);
    if (geomSlider) {
      geomSlider.min = "-180";
      geomSlider.max = "180";
      geomSlider.step = "1";
      geomSlider.value = String(Math.max(-180, Math.min(180, measured.value)));
    }
  }
}

function clearSelection() {
  selection = [];
  byId("measurement").textContent = "";
  syncGeomEditor();
  syncAnnotationControls();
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
  return {
    xyz: xyz.value,
    charge: charge.value,
    spin: multiplicity.value,
    atomCharges: atomCharges ? atomCharges.slice() : null,
    keepView,
  };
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
  if (picked.length === 1) return tr("measurePickSecond", {atom: unit(picked[0])});
  const vec = (a, b) => [0, 1, 2].map(axis => b[axis] - a[axis]);
  const dot = (u, v) => u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
  const cross = (u, v) => [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
  const norm = u => Math.hypot(u[0], u[1], u[2]);
  const sep = currentLang === "en" ? ": " : "：";
  if (picked.length === 2) {
    const [left, right] = picked;
    const dist = norm(vec(atomPoint(left), atomPoint(right)));
    return `${unit(left)} – ${unit(right)}${sep}${dist.toFixed(4)} Å`;
  }
  if (picked.length === 3) {
    const [a, b, c] = picked;
    const u = vec(atomPoint(b), atomPoint(a)), v = vec(atomPoint(b), atomPoint(c));
    const denom = norm(u) * norm(v);
    const angle = denom > 1e-12 ? Math.acos(Math.max(-1, Math.min(1, dot(u, v) / denom))) * 180 / Math.PI : NaN;
    return `${unit(a)} – ${unit(b)} – ${unit(c)}${sep}${Number.isFinite(angle) ? `${angle.toFixed(2)}°` : "—"}`;
  }
  const [a, b, c, d] = picked;
  const b1 = vec(atomPoint(a), atomPoint(b));
  const b2 = vec(atomPoint(b), atomPoint(c));
  const b3 = vec(atomPoint(c), atomPoint(d));
  const n1 = cross(b1, b2), n2 = cross(b2, b3);
  const b2Norm = norm(b2);
  if (norm(n1) < 1e-12 || norm(n2) < 1e-12 || b2Norm < 1e-12) {
    return tr("measureCollinear", {atoms: `${unit(a)} – ${unit(b)} – ${unit(c)} – ${unit(d)}`});
  }
  const m1 = cross(n1, b2.map(v => v / b2Norm));
  const dihedral = Math.atan2(dot(m1, n2), dot(n1, n2)) * 180 / Math.PI;
  return `${unit(a)} – ${unit(b)} – ${unit(c)} – ${unit(d)}${sep}${dihedral.toFixed(2)}°`;
}

function editAt({index, point, target, moved, dragged}) {
  if (active || importing) return;
  const mode = activeEditMode, number = Number(element.value);
  if (mode === "move" ? index === undefined || !dragged
    : mode === "add" ? false
      : mode === "fragment" ? dragged
        : (index === undefined || dragged)) return;
  if (mode === "measure") {
    if (selection.length >= 4 || selection.includes(index)) clearSelection();
    selection.push(index);
    byId("measurement").textContent = formatMeasurement(selection);
    syncGeomEditor();
    syncAnnotationControls();
    draw(); return;
  }
  let numbers = [...(model?.numbers ?? [])], coordinates = [...(model?.coordinates ?? [])];
  if (mode === "add") {
    numbers.push(number);
    coordinates.push(...(index === undefined ? point : bondPosition(model, index, number, dragged ? target : undefined)));
  } else if (mode === "fragment") {
    ({numbers, coordinates} = attachFragment(model, activeFragment, index, point));
  } else if (mode === "move") coordinates.splice(index * 3, 3, ...moved);
  else if (mode === "replace") numbers[index] = number;
  else if (mode === "delete") { numbers.splice(index, 1); coordinates.splice(index * 3, 3); }
  const preservedAtomCharges = mode === "move" && atomCharges ? atomCharges.slice() : null;
  rememberGeometry(true); view.holdFit();
  markMoleculeMeta({source: `edit_3d_${mode}`, smiles: ""});
  xyz.value = numbers.length ? formatXYZ(numbers, coordinates, "Edited · Å") : "";
  updateGeometry(true, preservedAtomCharges); commitGeometrySnapshot(); repairSpin(); persistSession();
}

function runChemWorker(payload, runningKey, onSuccess) {
  if (active || importing) return;
  const current = smilesWorker ??= new Worker(new URL("./smiles-worker.mjs", import.meta.url), {type: "module"});
  let settleImport = () => {};
  const importPromise = new Promise(resolve => { settleImport = resolve; });
  pendingImportPromise = importPromise;
  const finishImport = () => {
    if (pendingImportPromise === importPromise) pendingImportPromise = null;
    settleImport();
  };
  importing = true; buttons(); messageKey(runningKey);
  current.onmessage = ({data}) => {
    if (current !== smilesWorker) { finishImport(); return; }
    importing = false;
    if (data.error) { buttons(); message(data.error, true); finishImport(); return; }
    try {
      onSuccess(data.result);
    } finally {
      finishImport();
    }
  };
  current.onerror = () => {
    if (current !== smilesWorker) { finishImport(); return; }
    current.terminate(); smilesWorker = undefined; importing = false; buttons();
    messageKey("smilesWorkerFailed", undefined, true);
    finishImport();
  };
  current.postMessage(payload);
}

function importSmiles(text) {
  const cleanSmiles = String(text ?? "").trim();
  if (!cleanSmiles) return;
  runChemWorker({action: "smiles", text: cleanSmiles}, "smilesRunning", ({numbers, coordinates, charge: formalCharge, atomCharges: importedCharges, relaxed}) => {
    rememberGeometry();
    markMoleculeMeta({source: "smiles", smiles: cleanSmiles});
    xyz.value = formatXYZ(numbers, coordinates, `OpenChemLib 3D (SMILES: ${cleanSmiles}) · Å`);
    charge.value = formalCharge; multiplicity.value = "1";
    updateGeometry(true, importedCharges); commitGeometrySnapshot(); repairSpin(); view.reset(); persistSession();
    messageKey(relaxed ? "smilesDoneRelaxed" : "smilesDoneUnrelaxed");
  });
}

function importMolfile(text, {forceConformer = false, filename = "", smilesHint = "", source = ""} = {}) {
  if (!text.trim()) return;
  runChemWorker({action: "molfile", text, forceConformer}, "smilesRunning", ({numbers, coordinates, charge: formalCharge, atomCharges: importedCharges, relaxed, preserved3d}) => {
    rememberGeometry();
    markMoleculeMeta({
      source: source || (filename ? "file_import" : "molfile"),
      smiles: smilesHint,
    });
    const titleLabel = filename
      ? `${filename} · Å`
      : (smilesHint ? `2D Sketch (${smilesHint}) · Å` : (preserved3d ? "Imported 3D · Å" : "OpenChemLib 3D · Å"));
    xyz.value = formatXYZ(numbers, coordinates, titleLabel);
    charge.value = formalCharge; multiplicity.value = "1";
    updateGeometry(true, importedCharges); commitGeometrySnapshot(); repairSpin(); view.reset(); persistSession();
    if (preserved3d && filename) messageKey("molImported3d", {name: filename});
    else messageKey(relaxed ? "smilesDoneRelaxed" : "smilesDoneUnrelaxed");
  });
}

function cleanGeometry() {
  if (!model || model.numbers.length < 2) return;
  runChemWorker(
    {action: "clean", numbers: model.numbers, coordinates: model.coordinates, atomCharges},
    "cleanRunning",
    ({numbers, coordinates, atomCharges: cleanedCharges, relaxed}) => {
      rememberGeometry(true); view.holdFit();
      xyz.value = formatXYZ(numbers, coordinates, "MMFF94 Cleaned · Å");
      updateGeometry(true, cleanedCharges); commitGeometrySnapshot(); repairSpin(); persistSession();
      messageKey(relaxed ? "cleanDone" : "cleanDoneUnconverged");
    },
  );
}

async function ensureSketcherLoaded() {
  if (!sketcherRuntime) {
    sketcherSmiles.textContent = tr("sketcherLoading");
    const base = new URL("./openchemlib-9.21.0/", import.meta.url);
    const [chem, response] = await Promise.all([
      import(new URL("openchemlib.js", base)),
      fetch(new URL("resources.json", base)),
    ]);
    if (!response.ok) throw new Error("Failed to load 2D sketcher resources.");
    chem.Resources.register(await response.json());
    sketcherRuntime = chem;
  }
  if (!sketcherEditor || sketcherEditor.isDestroyed) {
    sketcherHost.replaceChildren();
    sketcherEditor = new sketcherRuntime.CanvasEditor(sketcherHost);
    sketcherEditor.setOnChangeListener(() => updateSketcherSmiles());
  }
  return sketcherRuntime;
}

function updateSketcherSmiles() {
  if (!sketcherEditor || sketcherEditor.isDestroyed) {
    sketcherSmiles.textContent = "";
    return;
  }
  try {
    const mol = sketcherEditor.getMolecule();
    const smi = mol?.getAllAtoms() ? mol.toSmiles() : "";
    sketcherSmiles.textContent = smi ? `SMILES: ${smi}` : tr("sketcherSmilesEmpty");
  } catch {
    sketcherSmiles.textContent = "";
  }
}

async function openSketcher() {
  if (active || importing) return;
  if (!sketcherDialog.open) sketcherDialog.showModal();
  try {
    const chem = await ensureSketcherLoaded();
    const current = sketcherEditor.getMolecule();
    if (!current?.getAllAtoms() && model?.numbers.length && model.numbers.length <= 60) {
      sketcherEditor.setMolecule(geometryToOpenChemLibMolecule(chem, {...model, atomCharges}, {for2D: true}));
    }
    updateSketcherSmiles();
  } catch (error) {
    sketcherSmiles.textContent = error.message;
  }
}

function syncExpandButton() {
  const expanded = workspace.dataset.expanded === "true";
  const label = tr(expanded ? "collapseView" : "expandView");
  setButtonLabel(expandViewButton, label);
  expandViewButton.title = label;
  expandViewButton.setAttribute("aria-pressed", String(expanded));
}

function initialize(reuseCompiled = false) {
  const canReuse = Boolean(reuseCompiled && cachedWasm?.compiledModule && cachedWasm?.glueUrl &&
    (!disableThreads || !/generativeqc_web_mt\.mjs(?:$|[?#])/.test(cachedWasm.glueUrl)));
  ready = false; buttons();
  lastEngineSpec = {state: "loading", key: "engineLoading"};
  updateEngineBadge();
  wasmProgress.hidden = true;
  retryWasm.hidden = true; retryWasm.onclick = () => initialize(false);
  messageKey(canReuse ? "restartingWorkerReuse" : "startingWorker");
  let current;
  try {
    const workerUrl = new URL("./worker.mjs", import.meta.url);
    if (canReuse) workerUrl.searchParams.set("reuse", "1");
    if (disableThreads) workerUrl.searchParams.set("threads", "0");
    current = new Worker(workerUrl, {type: "module"});
  } catch (error) {
    showStartupFailure(error.message); return;
  }
  worker = current;
  attachWebGpuXcToWorker(current);
  let timer, stageKey = "stageWorkerStart";
  let attemptedThreaded = canReuse && /generativeqc_web_mt\.mjs(?:$|[?#])/.test(cachedWasm.glueUrl);
  const fallbackToSingleThread = () => {
    if (current !== worker) return;
    clearTimeout(timer);
    // Terminating the worker tears down any stalled or leaked nested pthread workers.
    current.terminate(); worker = undefined;
    cachedWasm = undefined;
    disableThreads = true;
    initialize(false);
  };
  const failed = reason => {
    if (current !== worker) return;
    clearTimeout(timer);
    current.terminate(); worker = undefined;
    if (canReuse) cachedWasm = undefined;
    const reasonText = typeof reason === "function" ? reason() : reason;
    if (active && !active.job?.remoteBackend) {
      if (active.isBatchStep) {
        const rejectStep = active.reject;
        active = undefined;
        rejectStep?.(new Error(reasonText));
      } else {
        recordLog(active.job, active.started, "Failed", undefined, reasonText);
        active = undefined;
      }
    }
    if (pendingOrbital) {
      pendingOrbital = undefined; byId("orbital-tables").removeAttribute("aria-busy");
      setOrbitalStatus({key: "orbitalWorkerStopped", error: true});
    }
    showStartupFailure(reason);
  };
  // A slow transfer can continue as long as it is making progress.
  const watch = seconds => {
    clearTimeout(timer);
    timer = setTimeout(() => {
      if (attemptedThreaded && !disableThreads) {
        fallbackToSingleThread();
        return;
      }
      const timedOutStageKey = stageKey;
      failed(() => tr("stageTimeout", {stage: tr(timedOutStageKey)}));
    }, seconds * 1000);
  };
  watch(30);
  current.onmessage = ({data}) => {
    if (current !== worker) return;
    if (!wasmReady && data.type === "startup-variant") {
      attemptedThreaded = Boolean(data.threaded);
      return;
    }
    if (data.type === "webgpu-xc-fallback") {
      if (data.reason === "device-lost") {
        webgpuXcState.available = false;
        webgpuXcState.sabReady = false;
        webgpuXcState.reason = "device-lost";
        updateEngineBadge();
      }
      return;
    }
    if (!wasmReady && data.type === "mt-fallback") {
      fallbackToSingleThread();
      return;
    }
    if (!wasmReady && data.type === "startup") {
      stageKey = {runtime: "stageRuntime", download: "stageDownload", compile: "stageCompile",
        instantiate: "stageInstantiate"}[data.stage] ?? "stageWorkerStart";
      const currentStageKey = stageKey;
      watch(data.stage === "compile" || data.stage === "instantiate" ? 60 : 30);
      if (backendMode !== "wasm") return;
      const downloading = data.stage === "download";
      const bytes = data.bytes;
      const total = data.total;
      wasmProgress.hidden = !downloading;
      if (downloading) {
        if (total) {
          // The network stage is not finished until the Worker consumes the stream.
          wasmProgress.value = Math.min(99, Math.floor(100 * bytes / total));
        } else {
          wasmProgress.removeAttribute("value");
        }
      }
      lastEngineSpec = {state: "loading", key: currentStageKey};
      setEngineLabel(tr(currentStageKey));
      messageRender(() => {
        let detail = "";
        if (downloading) {
          const received = (bytes / 1048576).toFixed(1);
          if (total) {
            const percent = Math.min(99, Math.floor(100 * bytes / total));
            detail = tr("stageDownloadPercent", {received, total: (total / 1048576).toFixed(1), percent});
          } else if (bytes) {
            detail = tr("stageDownloadReceived", {received});
          }
        }
        return tr("stageProgress", {stage: tr(currentStageKey), detail});
      });
      return;
    }
    if (!ready && data.type === "startup-error") {
      const failedStageKey = stageKey;
      const errorMessage = data.message;
      const hintCode = data.hint;
      failed(() => tr("stageFailed", {
        stage: tr(failedStageKey),
        message: errorMessage + (hintCode === "cacheRefresh" ? tr("cacheRefreshHint") : ""),
      }));
      return;
    }
    if (data.type === "ready") {
      clearTimeout(timer);
      mlipLoaded.clear();
      mlipBusy = false;
      if (mlipProgress) mlipProgress.hidden = true;
      wasmThreads = Number.isInteger(data.threads) && data.threads > 0 ? data.threads : 1;
      wasmStartupTelemetry = data.startup ?? null;
      wasmCatalogData = data.catalog;
      wasmReady = true;
      if (data.compiledModule && data.glueUrl) {
        cachedWasm = {compiledModule: data.compiledModule, glueUrl: data.glueUrl};
      }
      if (backendMode !== "wasm") return;
      try { loadCatalog(data.catalog); }
      catch (error) { failed(() => tr("catalogLoadFailed", {message: error.message})); return; }
      ready = true;
      lastEngineSpec = wasmThreads > 1
        ? {state: "ready", key: "engineReadyThreads", vars: {threads: wasmThreads}}
        : {state: "ready", key: "engineReady"};
      updateEngineBadge();
      messageKey(canReuse ? "readyAfterCancel" : "readyDefault");
      buttons(); return;
    }
    if (data.type === "orbital" || data.type === "orbital-error") {
      if (data.id !== pendingOrbital?.id) return;
      const {button, label, spin, index, downloadCube} = pendingOrbital;
      pendingOrbital = undefined;
      byId("orbital-tables").removeAttribute("aria-busy");
      if (data.type === "orbital-error") {
        setOrbitalStatus({raw: data.message, error: true}); return;
      }
      if (downloadCube && result) {
        const suffix = result.orbitals.channels.length === 1 ? "" : ["-alpha", "-beta"][spin];
        download(writeOrbitalCube(data.volume, `${result.method.toUpperCase()} ${result.basis} ${label}`),
          `generativeqc-mo-${index + 1}${suffix}.cube`, "text/plain");
        return;
      }
      byId("orbital-tables").querySelector('[aria-pressed="true"]')?.setAttribute("aria-pressed", "false");
      button?.setAttribute("aria-pressed", "true");
      const backend = data.backend ?? data.volume?.backend ?? "wasm-fp64";
      const elapsedMs = data.elapsedMs ?? data.volume?.elapsedMs;
      const backendLabel = backend === "webgpu" ? "WebGPU" : "WASM FP64";
      setOrbitalStatus(Number.isFinite(elapsedMs)
        ? {
          key: "orbitalShowingBackend",
          backend,
          vars: {label, grid: data.volume.sizes.join(" × "), backend: backendLabel, ms: elapsedMs.toFixed(1)},
        }
        : {key: "orbitalShowing", backend, vars: {label, grid: data.volume.sizes.join(" × ")}});
      selectCube({...data.volume, backend, orbital: {label, spin, index}});
      return;
    }
    if (data.type === "density" || data.type === "density-error") {
      if (data.id !== pendingDensity?.id) return;
      const {mode, surfaceKind} = pendingDensity;
      pendingDensity = undefined;
      syncOverlayBar();
      if (data.type === "density-error") {
        setEspStatus({raw: data.message, error: true});
        message(data.message, true);
        return;
      }
      if (mode === 0) cachedDensityVolume = {jobId: resultJobId, volume: data.volume};
      slider.value = surfaceKind === "spin" ? "44" : "34";
      if (surfaceKind !== "esp") {
        messageKey(surfaceKind === "spin" ? "spinDensityReady" : "densityReady", {
          grid: data.volume.sizes.join(" × "),
          ms: (data.elapsedMs ?? 0).toFixed(1),
        });
      }
      selectCube({...data.volume, surfaceKind});
      return;
    }
    if (data.type === "esp" || data.type === "esp-error") {
      if (data.id !== pendingEsp?.id) return;
      const {indexOf, uniquePositions, positions, count} = pendingEsp;
      pendingEsp = undefined;
      syncOverlayBar();
      if (data.type === "esp-error") {
        setEspStatus({raw: data.message, error: true});
        return;
      }
      const autoRange = defaultEspRange(data.values);
      espVertexData = {indexOf, uniqueValues: data.values, ...autoRange};
      espAnalysis = analyzeEspSurface({
        positions,
        uniquePositions,
        indexOf,
        uniqueValues: data.values,
      });
      renderEspAnalysis();
      const sliderVal = Math.max(5, Math.min(250, Math.round(autoRange.max * 1000)));
      espRangeSlider.value = String(sliderVal);
      setEspStatus({key: "espReady", vars: {count, ms: (data.elapsedMs ?? 0).toFixed(1)}});
      applyEspColorScale();
      return;
    }
    if (data.type === "plane" || data.type === "plane-error") {
      if (data.id !== pendingPlane?.id) return;
      const {fieldKind, planeSpec} = pendingPlane;
      pendingPlane = undefined;
      syncRealspacePanel();
      if (data.type === "plane-error") {
        if (realspacePlaneStatus) {
          realspacePlaneStatus.textContent = data.message;
          realspacePlaneStatus.dataset.error = "true";
        }
        return;
      }
      let vMin = Infinity, vMax = -Infinity;
      for (const v of data.values) {
        if (!Number.isFinite(v)) continue;
        if (v < vMin) vMin = v;
        if (v > vMax) vMax = v;
      }
      cachedPlaneResult = {
        jobId: resultJobId,
        fieldKind,
        planeSpec,
        values: data.values,
        elapsedMs: data.elapsedMs ?? 0,
        minStr: Number.isFinite(vMin) ? vMin.toPrecision(3) : "—",
        maxStr: Number.isFinite(vMax) ? vMax.toPrecision(3) : "—",
      };
      if (realspacePlaneStatus) realspacePlaneStatus.dataset.error = "false";
      if (realspacePlaneCanvas) realspacePlaneCanvas.hidden = false;
      if (exportRealspacePngButton) exportRealspacePngButton.disabled = false;
      redrawRealspaceCanvases();
      return;
    }
    if (data.type === "nci" || data.type === "nci-error") {
      if (data.id !== pendingNci?.id) return;
      pendingNci = undefined;
      syncOverlayBar();
      if (data.type === "nci-error") {
        if (realspaceNciStatus) {
          realspaceNciStatus.textContent = data.message;
          realspaceNciStatus.dataset.error = "true";
        }
        return;
      }
      cachedNciResult = {jobId: resultJobId, nciData: data.nciData, elapsedMs: data.elapsedMs ?? 0};
      applyCachedNciSurface(data.elapsedMs ?? 0);
      return;
    }
    if (data.type === "orbital-basis" || data.type === "orbital-basis-error") {
      if (data.id !== pendingOrbitalBasis?.id) return;
      const {jobId} = pendingOrbitalBasis;
      pendingOrbitalBasis = undefined;
      if (data.type === "orbital-basis" && jobId === resultJobId) {
        cachedOrbitalBasis = {jobId, basis: data.basis};
        syncMoldenExportButton();
        renderMoComposition();
        renderDosSpectrum();
      }
      return;
    }
    if (data.type === "tddft" || data.type === "tddft-error") {
      if (data.id !== pendingTddft?.id) return;
      pendingTddft = undefined;
      if (data.type === "tddft-error") {
        tddftStatusSpec = {text: data.message, error: true};
        settleAnalysisWaiters("tddft", new Error(data.message));
      } else {
        tddftData = data.result;
        tddftStatusSpec = {
          key: "tddftDone",
          vars: {
            model: data.result.formalModel,
            count: data.result.states.length,
            iters: data.result.iterations,
            sec: (data.result.wasmSeconds ?? 0).toFixed(2),
          },
        };
        settleAnalysisWaiters("tddft", null, data.result);
      }
      renderSpectraPanel();
      syncResultTabBadges();
      return;
    }
    if (data.type === "nto" || data.type === "nto-error") {
      if (data.id !== pendingNto?.id) return;
      const {stateIndex, kind, weight} = pendingNto;
      pendingNto = undefined;
      if (data.type === "nto-error") {
        tddftStatusSpec = {text: data.message, error: true};
      } else {
        const kindKey = kind === 0 ? "ntoHoleName" : "ntoElecName";
        tddftStatusSpec = {
          key: "ntoReady",
          vars: {
            state: stateIndex + 1,
            kindKey,
            weight: (weight * 100).toFixed(1),
            ms: (data.elapsedMs ?? 0).toFixed(1),
          },
        };
        if (cube?.surfaceKind) slider.value = "16";
        selectCube({...data.volume, orbital: {label: `S${stateIndex + 1} ${tr(kindKey)} NTO`, spin: 0, index: stateIndex}});
      }
      renderSpectraPanel();
      return;
    }
    if (data.type === "polarizability" || data.type === "polarizability-error") {
      if (data.id !== pendingPol?.id) return;
      pendingPol = undefined;
      if (data.type === "polarizability-error") {
        polStatusSpec = {text: data.message, error: true};
        settleAnalysisWaiters("polarizability", new Error(data.message));
      } else {
        polData = data.result;
        polStatusSpec = {
          key: "polDone",
          vars: {
            isoBohr: data.result.isotropicBohr3.toFixed(3),
            isoAng: data.result.isotropicAng3.toFixed(3),
            anisoBohr: data.result.anisotropyBohr3.toFixed(3),
            iters: data.result.cgIterations,
            sec: (data.result.wasmSeconds ?? 0).toFixed(2),
          },
        };
        settleAnalysisWaiters("polarizability", null, data.result);
      }
      renderSpectraPanel();
      syncResultTabBadges();
      return;
    }
    if (data.type === "nmr" || data.type === "nmr-error") {
      if (data.id !== pendingNmr?.id) return;
      pendingNmr = undefined;
      if (data.type === "nmr-error") {
        nmrStatusSpec = {text: data.message, error: true};
        settleAnalysisWaiters("nmr", new Error(data.message));
      } else {
        nmrData = data.result;
        nmrStatusSpec = {
          key: "nmrDone",
          vars: {
            model: data.result.gaugeModel,
            count: data.result.atoms.length,
            sec: (data.result.wasmSeconds ?? 0).toFixed(2),
          },
        };
        settleAnalysisWaiters("nmr", null, data.result);
      }
      renderSpectraPanel();
      syncResultTabBadges();
      return;
    }
    if (data.type === "raman" || data.type === "raman-error") {
      if (data.id !== pendingRaman?.id) return;
      pendingRaman = undefined;
      if (data.type === "raman-error") {
        ramanStatusSpec = {text: data.message, error: true};
        settleAnalysisWaiters("raman", new Error(data.message));
      } else if (result?.vibrations?.modes) {
        const modes = result.vibrations.modes;
        let maxAct = 0;
        for (const r of data.result.modes) {
          if (modes[r.modeIndex]) {
            modes[r.modeIndex].ramanActivityAng4Amu = r.ramanActivityAng4Amu;
            modes[r.modeIndex].depolarizationRatio = r.depolarizationRatio;
            if (r.ramanActivityAng4Amu > maxAct) maxAct = r.ramanActivityAng4Amu;
          }
        }
        if (vibSpectrumModeSelect) vibSpectrumModeSelect.value = "raman";
        ramanStatusSpec = {
          key: "ramanDone",
          vars: {
            count: data.result.modes.length,
            sec: (data.result.wasmSeconds ?? 0).toFixed(2),
            maxAct: maxAct.toFixed(1),
          },
        };
        renderVibrationSpectrum();
        settleAnalysisWaiters("raman", null, data.result);
      } else {
        settleAnalysisWaiters("raman", new Error("No vibrational modes available for Raman results."));
      }
      renderSpectraPanel();
      return;
    }
    if (data.type === "bond-orders" || data.type === "bond-orders-error") {
      if (data.id !== pendingBondOrders?.id) return;
      const {enable3d} = pendingBondOrders;
      pendingBondOrders = undefined;
      if (data.type === "bond-orders-error") {
        if (mwfnBoStatus) { mwfnBoStatus.textContent = data.message; mwfnBoStatus.dataset.error = "true"; }
        syncOverlayBar();
        settleAnalysisWaiters("bond-orders", new Error(data.message));
        return;
      }
      cachedBondOrders = {jobId: resultJobId, data: data.result, elapsedMs: data.elapsedMs ?? 0};
      if (enable3d) showBondOrders3d = true;
      renderBondOrdersPanel();
      syncOverlayBar();
      draw();
      settleAnalysisWaiters("bond-orders", null, data.result);
      return;
    }
    if (data.type === "advanced-charges" || data.type === "advanced-charges-error") {
      if (data.id !== pendingAdvCharges?.id) return;
      const {activateColor} = pendingAdvCharges;
      pendingAdvCharges = undefined;
      if (data.type === "advanced-charges-error") {
        if (mwfnChargesStatus) { mwfnChargesStatus.textContent = data.message; mwfnChargesStatus.dataset.error = "true"; }
        syncOverlayBar();
        settleAnalysisWaiters("advanced-charges", new Error(data.message));
        return;
      }
      cachedAdvCharges = {jobId: resultJobId, data: data.result, elapsedMs: data.elapsedMs ?? 0};
      if (activateColor) colorByCharge = true;
      renderAdvancedChargesPanel();
      syncOverlayBar();
      draw();
      settleAnalysisWaiters("advanced-charges", null, data.result);
      return;
    }
    if (data.type === "qtaim" || data.type === "qtaim-error") {
      if (data.id !== pendingQtaim?.id) return;
      const {enable3d} = pendingQtaim;
      pendingQtaim = undefined;
      if (data.type === "qtaim-error") {
        if (mwfnQtaimStatus) { mwfnQtaimStatus.textContent = data.message; mwfnQtaimStatus.dataset.error = "true"; }
        syncOverlayBar();
        settleAnalysisWaiters("qtaim", new Error(data.message));
        return;
      }
      cachedQtaim = {jobId: resultJobId, data: data.result, elapsedMs: data.elapsedMs ?? 0};
      if (enable3d) showQtaim3d = true;
      renderQtaimPanel();
      syncOverlayBar();
      draw();
      settleAnalysisWaiters("qtaim", null, data.result);
      return;
    }
    if (data.type === "igmh" || data.type === "igmh-error") {
      if (data.id !== pendingIgmh?.id) return;
      const {fragAFlags} = pendingIgmh;
      pendingIgmh = undefined;
      if (data.type === "igmh-error") {
        if (mwfnIgmhStatus) { mwfnIgmhStatus.textContent = data.message; mwfnIgmhStatus.dataset.error = "true"; }
        syncOverlayBar();
        settleAnalysisWaiters("igmh", new Error(data.message));
        return;
      }
      cachedIgmh = {jobId: resultJobId, igmhData: data.igmhData, fragAFlags, elapsedMs: data.elapsedMs ?? 0};
      applyCachedIgmhSurface();
      settleAnalysisWaiters("igmh", null, {stats: data.igmhData?.stats ?? null, sizes: data.igmhData?.sizes ?? null, elapsedMs: data.elapsedMs ?? 0});
      return;
    }
    if (data.type === "cdft" || data.type === "cdft-error") {
      if (data.id !== pendingCdft?.id) return;
      pendingCdft = undefined;
      if (data.type === "cdft-error") {
        if (mwfnCdftStatus) { mwfnCdftStatus.textContent = data.message; mwfnCdftStatus.dataset.error = "true"; }
        syncOverlayBar();
        settleAnalysisWaiters("cdft", new Error(data.message));
        return;
      }
      cachedCdft = {jobId: resultJobId, data: data.result, elapsedMs: data.elapsedMs ?? 0};
      renderCdftPanel();
      syncOverlayBar();
      settleAnalysisWaiters("cdft", null, data.result);
      return;
    }
    if (data.type === "dual-descriptor" || data.type === "dual-descriptor-error") {
      if (data.id !== pendingDualDesc?.id) return;
      pendingDualDesc = undefined;
      if (data.type === "dual-descriptor-error") {
        if (mwfnCdftStatus) { mwfnCdftStatus.textContent = data.message; mwfnCdftStatus.dataset.error = "true"; }
        syncOverlayBar();
        return;
      }
      slider.value = "42";
      if (mwfnCdftStatus) {
        mwfnCdftStatus.dataset.error = "false";
        mwfnCdftStatus.textContent = tr("mwfnCdftDualReady", {
          grid: data.volume.sizes.join("×"),
          ms: (data.elapsedMs ?? 0).toFixed(1),
        });
      }
      selectCube({...data.volume, surfaceKind: "dual"});
      return;
    }
    if (data.type === "mlip-progress") {
      mlipStatusSpec = {modelId: data.modelId, progress: data};
      if (mlipProgress) {
        mlipProgress.hidden = false;
        if (data.stage === "download" && data.total > 0) {
          mlipProgress.value = Math.min(99, Math.floor((100 * data.loaded) / data.total));
        } else {
          mlipProgress.removeAttribute("value");
        }
      }
      mirrorMlipProgressIntoBatchDialog("progress", data.modelId, data);
      renderMlipControls();
      syncProgressChrome();
      return;
    }
    if (data.type === "mlip-loaded") {
      mlipBusy = false;
      if (mlipProgress) mlipProgress.hidden = true;
      mlipLoaded.set(data.modelId, {manifest: data.manifest, source: data.source, cacheHit: data.cacheHit});
      mlipStatusSpec = null;
      mirrorMlipProgressIntoBatchDialog("loaded", data.modelId, data);
      renderMlipControls();
      syncPreOptControls();
      if (activeAccuracyPreset !== "custom" && catalog.size) applyAccuracyPreset(activeAccuracyPreset);
      else buttons();
      void refreshCachedMlipState();
      return;
    }
    if (data.type === "mlip-error") {
      mlipBusy = false;
      if (mlipProgress) mlipProgress.hidden = true;
      mlipStatusSpec = {modelId: data.modelId, error: true, message: data.message};
      mirrorMlipProgressIntoBatchDialog("error", data.modelId, data);
      renderMlipControls();
      buttons();
      return;
    }
    if (data.type === "mlip-cache-cleared") {
      mlipBusy = false;
      mlipLoaded.clear();
      cachedMlipModelId = null;
      mlipStatusSpec = {cleared: true};
      renderMlipControls();
      syncPreOptControls();
      if (activeAccuracyPreset !== "custom" && catalog.size) applyAccuracyPreset(activeAccuracyPreset);
      else buttons();
      return;
    }
    if (data.type === "stability" || data.type === "stability-error") {
      if (data.id !== pendingStability?.id) return;
      pendingStability = undefined;
      if (data.type === "stability-error") {
        stabilityResult = {error: data.message};
        renderStabilityBar();
        settleStabilityWaiters(new Error(data.message));
      } else {
        stabilityResult = {...data.stability, elapsedMs: data.elapsedMs};
        renderStabilityBar();
        settleStabilityWaiters(null, stabilityResult);
      }
      return;
    }
    if (!active || data.id !== active.id) return;
    if (data.type === "job-progress") {
      if (!active.isBatchStep) calculationProgress(data);
      return;
    }
    if (data.type !== "result" && data.type !== "error") return;
    if (active.isBatchStep) {
      const {resolve: resolveStep, reject: rejectStep} = active;
      active = undefined;
      if (data.type === "error") rejectStep(new Error(data.message));
      else resolveStep(data.result);
      return;
    }
    const {job, started} = active;
    active = undefined; previousResult = undefined; buttons();
    if (data.type === "error") {
      lastJobError = {message: data.message, job};
      recordLog(job, started, "Failed", undefined, data.message);
      renderPostDiagnostics();
      const mlipMemoryError = /MLIP evaluation failed with runtime code -4\b/.test(data.message);
      const memoryError = /^(?:std::bad_alloc|WASM memory limit reached\.|CPU integral tensor extent overflows size_t|packed (?:spherical ERI capacity exceeded|ERI (?:byte|triangular) count overflow))$/.test(data.message);
      if (mlipMemoryError) messageKey("errMlipMemoryLimit", undefined, true);
      else if (memoryError) messageKey("errMemoryLimit", undefined, true);
      else message(data.message, true);
      settleJobWaiters(new Error(data.message));
      return;
    }
    finalizeJobSuccess(job, started, data.id, data.result);
  };
  current.onerror = event => {
    event.preventDefault();
    if (!ready && attemptedThreaded && !disableThreads) {
      fallbackToSingleThread();
      return;
    }
    const failedStageKey = stageKey;
    const wasReady = ready;
    failed(event.message || (() => wasReady ? tr("workerStopped") : tr("stageWorkerError", {stage: tr(failedStageKey)})));
  };
  if (canReuse) {
    current.postMessage({type: "init", compiledModule: cachedWasm.compiledModule, glueUrl: cachedWasm.glueUrl});
  }
}

function finalizeJobSuccess(job, started, jobId, payload) {
  resultJobId = jobId;
  lastJobBasisData = job.basisData;
  lastCompletedJobPayload = job;
  cachedDensityVolume = undefined;
  cachedOrbitalBasis = null;
  pendingOrbitalBasis = undefined;
  selectedMoForComp = null;
  pendingDensity = undefined;
  pendingEsp = undefined;
  espVertexData = undefined;
  resetRealspaceUi();
  espAnalysis = null;
  pendingTddft = pendingNto = pendingPol = pendingNmr = pendingRaman = undefined;
  tddftData = polData = nmrData = null;
  tddftStatusSpec = polStatusSpec = nmrStatusSpec = ramanStatusSpec = null;
  rejectAllAnalysisWaiters();
  pendingStability = undefined;
  stabilityResult = null;
  lastJobError = null;
  lastSubmittedJob = job;
  result = {
    ...payload,
    method: job.method,
    basis: isBuiltinBasisMethod(job.method) ? null : job.basis,
    auxiliaryBasis: job.auxiliaryBasis ?? null,
    scfDensityFitting: Boolean(job.scfDensityFitting),
    grid: job.grid,
    numbers: job.numbers,
    charge: job.charge,
    multiplicity: job.multiplicity,
    remoteBackend: Boolean(job.remoteBackend),
    serverDevice: payload.serverDevice ?? job.serverDevice ?? null,
    citation: buildCitationMetadata(job),
  };
  const gap = homoLumoGapEv(result.orbitals);
  runHistory.unshift({
    method: result.method,
    basis: result.basis,
    charge: result.charge,
    multiplicity: result.multiplicity,
    energy: result.energy,
    gapEv: gap ? gap.gapEv : null,
    wasmSeconds: result.wasmSeconds,
  });
  if (runHistory.length > 20) runHistory.pop();
  if (result.optimized) {
    rememberGeometry(); clearSelection();
    xyz.value = formatXYZ(result.numbers, result.coordinates, result.task === "ts" ? "TS Optimized · Å" : "Optimized · Å");
    commitGeometrySnapshot();
    model = parseXYZ(xyz.value); updatePointGroupBadge(); selectCube(null); buttons(); persistSession();
    if (Array.isArray(result.trajectory) && result.trajectory.length > 1) {
      trajectoryPlayer.load(result.numbers, result.trajectory, {startIndex: result.trajectory.length - 1});
    } else {
      clearTrajectory();
    }
  } else {
    clearTrajectory();
  }
  recordLog(job, started, "Converged", result);
  clearResultStale();
  showResult();
  requestOrbitalBasisForCurrentJob();
  persistCompletedCalculation(job, result, logText);
  if (result.remoteBackend) {
    messageKey("remoteConvergedStatus", {
      server: result.wasmSeconds.toFixed(2),
      total: ((performance.now() - started) / 1000).toFixed(2),
    });
  } else {
    messageKey("convergedStatus", {
      wasm: result.wasmSeconds.toFixed(2),
      total: ((performance.now() - started) / 1000).toFixed(2),
    });
  }
  const resultHeading = byId("result-title");
  if (resultHeading && typeof resultHeading.scrollIntoView === "function") {
    const rect = resultHeading.getBoundingClientRect();
    if (rect.top < 0 || rect.bottom > window.innerHeight) {
      const reduced = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
      resultHeading.scrollIntoView({behavior: reduced ? "auto" : "smooth", block: "nearest"});
    }
  }
  settleJobWaiters(null, result);
}

async function connectRemoteServer() {
  if (active) return;
  let normalized;
  try {
    normalized = normalizeServerUrl(remoteUrl.value);
    remoteUrl.value = normalized;
    writeStorage(remoteUrlKey, normalized);
  } catch (error) {
    remoteReady = false;
    ready = false;
    lastEngineSpec = {state: "error", key: "remoteEngineError"};
    updateEngineBadge();
    setRemoteStatus({key: "remoteConnectFailed", vars: {message: error.message}, error: true});
    messageKey("remoteConnectFailed", {message: error.message}, true);
    buttons();
    return;
  }
  remoteReady = false;
  ready = false;
  wasmProgress.hidden = true;
  retryWasm.hidden = true;
  lastEngineSpec = {state: "loading", key: "remoteEngineConnecting"};
  updateEngineBadge();
  setRemoteStatus({key: "remoteConnecting"});
  messageKey("remoteConnecting");
  buttons();
  try {
    const token = remoteToken.value;
    const [health, serverCatalog] = await Promise.all([
      checkServerHealth(normalized, {token}),
      fetchServerCatalog(normalized, {token}),
    ]);
    if (backendMode !== "remote") return;
    remoteDevice = String(health.device || "cpu").toLowerCase();
    loadCatalog(serverCatalog);
    remoteReady = true;
    ready = true;
    lastEngineSpec = {state: "ready", key: "remoteEngineReady", vars: {device: remoteDevice.toUpperCase()}};
    updateEngineBadge();
    setRemoteStatus({key: "remoteConnected", vars: {device: remoteDevice.toUpperCase()}});
    messageKey("remoteConnected", {device: remoteDevice.toUpperCase()});
    buttons();
  } catch (error) {
    if (backendMode !== "remote") return;
    remoteReady = false;
    ready = false;
    lastEngineSpec = {state: "error", key: "remoteEngineError"};
    updateEngineBadge();
    setRemoteStatus({key: "remoteConnectFailed", vars: {message: error.message}, error: true});
    messageKey("remoteConnectFailed", {message: error.message}, true);
    buttons();
  }
}

function switchBackend(nextMode) {
  const mode = nextMode === "remote" ? "remote" : "wasm";
  if (computeBackend) computeBackend.value = mode;
  if (mode === backendMode) {
    syncEngineDialogCards();
    return;
  }
  backendMode = mode;
  syncEngineDialogCards();
  if (mode === "remote") {
    connectRemoteServer();
    return;
  }
  setRemoteStatus(null);
  if (wasmReady && wasmCatalogData) {
    loadCatalog(wasmCatalogData);
    ready = true;
    lastEngineSpec = wasmThreads > 1
      ? {state: "ready", key: "engineReadyThreads", vars: {threads: wasmThreads}}
      : {state: "ready", key: "engineReady"};
    updateEngineBadge();
    messageKey("readyDefault");
    buttons();
  } else {
    initialize(false);
  }
}

function showStartupFailure(reason) {
  wasmReady = false;
  if (backendMode !== "wasm") return;
  ready = false; buttons();
  wasmProgress.hidden = true;
  lastEngineSpec = {state: "error", key: "engineUnavailable"};
  updateEngineBadge();
  if (typeof reason === "function") messageRender(reason, true);
  else message(reason, true);
  retryWasm.hidden = false;
}

function submit(geometry, {task = null} = {}) {
  if (!model || !ready || active || importing || batchTask) return;
  if (!charge.checkValidity() || !multiplicity.checkValidity() || !charge.value || !multiplicity.value) {
    messageKey("errChargeSpin", undefined, true); return;
  }
  const isTs = task === "ts";
  const group = catalog.get(method.value);
  const spinVal = Number(multiplicity.value);
  const spinMode = activeSpinMode();
  const selected = chooseMethod(group, spinVal, spinMode);
  if (!selected?.cpu || ((geometry || isTs) && !selected.forces)) return;
  if (method.value && preferredMethod !== method.value) {
    preferredMethod = method.value;
    persistSession();
  }
  if (group.dft && !grid.checkValidity()) { messageKey("errGridLevel", undefined, true); return; }
  let solvationConfig = {active: false, id: "none", dielectric: 1.0};
  if (!isMlipMethod(selected.name) && solventSelect) {
    try {
      solvationConfig = resolveSolventConfig(solventSelect.value, solventEpsilon?.value);
    } catch {
      messageKey("errSolventEps", undefined, true);
      return;
    }
  }
  const isRemote = backendMode === "remote";
  const mlipSelected = isMlipMethod(selected.name);
  const executeRemotely = isRemote && !mlipSelected;
  if (isRemote && mlipSelected && !worker) {
    messageKey("mlipWasmRequired", undefined, true);
    return;
  }
  const isUnrestrictedMeanField = selected.name === "uhf" || selected.name.endsWith("-uks") || selected.name.startsWith("libxc-uks:");
  const brokenSymmetry = spinMode === "unrestricted" && spinVal === 1 && isUnrestrictedMeanField;
  const restrictedOpen = spinMode === "restricted_open" && spinVal > 1;
  if (executeRemotely && (brokenSymmetry || restrictedOpen || selected.name === "casscf")) {
    const en = currentLang === "en";
    message(
      en
        ? "CASSCF, ROHF/ROKS, and broken-symmetry singlet UHF/UKS currently run on the local WebAssembly engine. Switch Engine to Local WASM."
        : "CASSCF、ROHF/ROKS 与破缺对称单重态 UHF/UKS 目前仅支持本地 WebAssembly 引擎，请将计算引擎切换为本地 WASM。",
      true,
    );
    return;
  }
  const canScfDf = supportsScfDf(group, selected);
  const job = {...model, method: selected.name, basis: isBuiltinBasisMethod(selected.name) ? "" : (selected.basis || basis.value), charge: Number(charge.value),
    multiplicity: spinVal, withForces: selected.forces && checkbox.checked,
    brokenSymmetry,
    restrictedOpen,
    ...(selected.name === "casscf" ? {casscf: activeCasscfSpace()} : {}),
    optimize: Boolean(geometry) || isTs,
    ...(isTs ? {task: "ts"} : {}),
    accuracyPreset: activeAccuracyPreset,
    xtbPreOptimize: Boolean(geometry && !isTs && useXtbPreOpt.checked && !useXtbPreOpt.disabled),
    preOptEngine: useMlipPreOpt?.checked !== false ? "auto" : "xtb",
    wasmThreads,
    startupTelemetry: wasmStartupTelemetry,
    scfDensityFittingAvailable: canScfDf,
    remoteBackend: executeRemotely,
    serverDevice: executeRemotely ? remoteDevice : undefined,
    ...(solvationConfig.active ? {solvation: solvationConfig} : {}),
    ...(mlipSelected ? {
      mlipConfig: {mirror: mlipMirror?.value || "auto", customUrl: mlipCustomUrl?.value.trim() || ""},
    } : {}),
    ...(group.dft ? {grid: Number(grid.value)} : {}),
    lang: currentLang};
  if (isTs) {
    const kelvin = temperature.valueAsNumber;
    job.vibrationTemperature = Number.isFinite(kelvin) && kelvin > 0 ? kelvin : 298.15;
  } else if (vibrationToggle.checked && !vibrationToggle.disabled) {
    const kelvin = temperature.valueAsNumber;
    if (!Number.isFinite(kelvin) || kelvin <= 0) { messageKey("errTemperature", undefined, true); return; }
    job.vibrationTemperature = kelvin;
  }
  if (selected.auxiliary) {
    job.auxiliaryBasis = auxiliaryBasis.value;
    job.scfDensityFitting = false;
  } else if (canScfDf && useScfDf.checked) {
    job.auxiliaryBasis = auxiliaryBasis.value;
    job.scfDensityFitting = true;
  }
  const solverOptions = {};
  if (maxScfIter.value.trim()) {
    const val = Number(maxScfIter.value);
    if (!Number.isInteger(val) || val < 1 || val > 2000) { messageKey("errMaxScf", undefined, true); return; }
    solverOptions.maxScfIterations = val;
  }
  if (maxOptSteps.value.trim()) {
    const val = Number(maxOptSteps.value);
    if (!Number.isInteger(val) || val < 1 || val > 500) { messageKey("errMaxOpt", undefined, true); return; }
    solverOptions.maxOptSteps = val;
  }
  if (energyTol.value.trim()) {
    const val = Number(energyTol.value);
    if (!Number.isFinite(val) || val <= 0 || val >= 1) { messageKey("errEnergyTol", undefined, true); return; }
    solverOptions.energyTolerance = val;
  }
  if (densityTol.value.trim()) {
    const val = Number(densityTol.value);
    if (!Number.isFinite(val) || val <= 0 || val >= 1) { messageKey("errDensityTol", undefined, true); return; }
    solverOptions.densityTolerance = val;
  }
  if (optForceTol.value.trim()) {
    const val = Number(optForceTol.value);
    if (!Number.isFinite(val) || val < 1e-6 || val >= 1) { messageKey("errOptForceTol", undefined, true); return; }
    solverOptions.optForceTolerance = val;
  }
  if (Object.keys(solverOptions).length) job.solverOptions = solverOptions;
  const coverageError = validateBasisElementCoverage({
    methodId: selected.name,
    methodFixedBasis: selected.basis || "",
    basisId: basis.value,
    basisLabel: extraBases.get(basis.value) ?? extendedBuiltinBases.get(String(basis.value ?? "").toLowerCase()) ?? basis.value,
    numbers: model.numbers,
    parsedBasis: usesExternalBasis() ? pickedBasis() : null,
    isBuiltinMethod: isBuiltinBasisMethod(selected.name),
    lang: currentLang,
  });
  if (coverageError) {
    message(coverageError, true);
    return;
  }
  if (!isBuiltinBasisMethod(selected.name) && !selected.basis && usesExternalBasis()) {
    const data = pickedBasis();
    if (!data) return;
    try {
      const packed = packBasis(data, model.numbers, basisRepresentation.value);
      job.basis = extraBases.get(basis.value) ?? data.name;
      job.basisId = basis.value;
      job.basisData = packed.data;
      job.basisRepresentation = packed.representation;
      job.basisVersion = data.version;
      if (executeRemotely) {
        job.basisJson = basis.value === "local-bse" ? customBasisRawText : presetRawTexts.get(basis.value);
      }
    } catch (error) { message(error.message, true); return; }
  }
  const electrons = electronCount(job.numbers, job.charge);
  if (electrons < 1 || job.multiplicity > electrons + 1 || (electrons + job.multiplicity) % 2 === 0) {
    messageKey("errElectronSpin", undefined, true); return;
  }
  clearResultStale();
  previousResult = result;
  result = null; showResult();
  const jobId = ++nextId;
  const runEstimate = computeCurrentCostEstimate({optimize: Boolean(geometry) || isTs, tsMode: isTs});
  active = {job, id: jobId, started: performance.now(), estimate: runEstimate};
  buttons();
  if (executeRemotely) {
    const controller = new AbortController();
    remoteAbort = controller;
    messageKey(isTs ? "remoteRunningTsOpt" : geometry ? "remoteRunningOptimize" : "remoteRunningSinglePoint", {method: job.method.toUpperCase()});
    executeRemoteJob(remoteUrl.value, job, {
      token: remoteToken.value,
      signal: controller.signal,
      onProgress: progressEvent => {
        if (active && active.id === jobId) calculationProgress(progressEvent);
      },
    })
      .then(remoteResult => {
        if (!active || active.id !== jobId) return;
        const {job: doneJob, started} = active;
        active = undefined; remoteAbort = null; previousResult = undefined; buttons();
        finalizeJobSuccess(doneJob, started, jobId, remoteResult);
      })
      .catch(error => {
        if (!active || active.id !== jobId) return;
        const {job: failedJob, started} = active;
        active = undefined; remoteAbort = null; previousResult = undefined; buttons();
        if (error?.name === "AbortError") {
          settleJobWaiters(new Error("Calculation aborted."));
          return;
        }
        recordLog(failedJob, started, "Failed", undefined, error.message);
        message(error.message, true);
        settleJobWaiters(error);
      });
    return;
  }
  messageKey(isTs ? "runningTsOpt" : geometry ? "runningOptimize" : "runningSinglePoint", {method: job.method.toUpperCase()});
  worker.postMessage({job, id: active.id});
}

function applyInteropHints(parsed) {
  if (parsed.methodHint && catalog.size) {
    const key = parsed.methodHint.toLowerCase();
    for (const [groupKey] of catalog) {
      if (groupKey.toLowerCase() === key) {
        preferredMethod = groupKey;
        setCustomAccuracyPreset();
        break;
      }
    }
  }
  if (parsed.basisHint) {
    const norm = parsed.basisHint.toLowerCase();
    const match = [...basis.options].find(opt => opt.value.toLowerCase() === norm || opt.textContent.toLowerCase() === norm);
    if (match) {
      basis.value = match.value;
      defaultBasis = match.value;
      setCustomAccuracyPreset();
    }
  }
}

function applyImportedWavefunctionPreview(parsed, formatLabel, fileName) {
  rememberGeometry();
  xyz.value = formatXYZ(parsed.numbers, parsed.coordinates, `${parsed.title || fileName} · Å`);
  if (Number.isInteger(parsed.charge)) charge.value = String(parsed.charge);
  if (Number.isInteger(parsed.multiplicity) && parsed.multiplicity >= 1) {
    multiplicity.value = String(parsed.multiplicity);
  }
  commitGeometrySnapshot();
  updateGeometry();
  if (!Number.isInteger(parsed.multiplicity)) repairSpin();
  applyInteropHints(parsed);
  syncMethod();
  if (parsed.orbitals?.channels?.length) {
    resultJobId = undefined;
    cachedOrbitalBasis = null;
    result = {
      energy: 0,
      iterations: 0,
      residual: 0,
      wasmSeconds: 0,
      method: parsed.methodHint || formatLabel.toLowerCase(),
      basis: parsed.basisHint || formatLabel,
      numbers: parsed.numbers,
      coordinates: parsed.coordinates,
      charge: Number(charge.value),
      multiplicity: Number(multiplicity.value),
      orbitals: parsed.orbitals,
      importedWavefunction: true,
    };
    showResult();
    selectResultTab("orbitals");
    const totalMos = parsed.orbitals.channels.reduce((sum, ch) => sum + ch.energies.length, 0);
    messageKey("importedInteropOrbitals", {
      name: fileName,
      format: formatLabel,
      atoms: parsed.numbers.length,
      mos: totalMos,
    });
  } else {
    messageKey("importedInterop", {
      name: fileName,
      format: formatLabel,
      atoms: parsed.numbers.length,
      charge: charge.value,
      mult: multiplicity.value,
    });
  }
  persistSession();
}

async function open(input) {
  if (!input || active || importing) return;
  try {
    const text = await input.text();
    if (active || importing) return;
    if (/\.smi(les)?$/i.test(input.name)) {
      smiles.value = text.trim().split(/\s+/, 1)[0]; importSmiles(smiles.value); return;
    }
    if (/\.(mol|sdf)$/i.test(input.name)) {
      importMolfile(text, {filename: input.name}); return;
    }
    if (/\.molden$/i.test(input.name)) {
      applyImportedWavefunctionPreview(parseMolden(text), "Molden", input.name);
      return;
    }
    if (/\.fchk$/i.test(input.name)) {
      applyImportedWavefunctionPreview(parseFchk(text), "FCHK", input.name);
      return;
    }
    if (/\.(gjf|com)$/i.test(input.name)) {
      applyImportedWavefunctionPreview(parseGjfInput(text), "GJF", input.name);
      return;
    }
    if (/\.inp$/i.test(input.name)) {
      applyImportedWavefunctionPreview(parseOrcaInput(text), "INP", input.name);
      return;
    }
    if (/\.gqc\.json$/i.test(input.name) || (/\.json$/i.test(input.name) && text.includes('"generativeqc-project"'))) {
      const imported = importGqcArchive(text);
      rememberGeometry();
      xyz.value = imported.xyz;
      charge.value = String(imported.charge);
      multiplicity.value = String(imported.multiplicity);
      if (imported.method) preferredMethod = imported.method;
      if (imported.basis) defaultBasis = imported.basis;
      if (imported.grid !== undefined) grid.value = String(imported.grid);
      if (imported.reactionProfile) diagramProfile = structuredClone(imported.reactionProfile);
      commitGeometrySnapshot();
      updateGeometry();
      if (imported.resultSummary && Number.isFinite(imported.resultSummary.energyEh)) {
        resultJobId = undefined;
        result = {
          energy: imported.resultSummary.energyEh,
          iterations: imported.resultSummary.iterations ?? 0,
          residual: imported.resultSummary.residual ?? 0,
          optimized: Boolean(imported.resultSummary.optimized),
          wasmSeconds: imported.resultSummary.wasmSeconds ?? 0,
          forces: imported.resultSummary.forces ?? undefined,
          orbitals: imported.resultSummary.orbitals ?? undefined,
          vibrations: imported.resultSummary.vibrations ?? undefined,
          properties: Number.isFinite(imported.resultSummary.dipoleNormDebye)
            ? {
              dipoleNormDebye: imported.resultSummary.dipoleNormDebye,
              mullikenCharges: imported.resultSummary.mullikenCharges ?? undefined,
            }
            : undefined,
          method: imported.method,
          basis: imported.basis || null,
          numbers: imported.numbers,
          coordinates: imported.coordinates,
          charge: imported.charge,
          multiplicity: imported.multiplicity,
        };
        showResult();
      }
      syncMethod();
      persistSession();
      messageKey("importedGqcJson", {
        name: input.name,
        atoms: imported.numbers.length,
        method: (imported.method || "pbe").toUpperCase(),
      });
      return;
    }
    if (/\.cub(e)?$/i.test(input.name)) {
      const volume = parseCube(text);
      rememberGeometry();
      xyz.value = formatXYZ(volume.numbers, volume.coordinates, "From Cube · Å");
      commitGeometrySnapshot();
      updateGeometry(); selectCube(volume);
      repairSpin(); persistSession();
      messageKey("openedFile", {name: input.name});
    } else {
      const parsed = parseMultiFrameXYZ(text);
      rememberGeometry();
      if (parsed.multiFrame) {
        const firstFrame = parsed.frames[0];
        xyz.value = formatXYZ(parsed.numbers, firstFrame.coordinates, firstFrame.comment || `${input.name} · Frame 1`);
        commitGeometrySnapshot();
        suppressTrajectoryClear = true;
        try { updateGeometry(); } finally { suppressTrajectoryClear = false; }
        trajectoryPlayer.load(parsed.numbers, parsed.frames, {startIndex: 0});
        repairSpin(); persistSession();
        messageKey("trajLoadedFile", {name: input.name, count: parsed.frames.length});
      } else {
        xyz.value = text;
        commitGeometrySnapshot();
        updateGeometry();
        repairSpin(); persistSession();
        messageKey("openedFile", {name: input.name});
      }
    }
  } catch (error) {
    if (error?.code && translations.zh[error.code]) messageKey(error.code, error.vars, true);
    else message(error.message, true);
  }
}

document.querySelectorAll("[data-preset]").forEach(button => button.addEventListener("click", () => {
  rememberGeometry();
  const radical = button.dataset.preset === "oh";
  xyz.value = presets[button.dataset.preset]; charge.value = "0";
  multiplicity.value = radical ? "2" : "1";
  commitGeometrySnapshot();
  view.reset();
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
  markMoleculeMeta({source: "xyz_edit", smiles: ""});
  updateGeometry(); repairSpin(); persistSession();
});
function commitFilteredMethod({clearFilter = false, focusSelect = false} = {}) {
  methodInteractedWhileFiltered = false;
  if (!method.value) return;
  const changed = preferredMethod !== method.value;
  preferredMethod = method.value;
  if (clearFilter) methodFilter.value = "";
  if (changed) {
    userLockedLowVibGrid = false;
    vibAutoUpgradedGrid = false;
    clearReactionMethodUserSelection();
    setCustomAccuracyPreset();
    markInputsStale({clearResult: false});
  }
  if (vibrationToggle.checked) maybeAutoUpgradeVibGrid();
  syncMethod();
  persistSession();
  if (focusSelect) method.focus();
}

for (const control of [method, basis, basisRepresentation, charge, multiplicity, spinReference, casscfElectrons, casscfOrbitals, grid]) if (control) control.addEventListener("change", () => {
  if (control === method && method.value) {
    preferredMethod = method.value;
    methodInteractedWhileFiltered = false;
    userLockedLowVibGrid = false;
    vibAutoUpgradedGrid = false;
    clearReactionMethodUserSelection();
    setCustomAccuracyPreset();
  }
  if (control === basis) {
    defaultBasis = basis.value; basisError = undefined; basisRepresentation.value = "";
    setCustomAccuracyPreset();
  }
  if (control === basisRepresentation || control === grid) setCustomAccuracyPreset();
  if (control === grid) {
    const val = Number(grid.value);
    if (vibrationToggle.checked && Number.isFinite(val) && val < 4) {
      userLockedLowVibGrid = true;
      vibAutoUpgradedGrid = false;
    } else if (Number.isFinite(val) && val >= 4) {
      userLockedLowVibGrid = false;
    }
  }
  if (control === charge && atomCharges && atomCharges.reduce((s, c) => s + c, 0) !== Number(charge.value)) {
    atomCharges = null;
  }
  if (control === charge || control === basis) repairSpin();
  markInputsStale({clearResult: false});
  if ((control === charge || control === multiplicity) && activeAccuracyPreset !== "custom" && catalog.size) {
    applyAccuracyPreset(activeAccuracyPreset);
  } else {
    if (control === method && vibrationToggle.checked) maybeAutoUpgradeVibGrid();
    syncMethod();
  }
  persistSession();
});
for (const control of [charge, multiplicity, casscfElectrons, casscfOrbitals, grid]) if (control) control.addEventListener("input", () => {
  if (control === grid) {
    setCustomAccuracyPreset();
    const val = Number(grid.value);
    if (vibrationToggle.checked && Number.isFinite(val) && val < 4) {
      userLockedLowVibGrid = true;
      vibAutoUpgradedGrid = false;
    }
  }
  if (control === charge) {
    if (atomCharges && atomCharges.reduce((s, c) => s + c, 0) !== Number(charge.value)) atomCharges = null;
    repairSpin();
  }
  markInputsStale({clearResult: false});
  if ((control === charge || control === multiplicity) && activeAccuracyPreset !== "custom" && catalog.size) {
    applyAccuracyPreset(activeAccuracyPreset);
  } else {
    syncMethod();
  }
});
methodFilter.addEventListener("input", () => {
  methodInteractedWhileFiltered = false;
  syncMethod();
});
methodFilter.addEventListener("keydown", event => {
  if (event.key === "Enter" && method.value) {
    event.preventDefault();
    commitFilteredMethod({clearFilter: true, focusSelect: true});
  } else if (event.key === "Escape" && methodFilter.value) {
    event.preventDefault();
    methodFilter.value = "";
    methodInteractedWhileFiltered = false;
    syncMethod();
  }
});
// Selecting the already-highlighted first filtered option does not fire `change`;
// track explicit interaction on `#method` so that choice persists after clearing the filter.
method.addEventListener("pointerdown", () => {
  if (methodFilter.value.trim() && method.value) methodInteractedWhileFiltered = true;
});
method.addEventListener("keydown", event => {
  if (event.key === "Escape") {
    methodInteractedWhileFiltered = false;
  } else if (event.key === "Enter" && methodFilter.value.trim() && method.value) {
    commitFilteredMethod();
  }
});
method.addEventListener("blur", () => {
  if (methodInteractedWhileFiltered && methodFilter.value.trim() && method.value) {
    commitFilteredMethod();
  }
  methodInteractedWhileFiltered = false;
});
useScfDf.addEventListener("change", () => {
  // Remember explicit user toggles so switching methods/bases does not fight them.
  scfDfUserOverride = useScfDf.checked;
  setCustomAccuracyPreset();
  markInputsStale({clearResult: false});
  syncMethod();
});
auxiliaryBasis.addEventListener("change", () => {
  auxBasisUserOverride = true;
  setCustomAccuracyPreset();
  markInputsStale({clearResult: false});
});
optForceTol.addEventListener("input", () => {
  setCustomAccuracyPreset();
  markInputsStale({clearResult: false});
});
useXtbPreOpt.addEventListener("change", () => {
  setCustomAccuracyPreset();
  syncPreOptControls();
  markInputsStale({clearResult: false});
  persistSession();
});
useMlipPreOpt?.addEventListener("change", () => {
  if (activeAccuracyPreset !== "custom" && catalog.size) applyAccuracyPreset(activeAccuracyPreset);
  markInputsStale({clearResult: false});
  persistSession();
});
for (const btn of accuracyPresetButtons) {
  btn.addEventListener("click", () => {
    if (btn.disabled) return;
    userLockedLowVibGrid = false;
    vibAutoUpgradedGrid = false;
    markInputsStale({clearResult: false});
    applyAccuracyPreset(btn.dataset.accuracyPreset, {persist: true, collapseDrawer: true});
    if (vibrationToggle.checked) { maybeAutoUpgradeVibGrid(); buttons(); }
  });
}
wireRadioGroupKeyboard(accuracyPresetButtons, btn => {
  userLockedLowVibGrid = false;
  vibAutoUpgradedGrid = false;
  markInputsStale({clearResult: false});
  applyAccuracyPreset(btn.dataset.accuracyPreset, {persist: true, collapseDrawer: true});
  if (vibrationToggle.checked) { maybeAutoUpgradeVibGrid(); buttons(); }
});
for (const btn of uiModeButtons) {
  btn.addEventListener("click", () => applyUiMode(btn.dataset.uiMode, {persist: true}));
}
wireRadioGroupKeyboard(uiModeButtons, btn => applyUiMode(btn.dataset.uiMode, {persist: true}));
presetConfigToggle?.addEventListener("click", () => {
  methodDrawerExpanded = !methodDrawerExpanded;
  syncMethodDrawer();
});
for (const btn of inputTabButtons) {
  btn.addEventListener("click", () => selectInputTab(btn.dataset.inputTab));
}
for (const btn of resultTabButtons) {
  btn.addEventListener("click", () => selectResultTab(btn.dataset.resultTab));
}
themeToggle?.addEventListener("click", () => {
  const current = document.documentElement.dataset.theme === "dark" ? "dark" : "light";
  applyTheme(current === "dark" ? "light" : "dark", {persist: true});
});
computeBackend.addEventListener("change", () => switchBackend(computeBackend.value));
remoteConnect.addEventListener("click", () => {
  if (backendMode !== "remote") {
    computeBackend.value = "remote";
    switchBackend("remote");
  } else {
    connectRemoteServer();
  }
});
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
    if (input.size > 64 * 1024 * 1024) throw new Error(tr("errBasisTooLarge"));
    const text = await input.text();
    if (active || importing || basisFile.disabled) return;
    customBasis = parseBasis(text, input.name);
    customBasisRawText = text;
    const existing = basis.querySelector('option[value="local-bse"]');
    if (existing) existing.textContent = tr("basisLocal", {name: customBasis.name});
    defaultBasis = "local-bse";
    basisRepresentation.value = "";
    setCustomAccuracyPreset();
    syncMethod(); basis.value = defaultBasis;
    result = null; showResult(); syncMethod(); repairSpin();
    messageKey("importedBasis", {name: customBasis.name});
  } catch (error) { message(error.message, true); }
});
byId("smiles-form").addEventListener("submit", event => { event.preventDefault(); importSmiles(smiles.value); });
byId("stop-smiles").addEventListener("click", () => {
  smilesWorker?.terminate(); smilesWorker = undefined; importing = false; buttons(); messageKey("smilesStopped");
});
element.replaceChildren(...elements.slice(1).map((symbol, index) => new Option(`${index + 1} ${symbol}`, index + 1)));
element.value = "6";
function syncRadioGroup(groupButtons, isChecked) {
  let checkedIndex = -1;
  for (let i = 0; i < groupButtons.length; ++i) {
    const checked = Boolean(isChecked(groupButtons[i]));
    groupButtons[i].setAttribute("aria-checked", String(checked));
    if (checked) checkedIndex = i;
  }
  const tabStop = checkedIndex >= 0 ? checkedIndex : 0;
  for (let i = 0; i < groupButtons.length; ++i) {
    groupButtons[i].tabIndex = i === tabStop ? 0 : -1;
  }
}
function wireRadioGroupKeyboard(groupButtons, onSelect) {
  for (let i = 0; i < groupButtons.length; ++i) {
    groupButtons[i].addEventListener("keydown", event => {
      let nextIndex = -1;
      if (event.key === "ArrowRight" || event.key === "ArrowDown") {
        nextIndex = (i + 1) % groupButtons.length;
      } else if (event.key === "ArrowLeft" || event.key === "ArrowUp") {
        nextIndex = (i - 1 + groupButtons.length) % groupButtons.length;
      } else if (event.key === "Home") {
        nextIndex = 0;
      } else if (event.key === "End") {
        nextIndex = groupButtons.length - 1;
      } else if (event.key === " " || event.key === "Enter") {
        event.preventDefault();
        if (!groupButtons[i].disabled) onSelect(groupButtons[i]);
        return;
      } else {
        return;
      }
      event.preventDefault();
      const target = groupButtons[nextIndex];
      if (!target || target.disabled) return;
      onSelect(target);
      target.focus();
    });
  }
}
function syncElementChips() {
  syncRadioGroup(elementQuickButtons, btn => btn.dataset.element === element.value);
}
function syncFragmentChips() {
  syncRadioGroup(fragmentQuickButtons, btn => btn.dataset.fragment === activeFragment);
}
function editorMode() {
  const instructions = {move: tr("helpMove"), rotate: tr("helpRotate"), add: tr("helpAdd"),
    fragment: tr("helpFragment"), replace: tr("helpReplace"), delete: tr("helpDelete"), measure: tr("helpMeasure")};
  syncRadioGroup(editModeButtons, btn => btn.dataset.editMode === activeEditMode);
  viewport.dataset.mode = activeEditMode;
  byId("view-help").textContent = instructions[activeEditMode];
  const showElements = activeEditMode === "add" || activeEditMode === "replace";
  const showFragments = activeEditMode === "fragment";
  byId("element-control").hidden = !showElements;
  byId("fragment-control").hidden = !showFragments;
  subPalette.hidden = !showElements && !showFragments;
  syncElementChips();
  syncFragmentChips();
  view.setMode(activeEditMode); clearSelection(); draw(); buttons();
}
function selectEditMode(nextMode) {
  if (!nextMode || nextMode === activeEditMode) return;
  activeEditMode = nextMode;
  editorMode();
}
for (const btn of editModeButtons) {
  btn.addEventListener("click", () => {
    if (btn.disabled) return;
    selectEditMode(btn.dataset.editMode);
  });
}
wireRadioGroupKeyboard(editModeButtons, btn => selectEditMode(btn.dataset.editMode));
function selectElementChip(btn) {
  element.value = btn.dataset.element;
  syncElementChips();
}
for (const btn of elementQuickButtons) {
  btn.addEventListener("click", () => {
    if (btn.disabled) return;
    selectElementChip(btn);
  });
}
wireRadioGroupKeyboard(elementQuickButtons, selectElementChip);
element.addEventListener("change", syncElementChips);
function selectFragmentChip(btn) {
  activeFragment = btn.dataset.fragment;
  syncFragmentChips();
}
for (const btn of fragmentQuickButtons) {
  btn.addEventListener("click", () => {
    if (btn.disabled) return;
    selectFragmentChip(btn);
  });
}
wireRadioGroupKeyboard(fragmentQuickButtons, selectFragmentChip);
const modeShortcuts = ["move", "rotate", "add", "fragment", "replace", "delete", "measure"];
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && historySidebarOpen && !sketcherDialog.open && !engineDialog?.open && !scanDialog?.open && !reactionDialog?.open && !builderStudioDialog?.open && !diagramDialog?.open) {
    event.preventDefault();
    setHistorySidebarOpen(false);
    return;
  }
  if (event.ctrlKey || event.metaKey || event.altKey || active || importing || batchTask || vibrationFrame ||
      sketcherDialog.open || engineDialog?.open || scanDialog?.open || reactionDialog?.open || builderStudioDialog?.open || diagramDialog?.open) return;
  if (event.target?.closest?.("input, textarea, select, [contenteditable]")) return;
  const idx = Number(event.key) - 1;
  if (Number.isInteger(idx) && idx >= 0 && idx < modeShortcuts.length) {
    selectEditMode(modeShortcuts[idx]);
  }
});
cleanGeometryButton.addEventListener("click", cleanGeometry);
expandViewButton.addEventListener("click", () => {
  workspace.dataset.expanded = workspace.dataset.expanded === "true" ? "false" : "true";
  syncExpandButton();
  draw();
});
byId("open-sketcher").addEventListener("click", openSketcher);
byId("open-sketcher-view").addEventListener("click", openSketcher);
byId("sketcher-close").addEventListener("click", () => sketcherDialog.close());
byId("sketcher-cancel").addEventListener("click", () => sketcherDialog.close());
byId("sketcher-clear").addEventListener("click", () => {
  sketcherEditor?.clearAll();
  updateSketcherSmiles();
});
byId("sketcher-load-current").addEventListener("click", async () => {
  if (!model?.numbers.length) return;
  try {
    const chem = await ensureSketcherLoaded();
    sketcherEditor.setMolecule(geometryToOpenChemLibMolecule(chem, {...model, atomCharges}, {for2D: true}));
    updateSketcherSmiles();
  } catch (error) { sketcherSmiles.textContent = error.message; }
});
document.querySelectorAll("[data-sketch-smiles]").forEach(button => button.addEventListener("click", async () => {
  try {
    const chem = await ensureSketcherLoaded();
    const mol = chem.Molecule.fromSmiles(button.dataset.sketchSmiles);
    mol.inventCoordinates();
    sketcherEditor.setMolecule(mol);
    updateSketcherSmiles();
  } catch (error) { sketcherSmiles.textContent = error.message; }
}));
byId("sketcher-apply").addEventListener("click", () => {
  if (!sketcherEditor || sketcherEditor.isDestroyed) return;
  const mol = sketcherEditor.getMolecule();
  if (!mol?.getAllAtoms()) {
    sketcherSmiles.textContent = tr("sketcherEmpty");
    return;
  }
  try {
    const smi = mol.toSmiles();
    if (smi) smiles.value = smi;
    const molfile = mol.toMolfile();
    sketcherDialog.close();
    importMolfile(molfile, {forceConformer: true, smilesHint: smi || "", source: "sketcher_ocl"});
  } catch (error) {
    sketcherSmiles.textContent = error.message;
  }
});
let geomSliderDragSaved = false;
function applyInternalCoordEdit(indices, targetVal, {checkpoint = true, keepSelection = true} = {}) {
  if (!model || !indices || indices.length < 2 || indices.length > 4 || active || importing) return false;
  let updated;
  if (indices.length === 2) updated = setBondLength(model, indices[0], indices[1], targetVal);
  else if (indices.length === 3) updated = setBondAngle(model, indices[0], indices[1], indices[2], targetVal);
  else updated = setDihedralAngle(model, indices[0], indices[1], indices[2], indices[3], targetVal);
  const savedSelection = keepSelection ? selection.slice() : [];
  const savedAtomCharges = atomCharges ? atomCharges.slice() : null;
  if (checkpoint) rememberGeometry(true);
  view.holdFit();
  xyz.value = formatXYZ(updated.numbers, updated.coordinates, "Adjusted · Å");
  updateGeometry(true, savedAtomCharges);
  if (checkpoint) commitGeometrySnapshot();
  if (keepSelection) {
    selection = savedSelection;
    byId("measurement").textContent = formatMeasurement(selection);
    syncGeomEditor();
    syncAnnotationControls();
  }
  draw(); repairSpin(); persistSession();
  return true;
}

geomSlider?.addEventListener("pointerdown", () => { geomSliderDragSaved = false; });
geomSlider?.addEventListener("input", () => {
  if (!model || selection.length < 2 || active || importing) return;
  const targetVal = Number(geomSlider.value);
  if (!Number.isFinite(targetVal)) return;
  try {
    if (!geomSliderDragSaved) {
      rememberGeometry(true);
      geomSliderDragSaved = true;
    }
    applyInternalCoordEdit(selection, targetVal, {checkpoint: false, keepSelection: true});
    geomValue.value = selection.length === 2 ? targetVal.toFixed(4) : targetVal.toFixed(2);
  } catch { /* Ignore degenerate intermediate values while sliding. */ }
});
geomSlider?.addEventListener("change", () => {
  if (geomSliderDragSaved) {
    commitGeometrySnapshot();
    geomSliderDragSaved = false;
    messageKey("geomUpdated");
  }
});

geomEditor.addEventListener("submit", event => {
  event.preventDefault();
  if (!model || selection.length < 2 || active || importing) return;
  const targetVal = Number(geomValue.value);
  try {
    if (applyInternalCoordEdit(selection, targetVal, {checkpoint: true, keepSelection: true})) {
      messageKey("geomUpdated");
    }
  } catch (error) {
    message(error.message, true);
  }
});

// ---- Built-in Offline 2D Sketcher, 3D Geometry/Fragment Studio & 2-Molecule Complex Assembler ----
let sketch2dCtrl = null;
let activeBuilderTab = "sketch2d";
let studioGeomDragSaved = false;
let complexHostSnapshot = null;

function setBuilderStudioTab(tab) {
  const normalized = ["sketch2d", "geom3d", "complex"].includes(tab) ? tab : "sketch2d";
  // If leaving complex tab without merging, restore original host geometry preview.
  if (activeBuilderTab === "complex" && normalized !== "complex") restoreComplexPreview();
  activeBuilderTab = normalized;
  for (const btn of studioTabButtons) {
    btn.setAttribute("aria-selected", String(btn.dataset.builderTab === normalized));
  }
  for (const panel of studioTabPanels) {
    panel.hidden = panel.dataset.builderPanel !== normalized;
  }
  if (normalized === "sketch2d") {
    ensureSketch2dReady();
    requestAnimationFrame(() => sketch2dCtrl?.render());
  } else if (normalized === "geom3d") {
    syncStudioGeom3dPanel();
  } else if (normalized === "complex") {
    initComplexTab();
  }
}

function updateSketch2dStatus(summary) {
  if (!sketch2dInfo) return;
  if (!summary || !summary.heavyCount) {
    sketch2dInfo.textContent = tr("sketch2dEmptyHint");
  } else {
    const qStr = summary.totalCharge > 0 ? `+${summary.totalCharge}` : String(summary.totalCharge);
    sketch2dInfo.textContent = tr("sketch2dSummaryText", {
      formula: summary.formula,
      mass: summary.mass.toFixed(2),
      total: summary.totalAtoms,
      charge: qStr,
    });
  }
  if (sketch2dUndoBtn) sketch2dUndoBtn.disabled = !sketch2dCtrl?.graph.canUndo();
  if (sketch2dRedoBtn) sketch2dRedoBtn.disabled = !sketch2dCtrl?.graph.canRedo();
}

function syncSketch2dToolButtons() {
  if (!sketch2dCtrl) return;
  const tool = sketch2dCtrl.getTool();
  const el = sketch2dCtrl.getElement();
  for (const btn of document.querySelectorAll("[data-s2d-tool]")) {
    btn.setAttribute("aria-pressed", String(btn.dataset.s2dTool === tool));
  }
  for (const btn of document.querySelectorAll("[data-s2d-el]")) {
    btn.setAttribute("aria-pressed", String(btn.dataset.s2dEl === el));
  }
  for (const btn of document.querySelectorAll("[data-s2d-ring]")) {
    btn.setAttribute("aria-pressed", String(`ring:${btn.dataset.s2dRing}` === tool));
  }
  for (const btn of document.querySelectorAll("[data-s2d-group]")) {
    btn.setAttribute("aria-pressed", String(`group:${btn.dataset.s2dGroup}` === tool));
  }
}

function ensureSketch2dReady() {
  if (!sketch2dCanvas) return;
  if (!sketch2dCtrl) {
    sketch2dCtrl = createSketcher2D(sketch2dCanvas, {
      onChange: summary => {
        sketch2dDirty = Boolean(summary?.heavyCount > 0);
        updateSketch2dStatus(summary);
      },
    });
    updateSketch2dStatus(sketch2dCtrl.graph.summary());
    syncSketch2dToolButtons();
  }
}

async function applySketch2dToCanvas({cleanWithXtb = false} = {}) {
  ensureSketch2dReady();
  if (!sketch2dCtrl || !sketch2dCtrl.graph.atoms.length) {
    sketch2dInfo.textContent = tr("sketcherEmpty");
    return;
  }
  try {
    const built = convert2dGraphTo3d(sketch2dCtrl.graph);
    sketch2dDirty = false;
    rememberGeometry();
    clearSelection();
    markMoleculeMeta({source: "sketch2d", smiles: ""});
    xyz.value = formatXYZ(built.numbers, built.coordinates, `2D Sketch (${built.formula || `${built.numbers.length}a`}) · Å`);
    charge.value = String(built.charge);
    multiplicity.value = String(built.multiplicity);
    updateGeometry(true);
    commitGeometrySnapshot();
    repairSpin();
    view.reset();
    persistSession();
    builderStudioDialog?.close();
    if (!cleanWithXtb || !ready || active || importing) {
      messageKey("s2dSentStatus", {
        formula: built.formula || `${built.numbers.length} atoms`,
        atoms: built.numbers.length,
        ms: built.elapsedMs.toFixed(1),
      });
      return;
    }
    // Optional fast GFN2-xTB relaxation right after embedding.
    messageKey("s2dSentXtbRunning", {formula: built.formula || `${built.numbers.length} atoms`});
    const xtbTask = {cancelled: false, abortController: null};
    batchTask = xtbTask;
    buttons();
    try {
      const xtbRes = await executeBatchStep({
        numbers: built.numbers,
        coordinates: built.coordinates,
        charge: Number(charge.value) || 0,
        multiplicity: Number(multiplicity.value) || 1,
        method: "gfn2-xtb",
        basis: "",
        withForces: false,
        optimize: true,
        remoteBackend: backendMode === "remote",
        solverOptions: {maxOptSteps: 40, optForceTolerance: 5e-4},
      }, xtbTask);
      if (!xtbTask.cancelled && Array.isArray(xtbRes?.coordinates) && xtbRes.coordinates.length === built.coordinates.length) {
        rememberGeometry(true);
        view.holdFit();
        xyz.value = formatXYZ(built.numbers, xtbRes.coordinates, "2D Sketch + GFN2-xTB · Å");
        updateGeometry(true);
        commitGeometrySnapshot();
        persistSession();
        messageKey("s2dSentXtbDone", {
          steps: xtbRes.iterations ?? 0,
          seconds: (xtbRes.wasmSeconds ?? 0).toFixed(2),
        });
      }
    } catch (xtbErr) {
      message(xtbErr?.message || String(xtbErr), true);
    } finally {
      if (batchTask === xtbTask) batchTask = null;
      buttons();
    }
  } catch (error) {
    if (sketch2dInfo) sketch2dInfo.textContent = error?.message || String(error);
  }
}

function parseStudioGeomIndices() {
  if (!model || !studioGeomAtoms) return [];
  return parseAtomIndices(studioGeomAtoms.value, model.numbers.length) ?? [];
}

function syncStudioGeom3dPanel() {
  if (!model || !studioGeomAtoms) return;
  if (selection.length >= 2 && selection.length <= 4) {
    studioGeomAtoms.value = selection.map(i => i + 1).join(" ");
  } else if (!studioGeomAtoms.value.trim() && model.numbers.length >= 2) {
    const adj = inferAdjacency(model.numbers, model.coordinates);
    const j = adj[0]?.[0] ?? 1;
    studioGeomAtoms.value = `1 ${j + 1}`;
  }
  syncStudioGeomSliderFromInput();
  if (studioTargetAtom) {
    const defaultIdx = selection.length ? selection[selection.length - 1] + 1 : 1;
    const cur = Math.max(1, Math.min(model.numbers.length, Number(studioTargetAtom.value) || defaultIdx));
    studioTargetAtom.max = String(model.numbers.length);
    studioTargetAtom.value = String(selection.length ? defaultIdx : cur);
    syncStudioTargetAtomDesc();
  }
}

function syncStudioTargetAtomDesc() {
  if (!model || !studioTargetAtom || !studioTargetAtomDesc) return;
  const idx = Number(studioTargetAtom.value);
  if (!Number.isInteger(idx) || idx < 1 || idx > model.numbers.length) {
    studioTargetAtomDesc.textContent = "";
    return;
  }
  studioTargetAtomDesc.textContent = tr("studioTargetAtomInfo", {
    idx,
    el: elements[model.numbers[idx - 1]] || "?",
    total: model.numbers.length,
  });
}

function syncStudioGeomSliderFromInput() {
  if (!studioGeomSlider || !studioGeomValue || !studioGeomReadout) return;
  const indices = parseStudioGeomIndices();
  const measured = indices.length >= 2 ? measureSelection(model, indices) : null;
  if (!measured) {
    studioGeomSlider.disabled = true;
    studioGeomValue.disabled = true;
    studioGeomReadout.textContent = "—";
    return;
  }
  studioGeomSlider.disabled = false;
  studioGeomValue.disabled = false;
  studioGeomUnit.textContent = measured.unit;
  if (measured.kind === "distance") {
    studioGeomSlider.min = "0.5"; studioGeomSlider.max = "5.0"; studioGeomSlider.step = "0.01";
    studioGeomValue.min = "0.2"; studioGeomValue.max = "50"; studioGeomValue.step = "0.01";
    studioGeomSlider.value = String(Math.max(0.5, Math.min(5.0, measured.value)));
    studioGeomValue.value = measured.value.toFixed(3);
    studioGeomReadout.textContent = `${measured.value.toFixed(3)} Å`;
  } else if (measured.kind === "angle") {
    studioGeomSlider.min = "30"; studioGeomSlider.max = "179"; studioGeomSlider.step = "0.5";
    studioGeomValue.min = "2"; studioGeomValue.max = "179"; studioGeomValue.step = "0.5";
    studioGeomSlider.value = String(Math.max(30, Math.min(179, measured.value)));
    studioGeomValue.value = measured.value.toFixed(1);
    studioGeomReadout.textContent = `${measured.value.toFixed(1)}°`;
  } else {
    studioGeomSlider.min = "-180"; studioGeomSlider.max = "180"; studioGeomSlider.step = "1";
    studioGeomValue.min = "-180"; studioGeomValue.max = "180"; studioGeomValue.step = "1";
    studioGeomSlider.value = String(Math.max(-180, Math.min(180, measured.value)));
    studioGeomValue.value = measured.value.toFixed(1);
    studioGeomReadout.textContent = `${measured.value.toFixed(1)}°`;
  }
}

function readComplexGuest() {
  const key = complexGuestPreset?.value || "water";
  if (key === "custom") {
    const parsed = parseXYZ(complexCustomXyz?.value || "");
    return {numbers: parsed.numbers, coordinates: parsed.coordinates, charge: Number(complexGuestCharge?.value) || 0};
  }
  const preset = getComplexPreset(key);
  return {numbers: preset.numbers, coordinates: preset.coordinates, charge: Number(complexGuestCharge?.value) || 0};
}

function readComplexPose() {
  const pose = {};
  for (const id of complexSliderIds) {
    const el = byId(`complex-${id}`);
    const val = Number(el?.value) || 0;
    pose[id] = val;
    const out = byId(`complex-${id}-val`);
    if (out) out.textContent = id.startsWith("d") ? val.toFixed(1) : String(Math.round(val));
  }
  return pose;
}

function restoreComplexPreview() {
  if (!complexHostSnapshot) return;
  complexHostSnapshot = null;
  draw();
}

function updateComplexPreview() {
  if (!complexHostSnapshot || !complexSummaryEl) return;
  try {
    const guest = readComplexGuest();
    const pose = readComplexPose();
    const hostCharge = Number(charge.value) || 0;
    const assembled = assembleComplex(complexHostSnapshot, guest, pose, {hostCharge, guestCharge: guest.charge});
    view.set({numbers: assembled.numbers, coordinates: assembled.coordinates}, undefined, undefined, [], null, null);
    const chargeStr = assembled.charge > 0 ? `+${assembled.charge}` : String(assembled.charge);
    const key = assembled.minIntermolecularDistance < 1.3 ? "complexSummaryClash" : "complexSummaryText";
    complexSummaryEl.dataset.error = String(assembled.minIntermolecularDistance < 1.3);
    complexSummaryEl.textContent = tr(key, {
      a: assembled.hostCount,
      b: assembled.guestCount,
      total: assembled.numbers.length,
      charge: chargeStr,
      dist: assembled.minIntermolecularDistance.toFixed(2),
    });
    if (complexMergeBtn) complexMergeBtn.disabled = false;
  } catch {
    complexSummaryEl.dataset.error = "true";
    complexSummaryEl.textContent = tr("complexInvalidGuest");
    if (complexMergeBtn) complexMergeBtn.disabled = true;
  }
}

function initComplexTab({autoPlace = true} = {}) {
  if (!model) return;
  complexHostSnapshot = {numbers: model.numbers.slice(), coordinates: model.coordinates.slice()};
  if (complexCustomXyz) complexCustomXyz.hidden = complexGuestPreset?.value !== "custom";
  if (autoPlace) {
    try {
      const guest = readComplexGuest();
      const suggested = suggestComplexOffset(complexHostSnapshot, guest);
      for (const id of complexSliderIds) {
        const el = byId(`complex-${id}`);
        if (el) el.value = String(suggested[id] ?? 0);
      }
    } catch { /* Keep current pose if custom XYZ is empty. */ }
  }
  updateComplexPreview();
}

openBuilderStudioButton?.addEventListener("click", () => {
  if (active || importing || !builderStudioDialog) return;
  if (!builderStudioDialog.open) builderStudioDialog.showModal();
  setBuilderStudioTab(activeBuilderTab);
});
builderStudioClose?.addEventListener("click", () => {
  restoreComplexPreview();
  builderStudioDialog?.close();
});
builderStudioDialog?.addEventListener("close", () => restoreComplexPreview());
for (const btn of studioTabButtons) {
  btn.addEventListener("click", () => setBuilderStudioTab(btn.dataset.builderTab));
}
for (const btn of document.querySelectorAll("[data-s2d-tool]")) {
  btn.addEventListener("click", () => {
    ensureSketch2dReady();
    sketch2dCtrl?.setTool(btn.dataset.s2dTool);
    syncSketch2dToolButtons();
  });
}
for (const btn of document.querySelectorAll("[data-s2d-el]")) {
  btn.addEventListener("click", () => {
    ensureSketch2dReady();
    sketch2dCtrl?.setElement(btn.dataset.s2dEl);
    syncSketch2dToolButtons();
  });
}
for (const btn of document.querySelectorAll("[data-s2d-ring]")) {
  btn.addEventListener("click", () => {
    ensureSketch2dReady();
    const ringId = btn.dataset.s2dRing;
    if (sketch2dCtrl && sketch2dCtrl.graph.atoms.length === 0) {
      sketch2dCtrl.stampRingCenter(ringId);
    }
    sketch2dCtrl?.setTool(`ring:${ringId}`);
    syncSketch2dToolButtons();
  });
}
for (const btn of document.querySelectorAll("[data-s2d-group]")) {
  btn.addEventListener("click", () => {
    ensureSketch2dReady();
    sketch2dCtrl?.setTool(`group:${btn.dataset.s2dGroup}`);
    syncSketch2dToolButtons();
  });
}
sketch2dUndoBtn?.addEventListener("click", () => sketch2dCtrl?.undo());
sketch2dRedoBtn?.addEventListener("click", () => sketch2dCtrl?.redo());
sketch2dClearBtn?.addEventListener("click", () => sketch2dCtrl?.clear());
sketch2dSend3dBtn?.addEventListener("click", () => applySketch2dToCanvas({cleanWithXtb: false}));
sketch2dSendXtbBtn?.addEventListener("click", () => applySketch2dToCanvas({cleanWithXtb: true}));

studioGeomAtoms?.addEventListener("input", syncStudioGeomSliderFromInput);
studioGeomSlider?.addEventListener("pointerdown", () => { studioGeomDragSaved = false; });
studioGeomSlider?.addEventListener("input", () => {
  const indices = parseStudioGeomIndices();
  const targetVal = Number(studioGeomSlider.value);
  if (indices.length < 2 || !Number.isFinite(targetVal)) return;
  try {
    if (!studioGeomDragSaved) { rememberGeometry(true); studioGeomDragSaved = true; }
    applyInternalCoordEdit(indices, targetVal, {checkpoint: false, keepSelection: false});
    studioGeomValue.value = indices.length === 2 ? targetVal.toFixed(3) : targetVal.toFixed(1);
    studioGeomReadout.textContent = `${studioGeomValue.value}${indices.length === 2 ? " Å" : "°"}`;
  } catch { /* Ignore degenerate intermediate slider value. */ }
});
studioGeomSlider?.addEventListener("change", () => {
  if (studioGeomDragSaved) { commitGeometrySnapshot(); studioGeomDragSaved = false; }
});
studioGeomValue?.addEventListener("change", () => {
  const indices = parseStudioGeomIndices();
  const targetVal = Number(studioGeomValue.value);
  if (indices.length < 2 || !Number.isFinite(targetVal)) return;
  try {
    applyInternalCoordEdit(indices, targetVal, {checkpoint: true, keepSelection: false});
    syncStudioGeomSliderFromInput();
  } catch (error) { message(error.message, true); }
});
studioTargetAtom?.addEventListener("input", syncStudioTargetAtomDesc);
for (const btn of document.querySelectorAll("[data-studio-replace-el]")) {
  btn.addEventListener("click", () => {
    if (!model || active || importing) return;
    const idx = Number(studioTargetAtom?.value);
    const z = Number(btn.dataset.studioReplaceEl);
    if (!Number.isInteger(idx) || idx < 1 || idx > model.numbers.length) return;
    try {
      const updated = replaceElement(model, idx - 1, z);
      rememberGeometry(true); view.holdFit();
      markMoleculeMeta({source: "builder_3d_replace", smiles: ""});
      xyz.value = formatXYZ(updated.numbers, updated.coordinates, "Replaced · Å");
      updateGeometry(true); commitGeometrySnapshot(); repairSpin(); persistSession();
      syncStudioGeom3dPanel();
      messageKey("studioReplacedStatus", {idx, el: elements[z] || "?"});
    } catch (error) { message(error.message, true); }
  });
}
for (const btn of document.querySelectorAll("[data-studio-graft]")) {
  btn.addEventListener("click", () => {
    if (!model || active || importing) return;
    const idx = Number(studioTargetAtom?.value);
    const fragId = btn.dataset.studioGraft;
    if (!Number.isInteger(idx) || idx < 1 || idx > model.numbers.length) return;
    try {
      const updated = attachFragment(model, fragId, idx - 1);
      rememberGeometry(true); view.holdFit();
      markMoleculeMeta({source: "builder_3d_graft", smiles: ""});
      xyz.value = formatXYZ(updated.numbers, updated.coordinates, `Grafted ${fragId} · Å`);
      updateGeometry(true); commitGeometrySnapshot(); repairSpin(); persistSession();
      syncStudioGeom3dPanel();
      messageKey("studioGraftedStatus", {idx, frag: FRAGMENTS[fragId]?.label || fragId});
    } catch (error) { message(error.message, true); }
  });
}
for (const btn of document.querySelectorAll("[data-studio-coord]")) {
  btn.addEventListener("click", () => {
    if (active || importing) return;
    try {
      const tpl = buildCoordinationTemplate(btn.dataset.studioCoord);
      rememberGeometry(); clearSelection();
      markMoleculeMeta({source: "builder_3d_coord", smiles: ""});
      xyz.value = formatXYZ(tpl.numbers, tpl.coordinates, `${tpl.labelEn} · Å`);
      charge.value = String(tpl.charge);
      multiplicity.value = String(tpl.multiplicity);
      updateGeometry(true); commitGeometrySnapshot(); repairSpin(); view.reset(); persistSession();
      syncStudioGeom3dPanel();
      messageKey("studioCoordLoaded", {
        label: currentLang === "en" ? tpl.labelEn : tpl.labelZh,
        charge: tpl.charge > 0 ? `+${tpl.charge}` : String(tpl.charge),
      });
    } catch (error) { message(error.message, true); }
  });
}
complexGuestPreset?.addEventListener("change", () => {
  const key = complexGuestPreset.value;
  if (complexCustomXyz) complexCustomXyz.hidden = key !== "custom";
  if (key !== "custom" && complexGuestCharge) {
    complexGuestCharge.value = String(getComplexPreset(key).charge);
  }
  initComplexTab({autoPlace: true});
});
complexGuestCharge?.addEventListener("input", updateComplexPreview);
complexCustomXyz?.addEventListener("input", updateComplexPreview);
complexAutoPlaceBtn?.addEventListener("click", () => initComplexTab({autoPlace: true}));
for (const id of complexSliderIds) {
  byId(`complex-${id}`)?.addEventListener("input", updateComplexPreview);
}
complexMergeBtn?.addEventListener("click", () => {
  if (!complexHostSnapshot || active || importing) return;
  try {
    const guest = readComplexGuest();
    const pose = readComplexPose();
    const hostCharge = Number(charge.value) || 0;
    const assembled = assembleComplex(complexHostSnapshot, guest, pose, {hostCharge, guestCharge: guest.charge});
    complexHostSnapshot = null;
    rememberGeometry(); clearSelection();
    markMoleculeMeta({source: "complex_assembler", smiles: ""});
    xyz.value = formatXYZ(assembled.numbers, assembled.coordinates, "2-Molecule Complex · Å");
    charge.value = String(assembled.charge);
    updateGeometry(true); commitGeometrySnapshot(); repairSpin(); view.reset(); persistSession();
    builderStudioDialog?.close();
    messageKey("complexMergedStatus", {
      total: assembled.numbers.length,
      charge: assembled.charge > 0 ? `+${assembled.charge}` : String(assembled.charge),
    });
  } catch (error) {
    if (complexSummaryEl) { complexSummaryEl.dataset.error = "true"; complexSummaryEl.textContent = error.message; }
  }
});
checkbox.addEventListener("change", () => {
  markInputsStale({clearResult: false});
  buttons();
});
temperature.addEventListener("change", () => {
  markInputsStale({clearResult: false});
});
vibrationToggle.addEventListener("change", () => {
  if (vibrationToggle.checked) {
    maybeAutoUpgradeVibGrid();
  } else {
    userLockedLowVibGrid = false;
    vibAutoUpgradedGrid = false;
  }
  markInputsStale({clearResult: false});
  buttons();
});
modePicker.addEventListener("change", () => {
  renderVibrationSpectrum();
  draw();
});
vibrationPlayer.addEventListener("click", playVibration);
energyUnit.addEventListener("change", () => {
  selectedUnit = ENERGY_UNITS[energyUnit.value] ? energyUnit.value : "eh";
  renderMetrics();
  renderHistory();
  renderHistorySidebar();
});
byId("clear-history").addEventListener("click", () => {
  runHistory.length = 0;
  renderHistory();
});
toggleLabelsButton.addEventListener("click", () => {
  const shown = view.setShowLabels(!view.showLabels());
  toggleLabelsButton.setAttribute("aria-pressed", String(shown));
});
viewStyleSelect?.addEventListener("change", () => {
  view.setStyle(viewStyleSelect.value);
  draw();
});
viewBgSelect?.addEventListener("change", () => {
  view.setBackground(viewBgSelect.value);
});
pinAnnotationButton?.addEventListener("click", () => {
  if (!model || selection.length < 2 || selection.length > 4) return;
  const ann = computeAnnotation(model, selection);
  if (!ann) return;
  if (!pinnedAnnotations.some(existing => annotationKey(existing) === ann.key)) {
    pinnedAnnotations.push(ann.atoms);
  }
  syncAnnotationControls();
  draw();
  messageKey("annotationPinned");
});
clearAnnotationsButton?.addEventListener("click", () => {
  pinnedAnnotations = [];
  syncAnnotationControls();
  draw();
});
trajPlayButton?.addEventListener("click", () => trajectoryPlayer.toggle());
trajPrevButton?.addEventListener("click", () => trajectoryPlayer.step(-1));
trajNextButton?.addEventListener("click", () => trajectoryPlayer.step(1));
trajSlider?.addEventListener("input", () => {
  trajectoryPlayer.pause();
  trajectoryPlayer.seek(Number(trajSlider.value));
});
trajSpeedSelect?.addEventListener("change", () => {
  trajectoryPlayer.setSpeed(Number(trajSpeedSelect.value));
});
trajUseFrameButton?.addEventListener("click", () => {
  const st = trajectoryPlayer.state();
  if (!st.frame || !st.numbers.length || active || importing) return;
  trajectoryPlayer.pause();
  rememberGeometry(true);
  view.holdFit();
  xyz.value = formatXYZ(st.numbers, st.frame.coordinates, `Trajectory Frame ${st.index + 1}/${st.length} · Å`);
  commitGeometrySnapshot();
  suppressTrajectoryClear = true;
  try {
    updateGeometry();
  } finally {
    suppressTrajectoryClear = false;
  }
  trajectoryDisplayFrame = null;
  draw();
  repairSpin();
  persistSession();
  messageKey("trajFrameApplied", {step: st.index + 1, total: st.length});
});
trajExportButton?.addEventListener("click", () => {
  const st = trajectoryPlayer.state();
  if (!st.frames.length || !st.numbers.length) return;
  download(formatMultiFrameXYZ(st.numbers, st.frames), "generativeqc-trajectory.xyz", "text/plain");
});
byId("save-png").addEventListener("click", () => {
  if (!model) return;
  const link = document.createElement("a");
  link.href = view.toPngDataUrl({scale: 2});
  link.download = "generativeqc-molecule.png";
  link.click();
});
document.querySelectorAll("[data-view-axis]").forEach(button => button.addEventListener("click", () => {
  const presetsAxis = {xy: [0, 0], xz: [0, Math.PI / 2 - 0.01], yz: [Math.PI / 2, 0]};
  const angles = presetsAxis[button.dataset.viewAxis];
  if (angles) view.setOrientation(...angles);
}));
byId("copy-xyz").addEventListener("click", async () => {
  if (!model) return;
  try {
    await navigator.clipboard.writeText(formatXYZ(model.numbers, model.coordinates));
    messageKey("copiedXyz");
  } catch {
    messageKey("copyFailed", undefined, true);
  }
});
byId("share-link").addEventListener("click", () => copyCompressedShareUrl());
byId("undo").addEventListener("click", () => {
  const previous = undo.pop();
  if (!previous) return;
  redo.push(snapshotState(previous.keepView));
  xyz.value = previous.xyz; charge.value = previous.charge; multiplicity.value = previous.spin;
  if (previous.keepView) view.holdFit();
  updateGeometry(true, previous.atomCharges ?? null); commitGeometrySnapshot(); persistSession();
});
byId("redo").addEventListener("click", () => {
  const next = redo.pop();
  if (!next) return;
  undo.push(snapshotState(next.keepView));
  xyz.value = next.xyz; charge.value = next.charge; multiplicity.value = next.spin;
  if (next.keepView) view.holdFit();
  updateGeometry(true, next.atomCharges ?? null); commitGeometrySnapshot(); persistSession();
});
run.addEventListener("click", () => submit(false));
optimize.addEventListener("click", () => submit(true));
optimizeTs?.addEventListener("click", () => {
  maybeAutoUpgradeVibGrid({forTs: true});
  submit(true, {task: "ts"});
});
cancel.addEventListener("click", () => {
  if (!active) return;
  const cancelledJob = active.job;
  recordLog(active.job, active.started, "Cancelled");
  active = undefined;
  if (previousResult) {
    result = previousResult;
    previousResult = undefined;
    showResult();
  }
  settleJobWaiters(new Error("Calculation cancelled by user."));
  if (cancelledJob.remoteBackend) {
    remoteAbort?.abort();
    remoteAbort = null;
    messageKey("remoteCancelled");
    buttons();
    return;
  }
  worker.terminate();
  messageKey("cancellingRestart");
  initialize(true);
});
viewportActivityStop?.addEventListener("click", event => {
  event.stopPropagation();
  if (batchTask) stopBatchTask();
  else if (active && !active.isBatchStep) cancel.click();
});
viewportActivityPill?.addEventListener("click", () => {
  if (batchTask?.kind === "neb" || batchTask?.kind === "irc") {
    openReactionDialog(batchTask.kind);
  }
});
byId("reset-view").addEventListener("click", view.reset);
renderModeButton.addEventListener("click", () => {
  view.setRenderer(view.renderer() === "webgl2" ? "2d" : "webgl2");
  syncRenderModeButton();
  if (cube) refreshSurface();
  else draw();
});
byId("sample-cube").addEventListener("click", () => {
  // Confirm before overwriting a user's active molecule with the single-atom H demo.
  if (model?.numbers?.length && !cube?.example) {
    if (!window.confirm(tr("sampleCubeConfirm"))) return;
  }
  rememberGeometry();
  const volume = {...exampleOrbital(), example: true};
  xyz.value = formatXYZ(volume.numbers, volume.coordinates, "Analytic H 2p_z example · Å");
  charge.value = "0"; multiplicity.value = "2";
  commitGeometrySnapshot();
  updateGeometry(); slider.value = "58"; selectCube(volume);
  messageKey("sampleOrbitalMsg");
});
slider.addEventListener("input", () => {
  clearTimeout(surfaceTimer); surfaceTimer = setTimeout(refreshSurface, 80);
});
byId("clear-cube").addEventListener("click", () => selectCube(null));
showEspButton?.addEventListener("click", () => requestDensitySurface("esp"));
showDensityButton?.addEventListener("click", () => requestDensitySurface("density"));
showSpinButton?.addEventListener("click", () => requestDensitySurface("spin"));
showNciButton?.addEventListener("click", () => requestRealspaceNci({toggleOff: true}));
realspaceFieldSelect?.addEventListener("change", () => syncRealspacePanel());
realspacePlaneSelect?.addEventListener("change", () => syncRealspacePanel());
realspaceOffsetSlider?.addEventListener("input", () => {
  if (realspaceOffsetLabel) realspaceOffsetLabel.textContent = `${Number(realspaceOffsetSlider.value).toFixed(1)} Å`;
});
realspaceContoursToggle?.addEventListener("change", () => redrawRealspaceCanvases());
runRealspacePlaneButton?.addEventListener("click", () => requestRealspacePlane());
exportRealspacePngButton?.addEventListener("click", () => {
  const names = ["density", "elf", "lol", "esp", "mo", "laplacian"];
  const tag = names[cachedPlaneResult?.fieldKind ?? 1] ?? "realspace";
  exportCanvasPng(realspacePlaneCanvas, `generativeqc-${tag}-slice.png`);
});
runRealspaceNciButton?.addEventListener("click", () => requestRealspaceNci({toggleOff: false}));
nciIsoSlider?.addEventListener("input", () => {
  if (nciIsoLabel) nciIsoLabel.textContent = Number(nciIsoSlider.value).toFixed(2);
  if (cachedNciResult?.jobId === resultJobId) applyCachedNciSurface();
});
nciRhoCutSlider?.addEventListener("input", () => {
  if (nciRhoLabel) nciRhoLabel.textContent = Number(nciRhoCutSlider.value).toFixed(2);
  if (cachedNciResult?.jobId === resultJobId) applyCachedNciSurface();
});
exportNciPngButton?.addEventListener("click", () => {
  exportCanvasPng(realspaceNciCanvas, "generativeqc-nci-scatter.png");
});
toggleDipoleButton?.addEventListener("click", () => {
  showDipoleArrow = !showDipoleArrow;
  syncOverlayBar();
  draw();
});
toggleBondOrdersButton?.addEventListener("click", () => {
  if (!showBondOrders3d && !isCurrentCache(cachedBondOrders) && result?.properties?.canSampleDensity && !result.remoteBackend) {
    requestBondOrders({enable3d: true});
    return;
  }
  showBondOrders3d = !showBondOrders3d;
  syncOverlayBar();
  draw();
});
toggleQtaimPathsButton?.addEventListener("click", () => {
  if (!showQtaim3d && !isCurrentCache(cachedQtaim)) {
    requestQtaim({enable3d: true});
    return;
  }
  showQtaim3d = !showQtaim3d;
  syncOverlayBar();
  draw();
});
toggleChargeButton?.addEventListener("click", () => {
  const scheme = chargeSchemeSelect?.value || "mulliken";
  const needsAdv = ["hirshfeld", "adch", "chelpg", "resp"].includes(scheme);
  if (!colorByCharge && needsAdv && !isCurrentCache(cachedAdvCharges)) {
    requestAdvancedCharges({activateColor: true});
    return;
  }
  colorByCharge = !colorByCharge;
  syncOverlayBar();
  draw();
});
chargeSchemeSelect?.addEventListener("change", () => {
  const scheme = chargeSchemeSelect.value;
  const needsAdv = ["hirshfeld", "adch", "chelpg", "resp"].includes(scheme);
  if (needsAdv && !isCurrentCache(cachedAdvCharges)) {
    requestAdvancedCharges({activateColor: colorByCharge});
    return;
  }
  if (colorByCharge) draw();
});
runMwfnBoButton?.addEventListener("click", () => requestBondOrders({enable3d: showBondOrders3d}));
mwfnBoMetricSelect?.addEventListener("change", () => { if (showBondOrders3d) draw(); });
mwfnBo3dToggle?.addEventListener("click", () => {
  if (!showBondOrders3d && !isCurrentCache(cachedBondOrders)) {
    requestBondOrders({enable3d: true});
    return;
  }
  showBondOrders3d = !showBondOrders3d;
  syncOverlayBar();
  draw();
});
runMwfnChargesButton?.addEventListener("click", () => requestAdvancedCharges({activateColor: colorByCharge}));
runMwfnQtaimButton?.addEventListener("click", () => requestQtaim({enable3d: true}));
mwfnQtaim3dToggle?.addEventListener("click", () => {
  if (!showQtaim3d && !isCurrentCache(cachedQtaim)) {
    requestQtaim({enable3d: true});
    return;
  }
  showQtaim3d = !showQtaim3d;
  syncOverlayBar();
  draw();
});
mwfnIgmhAutoButton?.addEventListener("click", () => {
  if (!result?.numbers?.length || !result?.coordinates?.length) return;
  const auto = autoDetectFragments(result.numbers, result.coordinates);
  if (mwfnIgmhFragAInput) mwfnIgmhFragAInput.value = auto.rangeA;
  if (mwfnIgmhStatus) {
    mwfnIgmhStatus.dataset.error = "false";
    mwfnIgmhStatus.textContent = auto.autoSplitByConnectivity
      ? tr("mwfnIgmhAutoSplitConn", {count: auto.components.length, rangeA: auto.rangeA})
      : tr("mwfnIgmhAutoSplitHalf", {rangeA: auto.rangeA});
  }
});
runMwfnIgmhButton?.addEventListener("click", () => requestIgmh());
mwfnIgmhIsoSlider?.addEventListener("input", () => {
  if (mwfnIgmhIsoLabel) mwfnIgmhIsoLabel.textContent = Number(mwfnIgmhIsoSlider.value).toFixed(3);
  if (isCurrentCache(cachedIgmh)) applyCachedIgmhSurface();
});
exportIgmhPngButton?.addEventListener("click", () => {
  exportCanvasPng(mwfnIgmhCanvas, "generativeqc-igmh-scatter.png");
});
runMwfnCdftButton?.addEventListener("click", () => requestCdft());
showMwfnDualDescButton?.addEventListener("click", () => requestDualDescriptor());
espRangeSlider?.addEventListener("input", () => applyEspColorScale());
toggleEspExtremaButton?.addEventListener("click", () => {
  showEspExtrema = !showEspExtrema;
  toggleEspExtremaButton.setAttribute("aria-pressed", String(showEspExtrema));
  draw();
});
dosShapeSelect?.addEventListener("change", () => {
  dosShape = dosShapeSelect.value === "lorentzian" ? "lorentzian" : "gaussian";
  renderDosSpectrum();
});
dosFwhmSlider?.addEventListener("input", () => {
  dosFwhm = Number(dosFwhmSlider.value) || 0.5;
  if (dosFwhmLabel) dosFwhmLabel.textContent = dosFwhm.toFixed(2);
  renderDosSpectrum();
});
const onThermoControlChange = () => {
  if (thermoModeSelect) thermoConfig.mode = thermoModeSelect.value;
  if (thermoCutoffInput) {
    const val = Number(thermoCutoffInput.value);
    if (Number.isFinite(val) && val > 0) thermoConfig.cutoffCm1 = val;
  }
  if (thermoScaleInput) {
    const val = Number(thermoScaleInput.value);
    if (Number.isFinite(val) && val > 0) thermoConfig.scaleFactor = val;
  }
  if (thermoStdStateSelect) thermoConfig.standardState = thermoStdStateSelect.value;
  if (thermoSigmaModeSelect) {
    const prevMode = thermoConfig.sigmaMode;
    thermoConfig.sigmaMode = thermoSigmaModeSelect.value === "manual" ? "manual" : "auto";
    if (thermoConfig.sigmaMode === "manual" && prevMode !== "manual" && thermoSigmaInput) {
      const autoSig = detectAutoSymmetryNumber().sigma;
      if (!Number.isInteger(thermoConfig.sigmaManual) || thermoConfig.sigmaManual < 1) {
        thermoConfig.sigmaManual = autoSig;
      }
      thermoSigmaInput.value = String(thermoConfig.sigmaManual);
    }
  }
  if (thermoSigmaInput && thermoConfig.sigmaMode === "manual") {
    const val = Math.round(Number(thermoSigmaInput.value));
    if (Number.isFinite(val) && val >= 1) thermoConfig.sigmaManual = Math.min(60, val);
  }
  if (thermoTempsInput) thermoConfig.tempsText = thermoTempsInput.value;
  refreshVibrationModePickerLabels();
  renderVibrationSpectrum();
  renderVibrationLabels();
  persistSession();
};
for (const el of [thermoModeSelect, thermoStdStateSelect, thermoSigmaModeSelect]) {
  el?.addEventListener("change", onThermoControlChange);
}
for (const el of [thermoCutoffInput, thermoScaleInput, thermoSigmaInput, thermoTempsInput]) {
  el?.addEventListener("input", onThermoControlChange);
}
thermoExportCsvButton?.addEventListener("click", () => {
  if (!lastThermoSweepRows.length) return;
  download(formatThermoSweepCsv(lastThermoSweepRows), "generativeqc-thermo.csv", "text/csv");
  messageKey("thermoCsvExported");
});
exportGjfButton?.addEventListener("click", () => {
  if (!model?.numbers?.length) return;
  const text = formatGjfInput({
    numbers: model.numbers,
    coordinates: model.coordinates,
    charge: Number(charge.value) || 0,
    multiplicity: Number(multiplicity.value) || 1,
    method: method.value || preferredMethod || "pbe",
    basis: basis.value || defaultBasis || "def2-SVP",
  });
  download(text, "generativeqc.gjf", "text/plain");
  messageKey("exportedGjf", {name: "generativeqc.gjf"});
});
exportInpButton?.addEventListener("click", () => {
  if (!model?.numbers?.length) return;
  const text = formatOrcaInput({
    numbers: model.numbers,
    coordinates: model.coordinates,
    charge: Number(charge.value) || 0,
    multiplicity: Number(multiplicity.value) || 1,
    method: method.value || preferredMethod || "pbe",
    basis: basis.value || defaultBasis || "def2-SVP",
  });
  download(text, "generativeqc.inp", "text/plain");
  messageKey("exportedInp", {name: "generativeqc.inp"});
});
exportMoldenButton?.addEventListener("click", () => {
  if (!cachedOrbitalBasis?.basis || !result?.numbers?.length) return;
  const text = formatMolden(cachedOrbitalBasis.basis, result.numbers, {
    title: `${formatReferenceName(result.method)} / ${result.basis ?? "builtin"}`,
  });
  download(text, "generativeqc.molden", "text/plain");
  messageKey("exportedMolden", {name: "generativeqc.molden"});
});
toggleModeArrowsButton?.addEventListener("click", () => {
  showModeArrows = !showModeArrows;
  toggleModeArrowsButton.setAttribute("aria-pressed", String(showModeArrows));
  draw();
});
irFwhmSlider?.addEventListener("input", () => {
  irFwhm = Number(irFwhmSlider.value) || 40;
  if (irFwhmLabel) irFwhmLabel.textContent = String(irFwhm);
  renderVibrationSpectrum();
});
irTransmittanceToggle?.addEventListener("change", () => {
  irTransmittance = irTransmittanceToggle.checked;
  renderVibrationSpectrum();
});
vibSpectrumModeSelect?.addEventListener("change", () => renderVibrationSpectrum());
runRamanButton?.addEventListener("click", () => {
  if (!isClosedShellResponseEligible() || !ready || active || pendingRaman || !result?.vibrations?.modes?.length) return;
  const modes = result.vibrations.modes;
  pendingRaman = {id: ++nextId};
  ramanStatusSpec = {key: "ramanRunning", vars: {count: modes.length}};
  renderSpectraPanel();
  worker.postMessage({
    type: "raman",
    id: pendingRaman.id,
    job: {
      numbers: result.numbers,
      coordinates: result.coordinates,
      charge: result.charge,
      multiplicity: result.multiplicity,
      method: result.method,
      basis: result.basis ?? "",
      grid: result.grid ?? 3,
      basisData: lastJobBasisData,
      auxiliaryBasis: result.auxiliaryBasis ?? undefined,
    },
    modes,
  });
});
runTddftButton?.addEventListener("click", () => {
  if (!isClosedShellResponseEligible() || !ready || active || pendingTddft) return;
  const nRoots = Number(tddftRootsSelect?.value) || 6;
  const rpa = tddftModelSelect?.value !== "tda";
  const triplet = tddftSpinSelect?.value === "triplet";
  pendingTddft = {id: ++nextId};
  tddftStatusSpec = {
    key: "tddftRunning",
    vars: {
      model: rpa ? "TD-DFT (RPA)" : "TDA / CIS",
      roots: nRoots,
      spinKey: triplet ? "tddftTriplet" : "tddftSinglet",
    },
  };
  renderSpectraPanel();
  worker.postMessage({type: "tddft", id: pendingTddft.id, jobId: resultJobId, nRoots, rpa, triplet});
});
tddftSpectrumKindSelect?.addEventListener("change", () => renderTddftView());
tddftXAxisSelect?.addEventListener("change", () => renderTddftView());
tddftFwhmSlider?.addEventListener("input", () => renderTddftView());
exportTddftSvgButton?.addEventListener("click", () => {
  if (!lastTddftSvg) return;
  const kind = tddftSpectrumKindSelect?.value === "ecd" ? "ecd" : "uvvis";
  download(lastTddftSvg, `generativeqc-${kind}.svg`, "image/svg+xml;charset=utf-8");
});
runPolButton?.addEventListener("click", () => {
  if (!isClosedShellResponseEligible() || !ready || active || pendingPol) return;
  pendingPol = {id: ++nextId};
  polStatusSpec = {key: "polRunning"};
  renderSpectraPanel();
  worker.postMessage({type: "polarizability", id: pendingPol.id, jobId: resultJobId});
});
runNmrButton?.addEventListener("click", () => {
  if (!isClosedShellResponseEligible() || !ready || active || pendingNmr) return;
  pendingNmr = {id: ++nextId};
  nmrStatusSpec = {key: "nmrRunning"};
  renderSpectraPanel();
  worker.postMessage({type: "nmr", id: pendingNmr.id, jobId: resultJobId});
});
nmrNucleusSelect?.addEventListener("change", () => renderNmrView());
nmrModeSelect?.addEventListener("change", () => renderNmrView());
exportNmrSvgButton?.addEventListener("click", () => {
  if (!lastNmrSvg) return;
  const nuc = nmrNucleusSelect?.value || "nmr";
  download(lastNmrSvg, `generativeqc-nmr-${nuc}.svg`, "image/svg+xml;charset=utf-8");
});
byId("download-cube").addEventListener("click", () => {
  if (!cube || !result) return;
  if (cube.surfaceKind === "density" || cube.surfaceKind === "spin" || cube.surfaceKind === "esp") {
    const tag = cube.surfaceKind === "spin" ? "spin-density" : "density";
    download(writeOrbitalCube(cube, `${result.method.toUpperCase()} ${result.basis ?? ""} ${tag}`),
      `generativeqc-${tag}.cube`, "text/plain");
    return;
  }
  if (!cube.orbital) return;
  const {label, spin, index} = cube.orbital;
  // Interactive previews may use WebGPU FP32; request exact WASM FP64 when exporting .cube.
  if (cube.backend === "webgpu" && ready && !active && !pendingOrbital && resultJobId !== undefined) {
    pendingOrbital = {id: ++nextId, label, spin, index, downloadCube: true};
    byId("orbital-tables").setAttribute("aria-busy", "true");
    worker.postMessage({type: "orbital", id: pendingOrbital.id, jobId: resultJobId, spin, index, exactFp64: true});
    return;
  }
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
  return JSON.stringify({
    ...result,
    units: {coordinates: "angstrom", energy: "hartree", forces: "hartree/bohr"},
    citation: result?.citation ?? buildCitationMetadata(result),
  }, null, 2);
}
function showCitationFeedback(key, isError = false) {
  const fb = byId("citation-feedback");
  if (!fb) return;
  lastCitationFeedbackKey = key;
  fb.textContent = tr(key);
  fb.dataset.error = String(isError);
  fb.hidden = false;
}
byId("citation-bibtex").textContent = PRIMARY_BIBTEX;
byId("open-citation").addEventListener("click", () => {
  const details = byId("citation-bibtex-details");
  if (details) details.open = true;
  byId("citation-footer")?.scrollIntoView({behavior: "smooth", block: "nearest"});
});
byId("copy-citation").addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(PRIMARY_CITATION_TEXT);
    showCitationFeedback("citationCopied");
  } catch {
    showCitationFeedback("citationCopyFailed", true);
  }
});
byId("copy-bibtex").addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(PRIMARY_BIBTEX);
    showCitationFeedback("bibtexCopied");
  } catch {
    showCitationFeedback("citationCopyFailed", true);
  }
});
byId("download-bibtex").addEventListener("click", () => {
  download(`${PRIMARY_BIBTEX}\n`, "generativeqc.bib", "application/x-bibtex;charset=utf-8");
  showCitationFeedback("bibtexDownloaded");
});
byId("save-xyz").addEventListener("click", () => download(formatXYZ(model.numbers, model.coordinates), "geometry.xyz", "text/plain"));
byId("download-log").addEventListener("click", () => download(logText, "generativeqc.log", "text/plain;charset=utf-8"));
mlipMirror?.addEventListener("change", () => { mlipStatusSpec = null; renderMlipControls(); });
mlipLoadButton?.addEventListener("click", () => {
  if (!worker || !ready || active || mlipBusy || !isMlipMethod(method.value)) return;
  mlipBusy = true;
  mlipStatusSpec = {modelId: method.value, progress: {stage: "manifest", mirror: mlipMirror.value}};
  if (mlipProgress) { mlipProgress.hidden = false; mlipProgress.removeAttribute("value"); }
  renderMlipControls();
  buttons();
  worker.postMessage({
    type: "mlip-load-remote",
    modelId: method.value,
    mirror: mlipMirror.value,
    customUrl: mlipCustomUrl.value.trim(),
  });
});
mlipFiles?.addEventListener("change", async () => {
  const picked = [...(mlipFiles.files ?? [])];
  mlipFiles.value = "";
  if (!picked.length || !worker || !ready || active || mlipBusy) return;
  mlipBusy = true;
  mlipStatusSpec = {modelId: method.value, loadingLocal: true};
  if (mlipProgress) { mlipProgress.hidden = false; mlipProgress.removeAttribute("value"); }
  renderMlipControls();
  buttons();
  try {
    const files = {};
    const transfers = [];
    for (const f of picked) {
      const buf = await f.arrayBuffer();
      files[f.name] = new Uint8Array(buf);
      transfers.push(buf);
    }
    worker.postMessage({type: "mlip-load-local", modelId: method.value, files}, transfers);
  } catch (error) {
    mlipBusy = false;
    if (mlipProgress) mlipProgress.hidden = true;
    mlipStatusSpec = {modelId: method.value, error: true, message: error?.message || String(error)};
    renderMlipControls();
    buttons();
  }
});
mlipClearCacheButton?.addEventListener("click", () => {
  if (!worker || !ready || active || mlipBusy) return;
  mlipBusy = true;
  buttons();
  worker.postMessage({type: "mlip-clear-cache"});
});
byId("download-json").addEventListener("click", () => {
  if (!result) return;
  download(resultJsonPayload(), "generativeqc-result.json", "application/json");
});
byId("download").addEventListener("click", () => {
  const data = result.optimized ? formatXYZ(result.numbers, result.coordinates, `${result.method} · ${result.energy} E_h · Å`)
    : resultJsonPayload();
  download(data, result.optimized ? "optimized.xyz" : "generativeqc-result.json", result.optimized ? "text/plain" : "application/json");
});

/* ---- Persistent Calculation History Sidebar (IndexedDB) ---- */

function setHistorySidebarOpen(open) {
  historySidebarOpen = Boolean(open);
  if (historySidebar) historySidebar.hidden = !historySidebarOpen;
  if (historyBackdrop) historyBackdrop.hidden = !historySidebarOpen;
  if (toggleHistoryButton) toggleHistoryButton.setAttribute("aria-expanded", String(historySidebarOpen));
  document.body.dataset.historyOpen = String(historySidebarOpen);
  if (window.innerWidth >= 1180) {
    setTimeout(() => draw(), 220);
  }
}

function formatRelativeTime(timestamp) {
  const deltaSec = Math.max(0, Math.floor((Date.now() - Number(timestamp || 0)) / 1000));
  if (deltaSec < 60) return tr("historyTimeJustNow");
  const minutes = Math.floor(deltaSec / 60);
  if (minutes < 60) return tr("historyTimeMinutes", {n: minutes});
  const hours = Math.floor(minutes / 60);
  if (hours < 24) return tr("historyTimeHours", {n: hours});
  return tr("historyTimeDays", {n: Math.floor(hours / 24)});
}

function findCatalogGroupId(methodName) {
  const raw = String(methodName ?? "").trim().toLowerCase();
  if (!raw) return "";
  if (catalog.has(raw)) return raw;
  for (const [groupId, group] of catalog) {
    if (group.restricted?.name?.toLowerCase() === raw || group.unrestricted?.name?.toLowerCase() === raw) {
      return groupId;
    }
  }
  return raw.replace(/^[ru](?=[a-z0-9])/, "");
}

function renderHistorySidebar() {
  if (!historyListEl) return;
  if (historyCountBadge) historyCountBadge.textContent = String(savedHistory.length);
  if (historyExportButton) historyExportButton.disabled = !savedHistory.length;
  if (historyClearAllButton) historyClearAllButton.disabled = !savedHistory.length;
  const seq = ++historyRenderSeq;
  const query = historySearchInput?.value ?? "";
  historyStore.search(query, savedHistory).then(filtered => {
    if (seq !== historyRenderSeq) return;
    historyListEl.replaceChildren();
    if (historyEmptyEl) {
      historyEmptyEl.hidden = filtered.length > 0;
      historyEmptyEl.textContent = tr(savedHistory.length ? "historyNoMatches" : "historyEmpty");
    }
    const unitSpec = ENERGY_UNITS[selectedUnit] ?? ENERGY_UNITS.eh;
    for (const record of filtered) {
      const card = document.createElement("div");
      card.className = "history-card";
      card.setAttribute("role", "listitem");
      card.dataset.recordId = record.id;
      card.dataset.active = String(record.id === activeHistoryId);

      const mainBtn = document.createElement("button");
      mainBtn.type = "button";
      mainBtn.className = "history-card-main";
      mainBtn.addEventListener("click", () => restoreHistoryRecord(record));

      const titleEl = document.createElement("span");
      titleEl.className = "history-card-title";
      titleEl.textContent = record.title;

      const metaEl = document.createElement("span");
      metaEl.className = "history-card-meta";
      const basisPart = record.basis ? ` / ${record.basis}` : "";
      metaEl.textContent = `${formatReferenceName(record.method)}${basisPart} · ${formatRelativeTime(record.createdAt)}`;

      mainBtn.append(titleEl, metaEl);
      if (Number.isFinite(record.energy)) {
        const energyEl = document.createElement("span");
        energyEl.className = "history-card-energy";
        energyEl.textContent = `${formatEnergy(record.energy, selectedUnit)} ${unitSpec.symbol}`;
        mainBtn.append(energyEl);
      }

      const actions = document.createElement("div");
      actions.className = "history-card-actions";

      const renameBtn = document.createElement("button");
      renameBtn.type = "button";
      renameBtn.className = "quiet icon-btn history-action-btn";
      renameBtn.title = tr("historyRenameTitle");
      renameBtn.setAttribute("aria-label", tr("historyRenameTitle"));
      renameBtn.innerHTML = '<svg class="ico" width="13" height="13" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M11.5 2.5l2 2L5 13H3v-2z"/></svg>';
      renameBtn.addEventListener("click", async event => {
        event.stopPropagation();
        const nextTitle = window.prompt(tr("historyRenamePrompt"), record.title);
        if (!nextTitle || !nextTitle.trim()) return;
        await historyStore.rename(record.id, nextTitle.trim());
        savedHistory = await historyStore.list();
        renderHistorySidebar();
      });

      const deleteBtn = document.createElement("button");
      deleteBtn.type = "button";
      deleteBtn.className = "quiet icon-btn history-action-btn";
      deleteBtn.title = tr("historyDeleteTitle");
      deleteBtn.setAttribute("aria-label", tr("historyDeleteTitle"));
      deleteBtn.innerHTML = '<svg class="ico" width="13" height="13" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="3,4.5 13,4.5"/><path d="M5.5 4.5V3h5v1.5M4.5 4.5l.7 8.5h5.6l.7-8.5"/></svg>';
      deleteBtn.addEventListener("click", async event => {
        event.stopPropagation();
        await historyStore.remove(record.id);
        if (activeHistoryId === record.id) activeHistoryId = null;
        savedHistory = await historyStore.list();
        renderHistorySidebar();
      });

      actions.append(renameBtn, deleteBtn);
      card.append(mainBtn, actions);
      historyListEl.append(card);
    }
  });
}

async function persistCompletedCalculation(job, completedResult, jobLogEntry) {
  try {
    const gap = homoLumoGapEv(completedResult.orbitals);
    const task = completedResult.optimized ? "optimize"
      : completedResult.vibrations ? "vibrations" : "singlepoint";
    const saved = await historyStore.save({
      numbers: completedResult.numbers,
      xyz: formatXYZ(completedResult.numbers, completedResult.coordinates, `${completedResult.method} · Å`),
      method: completedResult.method,
      basis: completedResult.basis,
      auxiliaryBasis: completedResult.auxiliaryBasis,
      scfDensityFitting: completedResult.scfDensityFitting,
      presetId: job.accuracyPreset ?? activeAccuracyPreset,
      charge: completedResult.charge,
      multiplicity: completedResult.multiplicity,
      grid: completedResult.grid ?? null,
      task,
      energy: completedResult.energy,
      homoLumoGap: gap ? gap.gapEv : null,
      elapsedSeconds: completedResult.wasmSeconds,
      resultSnapshot: completedResult,
      jobLogEntry: jobLogEntry || "",
    });
    activeHistoryId = saved.id;
    savedHistory = await historyStore.list();
    renderHistorySidebar();
  } catch {
    // IndexedDB quota or private mode failures must never disrupt calculation UX.
  }
}

function restoreHistoryRecord(record) {
  if (active || importing || !record) return;
  stopVibration();
  rememberGeometry();
  clearSelection();
  selectCube(null);
  xyz.value = record.xyz || presets.water;
  charge.value = String(record.charge ?? 0);
  multiplicity.value = String(record.multiplicity ?? 1);
  if (record.grid !== null && record.grid !== undefined) grid.value = String(record.grid);
  const groupId = findCatalogGroupId(record.method);
  if (groupId) preferredMethod = groupId;
  if (record.basis) defaultBasis = record.basis;
  scfDfUserOverride = typeof record.scfDensityFitting === "boolean" ? record.scfDensityFitting : null;
  auxBasisUserOverride = Boolean(record.auxiliaryBasis);
  activeAccuracyPreset = ACCURACY_PRESET_ORDER.includes(record.presetId) ? record.presetId : "custom";
  syncAccuracyPresetPills();
  syncMethodDrawer();
  renderAccuracyPresetMessages(null);
  commitGeometrySnapshot();

  const detail = byId("input-detail");
  try {
    model = parseXYZ(xyz.value);
    atomCharges = null;
    geometryErrorSpec = undefined;
    detail.textContent = tr("atomCount", {count: model.numbers.length});
    detail.dataset.error = "false";
  } catch (error) {
    model = undefined;
    atomCharges = null;
    detail.textContent = formatLocalizedError(error);
    detail.dataset.error = "true";
  }

  lastMenuKey = undefined;
  syncMethod();
  if (record.auxiliaryBasis && auxiliaryBasis.querySelector(`option[value="${CSS.escape(record.auxiliaryBasis)}"]`)) {
    auxiliaryBasis.value = record.auxiliaryBasis;
  }

  resultJobId = undefined;
  cachedDensityVolume = undefined;
  cachedOrbitalBasis = null;
  pendingOrbitalBasis = undefined;
  selectedMoForComp = null;
  pendingDensity = undefined;
  pendingEsp = undefined;
  espVertexData = undefined;
  resetRealspaceUi();
  espAnalysis = null;
  result = record.resultSnapshot ? structuredClone(record.resultSnapshot) : null;
  logText = record.jobLogEntry || "";
  byId("job-log").textContent = logText;
  byId("log-results").hidden = !logText;
  activeHistoryId = record.id;
  pinnedAnnotations = [];
  syncAnnotationControls();
  if (Array.isArray(result?.trajectory) && result.trajectory.length > 1 && result.numbers?.length) {
    trajectoryPlayer.load(result.numbers, result.trajectory, {startIndex: result.trajectory.length - 1});
  } else {
    clearTrajectory();
  }
  clearResultStale();
  showResult();
  renderHistorySidebar();
  persistSession();
  if (window.innerWidth <= 820) setHistorySidebarOpen(false);
  messageKey("historyRestoredStatus", {title: record.title});
}

async function initHistory() {
  try {
    savedHistory = await historyStore.list();
    if (!runHistory.length && savedHistory.length) {
      for (const rec of savedHistory.slice(0, 20)) {
        if (!Number.isFinite(rec.energy)) continue;
        runHistory.push({
          method: rec.method,
          basis: rec.basis,
          charge: rec.charge,
          multiplicity: rec.multiplicity,
          energy: rec.energy,
          gapEv: Number.isFinite(rec.homoLumoGap) ? rec.homoLumoGap : null,
          wasmSeconds: Number.isFinite(rec.elapsedSeconds) ? rec.elapsedSeconds : 0,
        });
      }
      renderHistory();
    }
    renderHistorySidebar();
  } catch {
    renderHistorySidebar();
  }
}

toggleHistoryButton?.addEventListener("click", () => setHistorySidebarOpen(!historySidebarOpen));
historyCloseButton?.addEventListener("click", () => setHistorySidebarOpen(false));
historyBackdrop?.addEventListener("click", () => setHistorySidebarOpen(false));
historySearchInput?.addEventListener("input", () => renderHistorySidebar());
historyNewButton?.addEventListener("click", () => {
  if (active || importing) return;
  stopVibration();
  rememberGeometry();
  activeHistoryId = null;
  result = null;
  resultJobId = undefined;
  logText = undefined;
  byId("job-log").textContent = "";
  byId("log-results").hidden = true;
  xyz.value = presets.water;
  charge.value = "0";
  multiplicity.value = "1";
  commitGeometrySnapshot();
  updateGeometry();
  persistSession();
  renderHistorySidebar();
  if (window.innerWidth <= 820) setHistorySidebarOpen(false);
  messageKey("historyStartedNew");
});
historyExportButton?.addEventListener("click", async () => {
  const json = await historyStore.exportAllJson();
  download(json, "generativeqc-history.json", "application/json");
});
historyClearAllButton?.addEventListener("click", async () => {
  if (!savedHistory.length) return;
  if (!window.confirm(tr("historyClearConfirm"))) return;
  await historyStore.clear();
  savedHistory = [];
  activeHistoryId = null;
  runHistory.length = 0;
  renderHistorySidebar();
  renderHistory();
});

/* ---- Top-Bar Engine Switcher Modal & Offline PWA Cache ---- */

function setOfflineFeedback(spec) {
  offlineFeedbackSpec = spec;
  if (!offlineActionFeedback) return;
  if (!spec) {
    offlineActionFeedback.hidden = true;
    offlineActionFeedback.textContent = "";
    offlineActionFeedback.dataset.error = "false";
    return;
  }
  offlineActionFeedback.hidden = false;
  offlineActionFeedback.dataset.error = String(Boolean(spec.error));
  offlineActionFeedback.textContent = tr(spec.key, spec.vars);
}

async function estimateCacheBytes(cache, requests) {
  let bytes = 0;
  for (const request of requests) {
    try {
      const resp = await cache.match(request);
      if (!resp) continue;
      const headerLen = Number(resp.headers.get("content-length"));
      if (Number.isFinite(headerLen) && headerLen > 0) {
        bytes += headerLen;
      } else {
        const blob = await resp.blob();
        bytes += blob.size;
      }
    } catch {
      // Ignore individual unreadable cache entries.
    }
  }
  return bytes;
}

async function querySwInfo(sw) {
  if (!sw || typeof MessageChannel !== "function") return null;
  return new Promise(resolve => {
    const channel = new MessageChannel();
    const timer = setTimeout(() => resolve(null), 1000);
    channel.port1.onmessage = event => {
      clearTimeout(timer);
      resolve(event.data ?? null);
    };
    try {
      sw.postMessage({type: "GET_VERSION"}, [channel.port2]);
    } catch {
      clearTimeout(timer);
      resolve(null);
    }
  });
}

async function listShellCacheNames() {
  if (typeof globalThis.caches?.keys !== "function") return [];
  const names = await caches.keys();
  return names.filter(name => name.startsWith(SHELL_CACHE_PREFIX));
}

async function resolveActiveShellCacheName() {
  const swInfo = await querySwInfo(navigator.serviceWorker?.controller ?? swRegistration?.active);
  if (swInfo?.cacheName) return swInfo.cacheName;
  const existing = await listShellCacheNames();
  return existing[0] ?? DEFAULT_SHELL_CACHE_NAME;
}

async function refreshOfflineCacheStatus() {
  if (!offlineCacheStatus || !offlineCacheDetail) return;
  if (typeof globalThis.caches?.open !== "function") {
    offlineCacheStatus.textContent = tr("offlineUnsupportedBadge");
    offlineCacheStatus.dataset.ready = "false";
    offlineCacheDetail.textContent = "";
    if (downloadOfflinePackButton) downloadOfflinePackButton.disabled = true;
    if (clearOfflineCacheButton) clearOfflineCacheButton.disabled = true;
    return;
  }
  try {
    const shellNames = await listShellCacheNames();
    const shellCaches = await Promise.all(shellNames.map(name => caches.open(name)));
    const wasmCache = await caches.open(WASM_CACHE_NAME);
    const shellKeyGroups = await Promise.all(shellCaches.map(cache => cache.keys()));
    const wasmKeys = await wasmCache.keys();
    const shellKeysCount = shellKeyGroups.reduce((sum, keys) => sum + keys.length, 0);
    const allUrls = [...shellKeyGroups.flat(), ...wasmKeys].map(req => req.url);
    const hasWasm = allUrls.some(url =>
      /\/engine\/[a-f0-9]{64}\/part-\d+$/.test(url) || /generativeqc_web(?:_mt)?\.wasm(?:$|[?#])/.test(url));
    const hasShell = shellKeysCount >= 4;
    const isReady = hasWasm && hasShell;
    const totalCount = shellKeysCount + wasmKeys.length;
    let totalBytes = await estimateCacheBytes(wasmCache, wasmKeys);
    for (let i = 0; i < shellCaches.length; ++i) {
      totalBytes += await estimateCacheBytes(shellCaches[i], shellKeyGroups[i]);
    }
    offlineCacheStatus.textContent = tr(isReady ? "offlineReadyBadge" : "offlinePartialBadge");
    offlineCacheStatus.dataset.ready = String(isReady);
    offlineCacheDetail.textContent = tr("offlineCacheDetail", {
      count: totalCount,
      mb: (totalBytes / 1048576).toFixed(1),
      wasm: tr(hasWasm ? "offlineYes" : "offlineNo"),
    });
    if (clearOfflineCacheButton) clearOfflineCacheButton.disabled = totalCount === 0;
  } catch {
    offlineCacheStatus.textContent = tr("offlinePartialBadge");
    offlineCacheStatus.dataset.ready = "false";
  }
}

async function cacheShardedManifest(shellCache, wasmCache) {
  const manifestResp = await fetch("./engine-manifest.json", {cache: "no-cache"});
  if (!manifestResp.ok) return {found: false, updated: false};
  const manifestClone = manifestResp.clone();
  const manifest = await manifestResp.json();
  await shellCache.put("./engine-manifest.json", manifestClone);
  const chosen = (self.crossOriginIsolated && manifest?.threaded) ? manifest.threaded : manifest;
  if (!chosen?.version || !Array.isArray(chosen.parts)) return {found: false, updated: false};
  let updated = false;
  if (chosen.glue) {
    const glueUrl = new URL(`./${chosen.glue}`, location.href).href;
    if (!(await wasmCache.match(glueUrl))) {
      const glueResp = await fetch(glueUrl);
      if (glueResp.ok) { await wasmCache.put(glueUrl, glueResp); updated = true; }
    }
  }
  for (let i = 0; i < chosen.parts.length; ++i) {
    const name = `part-${String(i).padStart(2, "0")}`;
    const partUrl = new URL(`./engine/${chosen.version}/${name}`, location.href).href;
    if (!(await wasmCache.match(partUrl))) {
      const partResp = await fetch(partUrl);
      if (partResp.ok) { await wasmCache.put(partUrl, partResp); updated = true; }
    }
  }
  const pruned = await pruneStaleWasmCache(wasmCache, chosen.version);
  return {found: true, updated: updated || pruned > 0, version: chosen.version};
}

async function downloadOfflinePack() {
  if (typeof globalThis.caches?.open !== "function") return;
  if (downloadOfflinePackButton) downloadOfflinePackButton.disabled = true;
  setOfflineFeedback({key: "downloadingOfflinePack"});
  try {
    const shellCacheName = await resolveActiveShellCacheName();
    const [shellCache, wasmCache] = await Promise.all([
      caches.open(shellCacheName),
      caches.open(WASM_CACHE_NAME),
    ]);
    const shellTargets = [
      "./", "./index.html", "./style.css", "./manifest.webmanifest",
      "./icons/icon.svg", "./icons/icon-192.png", "./icons/icon-512.png",
      "./agent.mjs", "./agent-history.mjs", "./agent-skills.mjs", "./agent-tools.mjs", "./agent-ui.mjs",
      "./app.mjs", "./basis.mjs", "./builder.mjs", "./charts.mjs", "./citation.mjs", "./command-palette.mjs",
      "./cube.mjs", "./engine.mjs", "./eri-scratch.mjs", "./history-store.mjs",
      "./i18n.mjs", "./interop-formats.mjs", "./job-log.mjs", "./marching-cubes.mjs", "./methods.mjs",
      "./mlip-loader.mjs", "./mlip-opt.mjs", "./mlip-webgpu.mjs", "./molecule.mjs", "./multiwfn-kit.mjs", "./orbital-sampler.mjs", "./orbitals.mjs",
      "./presets.mjs", "./properties.mjs", "./pub-view.mjs", "./pwa-update.mjs", "./qc-diagnostics.mjs",
      "./reaction-diagram.mjs", "./reaction-path.mjs", "./realspace.mjs", "./remote-engine.mjs", "./scan-conformers.mjs",
      "./si-export.mjs", "./sketcher2d.mjs", "./smiles.mjs", "./smiles-worker.mjs", "./solvation.mjs", "./spectra-excited.mjs", "./structure-gen.mjs",
      "./symmetry.mjs", "./thermo.mjs", "./trajectory.mjs", "./wasm-package.mjs",
      "./wavefunction-analysis.mjs", "./webgl-view.mjs", "./webgpu.mjs",
      "./webgpu-compute.mjs", "./webgpu-orbitals.mjs", "./webgpu-rij.mjs", "./webgpu-xc.mjs",
      "./webgpu-xc-worker.mjs", "./worker.mjs",
      "./basis-data/6-31g.json", "./basis-data/6-31g-d.json", "./basis-data/6-31g-dp.json",
      "./basis-data/6-31+g-d.json", "./basis-data/6-311++g-dp.json",
      "./basis-data/cc-pvdz.json", "./basis-data/cc-pvtz.json", "./basis-data/aug-cc-pvdz.json",
      "./basis-data/aug-cc-pvtz.json", "./basis-data/aug-cc-pvqz.json",
      "./basis-data/def2-svp.json", "./basis-data/def2-tzvp.json", "./basis-data/def2-tzvpp.json", "./basis-data/sto-3g.json",
      "./basis-data/cc-pvdz-rifit.json",
      "./basis-data/def2-svp-rifit.json", "./basis-data/def2-tzvp-rifit.json",
      "./basis-data/def2-universal-jfit.json", "./basis-data/def2-universal-jkfit.json",
    ];
    await Promise.allSettled(shellTargets.map(async asset => {
      const resp = await fetch(asset, {cache: "no-cache"});
      if (resp.ok) await shellCache.put(asset, resp);
    }));

    // Cache sharded release engine parts if engine-manifest.json is present;
    // otherwise cache direct dev-server WASM + glue binaries.
    let cachedSharded = false;
    try {
      const sharded = await cacheShardedManifest(shellCache, wasmCache);
      cachedSharded = sharded.found;
    } catch {
      // Fall through to direct WASM binaries.
    }
    if (!cachedSharded) {
      const isMt = cachedWasm?.glueUrl
        ? /generativeqc_web_mt\.mjs(?:$|[?#])/.test(cachedWasm.glueUrl)
        : wasmThreads > 1;
      const directAssets = isMt
        ? ["./generativeqc_web_mt.wasm", "./generativeqc_web_mt.mjs"]
        : ["./generativeqc_web.wasm", "./generativeqc_web.mjs"];
      await Promise.allSettled(directAssets.map(async asset => {
        const resp = await fetch(asset);
        if (resp.ok) await wasmCache.put(new URL(asset, location.href).href, resp);
      }));
    }
    await refreshOfflineCacheStatus();
    setOfflineFeedback({key: "offlinePackDone"});
  } catch (error) {
    setOfflineFeedback({key: "offlinePackFailed", vars: {message: error.message}, error: true});
  } finally {
    if (downloadOfflinePackButton) downloadOfflinePackButton.disabled = false;
  }
}

async function checkForPwaUpdates() {
  if (checkUpdatesButton) checkUpdatesButton.disabled = true;
  setOfflineFeedback({key: "checkingUpdatesFeedback"});
  try {
    let foundUpdate = false;
    if (swRegistration) {
      await swRegistration.update();
      if (swRegistration.installing || swRegistration.waiting) {
        foundUpdate = true;
        if (swRegistration.waiting) {
          if (!active && !importing) {
            swRegistration.waiting.postMessage({type: "SKIP_WAITING"});
          } else if (updateBanner) {
            updateBanner.hidden = false;
          }
        }
      }
    }
    // If the user has an offline WASM cache populated, check engine-manifest.json
    // for a newer WASM hash, download new shards, and prune old hashes cleanly.
    if (typeof globalThis.caches?.open === "function") {
      const wasmCache = await caches.open(WASM_CACHE_NAME);
      const wasmKeys = await wasmCache.keys();
      if (wasmKeys.length > 0) {
        const shellCache = await caches.open(await resolveActiveShellCacheName());
        try {
          const sharded = await cacheShardedManifest(shellCache, wasmCache);
          if (sharded.updated) foundUpdate = true;
        } catch {
          // Ignore missing manifest in unsharded dev-server layouts.
        }
      }
    }
    await refreshOfflineCacheStatus();
    setOfflineFeedback({key: foundUpdate ? "updateFoundFeedback" : "upToDateFeedback"});
  } catch (error) {
    setOfflineFeedback({key: "updateCheckFailedFeedback", vars: {message: error.message}, error: true});
  } finally {
    if (checkUpdatesButton) checkUpdatesButton.disabled = false;
  }
}

async function clearOfflineCache() {
  if (typeof globalThis.caches?.delete !== "function") return;
  const shellNames = await listShellCacheNames();
  await Promise.all([
    ...shellNames.map(name => caches.delete(name)),
    caches.delete(WASM_CACHE_NAME),
  ]);
  await refreshOfflineCacheStatus();
  setOfflineFeedback({key: "offlineCacheCleared"});
}

function openEngineDialog() {
  if (!engineDialog) return;
  syncEngineDialogCards();
  refreshOfflineCacheStatus();
  if (!engineDialog.open) engineDialog.showModal();
}

engine?.addEventListener("click", openEngineDialog);
openEngineFromSolver?.addEventListener("click", openEngineDialog);
engineDialogClose?.addEventListener("click", () => engineDialog?.close());
engineDialog?.addEventListener("click", event => {
  if (event.target === engineDialog) engineDialog.close();
});
selectBackendWasm?.addEventListener("click", () => switchBackend("wasm"));
selectBackendRemote?.addEventListener("click", () => switchBackend("remote"));
downloadOfflinePackButton?.addEventListener("click", downloadOfflinePack);
checkUpdatesButton?.addEventListener("click", checkForPwaUpdates);
clearOfflineCacheButton?.addEventListener("click", clearOfflineCache);
applyUpdateButton?.addEventListener("click", () => location.reload());
copyServerCmdButton?.addEventListener("click", async () => {
  const cmd = serverLaunchCmd?.textContent?.trim() || "generativeqc-serve --open";
  try {
    await navigator.clipboard.writeText(cmd);
    setRemoteStatus({key: "copiedCmdFeedback"});
  } catch {
    setRemoteStatus({key: "copyFailed", error: true});
  }
});

async function probeAndConnectLocalEngine() {
  if (active) return;
  const targetUrl = (remoteUrl?.value || "").trim() || "http://127.0.0.1:8787";
  if (detectLocalEngine) detectLocalEngine.disabled = true;
  setRemoteStatus({key: "detectingLocalEngine"});
  try {
    const probe = await probeLocalEngine(targetUrl);
    if (probe.status === "ready") {
      if (remoteUrl) remoteUrl.value = probe.url;
      if (computeBackend) computeBackend.value = "remote";
      if (backendMode !== "remote") switchBackend("remote");
      else connectRemoteServer();
      return;
    }
    if (probe.status === "auth-required") {
      if (remoteUrl) remoteUrl.value = probe.url;
      setRemoteStatus({key: "localEngineAuthRequired", vars: {url: probe.url}});
      remoteToken?.focus();
      return;
    }
    setRemoteStatus({key: "localEngineNotFound", vars: {url: probe.url}, error: true});
  } catch (error) {
    setRemoteStatus({key: "localEngineNotFound", vars: {url: targetUrl}, error: true});
  } finally {
    if (detectLocalEngine) detectLocalEngine.disabled = Boolean(active);
  }
}

detectLocalEngine?.addEventListener("click", probeAndConnectLocalEngine);

function handleBackendHash(rawHash) {
  const parsed = parseBackendHash(rawHash);
  if (!parsed) return false;
  // Strip sensitive #backend=...&token=... immediately so credentials never linger
  // in browser history, address bars, or bookmarks.
  try {
    history.replaceState(null, "", `${location.pathname}${location.search}`);
  } catch {
    // Ignore restricted history contexts.
  }
  if (remoteUrl) remoteUrl.value = parsed.url;
  if (remoteToken) remoteToken.value = parsed.token;
  writeStorage(remoteUrlKey, parsed.url);
  if (computeBackend) computeBackend.value = "remote";
  if (backendMode !== "remote") switchBackend("remote");
  else connectRemoteServer();
  return true;
}

window.addEventListener("hashchange", () => {
  handleBackendHash(location.hash);
});

window.addEventListener("beforeinstallprompt", event => {
  event.preventDefault();
  deferredInstallPrompt = event;
  if (installPwaButton) installPwaButton.hidden = false;
});
window.addEventListener("appinstalled", () => {
  deferredInstallPrompt = null;
  if (installPwaButton) installPwaButton.hidden = true;
});
installPwaButton?.addEventListener("click", async () => {
  if (!deferredInstallPrompt) return;
  try {
    await deferredInstallPrompt.prompt();
    setOfflineFeedback({key: "pwaInstalledFeedback"});
  } finally {
    deferredInstallPrompt = null;
    installPwaButton.hidden = true;
  }
});

function registerServiceWorker() {
  if (typeof navigator === "undefined" || !("serviceWorker" in navigator)) return;
  const secureLocal = location.protocol === "https:" ||
    location.hostname === "localhost" || location.hostname === "127.0.0.1";
  if (!secureLocal) return;
  // Ignore controllerchange fired during the very first Service Worker install;
  // only auto-reload or show the update banner when replacing an older controller.
  const hadInitialController = Boolean(navigator.serviceWorker.controller);
  navigator.serviceWorker.addEventListener("controllerchange", async () => {
    const swInfo = await querySwInfo(navigator.serviceWorker.controller);
    const nextVersion = swInfo?.version ?? "";
    const action = decideSwUpdateAction({
      hadInitialController,
      isBusy: Boolean(active || importing),
      nextVersion,
      lastReloadRecord: readReloadGuard(globalThis.sessionStorage),
      nowMs: Date.now(),
    });
    if (action === "reload") {
      writeReloadGuard(globalThis.sessionStorage, nextVersion, Date.now());
      location.reload();
    } else if (action === "banner" && updateBanner) {
      updateBanner.hidden = false;
    }
  });
  navigator.serviceWorker.register("./sw.js", {updateViaCache: "none"}).then(reg => {
    swRegistration = reg;
    lastSwUpdateCheckAt = Date.now();
    reg.update().catch(() => {});
    if (reg.waiting && hadInitialController && updateBanner) {
      updateBanner.hidden = false;
    }
    reg.addEventListener("updatefound", () => {
      const installing = reg.installing;
      if (!installing) return;
      installing.addEventListener("statechange", () => {
        if (installing.state === "installed" && navigator.serviceWorker.controller) {
          if (!active && !importing) {
            installing.postMessage({type: "SKIP_WAITING"});
          } else if (updateBanner) {
            updateBanner.hidden = false;
          }
        }
      });
    });
  }).catch(() => {
    // Service Worker registration is an optional progressive enhancement.
  });
  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState !== "visible" || !navigator.onLine || !swRegistration) return;
    if (Date.now() - lastSwUpdateCheckAt < 60_000) return;
    lastSwUpdateCheckAt = Date.now();
    swRegistration.update().catch(() => {});
  });
}

/* ---- Point-Group Symmetry, Quick Add/Remove H, 1D PES Scan & Conformer Search ---- */

function updatePointGroupBadge() {
  if (!pointGroupBadge) return;
  if (!model?.numbers?.length) {
    pointGroupBadge.textContent = "—";
    return;
  }
  try {
    const det = detectPointGroup(model.numbers, model.coordinates, 0.08);
    pointGroupBadge.textContent = det.pointGroup;
  } catch {
    pointGroupBadge.textContent = "C1";
  }
}

symmetrizeButton?.addEventListener("click", () => {
  if (!model || model.numbers.length < 2 || active || importing || batchTask) return;
  const sym = symmetrizeGeometry(model.numbers, model.coordinates, 0.15);
  if (sym.pointGroup === "C1") {
    messageKey("symmetrizedC1");
    return;
  }
  const savedCharges = atomCharges ? atomCharges.slice() : null;
  rememberGeometry(true);
  view.holdFit();
  xyz.value = formatXYZ(sym.numbers, sym.coordinates, `Symmetrized (${sym.pointGroup}) · Å`);
  updateGeometry(true, savedCharges);
  commitGeometrySnapshot();
  repairSpin();
  persistSession();
  messageKey("symmetrizedDone", {pg: sym.pointGroup, shift: sym.rmsShift.toFixed(4)});
});

addHydrogensButton?.addEventListener("click", () => {
  if (!model || active || importing || batchTask) return;
  const next = addHydrogens(model);
  if (!next.added) {
    messageKey("addedHydrogensNone");
    return;
  }
  rememberGeometry(true);
  view.holdFit();
  xyz.value = formatXYZ(next.numbers, next.coordinates, "Hydrogens Added · Å");
  updateGeometry(true, null);
  commitGeometrySnapshot();
  repairSpin();
  persistSession();
  messageKey("addedHydrogensDone", {count: next.added});
});

removeHydrogensButton?.addEventListener("click", () => {
  if (!model || active || importing || batchTask) return;
  try {
    const next = removeHydrogens(model);
    if (!next.removed) {
      messageKey("removedHydrogensNone");
      return;
    }
    rememberGeometry(true);
    view.holdFit();
    xyz.value = formatXYZ(next.numbers, next.coordinates, "Hydrogens Removed · Å");
    updateGeometry(true, null);
    commitGeometrySnapshot();
    repairSpin();
    persistSession();
    messageKey("removedHydrogensDone", {count: next.removed});
  } catch {
    messageKey("removedHydrogensAllError", undefined, true);
  }
});

function selectScanTab(tabId) {
  if (!tabId) return;
  activeScanTab = tabId;
  for (const btn of scanTabButtons) {
    btn.setAttribute("aria-selected", String(btn.dataset.scanTab === tabId));
  }
  for (const panel of scanTabPanels) {
    panel.hidden = panel.dataset.scanPanel !== tabId;
  }
}

for (const btn of scanTabButtons) {
  btn.addEventListener("click", () => selectScanTab(btn.dataset.scanTab));
}

function syncScanDialogButtons() {
  if (!scanDialog) return;
  const running = Boolean(batchTask);
  const runningScan = batchTask?.kind === "scan";
  const runningConf = batchTask?.kind === "conformers";
  const canLaunch = Boolean(model && model.numbers.length >= 2 && ready && !active && !importing && !running);
  const hasScanPoints = scanState.points.some(p => Number.isFinite(p?.energy));
  if (scanRunButton) scanRunButton.disabled = !canLaunch;
  if (scanStopButton) scanStopButton.hidden = !runningScan;
  if (scanSendPeakTsButton) scanSendPeakTsButton.disabled = running || !hasScanPoints;
  if (scanExportXyzButton) scanExportXyzButton.disabled = !hasScanPoints;
  if (scanExportCsvButton) scanExportCsvButton.disabled = !hasScanPoints;
  if (confRunButton) confRunButton.disabled = !canLaunch;
  if (confStopButton) confStopButton.hidden = !runningConf;
  if (confExportXyzButton) confExportXyzButton.disabled = !conformerState.results.length;
}

function updateScanCoordHint({applyDefaults = false} = {}) {
  if (!scanCoordHint || !scanAtomsInput) return;
  if (!model?.numbers?.length) {
    scanCoordHint.textContent = "";
    return;
  }
  const atoms = parseAtomIndices(scanAtomsInput.value, model.numbers.length);
  if (!atoms) {
    scanCoordHint.textContent = tr("scanCoordInvalid");
    scanCoordHint.dataset.error = "true";
    return;
  }
  const measured = measureSelection(model, atoms);
  if (!measured) {
    scanCoordHint.textContent = tr("scanCoordInvalid");
    scanCoordHint.dataset.error = "true";
    return;
  }
  scanCoordHint.dataset.error = "false";
  if (measured.kind === "distance") {
    scanCoordHint.textContent = tr("scanCoordDistance", {value: measured.value.toFixed(3)});
    if (applyDefaults) {
      scanStartInput.value = Math.max(0.5, measured.value - 0.25).toFixed(2);
      scanEndInput.value = (measured.value + 0.75).toFixed(2);
      scanStepsInput.value = "11";
    }
  } else if (measured.kind === "angle") {
    scanCoordHint.textContent = tr("scanCoordAngle", {value: measured.value.toFixed(1)});
    if (applyDefaults) {
      scanStartInput.value = Math.max(45, measured.value - 25).toFixed(1);
      scanEndInput.value = Math.min(175, measured.value + 25).toFixed(1);
      scanStepsInput.value = "11";
    }
  } else {
    scanCoordHint.textContent = tr("scanCoordDihedral", {value: measured.value.toFixed(1)});
    if (applyDefaults) {
      scanStartInput.value = "0";
      scanEndInput.value = "360";
      scanStepsInput.value = "13";
    }
  }
}

function populateConformerMethodOptions() {
  if (!confMethodSelect) return;
  const previous = confMethodSelect.value;
  const spin = Math.max(1, Number(multiplicity.value) || 1);
  const choices = [];
  const tryAdd = (groupId, labelOverride) => {
    const grp = catalog.get(groupId);
    const sel = chooseMethod(grp, spin);
    if (sel?.cpu && sel?.forces && !choices.some(c => c.value === groupId)) {
      choices.push({value: groupId, label: labelOverride || grp.label});
    }
  };
  tryAdd("gfn2-xtb", "GFN2-xTB");
  tryAdd("gfn1-xtb", "GFN1-xTB");
  if (method.value && !choices.some(c => c.value === method.value)) {
    const grp = catalog.get(method.value);
    const sel = chooseMethod(grp, spin);
    if (sel?.cpu && sel?.forces) {
      choices.push({value: method.value, label: tr("confMethodActive", {method: grp.label})});
    }
  }
  if (!choices.length && method.value) {
    choices.push({value: method.value, label: method.value.toUpperCase()});
  }
  confMethodSelect.replaceChildren(...choices.map(c => new Option(c.label, c.value)));
  if (previous && choices.some(c => c.value === previous)) {
    confMethodSelect.value = previous;
  } else if (choices.length) {
    confMethodSelect.value = choices[0].value;
  }
}

function refreshConformerBondsInfo() {
  if (!confBondsInfo || !model?.numbers?.length) return;
  const bonds = detectRotatableBonds(model.numbers, model.coordinates);
  if (bonds.length) {
    confBondsInfo.textContent = tr("confBondsDetected", {
      count: bonds.length,
      bonds: bonds.map(b => b.label).join(", "),
    });
  } else {
    confBondsInfo.textContent = tr("confBondsNone");
  }
}

function renderScanChart() {
  if (!scanChartBox || !scanSummaryEl) return;
  const unit = scanUnitSelect?.value || "kcal";
  scanState.unit = unit;
  const summary = summarizeScan(scanState.points, unit);
  if (!summary) {
    scanChartBox.hidden = true;
    scanChartBox.innerHTML = "";
    scanSummaryEl.hidden = true;
    return;
  }
  const nAtoms = scanState.atoms.length;
  const xLabel = nAtoms === 2 ? tr("scanXAxisDistance")
    : nAtoms === 3 ? tr("scanXAxisAngle") : tr("scanXAxisDihedral");
  scanChartBox.innerHTML = renderPesScanSvg(scanState.points, scanState.activeIndex, {
    unit,
    xLabel,
    ariaLabel: tr("scanChartAria"),
  });
  scanChartBox.hidden = false;
  const minPt = scanState.points[summary.minIndex];
  scanSummaryEl.textContent = tr("scanSummaryText", {
    minStep: summary.minIndex + 1,
    minCoord: minPt ? `${minPt.coordinate.toFixed(nAtoms === 2 ? 3 : 1)}${nAtoms === 2 ? " Å" : "°"}` : "—",
    barrier: summary.barrier.toFixed(2),
    unit: summary.symbol,
  });
  scanSummaryEl.hidden = false;
  scanChartBox.querySelectorAll("[data-scan-index]").forEach(node => {
    const loadPoint = () => {
      const idx = Number(node.dataset.scanIndex);
      const pt = scanState.points[idx];
      if (!pt?.coordinates) return;
      scanState.activeIndex = idx;
      rememberGeometry(true);
      view.holdFit();
      xyz.value = formatXYZ(scanState.numbers, pt.coordinates, `Scan step ${idx + 1} (${pt.coordinate.toFixed(2)}) · Å`);
      updateGeometry(true, null);
      commitGeometrySnapshot();
      persistSession();
      renderScanChart();
      messageKey("scanStepLoaded", {
        step: idx + 1,
        coord: `${pt.coordinate.toFixed(nAtoms === 2 ? 3 : 1)}${nAtoms === 2 ? " Å" : "°"}`,
      });
    };
    node.addEventListener("click", loadPoint);
    node.addEventListener("keydown", event => {
      if (event.key === "Enter" || event.key === " ") { event.preventDefault(); loadPoint(); }
    });
  });
}

function renderConformerTable() {
  if (!confTableBox) return;
  const list = conformerState.results;
  if (!list.length) {
    confTableBox.hidden = true;
    confTableBox.replaceChildren();
    return;
  }
  const table = document.createElement("table");
  table.className = "conf-table";
  const head = table.createTHead().insertRow();
  for (const key of ["confColRank", "confColDelta", "confColPop", "confColRmsd", "confColEnergy"]) {
    const th = document.createElement("th");
    th.scope = "col";
    th.textContent = tr(key);
    head.append(th);
  }
  const body = table.createTBody();
  for (const conf of list) {
    const row = body.insertRow();
    row.dataset.confRank = String(conf.rank);
    row.dataset.active = String(conf.rank === conformerState.activeRank);
    row.tabIndex = 0;
    row.insertCell().textContent = `#${conf.rank}`;
    row.insertCell().textContent = conf.deltaKcal.toFixed(2);
    row.insertCell().textContent = `${conf.boltzmannPercent.toFixed(1)}%`;
    row.insertCell().textContent = conf.rmsdVsMin.toFixed(3);
    row.insertCell().textContent = conf.energy.toFixed(6);
    const loadConf = () => {
      conformerState.activeRank = conf.rank;
      rememberGeometry(true);
      view.holdFit();
      xyz.value = formatXYZ(
        conformerState.numbers,
        conf.coordinates,
        `Conformer #${conf.rank} (dE=${conf.deltaKcal.toFixed(2)} kcal/mol, Pop=${conf.boltzmannPercent.toFixed(1)}%) · Å`,
      );
      updateGeometry(true, null);
      commitGeometrySnapshot();
      persistSession();
      renderConformerTable();
      messageKey("confLoadedStatus", {
        rank: conf.rank,
        delta: conf.deltaKcal.toFixed(2),
        pop: conf.boltzmannPercent.toFixed(1),
      });
    };
    row.addEventListener("click", loadConf);
    row.addEventListener("keydown", event => {
      if (event.key === "Enter" || event.key === " ") { event.preventDefault(); loadConf(); }
    });
  }
  confTableBox.replaceChildren(table);
  confTableBox.hidden = false;
}

function refreshScanDialogLabels() {
  if (!scanDialog) return;
  updateScanCoordHint({applyDefaults: false});
  refreshConformerBondsInfo();
  populateConformerMethodOptions();
  if (scanState.points.length) renderScanChart();
  if (conformerState.results.length) renderConformerTable();
  refreshReactionDialogLabels();
}

function buildStepJobPayload(geom, {methodGroupId = null, optimizeStep = false, constraints = null} = {}) {
  const chargeVal = Number(charge.value) || 0;
  const spinVal = Number(multiplicity.value) || 1;
  const spinMode = activeSpinMode();
  const targetGroupId = methodGroupId || method.value;
  const group = catalog.get(targetGroupId);
  const selected = chooseMethod(group, spinVal, spinMode);
  if (!selected?.cpu) throw new Error(`Method ${targetGroupId} is not available for spin ${spinVal}.`);
  const isRemote = backendMode === "remote";
  const mlipSelected = isMlipMethod(selected.name);
  const executeRemotely = isRemote && !mlipSelected;
  if (isRemote && mlipSelected && !worker) {
    throw new Error(tr("mlipWasmRequired"));
  }
  const isUnrestrictedMeanField = selected.name === "uhf" || selected.name.endsWith("-uks") || selected.name.startsWith("libxc-uks:");
  const brokenSymmetry = spinMode === "unrestricted" && spinVal === 1 && isUnrestrictedMeanField;
  const restrictedOpen = spinMode === "restricted_open" && spinVal > 1;
  const hasConstraints = Array.isArray(constraints) && constraints.length > 0;
  if (executeRemotely && (brokenSymmetry || restrictedOpen || selected.name === "casscf" || hasConstraints)) {
    throw new Error(
      currentLang === "en"
        ? "CASSCF, ROHF/ROKS, broken-symmetry singlet UHF/UKS, and constrained relaxed scans currently require the local WebAssembly engine."
        : "CASSCF、ROHF/ROKS、破缺对称单重态与受约束柔性扫描目前仅支持本地 WebAssembly 引擎。",
    );
  }
  if (mlipSelected && optimizeStep && hasConstraints) {
    throw new Error(
      currentLang === "en"
        ? "Relaxed PES scans with geometry constraints are not yet supported for MLIP methods; use Rigid scan or a quantum chemistry method."
        : "MLIP 暂不支持带几何约束的柔性扫描；请改用刚性扫描或量子化学方法。",
    );
  }
  const useActiveBasis = !methodGroupId || methodGroupId === method.value;
  const canScfDf = supportsScfDf(group, selected);
  let solvationConfig = {active: false, id: "none", dielectric: 1.0};
  if (!mlipSelected && solventSelect) {
    solvationConfig = resolveSolventConfig(solventSelect.value, solventEpsilon?.value);
  }
  const job = {
    numbers: geom.numbers,
    coordinates: geom.coordinates,
    method: selected.name,
    basis: isBuiltinBasisMethod(targetGroupId) ? "" : (selected.basis || basis.value),
    charge: chargeVal,
    multiplicity: spinVal,
    brokenSymmetry,
    restrictedOpen,
    ...(selected.name === "casscf" ? {casscf: activeCasscfSpace()} : {}),
    withForces: Boolean(optimizeStep),
    optimize: Boolean(optimizeStep),
    ...(hasConstraints ? {constraints} : {}),
    wasmThreads,
    scfDensityFittingAvailable: canScfDf,
    remoteBackend: executeRemotely,
    serverDevice: executeRemotely ? remoteDevice : undefined,
    ...(solvationConfig.active ? {solvation: solvationConfig} : {}),
    ...(mlipSelected ? {
      mlipConfig: {mirror: mlipMirror?.value || "auto", customUrl: mlipCustomUrl?.value.trim() || ""},
    } : {}),
    ...(group?.dft ? {grid: Number(grid.value)} : {}),
  };
  if (selected.auxiliary) {
    job.auxiliaryBasis = auxiliaryBasis.value;
    job.scfDensityFitting = false;
  } else if (canScfDf && (useActiveBasis ? useScfDf.checked : true)) {
    job.auxiliaryBasis = auxiliaryBasis.value || recommendedAuxiliaryBasis(selected.name) || "def2-universal-jkfit";
    job.scfDensityFitting = true;
  }
  if (useActiveBasis && !isBuiltinBasisMethod(targetGroupId) && !selected.basis && usesExternalBasis()) {
    const data = pickedBasis();
    if (!data) throw new Error("Basis set data is still loading.");
    const packed = packBasis(data, geom.numbers, basisRepresentation.value);
    job.basis = extraBases.get(basis.value) ?? data.name;
    job.basisId = basis.value;
    job.basisData = packed.data;
    job.basisRepresentation = packed.representation;
    job.basisVersion = data.version;
    if (isRemote) {
      job.basisJson = basis.value === "local-bse" ? customBasisRawText : presetRawTexts.get(basis.value);
    }
  }
  return job;
}

function executeBatchStep(stepJob, task) {
  const jobId = ++nextId;
  if (stepJob.remoteBackend) {
    const controller = new AbortController();
    task.abortController = controller;
    active = {job: stepJob, id: jobId, started: performance.now(), isBatchStep: true};
    return executeRemoteJob(remoteUrl.value, stepJob, {
      token: remoteToken.value,
      signal: controller.signal,
    }).finally(() => {
      if (active?.id === jobId) active = undefined;
      if (task.abortController === controller) task.abortController = null;
    });
  }
  return new Promise((resolve, reject) => {
    active = {job: stepJob, id: jobId, started: performance.now(), isBatchStep: true, resolve, reject};
    worker.postMessage({job: stepJob, id: jobId});
  });
}

function stopBatchTask() {
  if (!batchTask) return;
  batchTask.cancelled = true;
  if (batchTask.abortController) {
    batchTask.abortController.abort();
    batchTask.abortController = null;
  }
  if (active?.isBatchStep) {
    const rejectStep = active.reject;
    active = undefined;
    rejectStep?.(new Error("Cancelled"));
    if (backendMode !== "remote" && worker) {
      worker.terminate();
      initialize(true);
    }
  }
}

async function runPesScan() {
  if (!model || !ready || active || importing || batchTask) {
    if (scanStatusEl) {
      scanStatusEl.textContent = tr(!ready ? "scanNoEngineError" : "scanBusyError");
      scanStatusEl.dataset.error = "true";
    }
    return;
  }
  const atoms = parseAtomIndices(scanAtomsInput.value, model.numbers.length);
  if (!atoms) {
    scanStatusEl.textContent = tr("scanCoordInvalid");
    scanStatusEl.dataset.error = "true";
    return;
  }
  let coordValues;
  try {
    coordValues = buildScanCoordinateValues(scanStartInput.value, scanEndInput.value, scanStepsInput.value);
  } catch (error) {
    scanStatusEl.textContent = error.message;
    scanStatusEl.dataset.error = "true";
    return;
  }

  const baseModel = {numbers: model.numbers.slice(), coordinates: model.coordinates.slice()};
  const scanMode = scanModeSelect?.value === "relaxed" ? "relaxed" : "rigid";
  const activeGroup = catalog.get(method.value);
  const activeSelected = chooseMethod(activeGroup, Number(multiplicity.value), activeSpinMode());
  if (scanMode === "relaxed") {
    const en = currentLang === "en";
    if (!activeSelected?.forces) {
      scanStatusEl.textContent = en
        ? "The selected method does not support forces required for relaxed PES scans; use Rigid scan."
        : "当前方法不支持柔性扫描所需的解析/数值力；请改用刚性扫描。";
      scanStatusEl.dataset.error = "true";
      return;
    }
    if (isMlipMethod(activeSelected.name)) {
      scanStatusEl.textContent = en
        ? "Relaxed PES scans with geometry constraints are not yet supported for MLIP methods; use Rigid scan or a quantum chemistry method."
        : "MLIP 暂不支持带几何约束的柔性扫描；请改用刚性扫描或量子化学方法。";
      scanStatusEl.dataset.error = "true";
      return;
    }
    if (backendMode === "remote") {
      scanStatusEl.textContent = en
        ? "Relaxed PES scans with geometry constraints currently require the local WebAssembly engine; switch Engine to Local or use Rigid scan."
        : "带约束的柔性扫描目前仅支持本地 WebAssembly 引擎；请切换为本地引擎或改用刚性扫描。";
      scanStatusEl.dataset.error = "true";
      return;
    }
  }
  const constraintKind = atoms.length === 2 ? "distance" : atoms.length === 3 ? "angle" : "dihedral";
  const methodLabel = (catalog.get(method.value)?.label || method.value || "").toUpperCase();
  scanState = {
    atoms,
    mode: scanMode,
    points: coordValues.map(coordinate => ({coordinate, energy: null, coordinates: null})),
    activeIndex: -1,
    unit: scanUnitSelect?.value || "kcal",
    numbers: baseModel.numbers.slice(),
  };

  const task = {kind: "scan", cancelled: false, abortController: null};
  batchTask = task;
  scanProgressBar.hidden = false;
  scanProgressBar.max = coordValues.length;
  scanProgressBar.value = 0;
  scanStatusEl.dataset.error = "false";
  buttons();

  let completed = 0;
  let currentModel = baseModel;
  try {
    for (let i = 0; i < coordValues.length; ++i) {
      if (task.cancelled) break;
      const coordVal = coordValues[i];
      scanStatusEl.textContent = tr("scanRunningStep", {
        step: i + 1,
        total: coordValues.length,
        coord: `${coordVal.toFixed(atoms.length === 2 ? 3 : 1)}${atoms.length === 2 ? " Å" : "°"}`,
        method: methodLabel,
      });
      syncProgressChrome();
      const stepGeom = buildScanGeometry(scanMode === "relaxed" ? currentModel : baseModel, atoms, coordVal);
      const stepJob = buildStepJobPayload(stepGeom, {
        optimizeStep: scanMode === "relaxed",
        constraints: scanMode === "relaxed" ? [{kind: constraintKind, atoms, target: coordVal}] : null,
      });
      const res = await executeBatchStep(stepJob, task);
      if (task.cancelled) break;
      const outCoords = (scanMode === "relaxed" && Array.isArray(res.coordinates) && res.coordinates.length === stepGeom.coordinates.length)
        ? res.coordinates
        : stepGeom.coordinates;
      scanState.points[i] = {coordinate: coordVal, energy: res.energy, coordinates: outCoords};
      if (scanMode === "relaxed") {
        currentModel = {numbers: baseModel.numbers, coordinates: outCoords.slice()};
      }
      completed += 1;
      scanProgressBar.value = completed;
      syncProgressChrome();
      renderScanChart();
      syncScanDialogButtons();
    }
    const summary = summarizeScan(scanState.points, scanState.unit);
    if (task.cancelled) {
      scanStatusEl.textContent = tr("scanStoppedStatus", {count: completed, total: coordValues.length});
    } else if (summary) {
      scanStatusEl.textContent = tr("scanDoneStatus", {
        count: completed,
        barrier: summary.barrier.toFixed(2),
        unit: summary.symbol,
      });
    }
  } catch (error) {
    if (task.cancelled) {
      scanStatusEl.textContent = tr("scanStoppedStatus", {count: completed, total: coordValues.length});
    } else {
      scanStatusEl.textContent = error.message;
      scanStatusEl.dataset.error = "true";
    }
  } finally {
    batchTask = null;
    scanProgressBar.hidden = true;
    buttons();
  }
}

async function runConformerSearch() {
  if (!model || !ready || active || importing || batchTask) {
    if (confStatusEl) {
      confStatusEl.textContent = tr(!ready ? "scanNoEngineError" : "scanBusyError");
      confStatusEl.dataset.error = "true";
    }
    return;
  }
  const baseModel = {numbers: model.numbers.slice(), coordinates: model.coordinates.slice()};
  const targetCount = Math.max(2, Math.min(36, Math.round(Number(confCountInput.value) || 12)));
  const tempK = Number(confTempInput.value) || 298.15;
  const chosenMethodId = confMethodSelect?.value || method.value;
  const methodLabel = (catalog.get(chosenMethodId)?.label || chosenMethodId || "").toUpperCase();
  const bonds = detectRotatableBonds(baseModel.numbers, baseModel.coordinates);
  const initialConfs = generateInitialConformers(baseModel, bonds, targetCount);

  conformerState = {results: [], activeRank: -1, numbers: baseModel.numbers.slice(), temperatureK: tempK};
  const task = {kind: "conformers", cancelled: false, abortController: null};
  batchTask = task;
  confProgressBar.hidden = false;
  confProgressBar.max = initialConfs.length;
  confProgressBar.value = 0;
  confStatusEl.dataset.error = "false";
  buttons();

  const convergedRaw = [];
  try {
    for (let i = 0; i < initialConfs.length; ++i) {
      if (task.cancelled) break;
      confStatusEl.textContent = tr("confRunningStep", {
        step: i + 1,
        total: initialConfs.length,
        method: methodLabel,
      });
      syncProgressChrome();
      const stepJob = buildStepJobPayload(initialConfs[i], {methodGroupId: chosenMethodId, optimizeStep: true});
      const res = await executeBatchStep(stepJob, task);
      if (task.cancelled) break;
      convergedRaw.push({energy: res.energy, coordinates: res.coordinates});
      confProgressBar.value = i + 1;
      syncProgressChrome();
      conformerState.results = deduplicateConformers(convergedRaw, {
        energyTolKcal: 0.05,
        rmsdTol: 0.25,
        temperatureK: tempK,
      });
      renderConformerTable();
      syncScanDialogButtons();
    }
    if (task.cancelled) {
      confStatusEl.textContent = tr("confStoppedStatus", {
        count: convergedRaw.length,
        unique: conformerState.results.length,
      });
    } else {
      confStatusEl.textContent = tr("confDoneStatus", {
        raw: initialConfs.length,
        unique: conformerState.results.length,
        temp: tempK.toFixed(2),
      });
    }
  } catch (error) {
    if (task.cancelled) {
      confStatusEl.textContent = tr("confStoppedStatus", {
        count: convergedRaw.length,
        unique: conformerState.results.length,
      });
    } else {
      confStatusEl.textContent = error.message;
      confStatusEl.dataset.error = "true";
    }
  } finally {
    batchTask = null;
    confProgressBar.hidden = true;
    buttons();
  }
}

function openScanDialog() {
  if (!scanDialog || !model || model.numbers.length < 2 || active || importing) return;
  if (selection.length >= 2 && selection.length <= 4) {
    scanAtomsInput.value = selection.map(idx => idx + 1).join(" ");
  } else {
    const bonds = detectRotatableBonds(model.numbers, model.coordinates);
    if (bonds.length) {
      scanAtomsInput.value = bonds[0].atoms.map(idx => idx + 1).join(" ");
    } else {
      const adj = inferAdjacency(model.numbers, model.coordinates);
      let fallback = [0, 1];
      for (let i = 0; i < adj.length; ++i) {
        if (adj[i].length) { fallback = [i, adj[i][0]]; break; }
      }
      scanAtomsInput.value = fallback.map(idx => idx + 1).join(" ");
    }
  }
  updateScanCoordHint({applyDefaults: true});
  refreshConformerBondsInfo();
  populateConformerMethodOptions();
  syncScanDialogButtons();
  if (!scanDialog.open) scanDialog.showModal();
}

openScanDialogButton?.addEventListener("click", openScanDialog);
scanDialogClose?.addEventListener("click", () => {
  if (batchTask) stopBatchTask();
  scanDialog.close();
});
scanDialog?.addEventListener("cancel", () => {
  if (batchTask) stopBatchTask();
});
scanAtomsInput?.addEventListener("input", () => updateScanCoordHint({applyDefaults: true}));
scanUnitSelect?.addEventListener("change", () => {
  if (scanState.points.length) renderScanChart();
});
scanRunButton?.addEventListener("click", runPesScan);
scanStopButton?.addEventListener("click", stopBatchTask);
scanExportXyzButton?.addEventListener("click", () => {
  if (!scanState.points.length) return;
  download(exportScanXyz(scanState.points, scanState.numbers), "generativeqc-pes-scan.xyz", "text/plain");
});
scanExportCsvButton?.addEventListener("click", () => {
  if (!scanState.points.length) return;
  download(exportScanCsv(scanState.points), "generativeqc-pes-scan.csv", "text/csv;charset=utf-8");
});
confRunButton?.addEventListener("click", runConformerSearch);
confStopButton?.addEventListener("click", stopBatchTask);
confExportXyzButton?.addEventListener("click", () => {
  if (!conformerState.results.length) return;
  download(exportConformersXyz(conformerState.results, conformerState.numbers), "generativeqc-conformers.xyz", "text/plain");
});

/* ---- Transition State Result Banner, 1D Scan Peak -> TS, CI-NEB & Mass-Weighted IRC ---- */

function findImaginaryModeInResult(res = result) {
  const modes = res?.vibrations?.modes;
  if (!Array.isArray(modes) || !modes.length) return null;
  if (Number.isInteger(res?.ts?.imaginaryModeIndex) && res.ts.imaginaryModeIndex >= 0
      && modes[res.ts.imaginaryModeIndex]?.frequencyCm1 < -10) {
    const idx = res.ts.imaginaryModeIndex;
    return {index: idx, frequencyCm1: modes[idx].frequencyCm1, displacements: modes[idx].displacements};
  }
  let bestIdx = -1;
  let bestFreq = -10;
  for (let i = 0; i < modes.length; ++i) {
    const f = modes[i]?.frequencyCm1;
    if (Number.isFinite(f) && f < bestFreq) {
      bestFreq = f;
      bestIdx = i;
    }
  }
  if (bestIdx < 0) return null;
  return {index: bestIdx, frequencyCm1: bestFreq, displacements: modes[bestIdx].displacements};
}

function renderTsBanner() {
  if (!tsResultBanner) return;
  const ts = result?.ts;
  if (!ts) {
    tsResultBanner.hidden = true;
    return;
  }
  const verified = Boolean(ts.status === "first_order_saddle" && ts.stationaryVerified);
  tsResultBanner.hidden = false;
  tsResultBanner.dataset.verified = String(verified);
  if (tsStatusBadge) {
    tsStatusBadge.textContent = verified
      ? tr("tsVerifiedBadge")
      : tr("tsUnverifiedBadge", {status: ts.status});
  }
  const imag = findImaginaryModeInResult(result);
  if (tsImagFreqEl) {
    tsImagFreqEl.textContent = imag
      ? tr("tsImagFreqText", {freq: Math.abs(imag.frequencyCm1).toFixed(1)})
      : tr("tsNoImagFreqText", {count: ts.imaginaryCount ?? 0});
  }
  if (tsSummaryDetailEl) {
    const hessTag = ts.hessianMethod === "analytic-hvp"
      ? tr("tsHessianAnalyticTag")
      : (ts.hessianFallbackReason ? tr("tsHessianFdFallbackTag") : "");
    tsSummaryDetailEl.textContent = tr("tsBannerMetrics", {
      rms: Number.isFinite(ts.gradientRms) ? ts.gradientRms.toExponential(2) : "—",
      max: Number.isFinite(ts.gradientMax) ? ts.gradientMax.toExponential(2) : "—",
      curv: Number.isFinite(ts.targetCurvature) ? ts.targetCurvature.toFixed(4) : "—",
      ov: Number.isFinite(ts.targetOverlap) ? ts.targetOverlap.toFixed(3) : "—",
      steps: ts.acceptedSteps ?? 0,
      attempts: ts.attempts ?? 0,
      hess: ts.hessianCalls ?? 0,
      hessTag,
    });
  }
  if (tsAnimateImagButton) tsAnimateImagButton.disabled = !imag;
  if (tsRunIrcButton) tsRunIrcButton.disabled = !imag;
}

tsAnimateImagButton?.addEventListener("click", () => {
  const imag = findImaginaryModeInResult(result);
  if (!imag) return;
  selectResultTab("vibrations");
  if (modePicker) {
    modePicker.value = String(imag.index);
    renderVibrationSpectrum();
  }
  if (vibrationFrame) stopVibration();
  playVibration();
});

tsRunIrcButton?.addEventListener("click", () => {
  openReactionDialog("irc");
});

scanSendPeakTsButton?.addEventListener("click", () => {
  const summary = summarizeScan(scanState.points, scanState.unit);
  if (!summary || summary.maxIndex < 0) return;
  const peak = scanState.points[summary.maxIndex];
  if (!peak?.coordinates) return;
  const nAtoms = scanState.atoms.length;
  rememberGeometry(true);
  view.holdFit();
  xyz.value = formatXYZ(
    scanState.numbers,
    peak.coordinates,
    `TS Guess from Scan Peak (${peak.coordinate.toFixed(2)}) · Å`,
  );
  updateGeometry(true, null);
  commitGeometrySnapshot();
  repairSpin();
  persistSession();
  scanDialog?.close();
  messageKey("scanPeakSentToEditor", {
    coord: `${peak.coordinate.toFixed(nAtoms === 2 ? 3 : 1)}${nAtoms === 2 ? " Å" : "°"}`,
  });
});

function selectReactionTab(tabId) {
  if (!tabId) return;
  activeRxnTab = tabId;
  for (const btn of rxnTabButtons) {
    btn.setAttribute("aria-selected", String(btn.dataset.rxnTab === tabId));
  }
  for (const panel of rxnTabPanels) {
    panel.hidden = panel.dataset.rxnPanel !== tabId;
  }
}

for (const btn of rxnTabButtons) {
  btn.addEventListener("click", () => selectReactionTab(btn.dataset.rxnTab));
}

// Track explicit user overrides on #neb-method / #irc-method separately from
// background repopulations (e.g. applyLanguage() while the dialog is closed) so
// switching the main #method later does not leave a stale reaction method pinned.
function clearReactionMethodUserSelection() {
  if (nebMethodSelect) delete nebMethodSelect.dataset.userSelected;
  if (ircMethodSelect) delete ircMethodSelect.dataset.userSelected;
}

for (const selectEl of [nebMethodSelect, ircMethodSelect]) {
  selectEl?.addEventListener("change", () => {
    selectEl.dataset.userSelected = "true";
  });
}

function populateReactionMethodSelect(selectEl, preferredGroupId = null) {
  if (!selectEl) return;
  const prev = selectEl.dataset.userSelected === "true" ? selectEl.value : "";
  const spin = Math.max(1, Number(multiplicity.value) || 1);
  const {sections, flat, selectedValue} = buildReactionMethodChoices(catalog, spin, {
    activeMethodId: method.value,
    preferredMethodId: preferredGroupId || "",
    previousMethodId: prev,
    formatActiveLabel: label => tr("confMethodActive", {method: label}),
    lang: currentLang,
  });
  const sectionLabels = {
    recommended: tr("catReactionQuick"),
    original: tr("catOriginalMethods"),
    mlip: tr("catMlip"),
    common: tr("catCommonMethods"),
    research: tr("catResearchMethods"),
  };
  if (sections.length > 1) {
    const groups = sections.map(sec => {
      const optgroup = document.createElement("optgroup");
      optgroup.label = sectionLabels[sec.key] || sec.key;
      for (const item of sec.items) optgroup.append(new Option(item.label, item.value));
      return optgroup;
    });
    selectEl.replaceChildren(...groups);
  } else if (flat.length) {
    selectEl.replaceChildren(...flat.map(c => new Option(c.label, c.value)));
  } else if (method.value) {
    selectEl.replaceChildren(new Option(method.value.toUpperCase(), method.value));
  } else {
    selectEl.replaceChildren();
  }
  if (selectedValue) {
    selectEl.value = selectedValue;
  }
}

function stopIrcPlayback() {
  if (ircState.playTimer) {
    clearInterval(ircState.playTimer);
    ircState.playTimer = null;
    if (ircPlayButton) ircPlayButton.textContent = tr("ircPlayButton");
  }
}

function syncReactionDialogButtons() {
  if (!reactionDialog) return;
  const running = Boolean(batchTask);
  const runningNeb = batchTask?.kind === "neb";
  const runningIrc = batchTask?.kind === "irc";
  const canLaunch = Boolean(ready && !active && !importing && !running);
  const hasNebPeak = nebState.images.length >= 3 && nebState.climbingIndex > 0;
  const imag = findImaginaryModeInResult(result);
  if (nebRunButton) nebRunButton.disabled = !canLaunch;
  if (nebStopButton) nebStopButton.hidden = !runningNeb;
  if (nebRefineTsButton) nebRefineTsButton.disabled = running || !hasNebPeak;
  if (nebExportXyzButton) nebExportXyzButton.disabled = !nebState.images.length;
  if (ircRunButton) ircRunButton.disabled = !canLaunch || !imag;
  if (ircStopButton) ircStopButton.hidden = !runningIrc;
  if (ircPlayButton) ircPlayButton.disabled = running || ircState.points.length < 2;
  if (ircExportXyzButton) ircExportXyzButton.disabled = !ircState.points.length;
}

function refreshIrcSourceInfo() {
  if (!ircSourceInfo) return;
  const imag = findImaginaryModeInResult(result);
  if (imag) {
    ircSourceInfo.dataset.error = "false";
    ircSourceInfo.textContent = tr("ircSourceReady", {freq: Math.abs(imag.frequencyCm1).toFixed(1)});
  } else {
    ircSourceInfo.dataset.error = "true";
    ircSourceInfo.textContent = tr("ircSourceMissing");
  }
}

function renderNebChart() {
  if (!nebChartBox || !nebSummaryEl) return;
  if (!nebState.images.length) {
    nebChartBox.hidden = true;
    nebChartBox.innerHTML = "";
    nebSummaryEl.hidden = true;
    return;
  }
  const chartPts = nebState.images.map((coords, idx) => ({
    x: idx + 1,
    energy: nebState.energies[idx],
    deltaKcal: nebState.relativeKcal[idx],
    isTs: idx === nebState.climbingIndex,
  }));
  nebChartBox.innerHTML = renderReactionProfileSvg(chartPts, nebState.activeIndex, {
    xLabel: tr("nebXAxisLabel"),
    ariaLabel: tr("nebChartAria"),
    badgeText: `ΔE‡ = ${nebState.forwardBarrierKcal.toFixed(2)} kcal/mol`,
  });
  nebChartBox.hidden = false;
  nebSummaryEl.textContent = tr("nebSummaryText", {
    peak: nebState.climbingIndex + 1,
    fwd: nebState.forwardBarrierKcal.toFixed(2),
    rev: nebState.reverseBarrierKcal.toFixed(2),
    rxn: nebState.reactionEnergyKcal.toFixed(2),
  });
  nebSummaryEl.hidden = false;
  nebChartBox.querySelectorAll("[data-rxn-index]").forEach(node => {
    const loadImg = () => {
      const idx = Number(node.dataset.rxnIndex);
      const coords = nebState.images[idx];
      if (!coords) return;
      nebState.activeIndex = idx;
      rememberGeometry(true);
      view.holdFit();
      xyz.value = formatXYZ(nebState.numbers, coords, `CI-NEB Image #${idx + 1} · Å`);
      updateGeometry(true, null);
      commitGeometrySnapshot();
      persistSession();
      renderNebChart();
      messageKey("nebImageLoaded", {index: idx + 1, delta: nebState.relativeKcal[idx].toFixed(2)});
    };
    node.addEventListener("click", loadImg);
    node.addEventListener("keydown", event => {
      if (event.key === "Enter" || event.key === " ") { event.preventDefault(); loadImg(); }
    });
  });
}

function renderIrcChart() {
  if (!ircChartBox || !ircSummaryEl) return;
  if (!ircState.points.length) {
    ircChartBox.hidden = true;
    ircChartBox.innerHTML = "";
    ircSummaryEl.hidden = true;
    return;
  }
  const chartPts = ircState.points.map((pt, idx) => ({
    x: pt.s,
    energy: pt.energy,
    deltaKcal: pt.deltaKcal,
    isTs: idx === ircState.tsIndex,
  }));
  ircChartBox.innerHTML = renderReactionProfileSvg(chartPts, ircState.activeIndex, {
    xLabel: tr("ircXAxisLabel"),
    ariaLabel: tr("ircChartAria"),
    badgeText: `TS (s=0) · ${ircState.points.length} pts`,
  });
  ircChartBox.hidden = false;
  ircSummaryEl.textContent = tr("ircSummaryText", {
    bwdDelta: ircState.backwardDeltaKcal.toFixed(2),
    fwdDelta: ircState.forwardDeltaKcal.toFixed(2),
  });
  ircSummaryEl.hidden = false;
  ircChartBox.querySelectorAll("[data-rxn-index]").forEach(node => {
    const loadPt = () => {
      const idx = Number(node.dataset.rxnIndex);
      const pt = ircState.points[idx];
      if (!pt?.coordinates) return;
      ircState.activeIndex = idx;
      view.set({numbers: ircState.numbers, coordinates: pt.coordinates}, undefined, undefined, [], null, {});
      renderIrcChart();
      messageKey("ircPointLoaded", {index: idx + 1, s: pt.s.toFixed(3), delta: pt.deltaKcal.toFixed(2)});
    };
    node.addEventListener("click", loadPt);
    node.addEventListener("keydown", event => {
      if (event.key === "Enter" || event.key === " ") { event.preventDefault(); loadPt(); }
    });
  });
}

function refreshReactionDialogLabels() {
  if (!reactionDialog) return;
  const nebUserSelected = nebMethodSelect?.dataset.userSelected === "true";
  const ircUserSelected = ircMethodSelect?.dataset.userSelected === "true";
  const activeMethodPref = isMlipMethod(method.value) ? method.value : null;
  const ircPref = result?.method && catalog.has(result.method) ? result.method : activeMethodPref;
  populateReactionMethodSelect(nebMethodSelect, nebUserSelected ? null : activeMethodPref);
  populateReactionMethodSelect(ircMethodSelect, ircUserSelected ? null : ircPref);
  refreshIrcSourceInfo();
  if (nebState.images.length) renderNebChart();
  if (ircState.points.length) renderIrcChart();
  if (ircPlayButton) ircPlayButton.textContent = tr(ircState.playTimer ? "ircPauseButton" : "ircPlayButton");
}

function openReactionDialog(initialTab = "neb") {
  const rxnRunning = Boolean(batchTask?.kind === "neb" || batchTask?.kind === "irc");
  if (!reactionDialog || !ready || importing || (!rxnRunning && active)) return;
  selectReactionTab(rxnRunning ? batchTask.kind : initialTab);
  if (!rxnRunning && nebReactantXyz && !nebReactantXyz.value.trim()) {
    const preset = loadReactionPreset("hcn-hnc");
    nebReactantXyz.value = preset.reactantXyz;
    nebProductXyz.value = preset.productXyz;
  }
  if (!rxnRunning) refreshReactionDialogLabels();
  syncReactionDialogButtons();
  if (!reactionDialog.open) reactionDialog.showModal();
}

for (const btn of rxnPresetButtons) {
  btn.addEventListener("click", () => {
    const preset = loadReactionPreset(btn.dataset.rxnPreset);
    if (nebReactantXyz) nebReactantXyz.value = preset.reactantXyz;
    if (nebProductXyz) nebProductXyz.value = preset.productXyz;
    charge.value = String(preset.charge);
    multiplicity.value = String(preset.multiplicity);
    rememberGeometry();
    xyz.value = preset.reactantXyz;
    commitGeometrySnapshot();
    updateGeometry();
    repairSpin();
    persistSession();
    refreshReactionDialogLabels();
  });
}

nebUseCurrentR?.addEventListener("click", () => {
  if (!model) return;
  nebReactantXyz.value = formatXYZ(model.numbers, model.coordinates, "Reactant · Å");
});
nebUseCurrentP?.addEventListener("click", () => {
  if (!model) return;
  nebProductXyz.value = formatXYZ(model.numbers, model.coordinates, "Product · Å");
});

async function runNebWorkflow() {
  if (!ready || active || importing || batchTask) return;
  let reactant, product, initImages;
  try {
    reactant = parseXYZ(nebReactantXyz.value);
    product = parseXYZ(nebProductXyz.value);
    validateReactionEndpoints(reactant, product);
    const nImg = Math.max(5, Math.min(15, Math.round(Number(nebImagesInput.value) || 7)));
    initImages = interpolateIdpp(reactant, product, nImg);
  } catch (error) {
    nebStatusEl.dataset.error = "true";
    nebStatusEl.textContent = error.message;
    return;
  }

  const chosenMethodId = nebMethodSelect?.value || method.value;
  if (chosenMethodId === "harp") {
    const domain = assessMlipDomain("harp", {
      numbers: reactant.numbers,
      charge: Number(charge.value) || 0,
      multiplicity: Number(multiplicity.value) || 1,
    });
    if (domain.outOfDomainElements.length > 0) {
      nebStatusEl.dataset.error = "true";
      nebStatusEl.textContent = tr("rxnHarpDomainError");
      return;
    }
  }
  const maxIter = Math.max(5, Math.min(80, Math.round(Number(nebMaxIterInput.value) || 20)));
  const task = {kind: "neb", cancelled: false, abortController: null};
  const chosenLabel = catalog.get(chosenMethodId)?.label || chosenMethodId;
  batchTask = task;
  nebProgressBar.hidden = false;
  nebProgressBar.max = maxIter;
  nebProgressBar.removeAttribute("value");
  nebStatusEl.dataset.error = "false";
  nebStatusEl.textContent = tr("nebInitializingStatus", {method: chosenLabel});
  nebState = {
    numbers: reactant.numbers.slice(),
    images: [],
    energies: [],
    relativeKcal: [],
    climbingIndex: -1,
    activeIndex: -1,
    methodGroupId: chosenMethodId,
    charge: Number(charge.value) || 0,
    multiplicity: Number(multiplicity.value) || 1,
    forwardBarrierKcal: 0,
    reverseBarrierKcal: 0,
    reactionEnergyKcal: 0,
  };
  buttons();

  try {
    const nebRes = await runCiNeb(
      initImages,
      reactant.numbers,
      async coordsAng => {
        const job = buildStepJobPayload(
          {numbers: reactant.numbers, coordinates: coordsAng},
          {methodGroupId: chosenMethodId, optimizeStep: false},
        );
        job.withForces = true;
        return executeBatchStep(job, task);
      },
      {
        maxIter,
        isCancelled: () => task.cancelled,
        onProgress: prog => {
          nebProgressBar.max = maxIter;
          nebProgressBar.value = prog.iteration;
          const peakE = prog.energies[prog.climbingIndex];
          const barrier = (peakE - prog.energies[0]) * 627.5094740631;
          nebState = {
            ...nebState,
            images: prog.images,
            energies: prog.energies,
            relativeKcal: prog.relativeKcal,
            climbingIndex: prog.climbingIndex,
            forwardBarrierKcal: barrier,
            reverseBarrierKcal: (peakE - prog.energies.at(-1)) * 627.5094740631,
            reactionEnergyKcal: (prog.energies.at(-1) - prog.energies[0]) * 627.5094740631,
          };
          nebStatusEl.textContent = tr("nebRunningIter", {
            iter: prog.iteration,
            maxIter: prog.maxIter,
            force: prog.maxNebForce.toExponential(2),
            barrier: barrier.toFixed(2),
          });
          syncProgressChrome();
          renderNebChart();
          syncReactionDialogButtons();
        },
      },
    );
    nebState = {
      ...nebState,
      images: nebRes.images,
      energies: nebRes.energies,
      relativeKcal: nebRes.relativeKcal,
      climbingIndex: nebRes.climbingIndex,
      forwardBarrierKcal: nebRes.forwardBarrierKcal,
      reverseBarrierKcal: nebRes.reverseBarrierKcal,
      reactionEnergyKcal: nebRes.reactionEnergyKcal,
    };
    renderNebChart();
    nebStatusEl.textContent = task.cancelled
      ? tr("nebStoppedStatus", {iter: nebRes.iterations})
      : tr("nebDoneStatus", {
        iter: nebRes.iterations,
        fwd: nebRes.forwardBarrierKcal.toFixed(2),
        rev: nebRes.reverseBarrierKcal.toFixed(2),
        rxn: nebRes.reactionEnergyKcal.toFixed(2),
      });
  } catch (error) {
    if (task.cancelled) {
      nebStatusEl.textContent = tr("nebStoppedStatus", {iter: nebProgressBar.value || 0});
    } else {
      nebStatusEl.dataset.error = "true";
      nebStatusEl.textContent = error.message;
    }
  } finally {
    batchTask = null;
    nebProgressBar.hidden = true;
    buttons();
  }
}

async function runIrcWorkflow() {
  if (!ready || active || importing || batchTask) return;
  const imag = findImaginaryModeInResult(result);
  if (!imag || !result?.coordinates || !result?.numbers) {
    refreshIrcSourceInfo();
    return;
  }
  stopIrcPlayback();
  const chosenMethodId = ircMethodSelect?.value || method.value;
  if (chosenMethodId === "harp") {
    const domain = assessMlipDomain("harp", {
      numbers: result.numbers,
      charge: Number(charge.value) || 0,
      multiplicity: Number(multiplicity.value) || 1,
    });
    if (domain.outOfDomainElements.length > 0) {
      ircStatusEl.dataset.error = "true";
      ircStatusEl.textContent = tr("rxnHarpDomainError");
      return;
    }
  }
  const maxSteps = Math.max(5, Math.min(60, Math.round(Number(ircStepsInput.value) || 25)));
  const stepSize = Math.max(0.02, Math.min(0.25, Number(ircStepSizeInput.value) || 0.10));
  const tsNumbers = result.numbers.slice();
  const tsCoords = result.coordinates.slice();
  const task = {kind: "irc", cancelled: false, abortController: null};
  const chosenLabel = catalog.get(chosenMethodId)?.label || chosenMethodId;
  batchTask = task;
  ircProgressBar.hidden = false;
  ircProgressBar.max = maxSteps * 2;
  ircProgressBar.removeAttribute("value");
  ircStatusEl.dataset.error = "false";
  ircStatusEl.textContent = tr("ircInitializingStatus", {method: chosenLabel});
  ircState = {numbers: tsNumbers, points: [], tsIndex: -1, activeIndex: -1, forwardDeltaKcal: 0, backwardDeltaKcal: 0, playTimer: null};
  buttons();

  let tracedCount = 0;
  try {
    const ircRes = await runIrc(
      {numbers: tsNumbers, coordinates: tsCoords},
      imag.displacements,
      async coordsAng => {
        const job = buildStepJobPayload(
          {numbers: tsNumbers, coordinates: coordsAng},
          {methodGroupId: chosenMethodId, optimizeStep: false},
        );
        job.withForces = true;
        return executeBatchStep(job, task);
      },
      {
        maxStepsPerBranch: maxSteps,
        stepSize,
        isCancelled: () => task.cancelled,
        onProgress: prog => {
          tracedCount += 1;
          ircProgressBar.max = maxSteps * 2;
          ircProgressBar.value = Math.min(maxSteps * 2, tracedCount);
          ircStatusEl.textContent = tr("ircRunningBranch", {
            branch: tr(prog.branch === "forward" ? "ircBranchForward" : "ircBranchBackward"),
            step: prog.step,
            maxSteps: prog.maxSteps,
            delta: prog.point.deltaKcal.toFixed(2),
          });
          syncProgressChrome();
        },
      },
    );
    ircState = {
      ...ircState,
      points: ircRes.points,
      tsIndex: ircRes.tsIndex,
      activeIndex: ircRes.tsIndex,
      forwardDeltaKcal: ircRes.forwardDeltaKcal,
      backwardDeltaKcal: ircRes.backwardDeltaKcal,
    };
    renderIrcChart();
    ircStatusEl.textContent = task.cancelled
      ? tr("ircStoppedStatus", {count: ircRes.points.length})
      : tr("ircDoneStatus", {
        bwdSteps: ircRes.backwardSteps,
        bwdDelta: ircRes.backwardDeltaKcal.toFixed(2),
        fwdSteps: ircRes.forwardSteps,
        fwdDelta: ircRes.forwardDeltaKcal.toFixed(2),
      });
  } catch (error) {
    if (task.cancelled) {
      ircStatusEl.textContent = tr("ircStoppedStatus", {count: ircState.points.length});
    } else {
      ircStatusEl.dataset.error = "true";
      ircStatusEl.textContent = error.message;
    }
  } finally {
    batchTask = null;
    ircProgressBar.hidden = true;
    buttons();
  }
}

openReactionDialogButton?.addEventListener("click", () => openReactionDialog("neb"));
// Minimizing / closing the Reaction Path dialog keeps any active MLIP download or
// NEB/IRC run alive in the background; users stop explicitly via the Stop button
// or the 3D viewport activity pill.
reactionDialogClose?.addEventListener("click", () => {
  stopIrcPlayback();
  reactionDialog.close();
});
reactionDialog?.addEventListener("cancel", () => {
  stopIrcPlayback();
});
nebRunButton?.addEventListener("click", runNebWorkflow);
nebStopButton?.addEventListener("click", stopBatchTask);
nebRefineTsButton?.addEventListener("click", () => {
  if (!nebState.images.length || nebState.climbingIndex < 0) return;
  const peakCoords = nebState.images[nebState.climbingIndex];
  rememberGeometry(true);
  view.holdFit();
  xyz.value = formatXYZ(nebState.numbers, peakCoords, "CI-NEB Peak TS Guess · Å");
  charge.value = String(nebState.charge);
  multiplicity.value = String(nebState.multiplicity);
  updateGeometry(true, null);
  commitGeometrySnapshot();
  repairSpin();
  if (nebState.methodGroupId && method.querySelector(`option[value="${CSS.escape(nebState.methodGroupId)}"]`)) {
    method.value = nebState.methodGroupId;
    preferredMethod = nebState.methodGroupId;
    setCustomAccuracyPreset();
    syncMethod();
  }
  persistSession();
  reactionDialog.close();
  messageKey("nebPeakSentTs");
  submit(true, {task: "ts"});
});
nebExportXyzButton?.addEventListener("click", () => {
  if (!nebState.images.length) return;
  const frames = nebState.images.map((coordinates, idx) => ({
    coordinates,
    energy: nebState.energies[idx],
    deltaKcal: nebState.relativeKcal[idx],
  }));
  download(exportReactionPathXyz(frames, nebState.numbers, "CI-NEB Image"), "generativeqc-ci-neb.xyz", "text/plain");
});
ircRunButton?.addEventListener("click", runIrcWorkflow);
ircStopButton?.addEventListener("click", stopBatchTask);
ircPlayButton?.addEventListener("click", () => {
  if (ircState.playTimer) {
    stopIrcPlayback();
    return;
  }
  if (ircState.points.length < 2) return;
  let frame = 0;
  ircPlayButton.textContent = tr("ircPauseButton");
  ircState.playTimer = setInterval(() => {
    const pt = ircState.points[frame];
    if (pt?.coordinates) {
      ircState.activeIndex = frame;
      view.set({numbers: ircState.numbers, coordinates: pt.coordinates}, undefined, undefined, [], null, {});
      renderIrcChart();
    }
    frame = (frame + 1) % ircState.points.length;
  }, 180);
});
ircExportXyzButton?.addEventListener("click", () => {
  if (!ircState.points.length) return;
  download(exportReactionPathXyz(ircState.points, ircState.numbers, "IRC Step"), "generativeqc-irc.xyz", "text/plain");
});

solventSelect?.addEventListener("change", () => {
  syncSolventControls();
  markInputsStale({clearResult: false});
  persistSession();
});
solventEpsilon?.addEventListener("change", () => {
  markInputsStale({clearResult: false});
  persistSession();
});
populateSolventOptions();

/* ---- Wave 6D: Smart QC Diagnostics, Wavefunction Stability, Reaction Diagram & SI Export ---- */

function renderDiagnosticList(container, issues) {
  if (!container) return;
  if (!issues?.length) {
    container.hidden = true;
    container.dataset.diagSig = "";
    container.replaceChildren();
    return;
  }
  const sig = JSON.stringify({lang: currentLang, issues});
  if (container.dataset.diagSig === sig && !container.hidden) return;
  container.dataset.diagSig = sig;
  const nodes = issues.map(issue => {
    const card = document.createElement("div");
    card.className = "diag-card";
    card.dataset.severity = issue.severity;
    card.dataset.diagId = issue.id;
    const msg = document.createElement("span");
    msg.className = "diag-msg";
    msg.textContent = tr(issue.code, issue.vars);
    card.append(msg);
    if (issue.fixAction) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "quiet diag-fix-btn";
      btn.dataset.fixType = issue.fixAction.type;
      if (issue.fixAction.type === "set-multiplicity") {
        btn.textContent = tr("diagFixMultiplicity", {value: issue.fixAction.value});
      } else if (issue.fixAction.type === "switch-basis") {
        btn.textContent = tr("diagFixDiffuseBasis", {basis: issue.fixAction.value});
      } else if (issue.fixAction.type === "nudge-imaginary") {
        btn.textContent = tr("diagFixImaginaryNudge");
      } else if (issue.fixAction.type === "retry-conservative-scf") {
        btn.textContent = tr("diagFixScfRetry");
      } else if (issue.fixAction.type === "check-stability") {
        btn.textContent = tr("diagRunStabilityAction");
      }
      btn.addEventListener("click", () => applyDiagnosticFix(issue.fixAction));
      card.append(btn);
    }
    return card;
  });
  container.replaceChildren(...nodes);
  container.hidden = false;
}

function renderPreFlightDiagnostics() {
  if (!qcDiagnosticsPanel || !model?.numbers?.length) {
    if (qcDiagnosticsPanel) { qcDiagnosticsPanel.hidden = true; qcDiagnosticsPanel.replaceChildren(); }
    return;
  }
  const availBases = [...basis.options].map(opt => opt.value).filter(Boolean);
  const issues = diagnoseInput({
    numbers: model.numbers,
    coordinates: model.coordinates,
    charge: Number(charge.value),
    multiplicity: Number(multiplicity.value),
    basis: basis.value || defaultBasis || "",
    isBuiltinBasis: isBuiltinBasisMethod(method.value || preferredMethod),
    availableBases: availBases,
  });
  renderDiagnosticList(qcDiagnosticsPanel, issues);
}

function renderPostDiagnostics() {
  if (!postDiagnosticsPanel) return;
  const issues = diagnosePostCalculation({
    result,
    errorMessage: lastJobError?.message ?? null,
    job: lastJobError?.job ?? lastSubmittedJob,
    isTsTask: false,
  });
  renderDiagnosticList(postDiagnosticsPanel, issues);
}

function applyDiagnosticFix(action) {
  if (!action) return;
  if (action.type === "set-multiplicity") {
    multiplicity.value = String(action.value);
    syncMethod();
    persistSession();
    messageKey("diagAppliedMultiplicity", {value: action.value});
    return;
  }
  if (action.type === "switch-basis") {
    const match = [...basis.options].find(opt => opt.value.toLowerCase() === String(action.value).toLowerCase());
    if (match) {
      basis.value = match.value;
      defaultBasis = match.value;
      setCustomAccuracyPreset();
      syncMethod();
      persistSession();
      messageKey("diagAppliedBasis", {basis: match.value});
    }
    return;
  }
  if (action.type === "nudge-imaginary") {
    if (!result?.coordinates?.length || !result?.vibrations?.modes?.[action.modeIndex]?.displacements) return;
    if (active || importing) return;
    const mode = result.vibrations.modes[action.modeIndex];
    const nudged = nudgeAlongImaginaryMode(result.coordinates, mode.displacements, action.stepAngstrom ?? 0.15);
    rememberGeometry();
    xyz.value = formatXYZ(result.numbers, nudged, "Nudged along imaginary mode · Å");
    commitGeometrySnapshot();
    updateGeometry();
    persistSession();
    messageKey("diagAppliedImaginaryNudge");
    if (ready) submit(true);
    return;
  }
  if (action.type === "retry-conservative-scf") {
    if (active || importing || !ready) return;
    const opts = action.solverOptions ?? {};
    if (opts.maxScfIterations) maxScfIter.value = String(opts.maxScfIterations);
    if (opts.energyTolerance) energyTol.value = String(opts.energyTolerance);
    if (opts.densityTolerance) densityTol.value = String(opts.densityTolerance);
    lastJobError = null;
    renderPostDiagnostics();
    messageKey("diagAppliedScfRetry", {iters: opts.maxScfIterations ?? 250});
    submit(Boolean(lastSubmittedJob?.optimize));
    return;
  }
  if (action.type === "check-stability") {
    requestWavefunctionStability();
  }
}

function formatStabilityStatusLabel(statusCode) {
  if (statusCode === "stable") return tr("stabilityStable");
  if (statusCode === "unstable") return tr("stabilityUnstable");
  return tr("stabilityInconclusive");
}

function renderStabilityBar() {
  if (!stabilityBar || !checkStabilityButton || !stabilityStatus) return;
  const canCheck = Boolean(result?.orbitals?.canSample && !result.remoteBackend && resultJobId !== undefined);
  stabilityBar.hidden = !canCheck && !stabilityResult;
  checkStabilityButton.disabled = !canCheck || !ready || Boolean(active || pendingStability);
  stabilityStatus.dataset.unstable = "false";
  stabilityStatus.dataset.error = "false";
  if (pendingStability) {
    stabilityStatus.textContent = tr("stabilityRunning");
    return;
  }
  if (!stabilityResult) {
    stabilityStatus.textContent = "";
    return;
  }
  if (stabilityResult.error) {
    stabilityStatus.dataset.error = "true";
    stabilityStatus.textContent = stabilityResult.error;
    return;
  }
  const ms = Number.isFinite(stabilityResult.elapsedMs) ? stabilityResult.elapsedMs.toFixed(1) : "0.0";
  if (stabilityResult.kind === "rhf" || stabilityResult.kind === "rks") {
    const intS = stabilityResult.internal;
    const extS = stabilityResult.external;
    const isUnstable = intS?.status === "unstable" || extS?.status === "unstable";
    stabilityStatus.dataset.unstable = String(isUnstable);
    stabilityStatus.textContent = tr(stabilityResult.kind === "rks" ? "stabilityRksSummary" : "stabilityRhfSummary", {
      intStatus: formatStabilityStatusLabel(intS?.status),
      intVal: Number(intS?.lowestEigenvalue ?? 0).toFixed(4),
      extStatus: formatStabilityStatusLabel(extS?.status),
      extVal: Number(extS?.lowestEigenvalue ?? 0).toFixed(4),
      ms,
    }) + (extS?.status === "unstable" ? tr("stabilityUnstableHint") : "");
  } else {
    const intS = stabilityResult.internal;
    stabilityStatus.dataset.unstable = String(intS?.status === "unstable");
    stabilityStatus.textContent = tr(stabilityResult.kind === "uks" ? "stabilityUksSummary" : "stabilityUhfSummary", {
      intStatus: formatStabilityStatusLabel(intS?.status),
      intVal: Number(intS?.lowestEigenvalue ?? 0).toFixed(4),
      ms,
    });
  }
}

function requestWavefunctionStability() {
  if (!ready || active || pendingStability || resultJobId === undefined || !result?.orbitals?.canSample || result.remoteBackend) {
    messageKey("stabilityUnavailable", undefined, true);
    return;
  }
  pendingStability = {id: ++nextId, jobId: resultJobId};
  stabilityResult = null;
  renderStabilityBar();
  worker.postMessage({type: "stability", id: pendingStability.id, jobId: resultJobId});
}

function setSiFeedback(spec) {
  siFeedbackSpec = spec;
  const fb = byId("si-feedback");
  if (!fb) return;
  fb.textContent = !spec ? "" : spec.key ? tr(spec.key, spec.vars) : spec.raw;
}

function renderShareBanner() {
  if (!shareBanner || !shareBannerText) return;
  if (!shareBannerSpec) {
    shareBanner.hidden = true;
    return;
  }
  const summaryText = Number.isFinite(shareBannerSpec.summary?.energyEh)
    ? tr("shareBannerSummaryEnergy", {energy: shareBannerSpec.summary.energyEh.toFixed(6)})
    : "";
  shareBannerText.textContent = tr("shareBannerRestored", {
    method: (shareBannerSpec.method || preferredMethod || "pbe").toUpperCase(),
    charge: shareBannerSpec.charge,
    mult: shareBannerSpec.multiplicity,
    summary: summaryText,
  });
  shareBanner.hidden = false;
}

async function copyCompressedShareUrl(feedbackTarget = null) {
  if (!model) return;
  const exportResult = resultStale ? null : result;
  const gap = homoLumoGapEv(exportResult?.orbitals);
  const modes = exportResult?.vibrations?.modes;
  const imagCount = Array.isArray(modes) ? modes.filter(m => m.frequencyCm1 < 0).length : null;
  const summary = exportResult && Number.isFinite(exportResult.energy) ? {
    energyEh: exportResult.energy,
    gapEv: gap ? gap.gapEv : null,
    dipoleDebye: exportResult.properties?.dipoleNormDebye ?? null,
    imagCount,
  } : null;
  const encoded = await encodeCompressedShareHash({
    xyz: formatXYZ(model.numbers, model.coordinates),
    charge: Number(charge.value),
    multiplicity: Number(multiplicity.value),
    method: method.value || preferredMethod,
    basis: basis.value || defaultBasis || "",
    grid: Number(grid.value),
    summary,
  });
  if (!encoded.ok) {
    const spec = {key: "shareTooLargeArchive", vars: {len: encoded.length, max: encoded.maxLength}};
    if (feedbackTarget) setSiFeedback(spec);
    messageKey(spec.key, spec.vars, true);
    return;
  }
  const shareUrl = `${location.origin}${location.pathname}${location.search}${encoded.hash}`;
  try {
    history.replaceState(null, "", encoded.hash);
    await navigator.clipboard.writeText(shareUrl);
    if (feedbackTarget) setSiFeedback({key: "sharedLinkCopied"});
    messageKey("sharedLinkCopied");
  } catch {
    history.replaceState(null, "", encoded.hash);
    if (feedbackTarget) setSiFeedback({key: "copyFailed"});
    messageKey("copyFailed", undefined, true);
  }
}

function collectSiEntriesForScope(scope) {
  if (scope === "current") {
    const activeResult = resultStale ? null : result;
    if (!activeResult && !model) return [];
    const snap = activeResult ? resultSnapshotWithActiveThermo(activeResult) : null;
    const comp = snap
      ? componentFromHistoryRecord({
        title: `${formatReferenceName(snap.method)} / ${snap.basis ?? "built-in"}`,
        xyz: formatXYZ(snap.numbers, snap.coordinates),
        resultSnapshot: snap,
      })
      : {
        name: "Current Molecule",
        method: method.value || preferredMethod,
        basis: basis.value || defaultBasis || "built-in",
        charge: Number(charge.value) || 0,
        multiplicity: Number(multiplicity.value) || 1,
        energyEh: NaN,
        xyz: formatXYZ(model.numbers, model.coordinates),
      };
    return comp ? [comp] : [];
  }
  // Collect unique state components from all pathways in the reaction diagram.
  const entries = [];
  const seen = new Set();
  for (const pw of diagramProfile.pathways ?? []) {
    for (const st of pw.states ?? []) {
      for (const comp of st.components ?? []) {
        const key = `${comp.name}:${comp.energyEh}`;
        if (seen.has(key)) continue;
        seen.add(key);
        entries.push(comp);
      }
    }
  }
  if (!entries.length && result) return collectSiEntriesForScope("current");
  return entries;
}

function selectDiagramTab(tabId) {
  activeDiagramTab = tabId === "si" ? "si" : "diagram";
  for (const btn of diagramTabButtons) {
    btn.setAttribute("aria-selected", String(btn.dataset.diagramTab === activeDiagramTab));
  }
  for (const panel of diagramTabPanels) {
    panel.hidden = panel.dataset.diagramPanel !== activeDiagramTab;
  }
  if (activeDiagramTab === "si") renderSiPreview();
}

function syncDiagramSelectors() {
  const targetSel = byId("diagram-target-pathway");
  const histSel = byId("diagram-history-picker");
  if (targetSel) {
    const prev = targetSel.value;
    targetSel.replaceChildren();
    (diagramProfile.pathways ?? []).forEach((pw, idx) => {
      targetSel.add(new Option(pw.name || tr("diagramPathwayDefault", {n: idx + 1}), String(idx)));
    });
    if (prev && Number(prev) < targetSel.options.length) targetSel.value = prev;
  }
  if (histSel) {
    const prev = histSel.value;
    histSel.replaceChildren();
    if (!savedHistory.length) {
      histSel.add(new Option(tr("diagramHistoryEmptyOption"), ""));
    } else {
      for (const rec of savedHistory) {
        const energyStr = Number.isFinite(rec.energy) ? ` (${rec.energy.toFixed(5)} Eₕ)` : "";
        histSel.add(new Option(`${rec.title}${energyStr}`, rec.id));
      }
      if (prev && [...histSel.options].some(o => o.value === prev)) histSel.value = prev;
    }
  }
}

let lastDiagramSvg = "";
let lastDiagramEvaluated = null;

function renderDiagramStudio() {
  const svgBox = byId("diagram-svg-box");
  const kinBox = byId("diagram-kinetics-box");
  const listBox = byId("diagram-states-list");
  if (!svgBox || !kinBox || !listBox) return;

  syncDiagramSelectors();
  const quantity = byId("diagram-quantity")?.value || "gibbs";
  const unit = byId("diagram-unit")?.value || "kcal";
  const tempK = Number(byId("diagram-temp")?.value) || 298.15;
  const palette = byId("diagram-palette")?.value || "nature";
  const fontScale = Number(byId("diagram-font-scale")?.value) || 1.0;
  const titleText = byId("diagram-title-input")?.value || diagramProfile.title || "Reaction Energy Profile";

  const evaluated = evaluateReactionProfile(diagramProfile, {
    quantity,
    unit,
    temperatureK: tempK,
    palette,
    title: titleText,
  });
  lastDiagramEvaluated = evaluated;
  if (!evaluated) {
    lastDiagramSvg = "";
    svgBox.innerHTML = `<p class="placeholder">${tr("siEmptyPreview")}</p>`;
    kinBox.hidden = true;
    listBox.replaceChildren();
    return;
  }

  lastDiagramSvg = renderReactionDiagramSvg(evaluated, {palette, fontScale});
  svgBox.innerHTML = lastDiagramSvg;

  // Eyring TST kinetics table.
  if (evaluated.barriers.length) {
    const table = document.createElement("table");
    table.createCaption().textContent = tr("diagramKineticsCaption", {temp: tempK.toFixed(2)});
    const head = table.createTHead().insertRow();
    for (const col of [
      tr("diagramKinColPath"),
      tr("diagramKinColStep"),
      tr("diagramKinColBarrier", {unit: evaluated.unit.symbol}),
      tr("diagramKinColRate"),
      tr("diagramKinColHalfLife"),
    ]) {
      const th = document.createElement("th");
      th.scope = "col";
      th.textContent = col;
      head.append(th);
    }
    const body = table.createTBody();
    for (const b of evaluated.barriers) {
      const row = body.insertRow();
      row.insertCell().textContent = b.pathwayName;
      row.insertCell().textContent = `${b.fromLabel} → ${b.tsLabel}`;
      row.insertCell().textContent = b.barrierValue.toFixed(evaluated.unit.decimals);
      row.insertCell().textContent = b.kinetics.rateConstantPerSec.toExponential(2);
      row.insertCell().textContent = b.kinetics.halfLifeText;
    }
    kinBox.replaceChildren(table);
    kinBox.hidden = false;
  } else {
    kinBox.hidden = true;
    kinBox.replaceChildren();
  }

  // Editable states list.
  const sTable = document.createElement("table");
  sTable.createCaption().textContent = tr("diagramStatesCaption");
  const sHead = sTable.createTHead().insertRow();
  for (const col of [tr("diagramKinColPath"), "State", `Δ (${evaluated.unit.symbol})`, "E (Ha)", ""]) {
    const th = document.createElement("th");
    th.scope = "col";
    th.textContent = col;
    sHead.append(th);
  }
  const sBody = sTable.createTBody();
  evaluated.pathways.forEach((pw, pwIdx) => {
    pw.states.forEach((st, stIdx) => {
      const row = sBody.insertRow();
      row.insertCell().textContent = pw.name;
      row.insertCell().textContent = st.isTS ? `${st.label} [TS]` : st.label;
      row.insertCell().textContent = `${st.relValue >= 0 ? "+" : ""}${st.relValue.toFixed(evaluated.unit.decimals)}`;
      row.insertCell().textContent = st.totalEh.toFixed(6);
      const actCell = row.insertCell();
      const rmBtn = document.createElement("button");
      rmBtn.type = "button";
      rmBtn.className = "quiet";
      rmBtn.textContent = tr("diagramRemoveState");
      rmBtn.addEventListener("click", () => {
        diagramProfile.pathways[pwIdx]?.states.splice(stIdx, 1);
        renderDiagramStudio();
      });
      actCell.append(rmBtn);
    });
  });
  listBox.replaceChildren(sTable);
  if (activeDiagramTab === "si") renderSiPreview();
}

function renderSiPreview() {
  const previewEl = byId("si-preview");
  if (!previewEl) return;
  const format = byId("si-format")?.value || "markdown";
  const scope = byId("si-scope")?.value || "diagram";
  const tempK = Number(byId("diagram-temp")?.value) || 298.15;
  const entries = collectSiEntriesForScope(scope);
  if (!entries.length) {
    previewEl.textContent = tr("siEmptyPreview");
    return;
  }
  previewEl.textContent = generateSupportingInfo(entries, {
    format,
    title: byId("diagram-title-input")?.value || "Supporting Information",
    temperatureK: tempK,
    kineticsRows: scope === "diagram" ? (lastDiagramEvaluated?.barriers ?? []) : [],
  });
}

checkStabilityButton?.addEventListener("click", requestWavefunctionStability);
shareBannerDismiss?.addEventListener("click", () => {
  shareBannerSpec = null;
  renderShareBanner();
});
openDiagramSiButton?.addEventListener("click", () => {
  if (!diagramDialog) return;
  if (!diagramDialog.open) diagramDialog.showModal();
  const titleEl = byId("diagram-title-input");
  if (titleEl && !titleEl.value.trim()) titleEl.value = diagramProfile.title || "Reaction Energy Profile";
  renderDiagramStudio();
  if (activeDiagramTab === "si") renderSiPreview();
});
diagramDialogClose?.addEventListener("click", () => diagramDialog?.close());
for (const btn of diagramTabButtons) {
  btn.addEventListener("click", () => selectDiagramTab(btn.dataset.diagramTab));
}
byId("diagram-demo-sn2")?.addEventListener("click", () => {
  diagramProfile = structuredClone(DEMO_REACTION_PROFILES.sn2);
  const titleEl = byId("diagram-title-input");
  if (titleEl) titleEl.value = diagramProfile.title;
  renderDiagramStudio();
});
byId("diagram-demo-cat")?.addEventListener("click", () => {
  diagramProfile = structuredClone(DEMO_REACTION_PROFILES.catalytic);
  const titleEl = byId("diagram-title-input");
  if (titleEl) titleEl.value = diagramProfile.title;
  renderDiagramStudio();
});
byId("diagram-add-pathway")?.addEventListener("click", () => {
  const idx = diagramProfile.pathways.length + 1;
  diagramProfile.pathways.push({
    id: `path_${Date.now()}`,
    name: tr("diagramPathwayDefault", {n: idx}),
    states: [],
  });
  renderDiagramStudio();
});
byId("diagram-clear")?.addEventListener("click", () => {
  diagramProfile = {
    title: byId("diagram-title-input")?.value || "Reaction Energy Profile",
    temperatureK: Number(byId("diagram-temp")?.value) || 298.15,
    quantity: byId("diagram-quantity")?.value || "gibbs",
    unit: byId("diagram-unit")?.value || "kcal",
    pathways: [{id: "path_1", name: tr("diagramPathwayDefault", {n: 1}), states: []}],
  };
  renderDiagramStudio();
});
byId("diagram-add-current")?.addEventListener("click", () => {
  if (!result || !Number.isFinite(result.energy)) {
    messageKey("diagramNeedResult", undefined, true);
    return;
  }
  const snap = resultSnapshotWithActiveThermo(result);
  const comp = componentFromHistoryRecord({
    title: `${formatReferenceName(snap.method)}`,
    xyz: formatXYZ(snap.numbers, snap.coordinates),
    resultSnapshot: snap,
  });
  if (!comp) return;
  const pwIdx = Number(byId("diagram-target-pathway")?.value) || 0;
  if (!diagramProfile.pathways[pwIdx]) {
    diagramProfile.pathways.push({id: "path_1", name: tr("diagramPathwayDefault", {n: 1}), states: []});
  }
  const label = byId("diagram-state-label")?.value.trim() || comp.name;
  const isTS = Boolean(byId("diagram-state-ts")?.checked || comp.imagCount === 1);
  diagramProfile.pathways[pwIdx].states.push({id: `st_${Date.now()}`, label, isTS, components: [comp]});
  renderDiagramStudio();
});
byId("diagram-add-history-state")?.addEventListener("click", () => {
  const recId = byId("diagram-history-picker")?.value;
  const rec = savedHistory.find(r => r.id === recId);
  const comp = rec ? componentFromHistoryRecord(rec) : null;
  if (!comp) return;
  const pwIdx = Number(byId("diagram-target-pathway")?.value) || 0;
  if (!diagramProfile.pathways[pwIdx]) {
    diagramProfile.pathways.push({id: "path_1", name: tr("diagramPathwayDefault", {n: 1}), states: []});
  }
  const label = byId("diagram-state-label")?.value.trim() || comp.name;
  const isTS = Boolean(byId("diagram-state-ts")?.checked || comp.imagCount === 1);
  diagramProfile.pathways[pwIdx].states.push({id: `st_${Date.now()}`, label, isTS, components: [comp]});
  renderDiagramStudio();
});
for (const id of ["diagram-quantity", "diagram-unit", "diagram-palette"]) {
  byId(id)?.addEventListener("change", renderDiagramStudio);
}
for (const id of ["diagram-temp", "diagram-font-scale", "diagram-title-input"]) {
  byId(id)?.addEventListener("input", renderDiagramStudio);
}
byId("diagram-export-svg")?.addEventListener("click", () => {
  if (!lastDiagramSvg) return;
  const resolved = lastDiagramSvg.replace(/var\([^,)]+,\s*([^)]+)\)/g, "$1");
  download(resolved, "generativeqc-reaction-diagram.svg", "image/svg+xml;charset=utf-8");
});
byId("diagram-export-png")?.addEventListener("click", async () => {
  if (!lastDiagramSvg) return;
  try {
    const blob = await svgToHiDpiPngBlob(lastDiagramSvg, {scale: 2, background: "#ffffff"});
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "generativeqc-reaction-diagram-2x.png";
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  } catch (err) {
    message(err.message, true);
  }
});
byId("si-format")?.addEventListener("change", renderSiPreview);
byId("si-scope")?.addEventListener("change", renderSiPreview);
byId("si-copy")?.addEventListener("click", async () => {
  const text = byId("si-preview")?.textContent || "";
  if (!text) return;
  try {
    await navigator.clipboard.writeText(text);
    setSiFeedback({key: "siCopied"});
  } catch {
    messageKey("copyFailed", undefined, true);
  }
});
byId("si-download")?.addEventListener("click", () => {
  const text = byId("si-preview")?.textContent || "";
  if (!text) return;
  const format = byId("si-format")?.value || "markdown";
  const ext = format === "latex" ? "tex" : format === "text" ? "txt" : "md";
  const name = `generativeqc-SI.${ext}`;
  download(text, name, "text/plain;charset=utf-8");
  setSiFeedback({key: "siDownloaded", vars: {name}});
});
byId("export-gqc-json")?.addEventListener("click", () => {
  if (!model) return;
  const json = exportGqcArchive({
    title: byId("diagram-title-input")?.value || "GenerativeQC Project",
    xyz: formatXYZ(model.numbers, model.coordinates),
    charge: Number(charge.value) || 0,
    multiplicity: Number(multiplicity.value) || 1,
    method: method.value || preferredMethod || "pbe",
    basis: basis.value || defaultBasis || "",
    auxiliaryBasis: auxiliaryBasis.value || null,
    scfDensityFitting: Boolean(useScfDf.checked),
    grid: Number(grid.value) || 3,
    result: resultStale ? null : resultSnapshotWithActiveThermo(result),
    reactionProfile: diagramProfile,
  });
  download(json, "generativeqc-project.gqc.json", "application/json;charset=utf-8");
  setSiFeedback({key: "exportedGqcJson", vars: {name: "generativeqc-project.gqc.json"}});
});
byId("copy-share-url-modal")?.addEventListener("click", () => copyCompressedShareUrl(byId("si-feedback")));

const savedLang = readStorage(langKey);
if (savedLang) applyLanguage(savedLang);
const savedRemoteUrl = readStorage(remoteUrlKey);
if (savedRemoteUrl) remoteUrl.value = savedRemoteUrl;
const compressedSharedState = location.hash.startsWith("#share=")
  ? await decodeCompressedShareHash(location.hash)
  : null;
const sharedState = compressedSharedState ?? decodeShareHash(location.hash);
const savedSession = readStorage(sessionKey);
let restored = false;
if (sharedState) {
  xyz.value = sharedState.xyz;
  charge.value = String(sharedState.charge);
  multiplicity.value = String(sharedState.multiplicity);
  if (sharedState.method) preferredMethod = sharedState.method;
  if (sharedState.basis) defaultBasis = sharedState.basis;
  if (sharedState.grid !== undefined) grid.value = String(sharedState.grid);
  if (compressedSharedState) {
    shareBannerSpec = compressedSharedState;
  }
  restored = true;
} else if (savedSession) {
  try {
    const data = JSON.parse(savedSession);
    if (typeof data?.xyz === "string" && data.xyz.trim()) {
      xyz.value = data.xyz;
      if (data.charge !== undefined) charge.value = String(data.charge);
      if (data.multiplicity !== undefined) multiplicity.value = String(data.multiplicity);
      if (typeof data.method === "string" && data.method) preferredMethod = data.method;
      if (typeof data.basis === "string" && data.basis) defaultBasis = data.basis;
      if (data.grid !== undefined) grid.value = String(data.grid);
      if (typeof data.accuracyPreset === "string" && ACCURACY_PRESET_ORDER.includes(data.accuracyPreset)) {
        activeAccuracyPreset = data.accuracyPreset;
      }
      if (typeof data.xtbPreOpt === "boolean") useXtbPreOpt.checked = data.xtbPreOpt;
      if (typeof data.solvent === "string" && solventSelect?.querySelector(`option[value="${CSS.escape(data.solvent)}"]`)) {
        solventSelect.value = data.solvent;
      }
      if (typeof data.solventEpsilon === "string" && data.solventEpsilon && solventEpsilon) {
        solventEpsilon.value = data.solventEpsilon;
      }
      syncSolventControls();
      if (typeof data.mlipPreOpt === "boolean" && useMlipPreOpt) useMlipPreOpt.checked = data.mlipPreOpt;
      if (data.thermoSigmaMode === "manual" || data.thermoSigmaMode === "auto") {
        thermoConfig.sigmaMode = data.thermoSigmaMode;
      }
      if (Number.isInteger(Number(data.thermoSigmaManual)) && Number(data.thermoSigmaManual) >= 1) {
        thermoConfig.sigmaManual = Math.min(60, Number(data.thermoSigmaManual));
      }
      restored = true;
    }
  } catch { /* Ignore corrupted local storage. */ }
}
if (!restored) xyz.value = presets.water;
const savedUiMode = readStorage(uiModeKey);
applyUiMode(savedUiMode === "pro" ? "pro" : "simple");
applyTheme(document.documentElement.dataset.theme || "light");
syncAccuracyPresetPills();
syncMethodDrawer();
selectInputTab(activeInputTab);
selectResultTab(activeResultTab);
commitGeometrySnapshot();
syncRenderModeButton();
updateGeometry(); editorMode();
webgpuAccelToggle?.addEventListener("change", () => {
  webgpuAccelEnabled = Boolean(webgpuAccelToggle.checked);
  writeStorage(webgpuAccelKey, webgpuAccelEnabled ? "1" : "0");
  worker?.postMessage({type: "webgpu-config", enabled: webgpuAccelEnabled});
  updateEngineBadge();
});
initWebGpuXcHost();
if (!handleBackendHash(location.hash)) {
  initialize();
}
initHistory();
void refreshCachedMlipState();
registerServiceWorker();
if (shareBannerSpec) renderShareBanner();
if (sharedState) messageKey("restoredSharedLink");

// ---- Structured Workbench Controller & AI Copilot / WebMCP Bridge ----
function summarizeActiveResult(res) {
  if (!res) return null;
  const gap = homoLumoGapEv(res.orbitals);
  const maxForce = Array.isArray(res.forces) && res.forces.length
    ? Math.max(...res.forces.map(Math.abs))
    : null;
  const dipole = res.properties?.dipoleDebye ?? res.properties?.dipole_debye ?? res.properties?.dipoleNormDebye ?? null;
  const imag = findImaginaryModeInResult(res);
  const solv = res.solvation ?? res.diagnostics?.solvation ?? null;
  return {
    method: res.method,
    basis: res.basis || null,
    task: res.task || (res.optimized ? "optimize" : "singlepoint"),
    charge: res.charge,
    multiplicity: res.multiplicity,
    optimized: Boolean(res.optimized),
    energyEh: res.energy,
    homoLumoGapEv: gap ? Number(gap.gapEv.toFixed(4)) : null,
    dipoleDebye: Number.isFinite(dipole) ? Number(dipole.toFixed(4)) : null,
    maxForceHaBohr: Number.isFinite(maxForce) ? Number(maxForce.toFixed(6)) : null,
    elapsedSeconds: Number((res.wasmSeconds ?? 0).toFixed(3)),
    hasOrbitals: Boolean(res.orbitals?.canSample),
    hasProperties: Boolean(res.properties),
    solvation: solv
      ? {
        id: solv.solvent ?? solv.id ?? null,
        model: solv.model ?? null,
        dielectric: solv.dielectric ?? null,
        solvationEnergyEh: Number.isFinite(solv.energyHartree) ? Number(solv.energyHartree.toFixed(8)) : null,
        solvationEnergyKcalMol: Number.isFinite(solv.energyKcalMol) ? Number(solv.energyKcalMol.toFixed(3)) : null,
        cavityAreaAng2: Number.isFinite(solv.areaAng2) ? Number(solv.areaAng2.toFixed(2)) : null,
        cavityVolumeAng3: Number.isFinite(solv.volumeAng3) ? Number(solv.volumeAng3.toFixed(2)) : null,
      }
      : null,
    ts: res.ts
      ? {
        verified: Boolean(res.ts.stationaryVerified ?? res.ts.verified),
        stationaryVerified: Boolean(res.ts.stationaryVerified ?? res.ts.verified),
        status: res.ts.status ?? null,
        imaginaryFreqCm1: imag
          ? Number(imag.frequencyCm1.toFixed(2))
          : (Number.isFinite(res.ts.imaginaryFreqCm1) ? Number(res.ts.imaginaryFreqCm1.toFixed(2)) : null),
        imaginaryModeIndex: imag ? imag.index : (Number.isInteger(res.ts.imaginaryModeIndex) ? res.ts.imaginaryModeIndex : -1),
        gradRms: Number.isFinite(res.ts.gradientRms ?? res.ts.gradRms)
          ? Number((res.ts.gradientRms ?? res.ts.gradRms).toFixed(6))
          : null,
        gradMax: Number.isFinite(res.ts.gradientMax) ? Number(res.ts.gradientMax.toFixed(6)) : null,
        curvature: Number.isFinite(res.ts.targetCurvature ?? res.ts.curvature)
          ? Number((res.ts.targetCurvature ?? res.ts.curvature).toFixed(6))
          : null,
        acceptedSteps: res.ts.acceptedSteps ?? null,
        attempts: res.ts.attempts ?? null,
        hessianCalls: res.ts.hessianCalls ?? null,
        hessianMethod: res.ts.hessianMethod ?? res.vibrations?.hessianMethod ?? null,
        ...(res.ts.hessianFallbackReason ? {hessianFallbackReason: res.ts.hessianFallbackReason} : {}),
      }
      : null,
    ...(res.diagnostics?.mlip
      ? {
          mlip: {
            modelId: res.diagnostics.mlip.modelId ?? null,
            backend: res.diagnostics.mlip.backend ?? null,
            hvpBackend: res.diagnostics.mlip.hvpBackend ?? null,
            fallbackReason: res.diagnostics.mlip.fallbackReason ?? null,
          },
        }
      : {}),
    vibrations: res.vibrations
      ? {
        modeCount: res.vibrations.modeCount,
        imaginaryCount: res.vibrations.imaginaryCount,
        hessianMethod: res.vibrations.hessianMethod ?? null,
        frequenciesCm1: (res.vibrations.modes || []).map(m => Number(m.frequencyCm1.toFixed(2))),
        zpeEh: Number.isFinite(res.vibrations.zeroPointEnergy ?? res.vibrations.zpeHartree)
          ? Number((res.vibrations.zeroPointEnergy ?? res.vibrations.zpeHartree).toFixed(6))
          : null,
        hasRaman: (res.vibrations.modes || []).some(m => Number.isFinite(m.ramanActivityAng4Amu)),
      }
      : null,
  };
}

function importSmilesForAgent(text, {source = "agent_smiles"} = {}) {
  const cleanSmiles = String(text ?? "").trim();
  const promise = new Promise((resolve, reject) => {
    if (active || importing) {
      reject(new Error("Workbench is busy with another task."));
      return;
    }
    const current = smilesWorker ??= new Worker(new URL("./smiles-worker.mjs", import.meta.url), {type: "module"});
    importing = true;
    buttons();
    messageKey("smilesRunning");
    current.onmessage = ({data}) => {
      if (current !== smilesWorker) return;
      importing = false;
      if (data.error) {
        buttons();
        message(data.error, true);
        reject(new Error(data.error));
        return;
      }
      const {numbers, coordinates, charge: formalCharge, atomCharges: importedCharges, relaxed} = data.result;
      rememberGeometry();
      if (smiles) smiles.value = cleanSmiles;
      markMoleculeMeta({source, smiles: cleanSmiles});
      xyz.value = formatXYZ(numbers, coordinates, `OpenChemLib 3D (SMILES: ${cleanSmiles}) · Å`);
      charge.value = formalCharge;
      multiplicity.value = "1";
      updateGeometry(true, importedCharges);
      commitGeometrySnapshot();
      repairSpin();
      view.reset();
      persistSession();
      messageKey(relaxed ? "smilesDoneRelaxed" : "smilesDoneUnrelaxed");
      resolve({numbers, coordinates, charge: formalCharge, relaxed});
    };
    current.onerror = () => {
      if (current !== smilesWorker) return;
      current.terminate();
      smilesWorker = undefined;
      importing = false;
      buttons();
      messageKey("smilesWorkerFailed", undefined, true);
      reject(new Error("SMILES 3D worker failed."));
    };
    current.postMessage({action: "smiles", text: cleanSmiles});
  });
  pendingImportPromise = promise.catch(() => {});
  promise.finally(() => {
    if (pendingImportPromise) pendingImportPromise = null;
  });
  return promise;
}

const agentController = {
  async getState({includeXyz = false} = {}) {
    // Wait briefly if a SMILES/2D-sketch import worker is mid-flight so the Agent
    // reads the newly built molecule rather than the previous one.
    await waitForPendingImport(4000);
    let pointGroup = null;
    if (model?.numbers?.length) {
      try {
        const det = detectPointGroup(model.numbers, model.coordinates);
        pointGroup = det?.pointGroup ?? det?.symbol ?? null;
      } catch {
        pointGroup = null;
      }
    }
    const formula = model?.numbers?.length ? computeHillFormula(model.numbers) : null;
    const structure = model?.numbers?.length
      ? summarizeMoleculeStructure(model.numbers, model.coordinates, {
        atomCharges,
        title: activeMoleculeMeta.title,
        smiles: activeMoleculeMeta.smiles,
        source: activeMoleculeMeta.source,
        revision: activeMoleculeMeta.revision,
      })
      : null;
    const pendingDraft = getPendingDraftSummary();
    return {
      ready,
      busy: Boolean(active || importing),
      backend: {
        mode: backendMode,
        device: backendMode === "remote" ? remoteDevice : (wasmThreads > 1 ? `wasm-mt-${wasmThreads}` : "wasm-st"),
      },
      molecule: model
        ? {
          formula,
          atomCount: model.numbers.length,
          atoms: model.numbers.map((z, i) => `${elements[z] || `Z${z}`}${i + 1}`),
          charge: Number(charge.value),
          multiplicity: Number(multiplicity.value),
          pointGroup,
          ...(structure ? {structure} : {}),
          ...(includeXyz ? {xyz: xyz.value} : {}),
        }
        : null,
      ...(pendingDraft ? {pendingDraft} : {}),
      config: {
        accuracyPreset: activeAccuracyPreset,
        method: method.value || preferredMethod,
        basis: isBuiltinBasisMethod(method.value) ? null : basis.value,
        solvent: solventSelect?.value || "none",
        solventEpsilon: solventSelect?.value === CUSTOM_SOLVENT_ID ? (Number(solventEpsilon?.value) || null) : null,
        withForces: Boolean(checkbox.checked),
        withVibrations: Boolean(vibrationToggle.checked && !vibrationToggle.disabled),
        temperatureK: Number(temperature.value) || 298.15,
        scfDf: Boolean(useScfDf.checked && !useScfDf.disabled),
        grid: Number(grid.value),
      },
      lastResult: summarizeActiveResult(result),
      excitedStates: tddftData
        ? {
          model: tddftData.formalModel ?? null,
          triplet: Boolean(tddftData.triplet),
          stateCount: tddftData.states?.length ?? 0,
          states: (tddftData.states || []).slice(0, 8).map((s, idx) => ({
            state: idx + 1,
            energyEv: Number(s.energyEv?.toFixed?.(4) ?? s.energyEv),
            wavelengthNm: Number.isFinite(s.wavelengthNm) ? Number(s.wavelengthNm.toFixed(1)) : null,
            oscillatorStrength: Number.isFinite(s.oscillatorStrength) ? Number(s.oscillatorStrength.toFixed(4)) : null,
            rotatoryStrengthCgs: Number.isFinite(s.rotatoryStrengthCgs) ? Number(s.rotatoryStrengthCgs.toFixed(2)) : null,
            sr: Number.isFinite(s.holeElectron?.sr) ? Number(s.holeElectron.sr.toFixed(3)) : null,
            dAng: Number.isFinite(s.holeElectron?.dAng) ? Number(s.holeElectron.dAng.toFixed(3)) : null,
            tAng: Number.isFinite(s.holeElectron?.tAng) ? Number(s.holeElectron.tAng.toFixed(3)) : null,
          })),
        }
        : null,
      spectroscopy: {
        polarizability: polData
          ? {
            isotropicBohr3: Number(polData.isotropicBohr3?.toFixed?.(4) ?? polData.isotropicBohr3),
            isotropicAng3: Number(polData.isotropicAng3?.toFixed?.(4) ?? polData.isotropicAng3),
            anisotropyBohr3: Number(polData.anisotropyBohr3?.toFixed?.(4) ?? polData.anisotropyBohr3),
          }
          : null,
        nmr: nmrData
          ? {
            gaugeModel: nmrData.gaugeModel ?? null,
            atomCount: nmrData.atoms?.length ?? 0,
            atoms: (nmrData.atoms || []).slice(0, 20).map(a => ({
              atom: `${elements[a.atomicNumber] || `Z${a.atomicNumber}`}${a.atomIndex + 1}`,
              isotropicPpm: Number(a.isotropicShieldingPpm?.toFixed?.(2) ?? a.isotropicShieldingPpm),
              chemicalShiftPpm: Number.isFinite(a.chemicalShiftPpm) ? Number(a.chemicalShiftPpm.toFixed(2)) : null,
            })),
          }
          : null,
        ramanModesCount: (result?.vibrations?.modes || []).filter(m => Number.isFinite(m.ramanActivityAng4Amu)).length,
      },
      multiwfn: {
        bondOrders: isCurrentCache(cachedBondOrders)
          ? {
            pairCount: cachedBondOrders.data.pairs?.length ?? 0,
            topPairs: (cachedBondOrders.data.pairs || []).slice(0, 12).map(p => ({
              atoms: [p.atomA + 1, p.atomB + 1],
              mayer: Number(p.mayer?.toFixed?.(3) ?? p.mayer),
              wiberg: Number(p.wiberg?.toFixed?.(3) ?? p.wiberg),
            })),
          }
          : null,
        charges: isCurrentCache(cachedAdvCharges)
          ? {atomCount: cachedAdvCharges.data.atoms?.length ?? 0, schemes: ["hirshfeld", "adch", "chelpg", "resp"]}
          : null,
        qtaim: isCurrentCache(cachedQtaim)
          ? {
            bcpCount: (cachedQtaim.data.criticalPoints || []).filter(cp => cp.kind === "BCP").length,
            rcpCount: (cachedQtaim.data.criticalPoints || []).filter(cp => cp.kind === "RCP").length,
            bondPathCount: cachedQtaim.data.bondPaths?.length ?? 0,
          }
          : null,
        igmh: isCurrentCache(cachedIgmh) ? {stats: cachedIgmh.igmhData?.stats ?? null} : null,
        cdft: isCurrentCache(cachedCdft)
          ? {
            exact3State: Boolean(cachedCdft.data.exact3State),
            global: cachedCdft.data.global ?? null,
          }
          : null,
      },
      stabilityStatus: {
        available: Boolean(result?.orbitals?.canSample && !result.remoteBackend && resultJobId !== undefined),
        running: Boolean(pendingStability),
        result: stabilityResult ? {
          kind: stabilityResult.kind ?? null,
          internal: stabilityResult.internal ?? null,
          external: stabilityResult.external ?? null,
          error: stabilityResult.error ?? null,
          elapsedMs: stabilityResult.elapsedMs ?? null,
        } : null,
      },
      diagnostics: {
        preFlight: model?.numbers?.length
          ? diagnoseInput({
            numbers: model.numbers,
            coordinates: model.coordinates,
            charge: Number(charge.value),
            multiplicity: Number(multiplicity.value),
            basis: basis.value || defaultBasis || "",
            isBuiltinBasis: isBuiltinBasisMethod(method.value || preferredMethod),
            availableBases: [...basis.options].map(opt => opt.value).filter(Boolean),
          }).map(d => ({code: d.code, severity: d.severity, fixAction: d.fixAction ?? null}))
          : [],
        postRun: diagnosePostCalculation({
          result,
          errorMessage: lastJobError?.message ?? null,
          job: lastJobError?.job ?? lastSubmittedJob,
          isTsTask: result?.task === "ts",
        }).map(d => ({code: d.code, severity: d.severity, fixAction: d.fixAction ?? null})),
      },
      historyCount: savedHistory.length || runHistory.length,
      capabilities: {
        accuracyPresets: ACCURACY_PRESET_ORDER.slice(),
        realspacePlaneAndNci: true,
        scanAndConformers: true,
        symmetryTools: true,
        builderStudio2d3dComplex: true,
        reactionDiagramAndSi: true,
        seegerPopleStability: true,
        solvationCpcm: true,
        tsNebIrc: true,
        tddftExcitedStates: true,
        polarizabilityRamanNmr: true,
        multiwfnKit: true,
        offlineStructureTemplates: STRUCTURE_TEMPLATE_IDS.length,
        pubChem3dLookup: true,
        qcSkillsCount: listQcSkillsIndex({lang: currentLang}).count,
      },
    };
  },

  getLang() {
    return currentLang;
  },

  async listQcSkills({query = ""} = {}) {
    return listQcSkillsIndex({lang: currentLang, query});
  },

  async loadQcSkill(skillId) {
    return loadQcSkillContent(skillId, {lang: currentLang});
  },

  async editGeometryAndSymmetry({action, tab, tolerance_angstrom = 0.08} = {}) {
    if (action === "apply_pending_draft") {
      await waitForPendingImport(4000);
      if (active || importing) throw new Error("Cannot apply draft while a calculation or import is running.");
      let applied = null;
      if (sketch2dDirty && sketch2dCtrl?.graph?.atoms?.length > 0) {
        await applySketch2dToCanvas({cleanWithXtb: false});
        applied = "sketch2d";
      } else if (sketcherDialog?.open && sketcherEditor && !sketcherEditor.isDestroyed) {
        const oclMol = sketcherEditor.getMolecule?.();
        const smi = oclMol?.getAllAtoms?.() > 0 ? (oclMol.toSmiles?.() || "") : "";
        if (smi) {
          sketcherDialog.close();
          await importSmilesForAgent(smi, {source: "sketcher_ocl"});
          applied = "sketcher_ocl";
        }
      } else {
        const typedSmiles = String(smiles?.value ?? "").trim();
        if (typedSmiles && typedSmiles !== activeMoleculeMeta.smiles) {
          await importSmilesForAgent(typedSmiles, {source: "smiles_input"});
          applied = "smiles_input";
        }
      }
      const structure = model?.numbers?.length
        ? summarizeMoleculeStructure(model.numbers, model.coordinates, {
          atomCharges,
          title: activeMoleculeMeta.title,
          smiles: activeMoleculeMeta.smiles,
          source: activeMoleculeMeta.source,
          revision: activeMoleculeMeta.revision,
        })
        : null;
      return {
        ok: true,
        action,
        applied,
        formula: model ? computeHillFormula(model.numbers) : "",
        atomCount: model?.numbers?.length ?? 0,
        ...(structure ? {structure} : {}),
      };
    }
    if (action === "open_builder_studio") {
      if (active || importing) throw new Error("Cannot open Builder Studio while a calculation is running.");
      if (builderStudioDialog && !builderStudioDialog.open) builderStudioDialog.showModal();
      const targetTab = ["sketch2d", "geom3d", "complex"].includes(tab) ? tab : activeBuilderTab;
      setBuilderStudioTab(targetTab);
      return {ok: true, action, tab: targetTab, opened: true};
    }
    if (action === "open_diagram_si") {
      if (diagramDialog && !diagramDialog.open) diagramDialog.showModal();
      const targetTab = tab === "si" ? "si" : "diagram";
      selectDiagramTab(targetTab);
      renderDiagramStudio();
      if (targetTab === "si") renderSiPreview();
      return {ok: true, action, tab: targetTab, opened: true};
    }
    if (action === "check_stability") {
      if (!ready || active || resultJobId === undefined || !result?.orbitals?.canSample || result.remoteBackend) {
        throw new Error("Local Seeger-Pople stability check requires a completed local WASM SCF/DFT result with orbitals.");
      }
      if (stabilityResult && !stabilityResult.error && !pendingStability) {
        return {ok: true, action, cached: true, ...stabilityResult};
      }
      const waitPromise = new Promise((resolve, reject) => {
        pendingStabilityWaiters.push({resolve, reject});
      });
      if (!pendingStability) requestWavefunctionStability();
      const stab = await waitPromise;
      return {ok: true, action, ...stab};
    }
    if (!model?.numbers?.length) throw new Error("No valid molecule is currently loaded.");
    const tol = Number.isFinite(tolerance_angstrom) ? Math.max(0.001, Math.min(0.5, tolerance_angstrom)) : 0.08;
    if (action === "detect_symmetry") {
      const det = detectPointGroup(model.numbers, model.coordinates, tol);
      return {ok: true, action, pointGroup: det?.pointGroup || det?.symbol || "C1", toleranceAngstrom: tol};
    }
    if (active || importing || batchTask) {
      throw new Error("Cannot modify geometry while a calculation or batch task is running.");
    }
    if (action === "symmetrize") {
      const sym = symmetrizeGeometry(model.numbers, model.coordinates, Math.max(tol, 0.05));
      if (sym.pointGroup !== "C1") {
        const savedCharges = atomCharges ? atomCharges.slice() : null;
        rememberGeometry(true);
        view.holdFit();
        xyz.value = formatXYZ(sym.numbers, sym.coordinates, `Symmetrized (${sym.pointGroup}) · Å`);
        updateGeometry(true, savedCharges);
        commitGeometrySnapshot();
        repairSpin();
        persistSession();
      }
      return {
        ok: true,
        action,
        pointGroup: sym.pointGroup,
        rmsShiftAngstrom: Number((sym.rmsShift ?? 0).toFixed(5)),
      };
    }
    if (action === "add_hydrogens") {
      const next = addHydrogens(model);
      if (next.added) {
        rememberGeometry(true);
        view.holdFit();
        xyz.value = formatXYZ(next.numbers, next.coordinates, "Hydrogens Added · Å");
        updateGeometry(true, null);
        commitGeometrySnapshot();
        repairSpin();
        persistSession();
      }
      return {ok: true, action, added: next.added, atomCount: model.numbers.length};
    }
    if (action === "remove_hydrogens") {
      const next = removeHydrogens(model);
      if (next.removed) {
        rememberGeometry(true);
        view.holdFit();
        xyz.value = formatXYZ(next.numbers, next.coordinates, "Hydrogens Removed · Å");
        updateGeometry(true, null);
        commitGeometrySnapshot();
        repairSpin();
        persistSession();
      }
      return {ok: true, action, removed: next.removed, atomCount: model.numbers.length};
    }
    if (action === "clean_geometry") {
      await cleanGeometry();
      return {ok: true, action, atomCount: model.numbers.length};
    }
    if (action === "open_scan_dialog" || action === "open_conformers") {
      openScanDialog();
      selectScanTab(action === "open_conformers" ? "conformers" : "scan");
      return {ok: true, action, opened: true};
    }
    if (action === "open_reaction_dialog") {
      const targetTab = tab === "irc" ? "irc" : "neb";
      openReactionDialog(targetTab);
      return {ok: true, action, tab: targetTab, opened: true};
    }
    throw new Error(`Unsupported geometry/symmetry action: ${action}`);
  },

  async getMoleculeGeometry() {
    if (!model?.numbers?.length) throw new Error("No valid molecule is currently loaded.");
    return {numbers: model.numbers, coordinates: model.coordinates};
  },

  async setMolecule({preset, smiles: smilesText, xyz: xyzText, charge: chg, multiplicity: mult} = {}) {
    await waitForPendingImport(4000);
    if (active || importing) throw new Error("Cannot change molecule while a calculation is running.");
    if (preset) {
      const key = String(preset).trim().toLowerCase();
      if (!presets[key]) {
        throw new Error(`Unknown preset '${preset}'. Available presets: ${Object.keys(presets).join(", ")}.`);
      }
      rememberGeometry();
      markMoleculeMeta({source: `preset_${key}`, smiles: ""});
      xyz.value = presets[key];
      charge.value = "0";
      multiplicity.value = key === "oh" ? "2" : "1";
      updateGeometry(true);
      commitGeometrySnapshot();
      repairSpin();
      view.reset();
      persistSession();
    } else if (smilesText) {
      await importSmilesForAgent(String(smilesText));
    } else if (xyzText) {
      const parsed = parseXYZ(String(xyzText));
      if (!parsed?.numbers?.length) throw new Error("Failed to parse provided XYZ block.");
      rememberGeometry();
      markMoleculeMeta({source: "agent_xyz", smiles: ""});
      xyz.value = String(xyzText).trim() + "\n";
      updateGeometry(true);
      commitGeometrySnapshot();
      repairSpin();
      view.reset();
      persistSession();
    } else {
      throw new Error("Provide one of preset, smiles, or xyz.");
    }
    if (Number.isInteger(chg)) charge.value = String(chg);
    if (Number.isInteger(mult) && mult >= 1) multiplicity.value = String(mult);
    repairSpin();
    persistSession();
    let pointGroup = null;
    if (model?.numbers?.length) {
      try {
        const det = detectPointGroup(model.numbers, model.coordinates);
        pointGroup = det?.pointGroup ?? det?.symbol ?? null;
      } catch { pointGroup = null; }
    }
    const structure = model?.numbers?.length
      ? summarizeMoleculeStructure(model.numbers, model.coordinates, {
        atomCharges,
        title: activeMoleculeMeta.title,
        smiles: activeMoleculeMeta.smiles,
        source: activeMoleculeMeta.source,
        revision: activeMoleculeMeta.revision,
      })
      : null;
    return {
      ok: true,
      formula: model ? computeHillFormula(model.numbers) : "",
      atomCount: model?.numbers?.length ?? 0,
      charge: Number(charge.value),
      multiplicity: Number(multiplicity.value),
      pointGroup,
      ...(structure ? {structure} : {}),
    };
  },

  async buildMolecule(args = {}, signal) {
    if (active || importing) throw new Error("Cannot build a molecule while a calculation is running.");
    const applyLoaded3d = (built, sourceLabel) => {
      rememberGeometry();
      const titleText = built.title || computeHillFormula(built.numbers);
      markMoleculeMeta({source: sourceLabel, smiles: built.smiles || "", title: titleText});
      xyz.value = formatXYZ(built.numbers, built.coordinates, `${built.title || "Generated 3D"} · Å`);
      charge.value = String(Number.isInteger(args.charge) ? args.charge : (built.charge ?? 0));
      multiplicity.value = String(
        Number.isInteger(args.multiplicity) && args.multiplicity >= 1
          ? args.multiplicity
          : (built.multiplicity ?? 1),
      );
      updateGeometry(true, built.atomCharges ?? null);
      commitGeometrySnapshot();
      repairSpin();
      view.reset();
      persistSession();
      let pg = null;
      try {
        const det = detectPointGroup(model.numbers, model.coordinates);
        pg = det?.pointGroup ?? det?.symbol ?? null;
      } catch {
        pg = null;
      }
      const structure = model?.numbers?.length
        ? summarizeMoleculeStructure(model.numbers, model.coordinates, {
          atomCharges,
          title: activeMoleculeMeta.title,
          smiles: activeMoleculeMeta.smiles,
          source: activeMoleculeMeta.source,
          revision: activeMoleculeMeta.revision,
        })
        : null;
      return {
        ok: true,
        source: sourceLabel,
        title: built.title || computeHillFormula(model.numbers),
        formula: model ? computeHillFormula(model.numbers) : "",
        atomCount: model?.numbers?.length ?? 0,
        charge: Number(charge.value),
        multiplicity: Number(multiplicity.value),
        pointGroup: pg,
        ...(structure ? {structure} : {}),
      };
    };

    const rawTemplate = typeof args.template === "string" && args.template.trim() ? args.template.trim() : "";
    const rawName = typeof args.name === "string" && args.name.trim() ? args.name.trim() : "";
    if (!rawTemplate && !rawName) {
      throw new Error(
        `Provide 'template' or 'name'. Offline templates: ${STRUCTURE_TEMPLATE_IDS.join(", ")}.`,
      );
    }

    // Priority 1: Explicit offline template or matched offline ZH/EN alias (< 2 ms exact 3D).
    let resolvedTemplate = rawTemplate;
    let mergedParams = {
      repeatUnits: args.repeat_units,
      n: args.n,
      m: args.m,
      length: args.length,
      rings: args.rings,
      conformation: args.conformation,
      capH: args.cap_h,
    };
    if (!resolvedTemplate && rawName) {
      const alias = resolveBuiltinStructureQuery(rawName);
      if (alias) {
        resolvedTemplate = alias.template;
        mergedParams = {...alias.params};
        if (args.repeat_units !== undefined) mergedParams.repeatUnits = args.repeat_units;
        if (args.n !== undefined) mergedParams.n = args.n;
        if (args.m !== undefined) mergedParams.m = args.m;
        if (args.length !== undefined) mergedParams.length = args.length;
        if (args.rings !== undefined) mergedParams.rings = args.rings;
        if (args.conformation !== undefined) mergedParams.conformation = args.conformation;
        if (args.cap_h !== undefined) mergedParams.capH = args.cap_h;
      }
    }
    if (resolvedTemplate) {
      const built = generateStructure(resolvedTemplate, mergedParams);
      return applyLoaded3d(built, "builtin_3d");
    }

    // Priority 2: Built-in small presets (water, ethanol, benzene, etc.) if matched directly.
    const presetKey = rawName.toLowerCase();
    if (presets[presetKey]) {
      return await this.setMolecule({preset: presetKey, charge: args.charge, multiplicity: args.multiplicity});
    }

    // Priority 3: Online PubChem 3D SDF lookup (with automatic CanonicalSMILES -> OpenChemLib fallback).
    if (args.allow_online_lookup === false) {
      throw new Error(
        `'${rawName}' is not in the offline structure library and allow_online_lookup=false. Available offline templates: ${STRUCTURE_TEMPLATE_IDS.join(", ")}.`,
      );
    }
    const pubchem = await lookupPubChem3d(rawName, {signal});
    if (pubchem.source === "pubchem_3d") {
      return applyLoaded3d(pubchem, "pubchem_3d");
    }
    // PubChem returned CanonicalSMILES -> convert to 3D via OpenChemLib worker.
    await importSmilesForAgent(pubchem.smiles);
    markMoleculeMeta({source: "pubchem_smiles", smiles: pubchem.smiles, title: pubchem.title || rawName});
    if (Number.isInteger(args.charge)) charge.value = String(args.charge);
    if (Number.isInteger(args.multiplicity) && args.multiplicity >= 1) multiplicity.value = String(args.multiplicity);
    repairSpin();
    persistSession();
    const smiStructure = model?.numbers?.length
      ? summarizeMoleculeStructure(model.numbers, model.coordinates, {
        atomCharges,
        title: activeMoleculeMeta.title,
        smiles: activeMoleculeMeta.smiles,
        source: activeMoleculeMeta.source,
        revision: activeMoleculeMeta.revision,
      })
      : null;
    return {
      ok: true,
      source: "pubchem_smiles",
      title: pubchem.title || rawName,
      smiles: pubchem.smiles,
      formula: model ? computeHillFormula(model.numbers) : "",
      atomCount: model?.numbers?.length ?? 0,
      charge: Number(charge.value),
      multiplicity: Number(multiplicity.value),
      ...(smiStructure ? {structure: smiStructure} : {}),
    };
  },

  async modifyMolecule(args = {}) {
    if (active || importing || batchTask) {
      throw new Error("Cannot modify molecule while a calculation or batch task is running.");
    }
    if (!model?.numbers?.length) throw new Error("No valid molecule is currently loaded.");
    const op = String(args.op ?? "").trim();
    const nAtoms = model.numbers.length;
    const toZeroBased = idx => {
      const v = Number(idx);
      if (!Number.isInteger(v) || v < 1 || v > nAtoms) {
        throw new Error(`Atom index ${idx} is out of range (1..${nAtoms}).`);
      }
      return v - 1;
    };
    const commitModified = (nextModel, comment, nextCharge = null) => {
      rememberGeometry(true);
      view.holdFit();
      markMoleculeMeta({source: `agent_${op}`, smiles: "", title: comment});
      xyz.value = formatXYZ(nextModel.numbers, nextModel.coordinates, `${comment} · Å`);
      if (Number.isInteger(nextCharge)) charge.value = String(nextCharge);
      updateGeometry(true, null);
      commitGeometrySnapshot();
      repairSpin();
      persistSession();
      let pg = null;
      try {
        const det = detectPointGroup(model.numbers, model.coordinates);
        pg = det?.pointGroup ?? det?.symbol ?? null;
      } catch {
        pg = null;
      }
      const structure = model?.numbers?.length
        ? summarizeMoleculeStructure(model.numbers, model.coordinates, {
          atomCharges,
          title: activeMoleculeMeta.title,
          smiles: activeMoleculeMeta.smiles,
          source: activeMoleculeMeta.source,
          revision: activeMoleculeMeta.revision,
        })
        : null;
      return {
        ok: true,
        op,
        formula: computeHillFormula(model.numbers),
        atomCount: model.numbers.length,
        charge: Number(charge.value),
        multiplicity: Number(multiplicity.value),
        pointGroup: pg,
        ...(structure ? {structure} : {}),
      };
    };

    if (op === "replace_element") {
      const idx = toZeroBased(args.atom_index);
      let z = Number(args.element);
      if (!Number.isInteger(z) || z < 1 || z >= elements.length) {
        const sym = String(args.element ?? "").trim();
        z = elements.findIndex(e => e && e.toLowerCase() === sym.toLowerCase());
      }
      if (!Number.isInteger(z) || z < 1 || z >= elements.length) {
        throw new Error(`Invalid element '${args.element}'. Provide an element symbol (e.g. 'N', 'F') or atomic number 1..118.`);
      }
      const next = replaceElement(model, idx, z);
      return commitModified(next, `Replaced atom ${idx + 1} with ${elements[z]}`);
    }

    if (op === "graft_fragment") {
      const idx = toZeroBased(args.atom_index);
      const fragId = String(args.fragment ?? "").trim();
      if (!FRAGMENTS[fragId]) {
        throw new Error(`Unknown fragment '${fragId}'. Available fragments: ${Object.keys(FRAGMENTS).join(", ")}.`);
      }
      const next = attachFragment(model, fragId, idx);
      return commitModified(next, `Grafted ${FRAGMENTS[fragId].label} at atom ${idx + 1}`);
    }

    if (op === "set_bond_length" || op === "set_bond_angle" || op === "set_dihedral") {
      const expectedLen = op === "set_bond_length" ? 2 : op === "set_bond_angle" ? 3 : 4;
      if (!Array.isArray(args.atom_indices) || args.atom_indices.length !== expectedLen) {
        throw new Error(`${op} requires exactly ${expectedLen} 1-based atom_indices.`);
      }
      const idxs = args.atom_indices.map(toZeroBased);
      const targetVal = Number(args.value);
      let next;
      if (op === "set_bond_length") next = setBondLength(model, idxs[0], idxs[1], targetVal);
      else if (op === "set_bond_angle") next = setBondAngle(model, idxs[0], idxs[1], idxs[2], targetVal);
      else next = setDihedralAngle(model, idxs[0], idxs[1], idxs[2], idxs[3], targetVal);
      const measured = measureSelection(next, idxs);
      return {
        ...commitModified(next, `Adjusted ${op} to ${targetVal}`),
        measured,
      };
    }

    if (op === "assemble_complex") {
      let guest;
      let guestChg = 0;
      if (args.guest_preset) {
        guest = getComplexPreset(String(args.guest_preset).trim());
        guestChg = guest.charge ?? 0;
      } else if (typeof args.guest_xyz === "string" && args.guest_xyz.trim()) {
        const parsed = parseXYZ(args.guest_xyz);
        if (!parsed?.numbers?.length) throw new Error("Failed to parse guest_xyz.");
        guest = parsed;
        guestChg = Number.isInteger(args.guest_charge) ? args.guest_charge : 0;
      } else {
        throw new Error("assemble_complex requires either guest_preset or guest_xyz.");
      }
      const hasExplicitShift = args.dx !== undefined || args.dy !== undefined || args.dz !== undefined;
      const defaultPose = suggestComplexOffset(model, guest);
      const pose = {
        dx: hasExplicitShift ? Number(args.dx ?? 0) : defaultPose.dx,
        dy: hasExplicitShift ? Number(args.dy ?? 0) : defaultPose.dy,
        dz: hasExplicitShift ? Number(args.dz ?? 0) : defaultPose.dz,
        rx: Number(args.rx ?? 0),
        ry: Number(args.ry ?? 0),
        rz: Number(args.rz ?? 0),
      };
      const merged = assembleComplex(model, guest, pose, {
        hostCharge: Number(charge.value) || 0,
        guestCharge: Number.isInteger(args.guest_charge) ? args.guest_charge : guestChg,
      });
      return {
        ...commitModified(merged, "Assembled 2-molecule complex", merged.charge),
        hostAtomCount: merged.hostCount,
        guestAtomCount: merged.guestCount,
        minIntermolecularDistanceAngstrom: Number(merged.minIntermolecularDistance.toFixed(4)),
      };
    }

    throw new Error(`Unsupported modify_molecule op: ${op}`);
  },

  async listMethods({query = "", category = "all", limit = null} = {}) {
    const q = String(query ?? "").trim();
    const mult = Math.max(1, Number(multiplicity.value) || 1);
    const organized = organizeMethods(catalog, mult, q, currentLang);
    const {buckets, matchCount, totalRunnable} = organized;

    const toRow = (cat, {group, entry}) => ({
      id: group.id,
      label: group.label,
      category: cat,
      forces: Boolean(entry.forces),
      builtinBasis: isBuiltinBasisMethod(group.id),
    });

    let detailed = [];
    let libxcIds = undefined;
    let libxcComponentIds = undefined;

    if (category === "semiempirical") {
      for (const bucketKey of ["featured", "wavefunction", "dft"]) {
        for (const item of buckets[bucketKey]) {
          if (item.group.id.includes("xtb") || item.group.id.includes("gfn")) {
            detailed.push(toRow("semiempirical", item));
          }
        }
      }
    } else if (category === "dft") {
      // Include original and featured DFT functionals alongside non-featured named DFT methods.
      for (const item of buckets.original) {
        if (item.group.dft && !isMlipMethod(item.group.id)) {
          detailed.push(toRow("original", item));
        }
      }
      for (const item of buckets.featured) {
        if (item.group.dft && !isMlipMethod(item.group.id)) {
          detailed.push(toRow("dft", item));
        }
      }
      for (const item of buckets.dft) {
        detailed.push(toRow("dft", item));
      }
    } else if (category === "wavefunction") {
      // Include featured wavefunction methods (e.g. HF, MP2, CCSD(T)) alongside non-featured ones.
      for (const item of buckets.featured) {
        if (!item.group.dft && !isMlipMethod(item.group.id) &&
            !item.group.id.includes("xtb") && !item.group.id.includes("gfn")) {
          detailed.push(toRow("wavefunction", item));
        }
      }
      for (const item of buckets.wavefunction) {
        detailed.push(toRow("wavefunction", item));
      }
    } else if (category === "mlip") {
      // Include original MLIP methods (e.g. HARP) alongside general external MLIPs.
      for (const item of buckets.original) {
        if (isMlipMethod(item.group.id)) {
          detailed.push(toRow("original", item));
        }
      }
      for (const item of buckets.mlip) {
        detailed.push(toRow("mlip", item));
      }
    } else if (category !== "all" && buckets[category]) {
      detailed = buckets[category].map(item => toRow(category, item));
    } else {
      // Expose 100% of runnable methods: detailed metadata for primary categories,
      // plus full LibXC lists (detailed when filtered by query, compact IDs when unfiltered).
      for (const bucketKey of ["original", "featured", "mlip", "wavefunction", "dft"]) {
        for (const item of buckets[bucketKey]) {
          detailed.push(toRow(bucketKey, item));
        }
      }
      if (q) {
        for (const bucketKey of ["libxc", "libxcComponent"]) {
          for (const item of buckets[bucketKey]) {
            detailed.push(toRow(bucketKey, item));
          }
        }
      } else {
        libxcIds = buckets.libxc.map(item => item.group.id);
        libxcComponentIds = buckets.libxcComponent.map(item => item.group.id);
      }
    }

    const totalDetailedBeforeLimit = detailed.length;
    const truncated = Number.isInteger(limit) && limit > 0 && detailed.length > limit;
    if (truncated) detailed = detailed.slice(0, limit);

    const allBasisSets = buildBasisChoices(bases, Boolean(customBasis)).map(id => ({
      id,
      label: id === "local-bse" ? (customBasis?.name || "local-bse") : (extraBases.get(id) ?? id),
      externalBse: extraBases.has(id) || id === "local-bse",
    }));

    return {
      backend: backendMode,
      device: backendMode === "remote" ? remoteDevice : (wasmThreads > 1 ? `wasm-mt-${wasmThreads}` : "wasm-st"),
      multiplicity: mult,
      totalRunnable,
      totalMatching: matchCount,
      truncated,
      ...(truncated ? {totalDetailedBeforeLimit} : {}),
      categoryCounts: {
        original: buckets.original.length,
        featured: buckets.featured.length,
        mlip: buckets.mlip.length,
        wavefunction: buckets.wavefunction.length,
        dft: buckets.dft.length,
        libxc: buckets.libxc.length,
        libxcComponent: buckets.libxcComponent.length,
      },
      methods: detailed,
      ...(libxcIds ? {libxcIds} : {}),
      ...(libxcComponentIds ? {libxcComponentIds} : {}),
      availableBasisSets: allBasisSets,
    };
  },

  async configureCalculation(args = {}) {
    if (active) throw new Error("Cannot change configuration while a calculation is running.");
    if (Number.isInteger(args.charge)) charge.value = String(args.charge);
    if (Number.isInteger(args.multiplicity) && args.multiplicity >= 1) {
      multiplicity.value = String(args.multiplicity);
    }
    if (args.accuracy_preset && ACCURACY_PRESET_ORDER.includes(args.accuracy_preset)) {
      applyAccuracyPreset(args.accuracy_preset);
    }
    if (typeof args.method === "string" && args.method.trim()) {
      const raw = args.method.trim().toLowerCase();
      const stripped = raw.replace(/^libxc(?:-uks)?:/, "");
      const matched = [...catalog.entries()].find(([k, grp]) =>
        k.toLowerCase() === raw ||
        k.toLowerCase() === stripped ||
        (grp.label || "").toLowerCase() === raw
      )?.[0];
      if (!matched) {
        throw new Error(`Unsupported method '${args.method}'. Call list_available_methods first.`);
      }
      setCustomAccuracyPreset();
      method.value = matched;
      preferredMethod = matched;
      syncMethod();
    }
    if (typeof args.basis === "string" && args.basis.trim() && !isBuiltinBasisMethod(method.value)) {
      // Normalize Pople star aliases (e.g. 6-31G** -> 6-31g(d,p), 6-31G* -> 6-31g(d)).
      const rawBasis = args.basis.trim().toLowerCase();
      const targetB = rawBasis.replace(/\*\*$/, "(d,p)").replace(/\*$/, "(d)");
      const opts = [...basis.options];
      const matchOpt = opts.find(o => o.value.toLowerCase() === targetB || o.textContent.toLowerCase() === targetB)
        ?? opts.find(o => o.value.toLowerCase() === rawBasis || o.textContent.toLowerCase() === rawBasis)
        ?? opts.find(o => o.textContent.toLowerCase().includes(targetB));
      if (!matchOpt) {
        throw new Error(`Basis '${args.basis}' not found in available basis options.`);
      }
      setCustomAccuracyPreset();
      basis.value = matchOpt.value;
      basisRepresentation.value = "";
      basisError = undefined;
    }
    if (typeof args.solvent === "string" && args.solvent.trim() && solventSelect) {
      const normalizedSolvent = args.solvent.trim().toLowerCase();
      const targetSolvent = (normalizedSolvent === "vacuum" || normalizedSolvent === "gas") ? "none" : normalizedSolvent;
      const resolved = resolveSolventConfig(targetSolvent, args.solvent_eps ?? solventEpsilon?.value);
      solventSelect.value = resolved.id;
      if (resolved.id === CUSTOM_SOLVENT_ID && solventEpsilon) {
        solventEpsilon.value = String(resolved.dielectric);
      }
      syncSolventControls();
    } else if (Number.isFinite(args.solvent_eps) && args.solvent_eps > 1.0 && solventSelect && solventEpsilon) {
      solventSelect.value = CUSTOM_SOLVENT_ID;
      solventEpsilon.value = String(args.solvent_eps);
      syncSolventControls();
    }
    if (typeof args.with_forces === "boolean") checkbox.checked = args.with_forces;
    if (args.task === "freq" || args.task === "opt_freq") {
      if (!vibrationToggle.disabled) vibrationToggle.checked = true;
    }
    if (typeof args.with_vibrations === "boolean" && !vibrationToggle.disabled) {
      vibrationToggle.checked = args.with_vibrations;
    }
    if (Number.isFinite(args.temperature_k) && args.temperature_k > 0) {
      temperature.value = String(args.temperature_k);
    }
    if (typeof args.scf_df === "boolean" && !useScfDf.disabled) {
      scfDfUserOverride = args.scf_df;
      useScfDf.checked = args.scf_df;
    }
    if (Number.isInteger(args.grid) && args.grid >= 0 && args.grid <= 9) {
      grid.value = String(args.grid);
    }
    syncMethod();
    // Ensure bundled external BSE basis JSON (e.g. 6-31G*, cc-pVDZ) finishes loading
    // before returning so an immediate run_calculation never races with the fetch.
    await showBasisStatus();
    persistSession();
    return {
      ok: true,
      method: method.value,
      basis: isBuiltinBasisMethod(method.value) ? null : basis.value,
      solvent: solventSelect?.value || "none",
      solventEpsilon: solventSelect?.value === CUSTOM_SOLVENT_ID ? Number(solventEpsilon?.value) : null,
      ...(args.task ? {task: args.task} : {}),
      charge: Number(charge.value),
      multiplicity: Number(multiplicity.value),
      withForces: Boolean(checkbox.checked),
      withVibrations: Boolean(vibrationToggle.checked && !vibrationToggle.disabled),
    };
  },

  async runCalculation({mode = "single_point", with_forces, with_vibrations} = {}, signal) {
    if (!ready) throw new Error("Computation engine is still initializing.");
    if (!model?.numbers?.length) throw new Error("No valid molecule is loaded.");
    if (active || importing) throw new Error("Another calculation is already running.");
    if (typeof with_forces === "boolean") checkbox.checked = with_forces;
    if (typeof with_vibrations === "boolean" && !vibrationToggle.disabled) {
      vibrationToggle.checked = with_vibrations;
    }
    const isTs = mode === "ts";
    const isOpt = mode === "optimize" || isTs;
    const jobPromise = new Promise((resolve, reject) => {
      pendingJobWaiters.push({resolve, reject});
    });
    const onAbort = () => {
      if (active) cancel.click();
    };
    signal?.addEventListener?.("abort", onAbort, {once: true});
    submit(isOpt, isTs ? {task: "ts"} : undefined);
    if (!active) {
      signal?.removeEventListener?.("abort", onAbort);
      settleJobWaiters(new Error(status?.textContent || "Calculation could not start (check charge, spin, or method)."));
      return await jobPromise;
    }
    try {
      const done = await jobPromise;
      return {ok: true, ...summarizeActiveResult(done)};
    } finally {
      signal?.removeEventListener?.("abort", onAbort);
    }
  },

  async runExcitedStates({n_roots = 6, method: respMethod = "rpa", spin = "singlet"} = {}) {
    if (!ready || active || importing) throw new Error("Workbench is busy or still initializing.");
    if (!isClosedShellResponseEligible()) {
      throw new Error("TD-DFT / CIS requires a converged closed-shell local RHF or RKS ground-state calculation.");
    }
    const nRoots = Math.max(1, Math.min(20, Math.round(Number(n_roots) || 6)));
    const rpa = respMethod === "rpa";
    const triplet = spin === "triplet";
    selectResultTab("spectra");
    if (tddftRootsSelect) tddftRootsSelect.value = String(nRoots);
    if (tddftModelSelect) tddftModelSelect.value = rpa ? "rpa" : "tda";
    if (tddftSpinSelect) tddftSpinSelect.value = triplet ? "triplet" : "singlet";
    const wait = waitForAnalysis("tddft");
    if (!pendingTddft) {
      pendingTddft = {id: ++nextId};
      tddftStatusSpec = {
        key: "tddftRunning",
        vars: {
          model: rpa ? "TD-DFT (RPA)" : "TDA / CIS",
          roots: nRoots,
          spinKey: triplet ? "tddftTriplet" : "tddftSinglet",
        },
      };
      renderSpectraPanel();
      worker.postMessage({type: "tddft", id: pendingTddft.id, jobId: resultJobId, nRoots, rpa, triplet});
    }
    const res = await wait;
    return {
      ok: true,
      model: res.formalModel,
      triplet: Boolean(res.triplet),
      iterations: res.iterations,
      wasmSeconds: Number((res.wasmSeconds ?? 0).toFixed(3)),
      states: (res.states || []).map((s, idx) => ({
        state: idx + 1,
        energyEv: Number(s.energyEv?.toFixed?.(4) ?? s.energyEv),
        wavelengthNm: Number.isFinite(s.wavelengthNm) ? Number(s.wavelengthNm.toFixed(1)) : null,
        oscillatorStrength: Number.isFinite(s.oscillatorStrength) ? Number(s.oscillatorStrength.toFixed(4)) : null,
        rotatoryStrengthCgs: Number.isFinite(s.rotatoryStrengthCgs) ? Number(s.rotatoryStrengthCgs.toFixed(2)) : null,
        holeElectron: s.holeElectron
          ? {
            sr: Number(s.holeElectron.sr?.toFixed?.(3) ?? s.holeElectron.sr),
            dAng: Number(s.holeElectron.dAng?.toFixed?.(3) ?? s.holeElectron.dAng),
            tAng: Number(s.holeElectron.tAng?.toFixed?.(3) ?? s.holeElectron.tAng),
          }
          : null,
      })),
    };
  },

  async runSpectroscopyProperties({property} = {}) {
    if (!ready || active || importing) throw new Error("Workbench is busy or still initializing.");
    if (!isClosedShellResponseEligible()) {
      throw new Error("Linear-response spectroscopy (polarizability/NMR/Raman) requires a converged closed-shell local RHF or RKS calculation.");
    }
    if (property === "polarizability") {
      selectResultTab("spectra");
      if (polData && !pendingPol) return {ok: true, property, cached: true, ...polData};
      const wait = waitForAnalysis("polarizability");
      if (!pendingPol) runPolButton?.click();
      const res = await wait;
      return {
        ok: true,
        property,
        isotropicBohr3: Number(res.isotropicBohr3.toFixed(4)),
        isotropicAng3: Number(res.isotropicAng3.toFixed(4)),
        anisotropyBohr3: Number(res.anisotropyBohr3.toFixed(4)),
        tensorBohr3: res.tensorBohr3,
        cgIterations: res.cgIterations,
      };
    }
    if (property === "nmr") {
      selectResultTab("spectra");
      if (nmrData && !pendingNmr) return {ok: true, property, cached: true, ...nmrData};
      const wait = waitForAnalysis("nmr");
      if (!pendingNmr) runNmrButton?.click();
      const res = await wait;
      return {
        ok: true,
        property,
        gaugeModel: res.gaugeModel,
        atoms: (res.atoms || []).map(a => ({
          atom: `${elements[a.atomicNumber] || `Z${a.atomicNumber}`}${a.atomIndex + 1}`,
          isotropicShieldingPpm: Number(a.isotropicShieldingPpm?.toFixed?.(3) ?? a.isotropicShieldingPpm),
          anisotropyPpm: Number.isFinite(a.anisotropyPpm) ? Number(a.anisotropyPpm.toFixed(3)) : null,
          chemicalShiftPpm: Number.isFinite(a.chemicalShiftPpm) ? Number(a.chemicalShiftPpm.toFixed(3)) : null,
        })),
      };
    }
    if (property === "raman") {
      if (!result?.vibrations?.modes?.length) {
        throw new Error("Raman scattering requires converged vibrational normal modes first (run calculation with with_vibrations=true).");
      }
      selectResultTab("vibrations");
      const wait = waitForAnalysis("raman");
      if (!pendingRaman) runRamanButton?.click();
      const res = await wait;
      return {
        ok: true,
        property,
        modes: (res.modes || []).map(m => ({
          modeIndex: m.modeIndex + 1,
          frequencyCm1: Number(m.frequencyCm1?.toFixed?.(2) ?? m.frequencyCm1),
          ramanActivityAng4Amu: Number(m.ramanActivityAng4Amu?.toFixed?.(3) ?? m.ramanActivityAng4Amu),
          depolarizationRatio: Number(m.depolarizationRatio?.toFixed?.(4) ?? m.depolarizationRatio),
        })),
      };
    }
    throw new Error(`Unsupported spectroscopy property: ${property}`);
  },

  async runMultiwfnAnalysis({analysis, charge_scheme = "all", frag_a_range = "", cdft_mode = "fmo"} = {}) {
    if (!ready || active || importing) throw new Error("Workbench is busy or still initializing.");
    if (resultJobId === undefined || !result?.orbitals?.canSample || result.remoteBackend) {
      throw new Error("Multiwfn analysis requires a completed local WASM SCF/DFT calculation with orbitals.");
    }
    selectResultTab("properties");
    if (analysis === "bond_orders") {
      if (isCurrentCache(cachedBondOrders) && !pendingBondOrders) {
        return {ok: true, analysis, cached: true, ...cachedBondOrders.data};
      }
      const wait = waitForAnalysis("bond-orders");
      requestBondOrders({enable3d: true});
      const res = await wait;
      return {ok: true, analysis, ...res};
    }
    if (analysis === "charges") {
      const wait = isCurrentCache(cachedAdvCharges) && !pendingAdvCharges
        ? Promise.resolve(cachedAdvCharges.data)
        : (requestAdvancedCharges({activateColor: false}), waitForAnalysis("advanced-charges"));
      const res = await wait;
      return {ok: true, analysis, scheme: charge_scheme, ...res};
    }
    if (analysis === "qtaim") {
      if (isCurrentCache(cachedQtaim) && !pendingQtaim) {
        return {ok: true, analysis, cached: true, ...cachedQtaim.data};
      }
      const wait = waitForAnalysis("qtaim");
      requestQtaim({enable3d: true});
      const res = await wait;
      return {ok: true, analysis, ...res};
    }
    if (analysis === "igmh") {
      if (mwfnIgmhFragAInput && typeof frag_a_range === "string") {
        mwfnIgmhFragAInput.value = frag_a_range.trim();
      }
      const wait = waitForAnalysis("igmh");
      requestIgmh();
      if (!pendingIgmh) {
        const errMsg = mwfnIgmhStatus?.textContent || "IGMH could not start (check fragment specification or atom count >= 2).";
        settleAnalysisWaiters("igmh", new Error(errMsg));
      }
      const res = await wait;
      return {ok: true, analysis, fragARange: mwfnIgmhFragAInput?.value || "", ...res};
    }
    if (analysis === "cdft") {
      if (mwfnCdftModeSelect) mwfnCdftModeSelect.value = cdft_mode === "3state" ? "3state" : "fmo";
      const wait = waitForAnalysis("cdft");
      requestCdft();
      const res = await wait;
      return {ok: true, analysis, mode: cdft_mode, ...res};
    }
    throw new Error(`Unsupported Multiwfn analysis: ${analysis}`);
  },

  async runReactionPath({kind, preset, reactant_xyz, product_xyz, method: rxnMethod, images, max_iter, max_steps, step_size, refine_ts} = {}, signal) {
    if (!ready || active || importing || batchTask) {
      throw new Error("Workbench is busy with another calculation or batch task.");
    }
    const targetMethod = typeof rxnMethod === "string" && rxnMethod.trim()
      ? rxnMethod.trim().toLowerCase()
      : null;
    if (kind === "neb") {
      if (preset) {
        const p = loadReactionPreset(preset);
        if (nebReactantXyz) nebReactantXyz.value = p.reactantXyz;
        if (nebProductXyz) nebProductXyz.value = p.productXyz;
        charge.value = String(p.charge);
        multiplicity.value = String(p.multiplicity);
      } else {
        if (typeof reactant_xyz === "string" && reactant_xyz.trim() && nebReactantXyz) {
          nebReactantXyz.value = reactant_xyz.trim();
        }
        if (typeof product_xyz === "string" && product_xyz.trim() && nebProductXyz) {
          nebProductXyz.value = product_xyz.trim();
        }
      }
      if (!nebReactantXyz?.value?.trim() || !nebProductXyz?.value?.trim()) {
        throw new Error("CI-NEB requires both reactant_xyz and product_xyz (or a built-in preset: hcn-hnc, ch3nc-ch3cn, h2co-h2-co, sn2-f-ch3f).");
      }
      // Validate endpoints upfront so invalid inputs throw clearly instead of failing silently in the dialog.
      const rParsed = parseXYZ(nebReactantXyz.value);
      validateReactionEndpoints(rParsed, parseXYZ(nebProductXyz.value));
      if (Number.isInteger(images) && nebImagesInput) nebImagesInput.value = String(Math.max(5, Math.min(15, images)));
      if (Number.isInteger(max_iter) && nebMaxIterInput) nebMaxIterInput.value = String(Math.max(5, Math.min(80, max_iter)));
      openReactionDialog("neb");
      if (targetMethod && nebMethodSelect) {
        populateReactionMethodSelect(nebMethodSelect, targetMethod);
        if (nebMethodSelect.value !== targetMethod) {
          throw new Error(`Reaction method '${targetMethod}' is unavailable for spin ${multiplicity.value}.`);
        }
      }
      if ((nebMethodSelect?.value || method.value) === "harp") {
        const domain = assessMlipDomain("harp", {
          numbers: rParsed.numbers,
          charge: Number(charge.value) || 0,
          multiplicity: Number(multiplicity.value) || 1,
        });
        if (domain.outOfDomainElements.length > 0) {
          throw new Error(tr("rxnHarpDomainError"));
        }
      }
      await runNebWorkflow();
      if (!nebState.images?.length) {
        throw new Error(nebStatusEl?.textContent || "CI-NEB did not produce any path images.");
      }
      const peakIdx = nebState.climbingIndex;
      const peakCoords = peakIdx >= 0 ? nebState.images[peakIdx] : null;
      const nebSummary = {
        ok: true,
        kind: "neb",
        method: nebState.methodGroupId,
        imageCount: nebState.images.length,
        peakIndex: peakIdx,
        forwardBarrierKcalMol: Number(nebState.forwardBarrierKcal.toFixed(3)),
        reverseBarrierKcalMol: Number(nebState.reverseBarrierKcal.toFixed(3)),
        reactionEnergyKcalMol: Number(nebState.reactionEnergyKcal.toFixed(3)),
        energiesEh: nebState.energies.map(e => Number(e.toFixed(8))),
      };
      if (refine_ts && peakCoords) {
        rememberGeometry(true);
        view.holdFit();
        xyz.value = formatXYZ(nebState.numbers, peakCoords, "CI-NEB Peak TS Guess · Å");
        charge.value = String(nebState.charge);
        multiplicity.value = String(nebState.multiplicity);
        updateGeometry(true, null);
        commitGeometrySnapshot();
        repairSpin();
        if (nebState.methodGroupId && method.querySelector(`option[value="${CSS.escape(nebState.methodGroupId)}"]`)) {
          method.value = nebState.methodGroupId;
          preferredMethod = nebState.methodGroupId;
          setCustomAccuracyPreset();
          syncMethod();
        }
        persistSession();
        reactionDialog?.close();
        const tsSummary = await this.runCalculation({mode: "ts"}, signal);
        return {...nebSummary, refinedTs: tsSummary};
      }
      return nebSummary;
    }
    if (kind === "irc") {
      const imag = findImaginaryModeInResult(result);
      if (!imag || !result?.coordinates || !result?.numbers) {
        throw new Error("IRC requires a converged transition state (or vibrational calculation) with an imaginary mode (< -10 cm^-1). Run mode='ts' or vibrations first.");
      }
      if (Number.isInteger(max_steps) && ircStepsInput) ircStepsInput.value = String(Math.max(5, Math.min(60, max_steps)));
      if (Number.isFinite(step_size) && ircStepSizeInput) ircStepSizeInput.value = String(Math.max(0.02, Math.min(0.25, step_size)));
      openReactionDialog("irc");
      if (targetMethod && ircMethodSelect) {
        populateReactionMethodSelect(ircMethodSelect, targetMethod);
        if (ircMethodSelect.value !== targetMethod) {
          throw new Error(`IRC method '${targetMethod}' is unavailable for spin ${multiplicity.value}.`);
        }
      }
      await runIrcWorkflow();
      if (!ircState.points?.length) {
        throw new Error(ircStatusEl?.textContent || "IRC did not produce any path points.");
      }
      return {
        ok: true,
        kind: "irc",
        method: ircMethodSelect?.value || method.value,
        imaginaryFreqCm1: Number(imag.frequencyCm1.toFixed(2)),
        pointCount: ircState.points.length,
        tsIndex: ircState.tsIndex,
        forwardDeltaKcalMol: Number(ircState.forwardDeltaKcal.toFixed(3)),
        backwardDeltaKcalMol: Number(ircState.backwardDeltaKcal.toFixed(3)),
      };
    }
    throw new Error(`Unsupported reaction path kind: ${kind}`);
  },

  async visualizeResult({view: viewKind, orbital, spin = "alpha", mode_index} = {}) {
    if (viewKind === "clear_surface") {
      selectCube(null);
      return {ok: true, view: viewKind, label: "Cleared surface"};
    }
    if (viewKind === "stop_vibration") {
      stopVibration();
      return {ok: true, view: viewKind, label: "Stopped vibration"};
    }
    if (!result) throw new Error("No completed calculation result to visualize.");
    if (viewKind === "orbital") {
      if (!result.orbitals?.canSample) throw new Error("Current result does not provide samplable orbitals.");
      const spinIdx = spin === "beta" && result.orbitals.channels.length > 1 ? 1 : 0;
      const rows = orbitalRows(result.orbitals, spinIdx);
      const spec = String(orbital || "HOMO").trim().toUpperCase();
      let picked = null;
      if (spec === "HOMO" || spec === "LUMO") {
        picked = rows.find(r => r.frontier === spec);
      } else {
        const homoRow = rows.find(r => r.frontier === "HOMO");
        const lumoRow = rows.find(r => r.frontier === "LUMO");
        const relMatch = spec.match(/^(HOMO|LUMO)([+-]\d+)$/);
        if (relMatch) {
          const anchor = relMatch[1] === "HOMO" ? homoRow : lumoRow;
          const targetIdx = (anchor?.index ?? -1) + Number(relMatch[2]);
          picked = rows.find(r => r.index === targetIdx);
        } else if (/^\d+$/.test(spec)) {
          picked = rows.find(r => r.index === Number(spec) - 1);
        }
      }
      if (!picked) throw new Error(`Orbital '${orbital || "HOMO"}' not found in current spectrum.`);
      selectResultTab("orbitals");
      const btn = byId("orbital-tables")?.querySelector(
        `button[data-spin="${spinIdx}"][data-orbital="${picked.index}"]`,
      );
      const label = `MO ${picked.index + 1}${picked.frontier ? ` · ${picked.frontier}` : ""}`;
      previewOrbital(btn, spinIdx, picked.index, label);
      return {ok: true, view: "orbital", label, energyEh: Number(picked.energy.toFixed(6))};
    }
    if (viewKind === "density" || viewKind === "spin" || viewKind === "esp") {
      if (!result.properties) throw new Error("Current result does not include electron density / ESP data.");
      selectResultTab("properties");
      if (cube?.surfaceKind !== viewKind) requestDensitySurface(viewKind);
      return {ok: true, view: viewKind, label: viewKind.toUpperCase()};
    }
    if (viewKind === "vibration") {
      if (!result.vibrations?.modes?.length) throw new Error("Current result has no vibrational modes.");
      const idx = Math.max(0, Math.min(result.vibrations.modes.length - 1, (Number(mode_index) || 1) - 1));
      selectResultTab("vibrations");
      modePicker.value = String(idx);
      if (!vibrationFrame) playVibration();
      const mode = result.vibrations.modes[idx];
      return {ok: true, view: "vibration", label: `Mode ${idx + 1} (${mode.frequencyCm1.toFixed(1)} cm^-1)`};
    }
    if (viewKind === "dipole") {
      showDipoleArrow = !showDipoleArrow;
      syncOverlayBar();
      draw();
      return {ok: true, view: "dipole", enabled: showDipoleArrow, label: showDipoleArrow ? "Dipole ON" : "Dipole OFF"};
    }
    if (viewKind === "charges") {
      colorByCharge = !colorByCharge;
      syncOverlayBar();
      draw();
      return {ok: true, view: "charges", enabled: colorByCharge, label: colorByCharge ? "Charges ON" : "Charges OFF"};
    }
    throw new Error(`Unsupported visualization view: ${viewKind}`);
  },

  async highlightAtoms(oneBasedIndices = []) {
    if (!model?.numbers?.length) throw new Error("No molecule is currently loaded.");
    const nAtoms = model.numbers.length;
    const valid = [];
    for (const raw of oneBasedIndices) {
      const idx = Number(raw) - 1;
      if (Number.isInteger(idx) && idx >= 0 && idx < nAtoms && !valid.includes(idx)) {
        valid.push(idx);
      }
    }
    selection = valid;
    byId("measurement").textContent = formatMeasurement(selection);
    draw();
    return {ok: true, highlighted: valid.map(i => i + 1)};
  },

  async getHistoryRecords() {
    if (savedHistory.length) {
      return savedHistory.map(rec => ({
        id: rec.id,
        title: rec.title,
        formula: rec.formula,
        method: rec.method,
        basis: rec.basis,
        charge: rec.charge,
        multiplicity: rec.multiplicity,
        energy: rec.result?.energy ?? rec.energy,
        gapEv: rec.result?.orbitals ? homoLumoGapEv(rec.result.orbitals)?.gapEv ?? null : null,
        imaginaryCount: rec.result?.vibrations?.imaginaryCount ?? null,
      }));
    }
    return runHistory.map((r, i) => ({
      id: `session-${i + 1}`,
      title: `${r.method}${r.basis ? `/${r.basis}` : ""}`,
      formula: model ? computeHillFormula(model.numbers) : "",
      method: r.method,
      basis: r.basis,
      charge: r.charge,
      multiplicity: r.multiplicity,
      energy: r.energy,
      gapEv: r.gapEv,
      imaginaryCount: null,
    }));
  },

  async exportReport(format = "markdown") {
    if (format === "xyz") {
      return {format: "xyz", content: xyz.value};
    }
    if (format === "bibtex") {
      return {format: "bibtex", content: PRIMARY_BIBTEX};
    }
    if (format === "gqc_json") {
      if (!model) throw new Error("No molecule is currently loaded.");
      const json = exportGqcArchive({
        title: byId("diagram-title-input")?.value || "GenerativeQC Project",
        xyz: formatXYZ(model.numbers, model.coordinates),
        charge: Number(charge.value) || 0,
        multiplicity: Number(multiplicity.value) || 1,
        method: method.value || preferredMethod || "pbe",
        basis: basis.value || defaultBasis || "",
        auxiliaryBasis: auxiliaryBasis.value || null,
        scfDensityFitting: Boolean(useScfDf.checked),
        grid: Number(grid.value) || 3,
        result: resultStale ? null : resultSnapshotWithActiveThermo(result),
        reactionProfile: diagramProfile,
      });
      return {format: "gqc_json", content: json};
    }
    if (format === "share_url") {
      if (!model) throw new Error("No molecule is currently loaded.");
      const exportResult = resultStale ? null : result;
      const gap = homoLumoGapEv(exportResult?.orbitals);
      const modes = exportResult?.vibrations?.modes;
      const imagCount = Array.isArray(modes) ? modes.filter(m => m.frequencyCm1 < 0).length : null;
      const summary = exportResult && Number.isFinite(exportResult.energy) ? {
        energyEh: exportResult.energy,
        gapEv: gap ? gap.gapEv : null,
        dipoleDebye: exportResult.properties?.dipoleNormDebye ?? null,
        imagCount,
      } : null;
      const encoded = await encodeCompressedShareHash({
        xyz: formatXYZ(model.numbers, model.coordinates),
        charge: Number(charge.value),
        multiplicity: Number(multiplicity.value),
        method: method.value || preferredMethod,
        basis: basis.value || defaultBasis || "",
        grid: Number(grid.value),
        summary,
      });
      if (!encoded.ok) {
        throw new Error(`Share link exceeds max URL length (${encoded.length}/${encoded.maxLength}); use format='gqc_json' instead.`);
      }
      const shareUrl = `${location.origin}${location.pathname}${location.search}${encoded.hash}`;
      return {format: "share_url", url: shareUrl, hash: encoded.hash};
    }
    const snap = await this.getState({includeXyz: false});
    const citeText = result?.citation?.related?.length
      ? `${PRIMARY_CITATION_TEXT}\n${result.citation.related.map(r => `- ${r.component}: ${r.citation}`).join("\n")}`
      : PRIMARY_CITATION_TEXT;
    return {format: "markdown", content: formatMarkdownReport(snap, citeText, currentLang)};
  },
};

const workbenchTools = createWorkbenchTools(agentController);
registerExternalAgentBridge(workbenchTools, agentController);
agentUi = initAgentUi({
  tools: workbenchTools,
  getSnapshot: () => agentController.getState({includeXyz: false}),
  getLang: () => currentLang,
  getFormula: () => (model ? computeHillFormula(model.numbers) : ""),
  tr,
});

// Prominent AI Entry Point: 4th Molecule Input Tab ("✦ AI 帮我搭" / "✦ AI Build").
const aiBuildInput = byId("ai-build-input");
const aiBuildChips = byId("ai-build-chips");
const aiBuildSend = byId("ai-build-send");
aiBuildChips?.addEventListener("click", event => {
  const chip = event.target.closest("[data-ai-build-prompt-key]");
  if (!chip) return;
  const promptText = tr(chip.dataset.aiBuildPromptKey);
  if (aiBuildInput) aiBuildInput.value = promptText;
  agentUi.openAndSend(promptText);
});
aiBuildSend?.addEventListener("click", () => {
  const promptText = (aiBuildInput?.value || "").trim() || tr("aiBuildChipIbuprofen");
  agentUi.openAndSend(promptText);
});
aiBuildInput?.addEventListener("keydown", event => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    const promptText = (aiBuildInput.value || "").trim();
    if (promptText) agentUi.openAndSend(promptText);
  }
});

// Subtle "✦ Ask AI to Build" shortcut inside the Builder Studio dialog header.
byId("builder-ask-ai")?.addEventListener("click", async () => {
  restoreComplexPreview();
  if (sketch2dDirty && sketch2dCtrl?.graph?.atoms?.length > 0 && !active && !importing) {
    await applySketch2dToCanvas({cleanWithXtb: false});
  } else {
    builderStudioDialog?.close();
  }
  agentUi.setOpen(true, {persist: true, focus: true});
});

// One-click Result Interpretation button in the Results header.
byId("agent-interpret-result")?.addEventListener("click", () => {
  if (!result) return;
  agentUi.openAndSend(tr("agentInterpretPrompt"));
});

// Quick-Start Scientific Scenario handler shared by top Hero strip & Overview cards.
function handleQuickStartClick(event) {
  const card = event.target.closest("[data-quickstart]");
  if (!card || active || importing) return;
  const scenario = card.dataset.quickstart;
  if (scenario === "ai-guided") {
    selectInputTab("ai");
    agentUi.setOpen(true, {persist: true, focus: true});
    return;
  }
  const applyPresetScenario = (presetKey, tier, {withVib = false, titleKey}) => {
    if (!presets[presetKey]) return;
    rememberGeometry();
    xyz.value = presets[presetKey];
    charge.value = "0";
    multiplicity.value = "1";
    updateGeometry(true);
    commitGeometrySnapshot();
    repairSpin();
    view.reset();
    userLockedLowVibGrid = false;
    vibAutoUpgradedGrid = false;
    if (ready && catalog.size) applyAccuracyPreset(tier);
    if (!vibrationToggle.disabled) {
      vibrationToggle.checked = Boolean(withVib);
      if (withVib) maybeAutoUpgradeVibGrid();
    }
    syncMethod();
    persistSession();
    messageKey("quickStartLoaded", {name: tr(titleKey)});
  };
  if (scenario === "water-opt-orb") {
    applyPresetScenario("water", "medium", {withVib: false, titleKey: "qsWaterTitle"});
  } else if (scenario === "ethanol-xtb-vib") {
    applyPresetScenario("ethanol", "low", {withVib: true, titleKey: "qsEthanolTitle"});
  } else if (scenario === "benzene-sym-orb") {
    applyPresetScenario("benzene", "medium", {withVib: false, titleKey: "qsBenzeneTitle"});
  }
}
byId("quick-start-cards")?.addEventListener("click", handleQuickStartClick);
byId("quick-start-strip")?.addEventListener("click", handleQuickStartClick);

// Quick Command Palette (Ctrl+K / Cmd+K) covering all major workbench actions.
const commandPalette = initCommandPalette({
  tr,
  getCommands: () => [
    {
      id: "ai-toggle",
      category: tr("cmdCatAi"),
      label: tr("cmdOpenAi"),
      keywords: ["ai", "copilot", "chat", "assistant", "助手", "对话"],
      run: () => agentUi.setOpen(!agentUi.isOpen(), {persist: true}),
    },
    {
      id: "ai-new-chat",
      category: tr("cmdCatAi"),
      label: tr("cmdNewAiChat"),
      keywords: ["ai", "new", "chat", "thread", "新对话"],
      run: () => { agentUi.setOpen(true, {persist: true}); agentUi.newThread(); },
    },
    {
      id: "ai-skills",
      category: tr("cmdCatAi"),
      label: tr("cmdOpenSkills"),
      keywords: ["ai", "skills", "sop", "qc", "技能"],
      run: () => agentUi.openSkillsModal(),
    },
    {
      id: "run-sp",
      category: tr("cmdCatTools"),
      label: tr("cmdRunSp"),
      keywords: ["run", "single", "point", "energy", "运行", "单点"],
      disabled: run.disabled,
      run: () => run.click(),
    },
    {
      id: "run-opt",
      category: tr("cmdCatTools"),
      label: tr("cmdRunOpt"),
      keywords: ["optimize", "opt", "geometry", "优化", "构型"],
      disabled: optimize.disabled,
      run: () => optimize.click(),
    },
    {
      id: "run-ts",
      category: tr("cmdCatTools"),
      label: tr("cmdRunTs"),
      keywords: ["ts", "transition", "saddle", "过渡态", "鞍点"],
      disabled: !optimizeTs || optimizeTs.disabled,
      run: () => optimizeTs?.click(),
    },
    {
      id: "open-reaction-path",
      category: tr("cmdCatTools"),
      label: tr("cmdOpenReactionPath"),
      keywords: ["neb", "irc", "reaction", "path", "ts", "反应路径", "能垒"],
      disabled: !ready || Boolean(active || importing),
      run: () => openReactionDialog("neb"),
    },
    {
      id: "solvent-water",
      category: tr("cmdCatPreset"),
      label: tr("cmdSolventWater"),
      keywords: ["solvent", "cpcm", "pcm", "water", "implicit", "溶剂", "水"],
      disabled: !solventSelect || Boolean(active),
      run: () => {
        if (!solventSelect) return;
        solventSelect.value = "water";
        syncSolventControls();
        result = null; showResult();
        persistSession();
      },
    },
    {
      id: "solvent-vacuum",
      category: tr("cmdCatPreset"),
      label: tr("cmdSolventVacuum"),
      keywords: ["vacuum", "gas", "none", "solvent", "气相", "无溶剂"],
      disabled: !solventSelect || Boolean(active),
      run: () => {
        if (!solventSelect) return;
        solventSelect.value = "none";
        syncSolventControls();
        result = null; showResult();
        persistSession();
      },
    },
    {
      id: "preset-mlip",
      category: tr("cmdCatPreset"),
      label: `${tr("accuracyPresetLabel")}: ${tr("presetTierMlip")}`,
      keywords: ["mlip", "dpa4", "harp", "dpa3", "hessian", "ai", "fast", "omol25", "快算"],
      disabled: !ready || Boolean(active),
      run: () => applyAccuracyPreset("mlip"),
    },
    {
      id: "preset-low",
      category: tr("cmdCatPreset"),
      label: `${tr("accuracyPresetLabel")}: ${tr("presetTierLow")}`,
      keywords: ["xtb", "gfn", "fast", "low", "极速"],
      disabled: !ready || Boolean(active),
      run: () => applyAccuracyPreset("low"),
    },
    {
      id: "preset-medium",
      category: tr("cmdCatPreset"),
      label: `${tr("accuracyPresetLabel")}: ${tr("presetTierMedium")}`,
      keywords: ["r2scan", "standard", "medium", "标准", "dft"],
      disabled: !ready || Boolean(active),
      run: () => applyAccuracyPreset("medium"),
    },
    {
      id: "preset-high",
      category: tr("cmdCatPreset"),
      label: `${tr("accuracyPresetLabel")}: ${tr("presetTierHigh")}`,
      keywords: ["b3lyp", "tzvp", "high", "高精度"],
      disabled: !ready || Boolean(active),
      run: () => applyAccuracyPreset("high"),
    },
    {
      id: "preset-xhigh",
      category: tr("cmdCatPreset"),
      label: `${tr("accuracyPresetLabel")}: ${tr("presetTierXHigh")}`,
      keywords: ["wb97", "benchmark", "xhigh", "基准"],
      disabled: !ready || Boolean(active),
      run: () => applyAccuracyPreset("xhigh"),
    },
    ...["water", "methane", "ammonia", "oh", "ethanol", "benzene"].map(key => ({
      id: `mol-${key}`,
      category: tr("cmdCatMolecule"),
      label: tr(`preset${key[0].toUpperCase()}${key.slice(1)}`),
      keywords: [key, "preset", "molecule", "分子"],
      disabled: Boolean(active || importing),
      run: () => {
        selectInputTab("presets");
        document.querySelector(`[data-preset="${key}"]`)?.click();
      },
    })),
    {
      id: "open-builder-studio",
      category: tr("cmdCatTools"),
      label: tr("cmdOpenBuilder"),
      keywords: ["builder", "2d", "3d", "complex", "sketch", "fragment", "建模", "画分子", "组装"],
      disabled: Boolean(active || importing),
      run: () => openBuilderStudioButton?.click(),
    },
    {
      id: "open-diagram-si",
      category: tr("cmdCatTools"),
      label: tr("cmdOpenDiagramSi"),
      keywords: ["diagram", "reaction", "eyring", "si", "latex", "gqc", "share", "能量图", "归档"],
      run: () => openDiagramSiButton?.click(),
    },
    {
      id: "check-stability",
      category: tr("cmdCatTools"),
      label: tr("cmdCheckStability"),
      keywords: ["stability", "seeger", "pople", "rhf", "uhf", "稳定性"],
      disabled: !ready || Boolean(active || pendingStability) || !result?.orbitals?.canSample || Boolean(result?.remoteBackend),
      run: () => requestWavefunctionStability(),
    },
    {
      id: "run-tddft",
      category: tr("cmdCatTools"),
      label: tr("cmdRunTddft"),
      keywords: ["tddft", "tda", "cis", "uv", "vis", "ecd", "nto", "excited", "激发态", "紫外", "光谱"],
      disabled: !isClosedShellResponseEligible() || !ready || Boolean(active || pendingTddft),
      run: () => { selectResultTab("spectra"); runTddftButton?.click(); },
    },
    {
      id: "run-polarizability",
      category: tr("cmdCatTools"),
      label: tr("cmdRunPolarizability"),
      keywords: ["polarizability", "cphf", "cpks", "alpha", "极化率"],
      disabled: !isClosedShellResponseEligible() || !ready || Boolean(active || pendingPol),
      run: () => { selectResultTab("spectra"); runPolButton?.click(); },
    },
    {
      id: "run-nmr",
      category: tr("cmdCatTools"),
      label: tr("cmdRunNmr"),
      keywords: ["nmr", "shielding", "shift", "igaim", "csgt", "核磁", "化学位移"],
      disabled: !isClosedShellResponseEligible() || !ready || Boolean(active || pendingNmr),
      run: () => { selectResultTab("spectra"); runNmrButton?.click(); },
    },
    {
      id: "run-raman",
      category: tr("cmdCatTools"),
      label: tr("cmdRunRaman"),
      keywords: ["raman", "scattering", "vibrations", "拉曼"],
      disabled: !isClosedShellResponseEligible() || !ready || Boolean(active || pendingRaman) || !result?.vibrations?.modes?.length,
      run: () => { selectResultTab("vibrations"); runRamanButton?.click(); },
    },
    {
      id: "mwfn-bond-orders",
      category: tr("cmdCatTools"),
      label: tr("cmdMwfnBondOrders"),
      keywords: ["multiwfn", "bond", "order", "mayer", "wiberg", "键级"],
      disabled: !ready || Boolean(active || pendingBondOrders) || !result?.orbitals?.canSample || Boolean(result?.remoteBackend),
      run: () => { selectResultTab("properties"); requestBondOrders({enable3d: true}); },
    },
    {
      id: "mwfn-charges",
      category: tr("cmdCatTools"),
      label: tr("cmdMwfnCharges"),
      keywords: ["multiwfn", "charge", "hirshfeld", "adch", "chelpg", "resp", "电荷"],
      disabled: !ready || Boolean(active || pendingAdvCharges) || !result?.orbitals?.canSample || Boolean(result?.remoteBackend),
      run: () => { selectResultTab("properties"); requestAdvancedCharges({activateColor: false}); },
    },
    {
      id: "mwfn-qtaim",
      category: tr("cmdCatTools"),
      label: tr("cmdMwfnQtaim"),
      keywords: ["multiwfn", "qtaim", "aim", "bcp", "rcp", "topology", "hbond", "拓扑", "氢键"],
      disabled: !ready || Boolean(active || pendingQtaim) || !result?.orbitals?.canSample || Boolean(result?.remoteBackend),
      run: () => { selectResultTab("properties"); requestQtaim({enable3d: true}); },
    },
    {
      id: "mwfn-igmh",
      category: tr("cmdCatTools"),
      label: tr("cmdMwfnIgmh"),
      keywords: ["multiwfn", "igmh", "nci", "weak", "noncovalent", "弱相互作用"],
      disabled: !ready || Boolean(active || pendingIgmh) || !result?.orbitals?.canSample || Boolean(result?.remoteBackend),
      run: () => { selectResultTab("properties"); requestIgmh(); },
    },
    {
      id: "mwfn-cdft",
      category: tr("cmdCatTools"),
      label: tr("cmdMwfnCdft"),
      keywords: ["multiwfn", "cdft", "fukui", "dual", "descriptor", "reactivity", "福井", "双描述符"],
      disabled: !ready || Boolean(active || pendingCdft) || !result?.orbitals?.canSample || Boolean(result?.remoteBackend),
      run: () => { selectResultTab("properties"); requestCdft(); },
    },
    {
      id: "open-sketcher",
      category: tr("cmdCatTools"),
      label: tr("cmdOpenSketcher"),
      keywords: ["2d", "sketch", "draw", "画板", "绘图"],
      disabled: Boolean(active || importing),
      run: () => byId("open-sketcher-view")?.click(),
    },
    {
      id: "open-scan",
      category: tr("cmdCatTools"),
      label: tr("cmdOpenScan"),
      keywords: ["scan", "pes", "扫描", "势能面"],
      disabled: Boolean(active || importing),
      run: () => { openScanDialog(); selectScanTab("scan"); },
    },
    {
      id: "open-conformers",
      category: tr("cmdCatTools"),
      label: tr("cmdOpenConformers"),
      keywords: ["conformer", "search", "boltzmann", "构象"],
      disabled: Boolean(active || importing),
      run: () => { openScanDialog(); selectScanTab("conformers"); },
    },
    {
      id: "symmetrize",
      category: tr("cmdCatTools"),
      label: tr("cmdSymmetrize"),
      keywords: ["symmetry", "point group", "对称"],
      disabled: Boolean(active || importing),
      run: () => symmetrizeButton?.click(),
    },
    {
      id: "add-h",
      category: tr("cmdCatTools"),
      label: tr("cmdAddH"),
      keywords: ["hydrogen", "add", "加氢", "加H"],
      disabled: Boolean(active || importing),
      run: () => addHydrogensButton?.click(),
    },
    {
      id: "remove-h",
      category: tr("cmdCatTools"),
      label: tr("cmdRemoveH"),
      keywords: ["hydrogen", "remove", "删氢", "删H"],
      disabled: Boolean(active || importing),
      run: () => removeHydrogensButton?.click(),
    },
    {
      id: "copy-xyz",
      category: tr("cmdCatExport"),
      label: tr("cmdCopyXyz"),
      keywords: ["copy", "xyz", "clipboard", "复制"],
      run: () => byId("copy-xyz")?.click(),
    },
    {
      id: "export-xyz",
      category: tr("cmdCatExport"),
      label: tr("cmdExportXyz"),
      keywords: ["save", "download", "export", "xyz", "导出"],
      run: () => byId("save-xyz")?.click(),
    },
    {
      id: "toggle-theme",
      category: tr("cmdCatView"),
      label: tr("cmdToggleTheme"),
      keywords: ["theme", "dark", "light", "主题", "深色", "浅色"],
      run: () => byId("theme-toggle")?.click(),
    },
    {
      id: "toggle-lang",
      category: tr("cmdCatView"),
      label: tr("cmdToggleLang"),
      keywords: ["language", "zh", "en", "english", "中文", "英文", "语言"],
      run: () => byId("lang-toggle")?.click(),
    },
    {
      id: "open-engine",
      category: tr("cmdCatView"),
      label: tr("cmdOpenEngine"),
      keywords: ["engine", "wasm", "remote", "offline", "cache", "引擎", "离线"],
      run: () => openEngineDialog(),
    },
  ],
});
void commandPalette;
