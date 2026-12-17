/**
 * Publication-Ready Reaction Free Energy Diagram Studio & Eyring TST Kinetics Engine.
 *
 * Pure ES module (zero external dependencies):
 *  - Evaluates multi-pathway reaction profiles with stoichiometric multi-molecule
 *    component sums per state (e.g. A + B -> TS -> C + D).
 *  - Supports electronic energy (E), E+ZPE, enthalpy H(T), and Gibbs free energy G(T)
 *    in kcal/mol, kJ/mol, or eV.
 *  - Computes exact Eyring transition-state rate constants k(T) = (k_B T / h) exp(-ΔG‡ / RT)
 *    and half-lives t_{1/2} = ln(2) / k(T).
 *  - Renders collision-deconflicted publication-grade vector SVG reaction step diagrams
 *    with customizable palettes, font scaling, axis labels, and 2x HiDPI PNG export.
 */

// CODATA 2022 exact physical constants.
export const BOLTZMANN = 1.380649e-23; // J / K
export const PLANCK = 6.62607015e-34; // J * s
export const AVOGADRO = 6.02214076e23; // 1 / mol
export const GAS_CONSTANT = BOLTZMANN * AVOGADRO; // 8.31446261815324 J / (mol * K)
export const KCAL_PER_EH = 627.5094740631;
export const KJ_PER_EH = 2625.4996394798254;
export const EV_PER_EH = 27.211386245988;
export const KJ_PER_KCAL = 4.184;

export const DIAGRAM_UNITS = Object.freeze({
  kcal: {id: "kcal", symbol: "kcal/mol", fromEh: KCAL_PER_EH, decimals: 2},
  kj: {id: "kj", symbol: "kJ/mol", fromEh: KJ_PER_EH, decimals: 2},
  ev: {id: "ev", symbol: "eV", fromEh: EV_PER_EH, decimals: 3},
});

export const DIAGRAM_PALETTES = Object.freeze({
  nature: ["#1d5b47", "#c0392b", "#2563eb", "#b45309", "#7c3aed"],
  acs: ["#0f4c81", "#d62828", "#2a9d8f", "#e76f51", "#6d597a"],
  colorblind: ["#0072b2", "#d55e00", "#009e73", "#cc79a7", "#e69f00"],
});

/** Built-in curated demo reaction profiles for immediate exploration. */
export const DEMO_REACTION_PROFILES = Object.freeze({
  sn2: {
    id: "sn2",
    title: "SN2 Reaction: F⁻ + CH₃Cl → CH₃F + Cl⁻",
    temperatureK: 298.15,
    quantity: "gibbs",
    unit: "kcal",
    pathways: [
      {
        id: "backside",
        name: "Backside Inversion (Path A)",
        color: "#1d5b47",
        states: [
          {
            id: "r",
            label: "F⁻ + CH₃Cl",
            isTS: false,
            components: [
              {
                name: "F⁻",
                coeff: 1,
                method: "wb97x-d",
                basis: "def2-tzvpd",
                charge: -1,
                multiplicity: 1,
                energyEh: -99.858210,
                zpeKJMol: 0.0,
                hCorrKJMol: 6.197,
                gCorrKJMol: -37.240,
                imagCount: 0,
                lowestFreqCm1: null,
                xyz: "1\nF anion\nF 0.000000 0.000000 0.000000\n",
              },
              {
                name: "CH₃Cl",
                coeff: 1,
                method: "wb97x-d",
                basis: "def2-tzvpd",
                charge: 0,
                multiplicity: 1,
                energyEh: -500.122450,
                zpeKJMol: 99.120,
                hCorrKJMol: 109.430,
                gCorrKJMol: 39.610,
                imagCount: 0,
                lowestFreqCm1: 732.4,
                xyz: "5\nCH3Cl\nC 0.000000 0.000000 -1.124000\nCl 0.000000 0.000000 0.658000\nH 1.028000 0.000000 -1.480000\nH -0.514000 0.890274 -1.480000\nH -0.514000 -0.890274 -1.480000\n",
              },
            ],
          },
          {
            id: "rc",
            label: "RC [F···CH₃Cl]⁻",
            isTS: false,
            components: [
              {
                name: "RC [F···CH₃Cl]⁻",
                coeff: 1,
                method: "wb97x-d",
                basis: "def2-tzvpd",
                charge: -1,
                multiplicity: 1,
                energyEh: -599.998540,
                zpeKJMol: 100.850,
                hCorrKJMol: 113.210,
                gCorrKJMol: 21.140,
                imagCount: 0,
                lowestFreqCm1: 118.2,
                xyz: "6\nPre-reaction complex\nC 0.000000 0.000000 -0.180000\nCl 0.000000 0.000000 1.650000\nF 0.000000 0.000000 -2.680000\nH 1.025000 0.000000 -0.510000\nH -0.512500 0.887676 -0.510000\nH -0.512500 -0.887676 -0.510000\n",
              },
            ],
          },
          {
            id: "ts",
            label: "TS [F···CH₃···Cl]⁻‡",
            isTS: true,
            components: [
              {
                name: "TS [F···CH₃···Cl]⁻‡",
                coeff: 1,
                method: "wb97x-d",
                basis: "def2-tzvpd",
                charge: -1,
                multiplicity: 1,
                energyEh: -599.970820,
                zpeKJMol: 98.410,
                hCorrKJMol: 110.220,
                gCorrKJMol: 22.890,
                imagCount: 1,
                lowestFreqCm1: -438.6,
                xyz: "6\nSN2 backside TS\nC 0.000000 0.000000 0.000000\nF 0.000000 0.000000 -1.940000\nCl 0.000000 0.000000 2.180000\nH 1.072000 0.000000 0.040000\nH -0.536000 0.928379 0.040000\nH -0.536000 -0.928379 0.040000\n",
              },
            ],
          },
          {
            id: "pc",
            label: "PC [FCH₃···Cl]⁻",
            isTS: false,
            components: [
              {
                name: "PC [FCH₃···Cl]⁻",
                coeff: 1,
                method: "wb97x-d",
                basis: "def2-tzvpd",
                charge: -1,
                multiplicity: 1,
                energyEh: -600.045910,
                zpeKJMol: 103.520,
                hCorrKJMol: 115.630,
                gCorrKJMol: 24.420,
                imagCount: 0,
                lowestFreqCm1: 94.7,
                xyz: "6\nPost-reaction complex\nC 0.000000 0.000000 -0.220000\nF 0.000000 0.000000 -1.630000\nCl 0.000000 0.000000 2.950000\nH 1.031000 0.000000 0.140000\nH -0.515500 0.892872 0.140000\nH -0.515500 -0.892872 0.140000\n",
              },
            ],
          },
          {
            id: "p",
            label: "CH₃F + Cl⁻",
            isTS: false,
            components: [
              {
                name: "CH₃F",
                coeff: 1,
                method: "wb97x-d",
                basis: "def2-tzvpd",
                charge: 0,
                multiplicity: 1,
                energyEh: -139.754120,
                zpeKJMol: 102.980,
                hCorrKJMol: 113.090,
                gCorrKJMol: 46.510,
                imagCount: 0,
                lowestFreqCm1: 1048.6,
                xyz: "5\nCH3F\nC 0.000000 0.000000 -0.630000\nF 0.000000 0.000000 0.760000\nH 1.032000 0.000000 -0.990000\nH -0.516000 0.893738 -0.990000\nH -0.516000 -0.893738 -0.990000\n",
              },
              {
                name: "Cl⁻",
                coeff: 1,
                method: "wb97x-d",
                basis: "def2-tzvpd",
                charge: -1,
                multiplicity: 1,
                energyEh: -460.278810,
                zpeKJMol: 0.0,
                hCorrKJMol: 6.197,
                gCorrKJMol: -39.580,
                imagCount: 0,
                lowestFreqCm1: null,
                xyz: "1\nCl anion\nCl 0.000000 0.000000 0.000000\n",
              },
            ],
          },
        ],
      },
      {
        id: "frontside",
        name: "Frontside Retention (Path B)",
        color: "#c0392b",
        states: [
          {
            id: "r_b",
            label: "F⁻ + CH₃Cl",
            isTS: false,
            components: [
              {
                name: "F⁻",
                coeff: 1,
                method: "wb97x-d",
                basis: "def2-tzvpd",
                charge: -1,
                multiplicity: 1,
                energyEh: -99.858210,
                zpeKJMol: 0.0,
                hCorrKJMol: 6.197,
                gCorrKJMol: -37.240,
              },
              {
                name: "CH₃Cl",
                coeff: 1,
                method: "wb97x-d",
                basis: "def2-tzvpd",
                charge: 0,
                multiplicity: 1,
                energyEh: -500.122450,
                zpeKJMol: 99.120,
                hCorrKJMol: 109.430,
                gCorrKJMol: 39.610,
              },
            ],
          },
          {
            id: "rc_b",
            label: "RC-front",
            isTS: false,
            components: [
              {
                name: "RC-front",
                coeff: 1,
                method: "wb97x-d",
                basis: "def2-tzvpd",
                charge: -1,
                multiplicity: 1,
                energyEh: -599.989600,
                zpeKJMol: 100.100,
                hCorrKJMol: 112.400,
                gCorrKJMol: 21.800,
              },
            ],
          },
          {
            id: "ts_b",
            label: "TS-front‡",
            isTS: true,
            components: [
              {
                name: "TS-front‡",
                coeff: 1,
                method: "wb97x-d",
                basis: "def2-tzvpd",
                charge: -1,
                multiplicity: 1,
                energyEh: -599.927100,
                zpeKJMol: 97.200,
                hCorrKJMol: 109.100,
                gCorrKJMol: 24.500,
                imagCount: 1,
                lowestFreqCm1: -612.4,
              },
            ],
          },
          {
            id: "pc_b",
            label: "PC [FCH₃···Cl]⁻",
            isTS: false,
            components: [
              {
                name: "PC [FCH₃···Cl]⁻",
                coeff: 1,
                method: "wb97x-d",
                basis: "def2-tzvpd",
                charge: -1,
                multiplicity: 1,
                energyEh: -600.045910,
                zpeKJMol: 103.520,
                hCorrKJMol: 115.630,
                gCorrKJMol: 24.420,
              },
            ],
          },
          {
            id: "p_b",
            label: "CH₃F + Cl⁻",
            isTS: false,
            components: [
              {
                name: "CH₃F",
                coeff: 1,
                method: "wb97x-d",
                basis: "def2-tzvpd",
                charge: 0,
                multiplicity: 1,
                energyEh: -139.754120,
                zpeKJMol: 102.980,
                hCorrKJMol: 113.090,
                gCorrKJMol: 46.510,
              },
              {
                name: "Cl⁻",
                coeff: 1,
                method: "wb97x-d",
                basis: "def2-tzvpd",
                charge: -1,
                multiplicity: 1,
                energyEh: -460.278810,
                zpeKJMol: 0.0,
                hCorrKJMol: 6.197,
                gCorrKJMol: -39.580,
              },
            ],
          },
        ],
      },
    ],
  },
  catalytic: {
    id: "catalytic",
    title: "Catalytic Addition Cycle (Ligand A vs Ligand B)",
    temperatureK: 298.15,
    quantity: "gibbs",
    unit: "kcal",
    pathways: [
      {
        id: "lig_a",
        name: "Ligand A (Optimal)",
        color: "#0f4c81",
        states: [
          {id: "cat_r", label: "Cat + Sub", isTS: false, components: [{name: "Cat+Sub", coeff: 1, method: "r2scan-3c", basis: "mTZVPP", energyEh: -850.000000, gCorrKJMol: 120.0}]},
          {id: "cat_i1", label: "Int1", isTS: false, components: [{name: "Int1", coeff: 1, method: "r2scan-3c", basis: "mTZVPP", energyEh: -850.007968, gCorrKJMol: 120.0}]},
          {id: "cat_ts1", label: "TS1‡", isTS: true, components: [{name: "TS1‡", coeff: 1, method: "r2scan-3c", basis: "mTZVPP", energyEh: -849.980160, gCorrKJMol: 120.0, imagCount: 1, lowestFreqCm1: -315.0}]},
          {id: "cat_i2", label: "Int2", isTS: false, components: [{name: "Int2", coeff: 1, method: "r2scan-3c", basis: "mTZVPP", energyEh: -850.015139, gCorrKJMol: 120.0}]},
          {id: "cat_ts2", label: "TS2‡", isTS: true, components: [{name: "TS2‡", coeff: 1, method: "r2scan-3c", basis: "mTZVPP", energyEh: -849.996016, gCorrKJMol: 120.0, imagCount: 1, lowestFreqCm1: -248.0}]},
          {id: "cat_p", label: "Cat + Prod", isTS: false, components: [{name: "Cat+Prod", coeff: 1, method: "r2scan-3c", basis: "mTZVPP", energyEh: -850.025498, gCorrKJMol: 120.0}]},
        ],
      },
      {
        id: "lig_b",
        name: "Ligand B (Competing)",
        color: "#d62828",
        states: [
          {id: "cat_rb", label: "Cat + Sub", isTS: false, components: [{name: "Cat+Sub", coeff: 1, method: "r2scan-3c", basis: "mTZVPP", energyEh: -850.000000, gCorrKJMol: 120.0}]},
          {id: "cat_i1b", label: "Int1-B", isTS: false, components: [{name: "Int1-B", coeff: 1, method: "r2scan-3c", basis: "mTZVPP", energyEh: -850.004781, gCorrKJMol: 120.0}]},
          {id: "cat_ts1b", label: "TS1-B‡", isTS: true, components: [{name: "TS1-B‡", coeff: 1, method: "r2scan-3c", basis: "mTZVPP", energyEh: -849.969004, gCorrKJMol: 120.0, imagCount: 1, lowestFreqCm1: -380.0}]},
          {id: "cat_i2b", label: "Int2-B", isTS: false, components: [{name: "Int2-B", coeff: 1, method: "r2scan-3c", basis: "mTZVPP", energyEh: -850.011952, gCorrKJMol: 120.0}]},
          {id: "cat_ts2b", label: "TS2-B‡", isTS: true, components: [{name: "TS2-B‡", coeff: 1, method: "r2scan-3c", basis: "mTZVPP", energyEh: -849.988845, gCorrKJMol: 120.0, imagCount: 1, lowestFreqCm1: -275.0}]},
          {id: "cat_pb", label: "Cat + Prod", isTS: false, components: [{name: "Cat+Prod", coeff: 1, method: "r2scan-3c", basis: "mTZVPP", energyEh: -850.025498, gCorrKJMol: 120.0}]},
        ],
      },
    ],
  },
});

/** Extract a state component descriptor from a persisted HistoryStore record or live result. */
export function componentFromHistoryRecord(record, coeff = 1) {
  if (!record || typeof record !== "object") return null;
  const snap = record.resultSnapshot ?? record;
  const energyEh = Number(snap?.energy ?? record.energy);
  if (!Number.isFinite(energyEh)) return null;
  const vib = snap?.vibrations;
  const thermo = vib?.thermo;
  const modes = Array.isArray(vib?.modes) ? vib.modes : [];
  const imagCount = modes.filter(m => Number.isFinite(m?.frequencyCm1) && m.frequencyCm1 < 0).length;
  const lowestFreqCm1 = modes.length && Number.isFinite(modes[0]?.frequencyCm1) ? modes[0].frequencyCm1 : null;
  return {
    refId: record.id ?? null,
    name: record.title || record.formula || snap.method || "State",
    coeff: Number.isFinite(Number(coeff)) ? Number(coeff) : 1,
    method: record.method || snap.method || "unknown",
    basis: record.basis ?? snap.basis ?? null,
    charge: Number.isInteger(record.charge) ? record.charge : (snap.charge ?? 0),
    multiplicity: Number.isInteger(record.multiplicity) ? record.multiplicity : (snap.multiplicity ?? 1),
    energyEh,
    zpeKJMol: Number.isFinite(thermo?.zpeKJMol) ? thermo.zpeKJMol : null,
    hCorrKJMol: Number.isFinite(thermo?.enthalpyCorrectionKJMol) ? thermo.enthalpyCorrectionKJMol : null,
    gCorrKJMol: Number.isFinite(thermo?.gibbsCorrectionKJMol) ? thermo.gibbsCorrectionKJMol : null,
    imagCount,
    lowestFreqCm1,
    xyz: record.xyz ?? null,
  };
}

/** Extract the requested energy quantity (in Hartree) for a single molecular component. */
export function componentEnergyEh(component, quantity = "gibbs") {
  const e = Number(component?.energyEh);
  if (!Number.isFinite(e)) return NaN;
  if (quantity === "electronic") return e;
  if (quantity === "zpe") {
    return Number.isFinite(component?.zpeKJMol) ? e + component.zpeKJMol / KJ_PER_EH : e;
  }
  if (quantity === "enthalpy") {
    return Number.isFinite(component?.hCorrKJMol) ? e + component.hCorrKJMol / KJ_PER_EH : e;
  }
  // Default: Gibbs free energy G(T), falling back cleanly to E_elec if unavailable.
  return Number.isFinite(component?.gCorrKJMol) ? e + component.gCorrKJMol / KJ_PER_EH : e;
}

/** Format a half-life in seconds into readable physical units (fs .. yr). */
export function formatHalfLife(seconds) {
  if (!Number.isFinite(seconds) || seconds < 0) return "—";
  if (seconds === 0) return "< 1 fs";
  if (seconds < 1e-12) return `${(seconds * 1e15).toFixed(2)} fs`;
  if (seconds < 1e-9) return `${(seconds * 1e12).toFixed(2)} ps`;
  if (seconds < 1e-6) return `${(seconds * 1e9).toFixed(2)} ns`;
  if (seconds < 1e-3) return `${(seconds * 1e6).toFixed(2)} µs`;
  if (seconds < 1) return `${(seconds * 1e3).toFixed(2)} ms`;
  if (seconds < 60) return `${seconds.toFixed(2)} s`;
  if (seconds < 3600) return `${(seconds / 60).toFixed(2)} min`;
  if (seconds < 86400) return `${(seconds / 3600).toFixed(2)} h`;
  if (seconds < 31557600) return `${(seconds / 86400).toFixed(2)} d`;
  const years = seconds / 31557600;
  return years > 1e5 ? `${years.toExponential(2)} yr` : `${years.toFixed(2)} yr`;
}

/**
 * Compute exact Eyring-Polanyi Transition State Theory kinetics (transmission κ = 1):
 *   k(T) = (k_B * T / h) * exp(-ΔG‡ / (R * T))   [s⁻¹]
 *   t_{1/2} = ln(2) / k(T)                       [s]
 */
export function computeEyringKinetics(deltaGKcalMol, temperatureK = 298.15, transmission = 1.0) {
  const T = Number(temperatureK);
  const dG = Number(deltaGKcalMol);
  const kappa = Number.isFinite(transmission) && transmission > 0 ? transmission : 1.0;
  if (!Number.isFinite(T) || T <= 0 || !Number.isFinite(dG)) return null;
  const prefactor = (kappa * BOLTZMANN * T) / PLANCK; // s^-1
  const deltaGJouleMol = dG * KJ_PER_KCAL * 1000.0;
  const exponent = -deltaGJouleMol / (GAS_CONSTANT * T);
  const rateConstant = prefactor * Math.exp(exponent);
  const halfLifeSec = rateConstant > 0 ? Math.LN2 / rateConstant : Infinity;
  return {
    temperatureK: T,
    deltaGKcalMol: dG,
    deltaGKJMol: dG * KJ_PER_KCAL,
    prefactorPerSec: prefactor,
    rateConstantPerSec: rateConstant,
    halfLifeSec,
    halfLifeText: formatHalfLife(halfLifeSec),
  };
}

/**
 * Evaluate a multi-pathway reaction profile: sums stoichiometric components per state,
 * computes relative energies referenced to state 0 of pathway 0 (or explicit ref),
 * and calculates Eyring TST kinetics for every transition-state barrier.
 */
export function evaluateReactionProfile(profile, overrides = {}) {
  if (!profile || !Array.isArray(profile.pathways) || !profile.pathways.length) return null;
  const quantity = overrides.quantity ?? profile.quantity ?? "gibbs";
  const unitId = overrides.unit ?? profile.unit ?? "kcal";
  const unitSpec = DIAGRAM_UNITS[unitId] ?? DIAGRAM_UNITS.kcal;
  const temperatureK = Number(overrides.temperatureK ?? profile.temperatureK) || 298.15;
  const palette = DIAGRAM_PALETTES[overrides.palette ?? profile.palette ?? "nature"] ?? DIAGRAM_PALETTES.nature;

  // Step 1: Sum absolute energies (Ha) for every state in every pathway.
  const rawPathways = profile.pathways.map((pw, pwIdx) => {
    const states = (pw.states ?? []).map((st, stIdx) => {
      const components = Array.isArray(st.components) ? st.components : [];
      let totalEh = 0;
      let totalElecEh = 0;
      let totalZpeKJMol = 0;
      let totalHCorrKJMol = 0;
      let totalGCorrKJMol = 0;
      let hasThermo = components.length > 0;
      for (const comp of components) {
        const coeff = Number.isFinite(Number(comp.coeff)) ? Number(comp.coeff) : 1;
        const eVal = componentEnergyEh(comp, quantity);
        if (!Number.isFinite(eVal)) {
          totalEh = NaN;
          break;
        }
        totalEh += coeff * eVal;
        totalElecEh += coeff * Number(comp.energyEh);
        if (Number.isFinite(comp.zpeKJMol)) totalZpeKJMol += coeff * comp.zpeKJMol;
        else hasThermo = false;
        if (Number.isFinite(comp.hCorrKJMol)) totalHCorrKJMol += coeff * comp.hCorrKJMol;
        if (Number.isFinite(comp.gCorrKJMol)) totalGCorrKJMol += coeff * comp.gCorrKJMol;
      }
      return {
        id: st.id ?? `p${pwIdx}_s${stIdx}`,
        label: st.label || `S${stIdx + 1}`,
        isTS: Boolean(st.isTS),
        stepIndex: Number.isFinite(st.stepIndex) ? st.stepIndex : stIdx,
        components,
        totalEh,
        totalElecEh,
        totalZpeKJMol: hasThermo ? totalZpeKJMol : null,
        totalHCorrKJMol: Number.isFinite(totalHCorrKJMol) ? totalHCorrKJMol : null,
        totalGCorrKJMol: Number.isFinite(totalGCorrKJMol) ? totalGCorrKJMol : null,
      };
    }).filter(st => Number.isFinite(st.totalEh));
    return {
      id: pw.id ?? `path_${pwIdx}`,
      name: pw.name || `Pathway ${pwIdx + 1}`,
      color: pw.color || palette[pwIdx % palette.length],
      states,
    };
  }).filter(pw => pw.states.length > 0);

  if (!rawPathways.length) return null;

  // Step 2: Reference zero energy (default: first state of first pathway).
  const refPathIdx = Math.min(rawPathways.length - 1, Math.max(0, Number(overrides.refPathwayIndex ?? 0) || 0));
  const refStateIdx = Math.min(rawPathways[refPathIdx].states.length - 1, Math.max(0, Number(overrides.refStateIndex ?? 0) || 0));
  const refEnergyEh = rawPathways[refPathIdx].states[refStateIdx].totalEh;

  // Step 3: Compute relative energies and Eyring barriers for each pathway.
  const barriers = [];
  let minRel = Infinity;
  let maxRel = -Infinity;
  let maxStepIndex = 0;

  const pathways = rawPathways.map(pw => {
    const states = pw.states.map(st => {
      const relEh = st.totalEh - refEnergyEh;
      const relValue = relEh * unitSpec.fromEh;
      const relKcal = relEh * KCAL_PER_EH;
      if (relValue < minRel) minRel = relValue;
      if (relValue > maxRel) maxRel = relValue;
      if (st.stepIndex > maxStepIndex) maxStepIndex = st.stepIndex;
      return {...st, relEh, relValue, relKcal};
    });

    // Identify barriers: every state marked `isTS` (or strict local peak) vs the lowest preceding minimum.
    for (let i = 1; i < states.length; ++i) {
      const cur = states[i];
      const prev = states[i - 1];
      const next = states[i + 1];
      const isLocalPeak = next && cur.relEh > prev.relEh && cur.relEh > next.relEh;
      if (!cur.isTS && !isLocalPeak) continue;
      // Use the immediately preceding non-TS state (or lowest preceding intermediate) as barrier base.
      let base = prev;
      for (let j = i - 1; j >= 0; --j) {
        if (!states[j].isTS) {
          base = states[j];
          break;
        }
      }
      const barrierEh = cur.relEh - base.relEh;
      if (barrierEh <= 0) continue;
      const barrierKcal = barrierEh * KCAL_PER_EH;
      const barrierValue = barrierEh * unitSpec.fromEh;
      const kinetics = computeEyringKinetics(barrierKcal, temperatureK);
      barriers.push({
        pathwayId: pw.id,
        pathwayName: pw.name,
        pathwayColor: pw.color,
        fromLabel: base.label,
        tsLabel: cur.label,
        toLabel: next ? next.label : null,
        barrierEh,
        barrierValue,
        barrierKcal,
        kinetics,
      });
    }

    return {...pw, states};
  });

  return {
    title: overrides.title ?? profile.title ?? "Reaction Energy Profile",
    quantity,
    unit: unitSpec,
    temperatureK,
    refEnergyEh,
    minRel,
    maxRel,
    maxStepIndex,
    pathways,
    barriers,
  };
}

function escapeXml(text) {
  return String(text ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

/**
 * Render a publication-ready SVG reaction step energy diagram with automatic
 * vertical label deconfliction across competing pathways.
 */
export function renderReactionDiagramSvg(evaluated, options = {}) {
  if (!evaluated?.pathways?.length) return "";
  const width = Number(options.width) || 680;
  const height = Number(options.height) || 380;
  const fontScale = Math.min(1.5, Math.max(0.75, Number(options.fontScale) || 1.0));
  const paletteKey = options.palette;
  const palette = paletteKey && DIAGRAM_PALETTES[paletteKey] ? DIAGRAM_PALETTES[paletteKey] : null;
  const bg = options.background ?? "var(--surface, #ffffff)";
  const axisColor = options.axisColor ?? "var(--ink, #1c2b25)";
  const mutedColor = options.mutedColor ?? "var(--muted, #52645e)";
  const gridColor = options.gridColor ?? "var(--edge, #d8e1db)";

  const padL = 68;
  const padR = 28;
  const padT = 48;
  const padB = 56;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const span = Math.max(evaluated.maxRel - evaluated.minRel, 1.0);
  const yPad = span * 0.18;
  const yMin = evaluated.minRel - yPad;
  const yMax = evaluated.maxRel + yPad;
  const yRange = Math.max(yMax - yMin, 1e-6);

  const stepCount = Math.max(1, evaluated.maxStepIndex + 1);
  const slotW = plotW / stepCount;
  const barHalf = Math.min(28, Math.max(14, slotW * 0.25));
  const xCenter = stepIdx => padL + (stepIdx + 0.5) * slotW;
  const yAt = val => padT + plotH - ((val - yMin) / yRange) * plotH;

  // Choose clean y-axis tick interval (1-2-5 sequence).
  const rawStep = yRange / 5;
  const mag = Math.pow(10, Math.floor(Math.log10(rawStep)));
  const norm = rawStep / mag;
  const tickStep = (norm <= 1.5 ? 1 : norm <= 3.5 ? 2 : norm <= 7.5 ? 5 : 10) * mag;
  const firstTick = Math.ceil(yMin / tickStep) * tickStep;
  const ticks = [];
  for (let v = firstTick; v <= yMax + 1e-9; v += tickStep) {
    ticks.push(Math.abs(v) < 1e-9 ? 0 : v);
  }

  const parts = [
    `<svg class="reaction-diagram-svg" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" width="${width}" height="${height}" role="img" aria-label="${escapeXml(options.ariaLabel ?? evaluated.title)}">`,
    `<rect x="0" y="0" width="${width}" height="${height}" fill="${escapeXml(bg)}" rx="8"/>`,
  ];

  // Subtle horizontal reference gridlines & Y ticks.
  for (const tv of ticks) {
    const y = yAt(tv);
    const isZero = Math.abs(tv) < 1e-9;
    parts.push(
      `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${padL + plotW}" y2="${y.toFixed(1)}" stroke="${escapeXml(gridColor)}" stroke-width="${isZero ? 1.2 : 0.7}"${isZero ? ' stroke-dasharray="4 3"' : ' opacity="0.65"'}/>`,
      `<line x1="${padL - 5}" y1="${y.toFixed(1)}" x2="${padL}" y2="${y.toFixed(1)}" stroke="${escapeXml(axisColor)}" stroke-width="1.2"/>`,
      `<text x="${padL - 9}" y="${(y + 3.5 * fontScale).toFixed(1)}" text-anchor="end" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="${(10.5 * fontScale).toFixed(1)}" fill="${escapeXml(mutedColor)}">${tv.toFixed(Math.abs(tickStep) < 1 ? 1 : 0)}</text>`,
    );
  }

  // Axes.
  parts.push(
    `<line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="${escapeXml(axisColor)}" stroke-width="1.5"/>`,
    `<line x1="${padL}" y1="${padT + plotH}" x2="${padL + plotW}" y2="${padT + plotH}" stroke="${escapeXml(axisColor)}" stroke-width="1.5"/>`,
  );

  // Title + Axis labels.
  const qSymbol = evaluated.quantity === "gibbs" ? "ΔG"
    : evaluated.quantity === "enthalpy" ? "ΔH"
      : evaluated.quantity === "zpe" ? "Δ(E+ZPE)" : "ΔE";
  const yTitle = options.yAxisTitle || `${qSymbol} (${evaluated.unit.symbol})`;
  const xTitle = options.xAxisTitle || "Reaction Coordinate";
  parts.push(
    `<text x="${(padL + plotW / 2).toFixed(1)}" y="20" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="${(13 * fontScale).toFixed(1)}" font-weight="700" fill="${escapeXml(axisColor)}">${escapeXml(evaluated.title)}</text>`,
    `<text x="18" y="${(padT + plotH / 2).toFixed(1)}" text-anchor="middle" transform="rotate(-90 18 ${(padT + plotH / 2).toFixed(1)})" font-family="system-ui, -apple-system, sans-serif" font-size="${(11.5 * fontScale).toFixed(1)}" font-weight="600" fill="${escapeXml(axisColor)}">${escapeXml(yTitle)}</text>`,
    `<text x="${(padL + plotW / 2).toFixed(1)}" y="${height - 12}" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="${(11.5 * fontScale).toFixed(1)}" font-weight="600" fill="${escapeXml(axisColor)}">${escapeXml(xTitle)}</text>`,
  );

  // Legend when >1 pathway or explicitly enabled.
  let legendX = padL + 4;
  const legendY = 37;
  evaluated.pathways.forEach((pw, idx) => {
    const color = palette ? palette[idx % palette.length] : pw.color;
    parts.push(
      `<line x1="${legendX}" y1="${legendY - 3}" x2="${legendX + 18}" y2="${legendY - 3}" stroke="${escapeXml(color)}" stroke-width="3" stroke-linecap="round"/>`,
      `<text x="${legendX + 23}" y="${legendY}" font-family="system-ui, -apple-system, sans-serif" font-size="${(10 * fontScale).toFixed(1)}" font-weight="600" fill="${escapeXml(color)}">${escapeXml(pw.name)}</text>`,
    );
    legendX += 38 + Math.max(60, pw.name.length * 6.4 * fontScale);
  });

  // Collect label boxes for collision avoidance across all pathways.
  const placedLabels = []; // {x, y, w, h}
  const deconflictLabelY = (x, preferredY, text, preferAbove) => {
    const w = Math.max(36, text.length * 6.0 * fontScale);
    const h = 13 * fontScale;
    let y = preferredY;
    const step = preferAbove ? -13 * fontScale : 13 * fontScale;
    for (let attempt = 0; attempt < 8; ++attempt) {
      const collides = placedLabels.some(box =>
        Math.abs(box.x - x) < (box.w + w) * 0.48 && Math.abs(box.y - y) < (box.h + h) * 0.65,
      );
      if (!collides) break;
      y += step;
      if (y < padT + 10) y = preferredY + 15 * fontScale;
      if (y > padT + plotH - 8) y = preferredY - 15 * fontScale;
    }
    placedLabels.push({x, y, w, h});
    return y;
  };

  // Draw connecting dashed segments first, then solid state bars, then deconflicted labels.
  const barElements = [];
  const labelElements = [];

  evaluated.pathways.forEach((pw, pwIdx) => {
    const color = palette ? palette[pwIdx % palette.length] : pw.color;
    for (let i = 0; i < pw.states.length; ++i) {
      const st = pw.states[i];
      const cx = xCenter(st.stepIndex);
      const cy = yAt(st.relValue);

      if (i > 0) {
        const prev = pw.states[i - 1];
        const px = xCenter(prev.stepIndex);
        const py = yAt(prev.relValue);
        parts.push(
          `<line x1="${(px + barHalf).toFixed(1)}" y1="${py.toFixed(1)}" x2="${(cx - barHalf).toFixed(1)}" y2="${cy.toFixed(1)}" stroke="${escapeXml(color)}" stroke-width="1.5" stroke-dasharray="5 3" opacity="0.78"/>`,
        );
      }

      barElements.push(
        `<line x1="${(cx - barHalf).toFixed(1)}" y1="${cy.toFixed(1)}" x2="${(cx + barHalf).toFixed(1)}" y2="${cy.toFixed(1)}" stroke="${escapeXml(color)}" stroke-width="${st.isTS ? 3.8 : 3.2}" stroke-linecap="round"/>`,
      );

      // Avoid duplicating identical reactant/product labels if two pathways share the exact same coordinate & value.
      const valText = (st.relValue >= 0 ? "+" : "") + st.relValue.toFixed(evaluated.unit.decimals);
      const valTextClean = Math.abs(st.relValue) < 1e-6 ? "0.00" : valText;
      const preferAbove = st.isTS || pwIdx === 0;
      const valY = deconflictLabelY(cx, preferAbove ? cy - 8 : cy + 14 * fontScale, valTextClean, preferAbove);
      labelElements.push(
        `<text x="${cx.toFixed(1)}" y="${valY.toFixed(1)}" text-anchor="middle" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="${(10 * fontScale).toFixed(1)}" font-weight="700" fill="${escapeXml(color)}">${escapeXml(valTextClean)}</text>`,
      );

      const nameY = deconflictLabelY(cx, preferAbove ? cy + 14 * fontScale : cy - 8, st.label, !preferAbove);
      labelElements.push(
        `<text x="${cx.toFixed(1)}" y="${nameY.toFixed(1)}" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="${(9.8 * fontScale).toFixed(1)}" font-weight="${st.isTS ? 700 : 500}" fill="${escapeXml(axisColor)}">${escapeXml(st.label)}</text>`,
      );
    }
  });

  parts.push(...barElements, ...labelElements, `</svg>`);
  return parts.join("");
}

/** Rasterize an SVG string into a HiDPI PNG Blob (browser runtime helper). */
export async function svgToHiDpiPngBlob(svgString, {scale = 2, background = "#ffffff"} = {}) {
  const parser = new DOMParser();
  const doc = parser.parseFromString(svgString, "image/svg+xml");
  const svgEl = doc.documentElement;
  const width = Number(svgEl.getAttribute("width")) || 680;
  const height = Number(svgEl.getAttribute("height")) || 380;
  // Resolve CSS custom properties with explicit fallback colors so standalone PNG renders cleanly.
  const resolved = svgString.replace(/var\([^,)]+,\s*([^)]+)\)/g, "$1");
  const svgBlob = new Blob([resolved], {type: "image/svg+xml;charset=utf-8"});
  const url = URL.createObjectURL(svgBlob);
  try {
    const img = new Image();
    await new Promise((resolve, reject) => {
      img.onload = resolve;
      img.onerror = () => reject(new Error("Failed to rasterize SVG to PNG."));
      img.src = url;
    });
    const canvas = document.createElement("canvas");
    canvas.width = Math.round(width * scale);
    canvas.height = Math.round(height * scale);
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = background;
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.scale(scale, scale);
    ctx.drawImage(img, 0, 0, width, height);
    return await new Promise((resolve, reject) => {
      canvas.toBlob(blob => (blob ? resolve(blob) : reject(new Error("PNG encoding failed."))), "image/png");
    });
  } finally {
    URL.revokeObjectURL(url);
  }
}
