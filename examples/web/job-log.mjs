import {elements} from "./molecule.mjs";
import {orbitalRows} from "./orbitals.mjs";
import {buildCitationLogLines} from "./citation.mjs";

const fixed = value => Number.isFinite(value) ? value.toFixed(10) : "—";
const sci = value => Number.isFinite(value) ? value.toExponential(5) : "—";

function coordinateLines(numbers, coordinates, render = fixed) {
  return numbers.map((number, index) => `${String(index + 1).padStart(4)}  ${elements[number].padEnd(2)}  ` +
    coordinates.slice(3 * index, 3 * index + 3).map(value => render(value).padStart(16)).join(" "));
}

/** A plain-text report of the exact input and actual native outputs, not a Gaussian file. */
export function makeJobLog(job, {result, duration, state, error}) {
  const header = job.remoteBackend
    ? `GenerativeQC / Native Server (${(result?.serverDevice || job.serverDevice || "CPU").toUpperCase()})`
    : `GenerativeQC / WASM FP64${job.wasmThreads > 1 ? ` (${job.wasmThreads} threads)` : ""}`;
  const lines = [header, `Status: ${state}`, `Wall time (s): ${fixed(duration)}`,
    `Job: ${job.optimize ? "Cartesian optimization (analytic forces)" : job.withForces ? "Single point + analytic forces" : "Single point"}`,
    `Method: ${job.method.toUpperCase()}`, `Basis: ${job.basis || "method built-in"}`,
    `Charge: ${job.charge}   Spin multiplicity: ${job.multiplicity}   Atoms: ${job.numbers.length}`];
  if (job.accuracyPreset && job.accuracyPreset !== "custom") {
    lines.push(`Accuracy preset: ${job.accuracyPreset.toUpperCase()}`);
  }
  if (job.startupTelemetry && !job.remoteBackend) {
    const st = job.startupTelemetry;
    const cacheText = st.moduleReused
      ? "reused WebAssembly.Module"
      : st.totalParts > 0
        ? `${st.cacheHit ? "yes" : "no"} (${st.cachedParts}/${st.totalParts} shards)`
        : "n/a (unbundled)";
    lines.push(
      `WASM startup telemetry: download ${st.downloadMs} ms, compile ${st.compileMs} ms, instantiate ${st.instantiateMs} ms, cache hit: ${cacheText}, threaded: ${st.threaded ? `yes (${st.threadCount}T)` : "no"}`,
    );
  }
  if (job.grid !== undefined) lines.push(`DFT quadrature level: ${job.grid}`);
  if (job.solvation?.active) {
    lines.push(`Implicit solvation (C-PCM): ${job.solvation.id} (dielectric = ${job.solvation.dielectric})`);
  }
  if (job.vibrationTemperature !== undefined) lines.push(`Vibrational analysis temperature: ${job.vibrationTemperature} K`);
  if (job.auxiliaryBasis) {
    lines.push(job.scfDensityFitting
      ? `SCF density fitting auxiliary basis: ${job.auxiliaryBasis} (RI/DF active)`
      : `Correlation fitting basis: ${job.auxiliaryBasis} (RHF not fitted)`);
  } else if (job.scfDensityFittingAvailable) {
    lines.push("SCF density fitting: disabled (Direct 4-center ERI)");
  }
  if (job.solverOptions) {
    const parts = [];
    if (job.solverOptions.maxScfIterations) parts.push(`max SCF iterations: ${job.solverOptions.maxScfIterations}`);
    if (job.solverOptions.energyTolerance) parts.push(`energy tol: ${job.solverOptions.energyTolerance}`);
    if (job.solverOptions.densityTolerance) parts.push(`density tol: ${job.solverOptions.densityTolerance}`);
    if (job.solverOptions.maxOptSteps) parts.push(`max opt steps: ${job.solverOptions.maxOptSteps}`);
    if (job.solverOptions.optForceTolerance) parts.push(`opt force tol: ${job.solverOptions.optForceTolerance}`);
    if (parts.length) lines.push(`Solver overrides: ${parts.join(", ")}`);
  }
  if (job.basisRepresentation) lines.push(`BSE data version: ${job.basisVersion}   AO representation: ${job.basisRepresentation}`);
  lines.push("", "Input orientation (Å)", ...coordinateLines(job.numbers, job.coordinates));
  if (error) lines.push("", `Diagnostic: ${error}`);
  if (!result) return [...lines, ...buildCitationLogLines(job)].join("\n") + "\n";
  lines.push(`${job.remoteBackend ? "Server" : "WASM"} job time (s): ${fixed(result.wasmSeconds)}`);
  if (result.vibrationError) lines.push(`Vibrational analysis failed: ${result.vibrationError}`);
  if (result.vibrations) {
    const {temperatureK, stepBohr, rigidCount, asymmetry, modes, thermo,
      stationary, maxForceEhBohr, forceToleranceEhBohr} = result.vibrations;
    lines.push("", stationary ? "Harmonic vibrations (central differences of analytic forces)" :
      "Projected curvature (nonstationary geometry; central differences of analytic forces)",
      `Central maximum atomic force (Eh/Bohr): ${sci(maxForceEhBohr)}   Stationarity threshold: ${sci(forceToleranceEhBohr)}`,
      `Displacement (Bohr): ${stepBohr}   Projected rigid modes: ${rigidCount}`,
      `Raw Hessian asymmetry (Eh/Bohr^2): ${sci(asymmetry)}`,
      ...modes.map(({frequencyCm1}, index) => `  ${index + 1}  ${fixed(Math.abs(frequencyCm1))}${frequencyCm1 < 0 ? "i" : ""} cm^-1`));
    if (thermo) {
      lines.push(`Vibrational contributions only at ${temperatureK} K`,
        `ZPE: ${fixed(thermo.zpeKJMol)} kJ/mol   U: ${fixed(thermo.internalKJMol)} kJ/mol   A: ${fixed(thermo.helmholtzKJMol)} kJ/mol`,
        `S: ${fixed(thermo.entropyJMolK)} J/(mol K)   Cv: ${fixed(thermo.cvJMolK)} J/(mol K)`);
      if (Number.isFinite(thermo.enthalpyCorrectionKJMol) && Number.isFinite(thermo.gibbsCorrectionKJMol)) {
        const kjPerEh = 2625.4996394798254;
        lines.push(`Ideal-gas RRHO thermochemistry (P = ${thermo.pressurePa} Pa, sigma = ${thermo.symmetryNumber})`,
          `Trans U: ${fixed(thermo.transInternalKJMol)} kJ/mol   Trans S: ${fixed(thermo.transEntropyJMolK)} J/(mol K)`,
          `Rot   U: ${fixed(thermo.rotInternalKJMol)} kJ/mol   Rot   S: ${fixed(thermo.rotEntropyJMolK)} J/(mol K)   Elec S: ${fixed(thermo.elecEntropyJMolK)} J/(mol K)`,
          `Thermal H correction: ${fixed(thermo.enthalpyCorrectionKJMol)} kJ/mol   H (Eh): ${fixed(result.energy + thermo.enthalpyCorrectionKJMol / kjPerEh)}`,
          `Thermal G correction: ${fixed(thermo.gibbsCorrectionKJMol)} kJ/mol   G (Eh): ${fixed(result.energy + thermo.gibbsCorrectionKJMol / kjPerEh)}`);
      }
    } else lines.push(stationary ? "Full harmonic vibrational thermochemistry is unavailable for this spectrum or temperature." :
      "Harmonic vibrational thermochemistry withheld: central forces exceed the stationarity threshold.");
  }
  const {ks, correlation, casscf, geometryEvaluations, warmStartSteps, scfPhysicalRms, electronicIterations, integralScratch, xtbPreOpt, mlip} = result.diagnostics;
  if (mlip) {
    const backendTag = mlip.backend
      ? `, backend: ${mlip.backend}${mlip.hvpBackend ? ` (HVP: ${mlip.hvpBackend})` : ""}`
      : "";
    lines.push(
      `MLIP bundle: ${mlip.displayName || mlip.modelId} (${mlip.architecture || "mlip"}, weights: ${mlip.weightDtype || "float32"}${backendTag}, source: ${mlip.source || "local"}, cache hit: ${mlip.cacheHit ? "yes" : "no"})`,
    );
    if (mlip.fallbackReason) {
      lines.push(`  (automatic runtime fallback: ${mlip.fallbackReason})`);
    }
  }
  if (xtbPreOpt) {
    const preOptLabel = xtbPreOpt.label || "GFN2-xTB";
    if (xtbPreOpt.status === "completed") {
      lines.push(
        `Stage 1 ${preOptLabel} pre-optimization: completed in ${xtbPreOpt.steps} steps ` +
        `(max force ${sci(xtbPreOpt.maxForce)} Eh/Bohr, ${fixed(xtbPreOpt.seconds)} s)`,
      );
      if (xtbPreOpt.mlipFallbackReason) {
        lines.push(`  (fell back from cached MLIP pre-optimization: ${xtbPreOpt.mlipFallbackReason})`);
      }
    } else {
      lines.push(`Stage 1 ${preOptLabel} pre-optimization: skipped (${xtbPreOpt.reason || "fallback to direct optimization"})`);
    }
  }
  if (integralScratch) {
    const mib = bytes => (bytes / 2**20).toFixed(1);
    lines.push(`Local integral scratch (MiB): wrote ${mib(integralScratch.writtenBytes)}, read ${mib(integralScratch.readBytes)}`);
    if (integralScratch.failures) lines.push("Local integral scratch I/O failed; missing blocks were recomputed.");
  }
  lines.push("", `Final total energy (Eh): ${fixed(result.energy)}`, `Final electronic iterations: ${electronicIterations}`);
  const solv = result.solvation ?? result.diagnostics?.solvation;
  if (solv) {
    lines.push(
      `Implicit solvation (${solv.model}): ${solv.solvent} (epsilon = ${solv.dielectric})`,
      `Solvation polarization energy dG_solv: ${solv.energyKcalMol.toFixed(4)} kcal/mol (${fixed(solv.energyHartree)} Eh)`,
      `Cavity area: ${solv.areaAng2.toFixed(2)} A^2   Cavity volume: ${solv.volumeAng3.toFixed(2)} A^3   Surface charge Q_surf: ${solv.surfaceCharge.toFixed(5)} e (${solv.tesseraCount} tesserae)`,
    );
  }
  if (result.properties && Number.isFinite(result.properties.sSquared)) {
    const s2 = result.properties.sSquared;
    const s2Exact = result.properties.sSquaredExact;
    const contam = result.properties.spinContamination ?? (s2 - s2Exact);
    lines.push(`Spin expectation <S^2>: ${s2.toFixed(6)}   Exact S(S+1): ${s2Exact.toFixed(6)}   Contamination: ${contam >= 0 ? "+" : ""}${contam.toFixed(6)}`);
  }
  if (!result.optimized) lines.push(`Method convergence RMS: ${sci(result.residual)}`);
  if (scfPhysicalRms != null) lines.push(`Physical SCF residual RMS (FDS-SDF): ${sci(scfPhysicalRms)}`);
  if (ks) {
    lines.push("", "Kohn–Sham diagnostics", `Required AO order: ${ks.requiredAoOrder}   Grid points: ${ks.gridPoints}   Fock builds: ${ks.fockBuilds}`,
      `Electron trace Tr(DS), reported channels: ${ks.electrons.map(fixed).join("  ")}`,
      "Final KS energy terms (Eh; extra corrections may not be itemized)",
      `Nuclear repulsion: ${fixed(ks.nuclear)}   One-electron: ${fixed(ks.oneElectron)}`,
      `Hartree: ${fixed(ks.hartree)}   XC incl. exact exchange: ${fixed(ks.xc)}`,
      "", "Physical KS iterations (sum of reported KS terms, Eh)", "Cycle        KS term sum           |ΔE|       Density RMS max     Physical RMS max",
      ...ks.history.map(([cycle, energy, change, density, physical]) => [String(cycle), fixed(energy), sci(change), sci(density), sci(physical)]
        .map((value, index) => value.padStart([5, 19, 15, 19, 20][index])).join("")));
  }
  if (correlation) {
    lines.push("", "Post-HF diagnostics", `Reference energy (Eh): ${fixed(correlation.referenceEnergy)}`,
      `Total correlation energy (Eh): ${fixed(result.energy - correlation.referenceEnergy)}`,
      `Reference residual: ${sci(correlation.referenceResidual)}`);
    if (correlation.ccIterations) {
      lines.push(`CCSD iterations: ${correlation.ccIterations}   CCSD correlation (Eh): ${fixed(correlation.ccCorrelation)}`,
        `Singles residual max: ${sci(correlation.singlesResidual)}   Doubles residual max: ${sci(correlation.doublesResidual)}`);
      if (correlation.triples != null) lines.push(`(T) correction (Eh): ${fixed(correlation.triples)}`);
    } else lines.push(`Opposite-spin (Eh): ${fixed(correlation.oppositeSpin)}   Same-spin (Eh): ${fixed(correlation.sameSpin)}`);
  }
  if (casscf) {
    lines.push("", `CASSCF(${casscf.activeElectrons},${casscf.activeOrbitals}) diagnostics`,
      `Core orbitals: ${casscf.coreOrbitals}   Determinants: ${casscf.determinants}   <S^2>: ${Number(casscf.spinSquared ?? 0).toFixed(6)}`,
      `Reference RHF/ROHF energy (Eh): ${fixed(casscf.rhfEnergy)}   Static+dynamic correlation (Eh): ${fixed(result.energy - casscf.rhfEnergy)}`);
    if (Array.isArray(casscf.naturalOccupations) && casscf.naturalOccupations.length) {
      lines.push("Active Natural Orbital Occupation Numbers (NOON):");
      lines.push("  " + casscf.naturalOccupations.map((occ, idx) => `NO${idx + 1}=${Number(occ).toFixed(4)}`).join("  "));
    }
  }
  if (result.orbitals) {
    lines.push("", "Canonical molecular orbitals (Eh)");
    result.orbitals.channels.forEach((channel, spin) => {
      lines.push(result.orbitals.channels.length === 1 ? "Spatial orbitals" : ["Alpha spin", "Beta spin"][spin],
        "      MO      Occupation             Energy     Frontier",
        ...orbitalRows(result.orbitals, spin).map(({index, electrons, energy, frontier}) =>
          `${String(index + 1).padStart(8)}${String(electrons).padStart(16)}${fixed(energy).padStart(19)}     ${frontier}`));
    });
  }
  if (result.optimized) {
    const warmNote = warmStartSteps ? `   Warm-start SCF reuses: ${warmStartSteps}` : "";
    lines.push("", `Accepted optimization steps: ${result.iterations}   Force evaluations: ${geometryEvaluations.length}${warmNote}`,
      `Final maximum atomic force (Eh/Bohr): ${sci(result.residual)}`,
      "Optimization evaluations (including line-search trials)", " Eval             Energy (Eh)    Max force (Eh/Bohr)",
      ...geometryEvaluations.map(([energy, force], index) => `${String(index + 1).padStart(5)} ${fixed(energy).padStart(22)} ${sci(force).padStart(22)}`),
      "", "Optimized orientation (Å)", ...coordinateLines(job.numbers, result.coordinates));
  }
  if (result.forces) {
    const norms = job.numbers.map((_, index) => Math.hypot(...result.forces.slice(3 * index, 3 * index + 3)));
    const maximum = norms.reduce((largest, value) => Math.max(largest, value), 0);
    const rms = Math.sqrt(norms.reduce((sum, value) => sum + value * value, 0) / (3 * norms.length));
    lines.push("", "Analytic forces -dE/dR (Eh/Bohr)", `Maximum atom norm: ${sci(maximum)}   Cartesian RMS: ${sci(rms)}`,
      ...coordinateLines(job.numbers, result.forces, sci));
  }
  return [...lines, ...buildCitationLogLines(job)].join("\n") + "\n";
}
