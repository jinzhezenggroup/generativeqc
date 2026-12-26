const encoder = new TextEncoder();

/** The catalog and numerical entrypoints are sourced from the same WASM binary. */
export function readCatalog(module) {
  return JSON.parse(module.UTF8ToString(module._gqc_web_catalog()));
}

/** Marshal a job without holding stale typed-array views across memory growth. */
export function execute(module, job) {
  const started = performance.now();
  const pointers = [];
  const allocate = size => {
    const pointer = module._malloc(size);
    if (!pointer) throw new Error("WASM memory limit reached.");
    pointers.push(pointer);
    return pointer;
  };
  const string = value => {
    const bytes = encoder.encode(value + "\0");
    const pointer = allocate(bytes.length);
    module.HEAPU8.set(bytes, pointer);
    return pointer;
  };
  const count = job.numbers.length;
  const grid = job.grid ?? 3;
  const basisData = job.basisData;
  const basisBytes = basisData?.byteLength ?? 0;
  const auxiliaryBytes = job.auxiliaryData?.byteLength ?? 0;
  const vectorBytes = count * 3 * 8;
  const isTs = job.task === "ts";
  const isOpt = Boolean(job.optimize) || isTs;
  if (!count || basisBytes + auxiliaryBytes + count * 4 + (isOpt ? 3 : 2) * vectorBytes >= 536870912 || job.coordinates.length !== count * 3 ||
      !Number.isInteger(job.charge) || job.charge < -0x80000000 || job.charge > 0x7fffffff ||
      !Number.isInteger(job.multiplicity) || job.multiplicity < 1 || job.multiplicity > 0xffffffff ||
      !Number.isInteger(grid) || grid < 0 || grid > 9) {
    throw new Error("Invalid geometry, charge or multiplicity.");
  }
  try {
    const numbers = allocate(count * 4);
    const xyz = allocate(vectorBytes);
    const method = string(job.method);
    const basis = string(job.basis);
    const summary = allocate(3 * 8);
    const output = allocate(vectorBytes * (isOpt ? 2 : 1));
    module.HEAP32.set(job.numbers, numbers / 4);
    module.HEAPF64.set(job.coordinates, xyz / 8);
    const template = basisBytes ? allocate(basisBytes) : 0;
    if (template) module.HEAPF64.set(basisData, template / 8);
    const auxiliary = auxiliaryBytes ? allocate(auxiliaryBytes) : 0;
    if (auxiliary) module.HEAPF64.set(job.auxiliaryData, auxiliary / 8);
    const solver = job.solverOptions ?? {};
    if (typeof module._gqc_web_set_options === "function") {
      module._gqc_web_set_options(
        Number.isInteger(solver.maxScfIterations) && solver.maxScfIterations > 0 ? solver.maxScfIterations : 0,
        Number.isFinite(solver.energyTolerance) && solver.energyTolerance > 0 ? solver.energyTolerance : 0,
        Number.isFinite(solver.densityTolerance) && solver.densityTolerance > 0 ? solver.densityTolerance : 0,
        Number.isInteger(solver.maxOptSteps) && solver.maxOptSteps > 0 ? solver.maxOptSteps : 0,
      );
    }
    const solvationConfig = job.solvation;
    if (typeof module._gqc_web_set_solvation === "function") {
      if (solvationConfig?.active && Number.isFinite(solvationConfig.dielectric) && solvationConfig.dielectric > 1.0) {
        const solventName = string(typeof solvationConfig.id === "string" && solvationConfig.id ? solvationConfig.id : "custom");
        module._gqc_web_set_solvation(solvationConfig.dielectric, solventName);
      } else {
        module._gqc_web_set_solvation(1.0, 0);
      }
    }
    if (typeof module._gqc_web_set_spin_mode === "function") {
      module._gqc_web_set_spin_mode(job.brokenSymmetry ? 1 : 0, job.restrictedOpen ? 1 : 0);
    }
    if (typeof module._gqc_web_set_casscf_space === "function") {
      const ne = Number.isInteger(job.casscf?.activeElectrons) ? job.casscf.activeElectrons : 0;
      const no = Number.isInteger(job.casscf?.activeOrbitals) ? job.casscf.activeOrbitals : 0;
      module._gqc_web_set_casscf_space(Math.max(0, ne), Math.max(0, no));
    }
    if (typeof module._gqc_web_set_constraints === "function") {
      const cList = Array.isArray(job.constraints) ? job.constraints : [];
      if (cList.length) {
        const cCount = cList.length;
        const kindsPtr = allocate(cCount * 4);
        const atomsPtr = allocate(cCount * 4 * 4);
        const targetsPtr = allocate(cCount * 8);
        const kindCodes = new Int32Array(cCount);
        const atomBuf = new Int32Array(cCount * 4);
        const targetBuf = new Float64Array(cCount);
        const kindMap = {distance: 0, bond: 0, angle: 1, dihedral: 2, torsion: 2};
        for (let i = 0; i < cCount; ++i) {
          const c = cList[i];
          const code = typeof c.kind === "number" ? c.kind : (kindMap[String(c.kind || "").toLowerCase()] ?? 0);
          kindCodes[i] = code;
          const a = Array.isArray(c.atoms) ? c.atoms : [];
          atomBuf[4 * i + 0] = a[0] ?? 0;
          atomBuf[4 * i + 1] = a[1] ?? 0;
          atomBuf[4 * i + 2] = a[2] ?? 0;
          atomBuf[4 * i + 3] = a[3] ?? 0;
          targetBuf[i] = Number.isFinite(c.target) ? c.target : NaN;
        }
        module.HEAP32.set(kindCodes, kindsPtr / 4);
        module.HEAP32.set(atomBuf, atomsPtr / 4);
        module.HEAPF64.set(targetBuf, targetsPtr / 8);
        module._gqc_web_set_constraints(kindsPtr, atomsPtr, targetsPtr, cCount);
      } else {
        module._gqc_web_set_constraints(0, 0, 0, 0);
      }
    }
    const args = [numbers, xyz, count, job.charge, job.multiplicity, method, basis, grid,
      template, basisData?.length ?? 0, auxiliary, job.auxiliaryData?.length ?? 0];
    let status;
    if (isTs) {
      if (typeof module._gqc_web_ts_opt !== "function") {
        throw new Error("Transition state optimization is unavailable in this WASM build.");
      }
      const tsTemp = Number.isFinite(job.vibrationTemperature) && job.vibrationTemperature > 0
        ? job.vibrationTemperature : 298.15;
      status = module._gqc_web_ts_opt(...args, tsTemp, summary, output);
    } else if (job.optimize) {
      status = module._gqc_web_optimize(...args, summary, output);
    } else {
      status = module._gqc_web_run(...args, Number(job.withForces), summary, output);
    }
    if (status) throw new Error(module.UTF8ToString(module._gqc_web_last_error()));
    const [energy, iterations, residual] = module.HEAPF64.slice(summary / 8, summary / 8 + 3);
    const array = (offset = 0) => Array.from(module.HEAPF64.slice(output / 8 + offset, output / 8 + offset + count * 3));
    const {orbitals, properties, trajectory, ts, tsVibrations, solvation, ...diagnostics} =
      JSON.parse(module.UTF8ToString(module._gqc_web_last_diagnostics()));
    const result = {energy, iterations, residual, optimized: isOpt,
      task: isTs ? "ts" : (job.optimize ? "optimize" : "singlepoint"),
      coordinates: isOpt ? array() : job.coordinates,
      forces: isOpt ? array(count * 3) : job.withForces ? array() : null,
      diagnostics, orbitals, properties,
      ...(Array.isArray(trajectory) && trajectory.length ? {trajectory} : {}),
      ...(ts ? {ts} : {}),
      ...(tsVibrations ? {vibrations: tsVibrations} : {}),
      ...(solvation ? {solvation} : {})};
    if (!isTs && job.vibrationTemperature !== undefined) {
      try {
        module.HEAPF64.set(result.coordinates, xyz / 8);
        if (module._gqc_web_vibrations(...args, job.vibrationTemperature)) {
          throw new Error(module.UTF8ToString(module._gqc_web_last_error()));
        }
        result.vibrations = JSON.parse(module.UTF8ToString(module._gqc_web_last_diagnostics()));
      } catch (error) {
        result.vibrationError = error.message;
      }
    }
    return {...result, wasmSeconds: (performance.now() - started) / 1000};
  } finally {
    if (typeof module._gqc_web_set_constraints === "function") module._gqc_web_set_constraints(0, 0, 0, 0);
    if (typeof module._gqc_web_set_casscf_space === "function") module._gqc_web_set_casscf_space(0, 0);
    if (typeof module._gqc_web_set_spin_mode === "function") module._gqc_web_set_spin_mode(0, 0);
    if (typeof module._gqc_web_set_solvation === "function") module._gqc_web_set_solvation(1.0, 0);
    if (typeof module._gqc_web_set_options === "function") module._gqc_web_set_options(0, 0, 0, 0);
    for (const pointer of pointers.reverse()) module._free(pointer);
  }
}

/** Choose an isotropic preview grid in Å, respecting the native point cap. */
export function orbitalGrid(coordinates) {
  const minimum = [Infinity, Infinity, Infinity], maximum = [-Infinity, -Infinity, -Infinity];
  coordinates.forEach((coordinate, index) => {
    const axis = index % 3;
    minimum[axis] = Math.min(minimum[axis], coordinate);
    maximum[axis] = Math.max(maximum[axis], coordinate);
  });
  const extents = maximum.map((upper, axis) => upper - minimum[axis] + 6);
  const step = Math.max(.17, ...extents.map(extent => extent / 63));
  const sizes = extents.map(extent => Math.min(64, Math.ceil(extent / step) + 1));
  const origin = minimum.map((lower, axis) => lower + (maximum[axis] - lower - step * (sizes[axis] - 1)) / 2);
  return {origin, step, sizes};
}

/** Sample the selected canonical column without a new electronic calculation. */
export function sampleOrbital(module, {numbers, coordinates}, spin, index,
    {origin, step, sizes} = orbitalGrid(coordinates)) {
  const angstromPerBohr = .529177210903;
  const count = sizes.reduce((product, size) => product * size, 1);
  if (sizes.length !== 3 || sizes.some(size => !Number.isInteger(size) || size < 2 || size > 64) ||
      !Number.isInteger(spin) || spin < 0 || spin > 1 || !Number.isInteger(index) || index < 0 || index > 0xffffffff) {
    throw new Error("Invalid orbital index or grid dimensions.");
  }
  const grid = module._malloc(4 * 8);
  if (!grid) throw new Error("WASM memory limit reached.");
  let output;
  try {
    output = module._malloc(count * 8);
    if (!output) throw new Error("WASM memory limit reached.");
    module.HEAPF64.set([...origin, step].map(value => value / angstromPerBohr), grid / 8);
    if (module._gqc_web_sample_orbital(spin, index, ...sizes, grid, output, count)) {
      throw new Error(module.UTF8ToString(module._gqc_web_last_error()));
    }
    const values = module.HEAPF64.slice(output / 8, output / 8 + count);
    let maximum = 0, minimum = 0;
    for (const value of values) {
      if (!Number.isFinite(value)) throw new Error("Invalid sampled orbital value.");
      maximum = Math.max(value, maximum); minimum = Math.min(value, minimum);
    }
    if (maximum === 0 && minimum === 0) throw new Error("The orbital is zero on this preview grid.");
    return {numbers, coordinates, origin, sizes, axes: [[step, 0, 0], [0, step, 0], [0, 0, step]],
      values, maximum, minimum};
  } finally {
    if (output) module._free(output);
    module._free(grid);
  }
}

/** Sample total electron density (mode=0) or spin density (mode=1) without re-running SCF. */
export function sampleDensity(module, {numbers, coordinates}, mode = 0,
    {origin, step, sizes} = orbitalGrid(coordinates)) {
  const angstromPerBohr = .529177210903;
  const count = sizes.reduce((product, size) => product * size, 1);
  if (typeof module._gqc_web_sample_density !== "function") {
    throw new Error("Density sampling is unavailable in this WASM build.");
  }
  if (sizes.length !== 3 || sizes.some(size => !Number.isInteger(size) || size < 2 || size > 64) ||
      (mode !== 0 && mode !== 1)) {
    throw new Error("Invalid density mode or grid dimensions.");
  }
  const grid = module._malloc(4 * 8);
  if (!grid) throw new Error("WASM memory limit reached.");
  let output;
  try {
    output = module._malloc(count * 8);
    if (!output) throw new Error("WASM memory limit reached.");
    module.HEAPF64.set([...origin, step].map(value => value / angstromPerBohr), grid / 8);
    if (module._gqc_web_sample_density(mode, ...sizes, grid, output, count)) {
      throw new Error(module.UTF8ToString(module._gqc_web_last_error()));
    }
    const values = module.HEAPF64.slice(output / 8, output / 8 + count);
    let maximum = 0, minimum = 0;
    for (const value of values) {
      if (!Number.isFinite(value)) throw new Error("Invalid sampled density value.");
      maximum = Math.max(value, maximum); minimum = Math.min(value, minimum);
    }
    if (maximum === 0 && minimum === 0) throw new Error("The sampled density is zero on this preview grid.");
    return {numbers, coordinates, origin, sizes, axes: [[step, 0, 0], [0, step, 0], [0, 0, step]],
      values, maximum, minimum};
  } finally {
    if (output) module._free(output);
    module._free(grid);
  }
}

/** Evaluate exact analytic electrostatic potential V(r) (Hartree/e) at Å coordinates. */
export function evaluateEspPoints(module, positionsAngstrom) {
  const angstromPerBohr = .529177210903;
  if (typeof module._gqc_web_evaluate_esp_points !== "function") {
    throw new Error("ESP evaluation is unavailable in this WASM build.");
  }
  const pointCount = Math.floor(positionsAngstrom.length / 3);
  if (!pointCount) return new Float64Array(0);
  const input = module._malloc(pointCount * 3 * 8);
  if (!input) throw new Error("WASM memory limit reached.");
  let output;
  try {
    output = module._malloc(pointCount * 8);
    if (!output) throw new Error("WASM memory limit reached.");
    const bohr = new Float64Array(pointCount * 3);
    for (let i = 0; i < bohr.length; ++i) bohr[i] = positionsAngstrom[i] / angstromPerBohr;
    module.HEAPF64.set(bohr, input / 8);
    if (module._gqc_web_evaluate_esp_points(input, pointCount, output)) {
      throw new Error(module.UTF8ToString(module._gqc_web_last_error()));
    }
    return module.HEAPF64.slice(output / 8, output / 8 + pointCount);
  } finally {
    if (output) module._free(output);
    module._free(input);
  }
}

/** Sample a 2D real-space plane slice r(i, j) = origin + i*uStep + j*vStep (Å)
 * for fieldKind: 0=rho, 1=ELF, 2=LOL, 3=ESP, 4=MO(orbitalIndex), 5=Laplacian(nabla^2 rho).
 * Returns Float64Array(nx * ny). */
export function samplePlane(module, {origin, uStep, vStep, nx, ny}, fieldKind = 1, orbitalIndex = 0) {
  const angstromPerBohr = .529177210903;
  if (typeof module._gqc_web_sample_plane !== "function") {
    throw new Error("2D real-space plane sampling is unavailable in this WASM build.");
  }
  if (!Number.isInteger(nx) || !Number.isInteger(ny) || nx < 2 || ny < 2 || nx > 512 || ny > 512 ||
      !Number.isInteger(fieldKind) || fieldKind < 0 || fieldKind > 5) {
    throw new Error("Invalid 2D plane dimensions or field kind.");
  }
  const count = nx * ny;
  const originPtr = module._malloc(3 * 8);
  const uPtr = module._malloc(3 * 8);
  const vPtr = module._malloc(3 * 8);
  const outPtr = module._malloc(count * 8);
  if (!originPtr || !uPtr || !vPtr || !outPtr) {
    if (outPtr) module._free(outPtr);
    if (vPtr) module._free(vPtr);
    if (uPtr) module._free(uPtr);
    if (originPtr) module._free(originPtr);
    throw new Error("WASM memory limit reached.");
  }
  try {
    module.HEAPF64.set(origin.map(val => val / angstromPerBohr), originPtr / 8);
    module.HEAPF64.set(uStep.map(val => val / angstromPerBohr), uPtr / 8);
    module.HEAPF64.set(vStep.map(val => val / angstromPerBohr), vPtr / 8);
    if (module._gqc_web_sample_plane(originPtr, uPtr, vPtr, nx, ny, fieldKind, orbitalIndex >>> 0, outPtr)) {
      throw new Error(module.UTF8ToString(module._gqc_web_last_error()));
    }
    return module.HEAPF64.slice(outPtr / 8, outPtr / 8 + count);
  } finally {
    module._free(outPtr);
    module._free(vPtr);
    module._free(uPtr);
    module._free(originPtr);
  }
}

/** Sample 3D RDG and exact analytical Hessian sign(lambda_2)*rho on a z-fastest Å grid. */
export function sampleNciGrid(module, {origin, step, sizes}) {
  const angstromPerBohr = .529177210903;
  if (typeof module._gqc_web_sample_nci_grid !== "function") {
    throw new Error("3D NCI/RDG sampling is unavailable in this WASM build.");
  }
  const [nx, ny, nz] = sizes;
  const count = nx * ny * nz;
  if (sizes.length !== 3 || Math.min(nx, ny, nz) < 2 || Math.max(nx, ny, nz) > 96 || count > 512000) {
    throw new Error("Invalid NCI grid dimensions.");
  }
  const originPtr = module._malloc(3 * 8);
  const stepPtr = module._malloc(3 * 8);
  const rdgPtr = module._malloc(count * 8);
  const signPtr = module._malloc(count * 8);
  if (!originPtr || !stepPtr || !rdgPtr || !signPtr) {
    if (signPtr) module._free(signPtr);
    if (rdgPtr) module._free(rdgPtr);
    if (stepPtr) module._free(stepPtr);
    if (originPtr) module._free(originPtr);
    throw new Error("WASM memory limit reached.");
  }
  try {
    module.HEAPF64.set(origin.map(val => val / angstromPerBohr), originPtr / 8);
    module.HEAPF64.set(step.map(val => val / angstromPerBohr), stepPtr / 8);
    if (module._gqc_web_sample_nci_grid(originPtr, stepPtr, nx, ny, nz, rdgPtr, signPtr)) {
      throw new Error(module.UTF8ToString(module._gqc_web_last_error()));
    }
    return {
      origin,
      step,
      sizes,
      rdg: module.HEAPF64.slice(rdgPtr / 8, rdgPtr / 8 + count),
      signLambda2Rho: module.HEAPF64.slice(signPtr / 8, signPtr / 8 + count),
    };
  } finally {
    module._free(signPtr);
    module._free(rdgPtr);
    module._free(stepPtr);
    module._free(originPtr);
  }
}

/** Run first-principles TD-DFT / CIS (TDA or full RPA, Singlet or Triplet) on the cached closed-shell SCF state. */
export function runTddft(module, {nRoots = 6, rpa = true, triplet = false} = {}) {
  if (typeof module._gqc_web_run_tddft !== "function") {
    throw new Error("TD-DFT is unavailable in this WASM build.");
  }
  const roots = Math.max(1, Math.min(20, Math.round(Number(nRoots) || 6)));
  const started = performance.now();
  if (module._gqc_web_run_tddft(roots, Number(Boolean(rpa)), Number(Boolean(triplet)))) {
    throw new Error(module.UTF8ToString(module._gqc_web_last_error()));
  }
  const parsed = JSON.parse(module.UTF8ToString(module._gqc_web_last_diagnostics()));
  return {...parsed, wasmSeconds: (performance.now() - started) / 1000};
}

/** Sample a Hole (kind=0) or Particle (kind=1) NTO from the last TD-DFT run on an orthogonal 3D grid. */
export function sampleNto(module, {numbers, coordinates}, stateIndex, kind = 0, pairIndex = 0,
    {origin, step, sizes} = orbitalGrid(coordinates)) {
  const angstromPerBohr = .529177210903;
  const count = sizes.reduce((product, size) => product * size, 1);
  if (typeof module._gqc_web_sample_nto !== "function") {
    throw new Error("NTO sampling is unavailable in this WASM build.");
  }
  if (sizes.length !== 3 || sizes.some(size => !Number.isInteger(size) || size < 2 || size > 64) ||
      !Number.isInteger(stateIndex) || stateIndex < 0 || (kind !== 0 && kind !== 1)) {
    throw new Error("Invalid NTO index or grid dimensions.");
  }
  const grid = module._malloc(4 * 8);
  if (!grid) throw new Error("WASM memory limit reached.");
  let output;
  try {
    output = module._malloc(count * 8);
    if (!output) throw new Error("WASM memory limit reached.");
    module.HEAPF64.set([...origin, step].map(value => value / angstromPerBohr), grid / 8);
    if (module._gqc_web_sample_nto(stateIndex, kind, pairIndex, ...sizes, grid, output, count)) {
      throw new Error(module.UTF8ToString(module._gqc_web_last_error()));
    }
    const values = module.HEAPF64.slice(output / 8, output / 8 + count);
    let maximum = 0, minimum = 0;
    for (const value of values) {
      if (!Number.isFinite(value)) throw new Error("Invalid sampled NTO value.");
      maximum = Math.max(value, maximum); minimum = Math.min(value, minimum);
    }
    if (maximum === 0 && minimum === 0) throw new Error("The NTO is zero on this preview grid.");
    return {numbers, coordinates, origin, sizes, axes: [[step, 0, 0], [0, step, 0], [0, 0, step]],
      values, maximum, minimum};
  } finally {
    if (output) module._free(output);
    module._free(grid);
  }
}

/** Compute exact analytic CPHF/CPKS static dipole polarizability tensor on the cached closed-shell SCF state. */
export function runPolarizability(module) {
  if (typeof module._gqc_web_run_polarizability !== "function") {
    throw new Error("Polarizability is unavailable in this WASM build.");
  }
  const started = performance.now();
  if (module._gqc_web_run_polarizability()) {
    throw new Error(module.UTF8ToString(module._gqc_web_last_error()));
  }
  const parsed = JSON.parse(module.UTF8ToString(module._gqc_web_last_diagnostics()));
  return {...parsed, wasmSeconds: (performance.now() - started) / 1000};
}

/** Compute Becke-IGAIM / CSGT Quantum Mechanical NMR shielding tensors on the cached closed-shell SCF state. */
export function runNmr(module) {
  if (typeof module._gqc_web_run_nmr !== "function") {
    throw new Error("NMR shielding is unavailable in this WASM build.");
  }
  const started = performance.now();
  if (module._gqc_web_run_nmr()) {
    throw new Error(module.UTF8ToString(module._gqc_web_last_error()));
  }
  const parsed = JSON.parse(module.UTF8ToString(module._gqc_web_last_diagnostics()));
  return {...parsed, wasmSeconds: (performance.now() - started) / 1000};
}

/** Compute Raman scattering activities S_k (Å⁴/amu) and depolarization ratios along vibrational normal modes. */
export function runRaman(module, job, modes) {
  if (typeof module._gqc_web_run_raman !== "function") {
    throw new Error("Raman activity is unavailable in this WASM build.");
  }
  if (!Array.isArray(modes) || !modes.length) {
    throw new Error("No vibrational modes available for Raman calculation.");
  }
  const started = performance.now();
  const pointers = [];
  const allocate = size => {
    const pointer = module._malloc(size);
    if (!pointer) throw new Error("WASM memory limit reached.");
    pointers.push(pointer);
    return pointer;
  };
  const string = value => {
    const bytes = encoder.encode(value + "\0");
    const pointer = allocate(bytes.length);
    module.HEAPU8.set(bytes, pointer);
    return pointer;
  };
  const count = job.numbers.length;
  const dim = count * 3;
  const modeCount = modes.length;
  const grid = job.grid ?? 3;
  try {
    const numbers = allocate(count * 4);
    const xyz = allocate(dim * 8);
    const method = string(job.method);
    const basis = string(job.basis);
    const basisBytes = job.basisData?.byteLength ?? 0;
    const auxiliaryBytes = job.auxiliaryData?.byteLength ?? 0;
    const template = basisBytes ? allocate(basisBytes) : 0;
    const auxiliary = auxiliaryBytes ? allocate(auxiliaryBytes) : 0;
    const freqsPtr = allocate(modeCount * 8);
    const dispPtr = allocate(modeCount * dim * 8);

    module.HEAP32.set(job.numbers, numbers / 4);
    module.HEAPF64.set(job.coordinates, xyz / 8);
    if (template) module.HEAPF64.set(job.basisData, template / 8);
    if (auxiliary) module.HEAPF64.set(job.auxiliaryData, auxiliary / 8);
    const freqs = new Float64Array(modeCount);
    const disps = new Float64Array(modeCount * dim);
    for (let m = 0; m < modeCount; ++m) {
      freqs[m] = modes[m].frequencyCm1;
      disps.set(modes[m].displacements, m * dim);
    }
    module.HEAPF64.set(freqs, freqsPtr / 8);
    module.HEAPF64.set(disps, dispPtr / 8);

    const solvationConfig = job.solvation;
    if (typeof module._gqc_web_set_solvation === "function") {
      if (solvationConfig?.active && Number.isFinite(solvationConfig.dielectric) && solvationConfig.dielectric > 1.0) {
        const solventName = string(typeof solvationConfig.id === "string" && solvationConfig.id ? solvationConfig.id : "custom");
        module._gqc_web_set_solvation(solvationConfig.dielectric, solventName);
      } else {
        module._gqc_web_set_solvation(1.0, 0);
      }
    }

    const status = module._gqc_web_run_raman(
      numbers, xyz, count, job.charge, job.multiplicity, method, basis, grid,
      template, job.basisData?.length ?? 0, auxiliary, job.auxiliaryData?.length ?? 0,
      freqsPtr, dispPtr, modeCount,
    );
    if (status) throw new Error(module.UTF8ToString(module._gqc_web_last_error()));
    const parsed = JSON.parse(module.UTF8ToString(module._gqc_web_last_diagnostics()));
    return {...parsed, wasmSeconds: (performance.now() - started) / 1000};
  } finally {
    if (typeof module._gqc_web_set_solvation === "function") module._gqc_web_set_solvation(1.0, 0);
    for (const pointer of pointers.reverse()) module._free(pointer);
  }
}

/** Compute exact Mayer and Wiberg (Lowdin orthogonalized) bond orders & atomic valences. */
export function runBondOrders(module) {
  if (typeof module._gqc_web_bond_orders !== "function") {
    throw new Error("Bond-order analysis is unavailable in this WASM build.");
  }
  if (module._gqc_web_bond_orders()) {
    throw new Error(module.UTF8ToString(module._gqc_web_last_error()));
  }
  return JSON.parse(module.UTF8ToString(module._gqc_web_last_diagnostics()));
}

/** Compute Hirshfeld, ADCH (exact dipole-preserving), CHELPG, and RESP atomic charges. */
export function runAdvancedCharges(module) {
  if (typeof module._gqc_web_advanced_charges !== "function") {
    throw new Error("Advanced atomic charge analysis is unavailable in this WASM build.");
  }
  if (module._gqc_web_advanced_charges()) {
    throw new Error(module.UTF8ToString(module._gqc_web_last_error()));
  }
  return JSON.parse(module.UTF8ToString(module._gqc_web_last_diagnostics()));
}

/** Run QTAIM electron-density topology analysis (BCP/RCP, local energies, Espinosa E_HB, bond paths). */
export function runQtaim(module) {
  if (typeof module._gqc_web_qtaim !== "function") {
    throw new Error("QTAIM topology analysis is unavailable in this WASM build.");
  }
  if (module._gqc_web_qtaim()) {
    throw new Error(module.UTF8ToString(module._gqc_web_last_error()));
  }
  return JSON.parse(module.UTF8ToString(module._gqc_web_last_diagnostics()));
}

/** Sample 3D IGMH (Independent Gradient Model based on Hirshfeld partition) on a z-fastest Å grid. */
export function sampleIgmh(module, fragAFlags, {origin, step, sizes}) {
  const angstromPerBohr = .529177210903;
  if (typeof module._gqc_web_igmh !== "function") {
    throw new Error("IGMH analysis is unavailable in this WASM build.");
  }
  const [nx, ny, nz] = sizes;
  const count = nx * ny * nz;
  const atomCount = fragAFlags?.length ?? 0;
  if (!atomCount || sizes.length !== 3 || Math.min(nx, ny, nz) < 2 || Math.max(nx, ny, nz) > 96 ||
      count > 512000) {
    throw new Error("Invalid IGMH fragment flags or grid dimensions.");
  }
  const flagsPtr = module._malloc(atomCount * 4);
  const originPtr = module._malloc(3 * 8);
  const stepPtr = module._malloc(3 * 8);
  const dgPtr = module._malloc(count * 8);
  const signPtr = module._malloc(count * 8);
  if (!flagsPtr || !originPtr || !stepPtr || !dgPtr || !signPtr) {
    if (signPtr) module._free(signPtr);
    if (dgPtr) module._free(dgPtr);
    if (stepPtr) module._free(stepPtr);
    if (originPtr) module._free(originPtr);
    if (flagsPtr) module._free(flagsPtr);
    throw new Error("WASM memory limit reached.");
  }
  try {
    module.HEAP32.set(fragAFlags, flagsPtr / 4);
    module.HEAPF64.set(origin.map(val => val / angstromPerBohr), originPtr / 8);
    module.HEAPF64.set(step.map(val => val / angstromPerBohr), stepPtr / 8);
    if (module._gqc_web_igmh(flagsPtr, atomCount, originPtr, stepPtr, nx, ny, nz, dgPtr, signPtr)) {
      throw new Error(module.UTF8ToString(module._gqc_web_last_error()));
    }
    const stats = JSON.parse(module.UTF8ToString(module._gqc_web_last_diagnostics()));
    return {
      origin,
      step,
      sizes,
      dgInter: module.HEAPF64.slice(dgPtr / 8, dgPtr / 8 + count),
      signLambda2Rho: module.HEAPF64.slice(signPtr / 8, signPtr / 8 + count),
      stats,
    };
  } finally {
    module._free(signPtr);
    module._free(dgPtr);
    module._free(stepPtr);
    module._free(originPtr);
    module._free(flagsPtr);
  }
}

/** Run Conceptual DFT (CDFT) reactivity analysis in FMO mode (exact3State=false)
 * or exact 3-state finite-difference mode (exact3State=true, computing N+1 and N-1). */
export function runCdft(module, exact3State = false, job = null, energyNHa = 0) {
  if (typeof module._gqc_web_cdft !== "function") {
    throw new Error("CDFT reactivity analysis is unavailable in this WASM build.");
  }
  if (!exact3State) {
    if (module._gqc_web_cdft(0, 0, 0, 0, 0, 1, 0, 0, 3, 0, 0, 0, 0, 0)) {
      throw new Error(module.UTF8ToString(module._gqc_web_last_error()));
    }
    return JSON.parse(module.UTF8ToString(module._gqc_web_last_diagnostics()));
  }
  if (!job?.numbers?.length || !job?.coordinates?.length) {
    throw new Error("Exact 3-state CDFT requires the current molecule geometry and method.");
  }
  const pointers = [];
  const allocate = size => {
    const p = module._malloc(size);
    if (!p) throw new Error("WASM memory limit reached.");
    pointers.push(p);
    return p;
  };
  const writeStr = val => {
    const bytes = encoder.encode((val ?? "") + "\0");
    const p = allocate(bytes.length);
    module.HEAPU8.set(bytes, p);
    return p;
  };
  try {
    const count = job.numbers.length;
    const numbers = allocate(count * 4);
    const xyz = allocate(count * 3 * 8);
    const method = writeStr(job.method);
    const basis = writeStr(job.basis);
    module.HEAP32.set(job.numbers, numbers / 4);
    module.HEAPF64.set(job.coordinates, xyz / 8);
    const basisData = job.basisData;
    const basisPtr = basisData?.byteLength ? allocate(basisData.byteLength) : 0;
    if (basisPtr) module.HEAPF64.set(basisData, basisPtr / 8);
    const auxData = job.auxiliaryData;
    const auxPtr = auxData?.byteLength ? allocate(auxData.byteLength) : 0;
    if (auxPtr) module.HEAPF64.set(auxData, auxPtr / 8);
    const grid = job.grid ?? 3;
    const solvationConfig = job.solvation;
    if (typeof module._gqc_web_set_solvation === "function") {
      if (solvationConfig?.active && Number.isFinite(solvationConfig.dielectric) && solvationConfig.dielectric > 1.0) {
        const solventName = writeStr(typeof solvationConfig.id === "string" && solvationConfig.id ? solvationConfig.id : "custom");
        module._gqc_web_set_solvation(solvationConfig.dielectric, solventName);
      } else {
        module._gqc_web_set_solvation(1.0, 0);
      }
    }
    // Reset spin_mode_config so a prior broken-symmetry or restricted-open run
    // does not leak into 3-state CDFT cation/anion SCF evaluations.
    if (typeof module._gqc_web_set_spin_mode === "function") {
      module._gqc_web_set_spin_mode(0, 0);
    }
    if (module._gqc_web_cdft(
      1, numbers, xyz, count, job.charge ?? 0, job.multiplicity ?? 1, method, basis, grid,
      basisPtr, basisData?.length ?? 0, auxPtr, auxData?.length ?? 0, energyNHa,
    )) {
      throw new Error(module.UTF8ToString(module._gqc_web_last_error()));
    }
    return JSON.parse(module.UTF8ToString(module._gqc_web_last_diagnostics()));
  } finally {
    if (typeof module._gqc_web_set_spin_mode === "function") module._gqc_web_set_spin_mode(0, 0);
    if (typeof module._gqc_web_set_solvation === "function") module._gqc_web_set_solvation(1.0, 0);
    for (const p of pointers.reverse()) module._free(p);
  }
}

/** Sample 3D Dual Descriptor Delta_f(r) on a z-fastest Å grid. */
export function sampleDualDescriptor(module, {numbers, coordinates}, use3State = false,
    {origin, step, sizes} = orbitalGrid(coordinates)) {
  const angstromPerBohr = .529177210903;
  if (typeof module._gqc_web_sample_dual_descriptor !== "function") {
    throw new Error("3D Dual Descriptor sampling is unavailable in this WASM build.");
  }
  const count = sizes.reduce((p, s) => p * s, 1);
  if (sizes.length !== 3 || sizes.some(s => !Number.isInteger(s) || s < 2 || s > 64)) {
    throw new Error("Invalid Dual Descriptor grid dimensions.");
  }
  const grid = module._malloc(4 * 8);
  if (!grid) throw new Error("WASM memory limit reached.");
  let output;
  try {
    output = module._malloc(count * 8);
    if (!output) throw new Error("WASM memory limit reached.");
    module.HEAPF64.set([...origin, step].map(v => v / angstromPerBohr), grid / 8);
    if (module._gqc_web_sample_dual_descriptor(use3State ? 1 : 0, ...sizes, grid, output, count)) {
      throw new Error(module.UTF8ToString(module._gqc_web_last_error()));
    }
    const values = module.HEAPF64.slice(output / 8, output / 8 + count);
    let minimum = Infinity, maximum = -Infinity;
    for (const v of values) {
      if (v < minimum) minimum = v;
      if (v > maximum) maximum = v;
    }
    return {
      numbers,
      coordinates,
      origin,
      sizes,
      axes: [[step, 0, 0], [0, step, 0], [0, 0, step]],
      values,
      minimum,
      maximum,
      use3State: Boolean(use3State),
    };
  } finally {
    if (output) module._free(output);
    module._free(grid);
  }
}

/** Run Seeger-Pople orbital stability analysis (RHF internal/external or UHF internal)
 * on the last converged wavefunction in WASM. */
export function checkWavefunctionStability(module) {
  if (typeof module._gqc_web_check_stability !== "function") {
    throw new Error("Wavefunction stability analysis is unavailable in this WASM build.");
  }
  const raw = module.UTF8ToString(module._gqc_web_check_stability());
  const parsed = JSON.parse(raw);
  if (parsed?.error) throw new Error(parsed.error);
  return parsed;
}
