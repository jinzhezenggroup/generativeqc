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
  if (!count || basisBytes + auxiliaryBytes + count * 4 + (job.optimize ? 3 : 2) * vectorBytes >= 536870912 || job.coordinates.length !== count * 3 ||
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
    const output = allocate(vectorBytes * (job.optimize ? 2 : 1));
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
    const args = [numbers, xyz, count, job.charge, job.multiplicity, method, basis, grid,
      template, basisData?.length ?? 0, auxiliary, job.auxiliaryData?.length ?? 0];
    const status = job.optimize ? module._gqc_web_optimize(...args, summary, output)
      : module._gqc_web_run(...args, Number(job.withForces), summary, output);
    if (status) throw new Error(module.UTF8ToString(module._gqc_web_last_error()));
    const [energy, iterations, residual] = module.HEAPF64.slice(summary / 8, summary / 8 + 3);
    const array = (offset = 0) => Array.from(module.HEAPF64.slice(output / 8 + offset, output / 8 + offset + count * 3));
    const {orbitals, properties, ...diagnostics} = JSON.parse(module.UTF8ToString(module._gqc_web_last_diagnostics()));
    const result = {energy, iterations, residual, optimized: job.optimize,
      coordinates: job.optimize ? array() : job.coordinates,
      forces: job.optimize ? array(count * 3) : job.withForces ? array() : null, diagnostics, orbitals, properties};
    if (job.vibrationTemperature !== undefined) {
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
