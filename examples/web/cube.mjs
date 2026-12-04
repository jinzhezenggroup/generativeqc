import {elements} from "./molecule.mjs";

const angstromPerBohr = .529177210903;
const limit = 350000;

/** Write one real-valued orbital in the Cube convention: Bohr and z fastest. */
export function writeOrbitalCube(cube, label) {
  const coordinateRow = values => values.map(value => (value / angstromPerBohr).toExponential(13)).join(" ");
  const lines = ["GenerativeQC WASM FP64 - canonical molecular orbital", label.replace(/[\r\n]/g, " "),
    `${cube.numbers.length} ${coordinateRow(cube.origin)}`,
    ...cube.axes.map((axis, index) => `${cube.sizes[index]} ${coordinateRow(axis)}`),
    ...cube.numbers.map((number, index) => `${number} ${number} ${coordinateRow(cube.coordinates.slice(index * 3, index * 3 + 3))}`)];
  for (let index = 0; index < cube.values.length; index += 6) {
    lines.push(Array.from(cube.values.subarray(index, index + 6), value => value.toExponential(13)).join(" "));
  }
  return lines.join("\n") + "\n";
}

/** Analytic hydrogen 2p_z shape (arbitrary units), not an output of a QC job. */
export function exampleOrbital() {
  const size = 36, spacing = .19, start = -(size - 1) * spacing / 2;
  const values = new Float32Array(size ** 3);
  let maximum = 0;
  for (let index = 0; index < values.length; index++) {
    const x = start + Math.floor(index / size ** 2) * spacing;
    const y = start + (Math.floor(index / size) % size) * spacing;
    const z = start + (index % size) * spacing;
    values[index] = z * Math.exp(-Math.hypot(x, y, z) / (2 * angstromPerBohr));
    maximum = Math.max(maximum, values[index]);
  }
  return {numbers: [1], coordinates: [0, 0, 0], origin: [start, start, start],
    axes: [[spacing, 0, 0], [0, spacing, 0], [0, 0, spacing]], sizes: [size, size, size],
    values, maximum, minimum: -maximum};
}

/** Load an orthogonal or skewed single-field Cube; coordinates are returned in Å. */
export function parseCube(text) {
  const lines = text.trimEnd().split(/\r?\n/);
  const row = index => (lines[index] ?? "").trim().split(/\s+/).map(value => Number(value.replace(/[dD]/, "E")));
  const [signedAtoms, ...originRaw] = row(2);
  const atomCount = Math.abs(signedAtoms);
  const axisRows = [row(3), row(4), row(5)];
  const sizes = axisRows.map(axis => Math.abs(axis[0]));
  const gridCount = sizes.reduce((product, size) => product * size, 1);
  if (!Number.isInteger(atomCount) || atomCount < 1 || atomCount > lines.length - 7 || originRaw.length < 3 ||
      originRaw.some(value => !Number.isFinite(value)) || (originRaw[3] ?? 1) !== 1 ||
      axisRows.some(axis => axis.length !== 4 || !axis.every(Number.isFinite)) ||
      sizes.some(size => !Number.isInteger(size) || size < 2) || gridCount > limit) {
    throw new Error("Cube 不受支持：需要单字段和最多 35 万个网格点。");
  }
  const allNegativeAxes = axisRows.every(axis => axis[0] < 0);
  const coordUnit = allNegativeAxes ? 1 : angstromPerBohr;
  const origin = originRaw.slice(0, 3).map(value => value * coordUnit);
  const axes = axisRows.map(axis => {
    const axisUnit = axis[0] < 0 ? 1 : angstromPerBohr;
    return axis.slice(1).map(value => value * axisUnit);
  });
  const numbers = [], coordinates = [];
  for (let atom = 0; atom < atomCount; ++atom) {
    const [number, , ...point] = row(6 + atom);
    if (!Number.isInteger(number) || !elements[number] || point.length !== 3 || !point.every(Number.isFinite)) {
      throw new Error("Cube 的原子记录无效。");
    }
    numbers.push(number); coordinates.push(...point.map(value => value * coordUnit));
  }
  let cursor = 6 + atomCount;
  if (signedAtoms < 0 && (row(cursor++).length !== 2 || row(cursor - 1)[0] !== 1)) {
    throw new Error("只支持单轨道 Cube。");
  }
  const data = lines.slice(cursor).join(" ").trim().split(/\s+/);
  if (data.length !== gridCount) throw new Error("Cube 网格尺寸和数据长度不符。");
  const values = Float32Array.from(data, value => Number(value.replace(/[dD]/, "E")));
  let maximum = 0, minimum = 0;
  for (const value of values) {
    if (!Number.isFinite(value)) throw new Error("Cube 包含无效数值。");
    maximum = Math.max(maximum, value); minimum = Math.min(minimum, value);
  }
  if (maximum === 0 && minimum === 0) throw new Error("Cube 标量场全为零。");
  return {numbers, coordinates, origin, axes, sizes, values, maximum, minimum};
}

/** Sample signed isosurface edge crossings without per-voxel allocations or scan-stride banding. */
export function surfacePoints(cube, isovalue) {
  const [nx, ny, nz] = cube.sizes;
  const strideX = ny * nz, strideY = nz;
  const [ox, oy, oz] = cube.origin;
  const [[ax0, ay0, az0], [ax1, ay1, az1], [ax2, ay2, az2]] = cube.axes;
  const values = cube.values;
  const hasNegative = cube.minimum < 0;
  const maxPoints = 8000;
  const points = [];
  const emit = (bx, by, bz, dx, dy, dz, first, second) => {
    if ((first < isovalue) !== (second < isovalue)) {
      const f = (isovalue - first) / (second - first);
      points.push(bx + f * dx, by + f * dy, bz + f * dz, 1);
    }
    if (hasNegative && (first < -isovalue) !== (second < -isovalue)) {
      const f = (-isovalue - first) / (second - first);
      points.push(bx + f * dx, by + f * dy, bz + f * dz, -1);
    }
  };
  let index = 0;
  for (let ix = 0; ix < nx; ++ix) {
    const x0 = ox + ix * ax0, y0 = oy + ix * ay0, z0 = oz + ix * az0;
    for (let iy = 0; iy < ny; ++iy) {
      const x1 = x0 + iy * ax1, y1 = y0 + iy * ay1, z1 = z0 + iy * az1;
      for (let iz = 0; iz < nz; ++iz, ++index) {
        const first = values[index];
        const bx = x1 + iz * ax2, by = y1 + iz * ay2, bz = z1 + iz * az2;
        if (ix + 1 < nx) emit(bx, by, bz, ax0, ay0, az0, first, values[index + strideX]);
        if (iy + 1 < ny) emit(bx, by, bz, ax1, ay1, az1, first, values[index + strideY]);
        if (iz + 1 < nz) emit(bx, by, bz, ax2, ay2, az2, first, values[index + 1]);
      }
    }
  }
  const totalPoints = points.length / 4;
  if (totalPoints <= maxPoints) return new Float32Array(points);
  // Uniform fractional sampling across the full crossing list avoids scan-order
  // striping and ensures every lobe keeps proportional point density.
  const result = new Float32Array(maxPoints * 4);
  for (let sample = 0; sample < maxPoints; ++sample) {
    const source = Math.floor((sample + 0.5) * totalPoints / maxPoints) * 4;
    const target = sample * 4;
    result[target] = points[source];
    result[target + 1] = points[source + 1];
    result[target + 2] = points[source + 2];
    result[target + 3] = points[source + 3];
  }
  return result;
}
