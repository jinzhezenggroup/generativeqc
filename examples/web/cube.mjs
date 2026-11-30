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
      axisRows.some(axis => axis.length !== 4 || !axis.every(Number.isFinite) ||
        Math.sign(axis[0]) !== Math.sign(axisRows[0][0])) ||
      sizes.some(size => !Number.isInteger(size) || size < 2) || gridCount > limit) {
    throw new Error("Cube 不受支持：需要单字段和最多 35 万个网格点。");
  }
  const unit = axisRows[0][0] < 0 ? 1 : angstromPerBohr;
  const origin = originRaw.slice(0, 3).map(value => value * unit);
  const axes = axisRows.map(axis => axis.slice(1).map(value => value * unit));
  const numbers = [], coordinates = [];
  for (let atom = 0; atom < atomCount; ++atom) {
    const [number, , ...point] = row(6 + atom);
    if (!Number.isInteger(number) || !elements[number] || point.length !== 3 || !point.every(Number.isFinite)) {
      throw new Error("Cube 的原子记录无效。");
    }
    numbers.push(number); coordinates.push(...point.map(value => value * unit));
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

/** Sample signed isosurface edge crossings; the renderer shows a point preview, not a mesh. */
export function surfacePoints(cube, isovalue) {
  const [nx, ny, nz] = cube.sizes;
  const strides = [ny * nz, nz, 1];
  const points = [];
  for (let index = 0; index < cube.values.length; ++index) {
    const grid = [Math.floor(index / strides[0]), Math.floor(index / nz) % ny, index % nz];
    const first = cube.values[index];
    for (let direction = 0; direction < 3; ++direction) {
      if (grid[direction] === [nx, ny, nz][direction] - 1) continue;
      const second = cube.values[index + strides[direction]];
      for (const sign of (cube.minimum < 0 ? [1, -1] : [1])) {
        const value = isovalue * sign;
        if ((first < value) === (second < value)) continue;
        const fraction = (value - first) / (second - first);
        for (let axis = 0; axis < 3; ++axis) {
          points.push(cube.origin[axis] + grid[0] * cube.axes[0][axis] + grid[1] * cube.axes[1][axis] +
            grid[2] * cube.axes[2][axis] + fraction * cube.axes[direction][axis]);
        }
        points.push(sign);
      }
    }
  }
  const stride = Math.max(1, Math.ceil(points.length / (4 * 8000)));
  if (stride === 1) return new Float32Array(points);
  const result = new Float32Array(Math.ceil(points.length / (4 * stride)) * 4);
  for (let source = 0, target = 0; source < points.length; source += 4 * stride, target += 4) {
    result.set(points.slice(source, source + 4), target);
  }
  return result;
}
