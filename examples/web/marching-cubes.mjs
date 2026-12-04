/** Crack-free 6-tetrahedra Kuhn decomposition isosurface extractor with
 * interpolated central-difference field gradients for smooth WebGL2 shading. */

// Six face-consistent tetrahedra sharing the (0,0,0)->(1,1,1) diagonal.
const tetrahedra = [
  [0, 4, 6, 7],
  [0, 4, 5, 7],
  [0, 2, 6, 7],
  [0, 2, 3, 7],
  [0, 1, 5, 7],
  [0, 1, 3, 7],
];

class MeshBuilder {
  constructor(initialFloats = 24576) {
    this.positions = new Float32Array(initialFloats);
    this.normals = new Float32Array(initialFloats);
    this.length = 0;
  }

  ensure(extraFloats) {
    if (this.length + extraFloats <= this.positions.length) return;
    let next = this.positions.length * 2;
    while (next < this.length + extraFloats) next *= 2;
    const p = new Float32Array(next);
    p.set(this.positions.subarray(0, this.length));
    this.positions = p;
    const n = new Float32Array(next);
    n.set(this.normals.subarray(0, this.length));
    this.normals = n;
  }

  /** Push one outward-oriented triangle using averaged vertex normals to fix winding. */
  pushTriangle(a, b, c) {
    const ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2];
    const vx = c[0] - a[0], vy = c[1] - a[1], vz = c[2] - a[2];
    const fx = uy * vz - uz * vy;
    const fy = uz * vx - ux * vz;
    const fz = ux * vy - uy * vx;
    const nx = a[3] + b[3] + c[3];
    const ny = a[4] + b[4] + c[4];
    const nz = a[5] + b[5] + c[5];
    const flip = fx * nx + fy * ny + fz * nz < 0;
    const v1 = flip ? c : b;
    const v2 = flip ? b : c;
    this.ensure(9);
    const o = this.length;
    this.positions[o] = a[0]; this.positions[o + 1] = a[1]; this.positions[o + 2] = a[2];
    this.positions[o + 3] = v1[0]; this.positions[o + 4] = v1[1]; this.positions[o + 5] = v1[2];
    this.positions[o + 6] = v2[0]; this.positions[o + 7] = v2[1]; this.positions[o + 8] = v2[2];
    this.normals[o] = a[3]; this.normals[o + 1] = a[4]; this.normals[o + 2] = a[5];
    this.normals[o + 3] = v1[3]; this.normals[o + 4] = v1[4]; this.normals[o + 5] = v1[5];
    this.normals[o + 6] = v2[3]; this.normals[o + 7] = v2[4]; this.normals[o + 8] = v2[5];
    this.length = o + 9;
  }

  finish() {
    return {
      positions: this.positions.subarray(0, this.length),
      normals: this.normals.subarray(0, this.length),
      vertexCount: this.length / 3,
    };
  }
}

/** Extract smooth positive and negative isosurface meshes in Å coordinates. */
export function extractIsosurface(cube, isovalue) {
  const [nx, ny, nz] = cube.sizes;
  const strideX = ny * nz, strideY = nz;
  const values = cube.values;
  const [ox, oy, oz] = cube.origin;
  const [[ax0, ay0, az0], [ax1, ay1, az1], [ax2, ay2, az2]] = cube.axes;

  // Invert the 3x3 axis Jacobian (transpose) so world-space gradient works on skewed Cubes too.
  const c00 = ay1 * az2 - az1 * ay2, c01 = az1 * ax2 - ax1 * az2, c02 = ax1 * ay2 - ay1 * ax2;
  const c10 = az0 * ay2 - ay0 * az2, c11 = ax0 * az2 - az0 * ax2, c12 = ay0 * ax2 - ax0 * ay2;
  const c20 = ay0 * az1 - az0 * ay1, c21 = az0 * ax1 - ax0 * az1, c22 = ax0 * ay1 - ay0 * ax1;
  const det = ax0 * c00 + ay0 * c01 + az0 * c02;
  const invDet = Math.abs(det) > 1e-24 ? 1 / det : 1;
  const j00 = c00 * invDet, j01 = c10 * invDet, j02 = c20 * invDet;
  const j10 = c01 * invDet, j11 = c11 * invDet, j12 = c21 * invDet;
  const j20 = c02 * invDet, j21 = c12 * invDet, j22 = c22 * invDet;

  const gradAt = (ix, iy, iz, out) => {
    const base = ix * strideX + iy * strideY + iz;
    const gx = ix === 0 ? values[base + strideX] - values[base]
      : ix === nx - 1 ? values[base] - values[base - strideX]
        : 0.5 * (values[base + strideX] - values[base - strideX]);
    const gy = iy === 0 ? values[base + strideY] - values[base]
      : iy === ny - 1 ? values[base] - values[base - strideY]
        : 0.5 * (values[base + strideY] - values[base - strideY]);
    const gz = iz === 0 ? values[base + 1] - values[base]
      : iz === nz - 1 ? values[base] - values[base - 1]
        : 0.5 * (values[base + 1] - values[base - 1]);
    out[0] = j00 * gx + j01 * gy + j02 * gz;
    out[1] = j10 * gx + j11 * gy + j12 * gz;
    out[2] = j20 * gx + j21 * gy + j22 * gz;
  };

  const positive = new MeshBuilder();
  const negative = cube.minimum < 0 ? new MeshBuilder() : null;
  const corners = Array.from({length: 8}, () => new Float64Array(7)); // x,y,z,gx,gy,gz,val
  const tmpGrad = new Float64Array(3);
  const inside = new Int32Array(4);
  const outside = new Int32Array(4);

  const interp = (aIdx, bIdx, level, normalSign) => {
    const a = corners[aIdx], b = corners[bIdx];
    const denom = b[6] - a[6];
    const t = Math.abs(denom) > 1e-30 ? Math.max(0, Math.min(1, (level - a[6]) / denom)) : 0.5;
    const x = a[0] + t * (b[0] - a[0]);
    const y = a[1] + t * (b[1] - a[1]);
    const z = a[2] + t * (b[2] - a[2]);
    // Outward normal points down the scalar magnitude (-sign * grad(psi)).
    let nxVal = (a[3] + t * (b[3] - a[3])) * normalSign;
    let nyVal = (a[4] + t * (b[4] - a[4])) * normalSign;
    let nzVal = (a[5] + t * (b[5] - a[5])) * normalSign;
    const len = Math.hypot(nxVal, nyVal, nzVal);
    if (len > 1e-20) { nxVal /= len; nyVal /= len; nzVal /= len; }
    else { nxVal = 0; nyVal = 0; nzVal = 1; }
    return [x, y, z, nxVal, nyVal, nzVal];
  };

  const extractLevel = (builder, level, sign) => {
    // sign = +1 means inside is val >= level (normal points along -grad);
    // sign = -1 means inside is val <= -level (normal points along +grad).
    const normalSign = -sign;
    for (let t = 0; t < 6; ++t) {
      const tet = tetrahedra[t];
      let inCount = 0, outCount = 0;
      for (let k = 0; k < 4; ++k) {
        const idx = tet[k];
        const isIn = sign > 0 ? corners[idx][6] >= level : corners[idx][6] <= level;
        if (isIn) inside[inCount++] = idx;
        else outside[outCount++] = idx;
      }
      if (inCount === 0 || inCount === 4) continue;
      if (inCount === 1) {
        const i0 = inside[0];
        builder.pushTriangle(
          interp(i0, outside[0], level, normalSign),
          interp(i0, outside[1], level, normalSign),
          interp(i0, outside[2], level, normalSign),
        );
      } else if (inCount === 3) {
        const o0 = outside[0];
        builder.pushTriangle(
          interp(inside[0], o0, level, normalSign),
          interp(inside[1], o0, level, normalSign),
          interp(inside[2], o0, level, normalSign),
        );
      } else {
        const i0 = inside[0], i1 = inside[1], o0 = outside[0], o1 = outside[1];
        const p00 = interp(i0, o0, level, normalSign);
        const p01 = interp(i0, o1, level, normalSign);
        const p10 = interp(i1, o0, level, normalSign);
        const p11 = interp(i1, o1, level, normalSign);
        builder.pushTriangle(p00, p01, p11);
        builder.pushTriangle(p00, p11, p10);
      }
    }
  };

  for (let ix = 0; ix < nx - 1; ++ix) {
    for (let iy = 0; iy < ny - 1; ++iy) {
      const baseXY = ix * strideX + iy * strideY;
      for (let iz = 0; iz < nz - 1; ++iz) {
        const i000 = baseXY + iz;
        const v0 = values[i000], v1 = values[i000 + 1];
        const v2 = values[i000 + strideY], v3 = values[i000 + strideY + 1];
        const v4 = values[i000 + strideX], v5 = values[i000 + strideX + 1];
        const v6 = values[i000 + strideX + strideY], v7 = values[i000 + strideX + strideY + 1];
        const minV = Math.min(v0, v1, v2, v3, v4, v5, v6, v7);
        const maxV = Math.max(v0, v1, v2, v3, v4, v5, v6, v7);
        const crossPos = minV < isovalue && maxV >= isovalue;
        const crossNeg = negative !== null && minV <= -isovalue && maxV > -isovalue;
        if (!crossPos && !crossNeg) continue;
        for (let c = 0; c < 8; ++c) {
          const dx = (c >> 2) & 1, dy = (c >> 1) & 1, dz = c & 1;
          const cx = ix + dx, cy = iy + dy, cz = iz + dz;
          const corner = corners[c];
          corner[0] = ox + cx * ax0 + cy * ax1 + cz * ax2;
          corner[1] = oy + cx * ay0 + cy * ay1 + cz * ay2;
          corner[2] = oz + cx * az0 + cy * az1 + cz * az2;
          gradAt(cx, cy, cz, tmpGrad);
          corner[3] = tmpGrad[0]; corner[4] = tmpGrad[1]; corner[5] = tmpGrad[2];
          corner[6] = values[cx * strideX + cy * strideY + cz];
        }
        if (crossPos) extractLevel(positive, isovalue, 1);
        if (crossNeg) extractLevel(negative, -isovalue, -1);
      }
    }
  }

  return {
    positive: positive.finish(),
    negative: negative ? negative.finish() : {positions: new Float32Array(0), normals: new Float32Array(0), vertexCount: 0},
  };
}
