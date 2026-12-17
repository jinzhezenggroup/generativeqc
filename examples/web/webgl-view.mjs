/** Zero-dependency WebGL2 molecular & Marching-Tetrahedra orbital renderer.
 * Uses the exact same camera projection as moleculeView so mouse picking,
 * dragging, and 2D HiDPI element labels align pixel-for-pixel. */

function hexToRgb(hex) {
  const clean = hex.replace("#", "");
  const n = parseInt(clean, 16);
  return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
}

function compileShader(gl, type, source) {
  const shader = gl.createShader(type);
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(shader);
    gl.deleteShader(shader);
    throw new Error(`WebGL2 shader compile failed: ${log}`);
  }
  return shader;
}

function linkProgram(gl, vsSource, fsSource) {
  const vs = compileShader(gl, gl.VERTEX_SHADER, vsSource);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSource);
  const program = gl.createProgram();
  gl.attachShader(program, vs);
  gl.attachShader(program, fs);
  gl.linkProgram(program);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    const log = gl.getProgramInfoLog(program);
    gl.deleteProgram(program);
    throw new Error(`WebGL2 program link failed: ${log}`);
  }
  return program;
}

function buildSphere(latBands = 18, lonBands = 28) {
  const positions = [], normals = [], indices = [];
  for (let lat = 0; lat <= latBands; ++lat) {
    const theta = lat * Math.PI / latBands;
    const sinT = Math.sin(theta), cosT = Math.cos(theta);
    for (let lon = 0; lon <= lonBands; ++lon) {
      const phi = lon * 2 * Math.PI / lonBands;
      const x = Math.cos(phi) * sinT, y = cosT, z = Math.sin(phi) * sinT;
      positions.push(x, y, z);
      normals.push(x, y, z);
    }
  }
  for (let lat = 0; lat < latBands; ++lat) {
    for (let lon = 0; lon < lonBands; ++lon) {
      const a = lat * (lonBands + 1) + lon;
      const b = a + lonBands + 1;
      indices.push(a, a + 1, b, b, a + 1, b + 1);
    }
  }
  return {positions: new Float32Array(positions), normals: new Float32Array(normals), indices: new Uint16Array(indices)};
}

function buildCylinder(segments = 16) {
  const positions = [], normals = [], indices = [];
  for (let ring = 0; ring <= 1; ++ring) {
    const y = ring;
    for (let i = 0; i <= segments; ++i) {
      const phi = i * 2 * Math.PI / segments;
      const x = Math.cos(phi), z = Math.sin(phi);
      positions.push(x, y, z);
      normals.push(x, 0, z);
    }
  }
  for (let i = 0; i < segments; ++i) {
    const a = i, b = i + segments + 1;
    indices.push(a, b, a + 1, a + 1, b, b + 1);
  }
  return {positions: new Float32Array(positions), normals: new Float32Array(normals), indices: new Uint16Array(indices)};
}

function buildCone(segments = 16) {
  const positions = [], normals = [], indices = [];
  const slope = 1 / Math.hypot(1, 1);
  for (let i = 0; i <= segments; ++i) {
    const phi = i * 2 * Math.PI / segments;
    const x = Math.cos(phi), z = Math.sin(phi);
    positions.push(x, 0, z);
    normals.push(x * slope, slope, z * slope);
    positions.push(0, 1, 0);
    normals.push(x * slope, slope, z * slope);
  }
  for (let i = 0; i < segments; ++i) {
    const a = 2 * i;
    indices.push(a, a + 1, a + 2);
  }
  return {positions: new Float32Array(positions), normals: new Float32Array(normals), indices: new Uint16Array(indices)};
}

const commonCameraGlsl = `
uniform vec3 uCenter;
uniform float uExtent;
uniform float uUnit;
uniform vec2 uViewport;
uniform vec4 uAngles; // sinYaw, cosYaw, sinPitch, cosPitch

vec3 toView(vec3 p) {
  vec3 d = p - uCenter;
  float rx = d.x * uAngles.y + d.z * uAngles.x;
  float rz = d.z * uAngles.y - d.x * uAngles.x;
  float ry = d.y * uAngles.w - rz * uAngles.z;
  float z = d.y * uAngles.z + rz * uAngles.w;
  return vec3(rx, ry, z);
}

vec3 normalToView(vec3 n) {
  float rx = n.x * uAngles.y + n.z * uAngles.x;
  float rz = n.z * uAngles.y - n.x * uAngles.x;
  float ry = n.y * uAngles.w - rz * uAngles.z;
  float z = n.y * uAngles.z + rz * uAngles.w;
  return normalize(vec3(rx, ry, z));
}

vec4 projectView(vec3 v) {
  float denom = max(2.0, 6.0 - v.z / uExtent);
  float perspective = 6.0 / denom;
  float ndcX = (v.x * uUnit * perspective) / (0.5 * uViewport.x);
  float ndcY = (v.y * uUnit * perspective) / (0.5 * uViewport.y);
  // Map view z in [-6*extent, +4*extent] cleanly into clip depth [-1, +1] (larger z = closer -> smaller depth).
  float ndcZ = clamp(-v.z / (6.0 * uExtent), -0.98, 0.98);
  return vec4(ndcX, ndcY, ndcZ, 1.0);
}
`;

const solidVs = `#version 300 es
precision highp float;
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNorm;
layout(location=2) in vec3 aInstOrigin;
layout(location=3) in vec3 aInstAxis; // for spheres: (radius,0,0); for cylinders/cones: vector start->end
layout(location=4) in float aInstRadius; // >0 for cylinder/cone radius, <=0 for sphere
layout(location=5) in vec4 aInstColor; // rgb + highlight flag
${commonCameraGlsl}
out vec3 vNormal;
out vec3 vColor;
out float vHighlight;
void main() {
  vec3 worldPos;
  vec3 worldNorm;
  if (aInstRadius <= 0.0) {
    worldPos = aInstOrigin + aPos * aInstAxis.x;
    worldNorm = aNorm;
  } else {
    float len = length(aInstAxis);
    vec3 up = len > 1e-6 ? aInstAxis / len : vec3(0.0, 1.0, 0.0);
    vec3 ref = abs(up.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 right = normalize(cross(ref, up));
    vec3 forward = cross(up, right);
    worldPos = aInstOrigin + right * (aPos.x * aInstRadius) + up * (aPos.y * len) + forward * (aPos.z * aInstRadius);
    worldNorm = normalize(right * aNorm.x + up * aNorm.y + forward * aNorm.z);
  }
  vec3 v = toView(worldPos);
  gl_Position = projectView(v);
  vNormal = normalToView(worldNorm);
  vColor = aInstColor.rgb;
  vHighlight = aInstColor.a;
}
`;

const solidFs = `#version 300 es
precision highp float;
in vec3 vNormal;
in vec3 vColor;
in float vHighlight;
out vec4 fragColor;
void main() {
  vec3 n = normalize(vNormal);
  vec3 light1 = normalize(vec3(-0.45, 0.65, 0.85));
  vec3 light2 = normalize(vec3(0.6, -0.3, 0.5));
  vec3 viewDir = vec3(0.0, 0.0, 1.0);
  float diff1 = max(dot(n, light1), 0.0);
  float diff2 = max(dot(n, light2), 0.0) * 0.25;
  vec3 halfVec = normalize(light1 + viewDir);
  float spec = pow(max(dot(n, halfVec), 0.0), 36.0) * 0.42;
  float rim = pow(1.0 - max(dot(n, viewDir), 0.0), 2.5);
  vec3 lit = vColor * (0.30 + 0.72 * diff1 + diff2) + vec3(spec) + vec3(0.08, 0.14, 0.12) * rim;
  if (vHighlight > 0.5 && rim > 0.25) {
    lit = mix(lit, vec3(0.95, 0.83, 0.44), clamp(rim * 1.4, 0.0, 1.0));
  }
  fragColor = vec4(clamp(lit, 0.0, 1.0), 1.0);
}
`;

const meshVs = `#version 300 es
precision highp float;
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNorm;
layout(location=2) in vec3 aVertColor;
${commonCameraGlsl}
out vec3 vNormal;
out vec3 vVertColor;
void main() {
  vec3 v = toView(aPos);
  gl_Position = projectView(v);
  vNormal = normalToView(aNorm);
  vVertColor = aVertColor;
}
`;

const meshFs = `#version 300 es
precision highp float;
in vec3 vNormal;
in vec3 vVertColor;
uniform vec4 uMeshColor;
uniform float uUseVertColor;
out vec4 fragColor;
void main() {
  vec3 n = normalize(gl_FrontFacing ? vNormal : -vNormal);
  vec3 light1 = normalize(vec3(-0.4, 0.65, 0.85));
  vec3 light2 = normalize(vec3(0.55, -0.4, 0.5));
  vec3 viewDir = vec3(0.0, 0.0, 1.0);
  float diff = max(dot(n, light1), 0.0) * 0.68 + max(dot(n, light2), 0.0) * 0.22;
  vec3 halfVec = normalize(light1 + viewDir);
  float spec = pow(max(dot(n, halfVec), 0.0), 42.0) * 0.35;
  float fresnel = pow(1.0 - max(dot(n, viewDir), 0.0), 2.0);
  vec3 baseRgb = mix(uMeshColor.rgb, vVertColor, uUseVertColor);
  vec3 rgb = baseRgb * (0.34 + diff) + vec3(spec) + baseRgb * (0.28 * fresnel);
  float alpha = clamp(uMeshColor.a * (0.72 + 0.45 * fresnel), 0.22, 0.92);
  fragColor = vec4(clamp(rgb, 0.0, 1.0), alpha);
}
`;

/** Try to initialize a WebGL2 renderer; returns null cleanly if unsupported. */
export function createWebGLRenderer() {
  if (typeof document === "undefined") return null;
  const canvas = document.createElement("canvas");
  let gl;
  try {
    gl = canvas.getContext("webgl2", {antialias: true, alpha: true, premultipliedAlpha: false, preserveDrawingBuffer: true});
  } catch {
    return null;
  }
  if (!gl) return null;

  let solidProg, meshProg;
  try {
    solidProg = linkProgram(gl, solidVs, solidFs);
    meshProg = linkProgram(gl, meshVs, meshFs);
  } catch {
    return null;
  }

  const createShapeVao = shape => {
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const posBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, posBuf);
    gl.bufferData(gl.ARRAY_BUFFER, shape.positions, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);

    const normBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, normBuf);
    gl.bufferData(gl.ARRAY_BUFFER, shape.normals, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 0, 0);

    const instBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, instBuf);
    const stride = 11 * 4;
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 3, gl.FLOAT, false, stride, 0);
    gl.vertexAttribDivisor(2, 1);
    gl.enableVertexAttribArray(3);
    gl.vertexAttribPointer(3, 3, gl.FLOAT, false, stride, 12);
    gl.vertexAttribDivisor(3, 1);
    gl.enableVertexAttribArray(4);
    gl.vertexAttribPointer(4, 1, gl.FLOAT, false, stride, 24);
    gl.vertexAttribDivisor(4, 1);
    gl.enableVertexAttribArray(5);
    gl.vertexAttribPointer(5, 4, gl.FLOAT, false, stride, 28);
    gl.vertexAttribDivisor(5, 1);

    const idxBuf = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, idxBuf);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, shape.indices, gl.STATIC_DRAW);
    gl.bindVertexArray(null);
    return {vao, instBuf, indexCount: shape.indices.length};
  };

  const sphere = createShapeVao(buildSphere());
  const cylinder = createShapeVao(buildCylinder());
  const cone = createShapeVao(buildCone());

  const createMeshVao = () => {
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const posBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, posBuf);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    const normBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, normBuf);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 0, 0);
    const colorBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, colorBuf);
    gl.vertexAttribPointer(2, 3, gl.FLOAT, false, 0, 0);
    gl.disableVertexAttribArray(2);
    gl.bindVertexArray(null);
    return {vao, posBuf, normBuf, colorBuf, vertexCount: 0, hasColors: false};
  };

  const posLobe = createMeshVao();
  const negLobe = createMeshVao();
  let uploadedMeshRef = null;

  const solidLoc = {
    center: gl.getUniformLocation(solidProg, "uCenter"),
    extent: gl.getUniformLocation(solidProg, "uExtent"),
    unit: gl.getUniformLocation(solidProg, "uUnit"),
    viewport: gl.getUniformLocation(solidProg, "uViewport"),
    angles: gl.getUniformLocation(solidProg, "uAngles"),
  };
  const meshLoc = {
    center: gl.getUniformLocation(meshProg, "uCenter"),
    extent: gl.getUniformLocation(meshProg, "uExtent"),
    unit: gl.getUniformLocation(meshProg, "uUnit"),
    viewport: gl.getUniformLocation(meshProg, "uViewport"),
    angles: gl.getUniformLocation(meshProg, "uAngles"),
    color: gl.getUniformLocation(meshProg, "uMeshColor"),
    useVertColor: gl.getUniformLocation(meshProg, "uUseVertColor"),
  };

  const uploadLobe = (target, lobe) => {
    target.vertexCount = lobe?.vertexCount ?? 0;
    target.hasColors = Boolean(lobe?.colors && lobe.colors.length === target.vertexCount * 3);
    if (!target.vertexCount) return;
    gl.bindVertexArray(target.vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, target.posBuf);
    gl.bufferData(gl.ARRAY_BUFFER, lobe.positions, gl.STATIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, target.normBuf);
    gl.bufferData(gl.ARRAY_BUFFER, lobe.normals, gl.STATIC_DRAW);
    if (target.hasColors) {
      gl.bindBuffer(gl.ARRAY_BUFFER, target.colorBuf);
      gl.bufferData(gl.ARRAY_BUFFER, lobe.colors, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(2);
      gl.vertexAttribPointer(2, 3, gl.FLOAT, false, 0, 0);
    } else {
      gl.disableVertexAttribArray(2);
      gl.vertexAttrib3f(2, 1, 1, 1);
    }
    gl.bindVertexArray(null);
  };

  const drawInstanced = (shape, data, count) => {
    if (!count) return;
    gl.bindVertexArray(shape.vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, shape.instBuf);
    gl.bufferData(gl.ARRAY_BUFFER, data, gl.DYNAMIC_DRAW);
    gl.drawElementsInstanced(gl.TRIANGLES, shape.indexCount, gl.UNSIGNED_SHORT, 0, count);
  };

  let backingWidth = 0, backingHeight = 0;

  return {
    canvas,
    render({width, height, scale, center, extent, unit, yaw, pitch, atoms, bonds, arrows, selectionLines, surfaceMesh}) {
      const targetW = Math.round(width * scale);
      const targetH = Math.round(height * scale);
      if (targetW !== backingWidth || targetH !== backingHeight) {
        backingWidth = canvas.width = targetW;
        backingHeight = canvas.height = targetH;
      }
      if (surfaceMesh !== uploadedMeshRef) {
        uploadedMeshRef = surfaceMesh;
        uploadLobe(posLobe, surfaceMesh?.positive);
        uploadLobe(negLobe, surfaceMesh?.negative);
      }

      gl.viewport(0, 0, backingWidth, backingHeight);
      gl.clearColor(0, 0, 0, 0);
      gl.clearDepth(1.0);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.enable(gl.DEPTH_TEST);
      gl.depthFunc(gl.LEQUAL);
      gl.depthMask(true);
      gl.disable(gl.BLEND);
      gl.enable(gl.CULL_FACE);
      gl.cullFace(gl.BACK);

      const sinYaw = Math.sin(yaw), cosYaw = Math.cos(yaw);
      const sinPitch = Math.sin(pitch), cosPitch = Math.cos(pitch);

      gl.useProgram(solidProg);
      gl.uniform3fv(solidLoc.center, center);
      gl.uniform1f(solidLoc.extent, extent);
      gl.uniform1f(solidLoc.unit, unit);
      gl.uniform2f(solidLoc.viewport, width, height);
      gl.uniform4f(solidLoc.angles, sinYaw, cosYaw, sinPitch, cosPitch);

      if (atoms.length) {
        const buf = new Float32Array(atoms.length * 11);
        for (let i = 0; i < atoms.length; ++i) {
          const a = atoms[i], o = i * 11;
          const [r, g, b] = hexToRgb(a.color);
          buf[o] = a.point[0]; buf[o + 1] = a.point[1]; buf[o + 2] = a.point[2];
          buf[o + 3] = a.worldRadius;
          buf[o + 6] = 0; // sphere mode
          buf[o + 7] = r; buf[o + 8] = g; buf[o + 9] = b; buf[o + 10] = a.selected ? 1 : 0;
        }
        drawInstanced(sphere, buf, atoms.length);
      }

      const cylCount = bonds.length * 2 + arrows.length + selectionLines.length;
      if (cylCount) {
        const buf = new Float32Array(cylCount * 11);
        let idx = 0;
        const pushCyl = (start, end, radius, rgb) => {
          const o = idx++ * 11;
          buf[o] = start[0]; buf[o + 1] = start[1]; buf[o + 2] = start[2];
          buf[o + 3] = end[0] - start[0]; buf[o + 4] = end[1] - start[1]; buf[o + 5] = end[2] - start[2];
          buf[o + 6] = radius;
          buf[o + 7] = rgb[0]; buf[o + 8] = rgb[1]; buf[o + 9] = rgb[2]; buf[o + 10] = 0;
        };
        for (const bond of bonds) {
          const mid = [
            0.5 * (bond.start[0] + bond.end[0]),
            0.5 * (bond.start[1] + bond.end[1]),
            0.5 * (bond.start[2] + bond.end[2]),
          ];
          const cA = bond.exactColor ? hexToRgb(bond.colorA) : hexToRgb(bond.colorA).map(v => 0.55 * v + 0.30);
          const cB = bond.exactColor ? hexToRgb(bond.colorB) : hexToRgb(bond.colorB).map(v => 0.55 * v + 0.30);
          pushCyl(bond.start, mid, bond.radius, cA);
          pushCyl(mid, bond.end, bond.radius, cB);
        }
        for (const arrow of arrows) {
          pushCyl(arrow.start, arrow.shaftEnd, arrow.radius, hexToRgb(arrow.color ?? "#d5f0a8"));
        }
        const selRgb = hexToRgb("#f2d371");
        for (const seg of selectionLines) {
          pushCyl(seg.start, seg.end, seg.radius, seg.color ? hexToRgb(seg.color) : selRgb);
        }
        drawInstanced(cylinder, buf, idx);
      }

      if (arrows.length) {
        const buf = new Float32Array(arrows.length * 11);
        for (let i = 0; i < arrows.length; ++i) {
          const a = arrows[i], o = i * 11;
          const arrowRgb = hexToRgb(a.color ?? "#d5f0a8");
          buf[o] = a.shaftEnd[0]; buf[o + 1] = a.shaftEnd[1]; buf[o + 2] = a.shaftEnd[2];
          buf[o + 3] = a.end[0] - a.shaftEnd[0]; buf[o + 4] = a.end[1] - a.shaftEnd[1]; buf[o + 5] = a.end[2] - a.shaftEnd[2];
          buf[o + 6] = a.radius * 2.4;
          buf[o + 7] = arrowRgb[0]; buf[o + 8] = arrowRgb[1]; buf[o + 9] = arrowRgb[2]; buf[o + 10] = 0;
        }
        drawInstanced(cone, buf, arrows.length);
      }

      if (posLobe.vertexCount || negLobe.vertexCount) {
        gl.useProgram(meshProg);
        gl.uniform3fv(meshLoc.center, center);
        gl.uniform1f(meshLoc.extent, extent);
        gl.uniform1f(meshLoc.unit, unit);
        gl.uniform2f(meshLoc.viewport, width, height);
        gl.uniform4f(meshLoc.angles, sinYaw, cosYaw, sinPitch, cosPitch);
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
        gl.depthMask(false);
        const drawLobe = (target, color) => {
          if (!target.vertexCount) return;
          gl.uniform4fv(meshLoc.color, color);
          gl.uniform1f(meshLoc.useVertColor, target.hasColors ? 1.0 : 0.0);
          gl.bindVertexArray(target.vao);
          gl.cullFace(gl.FRONT);
          gl.drawArrays(gl.TRIANGLES, 0, target.vertexCount);
          gl.cullFace(gl.BACK);
          gl.drawArrays(gl.TRIANGLES, 0, target.vertexCount);
        };
        const posColor = surfaceMesh?.positiveColor ?? [0.36, 0.78, 1.0, 0.64];
        const negColor = surfaceMesh?.negativeColor ?? [1.0, 0.46, 0.42, 0.64];
        drawLobe(posLobe, posColor);
        drawLobe(negLobe, negColor);
        gl.depthMask(true);
        gl.disable(gl.BLEND);
      }
      gl.bindVertexArray(null);
    },
  };
}
