export const elements = ["", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
  "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br", "Kr",
  "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu",
  "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr",
  "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og"];
const radii = [0, .31, .28, 1.28, .96, .84, .76, .71, .66, .57, .58, 1.66, 1.41, 1.21, 1.11, 1.07, 1.05, 1.02, 1.06];
const radiusOf = number => radii[number] ?? ({35: 1.2, 53: 1.39}[number] || 1.4);
const colors = {1: "#d8e6df", 6: "#6f8584", 7: "#77acf4", 8: "#ef7667", 9: "#9bd876", 16: "#f4d271", 17: "#9bd876"};

/** Read the standard XYZ count/comment or an unheaded list of coordinate rows. */
export function parseXYZ(text) {
  const rows = text.trimStart().split(/\r?\n/);
  const hasHeader = /^\d+$/.test(rows[0].trim());
  const expected = hasHeader ? Number(rows[0]) : null;
  const records = (hasHeader ? rows.slice(2) : rows).filter(row => row.trim());
  if (!records.length || (hasHeader && records.length !== expected)) {
    throw new Error("XYZ 为空，或原子记录数与标题不符。");
  }
  const numbers = [], coordinates = [];
  for (const [index, row] of records.entries()) {
    const columns = row.trim().split(/\s+/);
    const [symbol, ...positions] = columns;
    const number = elements.indexOf(symbol[0].toUpperCase() + symbol.slice(1).toLowerCase());
    const xyz = positions.map(Number);
    if (number < 1 || xyz.length !== 3 || xyz.some(value => !Number.isFinite(value))) {
      throw new Error(`第 ${index + 1} 个原子无效；请输入元素符号和三个 Å 坐标。`);
    }
    numbers.push(number);
    coordinates.push(...xyz);
  }
  return {numbers, coordinates};
}

export function formatXYZ(numbers, xyz, comment = "GenerativeQC · Å") {
  return `${numbers.length}\n${comment}\n` + numbers.map((number, index) =>
    `${elements[number]}   ${xyz.slice(3 * index, 3 * index + 3).map(value => value.toFixed(8)).join("  ")}`
  ).join("\n") + "\n";
}

/** Canvas projection is independent of the scientific engine and needs no GPU. */
export function moleculeView(canvas, onPick, getElement) {
  const context = canvas.getContext("2d");
  let model, forces, surface, yaw = -.23, pitch = -.31, zoom = 1, down;
  let mode = "move", selection = [], hits = [], unproject, preview, frame, retainFrame = false;

  function draw() {
    const {width, height} = canvas.getBoundingClientRect();
    if (!width || !height) return;
    const scale = Math.min(2, devicePixelRatio);
    canvas.width = Math.round(width * scale);
    canvas.height = Math.round(height * scale);
    context.setTransform(scale, 0, 0, scale, 0, 0);
    const numbers = [...(model?.numbers ?? [])];
    const xyz = numbers.map((_, index) => model.coordinates.slice(index * 3, index * 3 + 3));
    if (!frame) {
      const center = [0, 1, 2].map(axis => xyz.reduce((sum, position) => sum + position[axis], 0) / Math.max(1, xyz.length));
      frame = {center, extent: xyz.reduce((max, position) => Math.max(max,
        Math.hypot(...position.map((value, axis) => value - center[axis]))), 1.55)};
    }
    const {center, extent} = frame;
    const unit = Math.min(width, height) * .31 * zoom / extent;
    const sinYaw = Math.sin(yaw), cosYaw = Math.cos(yaw), sinPitch = Math.sin(pitch), cosPitch = Math.cos(pitch);
    function project(point) {
      const [horizontal, vertical, depth] = point.map((v, axis) => v - center[axis]);
      const rotatedX = horizontal * cosYaw + depth * sinYaw;
      const rotatedZ = depth * cosYaw - horizontal * sinYaw;
      const rotatedY = vertical * cosPitch - rotatedZ * sinPitch;
      const z = vertical * sinPitch + rotatedZ * cosPitch;
      const perspective = 6 / Math.max(2, 6 - z / extent);
      return [width / 2 + rotatedX * unit * perspective, height / 2 - rotatedY * unit * perspective, z, perspective];
    }
    // Invert the view on either the molecule-centred plane or the anchor atom's depth plane.
    unproject = (screenX, screenY, z = 0) => {
      const scaleAtDepth = unit * 6 / Math.max(2, 6 - z / extent);
      const rotatedX = (screenX - width / 2) / scaleAtDepth, rotatedY = (height / 2 - screenY) / scaleAtDepth;
      const vertical = rotatedY * cosPitch + z * sinPitch, rotatedZ = z * cosPitch - rotatedY * sinPitch;
      return [center[0] + rotatedX * cosYaw - rotatedZ * sinYaw, center[1] + vertical,
        center[2] + rotatedZ * cosYaw + rotatedX * sinYaw];
    };
    // Keep the camera fitted to the committed geometry during a drag, not the moving atom.
    if (preview?.number) { numbers.push(preview.number); xyz.push(preview.point); }
    else if (preview) xyz[preview.index] = preview.point;
    const projected = xyz.map(project), shapes = [];
    const atomSize = index => Math.min(42, Math.max(6, unit * (numbers[index] === 1 ? .19 : .31) * projected[index][3]));
    hits = projected.map(([x, y, z], index) => ({x, y, z, index, radius: atomSize(index)})).sort((a, b) => b.z - a.z);
    const addLine = (start, end, color, stroke) => shapes.push({z: (start[2] + end[2]) / 2, draw() {
      context.beginPath(); context.moveTo(start[0], start[1]); context.lineTo(end[0], end[1]);
      context.strokeStyle = color; context.lineCap = "round"; context.lineWidth = stroke; context.stroke();
    }});
    for (let right = 0; right < xyz.length; ++right) {
      for (let left = 0; left < right; ++left) {
        const distance = Math.hypot(...xyz[right].map((value, axis) => value - xyz[left][axis]));
        const cutoff = radiusOf(numbers[right]) + radiusOf(numbers[left]) + .33;
        if (distance >= .15 && distance <= cutoff) addLine(projected[left], projected[right], "#a5b7ab", Math.max(3, atomSize(right) * .41));
      }
    }
    if (selection.length === 2) addLine(projected[selection[0]], projected[selection[1]], "#f2d371", 2);
    const maxForce = forces && !preview ? xyz.reduce((max, _, index) => Math.max(max, Math.hypot(...forces.slice(3 * index, 3 * index + 3))), 0) : 0;
    projected.forEach(([screenX, screenY, z], index) => {
      const number = numbers[index], radius = atomSize(index);
      shapes.push({z, draw() {
        const gradient = context.createRadialGradient(screenX - .28 * radius, screenY - .31 * radius, 0, screenX, screenY, radius);
        gradient.addColorStop(0, "#f7fff6"); gradient.addColorStop(.36, colors[number] ?? "#b5a5d4"); gradient.addColorStop(1, "#263d39");
        context.beginPath(); context.arc(screenX, screenY, radius, 0, 2 * Math.PI);
        context.fillStyle = gradient; context.fill();
        if (selection.includes(index) || preview?.index === index) { context.strokeStyle = "#f2d371"; context.lineWidth = 2; context.stroke(); }
        if (radius > 9) {
          context.font = `650 ${Math.max(10, radius * .53)}px system-ui`;
          context.textAlign = "center"; context.textBaseline = "middle";
          context.fillStyle = "#142c26"; context.fillText(elements[number], screenX, screenY);
        }
      }});
      if (maxForce > 1e-7) {
        const vector = forces.slice(index * 3, index * 3 + 3);
        const end = project(xyz[index].map((v, axis) => v + .83 * extent * vector[axis] / maxForce));
        const angle = Math.atan2(end[1] - screenY, end[0] - screenX);
        const start = [screenX + radius * Math.cos(angle), screenY + radius * Math.sin(angle), z];
        if (Math.hypot(end[0] - screenX, end[1] - screenY) > radius + 3) {
          addLine(start, end, "#d5f0a8", 2);
          for (const offset of [-.48, .48]) addLine(end, [end[0] - 7 * Math.cos(angle + offset), end[1] - 7 * Math.sin(angle + offset), end[2]], "#d5f0a8", 2);
        }
      }
    });
    if (surface) for (let offset = 0; offset < surface.length; offset += 4) {
      const point = project(surface.subarray(offset, offset + 3));
      shapes.push({z: point[2], draw() {
        context.fillStyle = surface[offset + 3] < 0 ? "#ff8c83ac" : "#74c9ffa6";
        context.fillRect(point[0], point[1], 2.4, 2.4);
      }});
    }
    shapes.sort((left, right) => left.z - right.z).forEach(shape => shape.draw());
  }

  function pointerPosition(event) {
    const bounds = canvas.getBoundingClientRect();
    return [event.clientX - bounds.left, event.clientY - bounds.top];
  }

  function gesture(event) {
    const end = pointerPosition(event), {anchor, start, world, projectBack} = down;
    const dragged = Math.hypot(end[0] - start[0], end[1] - start[1]) > 4;
    const point = projectBack(...end);
    if (!anchor) return {point, dragged};
    const target = projectBack(...end, anchor.z);
    const moved = model.coordinates.slice(3 * anchor.index, 3 * anchor.index + 3)
      .map((value, axis) => value + target[axis] - world[axis]);
    return {index: anchor.index, point, target, moved, dragged};
  }

  canvas.addEventListener("pointerdown", event => {
    if (!event.isPrimary || event.button !== 0 || !unproject) return;
    canvas.setPointerCapture(event.pointerId);
    const start = pointerPosition(event);
    const anchor = hits.find(({x, y, radius}) => Math.hypot(x - start[0], y - start[1]) <= radius + 4);
    down = {start, last: start, anchor, pointerId: event.pointerId, projectBack: unproject,
      world: anchor ? unproject(...start, anchor.z) : undefined};
    if (mode === "add") {
      const number = getElement();
      preview = {number, index: hits.length, point: anchor ? bondPosition(model, anchor.index, number) : unproject(...start)};
      draw();
    }
  });
  canvas.addEventListener("pointermove", event => {
    if (down?.pointerId !== event.pointerId) return;
    if (mode === "rotate" || (mode === "move" && !down.anchor)) {
      const position = pointerPosition(event);
      yaw += (position[0] - down.last[0]) * .012; pitch += (position[1] - down.last[1]) * .012;
      down.last = position; draw(); return;
    }
    const {index, point, moved, target, dragged} = gesture(event);
    if (mode === "move") preview = dragged ? {index, point: moved} : undefined;
    if (mode === "add") {
      const number = getElement();
      preview = {number, index: model?.numbers.length ?? 0,
        point: index === undefined ? point : bondPosition(model, index, number, dragged ? target : undefined)};
    }
    draw();
  });
  canvas.addEventListener("pointerup", event => {
    if (down?.pointerId !== event.pointerId) return;
    const pick = gesture(event);
    down = preview = undefined;
    if (mode !== "rotate") onPick?.(pick);
    draw();
  });
  canvas.addEventListener("lostpointercapture", event => {
    if (down?.pointerId === event.pointerId) { down = preview = undefined; draw(); }
  });
  canvas.addEventListener("wheel", event => {
    event.preventDefault(); zoom = Math.max(.35, Math.min(3, zoom * Math.exp(-.0015 * event.deltaY))); draw();
  }, {passive: false});
  canvas.parentElement.addEventListener("keydown", event => {
    const offsets = {ArrowLeft: [-.18, 0], ArrowRight: [.18, 0], ArrowUp: [0, -.18], ArrowDown: [0, .18]};
    if (!offsets[event.key]) return;
    event.preventDefault(); yaw += offsets[event.key][0]; pitch += offsets[event.key][1]; draw();
  });
  new ResizeObserver(draw).observe(canvas);
  return {set(input, arrows, volume, picked = []) {
    if (input !== model && !retainFrame) frame = undefined;
    retainFrame = false; model = input; forces = arrows; surface = volume; selection = picked; draw();
  },
    holdFit() { retainFrame = true; },
    setMode(next) { mode = next; down = preview = undefined; },
    reset() { yaw = -.23; pitch = -.31; zoom = 1; frame = undefined; draw(); }};
}

/** Place an atom at a covalent-radius distance, along a drag or away from crowded neighbors. */
export function bondPosition(model, index, number, target) {
  const anchor = model.coordinates.slice(index * 3, index * 3 + 3);
  const length = radiusOf(model.numbers[index]) + radiusOf(number);
  const position = direction => {
    const norm = Math.hypot(...direction);
    return anchor.map((value, axis) => value + length * direction[axis] / norm);
  };
  if (target) {
    const direction = target.map((value, axis) => value - anchor[axis]);
    if (Math.hypot(...direction) > 1e-8) return position(direction);
  }
  let best = -1, point;
  for (const x of [-1, 0, 1]) for (const y of [-1, 0, 1]) for (const z of [-1, 0, 1]) {
    if (!x && !y && !z) continue;
    const candidate = position([x, y, z]);
    const clearance = model.numbers.reduce((closest, _, neighbor) => neighbor === index ? closest : Math.min(closest,
      Math.hypot(...candidate.map((value, axis) => value - model.coordinates[neighbor * 3 + axis]))), Infinity);
    if (clearance > best) { point = candidate; best = clearance; }
  }
  return point;
}
