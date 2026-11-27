// Where a voxel is, and how a plane of a volume is laid on a screen.
//
// The server gives each volume `index_to_world`: its affine with the columns put in array order,
// so the voxel (a0, a1, a2) lies at M · (a0, a1, a2, 1) in scanner millimetres (RAS+), and
// `world_to_index` the other way. Planes are drawn the way scans are read, whatever order the
// file was written in: axial with anterior at the top, coronal and sagittal with superior at the
// top, the patient's right on the left of the screen for axial and coronal (the radiological
// convention) and anterior on the left for sagittal. A letter on each edge says which way is
// which. A volume whose orientation is unknown is drawn in array order, without letters.

export const PLANES = ["axial", "coronal", "sagittal"];
export const PLANE_LABEL = { axial: "Axial", coronal: "Coronal", sagittal: "Sagittal" };
const DOWN = { axial: "P", coronal: "I", sagittal: "I" };      // where screen rows run to
const RIGHT = { axial: "L", coronal: "L", sagittal: "P" };     // where screen columns run to
const OPP = { L: "R", R: "L", A: "P", P: "A", S: "I", I: "S" };
const DEFAULT_PLANES = { axial: 0, coronal: 1, sagittal: 2 };

export function planeOf(info, axis) {
  const p = info.plane_axes || DEFAULT_PLANES;
  return Object.keys(p).find((k) => p[k] === axis) || null;
}

export function axisOf(info, plane) {
  const p = info.plane_axes || DEFAULT_PLANES;
  return p[plane] ?? DEFAULT_PLANES[plane];
}

// How one plane (the slice across `axis`) is shown: which in-plane array axis runs down the
// screen (rowAx) and which across (colAx), whether each runs backwards, and the edge letters.
// The slice data arrive in array order: rows along others[0], columns along others[1].
export function layout(info, axis) {
  const others = [0, 1, 2].filter((a) => a !== axis);
  const codes = info.axcodes;
  const plane = planeOf(info, axis);
  let rowAx = others[0], colAx = others[1], flipV = false, flipH = false, edges = null;
  if (codes && plane && codes.every((c) => OPP[c])) {
    const down = DOWN[plane], right = RIGHT[plane];
    const vertical = (a) => codes[a] === down || codes[a] === OPP[down];
    if (!vertical(others[0]) && vertical(others[1])) { rowAx = others[1]; colAx = others[0]; }
    flipV = codes[rowAx] === OPP[down];
    flipH = codes[colAx] === OPP[right];
    const bottom = flipV ? OPP[codes[rowAx]] : codes[rowAx];
    const toRight = flipH ? OPP[codes[colAx]] : codes[colAx];
    edges = { top: OPP[bottom], bottom, left: OPP[toRight], right: toRight };
  }
  return { axis, plane, others, rowAx, colAx, flipV, flipH, transpose: rowAx !== others[0], edges };
}

// ---- millimetres and voxels ------------------------------------------------------------------
const apply = (M, v) => [0, 1, 2].map((r) => M[r][0] * v[0] + M[r][1] * v[1] + M[r][2] * v[2] + M[r][3]);

export const hasWorld = (info) => Array.isArray(info.index_to_world) && Array.isArray(info.world_to_index);
export function toWorld(info, idx) { return hasWorld(info) ? apply(info.index_to_world, idx) : null; }
export function toIndex(info, world) { return hasWorld(info) && world ? apply(info.world_to_index, world) : null; }

export function clampIndex(shape, idx) {
  return idx.map((v, a) => Math.max(0, Math.min(shape[a] - 1, Math.round(v))));
}
export const inside = (shape, idx) => idx.every((v, a) => v > -0.5 && v < shape[a] - 0.5);

export function sameGrid(a, b) {
  if (!a || !b || a.shape.slice(0, 3).join() !== b.shape.slice(0, 3).join()) return false;
  if (!hasWorld(a) || !hasWorld(b)) return !hasWorld(a) && !hasWorld(b);
  return a.index_to_world.every((row, i) => row.every((v, j) => Math.abs(v - b.index_to_world[i][j]) < 1e-3));
}

export const mm = (w) => (w ? w.map((v) => v.toFixed(1)).join(", ") : "");

// ---- fitting a plane in a box, and pointer <-> voxel -----------------------------------------
// The plane keeps its physical proportions: voxels need not be square.
export function fit(info, lay, w, h) {
  const shape = info.shape;
  const vm = info.voxel_mm || [1, 1, 1];
  const aspect = (shape[lay.colAx] * (vm[lay.colAx] || 1)) / (shape[lay.rowAx] * (vm[lay.rowAx] || 1));
  let dw = w, dh = w / aspect;
  if (dh > h) { dh = h; dw = h * aspect; }
  return { x: (w - dw) / 2, y: (h - dh) / 2, w: dw, h: dh };
}

// The centre of a voxel, as fractions of the drawn plane (0 at left / top).
export function frac(lay, shape, idx) {
  let fy = (idx[lay.rowAx] + 0.5) / shape[lay.rowAx];
  let fx = (idx[lay.colAx] + 0.5) / shape[lay.colAx];
  if (lay.flipV) fy = 1 - fy;
  if (lay.flipH) fx = 1 - fx;
  return { fx, fy };
}

// A point in the drawn plane back to the two in-plane voxel indices; null outside it.
export function fromFrac(lay, shape, fx, fy) {
  if (fx < 0 || fy < 0 || fx >= 1 || fy >= 1) return null;
  const ry = lay.flipV ? 1 - fy : fy, cx = lay.flipH ? 1 - fx : fx;
  return {
    row: Math.max(0, Math.min(shape[lay.rowAx] - 1, Math.floor(ry * shape[lay.rowAx]))),
    col: Math.max(0, Math.min(shape[lay.colAx] - 1, Math.floor(cx * shape[lay.colAx]))),
  };
}

// The pixel of a decimated slice that a display position falls on (for read-outs).
export function sampleAt(lay, sh, sw, fx, fy) {
  const dh = lay.transpose ? sw : sh, dw = lay.transpose ? sh : sw;
  const i = Math.min(dh - 1, Math.max(0, Math.floor(fy * dh))), j = Math.min(dw - 1, Math.max(0, Math.floor(fx * dw)));
  return dataIndex(lay, sh, sw, i, j);
}

function dataIndex(lay, sh, sw, i, j) {
  let r, c;
  if (!lay.transpose) { r = lay.flipV ? sh - 1 - i : i; c = lay.flipH ? sw - 1 - j : j; }
  else { c = lay.flipV ? sw - 1 - i : i; r = lay.flipH ? sh - 1 - j : j; }
  return r * sw + c;
}

// ---- pixels ------------------------------------------------------------------------------------
// The grey levels of a slice, in display orientation, between lo and hi.
export function greyCanvas(data, sh, sw, lay, lo, hi) {
  const dh = lay.transpose ? sw : sh, dw = lay.transpose ? sh : sw;
  const im = new ImageData(dw, dh);
  const span = Math.max(hi - lo, 1e-12);
  const px = im.data;
  for (let i = 0; i < dh; i++) {
    for (let j = 0; j < dw; j++) {
      const v = (data[dataIndex(lay, sh, sw, i, j)] - lo) / span * 255;
      const g = v < 0 ? 0 : v > 255 ? 255 : v;
      const o = (i * dw + j) * 4;
      px[o] = px[o + 1] = px[o + 2] = g; px[o + 3] = 255;
    }
  }
  const c = new OffscreenCanvas(dw, dh);
  c.getContext("2d").putImageData(im, 0, 0);
  return c;
}

// Label colours: the first few fixed and far apart, the rest spread around the wheel.
const FIXED = [[255, 77, 77], [255, 176, 0], [61, 214, 198], [176, 124, 255], [108, 203, 95], [255, 122, 198]];
export function labelColour(v) {
  if (v >= 1 && v <= FIXED.length) return FIXED[v - 1];
  const hue = (v * 137.508) % 360, s = 0.75, l = 0.6;
  const k = (n) => (n + hue / 30) % 12, a = s * Math.min(l, 1 - l);
  const f = (n) => Math.round(255 * (l - a * Math.max(-1, Math.min(k(n) - 3, 9 - k(n), 1))));
  return [f(0), f(8), f(4)];
}
export const cssColour = (v) => { const [r, g, b] = labelColour(v); return `rgb(${r}, ${g}, ${b})`; };

// A mask in display orientation: its edge drawn strongly, its inside washed, so the scan under
// it still reads.
export function overlayCanvas(labels, sh, sw, lay, { fill = 80, edge = 235 } = {}) {
  const dh = lay.transpose ? sw : sh, dw = lay.transpose ? sh : sw;
  const L = new Uint8Array(dh * dw);
  for (let i = 0; i < dh; i++) for (let j = 0; j < dw; j++) L[i * dw + j] = labels[dataIndex(lay, sh, sw, i, j)];
  const im = new ImageData(dw, dh);
  const px = im.data;
  for (let i = 0; i < dh; i++) {
    for (let j = 0; j < dw; j++) {
      const k = i * dw + j, v = L[k];
      if (!v) continue;
      const rim = i === 0 || j === 0 || i === dh - 1 || j === dw - 1
        || L[k - 1] !== v || L[k + 1] !== v || L[k - dw] !== v || L[k + dw] !== v;
      const [r, g, b] = labelColour(v);
      const o = k * 4;
      px[o] = r; px[o + 1] = g; px[o + 2] = b; px[o + 3] = rim ? edge : fill;
    }
  }
  const c = new OffscreenCanvas(dw, dh);
  c.getContext("2d").putImageData(im, 0, 0);
  return c;
}

// ---- marks on the drawn plane ------------------------------------------------------------------
export function drawEdges(ctx, box, lay) {
  if (!lay.edges) return;
  ctx.save();
  ctx.font = "600 12px system-ui, sans-serif";
  ctx.textAlign = "center"; ctx.textBaseline = "middle";
  ctx.fillStyle = "rgba(255, 255, 255, 0.82)";
  ctx.shadowColor = "rgba(0, 0, 0, 0.9)"; ctx.shadowBlur = 3;
  const { x, y, w, h } = box;
  ctx.fillText(lay.edges.top, x + w / 2, y + 10);
  ctx.fillText(lay.edges.bottom, x + w / 2, y + h - 10);
  ctx.fillText(lay.edges.left, x + 9, y + h / 2);
  ctx.fillText(lay.edges.right, x + w - 9, y + h / 2);
  ctx.restore();
}

export function drawCross(ctx, box, lay, shape, idx, colour, gap = 0) {
  const { fx, fy } = frac(lay, shape, idx);
  const cx = Math.round(box.x + fx * box.w) + 0.5, cy = Math.round(box.y + fy * box.h) + 0.5;
  ctx.save();
  ctx.strokeStyle = colour; ctx.globalAlpha = 0.85; ctx.lineWidth = 1;
  ctx.beginPath();
  if (gap > 0) {
    ctx.moveTo(cx, box.y); ctx.lineTo(cx, cy - gap); ctx.moveTo(cx, cy + gap); ctx.lineTo(cx, box.y + box.h);
    ctx.moveTo(box.x, cy); ctx.lineTo(cx - gap, cy); ctx.moveTo(cx + gap, cy); ctx.lineTo(box.x + box.w, cy);
  } else {
    ctx.moveTo(cx, box.y); ctx.lineTo(cx, box.y + box.h); ctx.moveTo(box.x, cy); ctx.lineTo(box.x + box.w, cy);
  }
  ctx.stroke();
  ctx.restore();
  return { cx, cy };
}

export function accent() {
  return getComputedStyle(document.documentElement).getPropertyValue("--yellow").trim() || "#F5C518";
}

// ---- 4 x 4 transforms: a registration between two scans' millimetres ----------------------------
// A transform T takes one scan's millimetres to another's: x' = T · x. A study keeps, for each
// timepoint, the transform from the first timepoint's millimetres to its own; the point every
// scan shows is kept in the first timepoint's.
export const I4 = () => [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]];
export const matApply = (M, v) => (M ? apply(M, v) : v.slice());

export function matMul(A, B) {
  if (!A) return B; if (!B) return A;
  const out = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 1]];
  for (let i = 0; i < 3; i++) for (let j = 0; j < 4; j++) {
    let s = 0;
    for (let k = 0; k < 4; k++) s += A[i][k] * B[k][j];
    out[i][j] = s;
  }
  return out;
}

// The inverse of an affine matrix (its 3 x 3 part inverted, the shift carried back).
export function matInv(M) {
  if (!M) return null;
  const [a, b, c] = M[0], [d, e, f] = M[1], [g, hh, i] = M[2];
  const A = e * i - f * hh, B = -(d * i - f * g), C = d * hh - e * g;
  const det = a * A + b * B + c * C;
  if (!det) return null;
  const R = [[A / det, -(b * i - c * hh) / det, (b * f - c * e) / det],
    [B / det, (a * i - c * g) / det, -(a * f - c * d) / det],
    [C / det, -(a * hh - b * g) / det, (a * e - b * d) / det]];
  const t = [M[0][3], M[1][3], M[2][3]];
  return [0, 1, 2].map((r) => [...R[r], -(R[r][0] * t[0] + R[r][1] * t[1] + R[r][2] * t[2])]).concat([[0, 0, 0, 1]]);
}

export const isIdentity = (M) => !M || M.every((row, i) => row.every((v, j) => Math.abs(v - (i === j ? 1 : 0)) < 1e-9));
export const matText = (M) => M.flat().map((x) => +Number(x).toFixed(9)).join(",");
