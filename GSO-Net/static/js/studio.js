import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const GRID_N = 64;
const TOTAL_VERTS = GRID_N * GRID_N;
const QUAD_CELLS = (GRID_N - 1) * (GRID_N - 1);

const PAPER_HEAT_STOPS = [
  [0.00, 246 / 255, 244 / 255, 240 / 255],
  [0.35, 252 / 255, 196 / 255, 186 / 255],
  [0.70, 239 / 255, 83 / 255, 80 / 255],
  [1.00, 183 / 255, 28 / 255, 28 / 255],
];

const CURV_HEAT_STOPS = [
  [0.00, 30 / 255, 64 / 255, 175 / 255],
  [0.25, 14 / 255, 165 / 255, 233 / 255],
  [0.50, 20 / 255, 184 / 255, 166 / 255],
  [0.75, 245 / 255, 158 / 255, 11 / 255],
  [1.00, 194 / 255, 65 / 255, 12 / 255],
];

function getConfig() {
  return (
    window.GSONET_STUDIO_CONFIG || {
      assetsBase: "./static/studio",
      modelsBase: "./static/models/onnx",
      fallbackModelsBase: "https://huggingface.co/Chao-Yun/GSO-Net/resolve/main/onnx",
    }
  );
}

function sampleStops(t, stops) {
  const tc = Math.max(0.0, Math.min(1.0, t));
  for (let i = 0; i < stops.length - 1; i++) {
    const a = stops[i];
    const b = stops[i + 1];
    if (tc <= b[0]) {
      const f = (tc - a[0]) / (b[0] - a[0] || 1);
      return [
        a[1] + (b[1] - a[1]) * f,
        a[2] + (b[2] - a[2]) * f,
        a[3] + (b[3] - a[3]) * f,
      ];
    }
  }
  const last = stops[stops.length - 1];
  return [last[1], last[2], last[3]];
}

const QUAD_TRIS = (() => {
  const idx = new Uint32Array(QUAD_CELLS * 6);
  let ptr = 0;
  for (let i = 0; i < GRID_N - 1; i++) {
    for (let j = 0; j < GRID_N - 1; j++) {
      const a = i * GRID_N + j;
      const b = a + 1;
      const c = (i + 1) * GRID_N + j + 1;
      const d = (i + 1) * GRID_N + j;
      idx[ptr++] = a; idx[ptr++] = b; idx[ptr++] = c;
      idx[ptr++] = a; idx[ptr++] = c; idx[ptr++] = d;
    }
  }
  return idx;
})();

const GRID_WIRE_INDICES = (() => {
  const lines = [];
  const step = 2; // 32x32 clean architectural grid lines matching paper renders
  for (let i = 0; i < GRID_N; i += step) {
    for (let j = 0; j < GRID_N - 1; j++) {
      lines.push(i * GRID_N + j, i * GRID_N + j + 1);
    }
  }
  for (let j = 0; j < GRID_N; j += step) {
    for (let i = 0; i < GRID_N - 1; i++) {
      lines.push(i * GRID_N + j, (i + 1) * GRID_N + j);
    }
  }
  for (let k = 0; k < GRID_N - 1; k++) {
    lines.push((GRID_N - 1) * GRID_N + k, (GRID_N - 1) * GRID_N + k + 1);
    lines.push(k * GRID_N + (GRID_N - 1), (k + 1) * GRID_N + (GRID_N - 1));
  }
  return new Uint32Array(lines);
})();

const BOUNDARY_INDICES = (() => {
  const b = [];
  for (let j = 0; j < GRID_N - 1; j++) {
    b.push(j, j + 1);
    b.push((GRID_N - 1) * GRID_N + j, (GRID_N - 1) * GRID_N + j + 1);
  }
  for (let i = 0; i < GRID_N - 1; i++) {
    b.push(i * GRID_N, (i + 1) * GRID_N);
    b.push(i * GRID_N + (GRID_N - 1), (i + 1) * GRID_N + (GRID_N - 1));
  }
  return new Uint32Array(b);
})();

/* ---------- Exact Geometry Utilities Matching GSO-Net ---------- */

function normalizeGrid(pts) {
  let cx = 0, cy = 0, cz = 0;
  for (let i = 0; i < TOTAL_VERTS; i++) {
    cx += pts[i * 3];
    cy += pts[i * 3 + 1];
    cz += pts[i * 3 + 2];
  }
  cx /= TOTAL_VERTS;
  cy /= TOTAL_VERTS;
  cz /= TOTAL_VERTS;

  let m = 0;
  for (let i = 0; i < TOTAL_VERTS; i++) {
    const dx = pts[i * 3] - cx;
    const dy = pts[i * 3 + 1] - cy;
    const dz = pts[i * 3 + 2] - cz;
    const d = Math.hypot(dx, dy, dz);
    if (d > m) m = d;
  }
  if (m < 1e-12) m = 1.0;

  const norm = new Float64Array(pts.length);
  const invM = 1.0 / m;
  for (let i = 0; i < TOTAL_VERTS; i++) {
    norm[i * 3] = (pts[i * 3] - cx) * invM;
    norm[i * 3 + 1] = (pts[i * 3 + 1] - cy) * invM;
    norm[i * 3 + 2] = (pts[i * 3 + 2] - cz) * invM;
  }
  return { norm, scaleM: m, centroid: [cx, cy, cz] };
}

function initialProjection(ptsNorm) {
  let xSum = 0;
  for (let j = 0; j < GRID_N; j++) {
    let colLen = 0;
    for (let i = 0; i < GRID_N - 1; i++) {
      const a = (i * GRID_N + j) * 3;
      const b = ((i + 1) * GRID_N + j) * 3;
      colLen += Math.hypot(ptsNorm[b] - ptsNorm[a], ptsNorm[b + 1] - ptsNorm[a + 1], ptsNorm[b + 2] - ptsNorm[a + 2]);
    }
    xSum += colLen;
  }
  const x1 = xSum / GRID_N;

  let ySum = 0;
  for (let i = 0; i < GRID_N; i++) {
    let rowLen = 0;
    for (let j = 0; j < GRID_N - 1; j++) {
      const a = (i * GRID_N + j) * 3;
      const b = (i * GRID_N + j + 1) * 3;
      rowLen += Math.hypot(ptsNorm[b] - ptsNorm[a], ptsNorm[b + 1] - ptsNorm[a + 1], ptsNorm[b + 2] - ptsNorm[a + 2]);
    }
    ySum += rowLen;
  }
  const y1 = ySum / GRID_N;

  const init = new Float64Array(TOTAL_VERTS * 2);
  for (let i = 0; i < GRID_N; i++) {
    const gy = -y1 / 2.0 + (y1 * i) / (GRID_N - 1);
    for (let j = 0; j < GRID_N; j++) {
      const gx = -x1 / 2.0 + (x1 * j) / (GRID_N - 1);
      const g = (i * GRID_N + j) * 2;
      init[g] = gx;
      init[g + 1] = gy;
    }
  }
  return init;
}

function padBoundary64(interiorVals) {
  const map = new Float64Array(TOTAL_VERTS);
  for (let i = 1; i < GRID_N - 1; i++) {
    for (let j = 1; j < GRID_N - 1; j++) {
      map[i * GRID_N + j] = interiorVals[(i - 1) * (GRID_N - 2) + (j - 1)];
    }
  }
  for (let k = 1; k < GRID_N - 1; k++) {
    map[k] = map[GRID_N + k];
    map[(GRID_N - 1) * GRID_N + k] = map[(GRID_N - 2) * GRID_N + k];
    map[k * GRID_N] = map[k * GRID_N + 1];
    map[k * GRID_N + (GRID_N - 1)] = map[k * GRID_N + (GRID_N - 2)];
  }
  map[0] = map[GRID_N + 1];
  map[GRID_N - 1] = map[GRID_N + GRID_N - 2];
  map[(GRID_N - 1) * GRID_N] = map[(GRID_N - 2) * GRID_N + 1];
  map[(GRID_N - 1) * GRID_N + GRID_N - 1] = map[(GRID_N - 2) * GRID_N + GRID_N - 2];
  return map;
}

function computeGaussianCurvature(pts) {
  const interior = new Float64Array((GRID_N - 2) * (GRID_N - 2));
  let sumK = 0;
  const nbr = [
    [-1, 0], [-1, -1], [0, -1],
    [1, 0], [1, 1], [0, 1],
  ];
  const vecs = Array.from({ length: 6 }, () => [0, 0, 0]);

  for (let i = 1; i < GRID_N - 1; i++) {
    for (let j = 1; j < GRID_N - 1; j++) {
      const cIdx = (i * GRID_N + j) * 3;
      const cx = pts[cIdx], cy = pts[cIdx + 1], cz = pts[cIdx + 2];
      for (let k = 0; k < 6; k++) {
        const nIdx = ((i + nbr[k][0]) * GRID_N + (j + nbr[k][1])) * 3;
        vecs[k][0] = pts[nIdx] - cx;
        vecs[k][1] = pts[nIdx + 1] - cy;
        vecs[k][2] = pts[nIdx + 2] - cz;
      }
      let thetaSum = 0;
      let areaSum = 0;
      for (let k = 0; k < 6; k++) {
        const a = vecs[k];
        const b = vecs[(k + 1) % 6];
        const la = Math.hypot(a[0], a[1], a[2]);
        const lb = Math.hypot(b[0], b[1], b[2]);
        const dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        const cosT = Math.max(-1, Math.min(1, dot / (la * lb + 1e-12)));
        thetaSum += Math.acos(cosT);
        const cxP = a[1] * b[2] - a[2] * b[1];
        const cyP = a[2] * b[0] - a[0] * b[2];
        const czP = a[0] * b[1] - a[1] * b[0];
        areaSum += 0.5 * Math.hypot(cxP, cyP, czP);
      }
      const val = Math.abs((2.0 * Math.PI - thetaSum) / (areaSum + 1e-12));
      interior[(i - 1) * (GRID_N - 2) + (j - 1)] = val;
      sumK += val;
    }
  }
  return {
    map: padBoundary64(interior),
    mean: sumK / ((GRID_N - 2) * (GRID_N - 2)),
  };
}

function computeIsometricDistortion(pts3d, pts2d) {
  const vSum = new Float64Array(TOTAL_VERTS);
  const vCnt = new Float64Array(TOTAL_VERTS);
  let cellSum = 0;

  for (let i = 0; i < GRID_N - 1; i++) {
    for (let j = 0; j < GRID_N - 1; j++) {
      const i00 = (i * GRID_N + j) * 3;
      const i11 = ((i + 1) * GRID_N + j + 1) * 3;
      const i01 = (i * GRID_N + j + 1) * 3;
      const i10 = ((i + 1) * GRID_N + j) * 3;

      const d02x1 = pts3d[i00] - pts3d[i11], d02y1 = pts3d[i00 + 1] - pts3d[i11 + 1], d02z1 = pts3d[i00 + 2] - pts3d[i11 + 2];
      const d13x1 = pts3d[i01] - pts3d[i10], d13y1 = pts3d[i01 + 1] - pts3d[i10 + 1], d13z1 = pts3d[i01 + 2] - pts3d[i10 + 2];

      const d02x2 = pts2d[i00] - pts2d[i11], d02y2 = pts2d[i00 + 1] - pts2d[i11 + 1], d02z2 = pts2d[i00 + 2] - pts2d[i11 + 2];
      const d13x2 = pts2d[i01] - pts2d[i10], d13y2 = pts2d[i01 + 1] - pts2d[i10 + 1], d13z2 = pts2d[i01 + 2] - pts2d[i10 + 2];

      const r1 = Math.abs(Math.hypot(d02x1, d02y1, d02z1) - Math.hypot(d02x2, d02y2, d02z2));
      const r2 = Math.abs(Math.hypot(d13x1, d13y1, d13z1) - Math.hypot(d13x2, d13y2, d13z2));
      const dot1 = d02x1 * d13x1 + d02y1 * d13y1 + d02z1 * d13z1;
      const dot2 = d02x2 * d13x2 + d02y2 * d13y2 + d02z2 * d13z2;
      const err = r1 + r2 + Math.abs(dot1 - dot2);
      cellSum += err;

      for (const idx of [i00 / 3, i01 / 3, i10 / 3, i11 / 3]) {
        vSum[idx] += err;
        vCnt[idx] += 1;
      }
    }
  }
  const map = new Float64Array(TOTAL_VERTS);
  for (let k = 0; k < TOTAL_VERTS; k++) map[k] = vSum[k] / Math.max(vCnt[k], 1);
  return { map, mean: cellSum / QUAD_CELLS };
}

function computeNormalError(ptsRef, ptsCmp) {
  const vSum = new Float64Array(TOTAL_VERTS);
  const vCnt = new Float64Array(TOTAL_VERTS);
  let totalDeg = 0;

  for (let i = 0; i < GRID_N - 1; i++) {
    for (let j = 0; j < GRID_N - 1; j++) {
      const i00 = (i * GRID_N + j) * 3;
      const i11 = ((i + 1) * GRID_N + j + 1) * 3;
      const i01 = (i * GRID_N + j + 1) * 3;
      const i10 = ((i + 1) * GRID_N + j) * 3;

      const ax1 = ptsRef[i00] - ptsRef[i11], ay1 = ptsRef[i00 + 1] - ptsRef[i11 + 1], az1 = ptsRef[i00 + 2] - ptsRef[i11 + 2];
      const bx1 = ptsRef[i10] - ptsRef[i01], by1 = ptsRef[i10 + 1] - ptsRef[i01 + 1], bz1 = ptsRef[i10 + 2] - ptsRef[i01 + 2];
      const n1x = ay1 * bz1 - az1 * by1, n1y = az1 * bx1 - ax1 * bz1, n1z = ax1 * by1 - ay1 * bx1;

      const ax2 = ptsCmp[i00] - ptsCmp[i11], ay2 = ptsCmp[i00 + 1] - ptsCmp[i11 + 1], az2 = ptsCmp[i00 + 2] - ptsCmp[i11 + 2];
      const bx2 = ptsCmp[i10] - ptsCmp[i01], by2 = ptsCmp[i10 + 1] - ptsCmp[i01 + 1], bz2 = ptsCmp[i10 + 2] - ptsCmp[i01 + 2];
      const n2x = ay2 * bz2 - az2 * by2, n2y = az2 * bx2 - ax2 * bz2, n2z = ax2 * by2 - ay2 * bx2;

      const l1 = Math.hypot(n1x, n1y, n1z);
      const l2 = Math.hypot(n2x, n2y, n2z);
      const cosA = Math.max(-1, Math.min(1, (n1x * n2x + n1y * n2y + n1z * n2z) / (l1 * l2 + 1e-12)));
      const deg = (Math.acos(cosA) * 180.0) / Math.PI;
      totalDeg += deg;
      for (const idx of [i00 / 3, i01 / 3, i10 / 3, i11 / 3]) {
        vSum[idx] += deg;
        vCnt[idx] += 1;
      }
    }
  }
  const map = new Float64Array(TOTAL_VERTS);
  for (let k = 0; k < TOTAL_VERTS; k++) map[k] = vSum[k] / Math.max(vCnt[k], 1);
  return { map, mean: totalDeg / QUAD_CELLS };
}

function computeHausdorffExactApprox(ptsRef, ptsCmp) {
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (let i = 0; i < TOTAL_VERTS; i++) {
    const x = ptsRef[i * 3], y = ptsRef[i * 3 + 1], z = ptsRef[i * 3 + 2];
    if (x < minX) minX = x; if (x > maxX) maxX = x;
    if (y < minY) minY = y; if (y > maxY) maxY = y;
    if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
  }
  const diag = Math.hypot(maxX - minX, maxY - minY, maxZ - minZ) || 1.0;

  let sumDist = 0;
  const stride = 2;
  let count = 0;
  for (let b = 0; b < TOTAL_VERTS; b += stride) {
    const bx = ptsCmp[b * 3], by = ptsCmp[b * 3 + 1], bz = ptsCmp[b * 3 + 2];
    let best2 = Infinity;
    for (let a = 0; a < TOTAL_VERTS; a += stride) {
      const dx = ptsRef[a * 3] - bx;
      const dy = ptsRef[a * 3 + 1] - by;
      const dz = ptsRef[a * 3 + 2] - bz;
      const d2 = dx * dx + dy * dy + dz * dz;
      if (d2 < best2) best2 = d2;
    }
    sumDist += Math.sqrt(best2);
    count++;
  }
  return ((sumDist / count) / diag) * 100.0;
}

function computeVertexDeviationPct(ptsRef, ptsCmp) {
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (let i = 0; i < TOTAL_VERTS; i++) {
    const x = ptsRef[i * 3], y = ptsRef[i * 3 + 1], z = ptsRef[i * 3 + 2];
    if (x < minX) minX = x; if (x > maxX) maxX = x;
    if (y < minY) minY = y; if (y > maxY) maxY = y;
    if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
  }
  const diag = Math.hypot(maxX - minX, maxY - minY, maxZ - minZ) || 1.0;
  const map = new Float64Array(TOTAL_VERTS);
  for (let i = 0; i < TOTAL_VERTS; i++) {
    const d = Math.hypot(
      ptsCmp[i * 3] - ptsRef[i * 3],
      ptsCmp[i * 3 + 1] - ptsRef[i * 3 + 1],
      ptsCmp[i * 3 + 2] - ptsRef[i * 3 + 2]
    );
    map[i] = (d / diag) * 100.0;
  }
  return map;
}

/* ---------- Custom File Parsers (.obj & .npy) & Export ---------- */

function parseGridObjText(text) {
  const verts = [];
  const lines = text.split(/\r?\n/);
  for (const line of lines) {
    if (line.startsWith("v ")) {
      const parts = line.trim().split(/\s+/);
      if (parts.length >= 4) {
        verts.push(parseFloat(parts[1]), parseFloat(parts[2]), parseFloat(parts[3]));
      }
    }
  }
  if (verts.length !== TOTAL_VERTS * 3) {
    throw new Error(`Expected 4,096 vertices (64×64 grid), got ${verts.length / 3}`);
  }
  return new Float64Array(verts);
}

function parseGridNpyBuffer(buffer) {
  const bytes = new Uint8Array(buffer);
  if (bytes[0] !== 0x93 || String.fromCharCode(...bytes.slice(1, 6)) !== "NUMPY") {
    throw new Error("Invalid .npy file header.");
  }
  const major = bytes[6];
  const view = new DataView(buffer);
  const headerLen = major === 1 ? view.getUint16(8, true) : view.getUint32(8, true);
  const offset = (major === 1 ? 10 : 12) + headerLen;
  const headerStr = new TextDecoder("ascii").decode(bytes.slice(major === 1 ? 10 : 12, offset));
  if (headerStr.includes("<f4")) {
    const f32 = new Float32Array(buffer, offset);
    if (f32.length < TOTAL_VERTS * 3) throw new Error("Expected (64,64,3) float32 .npy.");
    const out = new Float64Array(TOTAL_VERTS * 3);
    for (let i = 0; i < TOTAL_VERTS * 3; i++) out[i] = f32[i];
    return out;
  }
  if (headerStr.includes("<f8")) {
    const f64 = new Float64Array(buffer, offset);
    if (f64.length < TOTAL_VERTS * 3) throw new Error("Expected (64,64,3) float64 .npy.");
    return new Float64Array(f64.subarray(0, TOTAL_VERTS * 3));
  }
  throw new Error("Unsupported .npy dtype; please use little-endian float32 (<f4) or float64 (<f8).");
}

function downloadObjText(filename, pts) {
  const lines = [];
  for (let i = 0; i < TOTAL_VERTS; i++) {
    lines.push(`v ${pts[i * 3].toFixed(6)} ${pts[i * 3 + 1].toFixed(6)} ${pts[i * 3 + 2].toFixed(6)}`);
  }
  for (let i = 0; i < GRID_N - 1; i++) {
    for (let j = 1; j < GRID_N; j++) {
      lines.push(`f ${i * GRID_N + j} ${i * GRID_N + j + 1} ${(i + 1) * GRID_N + j + 1} ${(i + 1) * GRID_N + j}`);
    }
  }
  const blob = new Blob([lines.join("\n")], { type: "text/plain;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.style.display = "none";
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

/* ---------- Browser ONNX Runtime Engine ---------- */

class GSONetOnnxEngine {
  constructor(modelsBase, fallbackModelsBase, availableOnnx = []) {
    this.modelsBase = modelsBase;
    this.fallbackModelsBase = fallbackModelsBase || "";
    this.availableOnnx = new Set(availableOnnx);
    this.sessions = new Map();
    this.pending = new Map();
  }

  hasModel(fileName) {
    return this.availableOnnx.size === 0 || this.availableOnnx.has(fileName);
  }

  async loadModel(fileName, onStatus) {
    if (this.sessions.has(fileName)) return { session: this.sessions.get(fileName), source: "ONNX WASM" };
    if (this.pending.has(fileName)) return this.pending.get(fileName);

    const job = (async () => {
      if (typeof window.ort === "undefined") {
        throw new Error("onnxruntime-web not loaded");
      }
      window.ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
      window.ort.env.wasm.numThreads = 1;
      const opts = { executionProviders: ["wasm"], graphOptimizationLevel: "all" };
      const primaryUrl = `${this.modelsBase}/${fileName}`;
      try {
        if (onStatus) onStatus(`Loading ${fileName} (11.4 MB)...`);
        const session = await window.ort.InferenceSession.create(primaryUrl, opts);
        this.sessions.set(fileName, session);
        return { session, source: "ONNX WASM" };
      } catch (primaryErr) {
        if (this.fallbackModelsBase && this.fallbackModelsBase !== this.modelsBase) {
          const fbUrl = `${this.fallbackModelsBase}/${fileName}`;
          if (onStatus) onStatus(`Streaming ${fileName} from Hugging Face Hub...`);
          const session = await window.ort.InferenceSession.create(fbUrl, opts);
          this.sessions.set(fileName, session);
          return { session, source: "HF ONNX WASM" };
        }
        throw primaryErr;
      }
    })();

    this.pending.set(fileName, job);
    try {
      return await job;
    } catch (err) {
      this.pending.delete(fileName);
      throw err;
    }
  }

  async runSingle3D(pts, fileName, onStatus) {
    const { session, source } = await this.loadModel(fileName, onStatus);
    const { norm, scaleM, centroid } = normalizeGrid(pts);
    const chw = new Float32Array(3 * TOTAL_VERTS);
    for (let i = 0; i < TOTAL_VERTS; i++) {
      chw[i] = norm[i * 3];
      chw[TOTAL_VERTS + i] = norm[i * 3 + 1];
      chw[2 * TOTAL_VERTS + i] = norm[i * 3 + 2];
    }
    const tensor = new window.ort.Tensor("float32", chw, [1, 3, GRID_N, GRID_N]);
    const outMap = await session.run({ [session.inputNames[0]]: tensor });
    const rawOut = outMap[session.outputNames[0]].data;

    const pred = new Float64Array(TOTAL_VERTS * 3);
    for (let i = 0; i < TOTAL_VERTS; i++) {
      pred[i * 3] = rawOut[i] * scaleM + centroid[0];
      pred[i * 3 + 1] = rawOut[TOTAL_VERTS + i] * scaleM + centroid[1];
      pred[i * 3 + 2] = rawOut[2 * TOTAL_VERTS + i] * scaleM + centroid[2];
    }
    return { pts: pred, source };
  }

  async runFlatten2D(pts, fileName, onStatus) {
    const { norm, scaleM } = normalizeGrid(pts);
    const init2d = initialProjection(norm);
    const makeAnalytical = () => {
      const fallback3 = new Float64Array(TOTAL_VERTS * 3);
      for (let i = 0; i < TOTAL_VERTS; i++) {
        fallback3[i * 3] = init2d[i * 2] * scaleM;
        fallback3[i * 3 + 1] = init2d[i * 2 + 1] * scaleM;
        fallback3[i * 3 + 2] = 0.0;
      }
      return { pts: fallback3, source: "Flatten-Init Analytical", usedFallbackInit: true };
    };
    if (!this.hasModel(fileName) && !this.fallbackModelsBase) {
      return makeAnalytical();
    }
    try {
      const { session, source } = await this.loadModel(fileName, onStatus);
      const chw = new Float32Array(3 * TOTAL_VERTS);
      for (let i = 0; i < TOTAL_VERTS; i++) {
        chw[i] = norm[i * 3];
        chw[TOTAL_VERTS + i] = norm[i * 3 + 1];
        chw[2 * TOTAL_VERTS + i] = norm[i * 3 + 2];
      }
      const tensor = new window.ort.Tensor("float32", chw, [1, 3, GRID_N, GRID_N]);
      const outMap = await session.run({ [session.inputNames[0]]: tensor });
      const delta = outMap[session.outputNames[0]].data;
      const out3 = new Float64Array(TOTAL_VERTS * 3);
      for (let i = 0; i < TOTAL_VERTS; i++) {
        out3[i * 3] = (delta[i] + init2d[i * 2]) * scaleM;
        out3[i * 3 + 1] = (delta[TOTAL_VERTS + i] + init2d[i * 2 + 1]) * scaleM;
        out3[i * 3 + 2] = 0.0;
      }
      return { pts: out3, source, usedFallbackInit: false };
    } catch {
      return makeAnalytical();
    }
  }
}

/* ---------- Clean Paper-Faithful 3D Input -> Model Output Showcase ---------- */

export class GSONetShowcase {
  constructor(rootEl) {
    this.root = rootEl;
    this.config = getConfig();
    this.engine = new GSONetOnnxEngine(
      this.config.modelsBase,
      this.config.fallbackModelsBase,
      this.config.availableOnnx || []
    );
    this.manifest = null;
    this.binCache = new Map();

    // Clean Showcase State
    this.task = "developable"; // "developable" | "flatten" | "denoise"
    this.caseIdx = 0;
    this.devMethod = "net_cf"; // "tno" | "net_s" | "net_c" | "net_cf"
    this.flatMethod = "net_w"; // "init" | "tno" | "net" | "net_w"
    this.denNoise = "0.010";   // "0.001" | "0.005" | "0.010" | "0.015"
    this.leftMode = "input";   // "input" | "baseline" ("tno" or "clean")
    this.shading = "paper_heat"; // "paper_heat" | "paper_mesh" | "curvature"
    this.autoRotate = false;

    this.customMode = false;
    this.customName = "";
    this.customPts = null;
    this.cleanRefPts = null;
    this.rawInputPts = null;
    this.leftPts = null;
    this.rightPts = null;
    this.lastOnnxMs = 0;
    this.lastRunMode = "Paper Precomputed Output";
    this.viewNorm = { cx: 0, cy: 0, cz: 0, invScale: 1.0 };

    this.initThree();
    this.bindUI();
    this.loadManifest();
  }

  _buildSubScene() {
    const s = new THREE.Scene();
    s.background = new THREE.Color(0xf6f3ec);
    s.add(new THREE.HemisphereLight(0xfffdf8, 0xc8c0b4, 0.96));
    const key = new THREE.DirectionalLight(0xffffff, 1.02);
    key.position.set(3.2, 4.4, 3.0);
    s.add(key);
    const rim = new THREE.DirectionalLight(0xdce6f5, 0.48);
    rim.position.set(-3.0, 2.0, -2.5);
    s.add(rim);
    const grid = new THREE.GridHelper(3.2, 16, 0xddd4c8, 0xeae3d9);
    grid.position.y = -0.96;
    s.add(grid);
    return s;
  }

  _clearGroup(group) {
    while (group.children.length > 0) {
      const c = group.children.pop();
      if (c.geometry) c.geometry.dispose();
      if (c.material) c.material.dispose();
    }
  }

  initThree() {
    this.canvasWrap = this.root.querySelector("#studio-canvas-wrap");
    const w = this.canvasWrap.clientWidth || 1000;
    const h = this.canvasWrap.clientHeight || 500;

    this.sceneLeft = this._buildSubScene();
    this.sceneRight = this._buildSubScene();
    this.groupLeft = new THREE.Group();
    this.groupRight = new THREE.Group();
    this.sceneLeft.add(this.groupLeft);
    this.sceneRight.add(this.groupRight);

    this.camera = new THREE.PerspectiveCamera(40, (w * 0.5) / h, 0.05, 100);
    this.camera.position.set(1.85, 1.38, 2.15);

    this.renderer = new THREE.WebGLRenderer({
      antialias: true,
      powerPreference: "high-performance",
      preserveDrawingBuffer: true,
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(w, h);
    this.canvasWrap.appendChild(this.renderer.domElement);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;

    const ro = new ResizeObserver(() => {
      const cw = this.canvasWrap.clientWidth;
      const ch = this.canvasWrap.clientHeight;
      if (cw > 0 && ch > 0) {
        this.renderer.setSize(cw, ch);
        this._renderFrame();
      }
    });
    ro.observe(this.canvasWrap);

    const animate = () => {
      requestAnimationFrame(animate);
      this.controls.autoRotate = this.autoRotate;
      this.controls.autoRotateSpeed = 1.25;
      this.controls.update();
      this._renderFrame();
    };
    animate();
  }

  _renderFrame() {
    if (!this.renderer || !this.canvasWrap) return;
    const cw = this.canvasWrap.clientWidth || 1000;
    const ch = this.canvasWrap.clientHeight || 500;
    const halfW = Math.max(1, Math.floor(cw / 2));
    const asp = halfW / Math.max(ch, 1);
    if (Math.abs(this.camera.aspect - asp) > 1e-4) {
      this.camera.aspect = asp;
      this.camera.updateProjectionMatrix();
    }
    this.renderer.setScissorTest(true);
    this.renderer.setViewport(0, 0, halfW, ch);
    this.renderer.setScissor(0, 0, halfW, ch);
    this.renderer.render(this.sceneLeft, this.camera);

    const rightW = cw - halfW;
    this.renderer.setViewport(halfW, 0, rightW, ch);
    this.renderer.setScissor(halfW, 0, rightW, ch);
    this.renderer.render(this.sceneRight, this.camera);
    this.renderer.setScissorTest(false);
  }

  bindUI() {
    const q = (sel) => this.root.querySelector(sel);

    this.root.querySelectorAll("[data-task-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const t = btn.dataset.taskMode;
        if (t === this.task && !this.customMode) return;
        this.task = t;
        this.caseIdx = 0;
        this.customMode = false;
        this.leftMode = "input";
        this.syncControls();
        this.loadActiveCase();
      });
    });

    this.root.querySelectorAll("[data-dev-method]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.devMethod = btn.dataset.devMethod;
        if (this.devMethod === "tno" && this.leftMode === "baseline") {
          this.leftMode = "input";
        }
        this.syncControls();
        if (this.customMode) this.runCustomOnnx();
        else this.loadActiveCase();
      });
    });

    this.root.querySelectorAll("[data-flat-method]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.flatMethod = btn.dataset.flatMethod;
        if (this.flatMethod === "tno" && this.leftMode === "baseline") {
          this.leftMode = "input";
        }
        this.syncControls();
        if (this.customMode) this.runCustomOnnx();
        else this.loadActiveCase();
      });
    });

    this.root.querySelectorAll("[data-den-noise]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.denNoise = btn.dataset.denNoise;
        this.customMode = false;
        this.syncControls();
        this.loadActiveCase();
      });
    });

    this.root.querySelectorAll("[data-left-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        if (this.customMode && btn.dataset.leftMode === "baseline") return;
        this.leftMode = btn.dataset.leftMode;
        if (this.leftMode === "baseline") {
          if (this.task === "developable" && this.devMethod === "tno") this.devMethod = "net_cf";
          if (this.task === "flatten" && this.flatMethod === "tno") this.flatMethod = "net_w";
        }
        this.syncControls();
        this.loadActiveCase();
      });
    });

    this.root.querySelectorAll("[data-shading]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.shading = btn.dataset.shading;
        this.syncControls();
        this.renderScenes();
      });
    });

    q("#btn-auto-rotate")?.addEventListener("click", (e) => {
      this.autoRotate = !this.autoRotate;
      e.currentTarget.classList.toggle("active", this.autoRotate);
    });

    q("#btn-reset-cam")?.addEventListener("click", () => {
      this.camera.position.set(1.85, 1.38, 2.15);
      this.controls.target.set(0, 0, 0);
      this.controls.update();
    });

    q("#btn-export-out")?.addEventListener("click", () => {
      if (!this.rightPts) return;
      const c = (!this.customMode && this.manifest) ? (this.manifest[this.task] || [])[this.caseIdx] : null;
      const tag = this.customMode ? "custom" : (c ? c.id : "case");
      const m = this.task === "developable" ? this.devMethod : (this.task === "flatten" ? this.flatMethod : `s${this.denNoise}`);
      downloadObjText(`gso_${this.task}_${tag}_${m}.obj`, this.rightPts);
    });

    const uploadEl = q("#studio-file-upload");
    if (uploadEl) {
      uploadEl.addEventListener("change", async (e) => {
        const f = e.target.files?.[0];
        if (!f) return;
        try {
          this.setStatus(`Parsing custom mesh "${f.name}"...`);
          const pts = f.name.toLowerCase().endsWith(".npy")
            ? parseGridNpyBuffer(await f.arrayBuffer())
            : parseGridObjText(await f.text());
          this.customMode = true;
          this.customName = f.name;
          this.customPts = pts;
          this.leftMode = "input";
          this.syncControls();
          this.renderCaseGallery();
          this.renderScoreboard();
          await this.runCustomOnnx();
        } catch (err) {
          this.setStatus(`File error: ${err.message}`, true);
        }
        e.target.value = "";
      });
    }
  }

  selectFromExternal(task, method, sigma) {
    if (task && ["developable", "flatten", "denoise"].includes(task)) {
      this.task = task;
      this.caseIdx = 0;
      this.customMode = false;
      this.leftMode = "input";
    }
    if (task === "developable" && method && method !== "input") this.devMethod = method;
    if (task === "flatten" && method) this.flatMethod = method;
    if (task === "denoise" && sigma) this.denNoise = sigma;
    this.syncControls();
    this.loadActiveCase();
  }

  syncControls() {
    const q = (sel) => this.root.querySelector(sel);
    this.root.querySelectorAll("[data-task-mode]").forEach((b) => b.classList.toggle("active", b.dataset.taskMode === this.task));
    q("#bar-methods-dev")?.classList.toggle("hidden", this.task !== "developable");
    q("#bar-methods-flat")?.classList.toggle("hidden", this.task !== "flatten");
    q("#bar-methods-den")?.classList.toggle("hidden", this.task !== "denoise");

    this.root.querySelectorAll("[data-dev-method]").forEach((b) => b.classList.toggle("active", b.dataset.devMethod === this.devMethod));
    this.root.querySelectorAll("[data-flat-method]").forEach((b) => b.classList.toggle("active", b.dataset.flatMethod === this.flatMethod));
    this.root.querySelectorAll("[data-den-noise]").forEach((b) => b.classList.toggle("active", b.dataset.denNoise === this.denNoise));
    this.root.querySelectorAll("[data-shading]").forEach((b) => b.classList.toggle("active", b.dataset.shading === this.shading));
    this.root.querySelectorAll("[data-left-mode]").forEach((b) => b.classList.toggle("active", b.dataset.leftMode === this.leftMode));

    const baseBtn = q('[data-left-mode="baseline"]');
    if (baseBtn) {
      baseBtn.disabled = this.customMode;
      if (this.task === "developable") baseBtn.textContent = "TNO (38.3s) vs. Ours";
      else if (this.task === "flatten") baseBtn.textContent = "TNO (4.2s) vs. Ours";
      else baseBtn.textContent = "Clean GT vs. Denoised";
    }
  }

  setStatus(msg, isError = false, isLive = false) {
    const el = this.root.querySelector("#studio-status");
    if (!el) return;
    el.textContent = msg;
    el.classList.toggle("is-error", isError);
    el.classList.toggle("is-live", isLive && !isError);
  }

  async loadManifest() {
    try {
      this.setStatus("Loading paper 3D benchmark cases...");
      const res = await fetch(`${this.config.assetsBase}/manifest.json`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      this.manifest = await res.json();
      this.syncControls();
      await this.loadActiveCase();
    } catch (err) {
      this.setStatus(`Failed to load manifest: ${err.message}`, true);
    }
  }

  async fetchBinMesh(relPath) {
    if (this.binCache.has(relPath)) return this.binCache.get(relPath);
    const res = await fetch(`${this.config.assetsBase}/${relPath}`);
    if (!res.ok) throw new Error(`Mesh fetch failed (${relPath})`);
    const buf = await res.arrayBuffer();
    const f32 = new Float32Array(buf);
    const f64 = new Float64Array(f32.length);
    for (let i = 0; i < f32.length; i++) f64[i] = f32[i];
    this.binCache.set(relPath, f64);
    return f64;
  }

  _updateViewNorm(pts) {
    const { scaleM, centroid } = normalizeGrid(pts);
    this.viewNorm = {
      cx: centroid[0],
      cy: centroid[1],
      cz: centroid[2],
      invScale: 0.92 / Math.max(scaleM, 1e-8),
    };
  }

  async loadActiveCase() {
    if (!this.manifest) return;
    const c = (this.manifest[this.task] || [])[this.caseIdx];
    if (!c) return;

    try {
      this.setStatus(`Loading ${c.title}...`);
      let rawRel, leftRel, rightRel;
      if (this.task === "developable") {
        rawRel = c.methods.input.file;
        leftRel = this.leftMode === "baseline" ? c.methods.tno.file : rawRel;
        rightRel = (c.methods[this.devMethod] || c.methods.net_cf).file;
      } else if (this.task === "flatten") {
        rawRel = c.methods.input.file;
        leftRel = this.leftMode === "baseline" ? c.methods.tno.file : rawRel;
        rightRel = (c.methods[this.flatMethod] || c.methods.net_w).file;
      } else {
        const lvl = c.levels[this.denNoise] || c.levels["0.010"];
        rawRel = c.clean_file;
        leftRel = this.leftMode === "baseline" ? c.clean_file : lvl.noisy_file;
        rightRel = lvl.opt_file;
      }

      const [rawPts, lPts, rPts] = await Promise.all([
        this.fetchBinMesh(rawRel),
        this.fetchBinMesh(leftRel),
        this.fetchBinMesh(rightRel),
      ]);
      this.rawInputPts = rawPts;
      this.cleanRefPts = rawPts;
      this.leftPts = lPts;
      this.rightPts = rPts;
      this.lastOnnxMs = 0;
      this.lastRunMode = "Paper Result";
      this._updateViewNorm(rawPts);

      this.renderCaseGallery();
      this.renderScoreboard();
      this.renderScenes();
      const noteEl = this.root.querySelector("#studio-case-desc");
      if (noteEl) noteEl.textContent = c.desc;
      this.setStatus(`${c.title} · Authentic AAAI 2024 Input & Output Meshes`);
    } catch (err) {
      this.setStatus(`Load error: ${err.message}`, true);
    }
  }

  async runCustomOnnx() {
    if (!this.customPts) return;
    try {
      const t0 = performance.now();
      this.rawInputPts = this.customPts;
      this.cleanRefPts = this.customPts;
      this.leftPts = this.customPts;
      this._updateViewNorm(this.customPts);

      let customBanner = "";
      if (this.task === "developable") {
        if (this.devMethod === "net_s") {
          const r = await this.engine.runSingle3D(this.customPts, "Developable_Net-S.onnx", (m) => this.setStatus(m));
          this.rightPts = r.pts;
          this.lastRunMode = `${r.source} · Net-S`;
        } else if (this.devMethod === "net_c") {
          const r = await this.engine.runSingle3D(this.customPts, "Developable_Net-C.onnx", (m) => this.setStatus(m));
          this.rightPts = r.pts;
          this.lastRunMode = `${r.source} · Net-C`;
        } else {
          const r1 = await this.engine.runSingle3D(this.customPts, "Developable_Net-C.onnx", (m) => this.setStatus(m));
          const r2 = await this.engine.runSingle3D(r1.pts, "Developable_Net-F.onnx", (m) => this.setStatus(m));
          this.rightPts = r2.pts;
          this.lastRunMode = `${r2.source} · Net-CF`;
        }
      } else if (this.task === "flatten") {
        const fn = this.flatMethod === "net" ? "Flatten_Net.onnx" : "Flatten_Net-W.onnx";
        const r = await this.engine.runFlatten2D(this.customPts, fn, (m) => this.setStatus(m));
        this.rightPts = r.pts;
        this.lastRunMode = r.usedFallbackInit ? "Flatten-Init (Analytical)" : `${r.source} · ${fn}`;
        if (r.usedFallbackInit) {
          customBanner = "Custom Flatten uses Flatten-Init preview (only Developable & Stage-1 ONNX weights are bundled)";
        }
      } else {
        const r = await this.engine.runSingle3D(this.customPts, "pretrained_auto_en-de.onnx", (m) => this.setStatus(m));
        this.rightPts = r.pts;
        this.lastRunMode = `${r.source} · Stage-1 Fair-UNet`;
      }

      this.lastOnnxMs = performance.now() - t0;
      this.renderScenes();
      this.setStatus(
        customBanner || `Custom Mesh (${this.customName}) · ${this.lastRunMode} (${this.lastOnnxMs.toFixed(1)} ms)`,
        false,
        true
      );
    } catch (err) {
      this.setStatus(`ONNX inference error: ${err.message}`, true);
    }
  }

  renderCaseGallery() {
    const strip = this.root.querySelector("#studio-case-gallery");
    if (!strip || !this.manifest) return;
    const list = this.manifest[this.task] || [];
    strip.innerHTML = list
      .map((item, idx) => {
        const thumbUrl = item.thumb ? `${this.config.assetsBase}/${item.thumb}` : "";
        let sub = "";
        if (this.task === "developable") sub = `Net-CF d_H ${item.methods.net_cf.dh_pct.toFixed(2)}%`;
        else if (this.task === "flatten") sub = `Net-W Iso ${item.methods.net_w.iso_cell.toExponential(1)}`;
        else sub = `Clean K_A=${item.ka_clean.toFixed(2)}`;
        const isAct = !this.customMode && idx === this.caseIdx;
        return `<button type="button" class="case-thumb-card ${isAct ? "active" : ""}" data-gallery-idx="${idx}">
          ${thumbUrl ? `<img src="${thumbUrl}" alt="${item.title}" loading="lazy" />` : ""}
          <span class="case-thumb-title">${item.title.replace("Case ", "")}</span>
          <span class="case-thumb-sub">${sub}</span>
        </button>`;
      })
      .join("");

    strip.querySelectorAll("[data-gallery-idx]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.caseIdx = parseInt(btn.dataset.galleryIdx, 10);
        this.customMode = false;
        this.syncControls();
        this.loadActiveCase();
      });
    });
  }

  renderScoreboard() {
    const box = this.root.querySelector("#case-scoreboard");
    if (!box || !this.manifest) return;
    if (this.customMode) {
      box.innerHTML = `<div class="scoreboard-head"><span>Custom Uploaded Mesh: <strong>${this.customName}</strong></span><span>Browser ONNX WASM Active</span></div>`;
      return;
    }
    const c = (this.manifest[this.task] || [])[this.caseIdx];
    if (!c) return;

    if (this.task === "developable") {
      const order = ["input", "tno", "net_s", "net_c", "net_cf"];
      const rows = order
        .map((k) => {
          const m = c.methods[k];
          const sel = this.devMethod === k ? "is-selected" : "";
          return `<tr class="${sel}" data-pick-method="${k}">
            <td>${m.label}</td>
            <td>${m.ka.toFixed(4)}</td>
            <td>${m.ka_reduction_pct.toFixed(2)}%</td>
            <td>${m.dh_pct.toFixed(3)}%</td>
          </tr>`;
        })
        .join("");
      box.innerHTML = `
        <div class="scoreboard-head">
          <span><strong>${c.title}</strong> &mdash; Per-Method Result Comparison (Click row to switch Right Output)</span>
          <span>Exact metrics matching AAAI 2024 evaluate_metric.py</span>
        </div>
        <div class="table-scroll">
          <table class="scoreboard-table">
            <thead><tr><th>Method</th><th>Gaussian K<sub>A</sub> &darr;</th><th>Curvature Reduction K<sub>A-r</sub> &uarr;</th><th>Hausdorff d<sub>H</sub> &darr;</th></tr></thead>
            <tbody>${rows}</tbody>
          </table>
        </div>`;
      box.querySelectorAll("[data-pick-method]").forEach((tr) => {
        tr.addEventListener("click", () => {
          const k = tr.dataset.pickMethod;
          if (k === "input") return;
          this.devMethod = k;
          this.syncControls();
          this.loadActiveCase();
        });
      });
    } else if (this.task === "flatten") {
      const order = ["init", "tno", "net", "net_w"];
      const rows = order
        .map((k) => {
          const m = c.methods[k];
          const sel = this.flatMethod === k ? "is-selected" : "";
          return `<tr class="${sel}" data-pick-method="${k}">
            <td>${m.label}</td>
            <td>${m.iso_cell.toExponential(3)}</td>
            <td>${m.iso_reduction_pct.toFixed(2)}%</td>
          </tr>`;
        })
        .join("");
      box.innerHTML = `
        <div class="scoreboard-head">
          <span><strong>${c.title}</strong> &mdash; 3D&rarr;2D Flattening Comparison (Click row to inspect)</span>
          <span>Isometric distortion loss<sub>iso-cell</sub></span>
        </div>
        <div class="table-scroll">
          <table class="scoreboard-table">
            <thead><tr><th>Method</th><th>loss<sub>iso-cell</sub> &darr;</th><th>Loss Reduction vs. Init &uarr;</th></tr></thead>
            <tbody>${rows}</tbody>
          </table>
        </div>`;
      box.querySelectorAll("[data-pick-method]").forEach((tr) => {
        tr.addEventListener("click", () => {
          this.flatMethod = tr.dataset.pickMethod;
          this.syncControls();
          this.loadActiveCase();
        });
      });
    } else {
      const sigmas = ["0.001", "0.005", "0.010", "0.015"];
      const rows = sigmas
        .map((s) => {
          const lv = c.levels[s];
          const sel = this.denNoise === s ? "is-selected" : "";
          return `<tr class="${sel}" data-pick-sigma="${s}">
            <td>Gaussian Noise &sigma; = ${s}</td>
            <td>${lv.normal_noisy_deg.toFixed(2)}&deg;</td>
            <td>${lv.normal_opt_deg.toFixed(2)}&deg;</td>
            <td>${lv.normal_reduction_pct.toFixed(2)}%</td>
            <td>${lv.dh_pct.toFixed(3)}%</td>
          </tr>`;
        })
        .join("");
      box.innerHTML = `
        <div class="scoreboard-head">
          <span><strong>${c.title}</strong> &mdash; Denoising Performance Across Noise Scales (Click row to switch &sigma;)</span>
          <span>Average Face Normal Error &theta; &amp; Deviation d<sub>H</sub></span>
        </div>
        <div class="table-scroll">
          <table class="scoreboard-table">
            <thead><tr><th>Noise Scale</th><th>Noisy Input &theta;</th><th>GSO-Net Denoised &theta; &darr;</th><th>Error Cut &theta;<sub>opt-r</sub> &uarr;</th><th>Hausdorff d<sub>H</sub> &darr;</th></tr></thead>
            <tbody>${rows}</tbody>
          </table>
        </div>`;
      box.querySelectorAll("[data-pick-sigma]").forEach((tr) => {
        tr.addEventListener("click", () => {
          this.denNoise = tr.dataset.pickSigma;
          this.syncControls();
          this.loadActiveCase();
        });
      });
    }
  }

  _buildGridGroup(group, pts, scalarMap, vmax, opts = {}) {
    this._clearGroup(group);
    const { isFlat2d = false } = opts;

    let cx = this.viewNorm.cx, cy = this.viewNorm.cy, cz = this.viewNorm.cz;
    if (isFlat2d) {
      let mx = 0, my = 0;
      for (let i = 0; i < TOTAL_VERTS; i++) { mx += pts[i * 3]; my += pts[i * 3 + 1]; }
      cx = mx / TOTAL_VERTS; cy = my / TOTAL_VERTS; cz = 0;
    }
    const invScale = this.viewNorm.invScale;

    const posArr = new Float32Array(TOTAL_VERTS * 3);
    for (let i = 0; i < TOTAL_VERTS; i++) {
      posArr[i * 3] = (pts[i * 3] - cx) * invScale;
      posArr[i * 3 + 1] = isFlat2d ? 0.0 : (pts[i * 3 + 2] - cz) * invScale;
      posArr[i * 3 + 2] = -(pts[i * 3 + 1] - cy) * invScale;
    }

    const geom = new THREE.BufferGeometry();
    geom.setAttribute("position", new THREE.BufferAttribute(posArr, 3));
    geom.setIndex(new THREE.BufferAttribute(QUAD_TRIS, 1));
    geom.computeVertexNormals();

    const colArr = new Float32Array(TOTAL_VERTS * 3);
    const invVmax = 1.0 / Math.max(vmax || 1e-6, 1e-9);

    for (let i = 0; i < TOTAL_VERTS; i++) {
      if (this.shading === "paper_mesh") {
        // Cool metallic-slate tone matching Figs. 7-9
        colArr[i * 3] = 0.72;
        colArr[i * 3 + 1] = 0.76;
        colArr[i * 3 + 2] = 0.83;
      } else if (this.shading === "paper_heat") {
        const t = (scalarMap ? scalarMap[i] : 0) * invVmax;
        const [r, g, b] = sampleStops(t, PAPER_HEAT_STOPS);
        colArr[i * 3] = r; colArr[i * 3 + 1] = g; colArr[i * 3 + 2] = b;
      } else {
        const t = (scalarMap ? scalarMap[i] : 0) * invVmax;
        const [r, g, b] = sampleStops(t, CURV_HEAT_STOPS);
        colArr[i * 3] = r; colArr[i * 3 + 1] = g; colArr[i * 3 + 2] = b;
      }
    }
    geom.setAttribute("color", new THREE.BufferAttribute(colArr, 3));

    const mat = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: this.shading === "paper_mesh" ? 0.44 : 0.62,
      metalness: this.shading === "paper_mesh" ? 0.14 : 0.04,
      side: THREE.DoubleSide,
    });
    group.add(new THREE.Mesh(geom, mat));

    // Quad wireframe overlay matching Figs. 7-9 paper renders
    const wGeo = new THREE.BufferGeometry();
    wGeo.setAttribute("position", new THREE.BufferAttribute(posArr, 3));
    wGeo.setIndex(new THREE.BufferAttribute(GRID_WIRE_INDICES, 1));
    const wireOpacity = this.shading === "paper_mesh" ? 0.34 : 0.22;
    group.add(new THREE.LineSegments(wGeo, new THREE.LineBasicMaterial({ color: 0x1b222c, transparent: true, opacity: wireOpacity })));

    const bGeo = new THREE.BufferGeometry();
    bGeo.setAttribute("position", new THREE.BufferAttribute(posArr, 3));
    bGeo.setIndex(new THREE.BufferAttribute(BOUNDARY_INDICES, 1));
    group.add(new THREE.LineSegments(bGeo, new THREE.LineBasicMaterial({ color: 0x171c23, transparent: true, opacity: 0.72 })));
  }

  renderScenes() {
    if (!this.leftPts || !this.rightPts || !this.rawInputPts) return;
    const raw = this.rawInputPts;
    const lPts = this.leftPts;
    const rPts = this.rightPts;
    const c = (!this.customMode && this.manifest) ? (this.manifest[this.task] || [])[this.caseIdx] : null;
    const setTxt = (sel, txt) => { const el = this.root.querySelector(sel); if (el) el.textContent = txt; };

    if (this.task === "developable") {
      const kL = computeGaussianCurvature(lPts);
      const kR = computeGaussianCurvature(rPts);
      const kRaw = c ? c.methods.input.ka : computeGaussianCurvature(raw).mean;

      let leftScalar, rightScalar, vmax, legendHtml;
      if (this.shading === "paper_heat") {
        leftScalar = this.leftMode === "baseline" ? computeVertexDeviationPct(raw, lPts) : new Float64Array(TOTAL_VERTS);
        rightScalar = computeVertexDeviationPct(raw, rPts);
        vmax = 3.0;
        legendHtml = `<span class="legend-title">Shape Deviation d<sub>H</sub> (Fig. 7):</span><span class="legend-bar legend-paper-heat"></span><span>0.0% (Exact Match) &rarr; 3.0%+ Deformation</span>`;
      } else if (this.shading === "curvature") {
        leftScalar = kL.map;
        rightScalar = kR.map;
        vmax = Math.max(Float64Array.from(computeGaussianCurvature(raw).map).sort()[Math.floor(TOTAL_VERTS * 0.95)] || 0.5, 0.05);
        legendHtml = `<span class="legend-title">Gaussian Curvature |k<sub>G</sub>|:</span><span class="legend-bar legend-heat"></span><span>0.00 (Developable) &rarr; ${vmax.toFixed(2)}</span>`;
      } else {
        leftScalar = null; rightScalar = null; vmax = 1.0;
        legendHtml = `<span class="legend-title">Paper Quad Mesh (64&times;64):</span><span>Steel-slate surface shading matching AAAI 2024 Figs. 7&ndash;9</span>`;
      }

      this._buildGridGroup(this.groupLeft, lPts, leftScalar, vmax, { isFlat2d: false });
      this._buildGridGroup(this.groupRight, rPts, rightScalar, vmax, { isFlat2d: false });

      // Use exact verified paper metrics whenever viewing paper benchmark cases
      const mL = c ? (this.leftMode === "baseline" ? c.methods.tno : c.methods.input) : null;
      const mR = c ? (c.methods[this.devMethod] || c.methods.net_cf) : null;
      const kaL = mL ? mL.ka : kL.mean;
      const kaR = mR ? mR.ka : kR.mean;
      const dhL = mL ? mL.dh_pct : 0.0;
      const dhR = mR ? mR.dh_pct : computeHausdorffExactApprox(raw, rPts);
      const cutR = mR ? mR.ka_reduction_pct : ((kRaw - kaR) / Math.max(kRaw, 1e-12)) * 100.0;
      const rName = this.devMethod.toUpperCase().replace("_", "-");

      setTxt("#vp-badge-left", this.leftMode === "baseline" ? `TNO (38.3s) · K_A ${kaL.toFixed(4)} | d_H ${dhL.toFixed(3)}%` : `INPUT · K_A ${kaL.toFixed(4)}`);
      setTxt("#vp-badge-right", `${rName} · K_A ${kaR.toFixed(4)} | d_H ${dhR.toFixed(3)}%`);

      setTxt("#hud-l1", this.leftMode === "baseline" ? "TNO vs. Ours K_A" : "Gaussian K_A (In → Out)");
      setTxt("#hud-v1", `${kaL.toFixed(4)} → ${kaR.toFixed(4)}`);
      setTxt("#hud-l2", "Curvature Cut K_A-r");
      setTxt("#hud-v2", `${cutR.toFixed(2)}%`);
      setTxt("#hud-l3", this.leftMode === "baseline" ? "Shape Error d_H (TNO vs. Ours)" : "Hausdorff Deviation d_H");
      setTxt("#hud-v3", this.leftMode === "baseline" ? `${dhL.toFixed(3)}% vs. ${dhR.toFixed(3)}%` : `${dhR.toFixed(3)}%`);
      setTxt("#hud-l4", "Source");
      setTxt("#hud-v4", this.lastOnnxMs > 0 ? `${this.lastRunMode} (${this.lastOnnxMs.toFixed(0)} ms)` : mR?.label || this.lastRunMode);
      this._setLegend(legendHtml);
    } else if (this.task === "flatten") {
      const leftFlat = this.leftMode === "baseline";
      const isoL = leftFlat ? computeIsometricDistortion(raw, lPts) : null;
      const isoR = computeIsometricDistortion(raw, rPts);
      const kL = leftFlat ? null : computeGaussianCurvature(lPts);

      let leftScalar = leftFlat ? isoL.map : kL.map;
      let vmaxLeft = leftFlat ? 0.006 : Math.max(kL.mean * 2.5, 0.1);
      if (this.shading === "paper_mesh") leftScalar = null;

      this._buildGridGroup(this.groupLeft, lPts, leftScalar, vmaxLeft, { isFlat2d: leftFlat });
      this._buildGridGroup(this.groupRight, rPts, this.shading === "paper_mesh" ? null : isoR.map, 0.006, { isFlat2d: true });

      const mL = c && leftFlat ? c.methods.tno : null;
      const mR = c ? (c.methods[this.flatMethod] || c.methods.net_w) : null;
      const isoValR = mR ? mR.iso_cell : isoR.mean;
      const isoValL = mL ? mL.iso_cell : (isoL ? isoL.mean : 0.0);
      const cutPct = mR ? mR.iso_reduction_pct : 0.0;
      const rName = this.flatMethod.toUpperCase().replace("_", "-");

      setTxt("#vp-badge-left", leftFlat ? `2D TNO (4.2s) · Iso ${isoValL.toExponential(2)}` : `3D INPUT · K_A ${(c ? c.methods.input.ka : kL.mean).toFixed(4)}`);
      setTxt("#vp-badge-right", `2D ${rName} · loss_iso-cell ${isoValR.toExponential(2)}`);

      setTxt("#hud-l1", leftFlat ? "2D TNO loss_iso-cell" : "3D Input Curvature K_A");
      setTxt("#hud-v1", leftFlat ? isoValL.toExponential(3) : (c ? c.methods.input.ka : kL.mean).toFixed(4));
      setTxt("#hud-l2", `2D ${rName} loss_iso-cell`);
      setTxt("#hud-v2", isoValR.toExponential(3));
      setTxt("#hud-l3", this.customMode ? "Projection Mode" : "Isometry Cut vs. Init");
      setTxt("#hud-v3", this.customMode ? "Flatten-Init (2D)" : `${cutPct.toFixed(2)}%`);
      setTxt("#hud-l4", "Source");
      setTxt("#hud-v4", this.lastOnnxMs > 0 ? `${this.lastRunMode} (${this.lastOnnxMs.toFixed(0)} ms)` : mR?.label || this.lastRunMode);
      this._setLegend(
        this.shading === "paper_mesh"
          ? `<span class="legend-title">Paper Quad Mesh (64&times;64):</span><span>3D surface &rarr; 2D unfolded mesh matching Paper Fig. 8</span>`
          : `<span class="legend-title">Isometry loss<sub>iso-cell</sub> (Fig. 8):</span><span class="legend-bar ${this.shading === "paper_heat" ? "legend-paper-heat" : "legend-heat"}"></span><span>0.0 &rarr; 6.0e-3</span>`
      );
    } else {
      const ref = this.cleanRefPts || raw;
      const lv = c ? c.levels[this.denNoise] : null;
      const errL = computeNormalError(ref, lPts);
      const errR = computeNormalError(ref, rPts);

      let leftScalar, rightScalar, vmax;
      if (this.shading === "paper_mesh") {
        leftScalar = null; rightScalar = null; vmax = 1.0;
      } else if (this.shading === "curvature") {
        leftScalar = computeGaussianCurvature(lPts).map;
        rightScalar = computeGaussianCurvature(rPts).map;
        vmax = Math.max(Float64Array.from(computeGaussianCurvature(ref).map).sort()[Math.floor(TOTAL_VERTS * 0.95)] || 0.5, 0.1);
      } else {
        leftScalar = errL.map;
        rightScalar = errR.map;
        vmax = Math.max(errL.mean * 1.8, 5.0);
      }

      this._buildGridGroup(this.groupLeft, lPts, leftScalar, vmax, { isFlat2d: false });
      this._buildGridGroup(this.groupRight, rPts, rightScalar, vmax, { isFlat2d: false });

      const degL = this.leftMode === "baseline" ? 0.0 : (lv ? lv.normal_noisy_deg : errL.mean);
      const degR = lv ? lv.normal_opt_deg : errR.mean;
      const cutPct = lv ? lv.normal_reduction_pct : ((errL.mean - errR.mean) / Math.max(errL.mean, 1e-6)) * 100.0;
      const dhR = lv ? lv.dh_pct : computeHausdorffExactApprox(ref, rPts);

      setTxt("#vp-badge-left", this.leftMode === "baseline" ? `CLEAN GT · K_A ${c?.ka_clean?.toFixed(3) || "Ref"}` : `NOISY (σ=${this.denNoise}) · θ ${degL.toFixed(2)}°`);
      setTxt("#vp-badge-right", `GSO-NET DENOISED · θ ${degR.toFixed(2)}° (-${cutPct.toFixed(1)}%)`);

      setTxt("#hud-l1", this.leftMode === "baseline" ? "Clean GT vs. Denoised θ" : "Face Normal Error θ (Noisy → Opt)");
      setTxt("#hud-v1", `${degL.toFixed(2)}° → ${degR.toFixed(2)}°`);
      setTxt("#hud-l2", "Normal Error Reduction");
      setTxt("#hud-v2", `${cutPct.toFixed(2)}%`);
      setTxt("#hud-l3", "Hausdorff Deviation d_H");
      setTxt("#hud-v3", `${dhR.toFixed(3)}%`);
      setTxt("#hud-l4", "Source");
      setTxt("#hud-v4", this.lastOnnxMs > 0 ? `${this.lastRunMode} (${this.lastOnnxMs.toFixed(0)} ms)` : `Paper Denoise_${this.denNoise}`);
      this._setLegend(
        this.shading === "paper_mesh"
          ? `<span class="legend-title">Paper Quad Mesh (64&times;64):</span><span>Clean silhouette recovery from noisy mesh (matching Paper Fig. 9)</span>`
          : `<span class="legend-title">Normal Angle Error &theta;:</span><span class="legend-bar ${this.shading === "paper_heat" ? "legend-paper-heat" : "legend-heat"}"></span><span>0&deg; &rarr; ${vmax.toFixed(1)}&deg;</span>`
      );
    }
    this._renderFrame();
  }

  _setLegend(html) {
    const el = this.root.querySelector("#studio-legend");
    if (el) el.innerHTML = html;
  }
}

document.addEventListener("DOMContentLoaded", () => {
  const studioRoot = document.getElementById("gsonet-studio-root");
  if (studioRoot) {
    window.__gsonetStudio = new GSONetShowcase(studioRoot);
  }
});
