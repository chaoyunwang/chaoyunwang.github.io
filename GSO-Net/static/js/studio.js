import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const GRID_N = 64;
const TOTAL_VERTS = GRID_N * GRID_N;
const QUAD_CELLS = (GRID_N - 1) * (GRID_N - 1);

const HEATMAP_STOPS = [
  [0.00, 30 / 255, 64 / 255, 175 / 255],
  [0.25, 14 / 255, 165 / 255, 233 / 255],
  [0.50, 20 / 255, 184 / 255, 166 / 255],
  [0.75, 245 / 255, 158 / 255, 11 / 255],
  [1.00, 194 / 255, 65 / 255, 12 / 255],
];

const HANDLE_COORDS = [10, 31, 53];
const HANDLE_INDICES = (() => {
  const arr = [];
  for (const r of HANDLE_COORDS) {
    for (const c of HANDLE_COORDS) {
      arr.push(r * GRID_N + c);
    }
  }
  return arr;
})();

function getConfig() {
  return (
    window.GSONET_STUDIO_CONFIG || {
      assetsBase: "./static/studio",
      modelsBase: "./static/models/onnx",
      fallbackModelsBase: "https://huggingface.co/Chao-Yun/GSO-Net/resolve/main/onnx",
    }
  );
}

function sampleRamp(t) {
  const tc = Math.max(0.0, Math.min(1.0, t));
  for (let i = 0; i < HEATMAP_STOPS.length - 1; i++) {
    const a = HEATMAP_STOPS[i];
    const b = HEATMAP_STOPS[i + 1];
    if (tc <= b[0]) {
      const f = (tc - a[0]) / (b[0] - a[0] || 1);
      return [
        a[1] + (b[1] - a[1]) * f,
        a[2] + (b[2] - a[2]) * f,
        a[3] + (b[3] - a[3]) * f,
      ];
    }
  }
  const last = HEATMAP_STOPS[HEATMAP_STOPS.length - 1];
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
  const step = 2; // 32x32 crisp architectural grid lines on the 64x64 mesh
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
  // Always draw outer perimeter at full resolution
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

/* ---------- Exact Geometry Math Matching GSO-Net ---------- */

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

function computeFairnessMap(pts) {
  const interior = new Float64Array((GRID_N - 2) * (GRID_N - 2));
  let sumF = 0;
  for (let i = 1; i < GRID_N - 1; i++) {
    for (let j = 1; j < GRID_N - 1; j++) {
      const c = (i * GRID_N + j) * 3;
      const up = ((i - 1) * GRID_N + j) * 3;
      const dn = ((i + 1) * GRID_N + j) * 3;
      const lf = (i * GRID_N + j - 1) * 3;
      const rt = (i * GRID_N + j + 1) * 3;
      let e2 = 0;
      for (let d = 0; d < 3; d++) {
        const du = pts[up + d] + pts[dn + d] - 2 * pts[c + d];
        const dv = pts[lf + d] + pts[rt + d] - 2 * pts[c + d];
        e2 += du * du + dv * dv;
      }
      const val = Math.sqrt(e2);
      interior[(i - 1) * (GRID_N - 2) + (j - 1)] = val;
      sumF += val;
    }
  }
  return { map: padBoundary64(interior), mean: sumF / ((GRID_N - 2) * (GRID_N - 2)) };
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

function computeHausdorffApproxPct(ptsA, ptsB) {
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (let i = 0; i < TOTAL_VERTS; i++) {
    const x = ptsA[i * 3], y = ptsA[i * 3 + 1], z = ptsA[i * 3 + 2];
    if (x < minX) minX = x; if (x > maxX) maxX = x;
    if (y < minY) minY = y; if (y > maxY) maxY = y;
    if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
  }
  const diag = Math.hypot(maxX - minX, maxY - minY, maxZ - minZ) || 1.0;

  let sumDist = 0;
  const stride = 2; // fast exact subsample check across grid neighborhood
  let count = 0;
  for (let b = 0; b < TOTAL_VERTS; b += stride) {
    const bx = ptsB[b * 3], by = ptsB[b * 3 + 1], bz = ptsB[b * 3 + 2];
    let best2 = Infinity;
    for (let a = 0; a < TOTAL_VERTS; a += stride) {
      const dx = ptsA[a * 3] - bx;
      const dy = ptsA[a * 3 + 1] - by;
      const dz = ptsA[a * 3 + 2] - bz;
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
  let mean = 0;
  for (let i = 0; i < TOTAL_VERTS; i++) {
    const d = Math.hypot(
      ptsCmp[i * 3] - ptsRef[i * 3],
      ptsCmp[i * 3 + 1] - ptsRef[i * 3 + 1],
      ptsCmp[i * 3 + 2] - ptsRef[i * 3 + 2]
    );
    const pct = (d / diag) * 100.0;
    map[i] = pct;
    mean += pct;
  }
  return { map, mean: mean / TOTAL_VERTS };
}

function generateRandomBezierSurface(seed = 101) {
  // Deterministic PRNG (Mulberry32) so every click yields a distinct, reproducible smooth Bezier surface
  let s = seed >>> 0;
  const rand = () => {
    s += 0x6d2b79f5;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t ^= t + Math.imul(t ^ (t >>> 7), 61 | t);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const nCtrl = 5 + Math.floor(rand() * 3); // 5..7 control grid
  const deg = nCtrl - 1;
  const ctrl = new Float64Array(nCtrl * nCtrl * 3);
  for (let i = 0; i < nCtrl; i++) {
    for (let j = 0; j < nCtrl; j++) {
      const idx = (i * nCtrl + j) * 3;
      ctrl[idx] = i + (rand() - 0.5) * 0.65;
      ctrl[idx + 1] = j + (rand() - 0.5) * 0.65;
      ctrl[idx + 2] = (rand() - 0.5) * 3.4;
    }
  }
  const comb = (n, k) => {
    let r = 1;
    for (let d = 1; d <= k; d++) r = (r * (n - k + d)) / d;
    return r;
  };
  const coeffs = Array.from({ length: nCtrl }, (_, i) => comb(deg, i));
  const evalBern = (t) => {
    const b = new Float64Array(nCtrl);
    for (let i = 0; i < nCtrl; i++) {
      b[i] = coeffs[i] * Math.pow(t, i) * Math.pow(1 - t, deg - i);
    }
    return b;
  };
  const bu = Array.from({ length: GRID_N }, (_, u) => evalBern(0.08 + (0.84 * u) / (GRID_N - 1)));
  const bv = Array.from({ length: GRID_N }, (_, v) => evalBern(0.08 + (0.84 * v) / (GRID_N - 1)));

  const raw = new Float64Array(TOTAL_VERTS * 3);
  for (let u = 0; u < GRID_N; u++) {
    const buU = bu[u];
    for (let v = 0; v < GRID_N; v++) {
      const bvV = bv[v];
      let px = 0, py = 0, pz = 0;
      for (let i = 0; i < nCtrl; i++) {
        const wi = buU[i];
        for (let j = 0; j < nCtrl; j++) {
          const w = wi * bvV[j];
          const c = (i * nCtrl + j) * 3;
          px += w * ctrl[c];
          py += w * ctrl[c + 1];
          pz += w * ctrl[c + 2];
        }
      }
      const outIdx = (u * GRID_N + v) * 3;
      raw[outIdx] = px; raw[outIdx + 1] = py; raw[outIdx + 2] = pz;
    }
  }
  return normalizeGrid(raw).norm;
}

/* ---------- Custom File Parsers (.obj & .npy) ---------- */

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
    throw new Error("Invalid .npy file magic header.");
  }
  const major = bytes[6];
  const view = new DataView(buffer);
  const headerLen = major === 1 ? view.getUint16(8, true) : view.getUint32(8, true);
  const offset = (major === 1 ? 10 : 12) + headerLen;
  const headerStr = new TextDecoder("ascii").decode(bytes.slice(major === 1 ? 10 : 12, offset));
  if (headerStr.includes("<f4")) {
    const f32 = new Float32Array(buffer, offset);
    if (f32.length < TOTAL_VERTS * 3) throw new Error("Unexpected .npy tensor size; expected (64,64,3).");
    const out = new Float64Array(TOTAL_VERTS * 3);
    for (let i = 0; i < TOTAL_VERTS * 3; i++) out[i] = f32[i];
    return out;
  }
  if (headerStr.includes("<f8")) {
    const f64 = new Float64Array(buffer, offset);
    if (f64.length < TOTAL_VERTS * 3) throw new Error("Unexpected .npy tensor size; expected (64,64,3).");
    return new Float64Array(f64.subarray(0, TOTAL_VERTS * 3));
  }
  throw new Error("Unsupported .npy dtype; please export little-endian float32 (<f4) or float64 (<f8).");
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
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  a.click();
  URL.revokeObjectURL(a.href);
}

/* ---------- Live ONNX Inference Engine (onnxruntime-web) ---------- */

class GSONetOnnxEngine {
  constructor(modelsBase, fallbackModelsBase) {
    this.modelsBase = modelsBase;
    this.fallbackModelsBase = fallbackModelsBase;
    this.sessions = new Map();
    this.pending = new Map();
  }

  async loadModel(fileName, onStatus) {
    if (this.sessions.has(fileName)) return { session: this.sessions.get(fileName), source: "Live ONNX WASM" };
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
        if (onStatus) onStatus(`Loading ${fileName} (11.4 MB) for live browser WASM...`);
        const session = await window.ort.InferenceSession.create(primaryUrl, opts);
        this.sessions.set(fileName, session);
        return { session, source: "Local ONNX" };
      } catch (primaryErr) {
        if (this.fallbackModelsBase && this.fallbackModelsBase !== this.modelsBase) {
          const fbUrl = `${this.fallbackModelsBase}/${fileName}`;
          if (onStatus) onStatus(`Streaming ${fileName} from Chao-Yun/GSO-Net on HF Hub...`);
          const session = await window.ort.InferenceSession.create(fbUrl, opts);
          this.sessions.set(fileName, session);
          return { session, source: "HF Hub ONNX" };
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
      const fallback3 = new Float64Array(TOTAL_VERTS * 3);
      for (let i = 0; i < TOTAL_VERTS; i++) {
        fallback3[i * 3] = init2d[i * 2] * scaleM;
        fallback3[i * 3 + 1] = init2d[i * 2 + 1] * scaleM;
        fallback3[i * 3 + 2] = 0.0;
      }
      return { pts: fallback3, source: "Flatten-Init Analytical", usedFallbackInit: true };
    }
  }
}

/* ---------- Synchronized Dual-Viewport GSO-Net 3D Studio ---------- */

export class GSONetStudio {
  constructor(rootEl) {
    this.root = rootEl;
    this.config = getConfig();
    this.engine = new GSONetOnnxEngine(this.config.modelsBase, this.config.fallbackModelsBase);
    this.manifest = null;
    this.binCache = new Map();

    // State
    this.task = "developable"; // "developable" | "flatten" | "denoise"
    this.caseIdx = 0;
    this.devMethod = "net_cf"; // "input" | "tno" | "net_s" | "net_c" | "net_cf"
    this.flatMethod = "net_w"; // "init" | "tno" | "net" | "net_w"
    this.denNoise = "0.010";   // "0.001" | "0.005" | "0.010" | "0.015"
    this.denRight = "opt";     // "opt" | "clean"

    this.shading = "heatmap";  // "heatmap" | "normals" | "grid" | "clay"
    this.splitView = true;
    this.autoRotate = false;
    this.showGhost = true;
    this.showHandles = true;

    // Editable geometry state
    this.leftRef = "input";    // "input" | baseline method key (e.g. "tno", "net_s", "init", "clean")
    this.leftOverridePts = null;
    this.bezierSeed = 101;
    this.rawInputPts = null;
    this.cleanRefPts = null;
    this.benchRightPts = null;
    this.deformedInputPts = null;
    this.currentOutputPts = null;
    this.customLoaded = false;

    this.params = { bend: 0, twist: 0, bump: 0, noise: 0 };
    this.handleOffsets = HANDLE_INDICES.map(() => [0, 0, 0]);
    this.lastRunMode = "Paper Benchmark";
    this.lastOnnxMs = 0;
    this.viewNorm = { cx: 0, cy: 0, cz: 0, invScale: 1.0 };

    this.inferTimer = null;
    this.inferRunning = false;
    this.inferQueued = false;

    this.initThree();
    this.bindUI();
    this.loadManifest();
  }

  _buildSubScene() {
    const s = new THREE.Scene();
    s.background = new THREE.Color(0xf6f3ec);
    s.add(new THREE.HemisphereLight(0xfffdf8, 0xc8c0b4, 0.94));
    const key = new THREE.DirectionalLight(0xffffff, 1.05);
    key.position.set(3.2, 4.4, 3.0);
    s.add(key);
    const rim = new THREE.DirectionalLight(0xd9e6f6, 0.50);
    rim.position.set(-3.0, 2.0, -2.5);
    s.add(rim);
    const grid = new THREE.GridHelper(3.4, 17, 0xd8cfc2, 0xe8e1d7);
    grid.position.y = -0.98;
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
    const w = this.canvasWrap.clientWidth || 720;
    const h = this.canvasWrap.clientHeight || 530;

    this.sceneInput = this._buildSubScene();
    this.sceneOutput = this._buildSubScene();
    this.groupInput = new THREE.Group();
    this.groupOutput = new THREE.Group();
    this.handleGroup = new THREE.Group();
    this.sceneInput.add(this.groupInput);
    this.sceneInput.add(this.handleGroup);
    this.sceneOutput.add(this.groupOutput);

    this.handleSpheres = [];
    this.ghostMesh = null;

    this.camera = new THREE.PerspectiveCamera(40, (this.splitView ? w * 0.5 : w) / h, 0.05, 100);
    this.camera.position.set(1.85, 1.42, 2.15);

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

    this.raycaster = new THREE.Raycaster();
    this.pointer = new THREE.Vector2();
    this.draggingHandle = -1;
    this.dragPlane = new THREE.Plane();
    this.dragHitOffset = new THREE.Vector3();
    this._bindPointerHandles();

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
      this.controls.autoRotate = this.autoRotate && this.draggingHandle < 0;
      this.controls.autoRotateSpeed = 1.3;
      this.controls.update();
      this._renderFrame();
    };
    animate();
  }

  _renderFrame() {
    if (!this.renderer || !this.canvasWrap) return;
    const cw = this.canvasWrap.clientWidth || 720;
    const ch = this.canvasWrap.clientHeight || 530;
    if (this.splitView) {
      const halfW = Math.max(1, Math.floor(cw / 2));
      const asp = halfW / Math.max(ch, 1);
      if (Math.abs(this.camera.aspect - asp) > 1e-4) {
        this.camera.aspect = asp;
        this.camera.updateProjectionMatrix();
      }
      this.renderer.setScissorTest(true);
      this.renderer.setViewport(0, 0, halfW, ch);
      this.renderer.setScissor(0, 0, halfW, ch);
      this.renderer.render(this.sceneInput, this.camera);

      const rightW = cw - halfW;
      this.renderer.setViewport(halfW, 0, rightW, ch);
      this.renderer.setScissor(halfW, 0, rightW, ch);
      this.renderer.render(this.sceneOutput, this.camera);
      this.renderer.setScissorTest(false);
    } else {
      const asp = cw / Math.max(ch, 1);
      if (Math.abs(this.camera.aspect - asp) > 1e-4) {
        this.camera.aspect = asp;
        this.camera.updateProjectionMatrix();
      }
      this.renderer.setScissorTest(false);
      this.renderer.setViewport(0, 0, cw, ch);
      this.renderer.render(this.sceneOutput, this.camera);
    }
  }

  _updatePointerForLeftViewport(ev) {
    const rect = this.renderer.domElement.getBoundingClientRect();
    const lx = ev.clientX - rect.left;
    const ly = ev.clientY - rect.top;
    const vw = this.splitView ? rect.width * 0.5 : rect.width;
    if (this.splitView && lx > vw) return false;
    this.pointer.x = (lx / vw) * 2 - 1;
    this.pointer.y = -(ly / rect.height) * 2 + 1;
    return true;
  }

  _worldToView(x, y, z) {
    const { cx, cy, cz, invScale } = this.viewNorm;
    return [
      (x - cx) * invScale,
      (z - cz) * invScale,
      -(y - cy) * invScale,
    ];
  }

  _viewDeltaToWorld(dx, dy, dz) {
    const s = 1.0 / (this.viewNorm.invScale || 1.0);
    return [dx * s, -dz * s, dy * s];
  }

  _bindPointerHandles() {
    const dom = this.renderer.domElement;
    dom.addEventListener("pointerdown", (ev) => {
      if (!this.showHandles || !this.deformedInputPts || this.handleSpheres.length === 0) return;
      if (!this._updatePointerForLeftViewport(ev)) return;
      this.raycaster.setFromCamera(this.pointer, this.camera);
      const hits = this.raycaster.intersectObjects(this.handleSpheres, false);
      if (hits.length > 0) {
        this.draggingHandle = hits[0].object.userData.slot;
        this.controls.enabled = false;
        const camDir = new THREE.Vector3();
        this.camera.getWorldDirection(camDir);
        this.dragPlane.setFromNormalAndCoplanarPoint(camDir, hits[0].object.position);
        const planeHit = new THREE.Vector3();
        this.raycaster.ray.intersectPlane(this.dragPlane, planeHit);
        this.dragHitOffset.copy(hits[0].object.position).sub(planeHit);
        dom.setPointerCapture(ev.pointerId);
        dom.style.cursor = "grabbing";
      }
    });

    dom.addEventListener("pointermove", (ev) => {
      const inLeft = this._updatePointerForLeftViewport(ev);
      this.raycaster.setFromCamera(this.pointer, this.camera);
      if (this.draggingHandle >= 0 && this.rawInputPts) {
        const planeHit = new THREE.Vector3();
        if (this.raycaster.ray.intersectPlane(this.dragPlane, planeHit)) {
          planeHit.add(this.dragHitOffset);
          const vIdx = HANDLE_INDICES[this.draggingHandle];
          const base = this._computeParametricBase();
          const [bx, by, bz] = this._worldToView(base[vIdx * 3], base[vIdx * 3 + 1], base[vIdx * 3 + 2]);
          const [wx, wy, wz] = this._viewDeltaToWorld(planeHit.x - bx, planeHit.y - by, planeHit.z - bz);
          this.handleOffsets[this.draggingHandle] = [wx, wy, wz];
          this.onInputDeformed();
        }
      } else if (inLeft && this.showHandles && this.handleSpheres.length > 0) {
        const hits = this.raycaster.intersectObjects(this.handleSpheres, false);
        dom.style.cursor = hits.length > 0 ? "grab" : "default";
      } else {
        dom.style.cursor = "default";
      }
    });

    const endDrag = (ev) => {
      if (this.draggingHandle >= 0) {
        this.draggingHandle = -1;
        this.controls.enabled = true;
        dom.style.cursor = "default";
        try { dom.releasePointerCapture(ev.pointerId); } catch (_) {}
      }
    };
    dom.addEventListener("pointerup", endDrag);
    dom.addEventListener("pointercancel", endDrag);
  }

  bindUI() {
    const q = (sel) => this.root.querySelector(sel);

    // 3-Task switcher
    this.root.querySelectorAll("[data-task-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const t = btn.dataset.taskMode;
        if (t === this.task) return;
        this.task = t;
        this.caseIdx = 0;
        this.customLoaded = false;
        this.resetDeformationState();
        this._syncTaskChrome();
        this.populateCaseSelect();
        this.loadActiveCase();
      });
    });

    // Case selector
    const caseSel = q("#studio-case-select");
    if (caseSel) {
      caseSel.addEventListener("change", () => {
        this.caseIdx = parseInt(caseSel.value, 10) || 0;
        this.customLoaded = false;
        this.leftRef = "input";
        this.leftOverridePts = null;
        this.resetDeformationState();
        this.loadActiveCase();
      });
    }

    // Method selectors per task
    this.root.querySelectorAll("[data-dev-method]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.devMethod = btn.dataset.devMethod;
        this.root.querySelectorAll("[data-dev-method]").forEach((b) => b.classList.toggle("active", b === btn));
        if (this.hasActiveEdits()) {
          this.scheduleLiveInference();
        } else {
          this.loadActiveCase();
        }
      });
    });

    this.root.querySelectorAll("[data-flat-method]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.flatMethod = btn.dataset.flatMethod;
        this.root.querySelectorAll("[data-flat-method]").forEach((b) => b.classList.toggle("active", b === btn));
        if (this.hasActiveEdits()) {
          this.scheduleLiveInference();
        } else {
          this.loadActiveCase();
        }
      });
    });

    this.root.querySelectorAll("[data-den-noise]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.denNoise = btn.dataset.denNoise;
        this.root.querySelectorAll("[data-den-noise]").forEach((b) => b.classList.toggle("active", b === btn));
        this.resetDeformationState();
        this.loadActiveCase();
      });
    });

    this.root.querySelectorAll("[data-den-right]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.denRight = btn.dataset.denRight;
        this.root.querySelectorAll("[data-den-right]").forEach((b) => b.classList.toggle("active", b === btn));
        if (!this.hasActiveEdits()) this.loadActiveCase();
      });
    });

    // Explicit Run Live ONNX & Unseen Bezier buttons
    const runLiveBtn = q("#btn-run-live-onnx");
    if (runLiveBtn) {
      runLiveBtn.addEventListener("click", () => {
        this.leftRef = "input";
        this.leftOverridePts = null;
        this._syncLeftRefButtons();
        this.runLiveInference();
      });
    }

    const genBezierBtn = q("#btn-gen-bezier");
    if (genBezierBtn) {
      genBezierBtn.addEventListener("click", async () => {
        this.bezierSeed = (this.bezierSeed * 1664525 + 1013904223) >>> 0;
        const pts = generateRandomBezierSurface(this.bezierSeed);
        this.customLoaded = true;
        this.leftRef = "input";
        this.leftOverridePts = null;
        this.rawInputPts = pts;
        this.cleanRefPts = pts;
        this.benchRightPts = new Float64Array(pts);
        this.resetDeformationState();
        this._updateViewNorm(pts);
        this.deformedInputPts = new Float64Array(pts);
        this.renderLeftRefBar();
        this.renderCaseGallery();
        this.renderScoreboard();
        const noteEl = this.root.querySelector("#studio-case-desc");
        if (noteEl) noteEl.textContent = `Synthesized unseen 64×64 random Bézier surface (seed=${this.bezierSeed}) — running live browser ONNX WASM.`;
        await this.runLiveInference();
      });
    }

    // Sliders
    const sliderCfg = [
      ["#slider-bend", "bend", "#val-bend", (v) => v.toFixed(2)],
      ["#slider-twist", "twist", "#val-twist", (v) => v.toFixed(2)],
      ["#slider-bump", "bump", "#val-bump", (v) => v.toFixed(2)],
      ["#slider-noise", "noise", "#val-noise", (v) => v.toFixed(3)],
    ];
    sliderCfg.forEach(([sel, key, valSel, fmt]) => {
      const el = q(sel);
      const vEl = q(valSel);
      if (!el) return;
      el.addEventListener("input", () => {
        this.params[key] = parseFloat(el.value);
        if (vEl) vEl.textContent = fmt(this.params[key]);
        this.onInputDeformed();
      });
    });

    // Shading pills
    this.root.querySelectorAll("[data-shading]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.shading = btn.dataset.shading;
        this.root.querySelectorAll("[data-shading]").forEach((b) => b.classList.toggle("active", b === btn));
        this.renderScenes();
      });
    });

    // Checkboxes & View toolbar
    this.root.querySelectorAll("[data-view-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.splitView = btn.dataset.viewMode === "split";
        this.root.querySelectorAll("[data-view-mode]").forEach((b) => b.classList.toggle("active", b === btn));
        this._syncViewportChrome();
      });
    });

    const autoBtn = q("#btn-auto-rotate");
    if (autoBtn) autoBtn.addEventListener("click", () => {
      this.autoRotate = !this.autoRotate;
      autoBtn.classList.toggle("active", this.autoRotate);
    });

    const resetCamBtn = q("#btn-reset-cam");
    if (resetCamBtn) resetCamBtn.addEventListener("click", () => {
      this.camera.position.set(1.85, 1.42, 2.15);
      this.controls.target.set(0, 0, 0);
      this.controls.update();
    });

    const ghostChk = q("#chk-ghost");
    if (ghostChk) ghostChk.addEventListener("change", () => {
      this.showGhost = ghostChk.checked;
      if (this.ghostMesh) this.ghostMesh.visible = this.showGhost && this.task !== "flatten";
    });

    const handlesChk = q("#chk-handles");
    if (handlesChk) handlesChk.addEventListener("change", () => {
      this.showHandles = handlesChk.checked;
      this.handleGroup.visible = this.showHandles;
    });

    const resetDefBtn = q("#btn-reset-deform");
    if (resetDefBtn) resetDefBtn.addEventListener("click", () => {
      this.resetDeformationState();
      if (this.customLoaded) {
        this.deformedInputPts = new Float64Array(this.rawInputPts);
        this.runLiveInference();
      } else {
        this.deformedInputPts = new Float64Array(this.rawInputPts);
        this.currentOutputPts = new Float64Array(this.benchRightPts);
        this.lastRunMode = "Paper Benchmark";
        this.lastOnnxMs = 0;
        this.renderScenes();
      }
    });

    // File Upload
    const uploadEl = q("#studio-file-upload");
    if (uploadEl) {
      uploadEl.addEventListener("change", async (e) => {
        const f = e.target.files?.[0];
        if (!f) return;
        try {
          this.setStatus(`Loading custom mesh "${f.name}"...`);
          let pts;
          if (f.name.toLowerCase().endsWith(".npy")) {
            pts = parseGridNpyBuffer(await f.arrayBuffer());
          } else {
            pts = parseGridObjText(await f.text());
          }
          this.customLoaded = true;
          this.leftRef = "input";
          this.leftOverridePts = null;
          this.rawInputPts = pts;
          this.cleanRefPts = pts;
          this.benchRightPts = new Float64Array(pts);
          this.resetDeformationState();
          this._updateViewNorm(pts);
          this.deformedInputPts = new Float64Array(pts);
          this.renderLeftRefBar();
          this.renderCaseGallery();
          this.renderScoreboard();
          await this.runLiveInference();
        } catch (err) {
          this.setStatus(`File error: ${err.message}`, true);
        }
        e.target.value = "";
      });
    }

    // Export OBJ
    q("#btn-export-in")?.addEventListener("click", () => {
      if (this.deformedInputPts) downloadObjText(`gso_${this.task}_input.obj`, this.deformedInputPts);
    });
    q("#btn-export-out")?.addEventListener("click", () => {
      if (this.currentOutputPts) downloadObjText(`gso_${this.task}_output.obj`, this.currentOutputPts);
    });
  }

  selectFromExternal(task, method, sigma) {
    if (task && ["developable", "flatten", "denoise"].includes(task)) {
      this.task = task;
      this.caseIdx = 0;
      this.customLoaded = false;
      this.resetDeformationState();
    }
    if (task === "developable" && method) this.devMethod = method;
    if (task === "flatten" && method) this.flatMethod = method;
    if (task === "denoise" && sigma) this.denNoise = sigma;
    this._syncTaskChrome();
    this.populateCaseSelect();
    this.loadActiveCase();
  }

  _syncTaskChrome() {
    const q = (sel) => this.root.querySelector(sel);
    this.root.querySelectorAll("[data-task-mode]").forEach((b) => b.classList.toggle("active", b.dataset.taskMode === this.task));
    q("#group-methods-dev")?.classList.toggle("hidden", this.task !== "developable");
    q("#group-methods-flat")?.classList.toggle("hidden", this.task !== "flatten");
    q("#group-methods-den")?.classList.toggle("hidden", this.task !== "denoise");

    this.root.querySelectorAll("[data-dev-method]").forEach((b) => b.classList.toggle("active", b.dataset.devMethod === this.devMethod));
    this.root.querySelectorAll("[data-flat-method]").forEach((b) => b.classList.toggle("active", b.dataset.flatMethod === this.flatMethod));
    this.root.querySelectorAll("[data-den-noise]").forEach((b) => b.classList.toggle("active", b.dataset.denNoise === this.denNoise));
    this.leftRef = "input";
    this.leftOverridePts = null;
    this.renderLeftRefBar();
  }

  _syncLeftRefButtons() {
    this.root.querySelectorAll("[data-left-ref]").forEach((b) => b.classList.toggle("active", b.dataset.leftRef === this.leftRef));
  }

  renderLeftRefBar() {
    const bar = this.root.querySelector("#left-ref-bar");
    if (!bar) return;
    let opts;
    if (this.customLoaded) {
      opts = [["input", "Editable Custom Input"]];
    } else if (this.task === "developable") {
      opts = [
        ["input", "Raw Input (Editable)"],
        ["tno", "Compare: TNO (38.3s)"],
        ["net_s", "Compare: Net-S"],
        ["net_c", "Compare: Net-C"],
      ];
    } else if (this.task === "flatten") {
      opts = [
        ["input", "3D Input (Editable)"],
        ["init", "Compare: Flatten-Init"],
        ["tno", "Compare: TNO (4.2s)"],
        ["net", "Compare: Net"],
      ];
    } else {
      opts = [
        ["input", "Noisy Input (Editable)"],
        ["clean", "Compare: Clean GT"],
      ];
    }
    bar.innerHTML =
      `<span class="left-ref-label">LEFT VIEWPORT:</span>` +
      opts
        .map(
          ([k, lbl]) =>
            `<button type="button" class="pill-btn ${this.leftRef === k ? "active" : ""}" data-left-ref="${k}">${lbl}</button>`
        )
        .join("");

    bar.querySelectorAll("[data-left-ref]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const key = btn.dataset.leftRef;
        if (key === this.leftRef) return;
        this.leftRef = key;
        this._syncLeftRefButtons();
        if (key === "input" || !this.manifest) {
          this.leftOverridePts = null;
          this.renderScenes();
          return;
        }
        const c = (this.manifest[this.task] || [])[this.caseIdx];
        if (!c) return;
        let rel = null;
        if (this.task === "developable" || this.task === "flatten") {
          rel = c.methods[key]?.file;
        } else if (key === "clean") {
          rel = c.clean_file;
        }
        if (rel) {
          this.leftOverridePts = await this.fetchBinMesh(rel);
          this.renderScenes();
        }
      });
    });
  }

  renderCaseGallery() {
    const strip = this.root.querySelector("#studio-case-gallery");
    if (!strip || !this.manifest) return;
    const list = this.manifest[this.task] || [];
    strip.innerHTML = list
      .map((item, idx) => {
        const thumbUrl = item.thumb ? `${this.config.assetsBase}/${item.thumb}` : "";
        let sub = "";
        if (this.task === "developable") sub = `K_A=${item.ka_in} · Net-CF -${item.methods.net_cf.ka_reduction_pct}%`;
        else if (this.task === "flatten") sub = `Net-W Iso ${item.methods.net_w.iso_cell.toExponential(1)}`;
        else sub = `Clean K_A=${item.ka_clean} · 4 σ`;
        const isAct = !this.customLoaded && idx === this.caseIdx;
        return `<button type="button" class="case-thumb-card ${isAct ? "active" : ""}" data-gallery-idx="${idx}">
          ${thumbUrl ? `<img src="${thumbUrl}" alt="${item.title}" loading="lazy" />` : ""}
          <span class="case-thumb-title">${item.title.replace("Case ", "")}</span>
          <span class="case-thumb-sub">${sub}</span>
        </button>`;
      })
      .join("");

    strip.querySelectorAll("[data-gallery-idx]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const idx = parseInt(btn.dataset.galleryIdx, 10);
        this.caseIdx = idx;
        this.customLoaded = false;
        this.leftRef = "input";
        this.leftOverridePts = null;
        const sel = this.root.querySelector("#studio-case-select");
        if (sel) sel.value = String(idx);
        this.resetDeformationState();
        this.loadActiveCase();
      });
    });
  }

  renderScoreboard() {
    const box = this.root.querySelector("#case-scoreboard");
    if (!box || !this.manifest) return;
    if (this.customLoaded) {
      box.innerHTML = `<div class="scoreboard-head"><span>Custom / Zero-Shot Surface Mode</span><span>Live WASM ONNX evaluation active</span></div>`;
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
            <td>${m.fair.toFixed(5)}</td>
          </tr>`;
        })
        .join("");
      box.innerHTML = `
        <div class="scoreboard-head">
          <span><strong>${c.title}</strong> &mdash; Per-Method Quantitative Comparison (Click row to switch Right Output)</span>
          <span>Gaussian K<sub>A</sub> &middot; Deviation d<sub>H</sub> &middot; Fairness</span>
        </div>
        <div class="table-scroll">
          <table class="scoreboard-table">
            <thead><tr><th>Method</th><th>Gaussian K<sub>A</sub> &darr;</th><th>Curvature Cut &uarr;</th><th>Shape d<sub>H</sub> &darr;</th><th>Fairness &darr;</th></tr></thead>
            <tbody>${rows}</tbody>
          </table>
        </div>`;
      box.querySelectorAll("[data-pick-method]").forEach((tr) => {
        tr.addEventListener("click", () => {
          this.devMethod = tr.dataset.pickMethod;
          this.root.querySelectorAll("[data-dev-method]").forEach((b) => b.classList.toggle("active", b.dataset.devMethod === this.devMethod));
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
            <td>${m.fair.toExponential(2)}</td>
          </tr>`;
        })
        .join("");
      box.innerHTML = `
        <div class="scoreboard-head">
          <span><strong>${c.title}</strong> &mdash; 3D&rarr;2D Flattening Comparison (Click row to inspect)</span>
          <span>Isometry loss<sub>iso-cell</sub> &amp; Fairness</span>
        </div>
        <div class="table-scroll">
          <table class="scoreboard-table">
            <thead><tr><th>Method</th><th>loss<sub>iso-cell</sub> &darr;</th><th>Cut vs. Init &uarr;</th><th>2D Fairness &darr;</th></tr></thead>
            <tbody>${rows}</tbody>
          </table>
        </div>`;
      box.querySelectorAll("[data-pick-method]").forEach((tr) => {
        tr.addEventListener("click", () => {
          this.flatMethod = tr.dataset.pickMethod;
          this.root.querySelectorAll("[data-flat-method]").forEach((b) => b.classList.toggle("active", b.dataset.flatMethod === this.flatMethod));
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
          <span><strong>${c.title}</strong> &mdash; Multi-Noise Denoising Sweep (Click row to switch &sigma;)</span>
          <span>Normal Error &theta; &amp; Deviation d<sub>H</sub></span>
        </div>
        <div class="table-scroll">
          <table class="scoreboard-table">
            <thead><tr><th>Noise Level</th><th>Input &theta;</th><th>Denoised &theta; &darr;</th><th>Error Cut &uarr;</th><th>Shape d<sub>H</sub> &darr;</th></tr></thead>
            <tbody>${rows}</tbody>
          </table>
        </div>`;
      box.querySelectorAll("[data-pick-sigma]").forEach((tr) => {
        tr.addEventListener("click", () => {
          this.denNoise = tr.dataset.pickSigma;
          this.root.querySelectorAll("[data-den-noise]").forEach((b) => b.classList.toggle("active", b.dataset.denNoise === this.denNoise));
          this.resetDeformationState();
          this.loadActiveCase();
        });
      });
    }
  }

  _syncViewportChrome() {
    const q = (sel) => this.root.querySelector(sel);
    q("#vp-divider")?.classList.toggle("hidden", !this.splitView);
    q("#vp-badge-left")?.classList.toggle("hidden", !this.splitView);
    const parent = this.splitView ? this.sceneInput : this.sceneOutput;
    if (this.handleGroup.parent !== parent) parent.add(this.handleGroup);
    this.handleGroup.visible = this.showHandles;
    this._renderFrame();
  }

  setStatus(msg, isError = false, isLive = false) {
    const el = this.root.querySelector("#studio-status");
    if (!el) return;
    el.textContent = msg;
    el.classList.toggle("is-error", isError);
    el.classList.toggle("is-live", isLive && !isError);
  }

  hasActiveEdits() {
    if (this.customLoaded) return true;
    const p = this.params;
    if (Math.abs(p.bend) > 1e-4 || Math.abs(p.twist) > 1e-4 || Math.abs(p.bump) > 1e-4 || p.noise > 1e-5) {
      return true;
    }
    return this.handleOffsets.some(([dx, dy, dz]) => Math.hypot(dx, dy, dz) > 1e-5);
  }

  resetDeformationState() {
    this.params = { bend: 0, twist: 0, bump: 0, noise: 0 };
    this.handleOffsets = HANDLE_INDICES.map(() => [0, 0, 0]);
    const map = [
      ["#slider-bend", "#val-bend", "0.00"],
      ["#slider-twist", "#val-twist", "0.00"],
      ["#slider-bump", "#val-bump", "0.00"],
      ["#slider-noise", "#val-noise", "0.000"],
    ];
    map.forEach(([s, v, txt]) => {
      const el = this.root.querySelector(s);
      const vEl = this.root.querySelector(v);
      if (el) el.value = "0";
      if (vEl) vEl.textContent = txt;
    });
  }

  async loadManifest() {
    try {
      this.setStatus("Loading 78-mesh benchmark manifest...");
      const res = await fetch(`${this.config.assetsBase}/manifest.json`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      this.manifest = await res.json();
      this._syncTaskChrome();
      this._syncViewportChrome();
      this.populateCaseSelect();
      await this.loadActiveCase();
    } catch (err) {
      this.setStatus(`Failed to load manifest: ${err.message}`, true);
    }
  }

  populateCaseSelect() {
    const sel = this.root.querySelector("#studio-case-select");
    if (!sel || !this.manifest) return;
    const list = this.manifest[this.task] || [];
    sel.innerHTML = list
      .map((item, idx) => `<option value="${idx}">${item.title}</option>`)
      .join("");
    sel.value = String(Math.min(this.caseIdx, Math.max(0, list.length - 1)));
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
    const list = this.manifest[this.task] || [];
    const c = list[this.caseIdx];
    if (!c) return;

    try {
      this.setStatus(`Loading ${c.title}...`);
      let leftRel, rightRel;
      if (this.task === "developable") {
        leftRel = c.methods.input.file;
        rightRel = (c.methods[this.devMethod] || c.methods.net_cf).file;
      } else if (this.task === "flatten") {
        leftRel = c.methods.input.file;
        rightRel = (c.methods[this.flatMethod] || c.methods.net_w).file;
      } else {
        const lvl = c.levels[this.denNoise] || c.levels["0.010"];
        leftRel = lvl.noisy_file;
        rightRel = this.denRight === "clean" ? c.clean_file : lvl.opt_file;
      }

      const [leftPts, rightPts] = await Promise.all([
        this.fetchBinMesh(leftRel),
        this.fetchBinMesh(rightRel),
      ]);
      this.cleanRefPts = this.task === "denoise" ? await this.fetchBinMesh(c.clean_file) : leftPts;

      this.rawInputPts = leftPts;
      this.benchRightPts = rightPts;
      this.deformedInputPts = new Float64Array(leftPts);
      this.currentOutputPts = new Float64Array(rightPts);
      this.lastRunMode = "Paper Benchmark";
      this.lastOnnxMs = 0;
      this.leftOverridePts = null;
      if (this.leftRef !== "input") {
        const lRel = this.task === "denoise" && this.leftRef === "clean" ? c.clean_file : c.methods?.[this.leftRef]?.file;
        if (lRel) this.leftOverridePts = await this.fetchBinMesh(lRel);
        else this.leftRef = "input";
      }
      this._updateViewNorm(leftPts);

      this.renderLeftRefBar();
      this.renderCaseGallery();
      this.renderScoreboard();
      this.renderScenes();
      const noteEl = this.root.querySelector("#studio-case-desc");
      if (noteEl) noteEl.textContent = c.desc;
      this.setStatus(`Ready · ${c.title} (Paper Benchmark — drag red handles or sliders for Live ONNX)`);
    } catch (err) {
      this.setStatus(`Load error: ${err.message}`, true);
    }
  }

  _computeParametricBase() {
    const src = this.rawInputPts;
    const { norm, scaleM, centroid } = normalizeGrid(src);
    const out = new Float64Array(TOTAL_VERTS * 3);
    const { bend, twist, bump, noise } = this.params;

    for (let i = 0; i < GRID_N; i++) {
      for (let j = 0; j < GRID_N; j++) {
        const k = i * GRID_N + j;
        let x = norm[k * 3];
        let y = norm[k * 3 + 1];
        let z = norm[k * 3 + 2];

        if (Math.abs(twist) > 1e-6) {
          const ang = twist * 0.75 * x;
          const ca = Math.cos(ang), sa = Math.sin(ang);
          const ny = ca * y - sa * z;
          const nz = sa * y + ca * z;
          y = ny; z = nz;
        }
        if (Math.abs(bend) > 1e-6) {
          z += bend * 0.34 * (x * x - y * y * 0.45);
        }
        if (Math.abs(bump) > 1e-6) {
          const r2 = (x * x + y * y) / 0.16;
          z += bump * 0.42 * Math.exp(-r2);
        }
        if (noise > 1e-6) {
          // Deterministic pseudo-random spatial noise so slider changes stay smooth & reproducible
          const s1 = Math.sin(k * 12.9898 + 78.233) * 43758.5453;
          const s2 = Math.sin(k * 93.989 + 19.13) * 24634.6345;
          const s3 = Math.sin(k * 45.164 + 63.726) * 19283.4712;
          const n1 = (s1 - Math.floor(s1)) * 2 - 1;
          const n2 = (s2 - Math.floor(s2)) * 2 - 1;
          const n3 = (s3 - Math.floor(s3)) * 2 - 1;
          x += noise * n1;
          y += noise * n2;
          z += noise * n3;
        }

        out[k * 3] = x * scaleM + centroid[0];
        out[k * 3 + 1] = y * scaleM + centroid[1];
        out[k * 3 + 2] = z * scaleM + centroid[2];
      }
    }
    return out;
  }

  _applyHandleDeformation(basePts) {
    const hasHandle = this.handleOffsets.some(([dx, dy, dz]) => Math.hypot(dx, dy, dz) > 1e-6);
    if (!hasHandle) return basePts;

    const out = new Float64Array(basePts);
    const scale2 = Math.pow(0.28 / this.viewNorm.invScale, 2) * 2.0;

    for (let h = 0; h < HANDLE_INDICES.length; h++) {
      const [ox, oy, oz] = this.handleOffsets[h];
      if (Math.hypot(ox, oy, oz) < 1e-7) continue;
      const hi = HANDLE_INDICES[h] * 3;
      const hx = basePts[hi], hy = basePts[hi + 1], hz = basePts[hi + 2];
      for (let v = 0; v < TOTAL_VERTS; v++) {
        const vi = v * 3;
        const dx = basePts[vi] - hx;
        const dy = basePts[vi + 1] - hy;
        const dz = basePts[vi + 2] - hz;
        const w = Math.exp(-(dx * dx + dy * dy + dz * dz) / Math.max(scale2, 1e-6));
        out[vi] += ox * w;
        out[vi + 1] += oy * w;
        out[vi + 2] += oz * w;
      }
    }
    return out;
  }

  onInputDeformed() {
    if (!this.rawInputPts) return;
    const base = this._computeParametricBase();
    this.deformedInputPts = this._applyHandleDeformation(base);
    // Update left input viewport immediately at 60 FPS before ONNX finishes
    this._renderLeftOnly();
    this.scheduleLiveInference();
  }

  scheduleLiveInference() {
    clearTimeout(this.inferTimer);
    this.inferTimer = setTimeout(() => this.runLiveInference(), 90);
  }

  async runLiveInference() {
    if (!this.deformedInputPts) return;
    if (this.inferRunning) {
      this.inferQueued = true;
      return;
    }
    this.inferRunning = true;
    try {
      const inp = this.deformedInputPts;
      const t0 = performance.now();

      if (this.task === "developable") {
        if (this.devMethod === "input") {
          this.currentOutputPts = new Float64Array(inp);
          this.lastRunMode = "Raw Input";
          this.lastOnnxMs = 0;
        } else if (this.devMethod === "net_s") {
          const r = await this.engine.runSingle3D(inp, "Developable_Net-S.onnx", (m) => this.setStatus(m));
          this.currentOutputPts = r.pts;
          this.lastRunMode = `${r.source} · Net-S`;
          this.lastOnnxMs = performance.now() - t0;
        } else if (this.devMethod === "net_c") {
          const r = await this.engine.runSingle3D(inp, "Developable_Net-C.onnx", (m) => this.setStatus(m));
          this.currentOutputPts = r.pts;
          this.lastRunMode = `${r.source} · Net-C`;
          this.lastOnnxMs = performance.now() - t0;
        } else {
          // Net-CF (also used if user hit Run Live ONNX while viewing TNO)
          const r1 = await this.engine.runSingle3D(inp, "Developable_Net-C.onnx", (m) => this.setStatus(m));
          const r2 = await this.engine.runSingle3D(r1.pts, "Developable_Net-F.onnx", (m) => this.setStatus(m));
          this.currentOutputPts = r2.pts;
          this.lastRunMode = `${r2.source} · Net-CF (2-pass)`;
          this.lastOnnxMs = performance.now() - t0;
        }
      } else if (this.task === "flatten") {
        const fname = this.flatMethod === "net_w" ? "Flatten_Net-W.onnx" : "Flatten_Net.onnx";
        const r = await this.engine.runFlatten2D(inp, fname, (m) => this.setStatus(m));
        this.currentOutputPts = r.pts;
        this.lastRunMode = r.usedFallbackInit ? "Flatten-Init Projection (add Flatten ONNX for Net-W)" : `${r.source} · ${fname}`;
        this.lastOnnxMs = performance.now() - t0;
      } else {
        // Denoise: try exact sigma ONNX else auto-fallback to pretrained_auto_en-de.onnx
        const sigmaName = `Denoise_${this.denNoise}.onnx`;
        try {
          const r = await this.engine.runSingle3D(inp, sigmaName, (m) => this.setStatus(m));
          this.currentOutputPts = r.pts;
          this.lastRunMode = `${r.source} · ${sigmaName}`;
        } catch {
          const r = await this.engine.runSingle3D(inp, "pretrained_auto_en-de.onnx", (m) => this.setStatus(m));
          this.currentOutputPts = r.pts;
          this.lastRunMode = `${r.source} · Pretrained Fair-UNet (proxy)`;
        }
        this.lastOnnxMs = performance.now() - t0;
      }

      this.renderScenes();
      this.setStatus(
        `${this.lastRunMode} · Inferred 4,096 vertices in ${this.lastOnnxMs.toFixed(1)} ms`,
        false,
        true
      );
    } catch (err) {
      this.setStatus(`ONNX inference note: ${err.message}`, true);
    } finally {
      this.inferRunning = false;
      if (this.inferQueued) {
        this.inferQueued = false;
        this.runLiveInference();
      }
    }
  }

  _buildGridGroup(group, pts, scalarMap, vmax, opts = {}) {
    this._clearGroup(group);
    const { isFlat2d = false, ghostPts = null } = opts;

    // For flat 2D outputs, center 2D coords while keeping exact shared scale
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

    const normAttr = geom.getAttribute("normal");
    const colArr = new Float32Array(TOTAL_VERTS * 3);
    const invVmax = 1.0 / Math.max(vmax || 1e-6, 1e-9);

    for (let i = 0; i < TOTAL_VERTS; i++) {
      if (this.shading === "normals") {
        colArr[i * 3] = normAttr.getX(i) * 0.5 + 0.5;
        colArr[i * 3 + 1] = normAttr.getY(i) * 0.5 + 0.5;
        colArr[i * 3 + 2] = normAttr.getZ(i) * 0.5 + 0.5;
      } else if (this.shading === "grid" || this.shading === "clay") {
        colArr[i * 3] = 0.89;
        colArr[i * 3 + 1] = 0.87;
        colArr[i * 3 + 2] = 0.83;
      } else {
        const t = (scalarMap ? scalarMap[i] : 0) * invVmax;
        const [r, g, b] = sampleRamp(t);
        colArr[i * 3] = r; colArr[i * 3 + 1] = g; colArr[i * 3 + 2] = b;
      }
    }
    geom.setAttribute("color", new THREE.BufferAttribute(colArr, 3));

    const mat = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: this.shading === "normals" ? 0.35 : 0.55,
      metalness: 0.04,
      side: THREE.DoubleSide,
    });
    group.add(new THREE.Mesh(geom, mat));

    // Quad Wireframe Overlay when Grid mode is active
    if (this.shading === "grid") {
      const wGeo = new THREE.BufferGeometry();
      wGeo.setAttribute("position", new THREE.BufferAttribute(posArr, 3));
      wGeo.setIndex(new THREE.BufferAttribute(GRID_WIRE_INDICES, 1));
      const wMat = new THREE.LineBasicMaterial({ color: 0x1d4e89, transparent: true, opacity: 0.42 });
      group.add(new THREE.LineSegments(wGeo, wMat));
    }

    // Crisp Outer Perimeter Edge
    const bGeo = new THREE.BufferGeometry();
    bGeo.setAttribute("position", new THREE.BufferAttribute(posArr, 3));
    bGeo.setIndex(new THREE.BufferAttribute(BOUNDARY_INDICES, 1));
    group.add(new THREE.LineSegments(bGeo, new THREE.LineBasicMaterial({ color: 0x171c23, transparent: true, opacity: 0.68 })));

    // Input Ghost Wireframe on Output Viewport
    if (ghostPts && !isFlat2d) {
      const gPos = new Float32Array(TOTAL_VERTS * 3);
      for (let i = 0; i < TOTAL_VERTS; i++) {
        gPos[i * 3] = (ghostPts[i * 3] - this.viewNorm.cx) * invScale;
        gPos[i * 3 + 1] = (ghostPts[i * 3 + 2] - this.viewNorm.cz) * invScale;
        gPos[i * 3 + 2] = -(ghostPts[i * 3 + 1] - this.viewNorm.cy) * invScale;
      }
      const gGeo = new THREE.BufferGeometry();
      gGeo.setAttribute("position", new THREE.BufferAttribute(gPos, 3));
      gGeo.setIndex(new THREE.BufferAttribute(GRID_WIRE_INDICES, 1));
      const gMat = new THREE.LineBasicMaterial({ color: 0x52606d, transparent: true, opacity: 0.22 });
      this.ghostMesh = new THREE.LineSegments(gGeo, gMat);
      this.ghostMesh.visible = this.showGhost;
      group.add(this.ghostMesh);
    }
  }

  _updateHandles(pts) {
    this._clearGroup(this.handleGroup);
    this.handleSpheres = [];
    const sphereGeo = new THREE.SphereGeometry(0.036, 16, 16);
    for (let slot = 0; slot < HANDLE_INDICES.length; slot++) {
      const vi = HANDLE_INDICES[slot];
      const [wx, wy, wz] = this._worldToView(pts[vi * 3], pts[vi * 3 + 1], pts[vi * 3 + 2]);
      const mat = new THREE.MeshStandardMaterial({
        color: 0xc83e37,
        emissive: 0x45120f,
        roughness: 0.25,
        metalness: 0.1,
      });
      const sp = new THREE.Mesh(sphereGeo, mat);
      sp.position.set(wx, wy, wz);
      sp.userData.slot = slot;
      this.handleGroup.add(sp);
      this.handleSpheres.push(sp);
    }
    const chkHandles = this.root.querySelector("#chk-handles");
    const allowHandles = this.showHandles && !this.leftOverridePts;
    this.handleGroup.visible = allowHandles;
    if (chkHandles) chkHandles.disabled = Boolean(this.leftOverridePts);
  }

  _renderLeftOnly() {
    if (!this.deformedInputPts) return;
    this.leftRef = "input";
    this.leftOverridePts = null;
    this._syncLeftRefButtons();
    const kIn = computeGaussianCurvature(this.deformedInputPts);
    let vmax = 0.01;
    for (let i = 0; i < TOTAL_VERTS; i++) if (kIn.map[i] > vmax) vmax = kIn.map[i];
    this._buildGridGroup(this.groupInput, this.deformedInputPts, kIn.map, vmax * 0.75, { isFlat2d: false });
    this._updateHandles(this.deformedInputPts);
    this._renderFrame();
  }

  renderScenes() {
    if (!this.deformedInputPts || !this.currentOutputPts) return;
    const rawInp = this.deformedInputPts;
    const leftPts = this.leftOverridePts || rawInp;
    const out = this.currentOutputPts;
    const isLeftBaseline = Boolean(this.leftOverridePts);
    const leftLbl = isLeftBaseline ? this.leftRef.toUpperCase() : "INPUT";
    const setTxt = (sel, txt) => { const el = this.root.querySelector(sel); if (el) el.textContent = txt; };
    this.ghostMesh = null;

    if (this.task === "developable") {
      const kIn = computeGaussianCurvature(leftPts);
      const kOut = computeGaussianCurvature(out);
      const devLeft = this.shading === "deviation" ? computeVertexDeviationPct(rawInp, leftPts) : null;
      const devOut = this.shading === "deviation" ? computeVertexDeviationPct(rawInp, out) : null;

      let leftScalar = kIn.map;
      let rightScalar = kOut.map;
      let vmax = Math.max(Float64Array.from(kIn.map).sort()[Math.floor(TOTAL_VERTS * 0.95)] || 0.5, 0.05);
      if (this.shading === "deviation") {
        leftScalar = devLeft.map;
        rightScalar = devOut.map;
        vmax = 2.5;
      }

      this._buildGridGroup(this.groupInput, leftPts, leftScalar, vmax, { isFlat2d: false });
      this._buildGridGroup(this.groupOutput, out, rightScalar, vmax, { isFlat2d: false, ghostPts: rawInp });
      if (!isLeftBaseline) {
        this._updateHandles(rawInp);
      } else {
        this.handleGroup.visible = false;
      }

      const cutPct = kIn.mean > 1e-8 ? ((kIn.mean - kOut.mean) / kIn.mean) * 100.0 : 0.0;
      const dhLeft = isLeftBaseline ? computeHausdorffApproxPct(rawInp, leftPts) : 0.0;
      const dhRight = computeHausdorffApproxPct(rawInp, out);

      setTxt(
        "#vp-badge-left",
        isLeftBaseline ? `${leftLbl} · K_A ${kIn.mean.toFixed(4)} | d_H ${dhLeft.toFixed(2)}%` : `INPUT · K_A ${kIn.mean.toFixed(4)}`
      );
      setTxt(
        "#vp-badge-right",
        `${this.devMethod.toUpperCase()} · K_A ${kOut.mean.toFixed(4)} | d_H ${dhRight.toFixed(2)}%`
      );
      setTxt("#hud-l1", `Gaussian K_A (${leftLbl} → Out)`);
      setTxt("#hud-v1", `${kIn.mean.toFixed(4)} → ${kOut.mean.toFixed(4)}`);
      setTxt("#hud-l2", "Curvature Cut K_A-r");
      setTxt("#hud-v2", `${cutPct.toFixed(2)}%`);
      setTxt("#hud-l3", isLeftBaseline ? "Deviation d_H (L vs R)" : "Proximity d_H");
      setTxt("#hud-v3", isLeftBaseline ? `${dhLeft.toFixed(3)}% vs ${dhRight.toFixed(3)}%` : `${dhRight.toFixed(3)}%`);
      setTxt("#hud-l4", "Source / Latency");
      setTxt("#hud-v4", this.lastOnnxMs > 0 ? `${this.lastOnnxMs.toFixed(1)} ms WASM` : this.lastRunMode);
      this._updateLegend(
        this.shading === "deviation"
          ? `Shape Deviation d_H from Raw Input (0.0% → 2.5%+)`
          : `Curvature |k_G| (0 → ${vmax.toFixed(2)})`
      );
    } else if (this.task === "flatten") {
      const leftFlat = isLeftBaseline;
      const kIn = leftFlat ? null : computeGaussianCurvature(leftPts);
      const isoLeft = leftFlat ? computeIsometricDistortion(rawInp, leftPts) : null;
      const isoOut = computeIsometricDistortion(rawInp, out);
      const fairOut = computeFairnessMap(out);
      const vmaxIn = leftFlat ? 0.006 : Math.max((kIn?.mean || 0.2) * 2.5, 0.1);

      this._buildGridGroup(this.groupInput, leftPts, leftFlat ? isoLeft.map : kIn.map, vmaxIn, { isFlat2d: leftFlat });
      this._buildGridGroup(this.groupOutput, out, isoOut.map, 0.006, { isFlat2d: true });
      if (!isLeftBaseline) {
        this._updateHandles(rawInp);
      } else {
        this.handleGroup.visible = false;
      }

      setTxt(
        "#vp-badge-left",
        leftFlat ? `2D ${leftLbl} · Iso ${isoLeft.mean.toExponential(2)}` : `3D INPUT · K_A ${kIn.mean.toFixed(4)}`
      );
      setTxt("#vp-badge-right", `2D ${this.flatMethod.toUpperCase()} · Iso ${isoOut.mean.toExponential(2)}`);
      setTxt("#hud-l1", leftFlat ? `Left Iso (${leftLbl})` : "Input Gaussian K_A");
      setTxt("#hud-v1", leftFlat ? isoLeft.mean.toExponential(3) : kIn.mean.toFixed(4));
      setTxt("#hud-l2", "Output loss_iso-cell");
      setTxt("#hud-v2", isoOut.mean.toExponential(3));
      setTxt("#hud-l3", "2D Fairness");
      setTxt("#hud-v3", fairOut.mean.toExponential(2));
      setTxt("#hud-l4", "Source / Latency");
      setTxt("#hud-v4", this.lastOnnxMs > 0 ? `${this.lastOnnxMs.toFixed(1)} ms WASM` : this.lastRunMode);
      this._updateLegend("Isometry loss_iso-cell (0 → 6.0e-3)");
    } else {
      const ref = this.cleanRefPts || rawInp;
      const errIn = computeNormalError(ref, leftPts);
      const errOut = computeNormalError(ref, out);
      const fairIn = computeFairnessMap(leftPts);
      const fairOut = computeFairnessMap(out);
      const vmax = this.shading === "deviation" ? 1.5 : Math.max(errIn.mean * 1.8, 5.0);

      const leftScalar = this.shading === "deviation" ? computeVertexDeviationPct(ref, leftPts).map : errIn.map;
      const rightScalar = this.shading === "deviation" ? computeVertexDeviationPct(ref, out).map : errOut.map;

      this._buildGridGroup(this.groupInput, leftPts, leftScalar, vmax, { isFlat2d: false });
      this._buildGridGroup(this.groupOutput, out, rightScalar, vmax, { isFlat2d: false, ghostPts: leftPts });
      if (!isLeftBaseline) {
        this._updateHandles(rawInp);
      } else {
        this.handleGroup.visible = false;
      }

      const cutPct = errIn.mean > 1e-6 ? ((errIn.mean - errOut.mean) / errIn.mean) * 100.0 : 0.0;
      const dh = computeHausdorffApproxPct(ref, out);

      setTxt("#vp-badge-left", isLeftBaseline ? `${leftLbl} · Clean Ref` : `NOISY (σ=${this.denNoise}) · θ ${errIn.mean.toFixed(2)}°`);
      setTxt("#vp-badge-right", `${this.denRight === "clean" ? "CLEAN GT" : "GSO-NET"} · θ ${errOut.mean.toFixed(2)}°`);
      setTxt("#hud-l1", `Normal Error θ (${leftLbl} → Out)`);
      setTxt("#hud-v1", `${errIn.mean.toFixed(2)}° → ${errOut.mean.toFixed(2)}°`);
      setTxt("#hud-l2", "Normal Error Cut θ_opt-r");
      setTxt("#hud-v2", `${cutPct.toFixed(2)}%`);
      setTxt("#hud-l3", "Smoothness Fairness");
      setTxt("#hud-v3", `${fairIn.mean.toFixed(4)} → ${fairOut.mean.toFixed(4)}`);
      setTxt("#hud-l4", "Deviation d_H");
      setTxt("#hud-v4", this.lastOnnxMs > 0 ? `${dh.toFixed(3)}% (${this.lastOnnxMs.toFixed(0)} ms)` : `${dh.toFixed(3)}%`);
      this._updateLegend(
        this.shading === "deviation"
          ? "Shape Deviation d_H from Clean Surface (0% → 1.5%+)"
          : `Normal Angle Error θ (0° → ${vmax.toFixed(1)}°)`
      );
    }
    this._renderFrame();
  }

  _updateLegend(heatText) {
    const el = this.root.querySelector("#studio-legend");
    if (!el) return;
    if (this.shading === "heatmap" || this.shading === "deviation") {
      const ttl = this.shading === "deviation" ? "Deviation Map:" : "Metric Map:";
      el.innerHTML = `<span class="legend-title">${ttl}</span><span class="legend-bar legend-heat"></span><span>${heatText}</span>`;
    } else if (this.shading === "normals") {
      el.innerHTML = `<span class="legend-title">Surface Normals:</span><span>RGB-encoded world normals — smooth gradient transitions expose developable rulings &amp; denoised smoothness</span>`;
    } else if (this.shading === "grid") {
      el.innerHTML = `<span class="legend-title">Quad Grid (64×64):</span><span>Architectural clay shaded with native quadrilateral topology lines</span>`;
    } else {
      el.innerHTML = `<span class="legend-title">Studio Clay:</span><span>Neutral directional studio lighting across all 4,096 grid vertices</span>`;
    }
  }
}

document.addEventListener("DOMContentLoaded", () => {
  const studioRoot = document.getElementById("gsonet-studio-root");
  if (studioRoot) {
    window.__gsonetStudio = new GSONetStudio(studioRoot);
  }
});
