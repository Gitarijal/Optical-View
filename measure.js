// =====================================================================
// measure.js – Optical View
// All the "thinking" of the app: measurements, face shape and
// frame recommendation. No camera code here, so it can be tested alone.
// =====================================================================

// ---------- 1. Settings (change and test these in Test 2) ----------
export const IRIS_MM = 11.7;          // average human iris diameter in mm
export const FRAMES_TO_AVERAGE = 30;  // take the median over 30 frames

// Face-shape thresholds, tuned with Auto-tune on the Kaggle training_set
// (accuracy on training_set: 31.9% before tuning -> 50.2% after tuning).
// MediaPipe point 10 sits on the upper forehead (not the hairline),
// so the measured face length is shorter than the real one.
export const SHAPE_RULES = {
  oblongRatio: 1.25,   // length / face width at or above this   -> Oblong
  heartRatio: 1.31,    // forehead / jaw at or above this        -> Heart
  squareJaw: 0.81,     // jaw / face width at or above this      -> Square
  squareMaxRatio: 1.25,
  roundRatio: 1.18     // length / face width below this         -> Round
};

// MediaPipe landmark numbers that we use (out of 478)
export const P = {
  irisL: 468, irisLRing: [469, 470, 471, 472],
  irisR: 473, irisRRing: [474, 475, 476, 477],
  cheekL: 234, cheekR: 454,        // widest part of the face
  top: 10, chin: 152,              // face length
  foreheadL: 54, foreheadR: 284,   // forehead width
  jawL: 172, jawR: 397,            // jaw width
  noseL: 193, noseR: 417,          // sides of the nose bridge
  noseBridge: 168, noseTip: 1
};

// ---------- 2. Small maths helpers ----------
// 3D Euclidean distance between two points (in pixels).
// Using depth (z) keeps measurements correct when the head turns a little.
export function dist(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y, (a.z || 0) - (b.z || 0));
}

// MediaPipe gives x and y from 0 to 1, and z (depth) on the same scale as x,
// so we turn all three into pixels
export function toPixels(landmarks, width, height) {
  return landmarks.map(p => ({ x: p.x * width, y: p.y * height, z: (p.z || 0) * width }));
}

// Median = middle value after sorting (ignores a few bad frames)
export function median(values) {
  if (values.length === 0) return 0;
  const s = [...values].sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}

// ---------- 3. Iris scaling: how many mm is one pixel? ----------
export function irisDiameterPx(pts) {
  const [a, b, c, d] = P.irisLRing, [e, f, g, h] = P.irisRRing;
  const left = (dist(pts[a], pts[c]) + dist(pts[b], pts[d])) / 2;
  const right = (dist(pts[e], pts[g]) + dist(pts[f], pts[h])) / 2;
  return (left + right) / 2;
}

export function mmPerPixel(pts) {
  return IRIS_MM / irisDiameterPx(pts);   // s = 11.7 mm / D_iris(px)
}

// ---------- 4. All measurements for ONE video frame ----------
export function measureFrame(pts) {
  const s = mmPerPixel(pts);               // M_mm = M_px × s
  return {
    pd:        dist(pts[P.irisL], pts[P.irisR]) * s,
    faceWidth: dist(pts[P.cheekL], pts[P.cheekR]) * s,
    noseWidth: dist(pts[P.noseL], pts[P.noseR]) * s,
    length:    dist(pts[P.top], pts[P.chin]) * s,
    forehead:  dist(pts[P.foreheadL], pts[P.foreheadR]) * s,
    jaw:       dist(pts[P.jawL], pts[P.jawR]) * s
  };
}

// Collects 30 frames and returns the median of every measurement
export class MeasurementCollector {
  constructor(size = FRAMES_TO_AVERAGE) { this.size = size; this.frames = []; }
  add(m) { if (!this.isDone()) this.frames.push(m); }
  isDone() { return this.frames.length >= this.size; }
  progress() { return this.frames.length / this.size; }
  reset() { this.frames = []; }
  result() {
    const out = {};
    for (const key of Object.keys(this.frames[0])) {
      out[key] = median(this.frames.map(f => f[key]));
    }
    return out;
  }
}

// ---------- 5. Quality check: is the head straight? ----------
export function checkPose(pts) {
  const l = pts[P.irisL], r = pts[P.irisR];
  // Roll: are the eyes level?
  const roll = Math.abs(Math.atan2(r.y - l.y, r.x - l.x) * 180 / Math.PI);
  const rollDeg = Math.min(roll, 180 - roll);
  // Yaw: is the nose in the middle of the face?
  const midX = (pts[P.cheekL].x + pts[P.cheekR].x) / 2;
  const width = dist(pts[P.cheekL], pts[P.cheekR]);
  const yaw = Math.abs(pts[P.noseTip].x - midX) / width;
  if (rollDeg > 8) return { ok: false, message: 'Keep your head level' };
  if (yaw > 0.08) return { ok: false, message: 'Look straight at the camera' };
  return { ok: true, message: 'Good position' };
}

// ---------- 5b. Head direction in 3D (for the try-on) ----------
// Builds three axes from the landmarks: across the eyes (x), chin -> forehead (y)
// and straight out of the face (z). Returned in three.js directions (y up, z to camera).
export function headAxes(pts) {
  const v = i => [pts[i].x, -pts[i].y, -(pts[i].z || 0)];
  const sub = (a, b) => a.map((n, k) => n - b[k]);
  const norm = a => { const l = Math.hypot(...a) || 1; return a.map(n => n / l); };
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];

  let [l, r] = [P.irisL, P.irisR];
  if (pts[l].x > pts[r].x) [l, r] = [r, l];          // l = eye on the left of the image
  const x = norm(sub(v(r), v(l)));
  const up = norm(sub(v(P.top), v(P.chin)));
  const z = norm(cross(x, up));
  const y = cross(z, x);
  return { x, y, z };
}

// ---------- 6. Face shape (geometry rules) ----------
export function classifyFaceShape(m, rules = SHAPE_RULES) {
  const lengthRatio = m.length / m.faceWidth;
  const foreheadJaw = m.forehead / m.jaw;
  const jawCheek = m.jaw / m.faceWidth;

  let shape;
  if (lengthRatio >= rules.oblongRatio) shape = 'Oblong';
  else if (foreheadJaw >= rules.heartRatio) shape = 'Heart';
  else if (jawCheek >= rules.squareJaw && lengthRatio < rules.squareMaxRatio) shape = 'Square';
  else if (lengthRatio < rules.roundRatio) shape = 'Round';
  else shape = 'Oval';

  // A short reason, so the user (and the examiner) can see WHY
  const why = {
    Oblong: `Your face is ${lengthRatio.toFixed(2)}× longer than it is wide.`,
    Heart:  `Your forehead is ${foreheadJaw.toFixed(2)}× wider than your jaw.`,
    Square: `Your jaw is almost as wide as your face (${jawCheek.toFixed(2)}).`,
    Round:  `Your face is about as long as it is wide (${lengthRatio.toFixed(2)}).`,
    Oval:   `Balanced length (${lengthRatio.toFixed(2)}) with a softer jaw.`
  }[shape];

  return { shape, lengthRatio, foreheadJaw, jawCheek, why };
}

// ---------- 7. Frame recommendation (rule-based) ----------
// Why each frame style suits each face shape (shown to the user)
const SHAPE_REASONS = {
  Oval:   'Your balanced oval face suits most frame styles.',
  Round:  'Angular frames add structure to soft, round features.',
  Square: 'Curved frames soften a strong jaw and wide forehead.',
  Heart:  'Light or bottom-heavy frames balance a wider forehead.',
  Oblong: 'Tall, wide frames make a long face look shorter.'
};

// Step 1: filter by SIZE, Step 2: filter by SHAPE, then sort by best fit
// Frame PD (lens width + bridge) is usually 0–14 mm larger than the user's PD,
// because the optician moves the lens centres inwards to match the eyes.
export function recommendFrames(frames, m, shape, maxResults = 3) {
  const shapes = Array.isArray(shape) ? shape : [shape];   // one shape, or two when the face is in between
  const scored = frames.map(f => {
    const widthDiff = Math.abs(f.totalWidth - m.faceWidth);       // mm
    const framePd = f.lensWidth + f.bridge;                        // mm
    const pdOk = framePd >= m.pd - 2 && framePd <= m.pd + 14;
    return { ...f, widthDiff, pdOk, score: widthDiff };
  });
  const byFit = (a, b) => a.score - b.score;
  // In-between faces: prefer frames that suit BOTH shapes (e.g. no round frames for a round-ish face)
  const suitsAll = f => shapes.every(s => f.suits.includes(s));
  const suitsAny = f => shapes.some(s => f.suits.includes(s));
  const suitsShape = frames.some(f => suitsAll(f)) ? suitsAll : suitsAny;
  const reasonFor = f => SHAPE_REASONS[shapes.find(s => f.suits.includes(s)) || shapes[0]];

  const sizeOk = scored.filter(f => f.widthDiff <= 8 && f.pdOk);
  const shapeOk = sizeOk.filter(suitsShape);

  if (shapeOk.length > 0) {
    return {
      exactMatch: true,
      frames: shapeOk.sort(byFit).slice(0, maxResults).map(f => ({
        ...f,
        reasons: [
          reasonFor(f),
          `Frame width ${f.totalWidth} mm is close to your face width (${m.faceWidth.toFixed(0)} mm).`
        ]
      }))
    };
  }
  // No frame matches both rules -> show the closest sizes,
  // still preferring frames that suit the face shape
  const pool = scored.some(suitsShape) ? scored.filter(suitsShape) : scored;
  return {
    exactMatch: false,
    frames: pool.sort(byFit).slice(0, maxResults).map(f => ({
      ...f,
      reasons: [
        suitsShape(f) ? reasonFor(f) : 'This style is a size match only.',
        `Closest size: ${f.totalWidth} mm wide for your ${m.faceWidth.toFixed(0)} mm face.`
      ]
    }))
  };
}

// =====================================================================
// 8. Learned face-shape model (improvement over the fixed rules)
// 19 geometry numbers from the face outline -> logistic regression.
// Small, fast, runs on the CPU, and trained on the Kaggle training_set.
// =====================================================================
export const SHAPES = ['Heart', 'Oblong', 'Oval', 'Round', 'Square'];

// Matching left/right points on the MediaPipe face outline, from the top
// of the forehead down to the chin (the pair 234–454 is the face width)
export const OUTLINE_PAIRS = [
  [109, 338], [67, 297], [103, 332], [54, 284], [21, 251], [162, 389], [127, 356],
  [93, 323], [132, 361], [58, 288], [172, 397], [136, 365], [150, 379], [149, 378],
  [176, 400], [148, 377]
];

// Angle (in radians) at point b, between points a and c
function angleAt(a, b, c) {
  const u = [a.x - b.x, a.y - b.y, (a.z || 0) - (b.z || 0)];
  const v = [c.x - b.x, c.y - b.y, (c.z || 0) - (b.z || 0)];
  const dot = u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
  return Math.acos(Math.max(-1, Math.min(1, dot / (Math.hypot(...u) * Math.hypot(...v)))));
}

// The 19 numbers that describe the face shape (all are ratios, so the
// size of the photo and the distance to the camera do not matter)
export function shapeFeatures(pts) {
  const W = dist(pts[P.cheekL], pts[P.cheekR]);
  const L = dist(pts[P.top], pts[P.chin]);
  const f = OUTLINE_PAIRS.map(([a, b]) => dist(pts[a], pts[b]) / W);   // 16 widths
  f.push(L / W);                                                      // length ratio
  f.push(angleAt(pts[P.jawL], pts[P.chin], pts[P.jawR]) / Math.PI);   // chin angle
  f.push(dist(pts[P.noseTip], pts[P.chin]) / L);                      // lower face share
  return f;
}

// Logistic regression trained with gradient descent
export function trainShapeModel(X, y, { epochs = 800, lr = 0.5, l2 = 0.001 } = {}) {
  const n = X.length, d = X[0].length, k = SHAPES.length;
  const mean = Array(d).fill(0), std = Array(d).fill(0);
  X.forEach(x => x.forEach((v, j) => mean[j] += v / n));
  X.forEach(x => x.forEach((v, j) => std[j] += (v - mean[j]) ** 2 / n));
  for (let j = 0; j < d; j++) std[j] = Math.sqrt(std[j]) || 1;
  const Z = X.map(x => [...x.map((v, j) => (v - mean[j]) / std[j]), 1]);   // + bias

  const W = Array.from({ length: k }, () => Array(d + 1).fill(0));
  for (let e = 0; e < epochs; e++) {
    const G = Array.from({ length: k }, () => Array(d + 1).fill(0));
    for (let i = 0; i < n; i++) {
      const p = softmax(W.map(w => dot(w, Z[i])));
      for (let c = 0; c < k; c++) {
        const g = p[c] - (y[i] === c ? 1 : 0);
        for (let j = 0; j <= d; j++) G[c][j] += g * Z[i][j];
      }
    }
    for (let c = 0; c < k; c++)
      for (let j = 0; j <= d; j++) W[c][j] -= lr * (G[c][j] / n + (j < d ? l2 * W[c][j] : 0));
  }
  return { type: 'logistic-regression', shapes: SHAPES, mean, std, W, trainedOn: n };
}

function dot(a, b) { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; }
function softmax(z) {
  const m = Math.max(...z), e = z.map(v => Math.exp(v - m)), s = e.reduce((a, b) => a + b, 0);
  return e.map(v => v / s);
}

// Use the model: returns the shape and how sure the model is (0–1)
export function predictShape(model, f) {
  const z = [...f.map((v, j) => (v - model.mean[j]) / model.std[j]), 1];
  const p = softmax(model.W.map(w => dot(w, z)));
  const best = p.indexOf(Math.max(...p));
  return { shape: model.shapes[best], confidence: p[best], probs: Object.fromEntries(model.shapes.map((s, i) => [s, p[i]])) };
}

// Helpers to keep the 19 numbers inside the 30-frame median collector
export function withFeatures(m, pts) {
  shapeFeatures(pts).forEach((v, i) => { m['f' + i] = v; });
  return m;
}
export function featuresOf(m) {
  return Object.keys(m).filter(k => /^f\d+$/.test(k))
    .sort((a, b) => a.slice(1) - b.slice(1)).map(k => m[k]);
}
