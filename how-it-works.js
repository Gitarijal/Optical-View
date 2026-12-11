// =====================================================================
// how-it-works.js – Optical View
// Builds the claim cards and runs the live checks on the app's real
// files (frames.json, shape-model.json) and code (measure.js).
// Nothing here is hard-coded as "pass": every result is calculated.
// =====================================================================
import * as M from './measure.js';

const $ = id => document.getElementById(id);

// ---------- 1. Claim cards: one per requirement in Chapter 4 ----------
const CLAIMS = [
  { id: 'FR1', status: 'met', claim: 'The webcam opens in the browser after permission.',
    evidence: 'Camera check with a clear message if access is refused.', link: 'scan.html', linkText: 'Open the scan' },
  { id: 'FR2', status: 'met', claim: 'MediaPipe finds 478 face landmarks in real time.',
    evidence: 'Test 1: NME 5.24% (no glasses), 6.29% (glasses).', link: 'test-landmarks.html', linkText: 'Open Test 1' },
  { id: 'FR3', status: 'met', claim: 'Face, pose, light and distance are checked first.',
    evidence: 'Six quality checks, each with a message (Table 4.4).', link: 'scan.html', linkText: 'Try a bad pose' },
  { id: 'FR4', status: 'partly', label: 'Met, with limits', claim: 'PD, face width and nose bridge are shown in mm.',
    evidence: 'Iris ruler (11.7 mm), median of 30 frames, 3D distance.', link: 'scan.html', linkText: 'Measure my face' },
  { id: 'FR5', status: 'partly', label: 'Partly', claim: 'The face is classified into one of five shapes.',
    evidence: 'Test 2: 63.2% smart model, 50.1% rules.', link: 'test-shape.html', linkText: 'Open Test 2' },
  { id: 'FR6', status: 'met', claim: 'Frames are recommended from a JSON catalogue, with reasons.',
    evidence: 'Size filter, then shape filter, then best fit (live check 3).', link: 'scan.html', linkText: 'See my frames' },
  { id: 'FR7', status: 'met', claim: 'The chosen frame is shown on the face in live 3D.',
    evidence: 'three.js glasses built from catalogue sizes in mm.', link: 'scan.html', linkText: 'Try on frames' },
  { id: 'FR8', status: 'met', claim: 'Results, with a photo wearing the chosen frame, can be printed or saved as a PDF.',
    evidence: '"Show results" pop-up shows the measurements and a photo with the chosen frame (kept in memory only, deleted when the pop-up closes), with two PDF options: results only (default, no image) or with the photo.', link: 'scan.html', linkText: 'Get my results' },
  { id: 'NFR1', status: 'met', claim: 'Free, runs in a normal browser, nothing to install.',
    evidence: 'Static website; open-source MediaPipe and three.js.', link: 'index.html', linkText: 'Open the website' },
  { id: 'NFR2', status: 'met', claim: 'Runs on the CPU, no graphics card needed.',
    evidence: 'MediaPipe delegate set to "CPU" (Chapter 4.3.3).', link: 'scan.html', linkText: 'See "FPS · CPU"' },
  { id: 'NFR3', status: 'met', claim: 'Runs in real time (at least 25 FPS).',
    evidence: 'Test 3: 38.1 FPS average over six 30-second runs.', link: 'scan.html', linkText: 'Use "Record speed"' },
  { id: 'NFR4', status: 'met', claim: 'No images or videos are saved or uploaded.',
    evidence: 'All processing happens in the browser memory.', link: 'scan.html', linkText: 'Open the scan' },
  { id: 'NFR5', status: 'no', label: 'Not tested', claim: 'Easy to use for customers and small opticians.',
    evidence: 'No user or optician study was possible (secondary data only).', link: '#not-claimed', linkText: 'See "Not claimed yet"' }
];

const STATUS_TEXT = { met: 'Met', partly: 'Partly', no: 'Not tested' };

$('cards').innerHTML = CLAIMS.map(c => `
  <article class="card ${c.id.startsWith('NFR') ? 'nfr' : ''}" id="${c.id}">
    <span class="card-id">${c.id}</span><span class="status ${c.status}">${c.label || STATUS_TEXT[c.status]}</span>
    <h3>${c.claim}</h3>
    <p><b>Evidence:</b> ${c.evidence}</p>
    <a class="try" href="${c.link}">${c.linkText} →</a>
  </article>`).join('');

// Clicking a chip scrolls to its card (link) and highlights it for 2 seconds
function flash(id) {
  const card = document.getElementById(id);
  if (!card || !card.classList.contains('card')) return;
  card.classList.add('flash');
  setTimeout(() => card.classList.remove('flash'), 2000);
}
document.querySelectorAll('.chip').forEach(chip =>
  chip.addEventListener('click', () => flash(chip.getAttribute('href').slice(1))));
if (location.hash) flash(location.hash.slice(1));

// ---------- 2. Live checks ----------
// Check 1: the real frame catalogue is complete and valid
async function checkCatalogue() {
  const frames = await (await fetch('frames.json', { cache: 'no-store' })).json();
  const numbers = ['lensWidth', 'lensHeight', 'bridge', 'templeLength', 'totalWidth'];
  const problems = [];
  const ids = new Set();
  for (const f of frames) {
    if (!f.id || !f.name || !f.style) problems.push(`${f.id || '?'}: missing name/style`);
    if (ids.has(f.id)) problems.push(`${f.id}: duplicate id`);
    ids.add(f.id);
    for (const k of numbers) if (!(Number(f[k]) > 0)) problems.push(`${f.id}: ${k} not a positive number`);
    if (!Array.isArray(f.suits) || f.suits.length === 0 || !f.suits.every(s => M.SHAPES.includes(s)))
      problems.push(`${f.id}: face shapes not valid`);
  }
  return {
    pass: frames.length > 0 && problems.length === 0,
    detail: problems.length ? problems.slice(0, 3).join('; ') : `${frames.length} frames, every size and face shape valid.`
  };
}

// Check 2: the iris maths in measure.js gives the expected PD for a test face
function checkIrisMaths() {
  const W = 640, H = 480, irisPx = 16, pdPx = 86, widthPx = 190;
  const pts = Array.from({ length: 478 }, () => ({ x: 0.5, y: 0.5, z: 0 }));
  const set = (i, x, y) => { pts[i] = { x: x / W, y: y / H, z: 0 }; };
  const eye = (c, ring, x, y) => {
    const r = irisPx / 2;
    set(c, x, y); set(ring[0], x + r, y); set(ring[1], x, y - r); set(ring[2], x - r, y); set(ring[3], x, y + r);
  };
  eye(468, [469, 470, 471, 472], 320 - pdPx / 2, 220);
  eye(473, [474, 475, 476, 477], 320 + pdPx / 2, 220);
  set(234, 320 - widthPx / 2, 250); set(454, 320 + widthPx / 2, 250);
  set(10, 320, 120); set(152, 320, 370); set(54, 235, 160); set(284, 405, 160);
  set(172, 245, 330); set(397, 395, 330); set(193, 310, 220); set(417, 330, 220); set(1, 320, 270);

  const m = M.measureFrame(M.toPixels(pts, W, H));
  const expectedPd = pdPx * M.IRIS_MM / irisPx;            // 86 × 11.7 / 16
  const expectedWidth = widthPx * M.IRIS_MM / irisPx;
  const ok = Math.abs(m.pd - expectedPd) < 0.1 && Math.abs(m.faceWidth - expectedWidth) < 0.1;
  return {
    pass: ok,
    detail: `Test face: PD ${m.pd.toFixed(2)} mm (expected ${expectedPd.toFixed(2)}), ` +
            `width ${m.faceWidth.toFixed(1)} mm (expected ${expectedWidth.toFixed(1)}).`
  };
}

// Check 3: recommendations follow the size and shape rules for every shape
async function checkRecommendation() {
  const frames = await (await fetch('frames.json', { cache: 'no-store' })).json();
  const m = { pd: 62, faceWidth: 136 };
  let good = 0;
  const bad = [];
  for (const shape of M.SHAPES) {
    const r = M.recommendFrames(frames, m, shape, 4);
    const fits = r.exactMatch && r.frames.length > 0 && r.frames.every(f =>
      Math.abs(f.totalWidth - m.faceWidth) <= 8 && f.suits.includes(shape) &&
      f.lensWidth + f.bridge >= m.pd - 2 && f.lensWidth + f.bridge <= m.pd + 14);
    fits ? good++ : bad.push(shape);
  }
  return {
    pass: good === M.SHAPES.length,
    detail: `Test face 136 mm, PD 62 mm: ${good}/${M.SHAPES.length} shapes got frames within ±8 mm that suit the shape` +
            (bad.length ? ` (problem: ${bad.join(', ')})` : '.')
  };
}

// Check 4: the trained face-shape model loads and gives valid answers
async function checkModel() {
  const res = await fetch('shape-model.json', { cache: 'no-store' });
  if (!res.ok) return { pass: false, detail: 'shape-model.json not found, so the scan uses the fixed rules instead.' };
  const model = await res.json();
  const d = model.mean?.length;
  const shapeOk = d === 19 && model.std?.length === 19 && model.W?.length === 5 &&
    model.W.every(w => w.length === 20 && w.every(Number.isFinite));
  if (!shapeOk) return { pass: false, detail: 'Model file has the wrong size or invalid numbers.' };
  const p = M.predictShape(model, model.mean);
  const sum = Object.values(p.probs).reduce((a, b) => a + b, 0);
  return {
    pass: M.SHAPES.includes(p.shape) && Math.abs(sum - 1) < 1e-6,
    detail: `19 inputs, 5 shapes, trained on ${model.trainedOn} photos; probabilities add up to ${sum.toFixed(3)}.`
  };
}

const CHECKS = [
  { name: 'Frame catalogue is complete', run: checkCatalogue },
  { name: 'Iris maths gives the expected PD', run: checkIrisMaths },
  { name: 'Recommendations follow the size and shape rules', run: checkRecommendation },
  { name: 'Smart face-shape model is valid', run: checkModel }
];

async function runChecks() {
  $('checkList').innerHTML = CHECKS.map((c, i) =>
    `<div class="check" id="check${i}"><span class="icon">⏳</span><div><b>${c.name}</b><small>Running…</small></div></div>`).join('');
  for (let i = 0; i < CHECKS.length; i++) {
    let r;
    try { r = await CHECKS[i].run(); }
    catch (e) { r = { pass: false, detail: 'Error: ' + e.message }; }
    const row = $('check' + i);
    row.querySelector('.icon').textContent = r.pass ? '✅' : '❌';
    row.querySelector('small').textContent = r.detail;
    row.dataset.result = r.pass ? 'pass' : 'fail';
  }
  $('checkedAt').textContent = 'Last run: ' + new Date().toLocaleTimeString();
}

$('runAgain').addEventListener('click', runChecks);
runChecks();
