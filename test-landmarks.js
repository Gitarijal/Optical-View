// =====================================================================
// test-landmarks.js – Optical View, Test 1 (landmark accuracy, CelebA)
// Compares MediaPipe's points with the 5 hand-marked CelebA points and
// reports the NME for faces with and without glasses.
// =====================================================================
import { FaceLandmarker, FilesetResolver } from 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.3';

const $ = id => document.getElementById(id);
let landmarker, landmarks = null, attrs = null, photos = null, rows = [], stopped = false;

// ---------- 1. Load MediaPipe in IMAGE mode on the CPU ----------
async function init() {
  const vision = await FilesetResolver.forVisionTasks(
    'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.3/wasm');
  landmarker = await FaceLandmarker.createFromOptions(vision, {
    baseOptions: {
      modelAssetPath: 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task',
      delegate: 'CPU'
    },
    runningMode: 'IMAGE',
    numFaces: 1
  });
  setStatus('Model ready. Choose the three CelebA items (A, B and C).');
}
function setStatus(t, type = 'info') { $('status').textContent = t; $('status').className = 'status ' + type; }
function checkReady() {
  const ok = landmarks && attrs && photos && photos.size > 0 && landmarker;
  $('run').disabled = !ok;
  if (ok) setStatus(`Ready: ${landmarks.size} landmark rows, ${attrs.size} attribute rows, ${photos.size} photos. Press "Run test".`);
}

// ---------- 2. Read the CelebA files (.csv from Kaggle or .txt from the official site) ----------
function parseTable(text) {
  const lines = text.split(/\r?\n/).filter(l => l.trim());
  const split = l => (l.includes(',') ? l.split(',') : l.trim().split(/\s+/)).map(s => s.trim());
  const h = lines.findIndex(l => /lefteye_x|Eyeglasses/i.test(l));
  const header = split(lines[h]);
  const names = /image_id/i.test(header[0]) ? header.slice(1) : header;
  const map = new Map();
  for (let i = h + 1; i < lines.length; i++) {
    const parts = split(lines[i]);
    const row = {};
    names.forEach((n, j) => { row[n] = Number(parts[j + 1]); });
    map.set(parts[0], row);
  }
  return map;
}

$('lmFile').addEventListener('change', async e => { landmarks = parseTable(await e.target.files[0].text()); checkReady(); });
$('attrFile').addEventListener('change', async e => { attrs = parseTable(await e.target.files[0].text()); checkReady(); });
$('folder').addEventListener('change', e => {
  photos = new Map();
  for (const f of e.target.files) if (/\.(jpe?g|png)$/i.test(f.name)) photos.set(f.name, f);
  if (photos.size === 0) { setStatus('No photos found in that folder. Please choose the img_align_celeba folder again.', 'warn'); return; }
  checkReady();
});

// ---------- 3. Choose the same random photos every time (seeded) ----------
function seededRandom(seed) {
  return () => { seed |= 0; seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed);
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
}
function pick(ids, n, rand) {
  const a = [...ids].sort();
  for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(rand() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; }
  return a.slice(0, n);
}

// ---------- 4. Compare MediaPipe with the true points ----------
const d = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
const canvas = document.createElement('canvas');
const ctx = canvas.getContext('2d');

async function measure(file, gt) {
  const img = await createImageBitmap(file);
  const w = img.width, h = img.height;
  canvas.width = w * 2; canvas.height = h * 2;            // CelebA photos are small, so enlarge 2×
  ctx.drawImage(img, 0, 0, w * 2, h * 2);
  img.close();
  const res = landmarker.detect(canvas);
  if (!res.faceLandmarks || !res.faceLandmarks.length) return null;

  const p = res.faceLandmarks[0].map(q => ({ x: q.x * w, y: q.y * h }));
  const byX = (i, j) => (p[i].x < p[j].x ? [p[i], p[j]] : [p[j], p[i]]);
  const [eyeL, eyeR] = byX(468, 473);                       // iris centres
  const [mouthL, mouthR] = byX(61, 291);                    // mouth corners
  const mp = [eyeL, eyeR, p[1], mouthL, mouthR];            // 1 = nose tip
  const truth = [
    { x: gt.lefteye_x, y: gt.lefteye_y }, { x: gt.righteye_x, y: gt.righteye_y },
    { x: gt.nose_x, y: gt.nose_y },
    { x: gt.leftmouth_x, y: gt.leftmouth_y }, { x: gt.rightmouth_x, y: gt.rightmouth_y }
  ];
  const iod = d(truth[0], truth[1]);                        // distance between the true eye centres
  const e = mp.map((q, i) => d(q, truth[i]) / iod * 100);   // error of each point, in % of IOD
  return { nme: e.reduce((a, b) => a + b) / 5, eyes: (e[0] + e[1]) / 2, nose: e[2], mouth: (e[3] + e[4]) / 2 };
}

// ---------- 5. Run the test ----------
$('run').addEventListener('click', async () => {
  const n = Math.max(20, parseInt($('n').value) || 500);
  const usable = [...photos.keys()].filter(id => landmarks.has(id) && attrs.has(id));
  const rand = seededRandom(42);
  const groups = {
    'With glasses': pick(usable.filter(id => attrs.get(id).Eyeglasses === 1), n, rand),
    'Without glasses': pick(usable.filter(id => attrs.get(id).Eyeglasses === -1), n, rand)
  };
  const jobs = Object.entries(groups).flatMap(([g, ids]) => ids.map(id => ({ g, id })));
  if (jobs.length === 0) {
    setStatus('No matching photos: the photo names do not match the landmarks file. Check that you chose img_align_celeba.', 'error');
    return;
  }
  setStatus(`Found ${groups['With glasses'].length} photos with glasses and ${groups['Without glasses'].length} without. Starting…`);

  rows = []; stopped = false;
  $('run').disabled = true; $('stop').disabled = false;
  const start = performance.now();
  for (let i = 0; i < jobs.length && !stopped; i++) {
    const { g, id } = jobs[i];
    let r = null;
    try { r = await measure(photos.get(id), landmarks.get(id)); } catch { /* unreadable photo */ }
    rows.push({ id, group: g, found: !!r, ...(r || {}) });
    if (i % 10 === 0 || i === jobs.length - 1) {
      const left = Math.round((performance.now() - start) / 1000 / (i + 1) * (jobs.length - i - 1));
      $('bar').style.width = ((i + 1) / jobs.length * 100) + '%';
      setStatus(`Processing ${i + 1} / ${jobs.length} … about ${left} s left`);
      await new Promise(res => setTimeout(res));
    }
  }
  $('run').disabled = false; $('stop').disabled = true;
  setStatus(stopped ? 'Stopped. Results show the photos done so far.' : 'Finished!', 'ok');
  showResults();
});
$('stop').addEventListener('click', () => { stopped = true; });

// ---------- 6. Results ----------
const mean = a => a.reduce((s, v) => s + v, 0) / a.length;
const sd = a => { const m = mean(a); return Math.sqrt(a.reduce((s, v) => s + (v - m) ** 2, 0) / (a.length - 1)); };
const median = a => { const s = [...a].sort((x, y) => x - y), k = Math.floor(s.length / 2); return s.length % 2 ? s[k] : (s[k - 1] + s[k]) / 2; };
function normalP(z) {      // two-sided p-value from a z score (normal approximation)
  const t = 1 / (1 + 0.3275911 * Math.abs(z) / Math.SQRT2);
  const erf = 1 - (((((1.061405429 * t - 1.453152012) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-(z * z) / 2);
  return 1 - erf;
}

function showResults() {
  const groups = ['Without glasses', 'With glasses'];
  const stats = {};
  let html = '<table><tr><th>Group</th><th>Photos</th><th>Face found</th><th>Mean NME (%)</th><th>Median</th><th>SD</th>' +
    '<th>Eyes</th><th>Nose</th><th>Mouth</th><th>NME &gt; 10%</th></tr>';
  for (const g of groups) {
    const all = rows.filter(r => r.group === g), ok = all.filter(r => r.found), v = ok.map(r => r.nme);
    if (!v.length) continue;
    stats[g] = { v, m: mean(v), s: sd(v) };
    html += `<tr><th>${g}</th><td>${all.length}</td><td>${ok.length}</td><td><b>${mean(v).toFixed(2)}</b></td>` +
      `<td>${median(v).toFixed(2)}</td><td>${sd(v).toFixed(2)}</td>` +
      `<td>${mean(ok.map(r => r.eyes)).toFixed(2)}</td><td>${mean(ok.map(r => r.nose)).toFixed(2)}</td>` +
      `<td>${mean(ok.map(r => r.mouth)).toFixed(2)}</td><td>${(v.filter(x => x > 10).length / v.length * 100).toFixed(1)}%</td></tr>`;
  }
  $('table').innerHTML = html + '</table>';

  const a = stats['Without glasses'], b = stats['With glasses'];
  if (a && b) {
    $('summary').innerHTML = `<p>Without glasses: <span class="big-number">${a.m.toFixed(2)}%</span> &nbsp; ` +
      `With glasses: <span class="big-number">${b.m.toFixed(2)}%</span></p>`;
    const z = (b.m - a.m) / Math.sqrt(a.s ** 2 / a.v.length + b.s ** 2 / b.v.length);   // Welch test
    const p = normalP(z);
    $('stats').textContent = `Difference: ${(b.m - a.m).toFixed(2)} percentage points (Welch test z = ${z.toFixed(2)}, ` +
      `p ${p < 0.001 ? '< 0.001' : '= ' + p.toFixed(3)}). ` +
      (p < 0.05 ? 'The difference is statistically significant.' : 'The difference is not statistically significant.');
  }
  $('results').hidden = false;
}

$('csv').addEventListener('click', () => {
  const head = 'image,group,face_found,nme,eyes,nose,mouth';
  const lines = rows.map(r => [r.id, r.group, r.found ? 1 : 0,
    r.found ? r.nme.toFixed(3) : '', r.found ? r.eyes.toFixed(3) : '', r.found ? r.nose.toFixed(3) : '', r.found ? r.mouth.toFixed(3) : ''].join(','));
  const aEl = document.createElement('a');
  aEl.href = URL.createObjectURL(new Blob([[head, ...lines].join('\n')], { type: 'text/csv' }));
  aEl.download = 'test1_landmark_results.csv';
  aEl.click();
});

init();
