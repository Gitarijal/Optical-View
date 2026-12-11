// =====================================================================
// test-shape.js – Optical View, Test 2 (face-shape accuracy)
// Runs MediaPipe on every photo of the Kaggle Face Shape Dataset,
// classifies the face shape with the same rules as the app, and
// reports accuracy, a confusion matrix and a CSV file.
// =====================================================================
import { FaceLandmarker, FilesetResolver } from 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.3';
import * as M from './measure.js';

const $ = id => document.getElementById(id);
const SHAPES = ['Heart', 'Oblong', 'Oval', 'Round', 'Square'];
const RULE_NAMES = {
  oblongRatio: 'Oblong if length ÷ width ≥',
  heartRatio: 'Heart if forehead ÷ jaw ≥',
  squareJaw: 'Square if jaw ÷ width ≥',
  squareMaxRatio: '…and length ÷ width <',
  roundRatio: 'Round if length ÷ width <'
};

let landmarker, files = [], rows = [], stopped = false, model = null;
let rules = { ...M.SHAPE_RULES };

// ---------- 1. Load MediaPipe in IMAGE mode (one photo at a time) ----------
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
  // A model saved earlier (shape-model.json in the same folder) is loaded if it exists
  try {
    const r = await fetch('shape-model.json');
    if (r.ok) { model = await r.json(); $('trainNote').textContent = `Loaded shape-model.json (trained on ${model.trainedOn} photos).`; }
  } catch { /* no saved model yet */ }
  setStatus('Model ready. Choose the dataset folder.');
  drawRuleInputs();
}

function setStatus(text, type = 'info') { $('status').textContent = text; $('status').className = 'status ' + type; }

// ---------- 2. Read the true shape from the folder name ----------
function trueShape(file) {
  const parts = (file.webkitRelativePath || file.name).split('/');
  return SHAPES.find(s => parts.some(p => p.toLowerCase() === s.toLowerCase()));
}

$('folder').addEventListener('change', e => {
  files = [...e.target.files].filter(f => /\.(jpe?g|png|webp|bmp)$/i.test(f.name) && trueShape(f));
  setStatus(`${files.length} photos found. Press "Run test".`);
  $('run').disabled = files.length === 0 || !landmarker;
});

// ---------- 3. Run MediaPipe on every photo ----------
$('run').addEventListener('click', async () => {
  rows = []; stopped = false;
  $('run').disabled = true; $('stop').disabled = false;
  const start = performance.now();

  for (let i = 0; i < files.length && !stopped; i++) {
    const file = files[i];
    const row = { file: file.webkitRelativePath || file.name, truth: trueShape(file) };
    try {
      const img = await createImageBitmap(file);
      const res = landmarker.detect(img);
      if (res.faceLandmarks && res.faceLandmarks.length) {
        const pts = M.toPixels(res.faceLandmarks[0], img.width, img.height);
        const m = M.measureFrame(pts);
        row.lengthRatio = m.length / m.faceWidth;
        row.jawCheek = m.jaw / m.faceWidth;
        row.foreheadJaw = m.forehead / m.jaw;
        row.measures = m;
        row.features = M.shapeFeatures(pts);
      }
      img.close();
    } catch { /* unreadable photo: counted as "no face" */ }
    rows.push(row);

    if (i % 10 === 0 || i === files.length - 1) {
      const sec = (performance.now() - start) / 1000;
      const left = Math.round(sec / (i + 1) * (files.length - i - 1));
      $('bar').style.width = ((i + 1) / files.length * 100) + '%';
      setStatus(`Processing ${i + 1} / ${files.length} … about ${left} s left`);
      await new Promise(r => setTimeout(r));          // let the page update
    }
  }
  $('run').disabled = false; $('stop').disabled = true;
  setStatus(stopped ? 'Stopped. Results show the photos done so far.' : 'Finished!', 'ok');
  showResults();
});

$('stop').addEventListener('click', () => { stopped = true; });

// ---------- 4. Classify with the current rules and show the results ----------
function classifyAll(r = rules) {
  for (const row of rows) {
    row.predicted = row.measures ? M.classifyFaceShape(row.measures, r).shape : null;
  }
}

function accuracyOf(r) {
  let ok = 0, n = 0;
  for (const row of rows) {
    if (!row.measures) continue;
    n++;
    if (M.classifyFaceShape(row.measures, r).shape === row.truth) ok++;
  }
  return n ? ok / n : 0;
}

function showResults() {
  classifyAll();
  const used = rows.filter(r => r.measures);
  const correct = used.filter(r => r.predicted === r.truth).length;
  $('acc').textContent = used.length ? (correct / used.length * 100).toFixed(1) + '%' : '–';
  $('counts').textContent = `${used.length} photos with a face ` +
    `(${rows.length - used.length} photos had no face found and were left out).`;

  // If a model exists, show its accuracy and use it for the matrix
  let key = 'predicted';
  if (model) {
    used.forEach(r => { r.modelPredicted = M.predictShape(model, r.features).shape; });
    const mc = used.filter(r => r.modelPredicted === r.truth).length;
    $('macc').textContent = (mc / used.length * 100).toFixed(1) + '%';
    $('modelLine').hidden = false;
    key = 'modelPredicted';
  }
  $('matrixTitle').textContent = `Confusion matrix – ${model ? 'smart model' : 'rules'} (rows = true shape, columns = predicted shape)`;

  // Confusion matrix
  let html = '<table><tr><th>True \\ Predicted</th>' + SHAPES.map(s => `<th>${s}</th>`).join('') + '<th>Accuracy</th></tr>';
  for (const t of SHAPES) {
    const ofT = used.filter(r => r.truth === t);
    html += `<tr><th>${t}</th>` + SHAPES.map(p => {
      const n = ofT.filter(r => r[key] === p).length;
      return `<td class="${t === p ? 'hit' : ''}">${n}</td>`;
    }).join('') + `<td>${ofT.length ? (ofT.filter(r => r[key] === t).length / ofT.length * 100).toFixed(1) + '%' : '–'}</td></tr>`;
  }
  $('matrix').innerHTML = html + '</table>';
  $('results').hidden = false;
  $('tuning').hidden = false;
  $('training').hidden = false;
}

// ---------- 5. Threshold inputs, Apply and Auto-tune ----------
function drawRuleInputs() {
  $('rules').innerHTML = Object.keys(RULE_NAMES).map(k => `
    <label>${RULE_NAMES[k]}<input type="number" step="0.01" id="r_${k}" value="${rules[k].toFixed(2)}"></label>`).join('');
}

$('apply').addEventListener('click', () => {
  for (const k of Object.keys(RULE_NAMES)) rules[k] = parseFloat($('r_' + k).value);
  showResults();
  $('tuneNote').textContent = `Using: ${JSON.stringify(rules)}`;
});

// Coordinate search: improve one number at a time, repeat a few rounds
$('tune').addEventListener('click', () => {
  const ranges = {
    oblongRatio: [1.10, 1.50], heartRatio: [1.00, 1.35], squareJaw: [0.70, 1.00],
    squareMaxRatio: [1.00, 1.40], roundRatio: [1.00, 1.30]
  };
  const before = accuracyOf(rules);
  let best = { ...rules }, bestAcc = before;
  for (let round = 0; round < 4; round++) {
    for (const k of Object.keys(ranges)) {
      for (let v = ranges[k][0]; v <= ranges[k][1] + 1e-9; v += 0.01) {
        const test = { ...best, [k]: +v.toFixed(2) };
        const a = accuracyOf(test);
        if (a > bestAcc) { bestAcc = a; best = test; }
      }
    }
  }
  rules = best;
  drawRuleInputs();
  showResults();
  $('tuneNote').textContent =
    `Accuracy ${(before * 100).toFixed(1)}% → ${(bestAcc * 100).toFixed(1)}%. ` +
    `Copy these numbers into SHAPE_RULES in measure.js: ${JSON.stringify(rules)}`;
});

// ---------- 6. CSV file for Excel ----------
$('csv').addEventListener('click', () => {
  const head = 'file,true_shape,rules_predicted,rules_correct,model_predicted,model_correct,length_width,jaw_width,forehead_jaw';
  const lines = rows.map(r => [
    `"${r.file}"`, r.truth, r.predicted || 'no_face',
    r.measures ? (r.predicted === r.truth ? 1 : 0) : '',
    r.modelPredicted || '', r.modelPredicted ? (r.modelPredicted === r.truth ? 1 : 0) : '',
    r.lengthRatio?.toFixed(4) ?? '', r.jawCheek?.toFixed(4) ?? '', r.foreheadJaw?.toFixed(4) ?? ''
  ].join(','));
  const blob = new Blob([[head, ...lines].join('\n')], { type: 'text/csv' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'test2_face_shape_results.csv';
  a.click();
});

// ---------- 7. Train the smart model (logistic regression) ----------
$('train').addEventListener('click', async () => {
  const used = rows.filter(r => r.features);
  if (used.length < 50) { $('trainNote').textContent = 'Run the test on the training_set first.'; return; }
  $('trainNote').textContent = `Training on ${used.length} photos… (a few seconds)`;
  await new Promise(r => setTimeout(r, 50));
  model = M.trainShapeModel(used.map(r => r.features), used.map(r => M.SHAPES.indexOf(r.truth)));
  showResults();
  $('saveModel').disabled = false;
  $('trainNote').textContent = 'Model trained. Now download shape-model.json, then choose the testing_set and press Run test.';
});

$('saveModel').addEventListener('click', () => {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([JSON.stringify(model)], { type: 'application/json' }));
  a.download = 'shape-model.json';
  a.click();
});

init();
