// =====================================================================
// scan.js – Optical View
// Runs the face scan: camera -> MediaPipe -> checks -> measure (30 frames)
// -> face shape -> recommend frames -> 3D try-on -> final results.
// =====================================================================
import { FaceLandmarker, FilesetResolver } from 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.3';
import * as M from './measure.js';
import { TryOn } from './tryon.js';

// ---------- 1. Page elements ----------
const $ = id => document.getElementById(id);
const video = $('video'), dots = $('dots'), ctx = dots.getContext('2d');
const tryOn = new TryOn($('three'));

let faceLandmarker, frames = [], shapeModel = null;
let collector = new M.MeasurementCollector();
let result = null, shapeInfo = null, recs = null, chosen = null;
let lastVideoTime = -1, brightness = 128, frameCount = 0;
let fpsFrames = 0, fpsStart = performance.now();
let latRec = null, lastPts = null, scanStart = null;
const oneOff = {};   // times measured once (model loading, scan, classification...)

// ---------- 2. Small helper to show messages ----------
function setStatus(text, type = 'info') {
  const s = $('status');
  s.textContent = text;
  s.className = 'status ' + type;
}

// ---------- 3. Start: load data, AI model and camera ----------
async function start() {
  // 3a. Frame catalogue (JSON)
  try {
    frames = await (await fetch('frames.json')).json();
  } catch {
    setStatus('Could not load frames.json. Please open the site with Live Server.', 'error');
    return;
  }

  // 3a+. Smart face-shape model (optional – the fixed rules are used if it is missing)
  try {
    const r = await fetch('shape-model.json');
    if (r.ok) shapeModel = await r.json();
  } catch { /* no model file */ }

  // 3b. MediaPipe Face Landmarker (runs on the CPU)
  const tLoad = performance.now();
  const vision = await FilesetResolver.forVisionTasks(
    'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.3/wasm'
  );
  faceLandmarker = await FaceLandmarker.createFromOptions(vision, {
    baseOptions: {
      modelAssetPath: 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task',
      delegate: 'CPU'
    },
    runningMode: 'VIDEO',
    numFaces: 1
  });
  oneOff.modelLoad = performance.now() - tLoad;

  // 3c. Camera (decision: camera allowed?)
  setStatus('Please allow the camera…');
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: 640, height: 480, facingMode: 'user' }
    });
    video.srcObject = stream;
  } catch {
    setStatus('Camera is needed. Please allow camera access and reload the page.', 'error');
    return;
  }

  video.addEventListener('loadeddata', () => {
    dots.width = video.videoWidth;
    dots.height = video.videoHeight;
    tryOn.resize(video.videoWidth, video.videoHeight);
    setStatus('Look straight at the camera…');
    loop();
  });
}

// ---------- 4. Lighting check (average brightness of a tiny copy) ----------
const tiny = document.createElement('canvas');
tiny.width = 40; tiny.height = 30;
const tinyCtx = tiny.getContext('2d', { willReadFrequently: true });

function measureBrightness() {
  tinyCtx.drawImage(video, 0, 0, 40, 30);
  const d = tinyCtx.getImageData(0, 0, 40, 30).data;
  let sum = 0;
  for (let i = 0; i < d.length; i += 4) sum += 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2];
  return sum / (d.length / 4);
}

// ---------- 5. Draw the face points ----------
// 468 face points in green, 10 iris points (468–477) in red
function drawDots(pts) {
  ctx.clearRect(0, 0, dots.width, dots.height);
  if (!$('showDots').checked) return;
  pts.forEach((p, i) => {
    const iris = i >= 468;
    ctx.fillStyle = iris ? '#FF0000' : '#00FF00';
    ctx.beginPath();
    ctx.arc(p.x, p.y, iris ? 2.2 : 1.3, 0, Math.PI * 2);
    ctx.fill();
  });
}

// ---------- 6. Main loop (runs for every video frame) ----------
function loop() {
  if (video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;
    const t0 = performance.now();
    const res = faceLandmarker.detectForVideo(video, t0);
    const t1 = performance.now();
    handleFrame(res);
    const t2 = performance.now();
    if (latRec) {                       // Test 4: latency of each stage
      latRec.detect.push(t1 - t0);
      latRec.frame.push(t2 - t0);
    }
    updateFps();
  }
  requestAnimationFrame(loop);
}

function handleFrame(res) {
  // Decision 1: face detected?
  if (!res.faceLandmarks || res.faceLandmarks.length === 0) {
    ctx.clearRect(0, 0, dots.width, dots.height);
    tryOn.hide();
    if (!result) setStatus('Move into the frame – no face found.', 'warn');
    return;
  }

  const pts = M.toPixels(res.faceLandmarks[0], dots.width, dots.height);
  lastPts = pts;
  const tDots = performance.now();
  drawDots(pts);
  if (latRec) latRec.dots.push(performance.now() - tDots);

  // After measuring: only keep the 3D glasses on the face
  if (result) {
    const tTry = performance.now();
    tryOn.update(pts, M.mmPerPixel(pts));
    if (latRec) latRec.tryon.push(performance.now() - tTry);
    return;
  }
  if (scanStart === null) scanStart = performance.now();

  // Decision 2: pose and lighting OK?
  if (frameCount++ % 10 === 0) brightness = measureBrightness();
  const pose = M.checkPose(pts);
  if (brightness < 60) return setStatus('Too dark – please improve the light.', 'warn');
  if (brightness > 230) return setStatus('Too bright – please avoid strong light behind or on you.', 'warn');
  if (M.irisDiameterPx(pts) < 8) return setStatus('Please move a little closer to the camera.', 'warn');
  if (!pose.ok) return setStatus(pose.message + '.', 'warn');

  // Measure this frame and collect 30 good frames
  collector.add(M.withFeatures(M.measureFrame(pts), pts));
  $('bar').style.width = (collector.progress() * 100) + '%';
  setStatus(`Measuring… keep still (${collector.frames.length}/${collector.size})`, 'info');

  if (collector.isDone()) finishMeasuring();
}

// ---------- 7. After 30 frames: median, face shape, recommendations ----------
function finishMeasuring() {
  oneOff.timeToResult = performance.now() - scanStart;
  result = collector.result();
  shapeInfo = M.classifyFaceShape(result);
  shapeInfo.label = shapeInfo.shape;
  let shapesForFrames = [shapeInfo.shape];
  if (shapeModel) {
    const p = M.predictShape(shapeModel, M.featuresOf(result));
    const pct = x => (x * 100).toFixed(0) + '%';
    const [[s1, p1], [s2, p2]] = Object.entries(p.probs).sort((a, b) => b[1] - a[1]);
    shapeInfo.shape = s1;
    shapeInfo.label = s1;
    if (p1 - p2 < 0.15) {
      // Two shapes are almost equally likely: show both, honestly
      shapeInfo.label = `${s1} / ${s2}`;
      shapesForFrames = [s1, s2];
      shapeInfo.why = `Your face is between ${s1} (${pct(p1)}) and ${s2} (${pct(p2)}), so frames that suit both shapes are shown.`;
    } else {
      shapeInfo.why = `The smart model is ${pct(p1)} sure (next: ${s2}, ${pct(p2)}), based on 19 measurements of your face outline.`;
    }
  }
  recs = M.recommendFrames(frames, result, shapesForFrames, 4);
  benchmarkOneOff(shapesForFrames);

  $('pd').textContent = result.pd.toFixed(1) + ' mm';
  $('fw').textContent = (result.faceWidth / 10).toFixed(1) + ' cm';
  $('nb').textContent = result.noseWidth.toFixed(1) + ' mm';
  $('shape').textContent = shapeInfo.label;
  $('why').innerHTML = `<b>Why ${shapeInfo.label}?</b> ${shapeInfo.why}
    <div class="ratios">
      <span>Length ÷ width: ${shapeInfo.lengthRatio.toFixed(2)}</span>
      <span>Jaw ÷ width: ${shapeInfo.jawCheek.toFixed(2)}</span>
      <span>Forehead ÷ jaw: ${shapeInfo.foreheadJaw.toFixed(2)}</span>
    </div>`;
  $('why').hidden = false;

  $('recNote').textContent = recs.exactMatch
    ? `Best frames for your ${shapeInfo.label.toLowerCase()} face. Click a frame to try it on.`
    : 'No frame matched both your size and face shape, so here are the closest sizes.';

  $('recs').innerHTML = recs.frames.map((f, i) => `
    <div class="rec" data-i="${i}">
      <div class="rec-top">
        <h3><span class="swatch" style="background:${f.colour}"></span>${f.name}</h3>
        <span class="size">${f.lensWidth}□${f.bridge}-${f.templeLength}</span>
      </div>
      <ul>${f.reasons.map(r => `<li>${r}</li>`).join('')}</ul>
    </div>`).join('');

  // All other frames from the catalogue, so the user can try any of them
  const recIds = recs.frames.map(f => f.id);
  const others = frames.filter(f => !recIds.includes(f.id));
  $('more').innerHTML = others.map(f => `
    <button class="chip" data-id="${f.id}">
      <span class="swatch" style="background:${f.colour}"></span>
      <span>${f.name}${f.tint ? '<span class="tint">SUN</span>' : ''}<small>${f.style} · ${f.totalWidth} mm</small></span>
    </button>`).join('');
  $('moreBox').hidden = false;

  document.querySelectorAll('.rec').forEach(card =>
    card.addEventListener('click', () => chooseFrame(recs.frames[Number(card.dataset.i)])));
  document.querySelectorAll('.chip').forEach(chip =>
    chip.addEventListener('click', () => chooseFrame(frames.find(f => f.id === chip.dataset.id))));

  chooseFrame(recs.frames[0]);
  $('finish').disabled = false;
  setStatus('Done! Try on your frames – click another frame to switch.', 'ok');
}

function chooseFrame(frame) {
  chosen = frame;
  tryOn.setFrame(frame, result.faceWidth);
  document.querySelectorAll('.rec').forEach(c =>
    c.classList.toggle('active', recs.frames[Number(c.dataset.i)].id === frame.id));
  document.querySelectorAll('.chip').forEach(c => c.classList.toggle('active', c.dataset.id === frame.id));
}

// ---------- 8. Final results pop-up ----------
function showResults() {
  const row = (a, b) => `<tr><td>${a}</td><td>${b}</td></tr>`;
  $('summary').innerHTML = `
    <table class="summary-table">
      ${row('Pupillary distance (PD)', `${result.pd.toFixed(1)} mm (${(result.pd / 10).toFixed(2)} cm)`)}
      ${row('Face width', `${(result.faceWidth / 10).toFixed(1)} cm`)}
      ${row('Nose bridge', `${(result.noseWidth / 10).toFixed(1)} cm`)}
      ${row('Face shape', shapeInfo.label)}
      ${row('Chosen frame', `${chosen.name} (${chosen.lensWidth}□${chosen.bridge}-${chosen.templeLength})`)}
      ${row('Other good frames', recs.frames.filter(f => f.id !== chosen.id).map(f => f.name).join(', ') || '–')}
    </table>`;
  takeSnapshot();
  $('modal').classList.add('open');
}

// ---------- 8b. Photo of the face with the chosen frame ----------
// The photo is drawn on a canvas in memory only. It is never saved,
// downloaded or uploaded, and it is wiped when the pop-up is closed.
function takeSnapshot() {
  const snap = $('snapshot');
  snap.width = video.videoWidth;
  snap.height = video.videoHeight;
  const c = snap.getContext('2d');
  c.save();
  c.translate(snap.width, 0);          // mirror, the same as the live view
  c.scale(-1, 1);
  c.drawImage(video, 0, 0, snap.width, snap.height);
  tryOn.render();                      // draw the glasses, then copy them at once
  c.drawImage($('three'), 0, 0, snap.width, snap.height);
  c.restore();
}

function clearSnapshot() {
  const snap = $('snapshot');
  snap.getContext('2d').clearRect(0, 0, snap.width, snap.height);
  snap.width = snap.height = 0;        // removes the photo from memory
}

// ---------- 9. Buttons ----------
$('finish').addEventListener('click', showResults);
// Two ways to save: results only (default, no image of the user, UK GDPR
// data minimisation) or with the photo, if the user chooses it.
function printResults(withPhoto) {
  document.body.classList.toggle('no-photo', !withPhoto);
  window.print();
}
window.addEventListener('afterprint', () => document.body.classList.remove('no-photo'));
$('pdfNoPhoto').addEventListener('click', () => printResults(false));
$('pdfPhoto').addEventListener('click', () => printResults(true));

$('close').addEventListener('click', () => {
  clearSnapshot();
  $('modal').classList.remove('open');
});
$('again').addEventListener('click', () => {
  collector.reset();
  scanStart = null;
  result = shapeInfo = recs = chosen = null;
  tryOn.hide();
  $('bar').style.width = '0';
  ['pd', 'fw', 'nb', 'shape'].forEach(id => $(id).textContent = '–');
  $('recs').innerHTML = '';
  $('moreBox').hidden = true;
  $('why').hidden = true;
  $('recNote').textContent = 'Your frames will appear here after the scan.';
  $('finish').disabled = true;
  setStatus('Look straight at the camera…');
});

// ---------- 10. Speed (FPS) for Test 3 ----------
// "Record speed" button: saves the FPS every second for 30 seconds,
// then shows the average, minimum, maximum and standard deviation.
let recording = null;
const recBtn = document.createElement('button');
recBtn.className = 'btn-light';
recBtn.textContent = 'Record speed (30 s)';
recBtn.style.cssText = 'padding:6px 14px;font-size:0.8rem;margin-left:10px';
$('fps').after(recBtn);
const fpsLog = document.createElement('div');
fpsLog.className = 'note';
fpsLog.style.marginTop = '14px';
document.querySelector('.panel').appendChild(fpsLog);

recBtn.addEventListener('click', () => {
  recording = { values: [], until: performance.now() + 30000, stage: result ? 'Try-on' : 'Scanning' };
  recBtn.disabled = true;
});

function updateFps() {
  fpsFrames++;
  const now = performance.now();
  if (now - fpsStart >= 1000) {
    const fps = fpsFrames * 1000 / (now - fpsStart);
    $('fps').textContent = `FPS: ${Math.round(fps)} · CPU`;
    fpsFrames = 0;
    fpsStart = now;

    if (recording) {
      recording.values.push(fps);
      const left = Math.max(0, Math.ceil((recording.until - now) / 1000));
      recBtn.textContent = `Recording… ${left} s`;
      if (now >= recording.until) finishRecording();
    }
  }
}

function finishRecording() {
  const v = recording.values;
  const avg = v.reduce((a, b) => a + b, 0) / v.length;
  const sd = Math.sqrt(v.reduce((a, b) => a + (b - avg) ** 2, 0) / v.length);
  const line = `${recording.stage}: average ${avg.toFixed(1)} FPS · min ${Math.min(...v).toFixed(0)} · max ${Math.max(...v).toFixed(0)} · SD ${sd.toFixed(1)} (${v.length} s)`;
  fpsLog.innerHTML += `<div>📊 ${line}</div>`;
  recording = null;
  recBtn.disabled = false;
  recBtn.textContent = 'Record speed (30 s)';
}

// ---------- 11. Latency of each stage (Test 4) ----------
// Records how many milliseconds each stage takes, for 30 seconds of try-on.
// Stages that run only once (classification, recommendation) are too fast to
// time once, so they are run 1,000 times and the average is taken.
function benchmarkOneOff(shapes) {
  const N = 1000;
  if (lastPts) {
    let t = performance.now();
    for (let i = 0; i < N; i++) { M.checkPose(lastPts); M.withFeatures(M.measureFrame(lastPts), lastPts); }
    oneOff.measure = (performance.now() - t) / N;
  }
  let t = performance.now();
  for (let i = 0; i < N; i++) {
    M.classifyFaceShape(result);
    if (shapeModel) M.predictShape(shapeModel, M.featuresOf(result));
  }
  oneOff.classify = (performance.now() - t) / N;
  t = performance.now();
  for (let i = 0; i < N; i++) M.recommendFrames(frames, result, shapes, 4);
  oneOff.recommend = (performance.now() - t) / N;
}

const latBtn = document.createElement('button');
latBtn.className = 'btn-light';
latBtn.textContent = 'Record latency (30 s)';
latBtn.style.cssText = 'padding:6px 14px;font-size:0.8rem;margin-left:10px';
recBtn.after(latBtn);
const latBox = document.createElement('div');
latBox.className = 'note';
latBox.style.marginTop = '14px';
document.querySelector('.panel').appendChild(latBox);

latBtn.addEventListener('click', () => {
  if (!result) { latBox.textContent = 'Please finish a scan first, then record latency during the try-on.'; return; }
  latRec = { detect: [], dots: [], tryon: [], frame: [] };
  latBtn.disabled = true;
  let left = 30;
  latBtn.textContent = `Recording… ${left} s`;
  const timer = setInterval(() => {
    left--;
    latBtn.textContent = `Recording… ${left} s`;
    if (left <= 0) { clearInterval(timer); finishLatency(); }
  }, 1000);
});

function stats(v) {
  const s = [...v].sort((a, b) => a - b);
  const mean = v.reduce((a, b) => a + b, 0) / v.length;
  return { mean, median: s[Math.floor(s.length / 2)], p95: s[Math.floor(s.length * 0.95)], n: v.length };
}

function finishLatency() {
  const rows = [
    ['Face detection (MediaPipe)', 'per frame', stats(latRec.detect)],
    ['Drawing the face points', 'per frame', stats(latRec.dots)],
    ['3D try-on (three.js)', 'per frame', stats(latRec.tryon)],
    ['Whole frame', 'per frame', stats(latRec.frame)],
  ];
  const once = [
    ['Quality checks + measurement', 'per frame', oneOff.measure],
    ['Face-shape classification', 'once', oneOff.classify],
    ['Frame recommendation', 'once', oneOff.recommend],
    ['Time to result (face found → 30 good frames)', 'once', oneOff.timeToResult],
    ['Loading the AI model', 'once', oneOff.modelLoad],
  ];
  latRec = null;
  latBtn.disabled = false;
  latBtn.textContent = 'Record latency (30 s)';

  const f = x => (x === undefined ? '–' : x < 1 ? x.toFixed(3) : x.toFixed(1));
  const max = Math.max(...rows.map(r => r[2].mean));
  latBox.innerHTML = `<b>Latency (milliseconds)</b>
    <table class="lat-table">
      <tr><th>Stage</th><th>When</th><th>Mean</th><th>Median</th><th>95th %</th></tr>
      ${rows.map(([n, w, st]) => `<tr><td>${n}</td><td>${w}</td><td>${f(st.mean)}</td><td>${f(st.median)}</td><td>${f(st.p95)}</td></tr>`).join('')}
      ${once.map(([n, w, v]) => `<tr><td>${n}</td><td>${w}</td><td>${f(v)}</td><td>–</td><td>–</td></tr>`).join('')}
    </table>
    <div class="lat-bars">
      ${rows.map(([n, , st]) => `<div class="lat-row"><span>${n}</span><div class="lat-bar" style="width:${(st.mean / max * 100).toFixed(0)}%"></div><b>${f(st.mean)} ms</b></div>`).join('')}
    </div>
    <p>${rows[0][2].n} frames recorded.</p>`;

  const csv = ['stage,when,mean_ms,median_ms,p95_ms,samples',
    ...rows.map(([n, w, st]) => `${n},${w},${st.mean.toFixed(3)},${st.median.toFixed(3)},${st.p95.toFixed(3)},${st.n}`),
    ...once.map(([n, w, v]) => `${n},${w},${v === undefined ? '' : v.toFixed(3)},,,1`)].join('\n');
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([csv], { type: 'text/csv' }));
  a.download = 'latency.csv';
  a.textContent = '⬇ Download latency.csv';
  a.className = 'btn-light';
  a.style.cssText = 'display:inline-block;padding:6px 14px;font-size:0.8rem;margin-top:8px;text-decoration:none';
  latBox.appendChild(a);
}

start();
