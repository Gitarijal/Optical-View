// =====================================================================
// tryon.js – Optical View
// 3D AR try-on with three.js. Glasses are built from the catalogue sizes
// (in mm) with realistic materials, then placed on the face using the
// MediaPipe landmarks.
// =====================================================================
import * as THREE from 'three';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { headAxes } from './measure.js';

// ---------- 1. Lens outlines for each style (outer side = +x) ----------
function drawOutline(path, style, w, h) {
  if (style === 'round' || style === 'oval') {
    path.absellipse(0, 0, w / 2, h / 2, 0, Math.PI * 2, false);
  } else if (style === 'aviator') {
    path.moveTo(-0.50 * w, 0.40 * h);
    path.bezierCurveTo(-0.10 * w, 0.52 * h, 0.35 * w, 0.52 * h, 0.50 * w, 0.38 * h);
    path.bezierCurveTo(0.58 * w, 0.05 * h, 0.45 * w, -0.35 * h, 0.15 * w, -0.50 * h);
    path.bezierCurveTo(-0.15 * w, -0.62 * h, -0.50 * w, -0.35 * h, -0.52 * w, 0.00 * h);
    path.bezierCurveTo(-0.54 * w, 0.20 * h, -0.52 * w, 0.35 * h, -0.50 * w, 0.40 * h);
  } else if (style === 'cateye') {
    path.moveTo(-0.50 * w, 0.20 * h);
    path.bezierCurveTo(-0.30 * w, 0.45 * h, 0.30 * w, 0.42 * h, 0.55 * w, 0.60 * h);
    path.bezierCurveTo(0.50 * w, 0.10 * h, 0.45 * w, -0.40 * h, 0.05 * w, -0.48 * h);
    path.bezierCurveTo(-0.35 * w, -0.52 * h, -0.52 * w, -0.20 * h, -0.50 * w, 0.20 * h);
  } else if (style === 'hexagon') {
    for (let i = 0; i < 6; i++) {
      const a = Math.PI / 6 + i * Math.PI / 3;
      const x = Math.cos(a) * w / 2 * 1.08, y = Math.sin(a) * h / 2 * 1.1;
      i === 0 ? path.moveTo(x, y) : path.lineTo(x, y);
    }
    path.closePath();
  } else {                                   // rectangle, square, browline
    const r = style === 'square' ? 0.24 : style === 'browline' ? 0.35 : 0.2;
    const x = -w / 2, y = -h / 2, c = Math.min(w, h) * r;
    path.moveTo(x + c, y);
    path.lineTo(x + w - c, y);     path.quadraticCurveTo(x + w, y, x + w, y + c);
    path.lineTo(x + w, y + h - c); path.quadraticCurveTo(x + w, y + h, x + w - c, y + h);
    path.lineTo(x + c, y + h);     path.quadraticCurveTo(x, y + h, x, y + h - c);
    path.lineTo(x, y + c);         path.quadraticCurveTo(x, y, x + c, y);
  }
  return path;
}

// Points around an outline (for metal wire rims and the browline top)
function outlinePoints(style, w, h, n = 90) {
  const pts = drawOutline(new THREE.Path(), style, w, h).getSpacedPoints(n);
  pts.pop();                                // last point = first point
  return pts.map(p => new THREE.Vector3(p.x, p.y, 1.5));
}

// ---------- 2. Materials ----------
function tortoiseTexture(base) {
  const c = document.createElement('canvas');
  c.width = c.height = 256;
  const g = c.getContext('2d');
  g.fillStyle = base;
  g.fillRect(0, 0, 256, 256);
  for (let i = 0; i < 160; i++) {
    const x = Math.random() * 256, y = Math.random() * 256, r = 6 + Math.random() * 24;
    const grad = g.createRadialGradient(x, y, 0, x, y, r);
    grad.addColorStop(0, Math.random() < 0.6 ? 'rgba(25,12,4,0.85)' : 'rgba(215,150,70,0.7)');
    grad.addColorStop(1, 'rgba(0,0,0,0)');
    g.fillStyle = grad;
    g.beginPath();
    g.ellipse(x, y, r, r * 0.6, Math.random() * Math.PI, 0, Math.PI * 2);
    g.fill();
  }
  const t = new THREE.CanvasTexture(c);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.repeat.set(1 / 35, 1 / 35);              // one tile = 35 mm
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

function makeMaterials(frame) {
  const isMetal = frame.material === 'metal';
  const rim = isMetal
    ? new THREE.MeshStandardMaterial({ color: frame.colour, metalness: 1, roughness: 0.28, envMapIntensity: 0.9 })
    : new THREE.MeshPhysicalMaterial({
        color: frame.material === 'tortoise' ? 0xffffff : frame.colour,
        map: frame.material === 'tortoise' ? tortoiseTexture(frame.colour) : null,
        roughness: 0.4, clearcoat: 0.5, clearcoatRoughness: 0.25,   // softly shiny plastic
        envMapIntensity: 0.3                                         // keeps dark colours dark
      });
  const steel = new THREE.MeshStandardMaterial({ color: 0xd0d4d8, metalness: 1, roughness: 0.25 });
  const pad = new THREE.MeshPhysicalMaterial({ color: 0xffffff, transparent: true, opacity: 0.5, roughness: 0.2 });
  const lens = new THREE.MeshPhysicalMaterial({
    color: frame.tint || 0xe6f0ff, transparent: true, opacity: frame.tint ? 0.68 : 0.1,
    roughness: 0.05, clearcoat: 1, envMapIntensity: 0.3, side: THREE.DoubleSide, depthWrite: false
  });
  return { rim, steel, pad, lens, isMetal };
}

// ---------- 3. Build one pair of glasses (all sizes in mm) ----------
function buildGlasses(frame, faceWidth) {
  const root = new THREE.Group();
  const g = new THREE.Group();               // everything sits a little lower than the pupils
  root.add(g);
  const { rim, steel, pad, lens, isMetal } = makeMaterials(frame);
  const w = frame.lensWidth, h = frame.lensHeight;
  const t = isMetal ? 1.4 : (frame.rim || 3.8);      // rim thickness
  const centre = (w + frame.bridge) / 2;
  g.position.y = -0.08 * h;

  // --- Lens rims ---
  let rimGeo;
  if (isMetal) {
    rimGeo = new THREE.TubeGeometry(new THREE.CatmullRomCurve3(outlinePoints(frame.style, w + t, h + t), true), 160, 0.75, 8, true);
  } else {
    const shape = drawOutline(new THREE.Shape(), frame.style, w + t * 2, h + t * 2);
    shape.holes.push(drawOutline(new THREE.Path(), frame.style, w, h));
    rimGeo = new THREE.ExtrudeGeometry(shape, {
      depth: 3.2, bevelEnabled: true, bevelThickness: 0.8, bevelSize: 0.5, bevelSegments: 3, curveSegments: 40
    });
  }
  const lensGeo = new THREE.ShapeGeometry(drawOutline(new THREE.Shape(), frame.style, w + 0.5, h + 0.5), 40);

  for (const side of [-1, 1]) {
    const eye = new THREE.Group();
    eye.add(new THREE.Mesh(rimGeo, rim));
    const l = new THREE.Mesh(lensGeo, lens);
    l.position.z = 1.6;
    eye.add(l);

    // Browline: thick plastic brow on top of a thin metal rim
    if (frame.style === 'browline') {
      const top = outlinePoints('browline', w + t * 2, h + t * 2).filter(p => p.y > 0.05 * h);
      const brow = new THREE.TubeGeometry(new THREE.CatmullRomCurve3(top), 60, 2.6, 10, false);
      eye.add(new THREE.Mesh(brow, new THREE.MeshPhysicalMaterial({ color: frame.browColour || '#1a1a1a', roughness: 0.4, clearcoat: 0.5, envMapIntensity: 0.3 })));
    }
    // Metal frames have clear nose pads
    if (isMetal) {
      const p = new THREE.Mesh(new THREE.SphereGeometry(1, 16, 12), pad);
      p.scale.set(2.2, 4, 1.5);
      p.position.set(-w / 2 + 3, -0.12 * h, -5);
      eye.add(p);
    }
    eye.position.x = side * centre;
    eye.scale.x = side;                      // mirror the left lens
    g.add(eye);
  }

  // --- Bridge ---
  const half = frame.bridge / 2 + t * 0.6;
  const bridgeMat = frame.style === 'browline' ? steel : rim;
  const bridge = new THREE.QuadraticBezierCurve3(
    new THREE.Vector3(-half, h * 0.2, 1.5), new THREE.Vector3(0, h * 0.36, 1.5), new THREE.Vector3(half, h * 0.2, 1.5));
  g.add(new THREE.Mesh(new THREE.TubeGeometry(bridge, 20, isMetal ? 0.8 : 2.0, 10), bridgeMat));
  if (frame.style === 'aviator') {          // aviators have a second, straight top bar
    const bar = new THREE.LineCurve3(new THREE.Vector3(-half - 2, h * 0.42, 1.5), new THREE.Vector3(half + 2, h * 0.42, 1.5));
    g.add(new THREE.Mesh(new THREE.TubeGeometry(bar, 4, 0.8, 8), rim));
  }

  // --- Hinges and temples (arms) ---
  const edge = centre + w / 2 + t * 0.8;
  const armMat = isMetal ? rim : rim.clone();
  if (armMat.map) { armMat.map = armMat.map.clone(); armMat.map.repeat.set(0.1, 1.5); armMat.map.needsUpdate = true; }
  for (const side of [-1, 1]) {
    const hinge = new THREE.Mesh(new THREE.BoxGeometry(4, 5, 5), isMetal ? rim : steel);
    hinge.position.set(side * edge, h * 0.25, -1.5);
    g.add(hinge);
    const arm = isMetal
      ? new THREE.Mesh(new THREE.CylinderGeometry(0.8, 0.8, frame.templeLength, 8).rotateX(Math.PI / 2), armMat)
      : new THREE.Mesh(new THREE.BoxGeometry(2.6, 4.5, frame.templeLength), armMat);
    arm.position.set(side * (edge + 1), h * 0.25, -frame.templeLength / 2 - 3);
    g.add(arm);
  }

  // --- Invisible head: hides the arms when they go behind the head ---
  const head = new THREE.Mesh(new THREE.SphereGeometry(1, 40, 24),
    new THREE.MeshBasicMaterial({ colorWrite: false }));
  head.scale.set(faceWidth * 0.47, faceWidth * 0.66, faceWidth * 0.62);
  head.position.set(0, -faceWidth * 0.12, -faceWidth * 0.62 - 9);
  head.renderOrder = -1;
  root.add(head);
  return root;
}

// ---------- 4. The try-on scene ----------
export class TryOn {
  constructor(canvas) {
    this.renderer = new THREE.WebGLRenderer({ canvas, alpha: true, antialias: true });
    this.scene = new THREE.Scene();
    this.camera = new THREE.OrthographicCamera(-1, 1, 1, -1, -3000, 3000);

    // Soft "room" reflections make metal and plastic look real
    const pmrem = new THREE.PMREMGenerator(this.renderer);
    this.scene.environment = pmrem.fromScene(new RoomEnvironment(this.renderer), 0.04).texture;
    const light = new THREE.DirectionalLight(0xffffff, 1.0);
    light.position.set(-200, 400, 600);          // light from the top, like a room light
    this.scene.add(light);
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0x333333, 0.5));

    this.glasses = null;
    this.pose = null;      // smoothed position, used to stop shaking
  }

  // Make the 3D canvas the same size as the video (1 unit = 1 pixel)
  resize(width, height) {
    this.width = width; this.height = height;
    this.renderer.setSize(width, height, false);
    Object.assign(this.camera, { left: -width / 2, right: width / 2, top: height / 2, bottom: -height / 2 });
    this.camera.updateProjectionMatrix();
  }

  setFrame(frame, faceWidth = 140) {
    if (this.glasses) this.scene.remove(this.glasses);
    this.glasses = buildGlasses(frame, faceWidth);
    this.glasses.visible = false;
    this.scene.add(this.glasses);
  }

  hide() { if (this.glasses) this.glasses.visible = false; this.render(); }

  // pts = landmarks in pixels (with depth), mmPerPx = iris scale for this frame
  update(pts, mmPerPx) {
    if (!this.glasses) return;
    const a = pts[468], b = pts[473];

    // Head rotation from the 3D landmarks
    const ax = headAxes(pts);
    const m = new THREE.Matrix4().makeBasis(
      new THREE.Vector3(...ax.x), new THREE.Vector3(...ax.y), new THREE.Vector3(...ax.z));
    const q = new THREE.Quaternion().setFromRotationMatrix(m);

    const target = {
      x: (a.x + b.x) / 2 - this.width / 2,          // pixels -> three.js units
      y: this.height / 2 - (a.y + b.y) / 2,
      scale: 1 / mmPerPx                              // mm -> pixels
    };

    // Smooth movement (stops shaking); size changes more slowly
    if (!this.pose) this.pose = { ...target, q };
    else {
      this.pose.x += (target.x - this.pose.x) * 0.6;
      this.pose.y += (target.y - this.pose.y) * 0.6;
      this.pose.scale += (target.scale - this.pose.scale) * 0.15;
      this.pose.q.slerp(q, 0.5);
    }

    const g = this.glasses;
    g.visible = true;
    g.position.set(this.pose.x, this.pose.y, 0);
    g.quaternion.copy(this.pose.q);
    g.scale.setScalar(this.pose.scale);
    this.render();
  }

  render() { this.renderer.render(this.scene, this.camera); }
}
