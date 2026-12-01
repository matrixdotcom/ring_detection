// Ring try-on in the browser: MediaPipe hand landmarks + a three.js ring, all on this device.
// Geometry follows main.py (ring pose on the finger's base bone, stone on the back of the hand,
// One Euro smoothing of the landmarks and of the ring's pose, depth-only finger occluders).
//
// Coordinates: "image space" is video pixels, x right, y down, z away from the camera (as in
// main.py). The three.js world is image space turned 180 degrees about x (x, -y, -z): a proper
// rotation, so the ring keeps its handedness and three.js lights it the usual way (y up, camera
// looking down -z).
import * as THREE from 'three';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

const MP_VERSION = '0.10.35';
const MP_BASE = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP_VERSION}`;
const HAND_MODEL = 'models/hand_landmarker.task';
const HAND_MODEL_REMOTE = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task';

const FINGERS = { Thumb: [2, 3, 4], Index: [5, 6, 8], Middle: [9, 10, 12], Ring: [13, 14, 16], Pinky: [17, 18, 20] };
// Bones as capsules: joint, joint, radius in knuckle spacings (as main.py's BONES)
const BONES = [
  [1, 2, .55], [2, 3, .50], [3, 4, .45], [5, 6, .44], [6, 7, .40], [7, 8, .36],
  [9, 10, .45], [10, 11, .41], [11, 12, .37], [13, 14, .43], [14, 15, .39], [15, 16, .35],
  [17, 18, .38], [18, 19, .34], [19, 20, .31], [0, 1, .60], [0, 5, .60], [0, 9, .60], [0, 13, .60], [0, 17, .60],
  [1, 5, .55], [5, 9, .50], [9, 13, .50], [13, 17, .50]];
const boneRadius = (i, j) => (BONES.find(b => b[0] === i && b[1] === j) || [0, 0, .43])[2];
const METALS = { 'Yellow gold': [1.0, .71, .29], 'Rose gold': [.955, .637, .538], 'White gold': [.86, .85, .82],
  'Platinum': [.672, .637, .585], 'Silver': [.972, .96, .915] };
const METAL_SWATCH = { 'As designed': 'linear-gradient(135deg,#f3e7c8,#b9b2a6)', 'Yellow gold': '#d9b05a',
  'Rose gold': '#e2a990', 'White gold': '#dcdad3', 'Platinum': '#bdb6ab', 'Silver': '#eeeeea' };
const CLEARANCE = 0.03, OCCLUSION_MARGIN = 0.2, POSE_MIN_CUTOFF = 0.6, POSE_BETA = 0.12;

const $ = id => document.getElementById(id);
const video = $('video'), glCanvas = $('gl'), dbg = $('dbg'), stage = $('stage'), statusEl = $('status');

// ------------------------------------------------------------------ settings (remembered)
const settings = { model: 0, metal: 'As designed', finger: 'Ring', size: 100, position: 69, mirror: null, debug: false };
try { Object.assign(settings, JSON.parse(localStorage.getItem('ringTryOn') || '{}')); } catch (e) { /* none */ }
const save = () => { try { localStorage.setItem('ringTryOn', JSON.stringify(settings)); } catch (e) { /* private mode */ } };

// ------------------------------------------------------------------ small vector helpers
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const mul = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = a => Math.hypot(a[0], a[1], a[2]);
const unit = a => { const n = norm(a) || 1; return [a[0] / n, a[1] / n, a[2] / n]; };
const alphaOf = (cutoff, dt) => 1 / (1 + 1 / (2 * Math.PI * cutoff * dt));

// (21, 3) hand in pixels: x, y from the image landmarks, z from the metric world landmarks seen
// along the viewing direction that best explains the 2D shape (main.hand_points).
function handPoints(lms, wls, W, H) {
  const n = lms.length, p = lms.map(l => [l.x * W, l.y * H]);
  if (!wls || wls.length !== n) return lms.map(l => [l.x * W, l.y * H, l.z * W]);
  const w = wls.map(l => [l.x, l.y, l.z]);
  const pm = [0, 0], wm = [0, 0, 0];
  for (let i = 0; i < n; i++) { pm[0] += p[i][0] / n; pm[1] += p[i][1] / n; for (let k = 0; k < 3; k++) wm[k] += w[i][k] / n; }
  const pc = p.map(q => [q[0] - pm[0], q[1] - pm[1]]), wc = w.map(q => sub(q, wm));
  const A = [[0, 0, 0], [0, 0, 0], [0, 0, 0]], B = [[0, 0], [0, 0], [0, 0]];
  for (let i = 0; i < n; i++) for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) A[r][c] += wc[i][r] * wc[i][c];
    B[r][0] += wc[i][r] * pc[i][0]; B[r][1] += wc[i][r] * pc[i][1];
  }
  const det = A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1]) - A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0])
    + A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0]);
  if (Math.abs(det) < 1e-18) return lms.map(l => [l.x * W, l.y * H, l.z * W]);
  const inv = [
    [(A[1][1] * A[2][2] - A[1][2] * A[2][1]) / det, (A[0][2] * A[2][1] - A[0][1] * A[2][2]) / det, (A[0][1] * A[1][2] - A[0][2] * A[1][1]) / det],
    [(A[1][2] * A[2][0] - A[1][0] * A[2][2]) / det, (A[0][0] * A[2][2] - A[0][2] * A[2][0]) / det, (A[0][2] * A[1][0] - A[0][0] * A[1][2]) / det],
    [(A[1][0] * A[2][1] - A[1][1] * A[2][0]) / det, (A[0][1] * A[2][0] - A[0][0] * A[2][1]) / det, (A[0][0] * A[1][1] - A[0][1] * A[1][0]) / det]];
  const m = [0, 1, 2].map(r => [0, 1].map(c => inv[r][0] * B[0][c] + inv[r][1] * B[1][c] + inv[r][2] * B[2][c]));
  // closest orthographic camera: axes = m (m^T m)^-1/2, scale = mean singular value
  const g00 = m[0][0] ** 2 + m[1][0] ** 2 + m[2][0] ** 2, g11 = m[0][1] ** 2 + m[1][1] ** 2 + m[2][1] ** 2;
  const g01 = m[0][0] * m[0][1] + m[1][0] * m[1][1] + m[2][0] * m[2][1];
  const gdet = Math.max(g00 * g11 - g01 * g01, 1e-24), sd = Math.sqrt(gdet), st = Math.sqrt(g00 + g11 + 2 * sd);
  const s00 = (g00 + sd) / st, s11 = (g11 + sd) / st, s01 = g01 / st, sdet = s00 * s11 - s01 * s01;
  const i00 = s11 / sdet, i11 = s00 / sdet, i01 = -s01 / sdet;
  const ax0 = [0, 1, 2].map(r => m[r][0] * i00 + m[r][1] * i01), ax1 = [0, 1, 2].map(r => m[r][0] * i01 + m[r][1] * i11);
  const view = cross(ax0, ax1);
  const tr = g00 + g11, disc = Math.sqrt(Math.max(tr * tr / 4 - gdet, 0));
  const scale = (Math.sqrt(tr / 2 + disc) + Math.sqrt(Math.max(tr / 2 - disc, 0))) / 2;
  return p.map((q, i) => [q[0], q[1], scale * dot(wc[i], view)]);
}

class OneEuro {           // per-landmark speed-adaptive smoothing (main.OneEuroFilter)
  constructor(minCutoff = .5, beta = .05, dCutoff = 1, zFactor = .5) { Object.assign(this, { minCutoff, beta, dCutoff, zFactor }); this.x = null; }
  filter(x, t) {
    if (!this.x) { this.x = x.map(p => p.slice()); this.dx = x.map(() => [0, 0, 0]); this.t = t; return this.x; }
    const dt = Math.max(t - this.t, 1e-3), aD = alphaOf(this.dCutoff, dt);
    for (let i = 0; i < x.length; i++) {
      for (let k = 0; k < 3; k++) this.dx[i][k] = aD * (x[i][k] - this.x[i][k]) / dt + (1 - aD) * this.dx[i][k];
      const cutoff = this.minCutoff + this.beta * Math.hypot(this.dx[i][0], this.dx[i][1]);
      const a = alphaOf(cutoff, dt), az = alphaOf(cutoff * this.zFactor, dt);
      for (let k = 0; k < 3; k++) this.x[i][k] += (k === 2 ? az : a) * (x[i][k] - this.x[i][k]);
    }
    this.t = t;
    return this.x;
  }
}

class PoseFilter {        // the ring's centre, axis angle and width (main.PoseFilter)
  constructor() { this.x = null; this.velocity = [0, 0]; }
  filter(cx, cy, angle, width, t) {
    const x = [cx, cy, angle, Math.log(Math.max(width, 1e-3))];
    if (!this.x) { this.x = x; this.dx = [0, 0, 0, 0]; this.t = t; return [cx, cy, angle, width]; }
    const turn = x[2] - this.x[2];
    x[2] = this.x[2] + turn - 2 * Math.PI * Math.round(turn / (2 * Math.PI));   // unwrap the angle
    const dt = Math.max(t - this.t, 1e-3), aD = alphaOf(1, dt);
    for (let k = 0; k < 4; k++) this.dx[k] = aD * (x[k] - this.x[k]) / dt + (1 - aD) * this.dx[k];
    const edge = Math.exp(this.x[3]);
    const speed = Math.max(Math.hypot(this.dx[0], this.dx[1]), Math.abs(this.dx[2]) * edge, Math.abs(this.dx[3]) * edge);
    const cutoff = POSE_MIN_CUTOFF + POSE_BETA * speed, a = alphaOf(cutoff, dt), aW = alphaOf(cutoff / 2, dt);
    for (let k = 0; k < 4; k++) this.x[k] += (k === 3 ? aW : a) * (x[k] - this.x[k]);
    this.t = t; this.velocity = [this.dx[0], this.dx[1]];
    return [this.x[0], this.x[1], this.x[2], Math.exp(this.x[3])];
  }
}

// ------------------------------------------------------------------ three.js
const renderer = new THREE.WebGLRenderer({ canvas: glCanvas, alpha: true, antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(1);
renderer.setClearColor(0x000000, 0);
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.NeutralToneMapping;
const scene = new THREE.Scene();
const pmrem = new THREE.PMREMGenerator(renderer);
scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.03).texture;
const key = new THREE.DirectionalLight(0xffffff, 2.2); key.position.set(-0.6, 1, 1); scene.add(key);
const fill = new THREE.DirectionalLight(0xfff4e6, 0.8); fill.position.set(0.9, 0.2, 0.8); scene.add(fill);
const camera = new THREE.OrthographicCamera(0, 640, 0, -480, 1, 1e5);
camera.position.set(0, 0, 5e4);
const ringGroup = new THREE.Group(); ringGroup.matrixAutoUpdate = false; scene.add(ringGroup);
const occMaterial = new THREE.MeshBasicMaterial({ colorWrite: false, side: THREE.DoubleSide });
const occGeometry = new THREE.CylinderGeometry(1, 1, 1, 20, 1, false);
const occluders = [];
function occluder(i) {
  while (occluders.length <= i) {
    const m = new THREE.Mesh(occGeometry, occMaterial);
    m.matrixAutoUpdate = false; m.renderOrder = -1; m.frustumCulled = false; scene.add(m); occluders.push(m);
  }
  return occluders[i];
}

// image-space frame (ex, ey, ez columns, origin o) -> object matrix in the three.js world
function setFrame(obj, ex, ey, ez, o) {
  obj.matrix.set(ex[0], ey[0], ez[0], o[0], -ex[1], -ey[1], -ez[1], -o[1], -ex[2], -ey[2], -ez[2], -o[2], 0, 0, 0, 1);
  obj.matrixWorldNeedsUpdate = true;
}
function setCylinder(mesh, a, b, r) {        // capsule-ish cylinder from a to b (image space)
  const ab = sub(b, a), len = norm(ab);
  if (len < 1e-6 || r <= 0) { mesh.visible = false; return; }
  const d = mul(ab, 1 / len);
  let e1 = cross(d, Math.abs(d[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0]); e1 = unit(e1);
  const e2 = cross(e1, d);
  setFrame(mesh, mul(e1, r), mul(d, len), mul(e2, r), mul(add(a, b), 0.5));
  mesh.visible = true;
}

const linear = c => new THREE.Color().setRGB(c[0], c[1], c[2], THREE.LinearSRGBColorSpace);

// Stones get their own surroundings: mostly dark with small bright lights, as a jeweller lights
// them, so each facet catches either darkness or a light - that contrast is what reads as sparkle
// (the room light the metal reflects would make a stone a flat, milky white).
function gemEnvironment() {
  const c = document.createElement('canvas'); c.width = 512; c.height = 256;
  const g = c.getContext('2d');
  const sky = g.createLinearGradient(0, 0, 0, 256);
  sky.addColorStop(0, '#b4b4ba'); sky.addColorStop(0.4, '#6a6a70'); sky.addColorStop(0.62, '#26262a'); sky.addColorStop(1, '#0c0c0e');
  g.fillStyle = sky; g.fillRect(0, 0, 512, 256);
  let seed = 7;
  const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  for (let i = 0; i < 26; i++) {               // soft boxes and small lights, a few tinted
    const x = rnd() * 512, y = 20 + rnd() * 150, w = 6 + rnd() * 34, h = 4 + rnd() * 22;
    const tint = i % 9 === 0 ? '#bfe0ff' : i % 7 === 0 ? '#ffe2b8' : '#ffffff';
    g.fillStyle = tint; g.globalAlpha = 0.65 + 0.35 * rnd();
    g.fillRect(x, y, w, h);
  }
  g.globalAlpha = 1;
  const tex = new THREE.CanvasTexture(c);
  tex.mapping = THREE.EquirectangularReflectionMapping; tex.colorSpace = THREE.SRGBColorSpace;
  const env = pmrem.fromEquirectangular(tex).texture;
  tex.dispose();
  return env;
}
const gemEnv = gemEnvironment();

function materialFor(part) {
  if (part.kind === 'gem') {
    const diamond = /diamond/i.test(part.name) && Math.min(...part.color) > 0.9;
    return new THREE.MeshPhysicalMaterial({
      color: linear(part.color.map(c => c * (diamond ? 0.5 : 0.75))), metalness: 0, roughness: 0.0,
      ior: diamond ? 2.42 : 1.6, specularIntensity: 1, clearcoat: 1, clearcoatRoughness: 0.0,
      iridescence: diamond ? 0.45 : 0.15, iridescenceIOR: 2.0, envMap: gemEnv, envMapIntensity: diamond ? 3.2 : 2.0,
      flatShading: true, side: THREE.DoubleSide });
  }
  return new THREE.MeshStandardMaterial({ color: linear(part.color), metalness: part.kind === 'metal' ? 1 : part.metallic,
    roughness: Math.max(0.05, part.roughness), envMapIntensity: 1.25, side: THREE.DoubleSide });
}

let catalog = [], current = null;
const loaded = new Map();
async function loadModel(i) {
  const info = catalog[i];
  if (!loaded.has(info.id)) {
    const buf = await (await fetch(`models/${info.bin}`)).arrayBuffer();
    const group = new THREE.Group();
    for (const part of info.parts) {
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(buf, part.pos, part.vertices * 3), 3));
      geo.setAttribute('normal', new THREE.BufferAttribute(new Int8Array(buf, part.nrm, part.vertices * 3), 3, true));
      const Idx = part.index_bytes === 2 ? Uint16Array : Uint32Array;
      geo.setIndex(new THREE.BufferAttribute(new Idx(buf, part.idx, part.indices), 1));
      const mesh = new THREE.Mesh(geo, materialFor(part));
      mesh.userData.part = part; mesh.frustumCulled = false;
      group.add(mesh);
    }
    loaded.set(info.id, group);
  }
  if (current) ringGroup.remove(current.group);
  current = { info, group: loaded.get(info.id) };
  ringGroup.add(current.group);
  applyMetal();
}
function applyMetal() {
  if (!current) return;
  for (const mesh of current.group.children) {
    const part = mesh.userData.part;
    if (part.kind === 'metal') mesh.material.color.copy(linear(METALS[settings.metal] || part.color));
  }
}

// ------------------------------------------------------------------ tracking state
const track = { filter: new OneEuro(), pose: new PoseFilter(), lastSeen: -1, pRightImg: null, rightImg: true, pRight: null, label: '', alpha: 0, ring: null };
let W = 0, H = 0, lastTs = -1, landmarker = null, frames = 0, fps = 0, fpsT = performance.now(), exposure = 1;

function resize() {
  const w = video.videoWidth, h = video.videoHeight;
  if (!w || !h || (w === W && h === H)) return;
  W = w; H = h;
  renderer.setSize(W, H, false);
  dbg.width = W; dbg.height = H;
  camera.left = 0; camera.right = W; camera.top = 0; camera.bottom = -H; camera.updateProjectionMatrix();
}

function updateRing(lms, wls, handed, t) {
  const raw = handPoints(lms, wls, W, H);
  if (t - track.lastSeen > 0.25) { track.filter = new OneEuro(); track.pose = new PoseFilter(); }
  track.lastSeen = t;
  const sm = track.filter.filter(raw, t);
  // handedness as MediaPipe sees the (unmirrored) frame: decides which side is the palm
  const pr = handed ? (handed.categoryName === 'Right' ? handed.score : 1 - handed.score) : 0.5;
  track.pRightImg = track.pRightImg === null ? pr : 0.75 * track.pRightImg + 0.25 * pr;
  if (Math.abs(track.pRightImg - 0.5) > 0.1) track.rightImg = track.pRightImg >= 0.5;
  track.label = track.rightImg ? 'Right' : 'Left';

  const [base, nxt] = FINGERS[settings.finger], pos = settings.position / 100;
  const k = [5, 9, 13, 17]; let spacing = 0;
  for (let i = 0; i < 3; i++) spacing += norm(sub(sm[k[i + 1]], sm[k[i]])) / 3;
  const width0 = 2 * boneRadius(base, nxt) * spacing;
  const bx = raw[nxt][0] - raw[base][0], by = raw[nxt][1] - raw[base][1];
  if (Math.hypot(bx, by) < 1e-3) return null;
  const [cx, cy, phi, width] = track.pose.filter(raw[base][0] + pos * bx, raw[base][1] + pos * by, Math.atan2(by, bx), width0, t);
  const sb = sub(sm[nxt], sm[base]);
  const d = unit([Math.cos(phi), Math.sin(phi), sb[2] / Math.max(Math.hypot(sb[0], sb[1]), 1e-6)]);
  const centre = [cx, cy, sm[base][2] + pos * sb[2]];
  const shift = sub(centre, add(sm[base], mul(sb, pos)));
  const hand = sm.map(q => add(q, shift));            // the hand moved onto the ring
  const normal = cross(sub(hand[5], hand[0]), sub(hand[17], hand[0]));
  const dorsal = track.rightImg ? mul(normal, -1) : normal;
  let up = sub(dorsal, mul(d, dot(dorsal, d)));
  up = norm(up) > 1e-6 ? unit(up) : unit(cross(d, [0, 0, 1]));
  const palm = (normal[2] < 0) === track.rightImg;
  return { centre, d, up, width, hand, palm, base, nxt, unitLen: width / (2 * boneRadius(base, nxt)) };
}

function placeRing(ring) {
  const info = current.info, inner = 0.5 * ring.width * (1 + CLEARANCE) * settings.size / 100;
  const xAxis = cross(ring.up, ring.d);
  setFrame(ringGroup, mul(xAxis, inner), mul(ring.up, inner), mul(ring.d, inner), ring.centre);
  // the finger itself hides the back half of the band
  const reach = 1.6 * info.extent * inner;
  setCylinder(occluder(0), sub(ring.centre, mul(ring.d, reach)), add(ring.centre, mul(ring.d, reach)),
    Math.min(0.5 * ring.width, 0.98 * inner));
  // other fingers and the palm, pushed back so a neighbour never cuts into a ring in front of it
  let n = 1;
  for (const [i, j, r] of BONES) {
    if (i === ring.base || j === ring.base) continue;
    const rad = r * ring.unitLen, push = [0, 0, OCCLUSION_MARGIN * ring.unitLen];
    const a = add(ring.hand[i], push), b = add(ring.hand[j], push), dir = unit(sub(b, a));
    setCylinder(occluder(n++), sub(a, mul(dir, rad * 0.8)), add(b, mul(dir, rad * 0.8)), rad);
  }
  for (let i = n; i < occluders.length; i++) occluders[i].visible = false;
}

function drawDebug(res, ring) {
  const g = dbg.getContext('2d');
  g.clearRect(0, 0, W, H);
  if (!settings.debug || !res.landmarks.length) return;
  g.fillStyle = '#4ade80';
  for (const l of res.landmarks[0]) { g.beginPath(); g.arc(l.x * W, l.y * H, 4, 0, 7); g.fill(); }
  if (ring) {
    g.strokeStyle = '#facc15'; g.lineWidth = 2; g.beginPath();
    g.moveTo(ring.centre[0] - ring.d[0] * 60, ring.centre[1] - ring.d[1] * 60);
    g.lineTo(ring.centre[0] + ring.d[0] * 60, ring.centre[1] + ring.d[1] * 60); g.stroke();
  }
}

const lumCanvas = document.createElement('canvas'); lumCanvas.width = lumCanvas.height = 16;
const lumCtx = lumCanvas.getContext('2d', { willReadFrequently: true });
function updateExposure() {      // the ring follows the room's brightness
  lumCtx.drawImage(video, 0, 0, 16, 16);
  const px = lumCtx.getImageData(0, 0, 16, 16).data;
  let lum = 0;
  for (let i = 0; i < px.length; i += 4) {
    const r = (px[i] / 255) ** 2.2, g = (px[i + 1] / 255) ** 2.2, b = (px[i + 2] / 255) ** 2.2;
    lum += (0.2126 * r + 0.7152 * g + 0.0722 * b) / 256;
  }
  exposure = Math.min(1.35, Math.max(0.6, Math.sqrt(lum / 0.2)));
  renderer.toneMappingExposure = exposure;
}

function setStatus(text, warn = false) {
  if (statusEl.textContent !== text) statusEl.textContent = text;
  statusEl.classList.toggle('warn', warn);
}

function onFrame() {
  if (video.readyState >= 2 && landmarker && current) {
    resize();
    const now = performance.now(), ts = Math.max(Math.round(now), lastTs + 1);
    lastTs = ts;
    const t = now / 1000;
    let ring = null, res = { landmarks: [] };
    try { res = landmarker.detectForVideo(video, ts); } catch (e) { console.warn(e); }
    if (res.landmarks.length) ring = updateRing(res.landmarks[0], res.worldLandmarks && res.worldLandmarks[0],
      res.handedness && res.handedness[0] && res.handedness[0][0], t);
    if (ring) { track.ring = ring; placeRing(ring); }
    track.alpha += ((ring ? 1 : 0) - track.alpha) * 0.35;
    glCanvas.style.opacity = track.alpha.toFixed(3);
    ringGroup.visible = !!track.ring;
    if (frames % 30 === 0) updateExposure();
    renderer.render(scene, camera);
    drawDebug(res, ring);
    frames++;
    if (now - fpsT > 1000) { fps = frames * 1000 / (now - fpsT); frames = 0; fpsT = now; }
    if (ring) setStatus(`${track.label} hand · ${settings.finger} finger${ring.palm ? ' (palm side)' : ''} · ${fps.toFixed(0)} fps`);
    else setStatus('Show the back of your hand, fingers spread', true);
  }
  schedule();
}
function schedule() {
  if ('requestVideoFrameCallback' in HTMLVideoElement.prototype) video.requestVideoFrameCallback(onFrame);
  else requestAnimationFrame(onFrame);
}

// ------------------------------------------------------------------ camera
let stream = null, facing = 'environment';
async function startCamera() {
  if (stream) stream.getTracks().forEach(t => t.stop());
  stream = await navigator.mediaDevices.getUserMedia({ audio: false,
    video: { facingMode: { ideal: facing }, width: { ideal: 1280 }, height: { ideal: 720 } } });
  video.srcObject = stream;
  video.setAttribute('playsinline', ''); video.muted = true;
  await video.play();
  const s = stream.getVideoTracks()[0].getSettings();
  // mirror like a mirror for a camera facing the user (front camera, laptop webcam)
  const mirror = settings.mirror === null ? s.facingMode !== 'environment' : settings.mirror;
  stage.classList.toggle('mirror', mirror);
  $('mirror').checked = mirror;
  track.filter = new OneEuro(); track.pose = new PoseFilter(); track.ring = null;
}

async function loadLandmarker() {
  // MediaPipe's WebAssembly glue logs some messages through a global dbg() it doesn't define:
  // without this, the first such message throws and the hand tracker never starts.
  if (typeof globalThis.dbg !== 'function') globalThis.dbg = (...args) => console.debug('[mediapipe]', ...args);
  const { FilesetResolver, HandLandmarker } = await import(`${MP_BASE}/vision_bundle.mjs`);
  const fileset = await FilesetResolver.forVisionTasks(`${MP_BASE}/wasm`);
  const opts = (model, delegate) => ({ baseOptions: { modelAssetPath: model, delegate }, runningMode: 'VIDEO', numHands: 1,
    minHandDetectionConfidence: 0.5, minHandPresenceConfidence: 0.5, minTrackingConfidence: 0.5 });
  for (const [model, delegate] of [[HAND_MODEL, 'GPU'], [HAND_MODEL, 'CPU'], [HAND_MODEL_REMOTE, 'GPU'], [HAND_MODEL_REMOTE, 'CPU']]) {
    try { return await HandLandmarker.createFromOptions(fileset, opts(model, delegate)); }
    catch (e) { console.warn('hand landmarker', model, delegate, e); }
  }
  throw new Error('The hand tracker could not start on this browser.');
}

// ------------------------------------------------------------------ UI
function chip(label, checked, onClick, swatch) {
  const b = document.createElement('button');
  b.type = 'button'; b.className = 'chip'; b.setAttribute('role', 'radio'); b.setAttribute('aria-checked', checked);
  if (swatch) { const s = document.createElement('span'); s.className = 'dot'; s.style.background = swatch; b.append(s); }
  b.append(label);
  b.addEventListener('click', () => { [...b.parentNode.children].forEach(c => c.setAttribute('aria-checked', c === b)); onClick(); });
  return b;
}
function buildUI() {
  const rings = $('rings');
  catalog.forEach((m, i) => {
    const b = document.createElement('button');
    b.type = 'button'; b.className = 'ring'; b.setAttribute('aria-pressed', i === settings.model);
    const tile = document.createElement('div'); tile.className = 'tile';
    if (m.thumb) { const img = document.createElement('img'); img.src = `models/${m.thumb}`; img.alt = ''; tile.append(img); }
    else { tile.classList.add('none'); tile.textContent = m.name.slice(0, 1); }
    const name = document.createElement('span'); name.textContent = m.name;
    b.append(tile, name);
    b.addEventListener('click', async () => {
      [...rings.children].forEach(c => c.setAttribute('aria-pressed', c === b));
      settings.model = i; save(); showCredit(); await loadModel(i);
    });
    rings.append(b);
  });
  ['As designed', ...Object.keys(METALS)].forEach(name =>
    $('metals').append(chip(name, name === settings.metal, () => { settings.metal = name; save(); applyMetal(); }, METAL_SWATCH[name])));
  Object.keys(FINGERS).forEach(name =>
    $('fingers').append(chip(name, name === settings.finger, () => { settings.finger = name; save(); track.pose = new PoseFilter(); })));
  const size = $('size'), pos = $('pos');
  size.value = settings.size; pos.value = settings.position;
  const showVals = () => { $('sizeOut').textContent = `${settings.size}%`; $('posOut').textContent = (settings.position / 100).toFixed(2); };
  size.addEventListener('input', () => { settings.size = +size.value; save(); showVals(); });
  pos.addEventListener('input', () => { settings.position = +pos.value; save(); showVals(); });
  showVals();
  $('mirror').addEventListener('change', e => { settings.mirror = e.target.checked; save(); stage.classList.toggle('mirror', e.target.checked); });
  $('debug').checked = settings.debug; dbg.hidden = !settings.debug;
  $('debug').addEventListener('change', e => { settings.debug = e.target.checked; save(); dbg.hidden = !settings.debug; });
  $('flip').addEventListener('click', async () => {
    facing = facing === 'environment' ? 'user' : 'environment'; settings.mirror = null; save();
    try { await startCamera(); } catch (e) { setStatus('Could not switch camera', true); }
  });
  // phones: only the rings and the buttons until "Adjust", so the hand stays in view
  const panel = $('panel'), adjust = $('adjust');
  const setCompact = c => {
    panel.classList.toggle('compact', c); adjust.setAttribute('aria-expanded', String(!c));
    adjust.textContent = c ? 'Adjust' : 'Done';
  };
  setCompact(window.innerWidth < 900);
  adjust.addEventListener('click', () => setCompact(!panel.classList.contains('compact')));
  $('shoot').addEventListener('click', takePhoto);
  $('shotClose').addEventListener('click', () => { $('shot').hidden = true; });
  $('shotSave').addEventListener('click', savePhoto);
  showCredit();
}
function showCredit() {
  const m = catalog[settings.model];
  $('credit').textContent = m ? (m.credit ? `${m.name} · 3D model: ${m.credit}` : m.name) : '';
}

let photo = null;
function takePhoto() {
  if (!W) return;
  renderer.render(scene, camera);           // read the ring while its drawing buffer is fresh
  const c = document.createElement('canvas'); c.width = W; c.height = H;
  const g = c.getContext('2d');
  if (stage.classList.contains('mirror')) { g.translate(W, 0); g.scale(-1, 1); }
  g.drawImage(video, 0, 0, W, H);
  g.globalAlpha = track.alpha; g.drawImage(glCanvas, 0, 0, W, H);
  c.toBlob(blob => {
    if (!blob) return;
    photo = blob;
    const img = $('shotImg');
    if (img.src) URL.revokeObjectURL(img.src);
    img.src = URL.createObjectURL(blob);
    $('shot').hidden = false;
  }, 'image/jpeg', 0.92);
}
async function savePhoto() {
  if (!photo) return;
  const file = new File([photo], `ring-try-on-${Date.now()}.jpg`, { type: 'image/jpeg' });
  if (navigator.canShare && navigator.canShare({ files: [file] })) {
    try { await navigator.share({ files: [file], title: 'Ring try-on' }); return; } catch (e) { if (e.name === 'AbortError') return; }
  }
  const a = document.createElement('a');
  a.href = URL.createObjectURL(file); a.download = file.name; document.body.append(a); a.click(); a.remove();
}

function showError(msg) {
  const el = $('error'); el.textContent = msg; el.hidden = false;
  const start = $('start'); start.disabled = false; start.textContent = 'Try again';
}

// ------------------------------------------------------------------ start
async function boot() {
  const start = $('start');
  if (!window.isSecureContext || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    const https = `https://${location.hostname}${location.port ? ':' + location.port : ''}${location.pathname}`;
    showError(`This browser only allows the camera on a secure page. Open ${https} instead.`);
    start.textContent = 'Open the secure page'; start.onclick = () => { location.href = https; };
    return;
  }
  let mpPromise;
  try {
    catalog = (await (await fetch('models/catalog.json', { cache: 'no-cache' })).json()).models;
    if (!catalog.length) throw new Error('No ring models were found on the server.');
    settings.model = Math.min(settings.model, catalog.length - 1);
    buildUI();
    mpPromise = loadLandmarker();          // ~20 MB the first time: start it now
    await loadModel(settings.model);
  } catch (e) {
    showError(`Could not load the rings: ${e.message || e}`); return;
  }
  start.disabled = false; start.textContent = 'Start camera';
  start.onclick = async () => {
    start.disabled = true; $('error').hidden = true;
    try {
      start.textContent = 'Starting camera…';
      await startCamera();
      start.textContent = 'Loading hand tracker…';
      landmarker = await mpPromise;
      $('intro').hidden = true; $('panel').hidden = false;
      schedule();
    } catch (e) {
      const name = e && e.name;
      if (name === 'NotAllowedError') showError('The camera was blocked. Allow the camera for this site in the browser settings (Safari: aA menu > Website Settings > Camera > Allow), then try again.');
      else if (name === 'NotFoundError' || name === 'OverconstrainedError') showError('No camera was found on this device.');
      else if (name === 'NotReadableError') showError('The camera is in use by another app. Close it and try again.');
      else showError(`Could not start: ${(e && e.message) || e}. Check that this device has internet (the hand tracker loads from cdn.jsdelivr.net).`);
      mpPromise = mpPromise.catch(() => loadLandmarker());
    }
  };
}
boot();
