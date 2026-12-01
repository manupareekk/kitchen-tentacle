import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { SparkRenderer, SplatMesh } from '@sparkjsdev/spark';

const qs = new URLSearchParams(location.search);
const $ = (id) => document.getElementById(id);
const VIDEO = qs.has('video');
if (VIDEO) document.body.classList.add('video');

// ---------- three.js ----------
const view = $('view');
const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
renderer.setPixelRatio(VIDEO ? 1 : Math.min(devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
view.appendChild(renderer.domElement);
const scene = new THREE.Scene(); scene.background = new THREE.Color(0x141414);
const camera = new THREE.PerspectiveCamera(+(qs.get('fov') || (VIDEO ? 50 : 55)), 1, 0.02, 60); camera.up.set(0, 0, 1);
const controls = new OrbitControls(camera, renderer.domElement);
const cam0 = qs.get('cam') ? qs.get('cam').split(',').map(Number) : [1.15, -1.25, 1.85, 0.12, 0.2, 1.08];
camera.position.set(cam0[0], cam0[1], cam0[2]); controls.target.set(cam0[3], cam0[4], cam0[5]); controls.update();
scene.add(new THREE.HemisphereLight(0xffffff, 0x404040, 1.5));
const sun = new THREE.DirectionalLight(0xffffff, 1.6); sun.position.set(0.6, -0.8, 3.0); sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048); Object.assign(sun.shadow.camera, { left: -1, right: 1, top: 1, bottom: -1, near: 0.5, far: 5 });
sun.target.position.set(0.1, 0.2, 1); scene.add(sun, sun.target);
const spark = new SparkRenderer({ renderer }); scene.add(spark);
const resize = () => { const w = view.clientWidth, h = view.clientHeight; renderer.setSize(w, h); camera.aspect = w / h; camera.updateProjectionMatrix(); };
addEventListener('resize', resize); resize();

// ---------- scene from the sim ----------
let bodies = [], pot = [0, 0, 0], frame = null, built = false, frames = 0;
const tmpQ = new THREE.Quaternion();
const mq = (q) => new THREE.Quaternion(q[1], q[2], q[3], q[0]);
const mats = new Map();
function mat(rgba, name) {
  const key = rgba.join(',') + (name || '');
  if (!mats.has(key)) {
    const m = new THREE.MeshStandardMaterial({ color: new THREE.Color(rgba[0], rgba[1], rgba[2]), transparent: rgba[3] < 1, opacity: rgba[3],
      metalness: /pot|lid|steel|crock|salt_cap/.test(name) ? 0.6 : 0.05, roughness: /pot|lid/.test(name) ? 0.35 : 0.6 });
    mats.set(key, m);
  }
  return mats.get(key);
}
function geomMesh(g) {
  const [a, b, c] = g.size; let geo;
  switch (g.type) {
    case 2: geo = new THREE.SphereGeometry(a, 16, 12); break;
    case 3: geo = new THREE.CapsuleGeometry(a, 2 * b, 6, 14); geo.rotateX(Math.PI / 2); break;
    case 4: geo = new THREE.SphereGeometry(1, 16, 12); geo.scale(a, b, c); break;
    case 5: geo = new THREE.CylinderGeometry(a, a, 2 * b, 28); geo.rotateX(Math.PI / 2); break;
    case 6: geo = new THREE.BoxGeometry(2 * a, 2 * b, 2 * c); break;
    default: return null;
  }
  const m = new THREE.Mesh(geo, mat(g.rgba, g.name || ''));
  m.userData.name = g.name || ''; m.position.set(...g.pos); m.quaternion.copy(mq(g.quat)); m.castShadow = true; m.receiveShadow = true;
  return m;
}
function build(s) {
  pot = s.pot;
  if (s.hub) for (const t of ['pick up the flour jar with all three arms', 'open the flour jar', 'move the pot to the trivet']) { const b = document.createElement('button'); b.textContent = t; b.onclick = () => send({ cmd: t }); $('chips').prepend(b); }
  if (s.room) { const b = document.createElement('button'); b.textContent = 'make soup, all three arms'; b.onclick = () => send({ cmd: b.textContent }); $('chips').prepend(b); }
  bodies = s.bodies.map(() => { const o = new THREE.Group(); scene.add(o); return o; });
  if (!qs.has('onlysplat')) for (const g of s.geoms) { const m = geomMesh(g); if (m) bodies[g.body].add(m); }
  if (s.room) $('title').innerHTML = s.hub ? 'kitchen-tentacle<small>three octopus arms on one hub · light ceiling gantry · MuJoCo</small>'
    : 'kitchen-tentacle<small>three octopus arms on ceiling rails · MuJoCo full-room sim</small>';
  if (s.room) for (const b of bodies) b.traverse((o) => { if (/^(wall|room_|upper|fridge|window|back_)/.test(o.userData.name || '')) o.castShadow = false; });
  if (s.room && !qs.get('cam')) {
    camera.position.set(2.0, -2.1, 1.75); controls.target.set(-0.05, 0.3, 1.5); controls.update();
    sun.position.set(0.6, -0.8, 2.38); Object.assign(sun.shadow.camera, { left: -2.5, right: 2.5, top: 2.5, bottom: -2.5, near: 0.05, far: 3 });
    sun.shadow.camera.updateProjectionMatrix(); sun.intensity = 1.0;
  }
  if (!qs.has('nosplat') && s.splat) {
    const splat = new SplatMesh({ url: qs.get('splat') || s.splat }); scene.add(splat);
  }
  // contact shadow catcher on the countertop
  const sh = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), new THREE.ShadowMaterial({ opacity: 0.35 }));
  sh.position.set(0.1, 0.15, 0.911); sh.receiveShadow = true; if (!qs.has('onlysplat') && !s.room) scene.add(sh);
  built = true; $('status').remove();
}

// ---------- steam + salt particles ----------
const N = 220, steamPos = new Float32Array(N * 3), steamLife = new Float32Array(N);
const steamGeo = new THREE.BufferGeometry(); steamGeo.setAttribute('position', new THREE.BufferAttribute(steamPos, 3));
const steam = new THREE.Points(steamGeo, new THREE.PointsMaterial({ color: 0xffffff, size: VIDEO ? 0.03 : 0.02, transparent: true, opacity: 0.35, depthWrite: false }));
scene.add(steam);
const SN = 160, saltPos = new Float32Array(SN * 3), saltVel = new Float32Array(SN * 3), saltLife = new Float32Array(SN);
const saltGeo = new THREE.BufferGeometry(); saltGeo.setAttribute('position', new THREE.BufferAttribute(saltPos, 3));
scene.add(new THREE.Points(saltGeo, new THREE.PointsMaterial({ color: 0xffffff, size: 0.006 })));
let saltSeen = new Set(), saltIdx = 0;
function particles(dt) {
  const st = frame?.state; const heat = st ? Math.max(0, (st.temp - 60) / 40) : 0;
  const lidOn = st?.lid; const top = pot[2] + 0.12;
  for (let i = 0; i < N; i++) {
    steamLife[i] -= dt;
    if (steamLife[i] <= 0) {
      if (Math.random() < heat * (lidOn ? 0.15 : 1)) {
        const r = Math.sqrt(Math.random()) * (lidOn ? 0.1 : 0.08), a = Math.random() * 6.28;
        steamPos.set([pot[0] + r * Math.cos(a), pot[1] + r * Math.sin(a), top + (lidOn ? 0.01 : 0)], i * 3); steamLife[i] = 1.5 + Math.random();
      } else { steamPos[i * 3 + 2] = -10; continue; }
    }
    steamPos[i * 3] += (Math.random() - 0.5) * 0.004; steamPos[i * 3 + 1] += (Math.random() - 0.5) * 0.004; steamPos[i * 3 + 2] += 0.12 * dt;
  }
  steamGeo.attributes.position.needsUpdate = true;
  if (frame) for (const t of frame.salt) if (!saltSeen.has(t)) {
    saltSeen.add(t);
    const s = bodies[frame.saltBody]; if (!s) continue;
    const cap = new THREE.Vector3(0, 0, 0.05).applyQuaternion(s.quaternion).add(s.position);
    for (let k = 0; k < 30; k++) { const i = saltIdx++ % SN; saltPos.set([cap.x, cap.y, cap.z], i * 3); saltVel.set([(Math.random() - .5) * .15, (Math.random() - .5) * .15, -0.2 - Math.random() * .3], i * 3); saltLife[i] = 1.2; }
  }
  for (let i = 0; i < SN; i++) {
    if (saltLife[i] <= 0) { saltPos[i * 3 + 2] = -10; continue; }
    saltLife[i] -= dt; saltVel[i * 3 + 2] -= 9.8 * dt * 0.5;
    for (let j = 0; j < 3; j++) saltPos[i * 3 + j] += saltVel[i * 3 + j] * dt;
    if (saltPos[i * 3 + 2] < pot[2] + 0.1) saltLife[i] = 0;
  }
  saltGeo.attributes.position.needsUpdate = true;
}

// ---------- UI ----------
const log = $('log');
const msgs = [];
function addMsg(m) {
  msgs.push({ ...m, at: frame ? frame.t : 0 });
  const d = document.createElement('div'); d.className = 'msg ' + m.who; d.textContent = m.text; log.appendChild(d);
  while (log.children.length > (VIDEO ? 4 : 40)) log.firstChild.remove();
  log.scrollTop = log.scrollHeight;
}
const NAMES = { stove_on: 'turning burner on', stove_off: 'turning burner off', lid_off: 'lid off', lid_on: 'lid on', stir: 'stirring', salt: 'salting', home: 'parking', team: 'three-arm soup', jar: 'carrying the jar', open_jar: 'opening the jar', pot: 'pot to trivet' };
function hud(st) {
  $('h-stove').textContent = st.stove ? 'on' : 'off'; $('h-stove').style.color = st.stove ? '#ff8a5c' : '';
  $('h-temp').textContent = `${Math.round(st.temp)}°C${st.boiling ? ' boiling' : ''}`;
  $('therm').firstChild.style.width = `${Math.min(100, (st.temp - 20) / 0.84)}%`;
  $('h-lid').textContent = st.lid ? 'on' : 'off';
  $('h-task').textContent = st.task ? (NAMES[st.task] || st.task) + (st.queue.length ? ` (+${st.queue.length})` : '') : 'idle';
  if (document.activeElement !== $('auto')) $('auto').checked = st.autonomy;
}
const ws = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws`);
const send = (o) => ws.readyState === 1 && ws.send(JSON.stringify(o));
ws.onmessage = (ev) => {
  const m = JSON.parse(ev.data);
  if (m.type === 'scene') { if (!built) build(m); window.__saltBody = m.bodies.indexOf('salt'); return; }
  m.saltBody = window.__saltBody; frame = m; frames++;
  for (const l of m.log || []) addMsg(l);
  hud(m.state);
};
ws.onclose = () => { const s = document.createElement('div'); s.id = 'status'; s.textContent = 'sim disconnected — restart server/serve.py and reload'; document.body.appendChild(s); };
$('f').onsubmit = (e) => { e.preventDefault(); const v = $('q').value.trim(); if (v) send({ cmd: v }); $('q').value = ''; };
for (const c of ['turn on the stove', 'take the lid off', 'stir the pot', 'add salt', 'put the lid on', 'make soup', 'turn it off and park']) {
  const b = document.createElement('button'); b.textContent = c; b.onclick = () => send({ cmd: c }); $('chips').appendChild(b);
}
$('auto').onchange = (e) => send({ autonomy: e.target.checked });
$('reset').onclick = () => { send({ reset: true }); log.innerHTML = ''; };
$('hot').onclick = () => send({ hot: 93 });
window.kt = { send, msgs,
  snap: (q = 0.9) => { renderer.render(scene, camera); return renderer.domElement.toDataURL('image/jpeg', q); }, get frames() { return frames; }, get frame() { return frame; }, camera, controls, renderer, render: () => renderer.render(scene, camera) };

// ---------- video camera: slow orbit keyed to sim time ----------
const orb = (qs.get('orbit') || '0.12,0.25,1.3,1.6,0.32,-1.2,-0.7,150').split(',').map(Number);
function orbit(t) {
  const [cx, cy, cz, r, h, a0, a1, T] = orb, s = Math.min(1, t / T), a = a0 + (a1 - a0) * (0.5 - 0.5 * Math.cos(Math.PI * s));
  camera.position.set(cx + r * Math.cos(a), cy + r * Math.sin(a), cz + h); camera.lookAt(cx, cy, cz);
}

// ---------- loop ----------
let last = performance.now();
function loop(now) {
  const dt = Math.min(0.05, (now - last) / 1000); last = now;
  if (frame && built) {
    for (let i = 0; i < bodies.length; i++) {
      bodies[i].position.set(frame.xpos[3 * i], frame.xpos[3 * i + 1], frame.xpos[3 * i + 2]);
      tmpQ.set(frame.xquat[4 * i + 1], frame.xquat[4 * i + 2], frame.xquat[4 * i + 3], frame.xquat[4 * i]); bodies[i].quaternion.copy(tmpQ);
    }
  }
  const st = frame ? frame.t : 0;
  particles(VIDEO ? Math.max(0, Math.min(0.2, st - (window.__lt ?? st))) : dt); window.__lt = st;
  if (VIDEO) orbit(st); else controls.update();
  renderer.render(scene, camera);
  requestAnimationFrame(loop);
}
requestAnimationFrame(loop);
