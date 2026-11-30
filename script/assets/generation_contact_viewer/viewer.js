import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const byId = (id) => document.getElementById(id);
const params = new URLSearchParams(window.location.search);
const sceneUrl = params.get('scene');
const HANDS = ['left', 'right'];
const BASE_COLORS = [[0.08, 0.76, 0.70], [0.98, 0.34, 0.18]];
const state = { frame: 0, playing: false, lastStep: 0 };

if (!sceneUrl) fail('Missing ?scene=data/seq_N.json');

const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.setClearColor(0x071016, 1);
byId('viewport').appendChild(renderer.domElement);

const world = new THREE.Scene();
world.fog = new THREE.FogExp2(0x071016, 0.035);
const camera = new THREE.PerspectiveCamera(52, window.innerWidth / window.innerHeight, 0.001, 100);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.screenSpacePanning = true;
controls.rotateSpeed = -0.72;
controls.zoomSpeed = 1.05;
controls.panSpeed = 0.82;
world.add(new THREE.HemisphereLight(0xeafaff, 0x24333b, 2.0));
const keyLight = new THREE.DirectionalLight(0xffffff, 2.2);
keyLight.position.set(-1, -1, -1);
world.add(keyLight);

let manifest;
let data;
let pointCloud;
let pointMaterial;
const predMeshes = [];
const gtMeshes = [];
const trajectories = [];
const contactMarkers = [];
const viewPresets = {};

load().catch((error) => fail(error.stack || String(error)));

async function load() {
  manifest = await fetchJson(sceneUrl);
  const binaryUrl = new URL(manifest.binary, new URL(sceneUrl, window.location.href));
  const response = await fetch(binaryUrl);
  if (!response.ok) throw new Error(`Failed to fetch ${binaryUrl}: HTTP ${response.status}`);
  const buffer = await response.arrayBuffer();
  data = decodeArrays(buffer, manifest.arrays);
  installText();
  buildScene();
  installUi();
  updateFrame(true);
  byId('loading').hidden = true;
  requestAnimationFrame(animate);
}

async function fetchJson(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Failed to fetch ${url}: HTTP ${response.status}`);
  return response.json();
}

function decodeArrays(buffer, specs) {
  const constructors = {
    float32: Float32Array,
    uint8: Uint8Array,
    uint32: Uint32Array,
  };
  const result = {};
  for (const [name, spec] of Object.entries(specs)) {
    const count = spec.shape.reduce((a, b) => a * b, 1);
    const Constructor = constructors[spec.dtype];
    if (!Constructor) throw new Error(`Unsupported dtype ${spec.dtype} for ${name}`);
    result[name] = new Constructor(buffer, spec.offset, count);
  }
  return result;
}

function installText() {
  byId('scene-name').textContent = manifest.name;
  byId('primary-text').textContent = manifest.text.primary;
  byId('prediction-text').textContent = manifest.text.prediction || '(not saved)';
  byId('sample-caption').textContent = manifest.text.sample_caption || '(not saved)';
  document.title = `${manifest.name} · Generation C0 Contact`;
}

function buildScene() {
  const pointGeometry = new THREE.BufferGeometry();
  pointGeometry.setAttribute('position', new THREE.BufferAttribute(data.point_positions, 3));
  pointGeometry.setAttribute('color', new THREE.Uint8BufferAttribute(data.point_colors, 3, true));
  pointMaterial = new THREE.PointsMaterial({
    size: 0.002,
    sizeAttenuation: true,
    vertexColors: true,
    transparent: true,
    opacity: 0.55,
    depthWrite: false,
  });
  pointCloud = new THREE.Points(pointGeometry, pointMaterial);
  pointCloud.name = 'filtered first-frame xyzmap';
  world.add(pointCloud);

  for (let hand = 0; hand < 2; hand++) {
    const faces = hand === 0 ? data.left_faces : data.right_faces;
    const predGeometry = dynamicMeshGeometry(faces);
    const predMaterial = new THREE.MeshStandardMaterial({
      side: THREE.DoubleSide,
      vertexColors: true,
      roughness: 0.62,
      metalness: 0.02,
      transparent: true,
      opacity: 0.9,
    });
    const predMesh = new THREE.Mesh(predGeometry, predMaterial);
    predMesh.name = `prediction ${HANDS[hand]}`;
    predMeshes.push(predMesh);
    world.add(predMesh);

    if (data.gt_vertices) {
      const gtGeometry = dynamicMeshGeometry(faces, false);
      const gtMaterial = new THREE.MeshBasicMaterial({
        color: 0x74f09b,
        side: THREE.DoubleSide,
        wireframe: true,
        transparent: true,
        opacity: 0.30,
        depthWrite: false,
      });
      const gtMesh = new THREE.Mesh(gtGeometry, gtMaterial);
      gtMesh.name = `GT ${HANDS[hand]}`;
      gtMeshes.push(gtMesh);
      world.add(gtMesh);
    }

    const trajectory = buildTrajectory(hand);
    trajectories.push(trajectory);
    world.add(trajectory.full, trajectory.trail);

    const markerGeometry = new THREE.BufferGeometry();
    markerGeometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(778 * 3), 3));
    markerGeometry.setDrawRange(0, 0);
    const marker = new THREE.Points(
      markerGeometry,
      new THREE.PointsMaterial({ color: 0xff2e1b, size: 0.006, sizeAttenuation: true, depthWrite: false })
    );
    marker.name = `contact vertices ${HANDS[hand]}`;
    contactMarkers.push(marker);
    world.add(marker);
  }

  const span = manifest.bounds.span;
  const axes = new THREE.AxesHelper(span * 0.22);
  axes.name = 'raw C0 axes';
  world.add(axes);
  camera.fov = manifest.camera?.vertical_fov_deg || 52;
  camera.near = Math.max(span / 2000, 0.0001);
  camera.far = Math.max(span * 100, 10);
  camera.updateProjectionMatrix();
  const center = new THREE.Vector3(...manifest.bounds.center);
  const setLookAt = (position, target, up = [0, -1, 0]) => {
    camera.up.set(...up);
    camera.position.set(...position);
    controls.target.set(...target);
    camera.lookAt(...target);
    controls.minDistance = Math.max(span * 0.015, 0.002);
    controls.maxDistance = span * 20;
    controls.update();
  };
  viewPresets.camera = () => {
    camera.fov = manifest.camera?.vertical_fov_deg || 52;
    camera.updateProjectionMatrix();
    setLookAt([0, 0, 0], [0, 0, 1], [0, -1, 0]);
  };
  viewPresets.orbit = () => {
    controls.target.copy(center);
    setLookAt([
      center.x + span * 1.05,
      center.y - span * 0.72,
      center.z - span * 1.35,
    ], center.toArray(), [0, -1, 0]);
  };
  viewPresets.left = () => setLookAt(
    [center.x - span * 1.8, center.y, center.z], center.toArray(), [0, -1, 0]
  );
  viewPresets.right = () => setLookAt(
    [center.x + span * 1.8, center.y, center.z], center.toArray(), [0, -1, 0]
  );
  viewPresets.top = () => setLookAt(
    [center.x, center.y - span * 1.8, center.z], center.toArray(), [0, 0, 1]
  );
  viewPresets.bottom = () => setLookAt(
    [center.x, center.y + span * 1.8, center.z], center.toArray(), [0, 0, -1]
  );
  viewPresets.back = () => setLookAt(
    [center.x, center.y, center.z + span * 1.8], center.toArray(), [0, -1, 0]
  );
  const diagonal = (xSign, zSign) => setLookAt([
    center.x + xSign * span * 1.05,
    center.y - span * 0.58,
    center.z + zSign * span * 1.28,
  ], center.toArray(), [0, -1, 0]);
  viewPresets.frontLeft = () => diagonal(-1, -1);
  viewPresets.frontRight = () => diagonal(1, -1);
  viewPresets.rearLeft = () => diagonal(-1, 1);
  viewPresets.rearRight = () => diagonal(1, 1);
  viewPresets.camera();
}

function dynamicMeshGeometry(faces, withColors = true) {
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(778 * 3), 3));
  if (withColors) geometry.setAttribute('color', new THREE.BufferAttribute(new Float32Array(778 * 3), 3));
  geometry.setIndex(new THREE.BufferAttribute(faces, 1));
  return geometry;
}

function buildTrajectory(hand) {
  const positions = new Float32Array(manifest.length * 3);
  for (let frame = 0; frame < manifest.length; frame++) {
    const source = ((frame * 2 + hand) * 21) * 3;
    positions.set(data.pred_joints.subarray(source, source + 3), frame * 3);
  }
  const fullGeometry = new THREE.BufferGeometry();
  fullGeometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  const base = BASE_COLORS[hand];
  const color = new THREE.Color(base[0], base[1], base[2]);
  const full = new THREE.Line(
    fullGeometry,
    new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.22, depthWrite: false })
  );
  const trailGeometry = fullGeometry.clone();
  trailGeometry.setDrawRange(0, 1);
  const trail = new THREE.Line(
    trailGeometry,
    new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.95 })
  );
  return { full, trail };
}

function installUi() {
  const frame = byId('frame');
  frame.max = String(manifest.length - 1);
  frame.addEventListener('input', () => setFrame(Number(frame.value)));
  byId('prev-frame').addEventListener('click', () => setFrame(state.frame - 1));
  byId('next-frame').addEventListener('click', () => setFrame(state.frame + 1));
  byId('play').addEventListener('click', togglePlay);
  byId('camera-view').addEventListener('click', viewPresets.camera);
  byId('orbit-view').addEventListener('click', viewPresets.orbit);
  byId('left-view').addEventListener('click', viewPresets.left);
  byId('right-view').addEventListener('click', viewPresets.right);
  byId('top-view').addEventListener('click', viewPresets.top);
  byId('bottom-view').addEventListener('click', viewPresets.bottom);
  byId('back-view').addEventListener('click', viewPresets.back);
  byId('front-left-view').addEventListener('click', viewPresets.frontLeft);
  byId('front-right-view').addEventListener('click', viewPresets.frontRight);
  byId('rear-left-view').addEventListener('click', viewPresets.rearLeft);
  byId('rear-right-view').addEventListener('click', viewPresets.rearRight);
  byId('object-drag').addEventListener('change', () => {
    controls.rotateSpeed = byId('object-drag').checked ? -0.72 : 0.72;
  });
  for (const id of ['show-left', 'show-right', 'show-gt', 'show-trajectory', 'show-heatmap', 'show-contact-points']) {
    byId(id).addEventListener('change', () => updateFrame(false));
  }
  byId('threshold').addEventListener('input', () => {
    byId('threshold-label').textContent = `${byId('threshold').value} mm`;
    updateFrame(false);
  });
  byId('point-size').addEventListener('input', () => {
    pointMaterial.size = Number(byId('point-size').value) / 1000;
    byId('point-size-label').textContent = Number(byId('point-size').value).toFixed(1);
  });
  byId('point-opacity').addEventListener('input', () => {
    pointMaterial.opacity = Number(byId('point-opacity').value);
    byId('point-opacity-label').textContent = `${Math.round(pointMaterial.opacity * 100)}%`;
  });
  window.addEventListener('keydown', (event) => {
    if (event.key === 'ArrowLeft') setFrame(state.frame - 1);
    if (event.key === 'ArrowRight') setFrame(state.frame + 1);
    if (event.code === 'Space') { event.preventDefault(); togglePlay(); }
  });
  window.addEventListener('resize', onResize);
}

function setFrame(frame) {
  state.frame = (frame + manifest.length) % manifest.length;
  byId('frame').value = String(state.frame);
  updateFrame(true);
}

function updateFrame(moveGeometry) {
  const thresholdM = Number(byId('threshold').value) / 1000;
  const heatmap = byId('show-heatmap').checked;
  const stats = [];
  for (let hand = 0; hand < 2; hand++) {
    const handVisible = byId(hand === 0 ? 'show-left' : 'show-right').checked;
    const valid = Boolean(data.valid[state.frame * 2 + hand]);
    predMeshes[hand].visible = handVisible && valid;
    if (gtMeshes[hand]) gtMeshes[hand].visible = handVisible && valid && byId('show-gt').checked;
    trajectories[hand].full.visible = handVisible && byId('show-trajectory').checked;
    trajectories[hand].trail.visible = handVisible && byId('show-trajectory').checked;
    trajectories[hand].trail.geometry.setDrawRange(0, state.frame + 1);
    contactMarkers[hand].visible = handVisible && valid && byId('show-contact-points').checked;
    if (!valid) {
      contactMarkers[hand].geometry.setDrawRange(0, 0);
      stats.push(`${HANDS[hand]}: invalid`);
      continue;
    }
    if (moveGeometry) {
      updateMeshPositions(predMeshes[hand], data.pred_vertices, state.frame, hand);
      if (gtMeshes[hand]) updateMeshPositions(gtMeshes[hand], data.gt_vertices, state.frame, hand);
    }
    const distances = contactSlice(state.frame, hand);
    updateColors(predMeshes[hand], distances, hand, thresholdM, heatmap);
    const count = updateContactMarkers(contactMarkers[hand], predMeshes[hand], distances, thresholdM);
    const finite = Array.from(distances).filter(Number.isFinite).sort((a, b) => a - b);
    const min = finite.length ? finite[0] * 1000 : NaN;
    const p05 = finite.length ? finite[Math.floor((finite.length - 1) * 0.05)] * 1000 : NaN;
    stats.push(`${HANDS[hand]}: min ${fmt(min)} mm · p05 ${fmt(p05)} mm · contact ${count}/${finite.length}`);
  }
  byId('frame-label').textContent = `${state.frame} / ${manifest.length - 1}`;
  byId('contact-stats').innerHTML = stats.join('<br>');
}

function updateMeshPositions(mesh, source, frame, hand) {
  const offset = (frame * 2 + hand) * 778 * 3;
  mesh.geometry.attributes.position.array.set(source.subarray(offset, offset + 778 * 3));
  mesh.geometry.attributes.position.needsUpdate = true;
  if (!mesh.material.wireframe) mesh.geometry.computeVertexNormals();
  mesh.geometry.computeBoundingSphere();
}

function contactSlice(frame, hand) {
  const offset = (frame * 2 + hand) * 778;
  return data.contact_distance_m.subarray(offset, offset + 778);
}

function updateColors(mesh, distances, hand, threshold, heatmap) {
  const colors = mesh.geometry.attributes.color.array;
  const base = BASE_COLORS[hand];
  for (let vertex = 0; vertex < 778; vertex++) {
    const distance = distances[vertex];
    let color = base;
    if (heatmap && Number.isFinite(distance)) color = heatColor(distance, threshold, base);
    colors[vertex * 3] = color[0];
    colors[vertex * 3 + 1] = color[1];
    colors[vertex * 3 + 2] = color[2];
  }
  mesh.geometry.attributes.color.needsUpdate = true;
}

function heatColor(distance, threshold, base) {
  const red = [1.0, 0.08, 0.025];
  const yellow = [1.0, 0.78, 0.08];
  if (distance <= threshold) return mix(red, yellow, distance / Math.max(threshold, 1e-9));
  if (distance <= threshold * 3) return mix(yellow, base, (distance - threshold) / (threshold * 2));
  return base;
}

function mix(a, b, t) {
  const q = Math.max(0, Math.min(1, t));
  return [a[0] + (b[0] - a[0]) * q, a[1] + (b[1] - a[1]) * q, a[2] + (b[2] - a[2]) * q];
}

function updateContactMarkers(marker, mesh, distances, threshold) {
  const source = mesh.geometry.attributes.position.array;
  const target = marker.geometry.attributes.position.array;
  let count = 0;
  for (let vertex = 0; vertex < 778; vertex++) {
    if (!Number.isFinite(distances[vertex]) || distances[vertex] > threshold) continue;
    target[count * 3] = source[vertex * 3];
    target[count * 3 + 1] = source[vertex * 3 + 1];
    target[count * 3 + 2] = source[vertex * 3 + 2];
    count++;
  }
  marker.geometry.attributes.position.needsUpdate = true;
  marker.geometry.setDrawRange(0, count);
  return count;
}

function togglePlay() {
  state.playing = !state.playing;
  byId('play').textContent = state.playing ? 'Pause' : 'Play';
  state.lastStep = performance.now();
}

function animate(now) {
  if (state.playing && now - state.lastStep >= 1000 / (manifest.fps || 30)) {
    setFrame(state.frame + 1);
    state.lastStep = now;
  }
  controls.update();
  renderer.render(world, camera);
  requestAnimationFrame(animate);
}

function onResize() {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
}

function fmt(value) { return Number.isFinite(value) ? value.toFixed(1) : 'n/a'; }

function fail(message) {
  byId('loading').hidden = true;
  const target = byId('error');
  target.hidden = false;
  target.textContent = `Viewer failed:\n${message}`;
  throw new Error(message);
}
