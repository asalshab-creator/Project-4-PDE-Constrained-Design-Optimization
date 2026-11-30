// Side-by-side 3D comparison of the initial and optimized footbridge.
// Everything shown here is read from assets/results.json (written by
// export_site.py), nothing is hard-coded.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const RADIAL = 8;
const root = document.getElementById("bridge-viewer");
const data = await (await fetch(root.dataset.src)).json();
const LIM = data.fatigue_limit_MPa;
const NS = data.designs[0].pts[0].length;

// our axes: x along span, y across, z up  ->  three.js: y up
const cx = data.span / 2, cy = data.width / 2;
const toV = (p) => [p[0] - cx, p[2], cy - p[1]];
const toD = (u) => [u[0], u[2], -u[1]];

// ---------- colour scales (single hue, no rainbow) ------------------------
const STOPS = ["#eef4fb", "#c6dbef", "#6baed6", "#2171b5", "#08306b"].map((c) => new THREE.Color(c));
const OVER = new THREE.Color("#c0392b");
const HILITE = new THREE.Color("#f39c12");
function seq(t) {
  t = Math.min(Math.max(t, 0), 1) * (STOPS.length - 1);
  const i = Math.min(Math.floor(t), STOPS.length - 2);
  return STOPS[i].clone().lerp(STOPS[i + 1], t - i);
}
const R_MIN = 10, R_MAX = 120;

// ---------- UI skeleton ----------------------------------------------------
root.innerHTML = `
<div class="bv-controls">
  <label>Colour by
    <select data-k="colorBy">
      <option value="util">Fatigue utilization σ_vM / ${LIM.toFixed(1)} MPa</option>
      <option value="radius">Tube outer radius</option>
    </select></label>
  <label>Shape
    <select data-k="shape">
      <option value="static">Static deflection (design load)</option>
      <option value="buckle">Buckling mode 1 (animated)</option>
      <option value="vib">Lowest vibration mode (animated)</option>
      <option value="none">Undeformed</option>
    </select></label>
  <label>Exaggeration <input type="range" data-k="exag" min="0" max="200" value="50">
    <span class="bv-exag"></span></label>
  <label><input type="checkbox" data-k="deck" checked> Deck plate</label>
  <label><input type="checkbox" data-k="sl" checked> Supports &amp; loads</label>
  <label><input type="checkbox" data-k="thick"> Draw tubes 2× thicker</label>
  <button type="button" class="bv-play">Pause</button>
</div>
<div class="bv-legend"><span class="bv-lmin"></span><span class="bv-bar"></span><span class="bv-lmax"></span>
  <span class="bv-over"><i></i> over the limit, also marked with ◆</span></div>
<div class="bv-panels"></div>
<p class="bv-note">Drag to orbit, scroll to zoom, right-drag to pan (the two views move together).
Hover a tube to see its numbers. Tubes are drawn at their true radius unless the 2× box is ticked.</p>`;

const state = { colorBy: "util", shape: "static", exag: 50, deck: true, sl: true, thick: false, playing: true };
if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) state.playing = false;
const panelsEl = root.querySelector(".bv-panels");
const views = [];
let hoverMember = -1;
let syncing = false;

// ---------- one view per design --------------------------------------------
function buildView(design, idx) {
  const panel = document.createElement("div");
  panel.className = "bv-panel";
  panel.innerHTML = `<h4>${design.label}</h4><div class="bv-canvas"><div class="bv-tip"></div></div><table class="bv-metrics"></table>`;
  panelsEl.appendChild(panel);
  const wrap = panel.querySelector(".bv-canvas");
  const tip = panel.querySelector(".bv-tip");

  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  wrap.appendChild(renderer.domElement);
  const scene = new THREE.Scene();
  scene.background = new THREE.Color("#fafafa");
  const camera = new THREE.PerspectiveCamera(35, 1, 0.1, 300);
  camera.position.set(-10.5, 7.2, 13.5);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.set(0, 1.1, 0);
  controls.update();
  scene.add(new THREE.HemisphereLight(0xffffff, 0x8a8a8a, 1.6));
  const sun = new THREE.DirectionalLight(0xffffff, 1.4);
  sun.position.set(-8, 15, 10);
  scene.add(sun);

  // tubes: one BufferGeometry, NS rings of RADIAL vertices per element
  const ne = design.pts.length;
  const nv = ne * NS * RADIAL;
  const pos = new Float32Array(nv * 3), nor = new Float32Array(nv * 3), col = new Float32Array(nv * 3);
  const index = [];
  for (let e = 0; e < ne; e++) {
    const b0 = e * NS * RADIAL;
    for (let k = 0; k < NS - 1; k++)
      for (let j = 0; j < RADIAL; j++) {
        const a = b0 + k * RADIAL + j, b = b0 + k * RADIAL + ((j + 1) % RADIAL);
        index.push(a, b, a + RADIAL, b, b + RADIAL, a + RADIAL);
      }
  }
  const geo = new THREE.BufferGeometry();
  geo.setIndex(index);
  geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  geo.setAttribute("normal", new THREE.BufferAttribute(nor, 3));
  geo.setAttribute("color", new THREE.BufferAttribute(col, 3));
  const mesh = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.55, metalness: 0.1 }));
  scene.add(mesh);

  const base = design.pts.map((e) => e.map(toV));
  const disp = {
    static: design.u_static.map((e) => e.map(toD)),
    buckle: design.u_buckle.map((e) => e.map(toD)),
    vib: design.u_vib.map((e) => e.map(toD)),
  };
  const ndisp = {
    static: design.nu_static.map(toD), buckle: design.nu_buckle.map(toD), vib: design.nu_vib.map(toD),
  };
  const nodes = design.nodes.map(toV);
  const rad = design.elements.map((el) => design.members[el.m].r_mm / 1000);

  // markers for elements over the fatigue limit (shape cue, not just colour)
  const over = design.elements.map((el, e) => (el.util > 1 ? e : -1)).filter((e) => e >= 0);
  const markGeo = new THREE.OctahedronGeometry(0.11);
  const markMat = new THREE.MeshBasicMaterial({ color: 0x111111 });
  const markers = over.map((e) => { const m = new THREE.Mesh(markGeo, markMat); scene.add(m); return [e, m]; });

  // deck plate (deforms with the deck grid)
  const grid = design.deck_grid;
  const dpos = new Float32Array(grid.length * grid[0].length * 3);
  const didx = [];
  const W = grid[0].length;
  for (let i = 0; i < grid.length - 1; i++)
    for (let j = 0; j < W - 1; j++) {
      const a = i * W + j;
      didx.push(a, a + 1, a + W, a + 1, a + W + 1, a + W);
    }
  const dgeo = new THREE.BufferGeometry();
  dgeo.setIndex(didx);
  dgeo.setAttribute("position", new THREE.BufferAttribute(dpos, 3));
  const deck = new THREE.Mesh(dgeo, new THREE.MeshStandardMaterial({
    color: 0x9aa3ab, transparent: true, opacity: 0.35, side: THREE.DoubleSide, depthWrite: false }));
  scene.add(deck);

  // supports (pyramids; rollers get a small cylinder underneath) and loads
  const sl = new THREE.Group();
  const pyr = new THREE.ConeGeometry(0.16, 0.28, 4);
  const pinMat = new THREE.MeshStandardMaterial({ color: 0x2c3e50 });
  for (const s of data.supports) {
    const p = nodes[s.node];
    const m = new THREE.Mesh(pyr, pinMat);
    m.position.set(p[0], p[1] - 0.14 - 0.02, p[2]);
    sl.add(m);
    if (s.type === "roller") {
      const c = new THREE.Mesh(new THREE.CylinderGeometry(0.05, 0.05, 0.3, 12), pinMat);
      c.rotation.x = Math.PI / 2;
      c.position.set(p[0], p[1] - 0.36, p[2]);
      sl.add(c);
    }
  }
  for (let i = 1; i < grid.length - 1; i++)
    for (let j = 0; j < W; j++) {
      const p = nodes[grid[i][j]];
      sl.add(new THREE.ArrowHelper(new THREE.Vector3(0, -1, 0), new THREE.Vector3(p[0], p[1] + 0.75, p[2]),
        0.7, 0xe67e22, 0.18, 0.1));
    }
  scene.add(sl);

  // metrics table
  const m = design.metrics;
  const rows = [
    ["Total mass", `${Math.round(m.mass_total).toLocaleString()} kg`, ""],
    ["Steel mass", `${Math.round(m.mass_steel).toLocaleString()} kg`, ""],
    ["Depth H / camber c", `${m.H.toFixed(2)} m / ${m.c.toFixed(2)} m`, ""],
    ...design.checks.map((c) => [c.label.replace(/ \(R\d\)/, ""),
      `${c.value.toFixed(c.unit === "" && c.limit === 200 ? 0 : 2)} ${c.unit}`,
      `${c.pass ? "✓ pass" : "✗ FAIL"} (${c.sense === "le" ? "≤" : "≥"} ${c.limit}${c.unit ? " " + c.unit : ""})`]),
  ];
  panel.querySelector(".bv-metrics").innerHTML = rows.map((r) =>
    `<tr><td>${r[0]}</td><td>${r[1]}</td><td class="${r[2].includes("FAIL") ? "bad" : "ok"}">${r[2]}</td></tr>`).join("");

  const view = { design, renderer, scene, camera, controls, wrap, tip, mesh, geo, pos, nor, col,
    base, disp, ndisp, nodes, rad, markers, deck, dpos, grid, sl };

  controls.addEventListener("change", () => {
    if (syncing) return;
    syncing = true;
    for (const v of views) if (v !== view) {
      v.camera.position.copy(camera.position);
      v.camera.quaternion.copy(camera.quaternion);
      v.controls.target.copy(controls.target);
      v.controls.update();
    }
    syncing = false;
  });

  // hover
  const ray = new THREE.Raycaster();
  const mouse = new THREE.Vector2();
  const triPerEl = (NS - 1) * RADIAL * 2;
  renderer.domElement.addEventListener("pointermove", (ev) => {
    const r = renderer.domElement.getBoundingClientRect();
    mouse.set(((ev.clientX - r.left) / r.width) * 2 - 1, -((ev.clientY - r.top) / r.height) * 2 + 1);
    ray.setFromCamera(mouse, camera);
    const hit = ray.intersectObject(mesh)[0];
    if (!hit) { tip.style.display = "none"; setHover(-1); return; }
    const e = Math.floor(hit.faceIndex / triPerEl);
    const el = design.elements[e], mm = design.members[el.m];
    const u = el.util;
    tip.innerHTML = `<b>Member ${el.m + 1}</b> (${mm.group})<br>r = ${mm.r_mm.toFixed(1)} mm, L = ${mm.L.toFixed(2)} m<br>
      L/r<sub>g</sub> = ${mm.slender.toFixed(0)} ${mm.slender > 200.5 ? "✗" : "✓"}<br>
      σ<sub>vM</sub> here = ${(u * LIM).toFixed(1)} MPa<br>fatigue utilization ${u.toFixed(2)} ${u > 1 ? "✗ over limit" : "✓"}`;
    tip.style.display = "block";
    tip.style.left = `${Math.min(ev.clientX - r.left + 12, r.width - 190)}px`;
    tip.style.top = `${ev.clientY - r.top + 12}px`;
    setHover(el.m);
  });
  renderer.domElement.addEventListener("pointerleave", () => { tip.style.display = "none"; setHover(-1); });

  return view;
}

function setHover(m) {
  if (m === hoverMember) return;
  hoverMember = m;
  for (const v of views) paint(v);
}

// ---------- geometry and colour updates ------------------------------------
const tmp = { t: new THREE.Vector3(), n: new THREE.Vector3(), b: new THREE.Vector3(), r: new THREE.Vector3() };
function shapeScale() {
  if (state.shape === "none") return 0;
  if (state.shape === "static") return state.exag;
  return state.exag * 0.008 * (state.playing ? Math.sin(performance.now() / 1000 * Math.PI) : 1);
}

function place(v, s) {
  const d = state.shape === "none" ? null : v.disp[state.shape];
  const thick = state.thick ? 2 : 1;
  const P = [];
  for (let e = 0; e < v.base.length; e++) {
    for (let k = 0; k < NS; k++) {
      const b = v.base[e][k], u = d ? d[e][k] : [0, 0, 0];
      P[k] = [b[0] + s * u[0], b[1] + s * u[1], b[2] + s * u[2]];
    }
    const r = v.rad[e] * thick;
    for (let k = 0; k < NS; k++) {
      const a = P[Math.max(k - 1, 0)], c = P[Math.min(k + 1, NS - 1)];
      tmp.t.set(c[0] - a[0], c[1] - a[1], c[2] - a[2]).normalize();
      tmp.r.set(0, 1, 0);
      if (Math.abs(tmp.t.y) > 0.9) tmp.r.set(1, 0, 0);
      tmp.n.crossVectors(tmp.t, tmp.r).normalize();
      tmp.b.crossVectors(tmp.t, tmp.n);
      for (let j = 0; j < RADIAL; j++) {
        const th = (2 * Math.PI * j) / RADIAL, cs = Math.cos(th), sn = Math.sin(th);
        const nx = cs * tmp.n.x + sn * tmp.b.x, ny = cs * tmp.n.y + sn * tmp.b.y, nz = cs * tmp.n.z + sn * tmp.b.z;
        const i3 = ((e * NS + k) * RADIAL + j) * 3;
        v.pos[i3] = P[k][0] + r * nx; v.pos[i3 + 1] = P[k][1] + r * ny; v.pos[i3 + 2] = P[k][2] + r * nz;
        v.nor[i3] = nx; v.nor[i3 + 1] = ny; v.nor[i3 + 2] = nz;
      }
    }
  }
  v.geo.attributes.position.needsUpdate = true;
  v.geo.attributes.normal.needsUpdate = true;
  v.geo.computeBoundingSphere();
  for (const [e, mk] of v.markers) {
    const k = Math.floor(NS / 2), b = v.base[e][k], u = d ? d[e][k] : [0, 0, 0];
    mk.position.set(b[0] + s * u[0], b[1] + s * u[1] + v.rad[e] * thick + 0.12, b[2] + s * u[2]);
  }
  const nd = state.shape === "none" ? null : v.ndisp[state.shape];
  let q = 0;
  for (const row of v.grid) for (const n of row) {
    const p = v.nodes[n], u = nd ? nd[n] : [0, 0, 0];
    v.dpos[q++] = p[0] + s * u[0]; v.dpos[q++] = p[1] + s * u[1] - 0.004; v.dpos[q++] = p[2] + s * u[2];
  }
  v.deck.geometry.attributes.position.needsUpdate = true;
  v.deck.geometry.computeVertexNormals();
}

function paint(v) {
  const els = v.design.elements;
  for (let e = 0; e < els.length; e++) {
    let c;
    if (els[e].m === hoverMember) c = HILITE;
    else if (state.colorBy === "util") c = els[e].util > 1 ? OVER : seq(els[e].util);
    else c = seq((v.design.members[els[e].m].r_mm - R_MIN) / (R_MAX - R_MIN));
    for (let i = e * NS * RADIAL; i < (e + 1) * NS * RADIAL; i++) {
      v.col[3 * i] = c.r; v.col[3 * i + 1] = c.g; v.col[3 * i + 2] = c.b;
    }
  }
  v.geo.attributes.color.needsUpdate = true;
  for (const [, mk] of v.markers) mk.visible = state.colorBy === "util";
}

function legend() {
  const bar = root.querySelector(".bv-bar");
  bar.style.background = `linear-gradient(90deg, ${STOPS.map((c) => "#" + c.getHexString()).join(",")})`;
  const util = state.colorBy === "util";
  root.querySelector(".bv-lmin").textContent = util ? "0" : `${R_MIN} mm`;
  root.querySelector(".bv-lmax").textContent = util ? `1.0 (= ${LIM.toFixed(1)} MPa)` : `${R_MAX} mm`;
  root.querySelector(".bv-over").style.display = util ? "" : "none";
  const ex = root.querySelector(".bv-exag");
  ex.textContent = state.shape === "static" ? `×${state.exag}` :
    state.shape === "none" ? "" : `peak ${(state.exag * 0.008).toFixed(2)} m`;
  const extra = views.map((v) => state.shape === "buckle" ? `α_cr = ${v.design.alpha_cr.toFixed(2)}` :
    state.shape === "vib" ? `f = ${v.design.f1.toFixed(2)} Hz` : "");
  views.forEach((v, i) => { v.wrap.parentElement.querySelector("h4").textContent = v.design.label + (extra[i] ? ` · ${extra[i]}` : ""); });
}

// ---------- wiring -----------------------------------------------------------
data.designs.forEach((d, i) => views.push(buildView(d, i)));
let dirty = true;
root.querySelectorAll("[data-k]").forEach((inp) => {
  inp.addEventListener("input", () => {
    const k = inp.dataset.k;
    state[k] = inp.type === "checkbox" ? inp.checked : inp.type === "range" ? +inp.value : inp.value;
    dirty = true;
    views.forEach(paint);
    legend();
  });
});
const playBtn = root.querySelector(".bv-play");
playBtn.textContent = state.playing ? "Pause" : "Play";
playBtn.addEventListener("click", () => { state.playing = !state.playing; playBtn.textContent = state.playing ? "Pause" : "Play"; dirty = true; });

function resize() {
  for (const v of views) {
    const w = v.wrap.clientWidth, h = v.wrap.clientHeight;
    v.renderer.setSize(w, h, false);
    v.camera.aspect = w / h;
    v.camera.updateProjectionMatrix();
  }
}
new ResizeObserver(resize).observe(panelsEl);
resize();
views.forEach(paint);
legend();

function loop() {
  const animated = state.playing && (state.shape === "buckle" || state.shape === "vib");
  if (dirty || animated) {
    const s = shapeScale();
    for (const v of views) {
      place(v, s);
      v.deck.visible = state.deck;
      v.sl.visible = state.sl;
    }
    dirty = false;
  }
  for (const v of views) v.renderer.render(v.scene, v.camera);
  requestAnimationFrame(loop);
}
loop();
