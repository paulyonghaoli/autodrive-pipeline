// autodrive viewer: hash-routed pages over the JSON API in viewer/server.py. No build step.
"use strict";

const $ = (sel, el = document) => el.querySelector(sel);
const main = $("#main");
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const fmt = (v, d = 3) => (v == null ? "–" : typeof v === "number" ? (Number.isInteger(v) ? v.toLocaleString() : v.toFixed(d)) : esc(v));

async function api(path, opts) {
  const r = await fetch(path, opts);
  const j = await r.json();
  if (j.error) throw new Error(j.error);
  return j;
}

// Settings that survive navigation (a per-viewer convenience, so storage failures are fine).
const state = Object.assign({ run: "", score: 0.3, sweeps: 10, color: "lag", camPts: "key", showGT: true, showPred: true },
  (() => { try { return JSON.parse(localStorage.getItem("viewer") || "{}"); } catch { return {}; } })());
const save = () => { try { localStorage.setItem("viewer", JSON.stringify(state)); } catch {} };

// Class colours: fixed per class, never by rank (reference categorical palette + two greys).
const CLASS_COLORS = { car: "#2a78d6", truck: "#6250d6", construction_vehicle: "#eda100", bus: "#e87ba4",
  trailer: "#9a8f80", barrier: "#c9c4b8", motorcycle: "#eb6834", bicycle: "#e34948",
  pedestrian: "#1baf7a", traffic_cone: "#f2d04a" };
const MATCH = { found: "#1a9850", missed: "#d73027", unscored: "#8a8a8a", tp: "#4fa3ff", fp: "#4fa3ff" };

function table(cols, rows, { onclick, num = [] } = {}) {
  const head = cols.map((c) => `<th class="${num.includes(c) ? "num" : ""}">${esc(c)}</th>`).join("");
  const body = rows.map((r, i) => `<tr class="${onclick ? "click" : ""}" data-i="${i}">${r.map((v, j) =>
    `<td class="${num.includes(cols[j]) || typeof v === "number" ? "num" : ""}">${fmt(v)}</td>`).join("")}</tr>`).join("");
  const el = document.createElement("div");
  el.className = "wrap";
  el.innerHTML = `<table class="grid"><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>`;
  if (onclick) el.querySelectorAll("tr.click").forEach((tr) => tr.addEventListener("click", () => onclick(+tr.dataset.i)));
  return el;
}

// ---------------------------------------------------------------- routing
const routes = { start: pageStart, docs: pageDocs, doc: pageDoc, code: pageCode, data: pageData,
  scenes: pageScenes, frame: pageFrame, runs: pageRuns, run: pageRun, search: pageSearch };
async function route() {
  const [, name = "start", ...rest] = location.hash.split("/");
  document.querySelectorAll("nav a").forEach((a) => a.classList.toggle("on",
    a.getAttribute("href").split("/")[1] === ({ doc: "docs", code: "docs", frame: "scenes", run: "runs" }[name] || name)));
  main.innerHTML = '<p class="muted">Loading…</p>';
  try { await (routes[name] || pageStart)(decodeURIComponent(rest.join("/"))); }
  catch (e) { main.innerHTML = `<p class="err">${esc(e.message)}</p>`; }
}
window.addEventListener("hashchange", route);

// ---------------------------------------------------------------- docs and code
function resolve(base, rel) {
  const parts = base.split("/").slice(0, -1);
  for (const p of rel.split("/")) { if (p === "..") parts.pop(); else if (p && p !== ".") parts.push(p); }
  return parts.join("/");
}
async function renderMarkdown(path) {
  const text = await (await fetch(`/repo/${path}`)).text();
  const el = document.createElement("div");
  el.className = "prose";
  el.innerHTML = window.marked ? marked.parse(text) : `<pre>${esc(text)}</pre>`;
  el.querySelectorAll("a[href]").forEach((a) => {
    const href = a.getAttribute("href");
    if (/^(https?:|#|mailto:)/.test(href)) return;
    const [file, anchor] = href.split("#");
    const target = resolve(path, file);
    a.href = target.endsWith(".md") ? `#/doc/${target}` : `#/code/${target}`;
    if (anchor && !file) a.href = `#/doc/${path}`;
  });
  el.querySelectorAll("img[src]").forEach((img) => {
    const src = img.getAttribute("src");
    if (!/^https?:/.test(src)) img.src = `/repo/${resolve(path, src)}`;
  });
  return el;
}
async function pageStart() {
  main.innerHTML = "";
  main.append(await renderMarkdown("docs/START_HERE.md"));
}
async function docsSide(current) {
  const { files } = await api("/api/docs");
  const groups = {};
  for (const f of files) (groups[f.split("/").slice(0, -1).join("/") || "repo"] ||= []).push(f);
  return `<div class="side">${Object.entries(groups).map(([g, fs]) => `<h4>${esc(g)}</h4>` + fs.map((f) =>
    `<a href="#/doc/${f}" style="${f === current ? "font-weight:600" : ""}">${esc(f.split("/").pop())}</a>`).join("")).join("")}</div>`;
}
async function pageDocs() { location.hash = "#/doc/README.md"; }
async function pageDoc(path) {
  main.innerHTML = `<div class="cols">${await docsSide(path)}<div id="doc"></div></div>`;
  $("#doc").append(await renderMarkdown(path));
  window.scrollTo(0, 0);
}
async function pageCode(path) {
  const r = await fetch(`/repo/${path}`);
  if (!r.ok) throw new Error(`can't show ${path} (only docs, code and results files are served)`);
  if (/\.(png|jpg|svg)$/.test(path)) { main.innerHTML = `<p><b>${esc(path)}</b></p><img src="/repo/${esc(path)}" style="max-width:100%">`; return; }
  const text = await r.text();
  main.innerHTML = `<div class="cols">${await docsSide("")}<div><p><b>${esc(path)}</b>
    <span class="muted small">${text.split("\n").length} lines</span></p>
    <pre class="code">${text.split("\n").map((l) => `<span>${esc(l) || " "}</span>`).join("")}</pre></div></div>`;
}

// ---------------------------------------------------------------- pipeline data
async function pageData() {
  const [ov, { tables }] = await Promise.all([api("/api/overview"), api("/api/tables")]);
  const schemas = {};
  for (const t of tables) (schemas[t.schema] ||= []).push(t);
  const order = ["raw", "staging", "intermediate", "mart", "sync", "qa"];
  main.innerHTML = `
    <h2>Pipeline data</h2>
    <p class="muted">The DuckDB file the pipeline built (<code>${esc(ov.duckdb)}</code>), opened read-only.
      Layers in the order the data flows: <b>raw</b> (dlt, the nuScenes JSON as loaded) → <b>staging</b> (dbt: typed,
      unpacked) → <b>intermediate</b> (joined per sensor frame) → <b>mart</b> (per-scene and per-keyframe features for
      mining) and <b>sync</b> (M1's time sync). Click a table for its first rows.</p>
    <div class="cards">${order.filter((s) => schemas[s]).map((s) => `<div class="card"><h3>${s}</h3>${schemas[s].map((t) =>
      `<div><a href="#" data-t="${s}.${t.name}">${esc(t.name)}</a> <span class="muted small">${fmt(t.rows)} rows${t.kind === "VIEW" ? ", view" : ""}</span></div>`).join("")}</div>`).join("")}</div>
    <h3>Camera trigger offsets (M1)</h3>
    <p class="muted small">The lidar fires each camera as it sweeps past, so each camera sits at a fixed offset from the lidar timestamp. Matching at that offset, not nearest-in-time, is the sync rule. See <a href="#/doc/docs/results/m1_sync.md">m1_sync.md</a>.</p>
    <div id="offsets"></div>
    <h3>Query</h3>
    <p class="muted small">Read-only SQL against the same file. Examples:
      <a href="#" class="ex">select channel, count(*) from intermediate.int_sensor_frames group by 1 order by 2 desc</a> ·
      <a href="#" class="ex">select scene_name, description from mart.dim_scene where is_night and is_rain</a> ·
      <a href="#" class="ex">select scene_name, max(n_ped_20m) as peds from mart.fct_keyframe_features group by 1 order by 2 desc limit 10</a></p>
    <textarea id="sql" rows="4">select * from sync.sync_report</textarea>
    <p><button id="run">Run (Ctrl+Enter)</button> <span id="sqlnote" class="muted small"></span></p>
    <div id="result"></div>`;
  $("#offsets").append(table(ov.trigger_offsets.columns, ov.trigger_offsets.rows));
  const run = async () => {
    $("#sqlnote").textContent = "running…";
    const r = await fetch("/api/sql", { method: "POST", body: JSON.stringify({ sql: $("#sql").value }) }).then((x) => x.json());
    $("#result").innerHTML = "";
    if (r.error) { $("#sqlnote").innerHTML = `<span class="err">${esc(r.error)}</span>`; return; }
    $("#sqlnote").textContent = `${r.rows.length} rows${r.truncated ? " (first 500)" : ""}`;
    $("#result").append(table(r.columns, r.rows));
  };
  $("#run").onclick = run;
  $("#sql").addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) run(); });
  main.querySelectorAll("a.ex").forEach((a) => a.addEventListener("click", (e) => { e.preventDefault(); $("#sql").value = a.textContent; run(); }));
  main.querySelectorAll("a[data-t]").forEach((a) => a.addEventListener("click", (e) => {
    e.preventDefault(); $("#sql").value = `select * from ${a.dataset.t} limit 200`; run(); $("#sql").scrollIntoView({ behavior: "smooth" });
  }));
}

// ---------------------------------------------------------------- scenes
async function pageScenes() {
  const { scenes } = await api("/api/scenes");
  main.innerHTML = `<h2>Scenes</h2>
    <p class="muted">${scenes.length} scenes, 20 s each, annotated at 2 Hz (the keyframes). Click one to open its first keyframe.
      Descriptions are the drivers' notes; <b>night</b> and <b>rain</b> are parsed from them (mart.dim_scene) and define the evaluation slices.</p>
    <div class="controls"><label>Filter <input id="f" placeholder="text in name or description" size="28"></label>
      <label>Split <select id="sp"><option value="">any</option><option>train</option><option>val</option></select></label>
      <label><input type="checkbox" id="night"> night</label><label><input type="checkbox" id="rain"> rain</label>
      <span id="n" class="muted small"></span></div><div id="list"></div>`;
  const draw = () => {
    const f = $("#f").value.toLowerCase();
    const rows = scenes.filter((s) => (!f || (s.scene + s.description).toLowerCase().includes(f)) && (!$("#sp").value || s.split === $("#sp").value)
      && (!$("#night").checked || s.night) && (!$("#rain").checked || s.rain));
    $("#n").textContent = `${rows.length} shown`;
    $("#list").innerHTML = "";
    $("#list").append(table(["scene", "split", "location", "night", "rain", "keyframes", "boxes", "description"],
      rows.map((s) => [s.scene, s.split || "–", s.location, s.night ? "yes" : "", s.rain ? "yes" : "", s.keyframes, s.boxes, s.description]),
      { onclick: (i) => rows[i].first && (location.hash = `#/frame/${rows[i].first}`) }));
  };
  ["f", "sp", "night", "rain"].forEach((id) => $("#" + id).addEventListener("input", draw));
  draw();
}

// ---------------------------------------------------------------- keyframe explorer
function corners(b) { // (x y z w l h yaw ...) -> 8 corners, bottom face first (detect.gallery.corners)
  const [x, y, z, w, l, h, yaw] = b, c = Math.cos(yaw), s = Math.sin(yaw);
  const out = [];
  for (const zz of [z - h / 2, z + h / 2])
    for (const [dx, dy] of [[l / 2, w / 2], [l / 2, -w / 2], [-l / 2, -w / 2], [-l / 2, w / 2]])
      out.push([x + dx * c - dy * s, y + dx * s + dy * c, zz]);
  return out;
}
const EDGES = [[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4], [0, 4], [1, 5], [2, 6], [3, 7]];
function project(P, p) {
  const z = P[2][0] * p[0] + P[2][1] * p[1] + P[2][2] * p[2] + P[2][3];
  return [(P[0][0] * p[0] + P[0][1] * p[1] + P[0][2] * p[2] + P[0][3]) / z,
    (P[1][0] * p[0] + P[1][1] * p[1] + P[1][2] * p[2] + P[1][3]) / z, z];
}
function ramp(t) { // 0..1 -> a perceptual-ish blue -> yellow ramp for points
  t = Math.max(0, Math.min(1, t));
  return [Math.round(40 + 215 * t), Math.round(90 + 140 * Math.sin(t * Math.PI * 0.9)), Math.round(230 - 200 * t)];
}
function boxStyle(f, kind, box, classes) {
  if (kind === "pred") return { color: MATCH.tp, dash: box.tp ? [] : [5, 4], width: 1.4 };
  if (f.pred && box.eval) return { color: box.found ? MATCH.found : MATCH.missed, dash: [], width: box.found ? 1.2 : 2 };
  if (f.pred) return { color: MATCH.unscored, dash: [2, 3], width: 1 };
  return { color: CLASS_COLORS[classes[box.c]], dash: box.eval ? [] : [2, 3], width: 1.3 };
}

async function pageFrame(token) {
  const runs = (await api("/api/runs")).runs;
  const withPred = Object.keys(runs).filter((r) => runs[r].has_predictions);
  if (state.run && !withPred.includes(state.run)) state.run = "";
  const q = new URLSearchParams({ token, run: state.run, score: state.score });
  const f = await api(`/api/keyframe?${q}`);
  const pts = new Float32Array(await (await fetch(`/api/points?token=${token}&sweeps=${state.sweeps}`)).arrayBuffer());
  const n = pts.length / 5;
  const ft = f.features || {}, si = f.scene_info || {};
  const gt = f.gt, pred = f.pred || [];
  const ev = gt.filter((b) => b.eval), found = ev.filter((b) => b.found).length;
  main.innerHTML = `
    <h2 style="margin-bottom:2px">${esc(f.scene)} <span class="muted small">keyframe ${f.position[0]} of ${f.position[1]} · ${f.split || "no split"}
      ${si.is_night ? '<span class="pill">night</span>' : ""}${si.is_rain ? '<span class="pill">rain</span>' : ""}</span></h2>
    <div class="muted small">${esc(si.description)} · ${esc(si.location)} · ego ${fmt(ft.ego_speed_mps, 1)} m/s · token <code>${esc(token)}</code></div>
    <div class="controls">
      <button id="prev" ${f.prev ? "" : "disabled"}>◀ prev</button><button id="next" ${f.next ? "" : "disabled"}>next ▶</button>
      <label>Run <select id="run"><option value="">ground truth only</option>${withPred.map((r) =>
        `<option ${r === state.run ? "selected" : ""}>${esc(r)}</option>`).join("")}</select></label>
      <label>Score ≥ <input id="score" type="range" min="0.05" max="0.9" step="0.05" value="${state.score}"><span id="sv">${state.score}</span></label>
      <label>Sweeps <select id="sweeps">${[1, 2, 3, 5, 10].map((k) => `<option ${k == state.sweeps ? "selected" : ""}>${k}</option>`).join("")}</select></label>
      <label>Colour <select id="color">${["lag", "height", "intensity"].map((k) => `<option ${k === state.color ? "selected" : ""}>${k}</option>`).join("")}</select></label>
      <label>Points on cameras <select id="campts">${[["key", "keyframe sweep"], ["all", "all sweeps"], ["none", "none"]].map(([k, v]) =>
        `<option value="${k}" ${k === state.camPts ? "selected" : ""}>${v}</option>`).join("")}</select></label>
      <label><input type="checkbox" id="sgt" ${state.showGT ? "checked" : ""}> boxes</label>
      ${f.pred ? `<label><input type="checkbox" id="spr" ${state.showPred ? "checked" : ""}> predictions</label>` : ""}
    </div>
    ${f.pred_note ? `<div class="note">${esc(f.pred_note)}</div>` : ""}
    <div class="frame">
      <div><canvas class="bev" id="bev"></canvas>
        <div class="legend" id="legend"></div>
        <div class="muted small">Bird's-eye view, ego at the centre facing up. ${n.toLocaleString()} points from ${state.sweeps} sweep(s). Scroll to zoom, drag to pan, double-click to reset. Hover a box for details.</div></div>
      <div><div class="cams" id="cams"></div>
        <div class="muted small" style="margin-top:4px">Each camera's own exposure. Points and boxes are projected with
          P = K · T(cam←ego at the camera's time) · T(ego←global) · T(global←keyframe ego): M1's chain. Click a camera to enlarge.</div></div>
    </div>
    <div class="cards">
      <div class="card"><h3>This keyframe</h3>${f.pred ? `<p>Run <b>${esc(state.run)}</b> at score ≥ ${state.score}:
          found <b>${found}</b> of ${ev.length} evaluated boxes (recall ${ev.length ? (found / ev.length).toFixed(2) : "–"}),
          ${pred.filter((p) => p.tp).length} of ${pred.length} predictions correct (matched within 2 m, same class).</p>` : ""}
        <div id="counts"></div>
        <p class="muted small">"Evaluated" boxes have ≥ 1 lidar or radar point and lie within their class's range (40–50 m); the nuScenes metric ignores the rest (drawn dotted).</p></div>
      <div class="card"><h3>Time sync at this keyframe</h3><div id="sync"></div>
        <p class="muted small">dt = camera timestamp − lidar timestamp. It should sit near that camera's trigger offset (residual within a few ms).
          "Ego moved" is how far the car travelled between the lidar and that exposure: the error you'd get by skipping ego-motion compensation.</p></div>
      <div class="card"><h3>What to look at</h3><ul class="small">
        <li>Switch <b>sweeps</b> 1 → 10 and colour by <b>lag</b>: static walls stay sharp (the sweeps are motion-compensated into this frame), moving cars smear along their path. That smear is how the detector sees velocity.</li>
        <li>Set <b>points on cameras</b> to <b>all sweeps</b> on a moving scene: older points land beside moving objects in the image. That's why projection QA uses the keyframe sweep only.</li>
        <li>Pick a run: red boxes are misses. Look at how many lidar points they have and how far away they are (hover), then compare with <a href="#/doc/docs/results/m5_failure_gallery.md">the failure gallery</a>.</li>
        <li>Crowds: compare <code>tv-baseline-700</code> with <code>tv-baseline-700-s2</code> on <code>scene-0276</code>, keyframe 15: pairs of pedestrians closer than 0.8 m.</li></ul></div>
    </div>`;

  // controls
  const reload = () => route();
  $("#prev").onclick = () => (location.hash = `#/frame/${f.prev}`);
  $("#next").onclick = () => (location.hash = `#/frame/${f.next}`);
  $("#run").onchange = (e) => { state.run = e.target.value; save(); reload(); };
  $("#score").oninput = (e) => ($("#sv").textContent = e.target.value);
  $("#score").onchange = (e) => { state.score = +e.target.value; save(); reload(); };
  $("#sweeps").onchange = (e) => { state.sweeps = +e.target.value; save(); reload(); };
  $("#color").onchange = (e) => { state.color = e.target.value; save(); drawBev(); };
  $("#campts").onchange = (e) => { state.camPts = e.target.value; save(); drawCams(); };
  $("#sgt").onchange = (e) => { state.showGT = e.target.checked; save(); drawBev(); drawCams(); };
  if ($("#spr")) $("#spr").onchange = (e) => { state.showPred = e.target.checked; save(); drawBev(); drawCams(); };
  document.onkeydown = (e) => {
    if (!location.hash.startsWith("#/frame/") || e.target.matches("input, textarea, select")) return;
    if (e.key === "ArrowLeft" && f.prev) location.hash = `#/frame/${f.prev}`;
    if (e.key === "ArrowRight" && f.next) location.hash = `#/frame/${f.next}`;
  };

  // legend and counts
  $("#legend").innerHTML = f.pred
    ? `<span><i style="background:${MATCH.found}"></i>found</span><span><i style="background:${MATCH.missed}"></i>missed</span>
       <span><i style="background:${MATCH.tp}"></i>prediction, correct</span><span><i class="dash" style="color:${MATCH.fp}"></i>prediction, false positive</span>
       <span><i class="dash" style="color:${MATCH.unscored}"></i>not evaluated</span>`
    : f.classes.map((c) => `<span><i style="background:${CLASS_COLORS[c]}"></i>${c.replace("_", " ")}</span>`).join("");
  const byClass = f.classes.map((c, k) => {
    const g = gt.filter((b) => b.c === k), e = g.filter((b) => b.eval);
    const row = [c.replace("_", " "), g.length, e.length];
    if (f.pred) row.push(e.filter((b) => b.found).length, pred.filter((p) => p.c === k).length);
    return row;
  }).filter((r) => r[1] || r[4]);
  $("#counts").append(table(["class", "boxes", "evaluated", ...(f.pred ? ["found", "predicted"] : [])], byClass));
  $("#sync").append(table(["camera", "dt (ms)", "trigger offset", "residual", "ego moved (m)"],
    f.cameras.map((c) => [c.channel.replace("CAM_", ""), c.dt_ms.toFixed(1), c.trigger_offset_ms == null ? "–" : c.trigger_offset_ms.toFixed(1),
      c.trigger_offset_ms == null ? "–" : (c.dt_ms - c.trigger_offset_ms).toFixed(1), c.ego_moved_m.toFixed(2)]),
    { num: ["dt (ms)", "trigger offset", "residual", "ego moved (m)"] }));

  // --- BEV
  const cv = $("#bev"), ctx = cv.getContext("2d");
  let view = { scale: null, cx: 0, cy: 0 };
  const lagMax = Math.max(...f.time_lag_s, 0.05);
  const colorOf = (i) => {
    const t = state.color === "lag" ? pts[i * 5 + 4] / lagMax : state.color === "height" ? (pts[i * 5 + 2] + 2.5) / 5 : Math.sqrt(pts[i * 5 + 3]);
    return ramp(state.color === "lag" ? 1 - t : t);
  };
  const toScreen = (x, y) => [view.cx + -y * view.scale, view.cy - x * view.scale];
  const fromScreen = (sx, sy) => [(view.cy - sy) / view.scale, -(sx - view.cx) / view.scale];
  function drawBev() {
    const r = cv.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
    cv.width = r.width * dpr; cv.height = r.height * dpr;
    if (view.scale == null) view = { scale: cv.width / 110, cx: cv.width / 2, cy: cv.height / 2 };
    const img = ctx.createImageData(cv.width, cv.height), d = img.data;
    for (let i = 0; i < n; i++) {
      const [sx, sy] = toScreen(pts[i * 5], pts[i * 5 + 1]);
      const px = sx | 0, py = sy | 0;
      if (px < 0 || py < 0 || px >= cv.width || py >= cv.height) continue;
      const [cr, cg, cb] = colorOf(i), o = (py * cv.width + px) * 4;
      d[o] = cr; d[o + 1] = cg; d[o + 2] = cb; d[o + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
    ctx.strokeStyle = "#ffffff22"; ctx.lineWidth = 1;
    for (const rad of [10, 20, 30, 40, 50]) { ctx.beginPath(); ctx.arc(view.cx, view.cy, rad * view.scale, 0, 7); ctx.stroke(); }
    ctx.fillStyle = "#ffffff55"; ctx.font = `${11 * dpr}px system-ui`;
    for (const rad of [10, 30, 50]) ctx.fillText(`${rad} m`, view.cx + 3, view.cy - rad * view.scale - 3);
    const drawBox = (b, st) => {
      const c = corners(b.b).slice(0, 4).map((p) => toScreen(p[0], p[1]));
      ctx.strokeStyle = st.color; ctx.lineWidth = st.width * dpr; ctx.setLineDash(st.dash.map((v) => v * dpr));
      ctx.beginPath(); c.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.closePath(); ctx.stroke();
      const [fx, fy] = toScreen((corners(b.b)[0][0] + corners(b.b)[1][0]) / 2, (corners(b.b)[0][1] + corners(b.b)[1][1]) / 2);
      const [mx, my] = toScreen(b.b[0], b.b[1]);
      ctx.beginPath(); ctx.moveTo(mx, my); ctx.lineTo(fx, fy); ctx.stroke(); // heading
    };
    if (state.showGT) gt.forEach((b) => drawBox(b, boxStyle(f, "gt", b, f.classes)));
    if (f.pred && state.showPred) pred.forEach((b) => drawBox(b, boxStyle(f, "pred", b, f.classes)));
    ctx.setLineDash([]);
    ctx.fillStyle = "#fff"; ctx.beginPath(); // ego, facing up (+x)
    ctx.moveTo(view.cx, view.cy - 9 * dpr); ctx.lineTo(view.cx - 5 * dpr, view.cy + 5 * dpr); ctx.lineTo(view.cx + 5 * dpr, view.cy + 5 * dpr); ctx.fill();
  }
  let drag = null;
  cv.addEventListener("wheel", (e) => {
    e.preventDefault();
    const dpr = window.devicePixelRatio || 1, k = e.deltaY < 0 ? 1.2 : 1 / 1.2;
    const mx = e.offsetX * dpr, my = e.offsetY * dpr;
    view.cx = mx - (mx - view.cx) * k; view.cy = my - (my - view.cy) * k; view.scale *= k; drawBev();
  }, { passive: false });
  cv.addEventListener("pointerdown", (e) => { drag = [e.clientX, e.clientY]; cv.setPointerCapture(e.pointerId); });
  cv.addEventListener("pointerup", () => (drag = null));
  cv.addEventListener("dblclick", () => { view.scale = null; drawBev(); });
  const tip = $("#tip");
  cv.addEventListener("pointermove", (e) => {
    const dpr = window.devicePixelRatio || 1;
    if (drag) { view.cx += (e.clientX - drag[0]) * dpr; view.cy += (e.clientY - drag[1]) * dpr; drag = [e.clientX, e.clientY]; drawBev(); tip.hidden = true; return; }
    const [x, y] = fromScreen(e.offsetX * dpr, e.offsetY * dpr);
    const cands = [...(state.showGT ? gt.map((b) => ["ground truth", b]) : []), ...(f.pred && state.showPred ? pred.map((b) => ["prediction", b]) : [])];
    let best = null, bd = 1.5;
    for (const [kind, b] of cands) { const d = Math.hypot(b.b[0] - x, b.b[1] - y); if (d < Math.max(bd, Math.min(b.b[3], b.b[4]) / 2)) { bd = d; best = [kind, b]; } }
    if (!best) { tip.hidden = true; return; }
    const [kind, b] = best, dist = Math.hypot(b.b[0], b.b[1]), speed = Math.hypot(b.b[7] || 0, b.b[8] || 0);
    tip.innerHTML = `<b>${f.classes[b.c].replace("_", " ")}</b> (${kind})<br>${dist.toFixed(1)} m away · ${b.b[4].toFixed(1)} × ${b.b[3].toFixed(1)} × ${b.b[5].toFixed(1)} m<br>` +
      (kind === "prediction" ? `score ${b.s.toFixed(2)} · ${b.tp ? "correct" : "false positive"}` :
        `${b.pts} lidar+radar points${b.eval ? "" : " · not evaluated"}${b.found === undefined ? "" : b.found ? " · found" : " · <b>missed</b>"}`) +
      (Number.isFinite(speed) && speed > 0.2 ? `<br>${speed.toFixed(1)} m/s` : "");
    tip.style.left = `${e.clientX + 14}px`; tip.style.top = `${e.clientY + 10}px`; tip.hidden = false;
  });
  cv.addEventListener("pointerleave", () => (tip.hidden = true));

  // --- cameras
  const camsEl = $("#cams");
  const W = 800;
  const camEls = f.cameras.map((c) => {
    const div = document.createElement("div");
    div.className = "cam";
    div.innerHTML = `<canvas></canvas><span class="label">${esc(c.channel.replace("CAM_", "").replace("_", " "))} · ${c.dt_ms.toFixed(1)} ms</span>`;
    div.onclick = () => { camsEl.classList.toggle("big"); camsEl.querySelectorAll(".cam").forEach((x) => (x.hidden = camsEl.classList.contains("big") && x !== div)); };
    camsEl.append(div);
    const img = new Image();
    img.src = `/img?f=${encodeURIComponent(c.file)}&w=${W}`;
    img.onload = () => drawCam(c, div, img);
    return { c, div, img };
  });
  function drawCam(c, div, img) {
    const canvas = div.querySelector("canvas"), g = canvas.getContext("2d");
    canvas.width = img.naturalWidth; canvas.height = img.naturalHeight;
    const k = img.naturalWidth / c.w;
    g.drawImage(img, 0, 0);
    if (state.camPts !== "none") {
      const step = Math.max(1, Math.round(n / 120000));
      for (let i = 0; i < n; i += step) {
        if (state.camPts === "key" && pts[i * 5 + 4] > 0.001) continue;
        const [u, v, z] = project(c.P, [pts[i * 5], pts[i * 5 + 1], pts[i * 5 + 2]]);
        if (z < 1 || u < 0 || v < 0 || u >= c.w || v >= c.h) continue;
        const [r, gg, b] = ramp(1 - Math.min(z, 50) / 50);
        g.fillStyle = `rgb(${r},${gg},${b})`; g.fillRect(u * k - 1, v * k - 1, 2, 2);
      }
    }
    const boxes = [...(state.showGT ? gt.map((b) => ["gt", b]) : []), ...(f.pred && state.showPred ? pred.map((b) => ["pred", b]) : [])];
    for (const [kind, b] of boxes) {
      const uv = corners(b.b).map((p) => project(c.P, p));
      if (uv.some((p) => p[2] < 1) || !uv.some(([u, v]) => u > 0 && v > 0 && u < c.w && v < c.h)) continue;
      const st = boxStyle(f, kind, b, f.classes);
      g.strokeStyle = st.color; g.lineWidth = st.width * 1.3; g.setLineDash(st.dash);
      g.beginPath();
      for (const [a, z] of EDGES) { g.moveTo(uv[a][0] * k, uv[a][1] * k); g.lineTo(uv[z][0] * k, uv[z][1] * k); }
      g.stroke();
    }
    g.setLineDash([]);
  }
  function drawCams() { camEls.forEach(({ c, div, img }) => img.complete && img.naturalWidth && drawCam(c, div, img)); }
  drawBev();
  window.onresize = () => location.hash.startsWith("#/frame/") && drawBev();
}

// ---------------------------------------------------------------- runs
const CLASS_ORDER = ["car", "pedestrian", "barrier", "bus", "traffic_cone", "truck", "motorcycle", "trailer", "construction_vehicle", "bicycle"];
async function pageRuns() {
  const { runs } = await api("/api/runs");
  const names = Object.keys(runs).filter((r) => runs[r].metrics);
  main.innerHTML = `<h2>Detector runs</h2>
    <p class="muted">Every run trained on this dataset, from <code>$DATA_OUT/detect_runs</code>. Scores are on all val scenes with our nuScenes metric
      (<a href="#/code/detect/metric.py">detect/metric.py</a>, matched to the devkit to 1e-6). The write-ups:
      <a href="#/doc/docs/results/m5_budget_experiment.md">budget experiment</a> ·
      <a href="#/doc/docs/results/m5_stride2.md">stride 2</a> · <a href="#/doc/docs/results/m5_split_heads.md">split heads</a>.
      Click a run for its config, loss curve and per-class errors.</p><div id="t"></div>`;
  const rows = names.map((r) => {
    const { config: c, metrics: m } = runs[r];
    return [r, c.train_scenes.length, c.steps || `${c.epochs} ep`, c.stride ?? 4, c.seed, m.mAP, m.NDS, ...CLASS_ORDER.map((k) => m.AP[k])];
  }).sort((a, b) => b[5] - a[5]);
  $("#t").append(table(["run", "train scenes", "steps", "stride", "seed", "mAP", "NDS", ...CLASS_ORDER.map((c) => c.replace("_", " "))], rows,
    { onclick: (i) => (location.hash = `#/run/${rows[i][0]}`) }));
}
function lineChart(xs, series, { w = 640, h = 220, ylab = "" } = {}) {
  const pad = { l: 44, r: 10, t: 24, b: 24 };
  const all = series.flatMap((s) => s.ys).filter(Number.isFinite);
  const [y0, y1] = [Math.min(0, ...all), Math.max(...all)], x1 = Math.max(...xs);
  const X = (x) => pad.l + (x / x1) * (w - pad.l - pad.r), Y = (y) => h - pad.b - ((y - y0) / (y1 - y0 || 1)) * (h - pad.t - pad.b);
  const ticks = [0, 0.25, 0.5, 0.75, 1].map((t) => y0 + t * (y1 - y0));
  return `<svg class="chart" viewBox="0 0 ${w} ${h}" width="100%" style="max-width:${w}px">
    ${ticks.map((t) => `<line x1="${pad.l}" x2="${w - pad.r}" y1="${Y(t)}" y2="${Y(t)}" stroke="currentColor" opacity=".12"/><text x="${pad.l - 6}" y="${Y(t) + 4}" text-anchor="end">${t.toFixed(2)}</text>`).join("")}
    <text x="${w - pad.r}" y="${h - 6}" text-anchor="end">step (max ${x1.toLocaleString()})</text><text x="4" y="12">${esc(ylab)}</text>
    ${series.map((s) => `<polyline fill="none" stroke="${s.color}" stroke-width="2" points="${xs.map((x, i) => Number.isFinite(s.ys[i]) ? `${X(x).toFixed(1)},${Y(s.ys[i]).toFixed(1)}` : "").join(" ")}"/>`).join("")}
  </svg>`;
}
async function pageRun(name) {
  const [{ runs }, log] = await Promise.all([api("/api/runs"), api(`/api/runlog?run=${encodeURIComponent(name)}`)]);
  const { config: c, metrics: m } = runs[name];
  const firstVal = c.val_scenes && c.val_scenes[0];
  main.innerHTML = `<h2>${esc(name)}</h2>
    <p>mAP <b>${fmt(m?.mAP)}</b> · NDS <b>${fmt(m?.NDS)}</b> · ${c.train_scenes.length} train scenes, ${fmt(c.train_keyframes)} keyframes ·
      ${c.steps ? `${c.steps.toLocaleString()} steps` : `${c.epochs} epochs`} · batch ${c.batch_size} · stride ${c.stride ?? 4} · seed ${c.seed}</p>
    <p>${firstVal ? `<a href="#/frame/" id="browse">Browse its predictions on val keyframes →</a>` : ""}</p>
    <div class="cards"><div class="card"><h3>Training loss</h3>${log.step.length ? lineChart(log.step, [
      { ys: log.loss, color: "#2a78d6" }, { ys: log.heatmap, color: "#eb6834" }, { ys: log.reg.map((v) => v * 0.25), color: "#1baf7a" }], { ylab: "loss" }) +
      `<div class="legend"><span><i style="background:#2a78d6"></i>total</span><span><i style="background:#eb6834"></i>heatmap (focal)</span><span><i style="background:#1baf7a"></i>regression × 0.25</span></div>` : "<p class='muted'>no log</p>"}</div>
      <div class="card"><h3>Throughput</h3>${log.step.length ? lineChart(log.step, [{ ys: log.samples_per_s, color: "#2a78d6" }], { ylab: "samples/s" }) +
      `<p class="muted small">Data wait: ${fmt(log.data_wait_fraction.at(-1) * 100, 1)}% of wall time at the end (M2's lesson applied).</p>` : ""}</div></div>
    <h3>Per class</h3><div id="pc"></div>
    <p class="muted small">AP averages over match thresholds 0.5/1/2/4 m (center distance). The TP errors are measured on matches at 2 m: translation (m), scale (1 − IoU), orientation (rad), velocity (m/s), attribute (1 − accuracy).</p>
    <details><summary>config.json</summary><pre>${esc(JSON.stringify({ ...c, train_scenes: `${c.train_scenes.length} scenes`, val_scenes: `${c.val_scenes.length} scenes` }, null, 1))}</pre></details>`;
  if (m) {
    const errs = ["trans_err", "scale_err", "orient_err", "vel_err", "attr_err"];
    $("#pc").append(table(["class", "AP", ...errs], CLASS_ORDER.map((k) => [k.replace("_", " "), m.AP[k], ...errs.map((e) => m.class_tp_errors?.[`${k}/${e}`])])));
  }
  if (firstVal) {
    const { scenes } = await api("/api/scenes");
    const s = scenes.find((x) => x.scene === firstVal);
    $("#browse").onclick = (e) => { e.preventDefault(); state.run = name; save(); location.hash = `#/frame/${s.first}`; };
  }
}

// ---------------------------------------------------------------- search
async function pageSearch() {
  main.innerHTML = `<h2>Scenario search (M4)</h2>
    <p class="muted">CLIP text → image search over every keyframe camera image, the same embeddings the data-engine experiment mined with.
      A keyframe's score is its best camera. The first query loads CLIP (a few seconds). Evaluation with weak labels:
      <a href="#/doc/docs/results/m4_search_trainval.md">m4_search_trainval.md</a>.</p>
    <div class="controls"><input id="q" size="50" value="pedestrians crossing the street at night">
      <button id="go">Search</button><span class="muted small">try:
      ${["a construction site with an excavator", "a cyclist riding a bicycle on the road", "raindrops on the camera lens", "a bus at a bus stop", "a truck loading cargo"].map((x) => `<a href="#" class="ex">${x}</a>`).join(" · ")}</span></div>
    <div id="res"></div>`;
  const go = async () => {
    $("#res").innerHTML = '<p class="muted">Searching…</p>';
    try {
      const { results } = await api(`/api/search?q=${encodeURIComponent($("#q").value)}&k=24`);
      $("#res").innerHTML = `<div class="thumbs">${results.map((r) => `<a href="${r.in_index ? `#/frame/${r.token}` : "#/search"}">
        <img loading="lazy" src="/img?f=${encodeURIComponent(r.file)}&w=480"><div>${esc(r.scene)} · ${esc(r.camera.replace("CAM_", ""))} · ${r.score.toFixed(3)}
        ${r.night ? '<span class="pill">night</span>' : ""}${r.rain ? '<span class="pill">rain</span>' : ""}${r.n_ped_20m ? `<span class="pill">${r.n_ped_20m} peds ≤ 20 m</span>` : ""}</div></a>`).join("")}</div>`;
    } catch (e) { $("#res").innerHTML = `<p class="err">${esc(e.message)}</p>`; }
  };
  $("#go").onclick = go;
  $("#q").addEventListener("keydown", (e) => e.key === "Enter" && go());
  main.querySelectorAll("a.ex").forEach((a) => a.addEventListener("click", (e) => { e.preventDefault(); $("#q").value = a.textContent; go(); }));
}

// ---------------------------------------------------------------- start
api("/api/overview").then((o) => ($("#dataset").textContent = `${o.duckdb.split("/").pop()} · ${o.scenes} scenes · ${o.keyframes.toLocaleString()} keyframes · ${o.runs} runs`))
  .catch((e) => ($("#dataset").textContent = e.message));
route();
