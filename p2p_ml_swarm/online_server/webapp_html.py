"""HTML, CSS, and JavaScript Single Page Application for Local ML Cluster Web Dashboard."""

DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Local ML Cluster</title>
<style>
/* System fonts only: the dashboard has to work with no internet. */
:root {
  color-scheme: dark;
  --ground: #0C1638; --lift: #15224C; --ink: #EDF2FF; --soft: #A3B1D6; --rule: #2A3966;
  --glow: #8DB2FF; --bad: #FFA79B;
  --face: "Segoe UI Variable Display", "Segoe UI", -apple-system, "SF Pro Display", Inter, "Noto Sans", system-ui, sans-serif;
  --mono: "Cascadia Mono", Consolas, "DejaVu Sans Mono", Menlo, monospace;
}
* { box-sizing: border-box; margin: 0; }
[hidden] { display: none !important; }
html { background: var(--ground); }
body { min-height: 100vh; color: var(--ink); font: 400 16px/1.5 var(--face); -webkit-font-smoothing: antialiased; }
button, input, select { font: inherit; color: inherit; }
:focus-visible { outline: 2px solid var(--glow); outline-offset: 3px; }
.wrap { max-width: 1240px; margin: 0 auto; padding: 0 32px; }
h1 { font-size: clamp(40px, 4.6vw, 62px); line-height: 1.06; font-weight: 300; letter-spacing: -.025em; text-wrap: balance; }
h2 { font-size: 24px; line-height: 1.3; font-weight: 350; letter-spacing: -.01em; }
.soft { color: var(--soft); }
.good { color: var(--glow); }
.bad { color: var(--bad); }

/* Header */
header .wrap { display: flex; align-items: center; gap: 40px; min-height: 76px; }
.name { font-weight: 600; }
nav { display: flex; gap: 28px; }
nav a { color: var(--soft); text-decoration: none; padding: 6px 0; border-bottom: 2px solid transparent; transition: color .25s, border-color .25s; }
nav a:hover { color: var(--ink); }
nav a[aria-current] { color: var(--ink); border-color: var(--glow); }
#offline { margin-left: auto; }
main.wrap { padding-block: 16px 88px; }
.head { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 16px; }

/* Buttons and fields */
.btn { border: 1px solid var(--rule); border-radius: 999px; background: transparent; color: var(--ink);
  padding: 11px 24px; cursor: pointer; text-decoration: none; display: inline-block; line-height: 1.4;
  transition: background .25s, border-color .25s, opacity .25s; }
.btn:hover { border-color: var(--glow); }
.btn.main { background: var(--glow); border-color: var(--glow); color: var(--ground); font-weight: 600; }
.btn.main:hover { background: var(--ink); border-color: var(--ink); }
.btn.small { padding: 4px 14px; font-size: 14px; }
.btn:disabled { opacity: .55; cursor: default; }
label { display: grid; gap: 6px; font-size: 14px; color: var(--soft); }
label select, label input { width: 100%; color: var(--ink); background: var(--lift); font-size: 16px;
  border: 1px solid transparent; border-radius: 10px; padding: 10px 14px; min-height: 46px; transition: border-color .25s; }
label select:hover, label input:hover { border-color: var(--rule); }

/* The model, and the devices that train it */
#map { position: relative; display: grid; grid-template-columns: minmax(0, 390px) minmax(0, 1fr) minmax(0, 310px);
  align-items: center; min-height: 560px; }
.intro { position: relative; }
.intro .btn { margin-top: 32px; }
.host { margin-top: 36px; }
.host dl { display: grid; grid-template-columns: auto auto; justify-content: start; gap: 4px 28px; margin-top: 8px; font-size: 15px; }
.host dt { color: var(--soft); }
.host dd { font-variant-numeric: tabular-nums; }
.host b { font-weight: 600; overflow-wrap: anywhere; }
.orb { display: block; width: 100%; aspect-ratio: 1; }
#orb { width: min(100%, 400px); justify-self: start; margin-left: 8px; }
#cables { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; overflow: visible; }
#cables path { fill: none; stroke: var(--glow); stroke-linecap: round; opacity: .6; }
#cables .idle { stroke: var(--soft); opacity: .4; }
#cables circle { fill: var(--ink); }
#devices { list-style: none; padding: 0; display: grid; gap: 14px; position: relative; }
.device { background: var(--lift); border: 0; border-radius: 16px; padding: 14px 20px;
  display: flex; align-items: center; justify-content: space-between; gap: 12px; min-height: 76px; }
.device div { min-width: 0; }
.device b { display: block; font-weight: 600; overflow-wrap: anywhere; }
.device span { font-size: 14px; display: block; }
.device > span { margin-left: auto; text-align: right; }
.device .btn { flex: none; }
.device.slot { background: transparent; border: 1px dashed var(--rule); width: 100%; cursor: pointer; color: var(--soft);
  justify-content: flex-start; transition: color .25s, border-color .25s; }
.device.slot:hover { color: var(--ink); border-color: var(--glow); }

/* Lower half of Connect */
.pair { display: grid; grid-template-columns: minmax(0, 7fr) minmax(0, 5fr); gap: 80px; padding-top: 64px; }
.seg { display: flex; flex-wrap: wrap; gap: 8px; margin: 20px 0; }
.seg button { border: 0; background: var(--lift); border-radius: 999px; padding: 9px 20px; cursor: pointer; color: var(--soft); transition: background .25s, color .25s; }
.seg button:hover { color: var(--ink); }
.seg button[aria-pressed="true"] { background: var(--ink); color: var(--ground); }
#steps { list-style: none; padding: 0; margin-top: 24px; display: grid; gap: 20px; }
#steps p { display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; }
pre { font: 13px/1.7 var(--mono); background: var(--lift); border-radius: 12px; padding: 16px 20px; white-space: pre-wrap; overflow-wrap: anywhere; }
#links { list-style: none; padding: 0; margin-top: 12px; }
#links li { display: grid; grid-template-columns: 34px 1fr auto; gap: 16px; align-items: center; padding: 13px 0; border-bottom: 1px solid var(--rule); }
#links li:last-child { border: 0; }
#links small { display: block; font-size: 14px; color: var(--soft); }
#links svg { width: 34px; height: 10px; }

/* Train */
.stage { display: grid; grid-template-columns: minmax(0, 1fr) 250px; align-items: center; gap: 40px; min-height: 270px; }
.stage p { margin-top: 12px; min-height: 24px; }
progress { appearance: none; width: min(100%, 520px); height: 4px; border: 0; background: var(--rule); border-radius: 2px; overflow: hidden; display: block; margin-top: 24px; }
progress::-webkit-progress-bar { background: var(--rule); }
progress::-webkit-progress-value { background: var(--glow); transition: width .6s; }
progress::-moz-progress-bar { background: var(--glow); }
.train { display: grid; grid-template-columns: 260px minmax(0, 1fr); gap: 72px; align-items: start; margin-top: 32px; }
form { display: grid; gap: 18px; }
.figures { display: grid; grid-template-columns: repeat(4, auto); justify-content: space-between; gap: 16px 24px; margin-top: 24px; }
.figures dt { font-size: 14px; color: var(--soft); }
.figures dd { font-size: 24px; font-weight: 350; overflow-wrap: anywhere; font-variant-numeric: tabular-nums; }
.plot { position: relative; margin-top: 12px; }
#chart { display: block; width: 100%; height: 290px; }
#chart text { font: 13px var(--face); fill: var(--soft); font-variant-numeric: tabular-nums; }
#chart .grid { stroke: var(--rule); }
#chart .line { fill: none; stroke: var(--glow); stroke-width: 2; stroke-linejoin: round; stroke-linecap: round; }
#chart .area { fill: var(--glow); opacity: .1; }
#chart .hair { stroke: var(--soft); }
#chart circle { fill: var(--glow); stroke: var(--ground); stroke-width: 2; }
#tip { position: absolute; top: 0; pointer-events: none; background: var(--ink); color: var(--ground); border-radius: 10px; padding: 6px 14px; font-size: 14px; white-space: nowrap; }
#tip b { display: block; font-size: 17px; font-weight: 600; }
#problem { color: var(--bad); max-width: 60ch; }
.logs { margin-top: 64px; }
.logs .head { margin-bottom: 16px; }
#log { height: 320px; overflow-y: auto; background: var(--lift); border-radius: 16px; padding: 18px 24px;
  font: 13px/1.85 var(--mono); scrollbar-color: var(--rule) transparent; }
#log div { display: grid; grid-template-columns: 84px 1fr; gap: 12px; overflow-wrap: anywhere; }

@media (max-width: 1000px) {
  .wrap { padding: 0 20px; }
  .pair, .train { grid-template-columns: minmax(0, 1fr); gap: 48px; }
  #map { grid-template-columns: minmax(0, 1fr); }
  #orb { width: min(86%, 340px); justify-self: center; margin: 16px 0 0; }
  #devices { margin-left: 44px; gap: 38px; padding-top: 48px; }
  .stage { grid-template-columns: minmax(0, 1fr) minmax(0, 170px); gap: 16px; }
  .figures { grid-template-columns: 1fr 1fr; }
}
@media (max-width: 520px) { .name { display: none; } .stage { grid-template-columns: minmax(0, 1fr); } #orbTrain { width: 200px; justify-self: center; } }
::view-transition-old(root), ::view-transition-new(root) { animation-duration: .35s; }
@media (prefers-reduced-motion: reduce) { * { transition: none !important; } ::view-transition-group(*) { animation: none !important; } }
</style>
</head>
<body>
<header>
  <div class="wrap">
    <span class="name">Local ML Cluster</span>
    <nav aria-label="Pages">
      <a href="#connect" data-page="connect">Connect</a>
      <a href="#train" data-page="train">Train</a>
    </nav>
    <span id="offline" class="bad" role="status" hidden>Dashboard not responding</span>
  </div>
</header>

<main class="wrap">
  <section id="page-connect" aria-labelledby="connectTitle">
    <div id="map">
      <svg id="cables" aria-hidden="true"></svg>
      <div class="intro">
        <h1 id="connectTitle">One model, trained by all your computers</h1>
        <a class="btn main" href="#train">Choose model</a>
        <div class="host">
          <b id="hostName">—</b>
          <dl>
            <dt>CPU</dt><dd id="hostCpu">—</dd>
            <dt>RAM</dt><dd id="hostRam">—</dd>
            <dt>GPU</dt><dd id="hostGpu">—</dd>
            <dt>Free disk</dt><dd id="hostDisk">—</dd>
          </dl>
        </div>
      </div>
      <canvas id="orb" class="orb" aria-hidden="true"></canvas>
      <ul id="devices" aria-label="Connected devices"></ul>
    </div>

    <div class="pair">
      <section id="add" aria-labelledby="addTitle">
        <h2 id="addTitle">Add a device</h2>
        <div class="seg" id="kinds" role="group" aria-label="Device type">
          <button type="button" data-kind="laptop">Laptop</button>
          <button type="button" data-kind="pi">Raspberry Pi</button>
          <button type="button" data-kind="jetson">Jetson</button>
        </div>
        <label>Connect through<select id="via"></select></label>
        <ol id="steps"></ol>
      </section>
      <section aria-labelledby="linksTitle">
        <h2 id="linksTitle">Network links</h2>
        <ul id="links"></ul>
      </section>
    </div>
  </section>

  <section id="page-train" aria-labelledby="trainTitle" hidden>
    <div class="stage">
      <div>
        <h1 id="trainTitle">Not started</h1>
        <p id="stepCounter" class="soft"></p>
        <p id="problem" role="alert" hidden></p>
        <progress id="progBar" value="0" max="1" aria-label="Training progress"></progress>
      </div>
      <canvas id="orbTrain" class="orb" aria-hidden="true"></canvas>
    </div>

    <div class="train">
      <form id="trainForm">
        <label>Model
          <select id="modelSelect">
            <option value="mnist_cnn">MNIST CNN</option>
            <option value="fashion_mnist_cnn">Fashion-MNIST CNN</option>
            <option value="cifar10_convnet">CIFAR-10 ConvNet</option>
            <option value="tabular_mlp">Tabular MLP</option>
          </select>
        </label>
        <label>Epochs<input type="number" id="epochsInput" value="2" min="1" max="50" required></label>
        <label>Batch size per device<input type="number" id="batchInput" value="32" min="8" max="256" step="8" required></label>
        <button class="btn main" id="btnStartTrain">Start Training</button>
      </form>

      <div>
        <h2>Loss on synthetic data</h2>
        <div class="plot">
          <svg id="chart" tabindex="0" role="img" aria-label="Loss by step"></svg>
          <div id="tip" hidden></div>
        </div>
        <dl class="figures">
          <div><dt>Devices</dt><dd id="nodesDisplay">—</dd></div>
          <div><dt>Samples per second</dt><dd id="throughputDisplay">—</dd></div>
          <div><dt>Preflight</dt><dd id="preflightDisplay">—</dd></div>
          <div><dt>Checkpoint SHA-256</dt><dd id="shaDisplay">—</dd></div>
        </dl>
      </div>
    </div>

    <section class="logs" aria-labelledby="logTitle">
      <div class="head">
        <h2 id="logTitle">Logs</h2>
        <button type="button" class="btn small" id="copyLog">Copy logs</button>
      </div>
      <div id="log" tabindex="0" role="log" aria-labelledby="logTitle"></div>
    </section>
  </section>
</main>

<script>
const $ = id => document.getElementById(id);
const SVG = "http://www.w3.org/2000/svg";

/* Names reported by other devices are untrusted: only ever set them as text. */
function el(tag, props = {}, ...kids) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...kids);
  return node;
}
function svg(tag, attrs, text) {
  const node = document.createElementNS(SVG, tag);
  for (const k in attrs) node.setAttribute(k, attrs[k]);
  if (text !== undefined) node.textContent = text;
  return node;
}
async function getJson(path, options = {}) {
  const abort = new AbortController();
  const timer = setTimeout(() => abort.abort(), 8000);
  try {
    const res = await fetch(path, { signal: abort.signal, ...options });
    if (!res.ok) throw new Error(`The dashboard returned error ${res.status}`);
    return await res.json();
  } finally { clearTimeout(timer); }
}
async function copy(text, button) {
  const label = button.textContent;
  try {
    // The clipboard API is blocked on plain-HTTP network addresses
    if (navigator.clipboard && window.isSecureContext) await navigator.clipboard.writeText(text);
    else {
      const area = el("textarea", { value: text });
      document.body.append(area); area.select();
      const ok = document.execCommand("copy");
      area.remove();
      if (!ok) throw new Error();
    }
    button.textContent = "Copied";
  } catch { button.textContent = "Copy failed"; }
  setTimeout(() => { button.textContent = label; }, 1500);
}

/* Pages */
function showPage() {
  const page = location.hash === "#train" ? "train" : "connect";
  for (const name of ["connect", "train"]) $("page-" + name).hidden = name !== page;
  document.querySelectorAll("nav a").forEach(a => {
    if (a.dataset.page === page) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  });
  window.scrollTo(0, 0);
  if (page === "connect") drawCables(); else drawChart();
  if (still.matches) requestAnimationFrame(frame);
}
function changePage() {
  if (document.startViewTransition && !still.matches) document.startViewTransition(showPage); else showPage();
}

/* The model: a slowly turning network. It speeds up with every training step. */
const still = matchMedia("(prefers-reduced-motion: reduce)");
const NODES = Array.from({ length: 300 }, (_, i) => {
  const y = 1 - 2 * (i + 0.5) / 300, r = Math.sqrt(1 - y * y), a = i * Math.PI * (3 - Math.sqrt(5));
  return [Math.cos(a) * r, y, Math.sin(a) * r];
});
const EDGES = NODES.flatMap((p, i) => NODES
  .map((q, j) => [j, (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 + (p[2] - q[2]) ** 2])
  .filter(([j]) => j > i).sort((a, b) => a[1] - b[1]).slice(0, 3).map(([j]) => [i, j]));
let angle = 0.4, energy = 0, target = 0, clock = 0, lastFrame = 0;
const pulse = () => { target = 1; };

function drawOrb(canvas) {
  const size = canvas.clientWidth, scale = Math.min(devicePixelRatio || 1, 2);
  if (!size) return;
  if (canvas.width !== Math.round(size * scale)) canvas.width = canvas.height = Math.round(size * scale);
  const c = canvas.getContext("2d"), mid = size / 2, R = size * 0.4;
  c.setTransform(scale, 0, 0, scale, 0, 0);
  c.clearRect(0, 0, size, size);
  const cos = Math.cos(angle), sin = Math.sin(angle), tilt = 0.35;
  const pts = NODES.map(([x, y, z]) => {
    const wave = 1 + (0.012 + 0.02 * energy) * Math.sin(clock * 1.6 + y * 5);
    const x1 = (x * cos + z * sin) * wave, z1 = (z * cos - x * sin) * wave, y1 = y * wave;
    return [mid + x1 * R, mid + (y1 * Math.cos(tilt) - z1 * Math.sin(tilt)) * R, z1 * Math.cos(tilt) + y1 * Math.sin(tilt)];
  });
  c.strokeStyle = "#8DB2FF"; c.fillStyle = "#EDF2FF"; c.lineWidth = 1;
  // Lines in four depth bands: far ones fade into the ground
  for (let band = 0; band < 4; band++) {
    c.globalAlpha = 0.07 + band * 0.12 + energy * 0.08;
    c.beginPath();
    for (const [i, j] of EDGES) {
      const depth = (pts[i][2] + pts[j][2]) / 4 + 0.5;
      if (Math.max(0, Math.min(3, Math.floor(depth * 4))) !== band) continue;
      c.moveTo(pts[i][0], pts[i][1]); c.lineTo(pts[j][0], pts[j][1]);
    }
    c.stroke();
  }
  for (const [x, y, z] of pts) {
    const depth = Math.max(0, Math.min(1, (z + 1) / 2));
    c.globalAlpha = 0.12 + depth * 0.88;
    c.beginPath(); c.arc(x, y, 0.6 + depth * (1.5 + energy * 0.7), 0, 7); c.fill();
  }
  c.globalAlpha = 1;
}
/* Dots on a cable: data both ways while training, otherwise only the device checking in. */
function drawFlow() {
  const training = lastStatus && lastStatus.is_training;
  document.querySelectorAll("#cables g").forEach((g, n) => {
    const path = g.firstChild, length = path.getTotalLength();
    [...g.querySelectorAll("circle")].forEach((dot, i) => {
      const inward = i % 2 === 0, shown = training || i === 0;
      const t = (clock * (training ? 0.55 : 0.16) + i / 6 + n * 0.21) % 1;
      const p = path.getPointAtLength(length * (inward ? 1 - t : t));
      dot.setAttribute("cx", p.x); dot.setAttribute("cy", p.y);
      dot.setAttribute("opacity", shown ? Math.sin(Math.PI * t) : 0);
    });
  });
}
function frame(now) {
  const dt = Math.min((now - lastFrame) / 1000, 0.05); lastFrame = now;
  energy += (target - energy) * Math.min(1, dt * 5);
  target *= Math.exp(-dt * 0.9);
  clock += dt; angle += dt * (0.14 + 0.7 * energy);
  if ($("page-connect").hidden) drawOrb($("orbTrain")); else { drawOrb($("orb")); drawFlow(); }
  if (!still.matches) requestAnimationFrame(frame);
}
still.addEventListener("change", () => requestAnimationFrame(frame));

/* Links */
const LINKS = {
  usb4:     { label: "USB4",     width: 7, dash: "" },
  ethernet: { label: "Ethernet", width: 3, dash: "" },
  usb:      { label: "USB",      width: 3, dash: "12 8" },
  wifi:     { label: "Wi-Fi",    width: 3, dash: "0.1 9" },
  other:    { label: "Network",  width: 1.5, dash: "" },
};
function linkKind(port) {
  const c = port ? port.category : "";
  if (c.includes("Thunderbolt")) return "usb4";
  if (c.includes("USB")) return "usb";
  if (c.includes("Wi-Fi")) return "wifi";
  if (c.includes("Ethernet")) return "ethernet";
  return "other";
}
const subnet = ip => (ip || "").split(".").slice(0, 3).join(".");
let ports = [], workers = [];
const linkOf = ip => linkKind(ports.find(p => p.ip_address && subnet(p.ip_address) === subnet(ip)));

function renderLinks() {
  // "Local Area Connection* N" are Windows' internal Wi-Fi Direct adapters: noise unless active
  $("links").replaceChildren(...ports.filter(p => p.status === "CONNECTED" || !p.name.includes("*")).map(p => {
    const kind = LINKS[linkKind(p)], up = p.status === "CONNECTED";
    const sample = svg("svg", { "aria-hidden": "true" });
    sample.append(svg("line", { x1: 4, x2: 30, y1: 5, y2: 5, stroke: `var(--${up ? "glow" : "rule"})`,
      "stroke-width": kind.width, "stroke-dasharray": kind.dash, "stroke-linecap": "round" }));
    const state = p.is_training_ready ? p.ip_address : up ? "Needs an IP address" : "Unplugged";
    return el("li", {}, sample, el("div", {}, p.name, el("small", { textContent: kind.label })),
      el("span", { textContent: !up && linkKind(p) === "wifi" ? "Off" : state, className: p.is_training_ready ? "" : "soft" }));
  }));

  const ready = ports.filter(p => p.is_training_ready), via = $("via"), chosen = via.value;
  const signature = JSON.stringify(ready.map(p => [p.name, p.ip_address]));
  if (via.dataset.signature !== signature) {
    via.dataset.signature = signature;
    via.replaceChildren(...ready.map(p =>
      el("option", { value: p.ip_address, textContent: `${LINKS[linkKind(p)].label}, ${p.name}, ${p.ip_address}` })));
    const rank = ["usb4", "ethernet", "wifi", "usb", "other"];
    const here = ready.find(p => p.ip_address === location.hostname);
    const best = here || [...ready].sort((a, b) => rank.indexOf(linkKind(a)) - rank.indexOf(linkKind(b)))[0];
    via.value = ready.some(p => p.ip_address === chosen) ? chosen : best ? best.ip_address : "";
    renderSteps();
  }
}

/* Devices */
function deviceState(w) {
  const disk = w.telemetry && w.telemetry.disk_free_gb;
  if (!(disk > 0)) return { ok: false, text: "Worker not running" };
  const age = (Date.now() - Date.parse(w.last_heartbeat)) / 1000;
  if (age > 45) return { ok: false, text: "Not responding" };
  if (disk < 2) return { ok: false, text: "Needs 2 GB of free disk" };
  return { ok: true, text: "Ready" };
}
let deviceSignature = "";
function renderDevices() {
  const others = workers.filter(w => !w.worker_id.startsWith("coordinator-"));
  const signature = JSON.stringify(others.map(w => [w.worker_id, w.hostname, w.ip_address, linkOf(w.ip_address), deviceState(w).text]));
  if (signature === deviceSignature) return;   // keep keyboard focus while polling
  deviceSignature = signature;
  const items = others.map(w => {
    const state = deviceState(w);
    const li = el("li", { className: "device" },
      el("div", {}, el("b", { textContent: w.hostname }), el("span", { className: "soft", textContent: `${LINKS[linkOf(w.ip_address)].label}, ${w.ip_address}` })),
      el("span", { className: state.ok ? "good" : "bad", textContent: state.text }));
    if (!state.ok) li.append(el("button", { type: "button", className: "btn small", textContent: "Remove",
      ariaLabel: `Remove ${w.hostname}`, onclick: () => removeDevice(w) }));
    li.dataset.link = linkOf(w.ip_address);
    if (state.ok) li.dataset.ok = "1";
    return li;
  });
  const slot = el("button", { type: "button", className: "device slot", textContent: "Add a device", onclick: () => {
    $("add").scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
    $("kinds").querySelector("[aria-pressed=true]").focus({ preventScroll: true });
  } });
  const li = el("li", {}, slot); li.dataset.link = "slot";
  $("devices").replaceChildren(...items, li);
  drawCables();
}
async function removeDevice(w) {
  try { await getJson(`/v1/workers/${encodeURIComponent(w.worker_id)}/leave`, { method: "POST" }); } catch (e) { console.warn(e); }
  fetchWorkers();
}
function drawCables() {
  const box = $("map").getBoundingClientRect(), orb = $("orb").getBoundingClientRect();
  if (!box.width) return;
  const stacked = matchMedia("(max-width: 1000px)").matches, items = [...$("devices").children];
  const cx = orb.left + orb.width / 2 - box.left, cy = orb.top + orb.height / 2 - box.top, radius = orb.width * 0.42;
  $("cables").replaceChildren(...items.map((li, i) => {
    const r = li.getBoundingClientRect(), kind = LINKS[li.dataset.link];
    const x2 = r.left - box.left, y2 = r.top + r.height / 2 - box.top;
    let d;
    if (stacked) {
      const x1 = 34 - i * Math.min(9, 28 / items.length), top = cy + radius;
      d = `M${cx} ${top} C${cx} ${top + 50} ${x1} ${top - 10} ${x1} ${top + 60} V${y2 - 8} Q${x1} ${y2} ${x1 + 8} ${y2} H${x2}`;
    } else {
      const a = items.length > 1 ? (i / (items.length - 1) - 0.5) * 1.5 : 0;
      const x1 = cx + Math.cos(a) * radius, y1 = cy + Math.sin(a) * radius, mid = (x1 + x2) / 2;
      d = `M${x1} ${y1} C${mid} ${y1} ${mid} ${y2} ${x2} ${y2}`;
    }
    if (!kind) return svg("path", { d, class: "idle", "stroke-width": 1.5, "stroke-dasharray": "3 6" });
    const g = svg("g", {});
    g.append(svg("path", { d, "stroke-width": kind.width, "stroke-dasharray": kind.dash }));
    if (li.dataset.ok) for (let k = 0; k < 6; k++) g.append(svg("circle", { r: kind.width / 2 + 2, opacity: 0 }));
    return g;
  }));
}

/* Commands for a new device */
let kind = "laptop";
function renderSteps() {
  const ip = $("via").value;
  const extra = location.port && location.port !== "8000" ? ` --port ${location.port}` : "";
  const run = `-m p2p_ml_swarm.cluster_worker --coordinator ${ip}${extra}`;
  const packages = "psutil pyyaml tqdm boto3 safetensors";
  const venv = "python3 -m venv --system-site-packages ~/ml\n";
  const steps = {
    laptop: [["Install", `pip install "torch>=2.6.0" numpy ${packages}`], ["Join", `python ${run}`]],
    pi: [["Install", `${venv}~/ml/bin/pip install "torch>=2.6.0" --index-url https://download.pytorch.org/whl/cpu\n~/ml/bin/pip install numpy ${packages}`],
         ["Join", `~/ml/bin/python ${run}`]],
    jetson: [["Install", `${venv}~/ml/bin/pip install torch==2.8.0 --index-url https://pypi.jetson-ai-lab.io/jp6/cu126\n~/ml/bin/pip install "numpy<2" ${packages}`],
             ["Join", `~/ml/bin/python ${run}`]],
  }[kind];
  document.querySelectorAll("#kinds button").forEach(b => b.setAttribute("aria-pressed", b.dataset.kind === kind));
  $("steps").replaceChildren(...(ip ? steps : steps.slice(0, 1)).map(([title, command]) => {
    const button = el("button", { type: "button", className: "btn small", textContent: "Copy", ariaLabel: `Copy ${title.toLowerCase()} command` });
    button.onclick = () => copy(command, button);
    return el("li", {}, el("p", {}, `${title}, from the project folder`, button), el("pre", { textContent: command }));
  }));
}

/* Polling */
let misses = 0;
function reached(ok) { misses = ok ? 0 : misses + 1; $("offline").hidden = misses < 3; }
async function fetchHost() {
  try {
    const t = await getJson("/v1/telemetry");
    $("hostName").textContent = t.hostname;
    $("hostCpu").textContent = `${t.cpu_percent.toFixed(0)}% of ${t.cpu_count_logical} threads`;
    $("hostRam").textContent = `${t.ram_used_gb.toFixed(1)} of ${t.ram_total_gb.toFixed(1)} GB`;
    $("hostGpu").textContent = t.gpu_name || "None";
    $("hostDisk").textContent = `${t.disk_free_gb.toFixed(0)} GB`;
    reached(true);
  } catch { reached(false); }
}
async function fetchPorts() {
  try { ports = await getJson("/v1/ports"); renderLinks(); renderDevices(); } catch (e) { console.warn(e); }
}
async function fetchWorkers() {
  try { workers = await getJson("/v1/workers"); renderDevices(); } catch (e) { console.warn(e); }
}
function every(ms, task) { (async function loop() { await task(); setTimeout(loop, ms); })(); }

/* Training */
let logRun = null, logCount = 0, losses = [], starting = false;
function resetRun(id) { logRun = id; logCount = 0; losses = []; $("log").replaceChildren(); drawChart(); }

async function fetchLog() {
  const data = await getJson(`/v1/training/log?since=${logCount}&run_id=${encodeURIComponent(logRun || "")}`);
  if (data.run_id !== logRun) resetRun(data.run_id);
  if (!data.entries.length) return;
  const box = $("log"), pinned = box.scrollHeight - box.scrollTop - box.clientHeight < 40;
  for (const e of data.entries) {
    box.append(el("div", { className: e.level === "error" ? "bad" : "" },
      el("span", { className: "soft", textContent: new Date(e.time).toLocaleTimeString([], { hour12: false }) }),
      el("span", { textContent: e.message })));
    if (e.step) pulse();
    if (typeof e.loss === "number" && isFinite(e.loss)) losses.push({ step: e.step, loss: e.loss });
  }
  logCount += data.entries.length;
  if (pinned) box.scrollTop = box.scrollHeight;
  drawChart();
}
let lastStatus = null;
function renderStatus(s) {
  lastStatus = s;
  const busy = s.is_training;
  const title = busy ? "Training" : s.error ? "Failed" : s.is_completed ? "Finished" : "Not started";
  $("trainTitle").textContent = title;
  $("btnStartTrain").disabled = busy || starting;
  $("btnStartTrain").textContent = busy ? "Training..." : "Start Training";
  $("problem").hidden = !s.error;
  $("problem").textContent = s.error || "";
  $("progBar").value = s.total_steps ? s.current_step / s.total_steps : 0;
  $("stepCounter").textContent = s.total_steps
    ? `Step ${s.current_step} of ${s.total_steps}, epoch ${s.current_epoch} of ${s.total_epochs}` : "";
  $("nodesDisplay").textContent = s.current_step ? s.nodes : "—";
  $("throughputDisplay").textContent = typeof s.throughput === "number" ? s.throughput.toFixed(0) : "—";
  const pre = s.preflight ? s.preflight.status : "NOT_RUN";
  $("preflightDisplay").textContent = { PASSED: "Passed", FAILED: "Failed" }[pre] || "—";
  $("preflightDisplay").className = { PASSED: "good", FAILED: "bad" }[pre] || "";
  $("shaDisplay").textContent = s.checkpoint_sha ? s.checkpoint_sha.slice(0, 12) : "—";
  $("shaDisplay").title = s.checkpoint_sha || "";
}
async function fetchTraining() {
  try { renderStatus(await getJson("/v1/training/status")); await fetchLog(); } catch (e) { console.warn(e); }
}
$("trainForm").onsubmit = async event => {
  event.preventDefault();
  if (starting) return;
  starting = true; $("btnStartTrain").disabled = true;
  let failure = null;
  try {
    await getJson("/v1/training/start", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: $("modelSelect").value, epochs: +$("epochsInput").value, batch_size: +$("batchInput").value }) });
  } catch (e) { failure = e; }
  starting = false;
  await fetchTraining();
  if (failure) {
    $("btnStartTrain").disabled = false;
    $("problem").hidden = false;
    $("problem").textContent = `Training did not start. ${failure.message}`;
  }
};
$("copyLog").onclick = () => copy([...$("log").children].map(d => [...d.children].map(c => c.textContent).join("  ")).join("\n"), $("copyLog"));

/* Loss chart */
let plot = null, focusIndex = null;
function drawChart() {
  const chart = $("chart"), W = chart.clientWidth, H = 290;
  if (!W) return;
  const L = 48, R = 58, T = 14, B = 30, out = [];
  const values = losses.map(p => p.loss);
  let lo = values.length ? Math.min(...values) : 0, hi = values.length ? Math.max(...values) : 1;
  const pad = (hi - lo) * 0.08 || Math.abs(hi) * 0.05 || 0.5;
  if (values.length) { lo -= pad; hi += pad; }
  const last = losses.length ? Math.max(lastStatus && lastStatus.total_steps || 0, losses[losses.length - 1].step) : 1;
  const x = s => L + (last > 1 ? (s - 1) / (last - 1) : 0) * (W - L - R);
  const y = v => T + (hi - v) / (hi - lo) * (H - T - B);
  for (let i = 0; i < 4; i++) {
    const v = lo + (hi - lo) * i / 3;
    out.push(svg("line", { class: "grid", x1: L, x2: W - R, y1: y(v), y2: y(v) }));
    if (values.length) out.push(svg("text", { x: L - 8, y: y(v) + 4, "text-anchor": "end" }, v.toFixed(2)));
  }
  if (losses.length) {
    out.push(svg("text", { x: L, y: H - 8 }, "Step 1"));
    if (last > 1) out.push(svg("text", { x: W - R, y: H - 8, "text-anchor": "end" }, last));
    out.push(svg("path", { class: "area", d: `M${x(losses[0].step)} ${H - B}` + losses.map(p => `L${x(p.step)} ${y(p.loss)}`).join("") + `L${x(losses[losses.length - 1].step)} ${H - B}Z` }));
    out.push(svg("path", { class: "line", d: losses.map((p, i) => `${i ? "L" : "M"}${x(p.step)} ${y(p.loss)}`).join("") }));
    const end = losses[losses.length - 1];
    out.push(svg("circle", { cx: x(end.step), cy: y(end.loss), r: 5 }));
    out.push(svg("text", { x: x(end.step) + 10, y: y(end.loss) + 4, style: "fill:var(--ink)" }, end.loss.toFixed(4)));
    chart.setAttribute("aria-label", `Loss by step. Step ${end.step}, loss ${end.loss.toFixed(4)}`);
  }
  plot = { x, y, W };
  chart.replaceChildren(...out);
  if (focusIndex !== null) showPoint(focusIndex);
}
function showPoint(i) {
  document.querySelectorAll("#chart .hover").forEach(n => n.remove());
  if (i === null || !losses.length) { focusIndex = null; $("tip").hidden = true; return; }
  focusIndex = Math.max(0, Math.min(i, losses.length - 1));
  const p = losses[focusIndex], px = plot.x(p.step), tip = $("tip");
  $("chart").append(svg("line", { class: "hair hover", x1: px, x2: px, y1: 14, y2: 260 }),
    svg("circle", { class: "hover", cx: px, cy: plot.y(p.loss), r: 5 }));
  tip.replaceChildren(el("b", { textContent: p.loss.toFixed(4) }), `Step ${p.step}`);
  tip.hidden = false;
  tip.style.left = Math.min(px + 12, plot.W - tip.offsetWidth) + "px";
}
$("chart").onpointermove = event => {
  if (!losses.length) return;
  const px = event.clientX - $("chart").getBoundingClientRect().left;
  let best = 0;
  losses.forEach((p, i) => { if (Math.abs(plot.x(p.step) - px) < Math.abs(plot.x(losses[best].step) - px)) best = i; });
  showPoint(best);
};
$("chart").onpointerleave = $("chart").onblur = () => showPoint(null);
$("chart").onfocus = () => { if (focusIndex === null) showPoint(losses.length - 1); };
$("chart").onkeydown = event => {
  const move = { ArrowLeft: -1, ArrowRight: 1 }[event.key];
  if (move) { event.preventDefault(); showPoint((focusIndex ?? losses.length - 1) + move); }
};

/* Start */
$("kinds").onclick = event => { if (event.target.dataset.kind) { kind = event.target.dataset.kind; renderSteps(); } };
$("via").onchange = renderSteps;
window.addEventListener("hashchange", changePage);
new ResizeObserver(() => { drawCables(); drawChart(); }).observe(document.querySelector("main"));
renderSteps();
showPage();
requestAnimationFrame(frame);
every(3000, fetchHost);
every(3000, fetchPorts);
every(3000, fetchWorkers);
every(800, fetchTraining);
</script>
</body>
</html>
"""
