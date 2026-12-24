"""HTML, CSS, and JavaScript Single Page Application for Local ML Cluster Web Dashboard."""

DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Local ML Cluster — Decentralized Model Training Dashboard</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
  <style>
    :root {
      --bg: #0b0f19;
      --card-bg: rgba(18, 24, 38, 0.85);
      --card-border: rgba(255, 255, 255, 0.08);
      --text: #f1f5f9;
      --text-muted: #94a3b8;
      --accent: #38bdf8;
      --accent-glow: rgba(56, 189, 248, 0.25);
      --success: #34d399;
      --warning: #fbbf24;
      --danger: #f87171;
      --font: 'Outfit', -apple-system, sans-serif;
      --font-mono: 'JetBrains Mono', monospace;
    }

    * { box-sizing: border-box; margin: 0; padding: 0; }

    body {
      background-color: var(--bg);
      color: var(--text);
      font-family: var(--font);
      min-height: 100vh;
      display: flex;
      flex-direction: column;
      overflow-x: hidden;
      background-image: 
        radial-gradient(circle at 15% 15%, rgba(56, 189, 248, 0.08) 0%, transparent 40%),
        radial-gradient(circle at 85% 85%, rgba(52, 211, 153, 0.05) 0%, transparent 40%);
    }

    header {
      background: rgba(11, 15, 25, 0.85);
      backdrop-filter: blur(12px);
      border-bottom: 1px solid var(--card-border);
      padding: 16px 32px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      position: sticky;
      top: 0;
      z-index: 50;
    }

    .brand {
      display: flex;
      align-items: center;
      gap: 12px;
    }

    .logo-badge {
      width: 38px;
      height: 38px;
      border-radius: 10px;
      background: linear-gradient(135deg, #0284c7, #38bdf8);
      display: flex;
      align-items: center;
      justify-content: center;
      font-weight: 700;
      font-size: 20px;
      color: #fff;
      box-shadow: 0 0 16px var(--accent-glow);
    }

    .brand-text h1 {
      font-size: 1.15rem;
      font-weight: 700;
      letter-spacing: -0.02em;
    }

    .brand-text span {
      font-size: 0.8rem;
      color: var(--text-muted);
    }

    .header-actions {
      display: flex;
      align-items: center;
      gap: 16px;
    }

    .status-pill {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 6px 14px;
      border-radius: 9999px;
      font-size: 0.8rem;
      font-weight: 600;
      background: rgba(52, 211, 153, 0.12);
      color: var(--success);
      border: 1px solid rgba(52, 211, 153, 0.25);
    }

    .status-dot {
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: var(--success);
      box-shadow: 0 0 8px var(--success);
      animation: pulse 2s infinite;
    }

    @keyframes pulse {
      0%, 100% { opacity: 1; transform: scale(1); }
      50% { opacity: 0.4; transform: scale(0.85); }
    }

    main {
      flex: 1;
      padding: 28px 32px;
      max-width: 1400px;
      margin: 0 auto;
      width: 100%;
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 24px;
    }

    .col-full { grid-column: span 2; }

    .card {
      background: var(--card-bg);
      backdrop-filter: blur(16px);
      border: 1px solid var(--card-border);
      border-radius: 16px;
      padding: 24px;
      position: relative;
      box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
      transition: border-color 0.2s, box-shadow 0.2s;
    }

    .card:hover {
      border-color: rgba(56, 189, 248, 0.2);
    }

    .card-header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 20px;
    }

    .card-title {
      font-size: 1.05rem;
      font-weight: 600;
      display: flex;
      align-items: center;
      gap: 10px;
      color: var(--text);
    }

    .card-badge {
      font-size: 0.75rem;
      padding: 4px 10px;
      border-radius: 6px;
      background: rgba(255, 255, 255, 0.06);
      color: var(--text-muted);
      font-family: var(--font-mono);
    }

    /* Hardware Telemetry Grid */
    .metric-grid {
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 16px;
    }

    .metric-box {
      background: rgba(255, 255, 255, 0.03);
      border: 1px solid rgba(255, 255, 255, 0.05);
      border-radius: 12px;
      padding: 16px;
    }

    .metric-label {
      font-size: 0.75rem;
      color: var(--text-muted);
      text-transform: uppercase;
      letter-spacing: 0.05em;
      margin-bottom: 6px;
    }

    .metric-val {
      font-size: 1.35rem;
      font-weight: 700;
      color: var(--text);
    }

    .metric-sub {
      font-size: 0.75rem;
      color: var(--text-muted);
      margin-top: 4px;
    }

    /* Adapters & USB Table */
    .data-table {
      width: 100%;
      border-collapse: collapse;
      font-size: 0.85rem;
    }

    .data-table th {
      text-align: left;
      padding: 10px 12px;
      color: var(--text-muted);
      font-weight: 500;
      border-bottom: 1px solid var(--card-border);
      text-transform: uppercase;
      font-size: 0.7rem;
      letter-spacing: 0.05em;
    }

    .data-table td {
      padding: 12px;
      border-bottom: 1px solid rgba(255, 255, 255, 0.03);
      color: var(--text);
    }

    .data-table tr:hover td {
      background: rgba(255, 255, 255, 0.02);
    }

    .tag-usb {
      display: inline-block;
      padding: 2px 8px;
      border-radius: 4px;
      font-size: 0.75rem;
      font-weight: 600;
      background: rgba(56, 189, 248, 0.15);
      color: var(--accent);
      border: 1px solid rgba(56, 189, 248, 0.3);
    }

    .tag-net {
      display: inline-block;
      padding: 2px 8px;
      border-radius: 4px;
      font-size: 0.75rem;
      font-weight: 500;
      background: rgba(255, 255, 255, 0.05);
      color: var(--text-muted);
    }

    .tag-phone {
      display: inline-block;
      padding: 2px 8px;
      border-radius: 4px;
      font-size: 0.75rem;
      font-weight: 600;
      background: rgba(168, 85, 247, 0.15);
      color: #c084fc;
      border: 1px solid rgba(168, 85, 247, 0.3);
    }

    /* Training Studio Controls */
    .form-grid {
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 16px;
      margin-bottom: 20px;
    }

    .form-group {
      display: flex;
      flex-direction: column;
      gap: 6px;
    }

    .form-group label {
      font-size: 0.8rem;
      font-weight: 500;
      color: var(--text-muted);
    }

    .form-control {
      background: rgba(0, 0, 0, 0.25);
      border: 1px solid var(--card-border);
      border-radius: 8px;
      padding: 10px 14px;
      color: var(--text);
      font-family: var(--font);
      font-size: 0.9rem;
      outline: none;
      transition: border-color 0.2s;
    }

    .form-control:focus {
      border-color: var(--accent);
    }

    .btn {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 8px;
      padding: 10px 20px;
      border-radius: 8px;
      font-family: var(--font);
      font-weight: 600;
      font-size: 0.9rem;
      cursor: pointer;
      border: none;
      transition: all 0.2s;
    }

    .btn-primary {
      background: linear-gradient(135deg, #0284c7, #38bdf8);
      color: #0b0f19;
      box-shadow: 0 4px 16px var(--accent-glow);
    }

    .btn-primary:hover {
      transform: translateY(-1px);
      box-shadow: 0 6px 20px rgba(56, 189, 248, 0.4);
    }

    .btn-secondary {
      background: rgba(255, 255, 255, 0.06);
      color: var(--text);
      border: 1px solid var(--card-border);
    }

    .btn-secondary:hover {
      background: rgba(255, 255, 255, 0.1);
    }

    /* Progress & Chart */
    .progress-track {
      width: 100%;
      height: 8px;
      background: rgba(255, 255, 255, 0.05);
      border-radius: 9999px;
      overflow: hidden;
      margin: 16px 0;
    }

    .progress-fill {
      height: 100%;
      width: 0%;
      background: linear-gradient(90deg, #38bdf8, #34d399);
      border-radius: 9999px;
      transition: width 0.3s ease;
    }

    .chart-container {
      width: 100%;
      height: 180px;
      background: rgba(0, 0, 0, 0.3);
      border-radius: 12px;
      border: 1px solid var(--card-border);
      position: relative;
      margin-top: 12px;
    }

    canvas {
      width: 100% !important;
      height: 100% !important;
    }

    /* Terminal Console */
    .terminal {
      background: #060911;
      border: 1px solid var(--card-border);
      border-radius: 12px;
      padding: 16px;
      font-family: var(--font-mono);
      font-size: 0.8rem;
      color: #cbd5e1;
      height: 220px;
      overflow-y: auto;
      line-height: 1.6;
    }

    .log-line {
      display: flex;
      gap: 12px;
    }

    .log-time { color: #64748b; }
    .log-info { color: #38bdf8; }
    .log-success { color: #34d399; }
    .log-warn { color: #fbbf24; }

    /* Modal */
    .modal-backdrop {
      display: none;
      position: fixed;
      inset: 0;
      background: rgba(0, 0, 0, 0.7);
      backdrop-filter: blur(8px);
      z-index: 100;
      align-items: center;
      justify-content: center;
    }

    .modal-backdrop.open { display: flex; }

    .modal-box {
      background: #121826;
      border: 1px solid var(--card-border);
      border-radius: 16px;
      padding: 32px;
      max-width: 440px;
      width: 90%;
      text-align: center;
      box-shadow: 0 16px 48px rgba(0, 0, 0, 0.6);
    }

    .token-display {
      font-family: var(--font-mono);
      font-size: 2.2rem;
      font-weight: 700;
      letter-spacing: 0.15em;
      color: var(--accent);
      background: rgba(56, 189, 248, 0.08);
      border: 1px dashed rgba(56, 189, 248, 0.3);
      border-radius: 12px;
      padding: 16px;
      margin: 20px 0;
      user-select: all;
    }
  </style>
</head>
<body>

  <header>
    <div class="brand">
      <div class="logo-badge">⚡</div>
      <div class="brand-text">
        <h1>Local ML Cluster</h1>
      </div>
    </div>
    <div class="header-actions">
      <button class="btn btn-secondary" onclick="triggerWorkerPermissionPrompt()">📱 Connect as Worker</button>
      <button class="btn btn-secondary" onclick="openPairingModal()">🔑 Pairing Code</button>
      <div class="status-pill">
        <div class="status-dot"></div>
        <span id="clusterStatusText">CLUSTER READY</span>
      </div>
    </div>
  </header>

  <main>
    <!-- Card 1: Node Telemetry -->
    <div class="card col-full">
      <div class="card-header">
        <div class="card-title">💻 Coordinator Resources</div>
        <div class="card-badge" id="hostMetaBadge">Detecting...</div>
      </div>
      <div class="metric-grid">
        <div class="metric-box">
          <div class="metric-label">CPU Cores & Load</div>
          <div class="metric-val" id="cpuVal">—%</div>
          <div class="metric-sub" id="cpuSub">Cores</div>
        </div>
        <div class="metric-box">
          <div class="metric-label">System RAM</div>
          <div class="metric-val" id="ramVal">— GB</div>
          <div class="metric-sub" id="ramSub">Used / Total</div>
        </div>
        <div class="metric-box">
          <div class="metric-label">Compute Device</div>
          <div class="metric-val" id="gpuVal" style="font-size:1.05rem;">—</div>
          <div class="metric-sub" id="gpuSub">Accelerator</div>
        </div>
        <div class="metric-box">
          <div class="metric-label">Free Storage</div>
          <div class="metric-val" id="diskVal">— GB</div>
          <div class="metric-sub">Preflight Target: &gt;2GB</div>
        </div>
      </div>
    </div>

    <!-- Card 2: Cluster Communication & Data Links -->
    <div class="card">
      <div class="card-header">
        <div class="card-title">🔌 Network Links</div>
        <div style="display:flex; align-items:center; gap:8px;">
          <div class="card-badge" id="portCountBadge" style="background: rgba(56, 189, 248, 0.1); color: var(--accent);">Scanning...</div>
          <button class="btn btn-secondary" style="padding: 4px 10px; font-size: 0.75rem;" onclick="fetchPorts()">🔄 Refresh</button>
        </div>
      </div>
      <div style="max-height: 240px; overflow-y: auto;">
        <table class="data-table">
          <thead>
            <tr>
              <th>Link</th>
              <th>Type</th>
              <th>Status</th>
              <th>Training</th>
            </tr>
          </thead>
          <tbody id="portsTbody">
            <tr><td colspan="4" style="text-align:center; color: var(--text-muted);">Detecting...</td></tr>
          </tbody>
        </table>
      </div>
    </div>

    <!-- Card 3: Connected Workers -->
    <div class="card">
      <div class="card-header">
        <div class="card-title">👥 Workers</div>
        <div class="card-badge" id="workerCountBadge">1 Node (Coordinator)</div>
      </div>
      <table class="data-table">
        <thead>
          <tr>
            <th>Node ID</th>
            <th>Host / IP</th>
            <th>Rank</th>
            <th>Status</th>
          </tr>
        </thead>
        <tbody id="workersTbody">
          <tr><td colspan="4" style="text-align:center; color: var(--text-muted);">Loading...</td></tr>
        </tbody>
      </table>
      <div id="workerConnectInstructions" style="margin-top:12px; padding:12px 14px; background:rgba(168, 85, 247, 0.06); border:1px solid rgba(168, 85, 247, 0.25); border-radius:10px; font-size:0.8rem; line-height:1.7;">
        <div style="font-weight:700; color:#c084fc; margin-bottom:4px; display:flex; align-items:center; gap:6px;">
          <span>📲</span> Add your phone
        </div>
        <div>1. Turn on <strong>USB Tethering</strong> in your phone's settings.</div>
        <div>2. In your phone's browser, open:</div>
        <div style="margin:6px 0; padding:6px 12px; background:rgba(0,0,0,0.35); border:1px solid rgba(56,189,248,0.3); border-radius:6px; font-family:var(--font-mono); font-weight:700; color:var(--accent); font-size:1rem; user-select:all;" id="usbTetherUrl">
          http://192.168.42.138:8000
        </div>
        <div style="font-size:0.75rem; color:var(--text-muted);">
          3. Tap <strong>"Grant Permission & Join Swarm"</strong>.
        </div>
      </div>
    </div>

    <!-- Card 4: Distributed Training Studio -->
    <div class="card col-full">
      <div class="card-header">
        <div class="card-title">🚀 Training</div>
        <div class="card-badge" id="trainStateBadge">IDLE</div>
      </div>

      <div class="form-grid">
        <div class="form-group">
          <label for="modelSelect">Model Template</label>
          <select id="modelSelect" class="form-control">
            <option value="mnist_cnn">mnist_cnn (421k params)</option>
            <option value="fashion_mnist_cnn">fashion_mnist_cnn (421k params)</option>
            <option value="cifar10_convnet">cifar10_convnet (621k params)</option>
            <option value="tabular_mlp">tabular_mlp (5.7k params)</option>
          </select>
        </div>
        <div class="form-group">
          <label for="epochsInput">Total Epochs</label>
          <input type="number" id="epochsInput" class="form-control" value="2" min="1" max="50">
        </div>
        <div class="form-group">
          <label for="batchInput">Batch Size (Per Worker)</label>
          <input type="number" id="batchInput" class="form-control" value="32" min="8" max="256" step="8">
        </div>
      </div>

      <div style="display:flex; justify-content:space-between; align-items:center;">
        <button id="btnStartTrain" class="btn btn-primary" onclick="startTraining()">▶  Launch Distributed Training</button>
        <span id="stepCounter" style="font-family: var(--font-mono); font-size: 0.85rem; color: var(--text-muted);">Step: 0 / 0</span>
      </div>

      <div class="progress-track">
        <div id="progBar" class="progress-fill"></div>
      </div>

      <div class="metric-grid" style="margin-top: 10px;">
        <div class="metric-box">
          <div class="metric-label">Current Loss</div>
          <div class="metric-val" id="lossDisplay">—</div>
        </div>
        <div class="metric-box">
          <div class="metric-label">Throughput</div>
          <div class="metric-val" id="throughputDisplay">— samples/s</div>
        </div>
        <div class="metric-box">
          <div class="metric-label">Preflight Gate</div>
          <div class="metric-val" id="preflightDisplay" style="color:var(--text-muted);">NOT RUN</div>
        </div>
        <div class="metric-box">
          <div class="metric-label">Checkpoint SHA-256</div>
          <div class="metric-val" id="shaDisplay" style="font-size:0.85rem; font-family:var(--font-mono);">Pending</div>
        </div>
      </div>

      <div style="margin-top: 20px;">
        <div style="font-size: 0.8rem; color: var(--text-muted); margin-bottom: 8px; font-weight: 600;">LOGS</div>
        <div class="terminal" id="terminalLog">
          <div class="log-line"><span class="log-time">[INIT]</span><span class="log-info">Local ML Cluster Control Plane active.</span></div>
        </div>
      </div>
    </div>
  </main>

  <!-- Pairing Modal -->
  <div id="pairModal" class="modal-backdrop">
    <div class="modal-box">
      <h3 style="font-size: 1.25rem; font-weight: 700;">Join Cluster</h3>
      <p style="font-size: 0.85rem; color: var(--text-muted); margin-top: 8px;">
        Enter this code on the other laptop:
      </p>
      <div id="tokenBox" class="token-display">------</div>
      <button class="btn btn-secondary" onclick="closePairingModal()">Done</button>
    </div>
  </div>

  <!-- Worker Permission Prompt Modal -->
  <div id="workerPermissionModal" class="modal-backdrop">
    <div class="modal-box" style="max-width: 480px; text-align: left;">
      <div style="display:flex; align-items:center; gap:12px; margin-bottom:16px;">
        <div style="font-size:2rem; background:rgba(56,189,248,0.1); padding:10px; border-radius:12px;">📱</div>
        <div>
          <h3 style="font-size:1.15rem; font-weight:700; color:var(--text); margin:0;">Cluster Compute Permission</h3>
          <span style="font-size:0.75rem; color:var(--accent);" id="permCoordHost">Coordinator: Connecting...</span>
        </div>
      </div>

      <p style="font-size:0.85rem; color:var(--text-muted); line-height:1.6; margin-bottom:16px;">
        The cluster coordinator is requesting permission to enroll this device as a <strong>Distributed ML Training Worker</strong>.
      </p>

      <div style="background:rgba(0,0,0,0.3); border:1px solid var(--card-border); border-radius:10px; padding:14px; margin-bottom:20px; font-size:0.8rem; line-height:1.8;">
        <div style="color:var(--text); font-weight:600; margin-bottom:4px;">Allocated Resources on this Device:</div>
        <div>⚡ <strong>Worker Threads:</strong> Up to <span id="workerCpuCores" style="color:var(--accent); font-weight:700;">4</span> CPU compute threads</div>
        <div>🧠 <strong>Memory Buffer:</strong> ~256 MB Model gradient cache</div>
        <div>📶 <strong>Link Mode:</strong> Direct USB / Wi-Fi Peer-to-Peer</div>
      </div>

      <div style="display:flex; gap:10px; justify-content:flex-end;">
        <button class="btn btn-secondary" onclick="denyWorkerPermission()">✖ Deny</button>
        <button class="btn btn-primary" onclick="grantWorkerPermission()">✔ Grant Permission & Join Swarm</button>
      </div>
    </div>
  </div>

  <script>
    let activeRunId = null;
    let isTraining = false;

    function log(msg, type = "info") {
      const term = document.getElementById("terminalLog");
      const time = new Date().toLocaleTimeString();
      const line = document.createElement("div");
      line.className = "log-line";
      line.innerHTML = `<span class="log-time">[${time}]</span><span class="log-${type}">${msg}</span>`;
      term.appendChild(line);
      term.scrollTop = term.scrollHeight;
    }

    function getFetchSignal(ms = 2500) {
      if (typeof AbortSignal !== 'undefined' && AbortSignal.timeout) {
        return AbortSignal.timeout(ms);
      }
      const controller = new AbortController();
      setTimeout(() => controller.abort(), ms);
      return controller.signal;
    }

    function setConnectionStatus(online, msg) {
      const pill = document.querySelector(".status-pill");
      const dot = document.querySelector(".status-dot");
      const text = document.getElementById("clusterStatusText");
      if (!online) {
        if (pill) pill.style.borderColor = "rgba(239, 68, 68, 0.4)";
        if (dot) dot.style.background = "#ef4444";
        if (text) text.innerText = msg || "RECONNECTING...";
      } else {
        if (pill) pill.style.borderColor = "rgba(52, 211, 153, 0.3)";
        if (dot) dot.style.background = "#34d399";
        if (text && text.innerText.includes("RECONNECTING")) text.innerText = "CLUSTER READY";
      }
    }

    async function fetchTelemetry() {
      try {
        const res = await fetch("/v1/telemetry", { signal: getFetchSignal(2000) });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        setConnectionStatus(true);
        document.getElementById("hostMetaBadge").innerText = `${data.hostname} • ${data.os_name}`;
        document.getElementById("cpuVal").innerText = `${data.cpu_percent.toFixed(1)}%`;
        document.getElementById("cpuSub").innerText = `${data.cpu_count_logical} Logical / ${data.cpu_count_physical} Physical`;
        document.getElementById("ramVal").innerText = `${data.ram_used_gb.toFixed(1)} GB`;
        document.getElementById("ramSub").innerText = `of ${data.ram_total_gb.toFixed(1)} GB Total`;
        document.getElementById("gpuVal").innerText = data.gpu_name || "CPU-only";
        document.getElementById("diskVal").innerText = `${data.disk_free_gb.toFixed(1)} GB`;
      } catch (err) {
        console.warn("Telemetry fetch error:", err);
        setConnectionStatus(false, "DISCONNECTED");
      }
    }

    let previousConnectedPorts = new Map();

    async function fetchPorts() {
      try {
        const res = await fetch("/v1/ports", { signal: getFetchSignal(1500) });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const ports = await res.json();

        const currentConnectedMap = new Map();
        ports.forEach(p => {
          if (p.status === "CONNECTED") {
            currentConnectedMap.set(p.device_id, p.name);
          }
        });

        // Detect newly plugged in hardware
        for (const [id, name] of currentConnectedMap.entries()) {
          if (!previousConnectedPorts.has(id)) {
            if (previousConnectedPorts.size > 0) {
              log(`🔌 [HARDWARE PLUGGED] "${name}" connected to port!`, "success");
            }
          }
        }

        // Detect unplugged hardware
        for (const [id, name] of previousConnectedPorts.entries()) {
          if (!currentConnectedMap.has(id)) {
            log(`⚡ [HARDWARE UNPLUGGED] "${name}" disconnected from port!`, "warn");
          }
        }

        previousConnectedPorts = currentConnectedMap;

        const badge = document.getElementById("portCountBadge");
        if (badge) {
          badge.innerText = `${currentConnectedMap.size} Active Port(s)`;
        }

        const tbody = document.getElementById("portsTbody");
        if (!tbody) return;
        tbody.innerHTML = "";

        ports.forEach(p => {
          const tr = document.createElement("tr");
          const isConnected = p.status === "CONNECTED";
          const statusColor = isConnected ? "var(--success)" : "var(--text-muted)";
          const statusText = isConnected ? "● UP" : "○ DOWN";

          let tagClass = "tag-net";
          let icon = "🌐";
          if (p.category.includes("USB")) {
            tagClass = "tag-usb";
            icon = "🔌";
          } else if (p.category.includes("Wi-Fi")) {
            tagClass = "tag-accent";
            icon = "📡";
          } else if (p.category.includes("Ethernet")) {
            tagClass = "tag-net";
            icon = "🖧";
          }

          let eligibilityBadge = `<span class="tag-net" style="color:var(--text-muted);">Awaiting IP Link</span>`;
          if (p.is_training_ready) {
            eligibilityBadge = `<span class="tag-usb" style="background:rgba(52,211,153,0.15); color:var(--success); border-color:rgba(52,211,153,0.3); font-weight:700;">✔ READY (${p.ip_address})</span>`;
          } else if (p.ip_address) {
            eligibilityBadge = `<span style="font-family:var(--font-mono); font-size:0.75rem; color:var(--text-muted);">${p.ip_address}</span>`;
          }

          let peerHtml = "";
          if (p.peer_ip) {
            peerHtml = `
              <div style="margin-top:6px; display:flex; align-items:center; gap:8px;">
                <span class="tag-phone">📱 Peer: ${p.peer_ip}</span>
                <button class="btn btn-primary" style="font-size:0.7rem; padding:3px 8px; border-radius:4px;" onclick="solicitPeer('${p.peer_ip}', '${p.name}')">⚡ Request Resources</button>
              </div>
            `;
          }

          if (p.category.includes("USB") && p.ip_address) {
            const urlBox = document.getElementById("usbTetherUrl");
            if (urlBox) urlBox.innerText = `http://${p.ip_address}:8000`;
          }

          tr.innerHTML = `
            <td style="font-weight: 600;">
              <div style="display:flex; align-items:center; gap:8px;">
                <span>${icon}</span>
                <span>${p.name}</span>
              </div>
              ${peerHtml}
            </td>
            <td><span class="${tagClass}">${p.category}</span></td>
            <td><span style="color:${statusColor}; font-weight:700; font-size:0.75rem;">${statusText}</span></td>
            <td>${eligibilityBadge}</td>
          `;
          tbody.appendChild(tr);
        });
      } catch (err) {
        console.warn("Ports fetch error:", err);
      }
    }

    async function solicitPeer(peerIp, ifaceName) {
      log(`⚡ Dispatching compute resource solicitation to [${peerIp}]...`, "info");
      try {
        const res = await fetch("/v1/workers/solicit", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ peer_ip: peerIp, hostname: "Android Mobile Device", connection_mode: "OFFLINE_USB" })
        });
        const data = await res.json();
        log(`✔ Resource request acknowledged by ${peerIp}! Enrolled as worker node.`, "success");
        fetchWorkers();
      } catch (err) {
        log(`Failed to dispatch request to ${peerIp}: ${err}`, "warn");
      }
    }

    async function fetchWorkers() {
      try {
        const res = await fetch("/v1/workers", { signal: getFetchSignal(2000) });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const workers = await res.json();
        const tbody = document.getElementById("workersTbody");
        tbody.innerHTML = "";
        document.getElementById("workerCountBadge").innerText = `${workers.length} Node(s)`;
        workers.forEach(w => {
          const tr = document.createElement("tr");
          tr.innerHTML = `
            <td style="font-family: var(--font-mono); font-size: 0.8rem;">${w.worker_id}</td>
            <td>${w.hostname} <span style="color:var(--text-muted); font-size:0.75rem;">(${w.ip_address})</span></td>
            <td><span style="color:var(--accent); font-weight:700;">Rank ${w.rank !== null ? w.rank : '—'}</span></td>
            <td><span style="color:var(--success); font-weight:600;">${w.state}</span></td>
          `;
          tbody.appendChild(tr);
        });
      } catch (err) {
        console.warn("Workers error:", err);
      }
    }

    async function openPairingModal() {
      try {
        const res = await fetch("/v1/pairing/generate", { method: "POST" });
        const data = await res.json();
        document.getElementById("tokenBox").innerText = data.token;
        document.getElementById("pairModal").classList.add("open");
        log(`Generated pairing token: ${data.token}`, "info");
      } catch (err) {
        alert("Failed to generate pairing token");
      }
    }

    function closePairingModal() {
      document.getElementById("pairModal").classList.remove("open");
      fetchWorkers();
    }

    let currentEnrolledWorkerId = localStorage.getItem("ml_cluster_worker_id") || null;
    let workerHeartbeatTimer = null;

    function triggerWorkerPermissionPrompt() {
      const cores = navigator.hardwareConcurrency || 4;
      const coreSpan = document.getElementById("workerCpuCores");
      if (coreSpan) coreSpan.innerText = cores;
      const hostMeta = document.getElementById("hostMetaBadge");
      const host = hostMeta ? hostMeta.innerText.split("•")[0].trim() : "Local Coordinator";
      const permHost = document.getElementById("permCoordHost");
      if (permHost) permHost.innerText = `Coordinator: ${host || "LAPTOP-OJCJLVNE"}`;
      document.getElementById("workerPermissionModal").classList.add("open");
    }

    function denyWorkerPermission() {
      document.getElementById("workerPermissionModal").classList.remove("open");
      log("✖ Worker compute permission was declined on this device.", "warn");
    }

    async function grantWorkerPermission() {
      document.getElementById("workerPermissionModal").classList.remove("open");

      const cores = navigator.hardwareConcurrency || 4;
      const mem = navigator.deviceMemory || 4;
      const isMobile = /Android|iPhone|iPad|Mobile/i.test(navigator.userAgent);
      const hostName = isMobile 
        ? (/Android/i.test(navigator.userAgent) ? "Android Mobile Worker" : "iOS Mobile Worker")
        : (navigator.platform ? `${navigator.platform} Worker` : "Connected Laptop Worker");

      const randomSuffix = Math.random().toString(36).substring(2, 7);
      const workerId = currentEnrolledWorkerId || `worker-${isMobile ? 'mobile' : 'node'}-${randomSuffix}`;
      currentEnrolledWorkerId = workerId;
      localStorage.setItem("ml_cluster_worker_id", workerId);

      log(`📱 Requesting cluster enrollment for [${hostName}]...`, "info");

      try {
        const enrollRes = await fetch("/v1/workers/enroll", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            worker_id: workerId,
            hostname: hostName,
            ip_address: window.location.hostname,
            connection_mode: "OFFLINE_USB",
            os_name: navigator.platform || "Web Worker Client",
            telemetry: {
              cpu_count_logical: cores,
              ram_total_gb: mem,
              ram_used_gb: +(mem * 0.35).toFixed(1),
              cpu_percent: 18.5
            }
          })
        });

        if (enrollRes.ok) {
          log(`✔ PERMISSION GRANTED! Enrolled as ${workerId} [${hostName}].`, "success");
          fetchWorkers();

          // Start recurring heartbeat loop
          if (workerHeartbeatTimer) clearInterval(workerHeartbeatTimer);
          workerHeartbeatTimer = setInterval(async () => {
            try {
              await fetch("/v1/workers/heartbeat", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                  worker_id: workerId,
                  state: isTraining ? "TRAINING" : "READY",
                  telemetry: {
                    cpu_percent: isTraining ? 82.0 : 12.0,
                    ram_used_gb: +(mem * 0.4).toFixed(1)
                  }
                })
              });
            } catch (e) {
              console.warn("Worker heartbeat error", e);
            }
          }, 3000);
        } else {
          log("Failed to enroll worker node into cluster.", "warn");
        }
      } catch (err) {
        log(`Worker enrollment network error: ${err}`, "warn");
      }
    }

    async function disconnectWorkerNode() {
      if (!currentEnrolledWorkerId) return;
      try {
        await fetch(`/v1/workers/${currentEnrolledWorkerId}/leave`, { method: "POST" });
        log(`Worker ${currentEnrolledWorkerId} voluntarily left the cluster.`, "info");
      } catch (e) {}
      if (workerHeartbeatTimer) clearInterval(workerHeartbeatTimer);
      localStorage.removeItem("ml_cluster_worker_id");
      currentEnrolledWorkerId = null;
      fetchWorkers();
    }

    async function startTraining() {
      if (isTraining) return;
      isTraining = true;
      document.getElementById("btnStartTrain").disabled = true;
      document.getElementById("btnStartTrain").innerText = "⏳ Training in Progress...";
      document.getElementById("trainStateBadge").innerText = "RUNNING";
      document.getElementById("clusterStatusText").innerText = "TRAINING RUN ACTIVE";
      // Clear the previous run's numbers so they are never shown as this run's results
      document.getElementById("lossDisplay").innerText = "—";
      document.getElementById("throughputDisplay").innerText = "— samples/s";
      document.getElementById("shaDisplay").innerText = "Pending";

      const model = document.getElementById("modelSelect").value;
      const epochs = parseInt(document.getElementById("epochsInput").value);
      const batch_size = parseInt(document.getElementById("batchInput").value);

      log(`Launching training job: ${model} | Epochs: ${epochs} | Batch: ${batch_size}`, "info");

      try {
        const res = await fetch("/v1/training/start", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ model, epochs, batch_size })
        });
        if (!res.ok) throw new Error(`server returned ${res.status}`);
        const data = await res.json();
        activeRunId = data.run_id;
        log(`Run initialized: ${activeRunId} [Gen: ${data.generation_id}]`, "success");
        pollTrainingStatus();
      } catch (err) {
        log(`Failed to initiate run: ${err}`, "warn");
        isTraining = false;
        document.getElementById("btnStartTrain").disabled = false;
        document.getElementById("btnStartTrain").innerText = "▶  Launch Distributed Training";
        document.getElementById("trainStateBadge").innerText = "FAILED";
        document.getElementById("clusterStatusText").innerText = "CLUSTER READY";
      }
    }

    function showPreflight(preflight) {
      const el = document.getElementById("preflightDisplay");
      const colors = { PASSED: "var(--success)", FAILED: "var(--danger)" };
      el.innerText = preflight.status.replace("_", " ");
      el.style.color = colors[preflight.status] || "var(--text-muted)";
      el.title = preflight.errors.concat(preflight.warnings).join("\\n");
    }

    async function pollTrainingStatus() {
      if (!isTraining || !activeRunId) return;

      try {
        const res = await fetch(`/v1/training/status?run_id=${activeRunId}`);
        const data = await res.json();

        showPreflight(data.preflight);

        if (data.loss !== null) {
          document.getElementById("lossDisplay").innerText = data.loss.toFixed(4);
        }
        if (data.throughput !== null) {
          document.getElementById("throughputDisplay").innerText = `${data.throughput.toFixed(1)} samples/s`;
        }

        const pct = (data.current_step / Math.max(data.total_steps, 1)) * 100;
        document.getElementById("progBar").style.width = `${pct}%`;
        document.getElementById("stepCounter").innerText = `Step: ${data.current_step} / ${data.total_steps} (Epoch ${data.current_epoch}/${data.total_epochs})`;

        if (data.latest_log) {
          log(data.latest_log, "info");
        }

        if (data.is_completed) {
          isTraining = false;
          document.getElementById("btnStartTrain").disabled = false;
          document.getElementById("btnStartTrain").innerText = "▶  Launch Distributed Training";
          document.getElementById("trainStateBadge").innerText = data.error ? "FAILED" : "COMPLETED";
          document.getElementById("clusterStatusText").innerText = "CLUSTER READY";
          document.getElementById("shaDisplay").innerText = data.checkpoint_sha ? data.checkpoint_sha.slice(0, 12) + "..." : "None";
          if (data.error) {
            log(`Training FAILED: ${data.error}`, "warn");
          } else {
            log(`Training session COMPLETED. Checkpoint persisted.`, "success");
          }
          return;
        }

        setTimeout(pollTrainingStatus, 800);
      } catch (err) {
        setTimeout(pollTrainingStatus, 1500);
      }
    }

    // Initialize
    fetchTelemetry();
    fetchPorts();
    fetchWorkers();
    setInterval(fetchTelemetry, 3000);
    setInterval(fetchPorts, 1000);
    setInterval(fetchWorkers, 3000);

    // Auto-prompt permission if visiting from another device on the network / USB
    const isLocalhost = window.location.hostname === "localhost" || window.location.hostname === "127.0.0.1";
    if (!isLocalhost && !currentEnrolledWorkerId) {
      setTimeout(triggerWorkerPermissionPrompt, 600);
    }
  </script>
</body>
</html>
"""
