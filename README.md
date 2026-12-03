<a name="readme-top"></a>

<div align="center">
  <h1>🌐 Decentralized P2P ML Swarm</h1>
</div>

<p align="center">
  <b>P2P ML Swarm &amp; Local ML Cluster:</b> Collaborative, fault-tolerant model training across heterogeneous laptops.<br />
  Train across Wi-Fi, 5G hotspots, USB-LAN links, or private overlay VMs with zero central parameter server.
</p>

<p align="center">
  <a href="https://github.com/satyamsrj/Decentralized-model-training/issues" target="_blank">
    <img src="https://img.shields.io/github/issues/satyamsrj/Decentralized-model-training?style=flat&logo=github&label=issues" alt="GitHub Issues">
  </a> |
  <a href="./LICENSE">
    <img src="https://img.shields.io/static/v1?label=license&message=Apache-2.0&color=blue" alt="Apache-2.0 License">
  </a> |
  <a href="./USAGE.md">
    Docs (USAGE.md)
  </a> |
  <a href="./config/swarm_config.yaml">
    Swarm Config
  </a> |
  <a href="./deployment/docker/Dockerfile">
    Docker Setup
  </a>
</p>

<p align="center">
  <b>Python 3.10+</b> · <a href="#-self-hosting--deployment">Docker &amp; Systemd</a> · <a href="#how-to-setup-for-development">Local Dev Setup</a>
</p>

<p align="center">
  👉 Desktop GUI &amp; Web Control Dashboard (Windows, macOS, &amp; Linux)! <a href="#how-to-setup-for-development">Launch Locally</a>
</p>

<p align="center">
  🔌 Works both <b>Online (Cloud VM / Hivemind DHT + R2/S3)</b> and <b>Offline (Direct USB-LAN / TCP Gradient Sync)</b>!
</p>

Combine consumer laptops across separate networks—or tethered side-by-side over USB—to train PyTorch models collaboratively with cryptographic integrity, fault recovery, and real-time telemetry.

```text
  [ Control & Discovery ]   FastAPI + SQLite Control Plane  OR  Hivemind DHT Bootnode
            │
            ▼
  [ Data & Checkpoints ]    SafeTensors Shards (R2 / S3)  OR  Local Verified Templates
            │
            ▼
  [ Heterogeneous Mesh ]    Laptop A (GPU/CPU)  ◄──►  Laptop B (Wi-Fi/USB)  ◄──►  Laptop C
```

<details>
<summary><kbd>View the full end-to-end execution workflow</kbd></summary>

```text
=========================================================================
                   [ TRACK A: INTERNET-SCALE P2P SWARM ]
=========================================================================
  1. Cloud Bootnode (p2p_ml_swarm.bootnode) -> NAT hole-punching via libp2p
  2. Shard Pipeline (DataPipeline)          -> 50 MB SafeTensors shards on R2/S3
  3. Worker Nodes (SwarmWorker)             -> Hivemind averaging + 8-bit Adam + TensorBoard

=========================================================================
               [ TRACK B: LOCAL ML CLUSTER (GUI & WEB API) ]
=========================================================================
  1. Mode Selection     -> Online (VM / Tailscale / WireGuard) OR Offline (USB-RNDIS / LAN)
  2. Discovery & Pair   -> Hardware/USB probe + 6-character pairing codes
  3. Preflight Gate     -> World-size, rank-0 health, disk >= 2 GB, device checks
  4. Training Engine    -> CustomSwarmBackend (TCP All-Reduce) or PyTorch DDP (Gloo/NCCL)
  5. Integrity & Save   -> Atomic checkpoints + SHA-256 ArtifactManifest verification
```

</details>

### Product Overview

**Decentralized P2P ML Swarm** is a distributed PyTorch training framework built for everyday, heterogeneous hardware rather than homogeneous datacenter racks. Instead of forcing a single laptop into thermal throttling or out-of-memory errors, multiple machines on home Wi-Fi, mobile hotspots, overlay VPNs, or direct USB network links collaborate on a single shared training run.

The project supports two complementary workflows under one codebase: an **Internet-scale Hivemind P2P swarm** backed by S3/Cloudflare R2 `safetensors` shards and a lightweight rendezvous bootnode, and the **Local ML Cluster** control plane featuring a FastAPI + SQLite coordinator, a browser dashboard, a desktop GUI, and direct TCP/DDP gradient synchronization.

## Cool Features of Decentralized P2P ML Swarm

- [Dual Training Backends (`CustomSwarmBackend` &amp; `DDPBackend`)](./p2p_ml_swarm/training/base.py) - Train using a pure-Python TCP gradient all-reduce server/peer engine or standard PyTorch DistributedDataParallel (Gloo/NCCL) behind one unified `TrainingBackend` interface.
- [Asynchronous Hivemind P2P Swarm Loop](./p2p_ml_swarm/trainer.py) - Run decentralized gradient averaging across residential NATs and mobile hotspots with automatic retry, backoff, and NaN/Inf loss guards.
- [Web Control Plane &amp; Live Dashboard](./p2p_ml_swarm/online_server/api.py) - FastAPI + SQLite coordinator serving an interactive single-page web UI for worker enrollment, USB/port discovery, pairing codes, and live training metrics.
- [Native Desktop GUI](./p2p_ml_swarm/gui/main_window.py) - Multi-screen desktop interface (`PySide6` with automatic fallback to zero-dependency `Tkinter` via [tk_window.py](./p2p_ml_swarm/gui/tk_window.py)) for network probing, pairing, and training control.
- [Hardware &amp; USB Link Auto-Discovery](./p2p_ml_swarm/discovery/port_detector.py) - Automatically classifies USB RNDIS/tethering links, USB-to-Ethernet adapters, Wi-Fi, Ethernet, and private overlay VPN adapters (`Tailscale`, `WireGuard`, `ZeroTier`).
- [SafeTensors Binary Data Sharding](./p2p_ml_swarm/data_pipeline.py) - Splits datasets into configurable MB-sized `.safetensors` shards and streams them from Cloudflare R2 or AWS S3 with zero pickle overhead.
- [8-Bit Optimizer &amp; State Quantization](./p2p_ml_swarm/compression.py) - Optional `bitsandbytes.optim.Adam8bit` optimizer state reduction plus `int8` per-tensor state-dict quantization helpers.
- [Cryptographic SHA-256 Artifact Integrity](./p2p_ml_swarm/storage/integrity.py) - Deterministic `ArtifactManifest` generation, streaming SHA-256 verification, and atomic `.tmp` checkpoint commits.
- [Authoritative Run &amp; Worker State Machines](./p2p_ml_swarm/control/run_manager.py) - Monotonic generation IDs (`gen-N`), preflight hardware/disk safety gates, heartbeat liveness monitoring (`DEGRADED`/`FAILED`), and stale-metric rejection.
- [Real-Time Rich Console &amp; TensorBoard Monitoring](./p2p_ml_swarm/monitoring.py) - Live terminal status tables paired with TensorBoard scalar logging for loss, step throughput, and epoch summaries.
- [Curated Model Template Registry](./p2p_ml_swarm/training/model_registry.py) - Pre-vetted model architectures (`MnistCNN`, `Cifar10ConvNet`, `TabularMLP`) with deterministic architecture hashing to prevent untrusted remote code execution.
- [Built-In AST &amp; Unit Verification Suite](./tests/) - Automated pytest suite covering config, storage, checkpointing, compression, gradient transport, control state, and online persistence.

### Supported Models, Backends, Storage, and Transports

**Model Templates &amp; Architectures:**

- [`mnist_cnn` (`MnistCNN`)](./p2p_ml_swarm/training/model_registry.py) (default) — 2-layer CNN for 28×28 grayscale digit classification (`421,642` params)
- [`fashion_mnist_cnn` (`MnistCNN`)](./p2p_ml_swarm/training/model_registry.py) — 2-layer CNN for Fashion-MNIST 28×28 classification (`421,642` params)
- [`cifar10_convnet` (`Cifar10ConvNet`)](./p2p_ml_swarm/training/model_registry.py) — 3-layer ConvNet for 32×32×3 RGB object classification (`621,770` params)
- [`tabular_mlp` (`TabularMLP`)](./p2p_ml_swarm/training/model_registry.py) — 3-layer MLP for structured numerical classification (`5,762` params)
- Any custom PyTorch `nn.Module` passed to [`SwarmWorker`](./p2p_ml_swarm/worker.py)

**Training &amp; Averaging Backends:**

- [`CustomSwarmBackend`](./p2p_ml_swarm/training/custom_swarm_backend.py) — Custom TCP batch-split &amp; gradient all-reduce engine (zero Gloo/NCCL driver dependency)
- [`DDPBackend`](./p2p_ml_swarm/training/ddp_backend.py) — PyTorch `DistributedDataParallel` over TCP rendezvous (`gloo` on Windows/CPU, `nccl` on Linux CUDA)
- [`SwarmTrainer`](./p2p_ml_swarm/trainer.py) — Decentralized `hivemind.Optimizer` gossip averaging with `hivemind.DHT` peer discovery

**Optimizers &amp; Compression:**

- `torch.optim.Adam` / `torch.optim.SGD` (standard 32-bit)
- [`bitsandbytes` `Adam8bit`](./p2p_ml_swarm/compression.py) (optional 8-bit optimizer state memory reduction)
- Per-tensor `int8` state-dict quantization (`compress_state_dict` / `decompress_state_dict`)
- Hivemind gradient compression (`Float16Compression` / `Uniform8BitQuantization`)

**Storage, Serialization &amp; State:**

- [Cloudflare R2](https://developers.cloudflare.com/r2/) via `boto3` S3-compatible endpoint (recommended for zero egress fees)
- [AWS S3](https://aws.amazon.com/s3/) / MinIO / any S3-compatible object store
- [`safetensors`](https://github.com/huggingface/safetensors) for dataset shards
- Local atomic PyTorch checkpoints (`.pt` via `tmp -> replace` with SHA-256 verification)
- [SQLite (WAL mode)](./p2p_ml_swarm/online_server/db.py) for authoritative workers, runs, metrics, and checkpoint records

**Networking &amp; Link Discovery:**

- [TCP Length-Prefixed Binary Transport (`CoordinatorTransport` / `PeerTransport`)](./p2p_ml_swarm/networking/gradient_transport.py) — Port `19700`
- [Hivemind `libp2p` DHT](./p2p_ml_swarm/dht_manager.py) — NAT traversal across home routers and cellular hotspots
- [USB RNDIS / USB-to-Ethernet / Wi-Fi / LAN / Overlay VPN (`Tailscale`, `WireGuard`, `ZeroTier`)](./p2p_ml_swarm/networking/interface_probe.py)

### Technical Overview

This repository is organized into modular subsystems inside `p2p_ml_swarm/` alongside examples, deployment manifests, and tests:

- [`p2p_ml_swarm/`](./p2p_ml_swarm/) — Core Python package (`worker.py`, `trainer.py`, `dht_manager.py`, `data_pipeline.py`, `checkpoint.py`, `compression.py`, `monitoring.py`, `bootnode.py`, `config.py`, `exceptions.py`).
- [`p2p_ml_swarm/control/`](./p2p_ml_swarm/control/) — Authoritative run lifecycle state machine (`RunManager`), worker membership &amp; pairing registry (`WorkerRegistry`), and immutable descriptors (`run_state.py`).
- [`p2p_ml_swarm/training/`](./p2p_ml_swarm/training/) — Abstract `TrainingBackend` interface, `CustomSwarmBackend`, `DDPBackend`, and vetted `MODEL_REGISTRY`.
- [`p2p_ml_swarm/online_server/`](./p2p_ml_swarm/online_server/) — FastAPI control plane (`api.py`), SQLite WAL persistence (`db.py`), and single-page web dashboard (`webapp_html.py`).
- [`p2p_ml_swarm/gui/`](./p2p_ml_swarm/gui/) — Desktop GUI (`main_window.py` for PySide6 and `tk_window.py` for native Tkinter fallback).
- [`p2p_ml_swarm/networking/` &amp; `discovery/`](./p2p_ml_swarm/networking/) — TCP gradient framing (`gradient_transport.py`), adapter classification (`interface_probe.py`), and USB/ARP peer detection (`port_detector.py`).
- [`p2p_ml_swarm/agent/` &amp; `storage/`](./p2p_ml_swarm/agent/) — Local hardware probing (`hardware_probe.py`), subprocess `WorkerAgent`, S3/R2 `StorageClient`, and SHA-256 `integrity.py`.
- [`examples/`](./examples/) — Runnable MNIST shard preparation (`examples/mnist/prepare_data.py`), Hivemind training (`examples/mnist/train.py`), and Local ML Cluster demo (`examples/local_cluster_train.py`).
- [`deployment/`](./deployment/) — Production container images (`Dockerfile`, `Dockerfile.bootnode`) and Linux `systemd` unit (`p2p-ml-bootnode.service`).
- [`tests/`](./tests/) — Comprehensive unit and transport test suite (`pytest`).

## 🛳 Self-Hosting &amp; Deployment

Use the provided container manifests, systemd service, or local Python runtimes to deploy a bootnode, control server, or worker node on your preferred infrastructure.

| Docker Worker | Docker Bootnode | Linux Systemd | Local Control API | Desktop GUI |
|---|---|---|---|---|
| [Worker Dockerfile][docker-worker] | [Bootnode Dockerfile][docker-bootnode] | [Systemd Service][systemd-service] | [FastAPI Control Plane][control-api] | [Desktop Launcher][gui-entry] |

[Read the full step-by-step Deployment &amp; Multi-Laptop Usage Guide →](./USAGE.md)

```bash
# Build & run the DHT bootnode container
docker build -f deployment/docker/Dockerfile.bootnode -t p2p-ml-bootnode .
docker run -d --name bootnode -p 38000:38000 p2p-ml-bootnode

# Build & run a worker container
docker build -f deployment/docker/Dockerfile -t p2p-ml-worker .
docker run --rm -v $(pwd)/config:/app/config p2p-ml-worker \
    python examples/mnist/train.py --config /app/config/swarm_config.yaml
```

## How to setup for development

- Clone and install the package in editable mode inside a Python 3.10+ virtual environment:
  - `git clone https://github.com/satyamsrj/Decentralized-model-training.git && cd Decentralized-model-training`
  - `python -m venv venv` (activate with `source venv/bin/activate` on Linux/macOS or `venv\Scripts\activate` on Windows)
  - `pip install -e ".[dev]"` (or `pip install -r requirements.txt`)
- Configure `config/swarm_config.yaml` and set S3/R2 credentials via environment variables (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`) when using cloud sharding.
- Launch the **Local ML Cluster Desktop GUI**:
  - `python -m p2p_ml_swarm.gui`
- Launch the **Web Control Plane &amp; Browser Dashboard**:
  - `uvicorn p2p_ml_swarm.online_server.api:app --host 0.0.0.0 --port 8000`
- Run the **Local Cluster CLI Training Example**:
  - `python examples/local_cluster_train.py --model mnist_cnn --epochs 3 --batch-size 32`
- Run the **P2P Bootnode + MNIST Swarm Worker**:
  - `python -m p2p_ml_swarm.bootnode --port 38000`
  - `python examples/mnist/prepare_data.py --output-dir ./mnist_shards --shard-size-mb 10`
  - `python examples/mnist/train.py --config config/swarm_config.yaml --device cpu`
- Run the **Verification Test Suite**:
  - `python -m pytest -v`

[Learn more in the Usage Guide](./USAGE.md)

## Security, Integrity &amp; Local-First Design

Decentralized P2P ML Swarm is designed to run on your own hardware and private networks without external telemetry or arbitrary remote code execution.

<details>
<summary><kbd>More about Cryptographic Integrity, Isolation &amp; Privacy</kbd></summary>

### No External Usage Telemetry

This project does **not** send usage analytics, model weights, or prompts to any third-party telemetry service. The `/v1/telemetry` endpoint and `hardware_probe.py` collect only local machine CPU, RAM, disk, and GPU stats for your own cluster preflight checks and coordinator dashboard.

### Curated Models &amp; Verified Artifacts

- **Zero Arbitrary Code Execution**: Workers select from vetted model templates in `MODEL_REGISTRY` rather than downloading and executing untrusted Python modules from peers.
- **SHA-256 Verification**: `storage/integrity.py` computes streaming SHA-256 digests (`ArtifactManifest`) and verifies files before preflight and checkpoint restoration.
- **Monotonic Generation IDs**: `RunManager` binds every metric report to the active `generation_id` (`gen-N`) to reject stale updates from prior runs or disconnected workers.

### Outbound Connections

Depending on the mode you choose, outbound network connections only occur to endpoints you explicitly configure:

- **Offline / USB Mode**: Zero Internet connections; traffic stays strictly on your local USB-RNDIS, USB-Ethernet, or LAN subnet.
- **Online / VM Mode**: Connections go only to your configured coordinator VM / overlay network (`Tailscale`, `WireGuard`), bootnode multiaddress, and optional S3 / Cloudflare R2 bucket.

</details>

## 👋 Contributing

Contributions, bug reports, and multi-machine benchmarks are welcome!

- Open an [Issue](https://github.com/satyamsrj/Decentralized-model-training/issues) for bug reports or hardware/OS compatibility findings.
- Follow the project coding standards (`black`, `ruff`, type hints, Google-style docstrings, and `SwarmError` typed exceptions) and verify changes with `python -m pytest -v` before opening a Pull Request.

<div align="right">

[![][back-to-top]](#readme-top)

</div>

---

Copyright © 2026 [satyamsrj][profile-link]. <br />
This project is [Apache-2.0](./LICENSE) licensed.

<!-- LINK GROUP --> 

[back-to-top]: https://img.shields.io/badge/-BACK_TO_TOP-222628?style=flat-square
[profile-link]: https://github.com/satyamsrj
[docker-worker]: ./deployment/docker/Dockerfile
[docker-bootnode]: ./deployment/docker/Dockerfile.bootnode
[systemd-service]: ./deployment/systemd/p2p-ml-bootnode.service
[control-api]: ./p2p_ml_swarm/online_server/api.py
[gui-entry]: ./p2p_ml_swarm/gui/__main__.py
