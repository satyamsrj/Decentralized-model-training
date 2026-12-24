"""End-to-end test: a separate worker program joins runs launched on the dashboard."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import psutil
import pytest
import uvicorn

from p2p_ml_swarm.control.run_manager import RunManager
from p2p_ml_swarm.control.worker_registry import WorkerRegistry
from p2p_ml_swarm.online_server import api
from p2p_ml_swarm.online_server.db import Database

REPO_ROOT = Path(__file__).resolve().parents[2]


def _non_loopback_ip() -> str:
    """The coordinator ignores loopback workers, so use a real interface address."""
    stats = psutil.net_if_stats()
    for name, addresses in psutil.net_if_addrs().items():
        for addr in addresses:
            if (
                addr.family == socket.AF_INET
                and stats[name].isup
                and not addr.address.startswith(("127.", "169.254."))
            ):
                return addr.address
    pytest.skip("needs a non-loopback network interface")


def _free_port(host: str) -> int:
    with socket.socket() as sock:
        sock.bind((host, 0))
        return sock.getsockname()[1]


def _wait_for(condition, timeout: float = 60.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = condition()
        if result:
            return result
        time.sleep(0.1)
    pytest.fail("timed out")


def test_worker_program_joins_every_run_with_all_data(tmp_path, monkeypatch):
    ip = _non_loopback_ip()
    http_port, transport_port = _free_port(ip), _free_port(ip)
    registry = WorkerRegistry()
    db = Database(str(tmp_path / "test.db"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(api, "_db", db)
    monkeypatch.setattr(api, "_registry", registry)
    monkeypatch.setattr(api, "_run_manager", RunManager(registry=registry))
    monkeypatch.setattr(api, "_training_state", dict(api._training_state))
    monkeypatch.setattr(api, "DEFAULT_TRANSPORT_PORT", transport_port)

    samples = []
    original_step = api.CustomSwarmBackend.train_step

    def counting_step(self, batch, step_idx):
        samples.append(len(batch[0]))
        return original_step(self, batch, step_idx)

    monkeypatch.setattr(api.CustomSwarmBackend, "train_step", counting_step)

    server = uvicorn.Server(uvicorn.Config(api.app, host=ip, port=http_port, log_level="error"))
    server_thread = threading.Thread(target=server.run, daemon=True)
    server_thread.start()
    _wait_for(lambda: server.started)

    # Placeholder that link detection would have created for the same address
    db.upsert_worker(f"worker-usb-{ip.replace('.', '-')}", "ghost", ip, "OFFLINE_USB", "x", "READY", {})

    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT)}
    worker = subprocess.Popen(
        [sys.executable, "-m", "p2p_ml_swarm.cluster_worker", "--coordinator", ip,
         "--port", str(http_port), "--transport-port", str(transport_port),
         "--name", "laptop-b", "--device", "cpu"],
        cwd=tmp_path, env=env,
    )
    try:
        _wait_for(lambda: db.get_worker("worker-laptop-b"))
        assert len(db.list_workers()) == 2  # coordinator + worker, no placeholder

        for model in ("tabular_mlp", "fashion_mnist_cnn"):
            samples.clear()
            result = api.start_web_training(
                api.WebTrainingRequest(model=model, epochs=1, batch_size=10)
            )
            assert result["status"] == "started"
            _wait_for(lambda: not api._training_state["is_training"])
            state = api._training_state
            assert state["error"] is None
            assert state["nodes"] == 2
            assert sum(samples) == 64  # the whole training split: 80% of 10 * 8
            assert state["current_step"] == state["total_steps"] == 4
    finally:
        worker.terminate()
        worker.wait(timeout=10)
        server.should_exit = True
        server_thread.join(timeout=10)
