"""Results and preflight status shown to users must come from the actual run."""

from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

from p2p_ml_swarm.control.run_manager import RunManager
from p2p_ml_swarm.control.run_state import ConnectionMode, RunState
from p2p_ml_swarm.control.worker_registry import WorkerRegistry
from p2p_ml_swarm.gui.main_window import format_run_results
from p2p_ml_swarm.online_server import api
from p2p_ml_swarm.online_server.db import Database
from p2p_ml_swarm.training.base import StepMetrics


@pytest.fixture
def client(tmp_path, monkeypatch):
    """API client with isolated state, running the real startup hook."""
    registry = WorkerRegistry()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(api, "_db", Database(tmp_path / "test.db"))
    monkeypatch.setattr(api, "_registry", registry)
    monkeypatch.setattr(api, "_run_manager", RunManager(registry=registry))
    monkeypatch.setattr(api, "_training_state", dict(api._training_state))
    with TestClient(api.app) as test_client:
        yield test_client


def _start(client, model="tabular_mlp"):
    response = client.post("/v1/training/start", json={"model": model, "epochs": 1, "batch_size": 8})
    assert response.status_code == 200
    return response.json()


def _wait_until_done(client):
    for _ in range(300):
        state = client.get("/v1/training/status").json()
        if state["is_completed"] and not state["is_training"]:
            return state
        time.sleep(0.05)
    pytest.fail("training did not finish")


def test_gui_results_empty_without_training():
    manager = RunManager(registry=WorkerRegistry())
    assert "No training results" in format_run_results(manager)


def test_gui_results_show_recorded_loss():
    manager = RunManager(registry=WorkerRegistry())
    manager.create_run(ConnectionMode.OFFLINE_USB, "mnist_cnn", "", "", 1, 8, 0.1, 1, "")
    assert "No training results" in format_run_results(manager)
    manager.record_step_metrics(
        manager.current_generation,
        StepMetrics(step=1, epoch=0, train_loss=2.3456, samples_processed=8,
                    throughput_samples_per_sec=1.0, learning_rate=0.1,
                    step_duration_seconds=1.0),
    )
    html = format_run_results(manager)
    assert "2.3456" in html
    assert "not measured" in html


def test_dashboard_does_not_hardcode_passed(client):
    assert ">PASSED<" not in client.get("/").text
    assert client.get("/v1/training/status").json()["preflight"]["status"] == "NOT_RUN"


def test_preflight_passes_and_can_run_twice(client):
    for _ in range(2):
        assert _start(client)["status"] == "started"
        state = _wait_until_done(client)
        assert state["preflight"]["status"] == "PASSED"
        assert state["error"] is None
        assert state["checkpoint_sha"]


def test_preflight_blocks_worker_without_disk_report(client):
    client.post("/v1/workers/enroll", json={
        "worker_id": "phone", "hostname": "phone", "ip_address": "192.0.2.1", "os_name": "Android",
    })
    assert _start(client)["status"] == "preflight_failed"
    state = _wait_until_done(client)
    assert state["preflight"]["status"] == "FAILED"
    assert "did not report free disk space" in state["error"]
    assert state["checkpoint_sha"] is None

    client.post("/v1/workers/phone/leave")
    assert _start(client)["status"] == "started"
    _wait_until_done(client)


def test_crashed_training_is_reported_as_failed(client, monkeypatch):
    def explode(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(api.CustomSwarmBackend, "train_step", explode)
    _start(client)
    state = _wait_until_done(client)
    assert state["error"] == "boom"
    assert state["checkpoint_sha"] is None
    assert api._run_manager.current_state == RunState.FAILED
