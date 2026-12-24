"""Unit tests for TCP gradient transport layer and distributed swarm training."""

from __future__ import annotations

import socket
import threading
import time
from typing import Dict, List, Tuple

import pytest
import torch
import torch.nn as nn

from p2p_ml_swarm.networking.gradient_transport import (
    CoordinatorTransport,
    MessageType,
    PeerTransport,
    PeerWorkerService,
    TransportError,
    deserialize_object,
    recv_message,
    send_message,
    serialize_object,
)
from p2p_ml_swarm.training.custom_swarm_backend import CustomSwarmBackend
from p2p_ml_swarm.training.model_registry import (
    build_synthetic_dataset,
    create_distributed_loaders,
    get_model_template,
)


def _get_free_port() -> int:
    """Find an available port on localhost."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class TinyModel(nn.Module):
    """Minimal model for fast testing."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(4, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


def test_serialization_object():
    """Test object serialization and deserialization roundtrip."""
    data = {
        "weights": torch.randn(5, 5),
        "bias": torch.tensor([1.0, 2.0]),
        "meta": {"epoch": 1, "model": "tiny"},
    }
    raw = serialize_object(data)
    assert len(raw) > 0

    restored = deserialize_object(raw, torch.device("cpu"))
    assert torch.allclose(restored["weights"], data["weights"])
    assert torch.allclose(restored["bias"], data["bias"])
    assert restored["meta"] == data["meta"]


class _CodeExecutionPayload:
    """Pickle that would create a marker file if it were ever executed."""

    def __init__(self, marker: str) -> None:
        self._marker = marker

    def __reduce__(self):
        return (open, (self._marker, "w"))


def test_deserialize_rejects_code_execution(tmp_path):
    """A crafted payload must be rejected without running its code."""
    marker = tmp_path / "executed"
    with pytest.raises(TransportError):
        deserialize_object(serialize_object(_CodeExecutionPayload(str(marker))))
    assert not marker.exists()


def test_coordinator_survives_malicious_peer(tmp_path):
    """A hostile peer cannot run code on the coordinator over a real socket."""
    marker = tmp_path / "executed"
    port = _get_free_port()
    coord = CoordinatorTransport(bind_host="127.0.0.1", bind_port=port, expected_peers=1)
    coord.start()
    peer = PeerTransport(coordinator_host="127.0.0.1", coordinator_port=port, peer_id="evil")
    connecting = threading.Thread(target=peer.connect, kwargs={"timeout": 5.0}, daemon=True)
    connecting.start()
    try:
        assert coord.wait_for_peers(timeout=5.0) == 1
        connecting.join(timeout=5.0)
        send_message(
            peer._sock,
            MessageType.GRADIENTS,
            serialize_object(_CodeExecutionPayload(str(marker))),
        )
        grads = coord.distribute_batches_and_collect_gradients(
            [(torch.randn(2, 4), torch.tensor([0, 1]))], timeout=5.0
        )
        assert grads == [[]]
        assert not marker.exists()
    finally:
        peer.close()
        coord.shutdown()


def test_raw_socket_framing():
    """Test low-level length-prefixed message sending and receiving."""
    server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_sock.bind(("127.0.0.1", 0))
    server_sock.listen(1)
    port = server_sock.getsockname()[1]

    received_msg = []

    def server_thread():
        client, _ = server_sock.accept()
        msg_type, payload = recv_message(client)
        received_msg.append((msg_type, payload))
        send_message(client, MessageType.ACK, b"ok")
        client.close()
        server_sock.close()

    th = threading.Thread(target=server_thread)
    th.start()

    client_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    client_sock.connect(("127.0.0.1", port))
    test_payload = b"test-gradient-payload-12345"
    send_message(client_sock, MessageType.GRADIENTS, test_payload)

    ack_type, ack_payload = recv_message(client_sock)
    client_sock.close()
    th.join(timeout=3.0)

    assert len(received_msg) == 1
    assert received_msg[0][0] == MessageType.GRADIENTS
    assert received_msg[0][1] == test_payload
    assert ack_type == MessageType.ACK
    assert ack_payload == b"ok"


def test_coordinator_peer_transport_handshake_and_exchange():
    """Test complete CoordinatorTransport and PeerTransport handshake and exchange."""
    port = _get_free_port()
    coord = CoordinatorTransport(
        bind_host="127.0.0.1",
        bind_port=port,
        expected_peers=1,
        recv_timeout=10.0,
    )
    coord.start()

    peer = PeerTransport(
        coordinator_host="127.0.0.1",
        coordinator_port=port,
        peer_id="test-phone-01",
        recv_timeout=10.0,
    )

    peer_connected = threading.Event()
    exchange_done = threading.Event()

    def peer_flow():
        peer.connect(timeout=5.0)
        peer_connected.set()

        # 1. Receive weights
        weights = peer.receive_weights()
        assert "fc.weight" in weights

        # 2. Receive batch
        batch_inputs, batch_targets = peer.receive_batch()
        assert batch_inputs.shape == (2, 4)

        # 3. Send mock gradients
        mock_grads = [torch.ones(2, 4), torch.ones(2)]
        peer.send_gradients(mock_grads)

        # 4. Receive averaged gradients
        avg_grads = peer.receive_averaged_gradients()
        assert len(avg_grads) == 2
        exchange_done.set()

        peer.close()

    th = threading.Thread(target=peer_flow)
    th.start()

    # Coordinator waits for peer
    connected_count = coord.wait_for_peers(timeout=5.0)
    assert connected_count == 1
    assert coord.is_ready

    # Coordinator broadcasts weights
    model = TinyModel()
    coord.broadcast_weights(model.state_dict())

    # Coordinator distributes batches and collects gradients
    sample_batch = [(torch.randn(2, 4), torch.tensor([0, 1]))]
    collected = coord.distribute_batches_and_collect_gradients(sample_batch, timeout=5.0)
    assert len(collected) == 1
    assert len(collected[0]) == 2
    assert torch.allclose(collected[0][0], torch.ones(2, 4))

    # Broadcast averaged gradients
    coord.broadcast_averaged_gradients(collected[0])

    th.join(timeout=5.0)
    assert exchange_done.is_set()

    coord.shutdown()


def test_custom_swarm_backend_peer_fallback_when_unreachable():
    """Verify backend gracefully degrades to single-worker mode if peer doesn't connect."""
    model = TinyModel()
    port = _get_free_port()

    # Provide unreachable peer address
    backend = CustomSwarmBackend(
        model=model,
        peer_addresses=[f"127.0.0.1:{port}"],
    )

    # Setup with short timeout (0.5s) to test fallback without delay
    backend.setup(
        world_size=2,
        rank=0,
        rendezvous_endpoint=f"tcp://127.0.0.1:{port}",
        config={"learning_rate": 0.01, "peer_connect_timeout": 0.5},
        device="cpu",
    )

    # Since no peer connected, effective_world_size should fall back to 1
    assert backend._effective_world_size == 1

    # Single-worker training step must still work perfectly
    batch = (torch.randn(4, 4), torch.tensor([0, 1, 0, 1]))
    metrics = backend.train_step(batch, step_idx=1)
    assert metrics.step == 1
    assert metrics.train_loss > 0.0

    backend.teardown()


def test_multi_worker_training_with_peer_service():
    """End-to-end distributed training test with coordinator and PeerWorkerService."""
    port = _get_free_port()
    model = TinyModel()

    # Start PeerWorkerService in background thread
    peer_service = PeerWorkerService(
        coordinator_host="127.0.0.1",
        coordinator_port=port,
        peer_id="usb-peer-worker-1",
        device="cpu",
    )

    peer_ready = threading.Event()
    peer_finished = threading.Event()

    def run_peer():
        # Connect after coordinator server is listening
        peer_ready.wait(timeout=5.0)
        peer_service.connect_and_initialize(model_factory=TinyModel, lr=0.01)
        peer_service.run_training_loop()
        peer_finished.set()

    th = threading.Thread(target=run_peer, daemon=True)
    th.start()

    # Create coordinator backend
    backend = CustomSwarmBackend(
        model=model,
        peer_addresses=[f"127.0.0.1:{port}"],
    )

    # Coordinator will listen on port
    peer_ready.set()
    backend.setup(
        world_size=2,
        rank=0,
        rendezvous_endpoint=f"tcp://0.0.0.0:{port}",
        config={"learning_rate": 0.01, "optimizer": "adam", "loss_fn": "cross_entropy"},
        device="cpu",
    )

    assert backend._effective_world_size == 2

    # Execute 3 distributed training steps
    losses = []
    for step in range(1, 4):
        batch = (torch.randn(8, 4), torch.tensor([0, 1, 0, 1, 0, 1, 0, 1]))
        metrics = backend.train_step(batch, step_idx=step)
        losses.append(metrics.train_loss)
        assert metrics.step == step
        assert metrics.throughput_samples_per_sec > 0.0

    assert len(losses) == 3

    # Teardown sends SHUTDOWN signal to peer
    backend.teardown()
    th.join(timeout=5.0)
    assert peer_finished.is_set()
