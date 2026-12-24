"""Custom Decentralized Swarm Training Engine for Local ML Cluster.

Replaces PyTorch DDP with an independent, pure-socket/TCP gradient averaging
and parameter synchronization engine. Eliminates OS-level Gloo/NCCL driver dependencies,
supporting heterogeneous laptops and high-latency USB links with fault tolerance.

When peer workers are connected (via USB tethering or LAN), the coordinator
starts a TCP gradient server, distributes data batches to peers, collects
their computed gradients, averages all gradients, and broadcasts the
averaged result for synchronized weight updates.
"""

from __future__ import annotations

import io
import logging
import os
import platform
import socket
import struct
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from p2p_ml_swarm.exceptions import TrainingError
from p2p_ml_swarm.storage.integrity import compute_sha256
from p2p_ml_swarm.training.base import CheckpointMetadata, StepMetrics, TrainingBackend

logger = logging.getLogger(__name__)


def serialize_tensors_to_bytes(tensors: List[torch.Tensor]) -> bytes:
    """Serialize a list of gradient tensors to compact binary format."""
    buffer = io.BytesIO()
    torch.save(tensors, buffer)
    return buffer.getvalue()


def deserialize_bytes_to_tensors(data: bytes, device: torch.device) -> List[torch.Tensor]:
    """Deserialize binary buffer back into torch.Tensor on target device."""
    buffer = io.BytesIO(data)
    tensors = torch.load(buffer, map_location=device, weights_only=True)
    return tensors


class GradientAggregator:
    """In-memory gradient aggregator for peer-to-peer or coordinator synchronization."""

    def __init__(self, expected_workers: int) -> None:
        self.expected_workers = max(expected_workers, 1)
        self._collected_grads: List[List[torch.Tensor]] = []

    def submit_gradient(self, grads: List[torch.Tensor]) -> None:
        """Register gradient tensors from a participating worker."""
        self._collected_grads.append(grads)

    @property
    def is_ready(self) -> bool:
        """Return True when all expected workers have submitted gradients."""
        return len(self._collected_grads) >= self.expected_workers

    def reduce_mean(self) -> List[torch.Tensor]:
        """Compute the element-wise average of all collected gradient tensors."""
        if not self._collected_grads:
            raise ValueError("No gradients collected to reduce")

        num_workers = len(self._collected_grads)
        averaged: List[torch.Tensor] = []

        # Iterate over parameters
        for param_idx in range(len(self._collected_grads[0])):
            param_grads = [worker_grads[param_idx] for worker_grads in self._collected_grads]
            summed = torch.stack(param_grads, dim=0).sum(dim=0)
            averaged.append(summed / float(num_workers))

        self._collected_grads.clear()
        return averaged


class CustomSwarmBackend(TrainingBackend):
    """Custom pure-Python distributed training backend.

    Synchronizes gradient updates across laptops and USB-connected devices
    via direct parameter all-reduce, completely replacing PyTorch DDP.
    """

    def __init__(
        self,
        model: nn.Module,
        peer_addresses: Optional[List[str]] = None,
    ) -> None:
        """Initialize backend with raw PyTorch nn.Module.

        Args:
            model: PyTorch model definition.
            peer_addresses: Optional list of peer worker IP:port strings
                (e.g. ['192.168.42.129:19700']). When provided and world_size > 1,
                the coordinator starts a TCP gradient server to distribute
                work to these peers.
        """
        self._model = model
        self._peer_addresses = peer_addresses or []
        self._optimizer: Optional[torch.optim.Optimizer] = None
        self._criterion: Optional[nn.Module] = None
        self._device: torch.device = torch.device("cpu")
        self._world_size: int = 1
        self._rank: int = 0
        self._is_initialized: bool = False
        self._aggregator: Optional[GradientAggregator] = None
        self._transport: Optional["CoordinatorTransport"] = None
        self._effective_world_size: int = 1  # actual connected workers (may be < world_size)

    def setup(
        self,
        world_size: int,
        rank: int,
        rendezvous_endpoint: str,
        config: Dict[str, Any],
        device: str = "cpu",
    ) -> None:
        """Configure optimizer, loss function, and synchronization topology.

        If world_size > 1 and peer_addresses were provided at construction,
        starts a TCP gradient server, waits for peer connections, and
        broadcasts initial model weights. Falls back to single-worker
        mode if no peers connect within the timeout.

        Args:
            world_size: Count of participating worker nodes.
            rank: Rank of this node (0 = coordinator).
            rendezvous_endpoint: IP/port or socket URI for synchronization.
            config: Hyperparameters (learning_rate, optimizer, loss_fn).
            device: Target device ('cpu', 'cuda', etc.).
        """
        self._world_size = world_size
        self._rank = rank
        self._device = torch.device(device)
        self._model.to(self._device)

        lr = config.get("learning_rate", 0.001)
        opt_type = config.get("optimizer", "adam").lower()
        if opt_type == "sgd":
            self._optimizer = torch.optim.SGD(self._model.parameters(), lr=lr, momentum=0.9)
        else:
            self._optimizer = torch.optim.Adam(self._model.parameters(), lr=lr)

        loss_type = config.get("loss_fn", "cross_entropy").lower()
        if loss_type == "mse":
            self._criterion = nn.MSELoss()
        else:
            self._criterion = nn.CrossEntropyLoss()

        # ── Multi-worker transport setup ────────────────────────────────
        self._effective_world_size = 1  # At minimum, the coordinator itself

        if world_size > 1 and self._peer_addresses and rank == 0:
            from p2p_ml_swarm.networking.gradient_transport import (
                CoordinatorTransport,
                DEFAULT_TRANSPORT_PORT,
            )

            # Parse port from rendezvous endpoint or use default
            transport_port = DEFAULT_TRANSPORT_PORT
            if rendezvous_endpoint and ":" in rendezvous_endpoint:
                try:
                    port_str = rendezvous_endpoint.rsplit(":", 1)[-1]
                    transport_port = int(port_str)
                except ValueError:
                    pass

            expected_peers = len(self._peer_addresses)
            self._transport = CoordinatorTransport(
                bind_host="0.0.0.0",
                bind_port=transport_port,
                expected_peers=expected_peers,
            )
            self._transport.start()

            # Wait for peers to connect (with timeout)
            peer_timeout = float(config.get("peer_connect_timeout", 60.0))
            connected = self._transport.wait_for_peers(timeout=peer_timeout)
            self._effective_world_size = 1 + connected  # coordinator + peers

            if connected > 0:
                # Broadcast initial model weights to all peers
                self._transport.broadcast_weights(self._model.state_dict())
                logger.info(
                    "Distributed training active: %d peer(s) connected, "
                    "effective world_size=%d",
                    connected,
                    self._effective_world_size,
                )
            else:
                logger.warning(
                    "No peers connected within timeout. "
                    "Falling back to single-worker training."
                )
                self._transport.shutdown()
                self._transport = None
                self._effective_world_size = 1

        self._aggregator = GradientAggregator(
            expected_workers=self._effective_world_size
        )
        self._is_initialized = True
        logger.info(
            "CustomSwarmBackend initialized: Rank %d/%d (effective %d) on %s (Device: %s)",
            rank,
            world_size,
            self._effective_world_size,
            platform.node(),
            self._device,
        )

    def extract_gradients(self) -> List[torch.Tensor]:
        """Extract detached gradient tensors from model parameters."""
        grads: List[torch.Tensor] = []
        for param in self._model.parameters():
            if param.grad is not None:
                grads.append(param.grad.detach().clone())
            else:
                grads.append(torch.zeros_like(param.data))
        return grads

    def apply_gradients(self, averaged_grads: List[torch.Tensor]) -> None:
        """Assign averaged gradients back into model parameters."""
        for param, avg_grad in zip(self._model.parameters(), averaged_grads):
            param.grad = avg_grad.to(self._device)

    def train_step(self, batch: Any, step_idx: int) -> StepMetrics:
        """Compute local gradients, distribute to peers, average, and update.

        When running in multi-worker mode (peers connected via transport):
        1. Splits the batch across coordinator + peers
        2. Sends each peer its batch portion
        3. Computes local gradients on coordinator's portion
        4. Collects peer gradients via TCP transport
        5. Averages all gradients (coordinator + peers)
        6. Applies averaged gradients and steps optimizer
        7. Broadcasts averaged gradients to peers for weight sync

        Falls back to standard single-worker training when no peers connected.
        """
        if not self._is_initialized or self._optimizer is None or self._criterion is None:
            raise TrainingError("Backend not initialized. Call setup() first.")

        start_time = time.perf_counter()
        inputs, targets = batch
        inputs = inputs.to(self._device)
        targets = targets.to(self._device)
        batch_size = inputs.size(0)

        # ── Split batch if distributed ──────────────────────────────────
        peer_count = self._effective_world_size - 1
        has_peers = peer_count > 0 and self._transport is not None

        if has_peers:
            # Split batch into coordinator chunk + peer chunks
            chunk_size = max(1, batch_size // self._effective_world_size)
            coord_inputs = inputs[:chunk_size]
            coord_targets = targets[:chunk_size]

            peer_batches = []
            for i in range(peer_count):
                start = chunk_size * (i + 1)
                end = chunk_size * (i + 2) if i < peer_count - 1 else batch_size
                if start < batch_size:
                    peer_batches.append((inputs[start:end], targets[start:end]))
                else:
                    # Not enough samples to split; peer gets duplicate of coordinator chunk
                    peer_batches.append((coord_inputs, coord_targets))
        else:
            coord_inputs = inputs
            coord_targets = targets

        # ── 1. Local Forward + Backward on coordinator's portion ────────
        self._model.train()
        self._optimizer.zero_grad()

        outputs = self._model(coord_inputs)
        loss = self._criterion(outputs, coord_targets)
        loss.backward()

        local_grads = self.extract_gradients()

        # ── 2. Distributed gradient exchange ────────────────────────────
        if has_peers and self._aggregator:
            # Send batches to peers and collect their gradients
            peer_grads_list = self._transport.distribute_batches_and_collect_gradients(
                peer_batches, timeout=120.0
            )

            # Submit coordinator's own gradients
            self._aggregator.submit_gradient(local_grads)

            # Submit each peer's gradients
            for peer_grads in peer_grads_list:
                if peer_grads:  # Non-empty (peer responded)
                    self._aggregator.submit_gradient(peer_grads)
                else:
                    # Peer failed; use coordinator's local grads as fallback
                    self._aggregator.submit_gradient(local_grads)
                    logger.warning("Using coordinator fallback grads for a failed peer")

            # Average all gradients
            averaged = self._aggregator.reduce_mean()
            self.apply_gradients(averaged)

            # Broadcast averaged gradients to peers for weight sync
            self._transport.broadcast_averaged_gradients(averaged)

        # ── 3. Optimizer step ───────────────────────────────────────────
        self._optimizer.step()

        duration = time.perf_counter() - start_time
        throughput = batch_size / max(duration, 1e-6)

        return StepMetrics(
            step=step_idx,
            epoch=0,
            train_loss=float(loss.item()),
            samples_processed=batch_size,
            throughput_samples_per_sec=round(throughput, 1),
            learning_rate=self._optimizer.param_groups[0]["lr"],
            step_duration_seconds=round(duration, 4),
        )

    def evaluate(self, val_loader: Any) -> Dict[str, float]:
        """Compute evaluation metrics across validation set."""
        if not self._criterion:
            raise TrainingError("Backend not initialized.")

        self._model.eval()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs = inputs.to(self._device)
                targets = targets.to(self._device)
                outputs = self._model(inputs)
                loss = self._criterion(outputs, targets)

                total_loss += loss.item() * inputs.size(0)
                preds = outputs.argmax(dim=-1)
                total_correct += (preds == targets).sum().item()
                total_samples += inputs.size(0)

        avg_loss = total_loss / max(total_samples, 1)
        accuracy = (total_correct / max(total_samples, 1)) * 100.0
        return {"val_loss": round(avg_loss, 4), "val_accuracy": round(accuracy, 2)}

    def save_checkpoint(self, output_path: Path, metadata: Dict[str, Any]) -> CheckpointMetadata:
        """Persist model and optimizer state to disk with cryptographic SHA-256."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(".tmp")

        state = {
            "model_state_dict": self._model.state_dict(),
            "optimizer_state_dict": self._optimizer.state_dict() if self._optimizer else {},
            "metadata": metadata,
            "backend": self.backend_name,
        }
        torch.save(state, tmp_path)
        tmp_path.replace(path)

        digest = compute_sha256(path)
        size = path.stat().st_size

        return CheckpointMetadata(
            checkpoint_path=path,
            sha256_hash=digest,
            file_size_bytes=size,
            epoch=metadata.get("epoch", 0),
            global_step=metadata.get("step", 0),
            val_loss=metadata.get("val_loss"),
            backend_name=self.backend_name,
        )

    def load_checkpoint(self, checkpoint_path: Path) -> Dict[str, Any]:
        """Restore model weights from checkpoint."""
        path = Path(checkpoint_path)
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint not found at '{path}'")

        state = torch.load(path, map_location=self._device, weights_only=False)
        self._model.load_state_dict(state["model_state_dict"])
        if self._optimizer and "optimizer_state_dict" in state:
            self._optimizer.load_state_dict(state["optimizer_state_dict"])

        logger.info("Restored model weights from '%s'", path.name)
        return state.get("metadata", {})

    def teardown(self) -> None:
        """Clean up backend resources and shutdown transport connections."""
        if self._transport is not None:
            self._transport.shutdown()
            self._transport = None
        self._is_initialized = False
        logger.info("CustomSwarmBackend teardown complete.")

    @property
    def backend_name(self) -> str:
        """Return identifier."""
        return "Custom Swarm All-Reduce"
