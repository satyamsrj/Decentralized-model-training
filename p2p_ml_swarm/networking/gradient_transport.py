"""TCP-based gradient transport for distributed training over USB/LAN links.

Provides a coordinator-side server and peer-side client for exchanging
model weights, data batches, and gradient tensors over direct TCP connections.
Uses length-prefixed binary framing for reliable delivery across
high-latency USB tethering links.

Protocol
--------
Each message is framed as:
    [1 byte: MessageType][4 bytes: payload length (big-endian uint32)][payload]
"""

from __future__ import annotations

import enum
import io
import logging
import selectors
import socket
import struct
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

# Default port for gradient exchange (chosen to avoid common service conflicts)
DEFAULT_TRANSPORT_PORT = 19700

# USB tethering links can have significant latency; generous default timeouts
DEFAULT_CONNECT_TIMEOUT_SEC = 30.0
DEFAULT_RECV_TIMEOUT_SEC = 120.0

# Maximum payload size: 512 MB (safeguard against corrupt length headers)
MAX_PAYLOAD_BYTES = 512 * 1024 * 1024


class MessageType(enum.IntEnum):
    """Wire protocol message types for gradient transport."""

    WEIGHTS = 1         # Coordinator → Peer: serialized model state_dict
    BATCH_DATA = 2      # Coordinator → Peer: serialized (inputs, targets)
    GRADIENTS = 3       # Peer → Coordinator: serialized gradient tensor list
    AVERAGED_GRADS = 4  # Coordinator → Peer: averaged gradients for weight sync
    ACK = 5             # Either direction: acknowledgement
    SHUTDOWN = 6        # Coordinator → Peer: graceful disconnect signal
    PEER_READY = 7      # Peer → Coordinator: registration / handshake


class TransportError(Exception):
    """Raised on transport-level failures (connection, framing, timeout)."""

    pass


# ── Wire-level framing ─────────────────────────────────────────────────────────


def _send_all(sock: socket.socket, data: bytes) -> None:
    """Reliably send all bytes over a socket."""
    total_sent = 0
    view = memoryview(data)
    while total_sent < len(data):
        sent = sock.send(view[total_sent:])
        if sent == 0:
            raise TransportError("Socket connection broken during send")
        total_sent += sent


def _recv_exact(sock: socket.socket, num_bytes: int) -> bytes:
    """Reliably receive exactly num_bytes from a socket."""
    chunks: list[bytes] = []
    remaining = num_bytes
    while remaining > 0:
        chunk = sock.recv(min(remaining, 65536))
        if not chunk:
            raise TransportError(
                f"Socket connection broken during recv (expected {num_bytes}, "
                f"got {num_bytes - remaining})"
            )
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def send_message(sock: socket.socket, msg_type: MessageType, payload: bytes) -> None:
    """Send a length-prefixed typed message over TCP.

    Frame format: [1B type][4B payload_len][payload]
    """
    header = struct.pack("!BI", int(msg_type), len(payload))
    _send_all(sock, header + payload)


def recv_message(sock: socket.socket) -> Tuple[MessageType, bytes]:
    """Receive a length-prefixed typed message from TCP.

    Returns:
        Tuple of (MessageType, payload bytes).
    """
    header = _recv_exact(sock, 5)
    raw_type, payload_len = struct.unpack("!BI", header)

    try:
        msg_type = MessageType(raw_type)
    except ValueError:
        raise TransportError(f"Unknown message type: {raw_type}")

    if payload_len > MAX_PAYLOAD_BYTES:
        raise TransportError(
            f"Payload too large: {payload_len} bytes (max {MAX_PAYLOAD_BYTES})"
        )

    payload = _recv_exact(sock, payload_len) if payload_len > 0 else b""
    return msg_type, payload


# ── Tensor serialization helpers ───────────────────────────────────────────────


def serialize_object(obj: Any) -> bytes:
    """Serialize tensors and plain containers (state_dicts, batches) to bytes."""
    buffer = io.BytesIO()
    torch.save(obj, buffer)
    return buffer.getvalue()


def deserialize_object(data: bytes, device: torch.device = torch.device("cpu")) -> Any:
    """Deserialize bytes received from the network, placing tensors on target device.

    The sender is unauthenticated, so only tensors and plain containers are
    accepted. ``weights_only=True`` stops a crafted pickle from running code
    (it needs torch >= 2.6; earlier versions have a known bypass, CVE-2025-32434).

    Raises:
        TransportError: If the payload is malformed or contains disallowed objects.
    """
    buffer = io.BytesIO(data)
    try:
        return torch.load(buffer, map_location=device, weights_only=True)
    except Exception as exc:
        raise TransportError(f"Rejected unsafe or malformed payload: {exc}") from exc


# ── Coordinator Transport Server ───────────────────────────────────────────────


@dataclass
class PeerConnection:
    """Tracks a connected peer worker."""

    peer_id: str
    sock: socket.socket
    address: Tuple[str, int]
    connected_at: float = field(default_factory=time.time)


class CoordinatorTransport:
    """Server-side transport running on the coordinator (rank 0) node.

    Accepts connections from peer workers, distributes data batches,
    collects computed gradients, and broadcasts averaged results.
    Thread-safe for concurrent peer I/O.
    """

    def __init__(
        self,
        bind_host: str = "0.0.0.0",
        bind_port: int = DEFAULT_TRANSPORT_PORT,
        expected_peers: int = 1,
        recv_timeout: float = DEFAULT_RECV_TIMEOUT_SEC,
    ) -> None:
        self._bind_host = bind_host
        self._bind_port = bind_port
        self._expected_peers = expected_peers
        self._recv_timeout = recv_timeout
        self._server_sock: Optional[socket.socket] = None
        self._peers: List[PeerConnection] = []
        self._lock = threading.Lock()
        self._is_running = False

    @property
    def peer_count(self) -> int:
        """Return the number of currently connected peers."""
        with self._lock:
            return len(self._peers)

    @property
    def is_ready(self) -> bool:
        """Return True if all expected peers have connected."""
        return self.peer_count >= self._expected_peers

    def start(self) -> None:
        """Bind and start listening for incoming peer connections."""
        self._server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)

        # Increase socket buffer sizes for gradient payloads
        self._server_sock.setsockopt(
            socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024
        )
        self._server_sock.setsockopt(
            socket.SOL_SOCKET, socket.SO_SNDBUF, 4 * 1024 * 1024
        )

        self._server_sock.bind((self._bind_host, self._bind_port))
        self._server_sock.listen(self._expected_peers + 2)
        self._server_sock.settimeout(1.0)  # Non-blocking accept loop
        self._is_running = True
        logger.info(
            "CoordinatorTransport listening on %s:%d (expecting %d peer(s))",
            self._bind_host,
            self._bind_port,
            self._expected_peers,
        )

    def wait_for_peers(self, timeout: float = DEFAULT_CONNECT_TIMEOUT_SEC) -> int:
        """Block until all expected peers have connected or timeout expires.

        Args:
            timeout: Maximum seconds to wait for peer connections.

        Returns:
            Number of peers that connected.

        Raises:
            TransportError: If timeout expires before all peers connect.
        """
        if self._server_sock is None:
            raise TransportError("Server not started. Call start() first.")

        deadline = time.time() + timeout
        logger.info(
            "Waiting for %d peer(s) to connect (timeout=%.0fs)...",
            self._expected_peers,
            timeout,
        )

        while not self.is_ready and time.time() < deadline:
            try:
                client_sock, addr = self._server_sock.accept()
                client_sock.settimeout(self._recv_timeout)

                # Increase client socket buffers
                client_sock.setsockopt(
                    socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024
                )
                client_sock.setsockopt(
                    socket.SOL_SOCKET, socket.SO_SNDBUF, 4 * 1024 * 1024
                )

                # Wait for PEER_READY handshake
                msg_type, payload = recv_message(client_sock)
                if msg_type != MessageType.PEER_READY:
                    logger.warning(
                        "Expected PEER_READY from %s, got %s — dropping",
                        addr,
                        msg_type.name,
                    )
                    client_sock.close()
                    continue

                peer_id = payload.decode("utf-8") if payload else f"peer-{addr[0]}"
                peer = PeerConnection(
                    peer_id=peer_id, sock=client_sock, address=addr
                )

                with self._lock:
                    self._peers.append(peer)

                # Acknowledge
                send_message(client_sock, MessageType.ACK, b"accepted")
                logger.info(
                    "Peer '%s' connected from %s:%d (%d/%d)",
                    peer_id,
                    addr[0],
                    addr[1],
                    self.peer_count,
                    self._expected_peers,
                )

            except socket.timeout:
                continue
            except Exception as exc:
                logger.warning("Error accepting peer connection: %s", exc)

        count = self.peer_count
        if count < self._expected_peers:
            logger.warning(
                "Peer wait timed out: %d/%d peers connected",
                count,
                self._expected_peers,
            )
        else:
            logger.info("All %d peer(s) connected and ready", count)
        return count

    def broadcast_weights(self, state_dict: Dict[str, torch.Tensor]) -> None:
        """Send model state_dict to all connected peers.

        Args:
            state_dict: Model parameters (from model.state_dict()).
        """
        payload = serialize_object(state_dict)
        logger.debug("Broadcasting weights to %d peer(s) (%.2f KB)", self.peer_count, len(payload) / 1024)
        with self._lock:
            for peer in self._peers:
                try:
                    send_message(peer.sock, MessageType.WEIGHTS, payload)
                except Exception as exc:
                    logger.error(
                        "Failed to send weights to peer '%s': %s", peer.peer_id, exc
                    )

    def distribute_batches_and_collect_gradients(
        self,
        peer_batches: List[Tuple[torch.Tensor, torch.Tensor]],
        timeout: Optional[float] = None,
    ) -> List[List[torch.Tensor]]:
        """Send a batch to each peer and collect their computed gradients.

        Args:
            peer_batches: List of (inputs, targets) tuples, one per peer.
            timeout: Receive timeout in seconds (defaults to self._recv_timeout).

        Returns:
            List of gradient tensor lists, one per peer (in connection order).
        """
        effective_timeout = timeout or self._recv_timeout
        collected_grads: List[List[torch.Tensor]] = []

        with self._lock:
            peers = list(self._peers)

        if len(peer_batches) != len(peers):
            raise TransportError(
                f"Batch count ({len(peer_batches)}) != peer count ({len(peers)})"
            )

        # 1. Send batch to each peer
        for peer, batch in zip(peers, peer_batches):
            payload = serialize_object(batch)
            try:
                send_message(peer.sock, MessageType.BATCH_DATA, payload)
            except Exception as exc:
                logger.error(
                    "Failed to send batch to peer '%s': %s", peer.peer_id, exc
                )
                # Submit zero gradients as fallback
                collected_grads.append([])
                continue

        # 2. Collect gradients from each peer
        for peer in peers:
            try:
                peer.sock.settimeout(effective_timeout)
                msg_type, payload = recv_message(peer.sock)
                if msg_type != MessageType.GRADIENTS:
                    logger.warning(
                        "Expected GRADIENTS from peer '%s', got %s",
                        peer.peer_id,
                        msg_type.name,
                    )
                    collected_grads.append([])
                    continue

                grads = deserialize_object(payload)
                collected_grads.append(grads)
                logger.debug(
                    "Received %d gradient tensors from peer '%s'",
                    len(grads),
                    peer.peer_id,
                )

            except Exception as exc:
                logger.error(
                    "Failed to receive gradients from peer '%s': %s",
                    peer.peer_id,
                    exc,
                )
                collected_grads.append([])

        return collected_grads

    def broadcast_averaged_gradients(
        self, averaged_grads: List[torch.Tensor]
    ) -> None:
        """Send averaged gradients to all peers so they can sync weights.

        Args:
            averaged_grads: List of averaged gradient tensors.
        """
        payload = serialize_object(averaged_grads)
        with self._lock:
            for peer in self._peers:
                try:
                    send_message(peer.sock, MessageType.AVERAGED_GRADS, payload)
                except Exception as exc:
                    logger.error(
                        "Failed to broadcast averaged grads to peer '%s': %s",
                        peer.peer_id,
                        exc,
                    )

    def shutdown(self) -> None:
        """Signal all peers to disconnect and close the server socket."""
        self._is_running = False
        logger.info("Shutting down CoordinatorTransport...")

        with self._lock:
            for peer in self._peers:
                try:
                    send_message(peer.sock, MessageType.SHUTDOWN, b"")
                    peer.sock.close()
                except Exception:
                    pass
            self._peers.clear()

        if self._server_sock:
            try:
                self._server_sock.close()
            except Exception:
                pass
            self._server_sock = None

        logger.info("CoordinatorTransport shutdown complete")


# ── Peer Transport Client ─────────────────────────────────────────────────────


class PeerTransport:
    """Client-side transport running on a peer worker node.

    Connects to the coordinator, receives batches, computes gradients
    locally using a model replica, and sends results back.
    """

    def __init__(
        self,
        coordinator_host: str,
        coordinator_port: int = DEFAULT_TRANSPORT_PORT,
        peer_id: str = "peer-worker",
        recv_timeout: float = DEFAULT_RECV_TIMEOUT_SEC,
    ) -> None:
        self._host = coordinator_host
        self._port = coordinator_port
        self._peer_id = peer_id
        self._recv_timeout = recv_timeout
        self._sock: Optional[socket.socket] = None
        self._device = torch.device("cpu")

    @property
    def is_connected(self) -> bool:
        return self._sock is not None

    def connect(self, timeout: float = DEFAULT_CONNECT_TIMEOUT_SEC) -> None:
        """Establish TCP connection to coordinator and complete handshake.

        Args:
            timeout: Connection timeout in seconds.
        """
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.settimeout(timeout)

        # Increase buffers for gradient payloads
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4 * 1024 * 1024)

        logger.info(
            "Peer '%s' connecting to coordinator at %s:%d...",
            self._peer_id,
            self._host,
            self._port,
        )

        try:
            self._sock.connect((self._host, self._port))
        except Exception as exc:
            self._sock = None
            raise TransportError(
                f"Failed to connect to coordinator at {self._host}:{self._port}: {exc}"
            ) from exc

        # Send handshake
        self._sock.settimeout(self._recv_timeout)
        send_message(
            self._sock, MessageType.PEER_READY, self._peer_id.encode("utf-8")
        )

        # Wait for ACK
        msg_type, payload = recv_message(self._sock)
        if msg_type != MessageType.ACK:
            self._sock.close()
            self._sock = None
            raise TransportError(
                f"Coordinator rejected handshake (got {msg_type.name})"
            )

        logger.info(
            "Peer '%s' connected to coordinator at %s:%d",
            self._peer_id,
            self._host,
            self._port,
        )

    def receive_weights(self) -> Dict[str, torch.Tensor]:
        """Receive model state_dict from coordinator.

        Returns:
            Model state_dict.
        """
        if not self._sock:
            raise TransportError("Not connected to coordinator")

        msg_type, payload = recv_message(self._sock)
        if msg_type == MessageType.SHUTDOWN:
            raise TransportError("Coordinator sent shutdown signal")
        if msg_type != MessageType.WEIGHTS:
            raise TransportError(f"Expected WEIGHTS, got {msg_type.name}")

        state_dict = deserialize_object(payload, self._device)
        logger.debug("Received model weights from coordinator")
        return state_dict

    def receive_batch(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Receive a data batch from coordinator.

        Returns:
            Tuple of (inputs, targets) tensors.
        """
        if not self._sock:
            raise TransportError("Not connected to coordinator")

        msg_type, payload = recv_message(self._sock)
        if msg_type == MessageType.SHUTDOWN:
            raise TransportError("Coordinator sent shutdown signal")
        if msg_type != MessageType.BATCH_DATA:
            raise TransportError(f"Expected BATCH_DATA, got {msg_type.name}")

        batch = deserialize_object(payload, self._device)
        logger.debug("Received batch from coordinator")
        return batch

    def send_gradients(self, gradients: List[torch.Tensor]) -> None:
        """Send computed gradient tensors to coordinator.

        Args:
            gradients: List of gradient tensors (one per model parameter).
        """
        if not self._sock:
            raise TransportError("Not connected to coordinator")

        payload = serialize_object(gradients)
        send_message(self._sock, MessageType.GRADIENTS, payload)
        logger.debug("Sent %d gradient tensors to coordinator", len(gradients))

    def receive_averaged_gradients(self) -> List[torch.Tensor]:
        """Receive averaged gradients from coordinator for weight synchronization.

        Returns:
            List of averaged gradient tensors.
        """
        if not self._sock:
            raise TransportError("Not connected to coordinator")

        msg_type, payload = recv_message(self._sock)
        if msg_type == MessageType.SHUTDOWN:
            raise TransportError("Coordinator sent shutdown signal")
        if msg_type != MessageType.AVERAGED_GRADS:
            raise TransportError(f"Expected AVERAGED_GRADS, got {msg_type.name}")

        grads = deserialize_object(payload, self._device)
        logger.debug("Received averaged gradients from coordinator")
        return grads

    def check_for_shutdown(self) -> bool:
        """Non-blocking check if coordinator has sent a shutdown signal."""
        if not self._sock:
            return True
        try:
            self._sock.setblocking(False)
            data = self._sock.recv(1, socket.MSG_PEEK)
            self._sock.setblocking(True)
            self._sock.settimeout(self._recv_timeout)
            return len(data) == 0
        except BlockingIOError:
            self._sock.setblocking(True)
            self._sock.settimeout(self._recv_timeout)
            return False
        except Exception:
            return True

    def close(self) -> None:
        """Close connection to coordinator."""
        if self._sock:
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None
            logger.info("Peer '%s' disconnected from coordinator", self._peer_id)


# ── Peer Worker Service ────────────────────────────────────────────────────────


class PeerWorkerService:
    """Autonomous training service that runs on a peer device.

    Connects to the coordinator, receives model weights and data batches,
    computes gradients locally, and sends them back. Runs until the
    coordinator sends a shutdown signal.
    """

    def __init__(
        self,
        coordinator_host: str,
        coordinator_port: int = DEFAULT_TRANSPORT_PORT,
        peer_id: str = "peer-worker",
        device: str = "cpu",
    ) -> None:
        self._transport = PeerTransport(
            coordinator_host=coordinator_host,
            coordinator_port=coordinator_port,
            peer_id=peer_id,
        )
        self._device = torch.device(device)
        self._model: Optional[torch.nn.Module] = None
        self._criterion: Optional[torch.nn.Module] = None
        self._optimizer: Optional[torch.optim.Optimizer] = None
        self._peer_id = peer_id

    def connect_and_initialize(
        self,
        model_factory: Any,
        loss_fn: str = "cross_entropy",
        lr: float = 0.001,
    ) -> None:
        """Connect to coordinator and prepare local model replica.

        Args:
            model_factory: Callable that creates a fresh nn.Module instance.
            loss_fn: Loss function name ('cross_entropy' or 'mse').
            lr: Learning rate for local optimizer.
        """
        self._transport.connect()

        # Receive initial model weights from coordinator
        state_dict = self._transport.receive_weights()

        # Build local model replica and load weights
        self._model = model_factory()
        self._model.load_state_dict(state_dict)
        self._model.to(self._device)

        # Set up local loss and optimizer
        if loss_fn == "mse":
            self._criterion = torch.nn.MSELoss()
        else:
            self._criterion = torch.nn.CrossEntropyLoss()

        self._optimizer = torch.optim.Adam(self._model.parameters(), lr=lr)

        logger.info(
            "PeerWorkerService '%s' initialized with model on %s",
            self._peer_id,
            self._device,
        )

    def run_training_loop(self) -> None:
        """Main training loop: receive batch → compute gradients → send back.

        Runs until coordinator sends a SHUTDOWN signal.
        """
        if self._model is None or self._criterion is None:
            raise TransportError("Service not initialized. Call connect_and_initialize() first.")

        step = 0
        logger.info("PeerWorkerService '%s' entering training loop", self._peer_id)

        while True:
            try:
                # 1. Receive batch from coordinator
                inputs, targets = self._transport.receive_batch()
                inputs = inputs.to(self._device)
                targets = targets.to(self._device)
                step += 1

                # 2. Local forward + backward
                self._model.train()
                self._optimizer.zero_grad()
                outputs = self._model(inputs)
                loss = self._criterion(outputs, targets)
                loss.backward()

                # 3. Extract and send gradients
                grads = []
                for param in self._model.parameters():
                    if param.grad is not None:
                        grads.append(param.grad.detach().clone())
                    else:
                        grads.append(torch.zeros_like(param.data))

                self._transport.send_gradients(grads)

                # 4. Receive averaged gradients and apply
                averaged_grads = self._transport.receive_averaged_gradients()
                for param, avg_grad in zip(self._model.parameters(), averaged_grads):
                    param.grad = avg_grad.to(self._device)
                self._optimizer.step()

                if step % 10 == 0:
                    logger.info(
                        "Peer '%s' step %d: loss=%.4f",
                        self._peer_id,
                        step,
                        loss.item(),
                    )

            except TransportError as exc:
                if "shutdown" in str(exc).lower():
                    logger.info(
                        "Peer '%s' received shutdown after %d steps", self._peer_id, step
                    )
                    break
                logger.error("Transport error on peer '%s': %s", self._peer_id, exc)
                break
            except Exception as exc:
                logger.error(
                    "Unexpected error on peer '%s' at step %d: %s",
                    self._peer_id,
                    step,
                    exc,
                )
                break

        self._transport.close()
        logger.info("PeerWorkerService '%s' stopped after %d steps", self._peer_id, step)
