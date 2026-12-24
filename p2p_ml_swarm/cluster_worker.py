"""Run this computer as a training worker for another computer's cluster.

Usage:
    python -m p2p_ml_swarm.cluster_worker --coordinator 192.168.10.1

Registers with the coordinator's web dashboard, then joins each training run
that is launched there until stopped with Ctrl+C.
"""

from __future__ import annotations

import argparse
import json
import logging
import socket
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Dict, Optional

import torch

from p2p_ml_swarm.agent.hardware_probe import probe_hardware
from p2p_ml_swarm.networking.gradient_transport import (
    DEFAULT_TRANSPORT_PORT,
    PeerWorkerService,
    TransportError,
)
from p2p_ml_swarm.training.model_registry import get_model_template

logger = logging.getLogger(__name__)

POLL_INTERVAL_SEC = 1.0
REGISTER_INTERVAL_SEC = 10.0
JOIN_TIMEOUT_SEC = 60.0


class ClusterWorker:
    """Registers with a coordinator and trains in every run it starts."""

    def __init__(
        self,
        coordinator: str,
        http_port: int = 8000,
        transport_port: int = DEFAULT_TRANSPORT_PORT,
        name: Optional[str] = None,
        device: Optional[str] = None,
    ) -> None:
        self._coordinator = coordinator
        self._http_port = http_port
        self._transport_port = transport_port
        self._name = name or socket.gethostname()
        self.worker_id = f"worker-{self._name.lower()}"
        self._device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._stop = threading.Event()

    def _request(self, path: str, body: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """GET a coordinator endpoint, or POST to it when a body is given."""
        request = urllib.request.Request(
            f"http://{self._coordinator}:{self._http_port}{path}",
            data=None if body is None else json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=10.0) as response:
            return json.load(response)

    def _local_ip(self) -> str:
        """Return this computer's address on the link that reaches the coordinator."""
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect((self._coordinator, self._http_port))  # UDP: sends nothing
            return sock.getsockname()[0]

    def register(self) -> None:
        """Enroll, or refresh the enrolment, with measured hardware values."""
        report = probe_hardware()
        self._request(
            "/v1/workers/enroll",
            {
                "worker_id": self.worker_id,
                "hostname": self._name,
                "ip_address": self._local_ip(),
                # Not "OFFLINE_USB": the dashboard removes those unless it sees a USB link
                "connection_mode": "LAN",
                "os_name": f"{report.os_name} {report.os_release}",
                "telemetry": {
                    "cpu_count_logical": report.cpu_count_logical,
                    "cpu_percent": report.cpu_percent,
                    "ram_total_gb": report.ram_total_gb,
                    "ram_used_gb": report.ram_used_gb,
                    "disk_free_gb": report.disk_free_gb,
                },
            },
        )

    def _keep_registered(self) -> None:
        while not self._stop.wait(REGISTER_INTERVAL_SEC):
            try:
                self.register()
            except OSError as exc:
                logger.warning("Coordinator is not reachable: %s", exc)

    def _train(self, status: Dict[str, Any]) -> None:
        """Join one run and compute gradients until the coordinator ends it."""
        template = get_model_template(status["model"])
        deadline = time.monotonic() + JOIN_TIMEOUT_SEC
        while True:
            service = PeerWorkerService(
                self._coordinator, self._transport_port, self.worker_id, self._device
            )
            try:
                service.connect_and_initialize(
                    template.model_factory, lr=status["learning_rate"]
                )
                break
            except TransportError:
                # The coordinator may still be opening its training port
                if time.monotonic() >= deadline or self._stop.wait(POLL_INTERVAL_SEC):
                    raise
        logger.info("Joined run %s (%s)", status["run_id"], status["model"])
        service.run_training_loop()

    def run(self) -> None:
        """Serve training runs until stopped."""
        self.register()
        logger.info(
            "Registered '%s' with %s. Launch training from the dashboard; Ctrl+C to stop.",
            self.worker_id,
            self._coordinator,
        )
        threading.Thread(target=self._keep_registered, daemon=True).start()

        last_run_id = None
        try:
            while not self._stop.wait(POLL_INTERVAL_SEC):
                try:
                    status = self._request("/v1/training/status")
                    if not status["is_training"] or status["run_id"] == last_run_id:
                        continue
                    if status["preflight"]["status"] != "PASSED":
                        continue
                    last_run_id = status["run_id"]
                    self._train(status)
                except (OSError, TransportError) as exc:
                    logger.warning("%s", exc)
        finally:
            self.stop()

    def stop(self) -> None:
        """Stop serving and leave the cluster."""
        if self._stop.is_set():
            return
        self._stop.set()
        try:
            self._request(f"/v1/workers/{self.worker_id}/leave", {})
        except OSError as exc:
            logger.warning("Could not tell the coordinator we left: %s", exc)


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Join a cluster as a training worker")
    parser.add_argument("--coordinator", required=True, help="Coordinator's IP address")
    parser.add_argument("--port", type=int, default=8000, help="Dashboard port")
    parser.add_argument("--transport-port", type=int, default=DEFAULT_TRANSPORT_PORT)
    parser.add_argument("--name", help="Worker name (default: this computer's name)")
    parser.add_argument("--device", help="cpu or cuda (default: detect)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    worker = ClusterWorker(
        args.coordinator, args.port, args.transport_port, args.name, args.device
    )
    try:
        worker.run()
    except KeyboardInterrupt:
        logger.info("Stopped.")
    except OSError as exc:
        parser.exit(
            1,
            f"Cannot reach the dashboard at {args.coordinator}:{args.port}: {exc}\n"
            "Check the cable, the IP address and the coordinator's firewall.\n",
        )


if __name__ == "__main__":
    main()
