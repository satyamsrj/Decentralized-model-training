"""Distributed training backends and model registry package."""

from p2p_ml_swarm.training.base import CheckpointMetadata, StepMetrics, TrainingBackend
from p2p_ml_swarm.training.custom_swarm_backend import CustomSwarmBackend, GradientAggregator
from p2p_ml_swarm.training.ddp_backend import DDPBackend
from p2p_ml_swarm.training.model_registry import (
    MODEL_REGISTRY,
    build_synthetic_dataset,
    create_distributed_loaders,
    get_model_template,
)

__all__ = [
    "TrainingBackend",
    "StepMetrics",
    "CheckpointMetadata",
    "CustomSwarmBackend",
    "GradientAggregator",
    "DDPBackend",
    "MODEL_REGISTRY",
    "get_model_template",
    "build_synthetic_dataset",
    "create_distributed_loaders",
]
