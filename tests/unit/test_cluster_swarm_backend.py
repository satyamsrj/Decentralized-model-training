"""Unit tests for CustomSwarmBackend and gradient aggregation."""

import pytest
import torch
from p2p_ml_swarm.training.custom_swarm_backend import (
    CustomSwarmBackend,
    GradientAggregator,
    deserialize_bytes_to_tensors,
    serialize_tensors_to_bytes,
)
from p2p_ml_swarm.training.model_registry import build_synthetic_dataset, create_distributed_loaders, get_model_template


def test_gradient_aggregator():
    agg = GradientAggregator(expected_workers=2)
    assert not agg.is_ready

    # Worker 1 gradients
    g1 = [torch.tensor([2.0, 4.0]), torch.tensor([6.0])]
    agg.submit_gradient(g1)
    assert not agg.is_ready

    # Worker 2 gradients
    g2 = [torch.tensor([4.0, 6.0]), torch.tensor([8.0])]
    agg.submit_gradient(g2)
    assert agg.is_ready

    averaged = agg.reduce_mean()
    assert torch.allclose(averaged[0], torch.tensor([3.0, 5.0]))
    assert torch.allclose(averaged[1], torch.tensor([7.0]))
    assert not agg.is_ready


def test_serialization_roundtrip():
    tensors = [torch.randn(10, 10), torch.randn(5)]
    raw_bytes = serialize_tensors_to_bytes(tensors)
    assert len(raw_bytes) > 0

    restored = deserialize_bytes_to_tensors(raw_bytes, torch.device("cpu"))
    assert len(restored) == len(tensors)
    assert torch.allclose(restored[0], tensors[0])
    assert torch.allclose(restored[1], tensors[1])


def test_custom_swarm_backend_step_and_eval(tmp_path):
    template = get_model_template("mnist_cnn")
    model = template.model_factory()

    backend = CustomSwarmBackend(model=model)
    backend.setup(world_size=1, rank=0, rendezvous_endpoint="local", config={"learning_rate": 0.001})

    train_ds, val_ds = build_synthetic_dataset("mnist", num_samples=32)
    train_loader, val_loader = create_distributed_loaders(train_ds, val_ds, batch_size=16)

    batch = next(iter(train_loader))
    metrics = backend.train_step(batch, step_idx=1)
    assert metrics.step == 1
    assert metrics.train_loss > 0.0
    assert metrics.throughput_samples_per_sec > 0.0

    eval_res = backend.evaluate(val_loader)
    assert "val_loss" in eval_res
    assert "val_accuracy" in eval_res

    chk_path = tmp_path / "custom_chk.pt"
    chk_meta = backend.save_checkpoint(chk_path, metadata={"epoch": 1, "step": 1})
    assert chk_meta.checkpoint_path.exists()
    assert len(chk_meta.sha256_hash) == 64

    # Restore
    restored_meta = backend.load_checkpoint(chk_path)
    assert restored_meta["epoch"] == 1

    backend.teardown()
