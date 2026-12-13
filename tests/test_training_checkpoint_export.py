"""Serving checkpoint export integration tests."""
import torch

from core24k.jobs.checkpoints import load_verified_checkpoint
from core24k.models.flow_dit import FlowDiT
from core24k.training.loop import ExponentialMovingAverage, export_verified_checkpoint


def test_ema_export_is_loadable_by_verified_native_checkpoint_loader(tmp_path):
    config = {
        "latent_channels": 2,
        "width": 16,
        "depth": 1,
        "heads": 2,
        "patch_size": 2,
        "context_dim": 8,
    }
    model = FlowDiT(**config)
    ema = ExponentialMovingAverage(model, decay=0.9)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(0.01)
    ema.update(model)

    checkpoint = tmp_path / "image.safetensors.pt"
    manifest = tmp_path / "image.manifest.json"
    exported = export_verified_checkpoint(
        checkpoint,
        manifest,
        model=model,
        ema=ema,
        training_steps=7,
        config=config,
    )

    loaded = load_verified_checkpoint(
        checkpoint,
        manifest,
        model=FlowDiT(**config),
        architecture_id=model.architecture_id,
        architecture_revision=model.architecture_revision,
    )
    assert loaded.proof.training_steps == 7
    assert loaded.proof.checkpoint_digest == exported["sha256"]
    assert loaded.config == config
    assert not loaded.model.training


def test_ema_export_rejects_untrained_or_mismatched_state(tmp_path):
    model = FlowDiT(latent_channels=2, width=16, depth=1, heads=2, patch_size=2, context_dim=8)
    ema = ExponentialMovingAverage(model, decay=0.9)
    try:
        export_verified_checkpoint(
            tmp_path / "model.pt",
            tmp_path / "manifest.json",
            model=model,
            ema=ema,
            training_steps=0,
            config={},
        )
    except ValueError as exc:
        assert "positive integer" in str(exc)
    else:
        raise AssertionError("zero training steps must not produce a serving checkpoint")
