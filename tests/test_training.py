import pytest
torch = pytest.importorskip("torch")
from core24k.models.flow_dit import FlowDiT
from core24k.training.loop import (TrainingConfig, ExponentialMovingAverage,
    build_optimizer, build_scheduler, train_epoch, save_checkpoint, load_checkpoint)

def test_full_parameter_training_step_and_resume(tmp_path):
    device = torch.device("cpu")
    model = FlowDiT(latent_channels=4, width=32, depth=1, heads=4,
                    patch_size=2, context_dim=24)
    config = TrainingConfig(learning_rate=1e-3, warmup_steps=0, total_steps=10,
                            precision="fp32", ema_decay=.9)
    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, config)
    ema = ExponentialMovingAverage(model, config.ema_decay)
    batches = [{"latents": torch.randn(2, 4, 8, 8),
                "context": torch.randn(2, 3, 24)}]
    metrics = train_epoch(model, batches, optimizer, scheduler, ema, config, device=device)
    assert metrics["batches"] == 1
    checkpoint = tmp_path / "resume.pt"
    save_checkpoint(checkpoint, model=model, optimizer=optimizer,
                    scheduler=scheduler, ema=ema, step=7, config=config)
    restored = FlowDiT(latent_channels=4, width=32, depth=1, heads=4,
                       patch_size=2, context_dim=24)
    opt2 = build_optimizer(restored, config)
    sch2 = build_scheduler(opt2, config)
    ema2 = ExponentialMovingAverage(restored, config.ema_decay)
    assert load_checkpoint(checkpoint, model=restored, optimizer=opt2,
                           scheduler=sch2, ema=ema2) == 7
    for left, right in zip(model.parameters(), restored.parameters()):
        assert torch.allclose(left, right)


def test_training_consumes_visual_condition_batches():
    device = torch.device("cpu")
    model = FlowDiT(latent_channels=4, width=32, depth=1, heads=4,
                    patch_size=2, context_dim=12, visual_context_dims={"identity": 8})
    config = TrainingConfig(learning_rate=1e-3, warmup_steps=0, total_steps=10,
                            precision="fp32", ema_decay=.9)
    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, config)
    ema = ExponentialMovingAverage(model, config.ema_decay)
    batches = [{
        "latents": torch.randn(2, 4, 8, 8),
        "context": torch.randn(2, 3, 12),
        "visual_contexts": {"identity": torch.randn(2, 2, 8)},
        "visual_masks": {"identity": torch.ones(2, 2, dtype=torch.bool)},
    }]
    metrics = train_epoch(model, batches, optimizer, scheduler, ema, config, device=device)
    assert metrics["batches"] == 1


def test_training_optimizes_visual_tokenizer_with_flow_dit():
    device = torch.device("cpu")
    model = FlowDiT(latent_channels=4, width=32, depth=1, heads=4,
                    patch_size=2, context_dim=12,
                    visual_context_dims={"identity": 8, "pose": 6},
                    visual_input_dims={"identity": 16, "pose": 3})
    config = TrainingConfig(learning_rate=1e-3, warmup_steps=0, total_steps=10,
                            precision="fp32", ema_decay=.9)
    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, config)
    ema = ExponentialMovingAverage(model, config.ema_decay)
    batches = [{
        "latents": torch.randn(2, 4, 8, 8),
        "context": torch.randn(2, 3, 12),
        "visual_inputs": {
            "identity": torch.randn(2, 16),
            "pose": torch.tensor([[[.5, .2, .9], [.3, .7, .8]]] * 2),
        },
    }]
    before = model.visual_tokenizer.encoders["identity"].network[1].weight.detach().clone()
    train_epoch(model, batches, optimizer, scheduler, ema, config, device=device)
    after = model.visual_tokenizer.encoders["identity"].network[1].weight.detach()
    assert not torch.equal(before, after)
