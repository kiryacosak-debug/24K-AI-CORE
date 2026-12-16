import pytest

torch = pytest.importorskip("torch")

from core24k.models.cognitive_core import NativeCognitiveCore
from core24k.training.cognitive_loop import (
    CognitiveTrainingConfig,
    evaluate_cognitive,
    fit_cognitive_core,
    load_cognitive_checkpoint,
    save_cognitive_checkpoint,
    train_cognitive_epoch,
)


def make_model():
    torch.manual_seed(4)
    return NativeCognitiveCore(
        vocab_size=280, width=32, depth=1, heads=4,
        max_sequence_length=16, num_actions=4, pad_token_id=256,
    )


def batches():
    return [
        {
            "input_ids": torch.tensor([[257, 10, 11, 258], [257, 12, 258, 256]]),
            "attention_mask": torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0]], dtype=torch.bool),
        },
        {
            "input_ids": torch.tensor([[257, 13, 14, 258]]),
            "attention_mask": torch.ones(1, 4, dtype=torch.bool),
        },
    ]


def test_train_epoch_updates_model_and_reports_metrics():
    model = make_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    before = model.token_embedding.weight.detach().clone()
    metrics = train_cognitive_epoch(
        model, batches(), optimizer, device=torch.device("cpu")
    )
    assert metrics["batches"] == 2
    assert metrics["loss"] > 0
    assert not torch.equal(before, model.token_embedding.weight.detach())


def test_evaluation_does_not_update_parameters_or_leave_model_in_eval():
    model = make_model()
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    before = [p.detach().clone() for p in model.parameters()]
    metrics = evaluate_cognitive(model, batches(), device=torch.device("cpu"))
    assert metrics["loss"] > 0
    assert model.training
    assert all(torch.equal(a, b) for a, b in zip(before, model.parameters()))


def test_checkpoint_roundtrip_restores_model_optimizer_and_counters(tmp_path):
    model = make_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    train_cognitive_epoch(model, batches(), optimizer, device=torch.device("cpu"))
    path = tmp_path / "24k-core.pt"
    config = CognitiveTrainingConfig(epochs=2)
    save_cognitive_checkpoint(
        path, model=model, optimizer=optimizer, epoch=2,
        global_step=7, config=config, validation_loss=1.25,
    )
    restored = make_model()
    restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=1e-3)
    result = load_cognitive_checkpoint(
        path, model=restored, optimizer=restored_optimizer
    )
    assert result == (2, 7, 1.25)
    assert all(torch.equal(a, b) for a, b in zip(model.parameters(), restored.parameters()))


def test_checkpoint_rejects_different_architecture(tmp_path):
    model = make_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    path = tmp_path / "core.pt"
    save_cognitive_checkpoint(
        path, model=model, optimizer=optimizer, epoch=0,
        global_step=0, config=CognitiveTrainingConfig(),
    )
    other = NativeCognitiveCore(
        vocab_size=280, width=32, depth=2, heads=4,
        max_sequence_length=16, num_actions=4, pad_token_id=256,
    )
    other_optimizer = torch.optim.AdamW(other.parameters(), lr=1e-3)
    with pytest.raises(ValueError, match="architecture"):
        load_cognitive_checkpoint(path, model=other, optimizer=other_optimizer)


def test_fit_saves_best_validation_checkpoint(tmp_path):
    model = make_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    path = tmp_path / "best.pt"
    history = fit_cognitive_core(
        model, batches(), batches(), optimizer,
        device=torch.device("cpu"),
        config=CognitiveTrainingConfig(epochs=2),
        checkpoint_path=path,
    )
    assert len(history) == 2
    assert path.exists()
    assert history[-1]["validation_loss"] > 0


def test_config_rejects_invalid_epochs():
    with pytest.raises(ValueError):
        CognitiveTrainingConfig(epochs=0).validate()



def test_multi_epoch_fit_rejects_one_shot_iterators(tmp_path):
    model = make_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    with pytest.raises(ValueError, match="re-iterable training loader"):
        fit_cognitive_core(
            model, iter(batches()), batches(), optimizer,
            device=torch.device("cpu"),
            config=CognitiveTrainingConfig(epochs=2),
            checkpoint_path=tmp_path / "best.pt",
        )



def test_joint_language_video_and_persistent_memory_retrieval_loss():
    from core24k.training.cognition import cognitive_training_loss

    model = make_model()
    batch = {
        "input_ids": torch.tensor([[257, 10, 11, 258], [257, 12, 13, 258]]),
        "attention_mask": torch.ones(2, 4, dtype=torch.bool),
        "video_clip": torch.rand(2, 3, 4, 32, 32),
        "memory_keys": torch.rand(2, 3, 32),
        "memory_values": torch.rand(2, 3, 32),
        "memory_mask": torch.tensor([[1, 1, 0], [1, 1, 1]], dtype=torch.bool),
        "memory_target_indices": torch.tensor([1, 2]),
    }
    losses = cognitive_training_loss(model, batch)
    assert torch.isfinite(losses["loss"])
    assert losses["memory_retrieval_loss"] > 0
    assert losses["temporal_order_loss"] > 0
    losses["loss"].backward()
    assert model.associative_memory.query.weight.grad is not None


def test_memory_retrieval_targets_cannot_point_to_masked_slots():
    from core24k.training.cognition import cognitive_training_loss

    model = make_model()
    batch = {
        "input_ids": torch.tensor([[257, 10, 11, 258], [257, 12, 13, 258]]),
        "attention_mask": torch.ones(2, 4, dtype=torch.bool),
        "memory_keys": torch.rand(2, 2, 32),
        "memory_values": torch.rand(2, 2, 32),
        "memory_mask": torch.tensor([[1, 0], [1, 1]], dtype=torch.bool),
        "memory_target_indices": torch.tensor([1, 0]),
    }
    with pytest.raises(ValueError, match="valid, unmasked"):
        cognitive_training_loss(model, batch)
