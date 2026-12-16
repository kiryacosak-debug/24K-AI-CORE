import pytest
torch = pytest.importorskip("torch")

from core24k.data.cognitive_experiences import ActionOntology, CognitiveTrainingExample
from core24k.data.multimodal_experiences import (
    VisualFeatureRecord, build_cognitive_multimodal_dataloader,
)
from core24k.models.cognitive_core import NativeCognitiveCore
from core24k.tokenization import NativeBPETokenizer
from core24k.training.cognition import train_cognitive_step


def examples_and_records(count=6):
    examples = tuple(CognitiveTrainingExample(
        f"e-{i}", f"group-{i}", f"Visual scene description number {i}",
        "inspect" if i % 2 == 0 else "act", i / count,
        "owner-captured-and-cleared", "OWNER-ORIGINAL", True,
    ) for i in range(count))
    records = tuple(VisualFeatureRecord(
        item.example_id,
        {
            "identity": torch.full((8,), float(index) / count),
            "pose": torch.tensor([[.2, .3, .9], [.7, .8, .8]]),
            "depth": torch.full((1, 8, 8), float(index) / count),
            "edit": torch.zeros(1, 8, 8),
        },
        item.source, item.license_id, True,
    ) for index, item in enumerate(examples))
    return examples, records


def test_multimodal_loader_batches_visual_features_with_text_targets():
    examples, records = examples_and_records()
    tokenizer = NativeBPETokenizer.train((item.text for item in examples), vocab_size=280)
    ontology = ActionOntology("multimodal-actions-v1", ("inspect", "act"))
    loader = build_cognitive_multimodal_dataloader(
        examples, records, tokenizer, ontology,
        visual_input_dims={"identity": 8, "pose": 3, "depth": 1, "edit": 1},
        batch_size=3, shuffle=False,
    )
    batch = next(iter(loader))
    assert batch["input_ids"].shape[0] == 3
    assert batch["visual_identity"].shape == (3, 8)
    assert batch["visual_pose"].shape == (3, 2, 3)
    assert batch["visual_depth"].shape == (3, 1, 8, 8)
    assert batch["visual_edit"].shape == (3, 1, 8, 8)
    model = NativeCognitiveCore(
        vocab_size=tokenizer.vocab_size, width=32, depth=1, heads=4,
        max_sequence_length=128, num_actions=ontology.size,
        pad_token_id=tokenizer.PAD_ID,
        visual_input_dims={"identity": 8, "pose": 3, "depth": 1, "edit": 1},
    )
    output = model(
        batch["input_ids"], attention_mask=batch["attention_mask"],
        visual_inputs={name.removeprefix("visual_"): value
                       for name, value in batch.items() if name.startswith("visual_")},
    )
    assert output.action_logits.shape == (3, ontology.size)


def test_raw_rgb_multimodal_loader_reaches_native_trainable_image_branch():
    examples, _ = examples_and_records(4)
    records = tuple(VisualFeatureRecord(
        item.example_id, {"image": torch.rand(3, 16, 16)},
        item.source, item.license_id, True,
    ) for item in examples)
    tokenizer = NativeBPETokenizer.train((item.text for item in examples), vocab_size=280)
    ontology = ActionOntology("rgb-actions", ("inspect", "act"))
    loader = build_cognitive_multimodal_dataloader(
        examples, records, tokenizer, ontology,
        visual_input_dims={"image": 3}, batch_size=2, shuffle=False,
    )
    batch = next(iter(loader))
    model = NativeCognitiveCore(
        vocab_size=tokenizer.vocab_size, width=32, depth=1, heads=4,
        max_sequence_length=64, num_actions=ontology.size,
        pad_token_id=tokenizer.PAD_ID, visual_input_dims={"image": 3},
        image_patch_size=8, max_image_patches=4,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    before = model.visual_tokenizer.encoders["image"].projection.weight.detach().clone()
    metrics = train_cognitive_step(model, batch, optimizer)
    assert metrics["loss"] > 0
    assert not torch.equal(before, model.visual_tokenizer.encoders["image"].projection.weight.detach())


def test_multimodal_dataset_rejects_provenance_mismatch_and_unverified_rights():
    examples, records = examples_and_records(2)
    tokenizer = NativeBPETokenizer.train((item.text for item in examples), vocab_size=280)
    ontology = ActionOntology("actions", ("inspect", "act"))
    bad = list(records)
    bad[0] = VisualFeatureRecord(
        bad[0].example_id, bad[0].features, "different-source", bad[0].license_id, True
    )
    with pytest.raises(PermissionError, match="provenance"):
        build_cognitive_multimodal_dataloader(
            examples, bad, tokenizer, ontology,
            visual_input_dims={"identity": 8, "pose": 3, "depth": 1, "edit": 1},
            shuffle=False,
        )
    with pytest.raises(PermissionError, match="verified usage rights"):
        VisualFeatureRecord("bad", {"identity": torch.ones(8)}, "src", "lic", False)


def test_multimodal_dataset_rejects_missing_records_and_bad_dimensions():
    examples, records = examples_and_records(2)
    tokenizer = NativeBPETokenizer.train((item.text for item in examples), vocab_size=280)
    ontology = ActionOntology("actions", ("inspect", "act"))
    with pytest.raises(ValueError, match="match every example"):
        build_cognitive_multimodal_dataloader(
            examples, records[:1], tokenizer, ontology,
            visual_input_dims={"identity": 8, "pose": 3, "depth": 1, "edit": 1},
            shuffle=False,
        )
    with pytest.raises(ValueError, match="dimension"):
        build_cognitive_multimodal_dataloader(
            examples, records, tokenizer, ontology,
            visual_input_dims={"identity": 9, "pose": 3, "depth": 1, "edit": 1},
            shuffle=False,
        )


def test_multimodal_dataset_rejects_inconsistent_tensor_shapes():
    examples, records = examples_and_records(2)
    altered = VisualFeatureRecord(
        records[1].example_id,
        {**records[1].features, "pose": torch.zeros(3, 3)},
        records[1].source, records[1].license_id, True,
    )
    tokenizer = NativeBPETokenizer.train((item.text for item in examples), vocab_size=280)
    with pytest.raises(ValueError, match="batch-compatible"):
        build_cognitive_multimodal_dataloader(
            examples, [records[0], altered], tokenizer,
            ActionOntology("actions", ("inspect", "act")),
            visual_input_dims={"identity": 8, "pose": 3, "depth": 1, "edit": 1},
            shuffle=False,
        )
