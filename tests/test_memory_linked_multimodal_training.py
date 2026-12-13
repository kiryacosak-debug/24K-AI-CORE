import torch
import pytest

from core24k.data.cognitive_experiences import ActionOntology, CognitiveTrainingExample
from core24k.data.multimodal_experiences import build_memory_linked_multimodal_dataloader
from core24k.tokenization import NativeBPETokenizer


def _example(example_id: str) -> CognitiveTrainingExample:
    return CognitiveTrainingExample(
        example_id=example_id, group_id=example_id, text=f"object moves {example_id}",
        action_id="observe", value_target=0.25, source="licensed-dataset",
        license_id="CC-BY-4.0", rights_verified=True,
    )


def test_memory_asset_references_resolve_into_joint_text_image_video_batch():
    examples = (_example("a"), _example("b"))
    tokenizer = NativeBPETokenizer.train((item.text for item in examples), vocab_size=300)
    ontology = ActionOntology("actions-v1", ("observe",))
    visual_calls = []
    video_calls = []

    def resolve_visual(refs):
        visual_calls.append(dict(refs))
        return {"identity": torch.tensor([[0.1, 0.2, 0.3]])}

    def resolve_video(refs):
        video_calls.append(dict(refs))
        return torch.zeros(3, 2, 8, 8)

    loader = build_memory_linked_multimodal_dataloader(
        examples,
        visual_asset_refs={"a": {"face_reference_id": "face-a"}, "b": {"face_reference_id": "face-b"}},
        video_asset_refs={"a": {"clip_reference_id": "clip-a"}, "b": {"clip_reference_id": "clip-b"}},
        resolve_visual_features=resolve_visual,
        resolve_video_clip=resolve_video,
        tokenizer=tokenizer, ontology=ontology, visual_input_dims={"identity": 3},
        batch_size=2, shuffle=False,
    )
    batch = next(iter(loader))
    assert batch["input_ids"].shape[0] == 2
    assert batch["visual_identity"].shape == (2, 1, 3)
    assert batch["video_clip"].shape == (2, 3, 2, 8, 8)
    assert len(visual_calls) == len(video_calls) == 2


def test_memory_asset_references_reject_missing_or_cross_experience_links():
    examples = (_example("a"), _example("b"))
    tokenizer = NativeBPETokenizer.train((item.text for item in examples), vocab_size=300)
    ontology = ActionOntology("actions-v1", ("observe",))
    with pytest.raises(ValueError, match="cover every example"):
        build_memory_linked_multimodal_dataloader(
            examples, visual_asset_refs={"a": {"face_reference_id": "face-a"}},
            video_asset_refs=None, resolve_visual_features=lambda refs: {"identity": torch.ones(1, 3)},
            resolve_video_clip=None, tokenizer=tokenizer, ontology=ontology,
            visual_input_dims={"identity": 3},
        )
    with pytest.raises(ValueError, match="unknown experience ID"):
        build_memory_linked_multimodal_dataloader(
            examples, visual_asset_refs={"a": {"face_reference_id": "face-a"}, "x": {"face_reference_id": "face-x"}},
            video_asset_refs=None, resolve_visual_features=lambda refs: {"identity": torch.ones(1, 3)},
            resolve_video_clip=None, tokenizer=tokenizer, ontology=ontology,
            visual_input_dims={"identity": 3},
        )
