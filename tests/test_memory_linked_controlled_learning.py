import torch

from core24k.data.cognitive_experiences import ActionOntology, CognitiveExperienceCorpus, CognitiveTrainingExample
from core24k.data.multimodal_experiences import VisualFeatureRecord, VideoFeatureRecord
from core24k.models.cognitive_core import NativeCognitiveCore
from core24k.training.controlled_learning import learn_and_promote


def test_controlled_learning_resolves_persisted_episode_assets_into_native_loaders(monkeypatch):
    corpus = CognitiveExperienceCorpus()
    for index in range(10):
        corpus.add(CognitiveTrainingExample(
            example_id=f"e{index}", group_id=f"g{index}",
            text=f"the object moves {index}", action_id="observe",
            value_target=0.1, source="licensed", license_id="CC-BY-4.0",
            rights_verified=True,
        ))
    tokenizer = __import__("core24k.tokenization", fromlist=["NativeBPETokenizer"]).NativeBPETokenizer.train(
        (item.text for item in corpus.examples()), vocab_size=300,
    )
    model = NativeCognitiveCore(vocab_size=max(300, tokenizer.vocab_size), width=32, depth=1,
                                heads=4, max_sequence_length=64, visual_input_dims={"identity": 3}, num_actions=1)
    captured = {}

    def fake_promote(active_model, *, train_candidate, test_batches_factory, ontology, device, policy):
        train_candidate(active_model)
        train_batches = list(test_batches_factory())
        captured["test"] = train_batches
        return type("Result", (), {"promoted": False})()

    def fake_fit(model, train_batches, validation_batches, optimizer, *, device, config, checkpoint_path):
        captured["train"] = list(train_batches)
        captured["validation"] = list(validation_batches)
        return [{"loss": 1.0}]

    monkeypatch.setattr("core24k.training.controlled_learning.promote_cognitive_candidate", fake_promote)
    monkeypatch.setattr("core24k.training.controlled_learning.fit_cognitive_core", fake_fit)

    result = learn_and_promote(
        model, corpus, ontology=ActionOntology("actions", ("observe",)),
        device=torch.device("cpu"), tokenizer=tokenizer,
        visual_input_dims={"identity": 3},
        visual_asset_refs={item.example_id: {"face_reference_id": f"face-{item.example_id}"} for item in corpus.examples()},
        video_asset_refs={item.example_id: {"clip_reference_id": f"clip-{item.example_id}"} for item in corpus.examples()},
        resolve_visual_features=lambda refs: {"identity": torch.ones(1, 3)},
        resolve_video_clip=lambda refs: torch.zeros(3, 2, 16, 16),
    )
    assert result.training_examples_used > 0
    assert captured["train"][0]["visual_identity"].shape[-1] == 3
    assert captured["train"][0]["video_clip"].shape[1] == 3
    assert captured["validation"][0]["video_clip"].shape[1] == 3
    assert captured["test"][0]["visual_identity"].shape[-1] == 3
