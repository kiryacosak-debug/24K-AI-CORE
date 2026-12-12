import pytest
import torch

from core24k.data.cognitive_experiences import ActionOntology, build_cognitive_dataloader
from core24k.data.cognitive_experiences import CognitiveExperienceCorpus, CognitiveTrainingExample
from core24k.models.cognitive_core import NativeCognitiveCore
from core24k.tokenization import NativeBPETokenizer
from core24k.training.evaluation import evaluate_cognitive_capabilities


def build_loader():
    corpus = CognitiveExperienceCorpus()
    for i in range(24):
        corpus.add(CognitiveTrainingExample(
            f"e-{i}", f"g-{i}", f"Owner-authored state observation {i}",
            "search" if i % 2 == 0 else "answer", i / 24,
            "owner", "OWNER-ORIGINAL", True,
        ))
    splits = corpus.split(seed="eval")
    tokenizer = NativeBPETokenizer.train(
        (item.text for item in splits["train"]), vocab_size=280
    )
    ontology = ActionOntology("eval-actions-v1", ("search", "answer"))
    return build_cognitive_dataloader(
        splits["test"], tokenizer, ontology, max_length=64, batch_size=4, shuffle=False,
    ), tokenizer, ontology


def test_evaluator_reports_action_and_value_metrics_and_restores_mode():
    loader, tokenizer, ontology = build_loader()
    model = NativeCognitiveCore(
        vocab_size=tokenizer.vocab_size, width=32, depth=1, heads=4,
        max_sequence_length=64, num_actions=ontology.size,
        pad_token_id=tokenizer.PAD_ID,
    )
    model.train()
    metrics = evaluate_cognitive_capabilities(
        model, loader, ontology=ontology, device=torch.device("cpu")
    )
    assert metrics.examples > 0
    assert 0.0 <= metrics.action_accuracy <= 1.0
    assert metrics.value_mae >= 0.0
    assert metrics.value_rmse >= 0.0
    assert metrics.per_action_accuracy
    assert model.training


def test_evaluator_rejects_mismatched_action_ontology():
    loader, tokenizer, _ = build_loader()
    model = NativeCognitiveCore(
        vocab_size=tokenizer.vocab_size, width=32, depth=1, heads=4,
        max_sequence_length=64, num_actions=3, pad_token_id=tokenizer.PAD_ID,
    )
    with pytest.raises(ValueError, match="ontology size"):
        evaluate_cognitive_capabilities(
            model, loader, ontology=ActionOntology("wrong", ("search", "answer")),
            device=torch.device("cpu"),
        )
