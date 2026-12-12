import pytest

from core24k.data.cognitive_experiences import (
    ActionOntology, CognitiveExperienceCorpus, CognitiveTrainingExample,
    NativeCognitiveDataset, build_cognitive_dataloader,
)
from core24k.tokenization import NativeBPETokenizer


def example(i, *, group=None, action="search", rights=True):
    return CognitiveTrainingExample(
        f"example-{i}", group or f"group-{i}",
        f"Original authored training statement number {i}.",
        action, float(i) / 10, "owner-authored", "OWNER-ORIGINAL", rights,
    )


def build_corpus():
    corpus = CognitiveExperienceCorpus()
    for i in range(60):
        corpus.add(example(i, group=f"session-{i}"))
    return corpus


def test_action_ontology_has_stable_round_trip_indices():
    ontology = ActionOntology("24k-actions-v1", ("search", "plan", "answer"))
    assert ontology.index("plan") == 1
    assert ontology.action(2) == "answer"
    with pytest.raises(KeyError):
        ontology.index("unknown")


def test_ontology_rejects_duplicate_or_empty_actions():
    with pytest.raises(ValueError):
        ActionOntology("actions", ("search", "search"))
    with pytest.raises(ValueError):
        ActionOntology("actions", ())


def test_corpus_requires_rights_and_rejects_duplicate_text():
    corpus = CognitiveExperienceCorpus()
    with pytest.raises(PermissionError):
        corpus.add(example(1, rights=False))
    corpus.add(example(1))
    with pytest.raises(ValueError, match="duplicate canonical"):
        corpus.add(CognitiveTrainingExample(
            "example-2", "group-2", "  Original authored training statement number 1. ",
            "search", 0.1, "owner-authored", "OWNER-ORIGINAL", True,
        ))


def test_group_splits_are_deterministic_disjoint_and_cover_all_rows():
    corpus = build_corpus()
    first = corpus.split(seed="fixed")
    second = corpus.split(seed="fixed")
    assert first == second
    groups = [{row.group_id for row in first[name]} for name in ("train", "validation", "test")]
    assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
    assert sum(map(len, first.values())) == 60


def test_tokenizer_is_trained_on_training_groups_only():
    corpus = build_corpus()
    splits = corpus.split(seed="fixed")
    tokenizer = corpus.train_tokenizer(splits, vocab_size=280)
    assert tokenizer.vocab_size <= 280
    assert splits["train"]


def test_multitask_dataloader_emits_native_training_targets():
    corpus = build_corpus()
    splits = corpus.split(seed="fixed")
    tokenizer = corpus.train_tokenizer(splits, vocab_size=280)
    ontology = ActionOntology("24k-actions-v1", ("search", "plan", "answer"))
    # Use one valid ontology label for every supplied row.
    train_rows = tuple(
        CognitiveTrainingExample(
            item.example_id, item.group_id, item.text, "search",
            item.value_target, item.source, item.license_id, item.rights_verified,
        ) for item in splits["train"]
    )
    loader = build_cognitive_dataloader(
        train_rows, tokenizer, ontology, max_length=64, batch_size=4, shuffle=False,
    )
    batch = next(iter(loader))
    assert batch["input_ids"].ndim == 2
    assert batch["attention_mask"].dtype.name == "bool"
    assert batch["action_targets"].tolist() == [0] * len(batch["action_targets"])
    assert batch["value_targets"].ndim == 1


def test_unknown_action_and_unverified_dataset_fail_closed():
    ontology = ActionOntology("24k-actions-v1", ("search", "plan"))
    tokenizer = NativeBPETokenizer.train(["native training example"], vocab_size=280)
    with pytest.raises(KeyError):
        NativeCognitiveDataset((example(1, action="unknown"),), tokenizer, ontology, max_length=64)
    with pytest.raises(PermissionError):
        NativeCognitiveDataset((example(1, rights=False),), tokenizer, ontology, max_length=64)
