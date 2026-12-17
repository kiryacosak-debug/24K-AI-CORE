from datetime import datetime, timezone

import torch

from core24k.cognition.beliefs import Evidence, Proposition
from core24k.memory.cognitive import CognitiveMemory
from core24k.memory.semantic import Concept, SemanticRelation
from core24k.models.cognitive_core import NativeCognitiveCore
from core24k.tokenization import NativeBPETokenizer
from core24k.training.cognition import cognitive_training_loss
from core24k.training.controlled_learning import (
    _SemanticGraphBatches, _build_verified_semantic_graph,
)


def test_controlled_learning_builds_native_memory_bank_from_supported_semantics():
    memory = CognitiveMemory()
    for concept in (
        Concept("core", "24K Core", "system"),
        Concept("memory", "Memory", "module"),
        Concept("planner", "Planner", "module"),
        Concept("reasoning", "Reasoning", "capability"),
    ):
        memory.add_concept(concept)

    now = datetime(2026, 12, 13, tzinfo=timezone.utc)
    supported = Proposition("24K Core", "contains", "Memory")
    second_supported = Proposition("Memory", "supports", "Planner")
    contested = Proposition("Planner", "uses", "Reasoning")
    memory.add_evidence(Evidence("support-1", supported, "review-a", 0.95, now))
    memory.add_evidence(Evidence("support-3", second_supported, "review-d", 0.92, now))
    memory.add_evidence(Evidence("support-2", contested, "review-b", 0.9, now))
    memory.add_evidence(Evidence(
        "refute-2", contested, "review-c", 0.8, now, supports=False,
    ))
    memory.add_relation(SemanticRelation(
        "rel-supported", "core", "contains", "memory",
        "review-a", "support-1", True, "tenant-a:model-a",
    ))
    memory.add_relation(SemanticRelation(
        "rel-second-supported", "memory", "supports", "planner",
        "review-d", "support-3", True, "tenant-a:model-a",
    ))
    memory.add_relation(SemanticRelation(
        "rel-contested", "planner", "uses", "reasoning",
        "review-b", "support-2", True, "tenant-a:model-a",
    ))
    memory.add_relation(SemanticRelation(
        "rel-assumption", "core", "uses", "reasoning",
        "manual-note", None, True, "tenant-a:model-a",
    ))

    tokenizer = NativeBPETokenizer.train(
        ["24K Core contains Memory", "Planner uses Reasoning"], vocab_size=280,
    )
    graph = _build_verified_semantic_graph(
        memory, "tenant-a:model-a", tokenizer, relation_capacity=8,
    )
    assert graph is not None
    assert graph["semantic_edge_index"].shape == (2, 2)
    assert graph["semantic_memory_token_ids"].shape[0] == 2
    assert graph["semantic_memory_target_indices"].tolist() == [0, 0, 1]
    assert graph["semantic_node_token_ids"].shape[0] == 3

    model = NativeCognitiveCore(
        vocab_size=512, width=32, depth=1, heads=4,
        max_sequence_length=64, num_actions=2, pad_token_id=tokenizer.PAD_ID,
        semantic_relation_types=8,
    )
    bank_ids = graph["semantic_memory_token_ids"]
    bank_keys, bank_values = model.encode_memory_experience(
        bank_ids, attention_mask=bank_ids.ne(tokenizer.PAD_ID),
    )
    rows = [{
        "input_ids": torch.tensor(
            tokenizer.encode("24K Core Memory", add_bos=True, add_eos=True),
            dtype=torch.long,
        ).unsqueeze(0),
        "attention_mask": None,
    }]
    loader = _SemanticGraphBatches(
        rows, graph, tokenizer.PAD_ID,
        bank_keys.unsqueeze(0), bank_values.unsqueeze(0),
    )
    batch = next(iter(loader))
    assert batch["memory_keys"].shape == (1, 2, model.width)
    assert batch["memory_mask"].tolist() == [[True, True]]
    assert batch["semantic_memory_target_indices"].tolist() == [[0, 0, 1]]

    losses = cognitive_training_loss(
        model, batch, semantic_relation_weight=1.0,
        semantic_memory_retrieval_weight=1.0,
    )
    assert losses["semantic_memory_retrieval_loss"].item() > 0
    losses["loss"].backward()
    gradient = model.semantic_memory_attention.in_proj_weight.grad
    assert gradient is not None
    assert torch.isfinite(gradient).all()
