import torch

from core24k.data.cognitive_experiences import (
    ActionOntology, CognitiveTrainingExample, build_cognitive_dataloader,
)
from core24k.models.cognitive_core import NativeCognitiveCore
from core24k.tokenization import NativeBPETokenizer
from core24k.training.cognition import train_cognitive_step


def test_standard_dataset_feeds_observed_action_outcomes_into_native_training():
    rows = tuple(
        CognitiveTrainingExample(
            f"e{i}", f"g{i}", f"Authored experience {i} has a distinct outcome.",
            "act" if i % 2 == 0 else "wait", float(i) / 5,
            "owner-authored", "OWNER-ORIGINAL", True,
            observed_action_outcome_value=(i - 3) / 4,
        )
        for i in range(12)
    )
    tokenizer = NativeBPETokenizer.train([row.text for row in rows], vocab_size=280)
    ontology = ActionOntology("feedback-v1", ("act", "wait"))
    batch = next(iter(build_cognitive_dataloader(
        rows, tokenizer, ontology, max_length=32, batch_size=6, shuffle=False,
    )))
    assert torch.equal(batch["action_outcome_value_targets"], torch.tensor([-0.75, -0.5, -0.25, 0.0, 0.25, 0.5]))
    assert bool(batch["action_outcome_value_mask"].all())
    model = NativeCognitiveCore(
        vocab_size=tokenizer.vocab_size, width=16, depth=1, heads=4,
        max_sequence_length=32, num_actions=ontology.size,
        pad_token_id=tokenizer.PAD_ID,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    metrics = train_cognitive_step(model, batch, optimizer)
    assert metrics["action_outcome_value_loss"] > 0
    assert any(p.grad is not None for p in model.action_outcome_value_head.parameters())
