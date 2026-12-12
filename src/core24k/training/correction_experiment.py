"""Controlled native-model fine-tuning experiment using verified corrections."""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any

import torch
from torch.optim import AdamW

from ..evaluation.benchmark import CognitiveBenchmark, compare_native_benchmark
from ..learning.correction import CorrectionReplayBuffer
from ..models.cognitive_core import NativeCognitiveCore
from ..tokenization import NativeBPETokenizer
from .cognitive_loop import CognitiveTrainingConfig, train_cognitive_epoch
from .text_data import TextBatchConfig, build_text_dataloader


@dataclass(frozen=True)
class CorrectionExperimentResult:
    """Updated model plus auditable training and untouched-test comparison."""

    updated_model: NativeCognitiveCore
    training_history: tuple[dict[str, float], ...]
    benchmark_comparison: dict[str, Any]
    retention_comparison: dict[str, Any] | None


def run_correction_replay_experiment(
    baseline_model: NativeCognitiveCore,
    replay_buffer: CorrectionReplayBuffer,
    tokenizer: NativeBPETokenizer,
    benchmark: CognitiveBenchmark,
    *,
    device: torch.device,
    retention_benchmark: CognitiveBenchmark | None = None,
    epochs: int = 1,
    batch_size: int = 4,
    learning_rate: float = 1e-4,
    max_length: int | None = None,
    max_new_tokens: int = 32,
    seed: int = 24,
) -> CorrectionExperimentResult:
    """Fine-tune a private copy, then compare it against baseline on held-out test.

    The baseline is never mutated. Corrections must already have passed the
    replay buffer's independent-verification and rights checks. No test cases
    are used for gradient updates or tokenizer fitting.
    """
    if not isinstance(replay_buffer, CorrectionReplayBuffer) or len(replay_buffer) == 0:
        raise ValueError("at least one verified correction is required")
    if type(epochs) is not int or epochs < 1:
        raise ValueError("epochs must be a positive integer")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if (
        isinstance(learning_rate, bool)
        or not isinstance(learning_rate, (int, float))
        or not math.isfinite(float(learning_rate))
        or learning_rate <= 0
    ):
        raise ValueError("learning_rate must be a finite positive number")
    if type(max_new_tokens) is not int or max_new_tokens < 1:
        raise ValueError("max_new_tokens must be a positive integer")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    sequence_limit = baseline_model.max_sequence_length if max_length is None else max_length
    if type(sequence_limit) is not int or not 2 <= sequence_limit <= baseline_model.max_sequence_length:
        raise ValueError("max_length must be between 2 and model max_sequence_length")
    if baseline_model.vocab_size < tokenizer.vocab_size:
        raise ValueError("model vocabulary is smaller than the native tokenizer")

    examples = replay_buffer.to_text_examples()
    # The generic text loader truncates long examples. For correction replay,
    # silent truncation could remove the verified target, so fail closed instead.
    for example in examples:
        token_count = len(tokenizer.encode(example.text, add_bos=True, add_eos=True))
        if token_count > sequence_limit:
            raise ValueError(
                "a verified correction exceeds max_length; increase max_length "
                "or shorten the source example without removing its target"
            )
    loader = build_text_dataloader(
        examples,
        tokenizer,
        TextBatchConfig(max_length=sequence_limit, batch_size=batch_size, seed=seed),
        shuffle=True,
    )
    updated = copy.deepcopy(baseline_model).to(device)
    optimizer = AdamW(updated.parameters(), lr=float(learning_rate))
    training_config = CognitiveTrainingConfig(epochs=epochs, seed=seed)
    history: list[dict[str, float]] = []
    torch.manual_seed(seed)
    for epoch in range(epochs):
        metrics = train_cognitive_epoch(
            updated, loader, optimizer, device=device, config=training_config
        )
        history.append({"epoch": float(epoch + 1), **metrics})

    comparison = compare_native_benchmark(
        baseline_model, updated, tokenizer, benchmark,
        max_new_tokens=max_new_tokens,
    )
    retention = None
    if retention_benchmark is not None:
        retention = compare_native_benchmark(
            baseline_model, updated, tokenizer, retention_benchmark,
            max_new_tokens=max_new_tokens,
        )
    return CorrectionExperimentResult(
        updated_model=updated,
        training_history=tuple(history),
        benchmark_comparison=comparison,
        retention_comparison=retention,
    )
