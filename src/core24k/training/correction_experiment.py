"""Controlled native-model fine-tuning with verified correction and retention replay."""
from __future__ import annotations

import copy
import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch.optim import AdamW

from ..data.text_corpus import TextExample
from ..evaluation.benchmark import CognitiveBenchmark, compare_native_benchmark
from ..learning.correction import CorrectionReplayBuffer
from ..models.cognitive_core import NativeCognitiveCore
from ..tokenization import NativeBPETokenizer
from .cognitive_loop import CognitiveTrainingConfig, train_cognitive_epoch
from .text_data import TextBatchConfig, build_text_dataloader


@dataclass(frozen=True)
class CorrectionExperimentResult:
    """Updated model plus auditable training and untouched-test comparisons."""

    updated_model: NativeCognitiveCore
    training_history: tuple[dict[str, float], ...]
    benchmark_comparison: dict[str, Any]
    retention_comparison: dict[str, Any] | None


def _validate_retention_examples(examples: Sequence[TextExample]) -> None:
    seen: set[str] = set()
    for example in examples:
        if not isinstance(example, TextExample):
            raise TypeError("retention examples must be TextExample records")
        if (
            not isinstance(example.text, str)
            or not example.text.strip()
            or not isinstance(example.source, str)
            or not example.source.strip()
            or not isinstance(example.license_id, str)
            or not example.license_id.strip()
            or example.rights_verified is not True
        ):
            raise PermissionError("retention example lacks verified content rights and provenance")
        canonical = " ".join(example.text.split())
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        if example.content_sha256 != digest:
            raise ValueError("retention example content hash does not match its text")
        if digest in seen:
            raise ValueError("duplicate retention replay content")
        seen.add(digest)


def run_correction_replay_experiment(
    baseline_model: NativeCognitiveCore,
    replay_buffer: CorrectionReplayBuffer,
    tokenizer: NativeBPETokenizer,
    benchmark: CognitiveBenchmark,
    *,
    device: torch.device,
    retention_benchmark: CognitiveBenchmark | None = None,
    retention_examples: Sequence[TextExample] | None = None,
    retention_replay_ratio: float = 0.0,
    epochs: int = 1,
    batch_size: int = 4,
    learning_rate: float = 1e-4,
    max_length: int | None = None,
    max_new_tokens: int = 32,
    seed: int = 24,
) -> CorrectionExperimentResult:
    """Fine-tune a private copy and compare on untouched held-out test suites.

    Optional retention replay mixes old, rights-cleared training examples into
    correction training. It never accepts validation/test cases as replay input.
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
    if (
        isinstance(retention_replay_ratio, bool)
        or not isinstance(retention_replay_ratio, (int, float))
        or not math.isfinite(float(retention_replay_ratio))
        or not 0 <= retention_replay_ratio < 1
    ):
        raise ValueError("retention_replay_ratio must be finite and in [0, 1)")
    if type(max_new_tokens) is not int or max_new_tokens < 1:
        raise ValueError("max_new_tokens must be a positive integer")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    sequence_limit = baseline_model.max_sequence_length if max_length is None else max_length
    if type(sequence_limit) is not int or not 2 <= sequence_limit <= baseline_model.max_sequence_length:
        raise ValueError("max_length must be between 2 and model max_sequence_length")
    if baseline_model.vocab_size < tokenizer.vocab_size:
        raise ValueError("model vocabulary is smaller than the native tokenizer")

    correction_examples = list(replay_buffer.to_text_examples())
    old_examples = list(retention_examples or ())
    if retention_replay_ratio > 0 and not old_examples:
        raise ValueError("retention examples are required when retention replay is enabled")
    if old_examples:
        _validate_retention_examples(old_examples)
        correction_hashes = {item.content_sha256 for item in correction_examples}
        if correction_hashes.intersection(item.content_sha256 for item in old_examples):
            raise ValueError("correction and retention replay datasets overlap")
    target_old_count = (
        math.ceil(len(correction_examples) * retention_replay_ratio / (1 - retention_replay_ratio))
        if retention_replay_ratio > 0 else 0
    )
    replay_training_examples = correction_examples + [
        old_examples[index % len(old_examples)] for index in range(target_old_count)
    ]

    # Fail closed: never let generic text-loader truncation remove a verified target.
    for example in replay_training_examples:
        token_count = len(tokenizer.encode(example.text, add_bos=True, add_eos=True))
        if token_count > sequence_limit:
            raise ValueError(
                "a replay example exceeds max_length; increase max_length "
                "or shorten the source example without removing its target"
            )
    loader = build_text_dataloader(
        replay_training_examples,
        tokenizer,
        TextBatchConfig(max_length=sequence_limit, batch_size=batch_size, seed=seed),
        shuffle=True,
    )
    updated = copy.deepcopy(baseline_model).to(device)
    optimizer = AdamW(updated.parameters(), lr=float(learning_rate))
    training_config = CognitiveTrainingConfig(epochs=epochs, seed=seed)
    history: list[dict[str, float]] = []
    torch.manual_seed(seed)
    actual_retention_ratio = (
        target_old_count / len(replay_training_examples)
        if replay_training_examples else 0.0
    )
    for epoch in range(epochs):
        metrics = train_cognitive_epoch(
            updated, loader, optimizer, device=device, config=training_config
        )
        history.append({
            "epoch": float(epoch + 1),
            **metrics,
            "correction_examples": float(len(correction_examples)),
            "retention_replay_examples": float(target_old_count),
            "retention_replay_ratio": actual_retention_ratio,
        })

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
