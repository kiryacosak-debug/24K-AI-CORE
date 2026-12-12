"""Leakage-aware, deterministic task benchmarks for the native 24K core."""
from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Literal, Sequence

import torch
from torch import nn

from ..models.cognitive_core import NativeCognitiveCore
from ..tokenization import NativeBPETokenizer

CognitiveTask = Literal[
    "recall", "sequence_prediction", "rule_application",
    "arithmetic", "error_correction",
]
BenchmarkSplit = Literal["validation", "test"]


@dataclass(frozen=True)
class CognitiveBenchmarkCase:
    """One prompt→completion task with explicit provenance and usage rights."""

    case_id: str
    task: CognitiveTask
    split: Literal["train", "validation", "test"]
    input_text: str
    target_text: str
    source: str
    license_id: str
    rights_verified: bool

    def validate(self) -> None:
        allowed = {
            "recall", "sequence_prediction", "rule_application",
            "arithmetic", "error_correction",
        }
        if not isinstance(self.case_id, str) or not self.case_id.strip():
            raise ValueError("case_id is required")
        if self.task not in allowed:
            raise ValueError("unknown cognitive task category")
        if self.split not in {"train", "validation", "test"}:
            raise ValueError("invalid benchmark split")
        if not isinstance(self.input_text, str) or not self.input_text.strip():
            raise ValueError("input_text must be non-empty")
        if not isinstance(self.target_text, str) or not self.target_text:
            raise ValueError("target_text must be non-empty")
        if not isinstance(self.source, str) or not self.source.strip():
            raise ValueError("source provenance is required")
        if not isinstance(self.license_id, str) or not self.license_id.strip():
            raise ValueError("license_id is required")
        if self.rights_verified is not True:
            raise PermissionError("benchmark case has no verified usage rights")

    @property
    def content_sha256(self) -> str:
        value = self.input_text + "\\0" + self.target_text
        return hashlib.sha256(value.encode("utf-8")).hexdigest()


class CognitiveBenchmark:
    """Validated benchmark collection with duplicate and split-leakage guards."""

    def __init__(self, cases: Sequence[CognitiveBenchmarkCase]) -> None:
        if not cases:
            raise ValueError("benchmark must contain at least one case")
        ids: set[str] = set()
        content_by_split: dict[str, str] = {}
        for case in cases:
            case.validate()
            if case.case_id in ids:
                raise ValueError("duplicate benchmark case_id")
            ids.add(case.case_id)
            digest = case.content_sha256
            previous = content_by_split.get(digest)
            if previous is not None and previous != case.split:
                raise ValueError("benchmark content leakage across splits")
            if previous is not None:
                raise ValueError("duplicate benchmark prompt/completion pair")
            content_by_split[digest] = case.split
        self.cases = tuple(cases)

    def select(self, split: BenchmarkSplit) -> tuple[CognitiveBenchmarkCase, ...]:
        if split not in {"validation", "test"}:
            raise ValueError("only held-out validation/test splits may be evaluated")
        selected = tuple(case for case in self.cases if case.split == split)
        if not selected:
            raise ValueError(f"benchmark has no {split} cases")
        return selected


@torch.inference_mode()
def _greedy_completion(
    model: NativeCognitiveCore,
    tokenizer: NativeBPETokenizer,
    prompt: str,
    *,
    max_new_tokens: int,
) -> list[int]:
    prompt_ids = tokenizer.encode(prompt, add_bos=True)
    if not prompt_ids:
        raise ValueError("benchmark prompt encoded to an empty sequence")
    if len(prompt_ids) + max_new_tokens > model.max_sequence_length:
        raise ValueError("prompt plus requested completion exceeds model max_sequence_length")
    if model.vocab_size < tokenizer.vocab_size:
        raise ValueError("model vocabulary is smaller than the native tokenizer")
    generated: list[int] = []
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    try:
        for _ in range(max_new_tokens):
            sequence = torch.tensor([prompt_ids + generated], dtype=torch.long, device=device)
            logits = model(sequence).token_logits[0, -1].clone()
            # Only native byte tokens and EOS are legal generation outputs.
            logits[tokenizer.PAD_ID] = -torch.inf
            logits[tokenizer.BOS_ID] = -torch.inf
            if tokenizer.vocab_size < logits.numel():
                logits[tokenizer.vocab_size:] = -torch.inf
            token = int(torch.argmax(logits).item())
            generated.append(token)
            if token == tokenizer.EOS_ID:
                break
    finally:
        model.train(was_training)
    return generated


@torch.inference_mode()
def evaluate_native_benchmark(
    model: NativeCognitiveCore,
    tokenizer: NativeBPETokenizer,
    benchmark: CognitiveBenchmark,
    *,
    split: BenchmarkSplit = "test",
    max_new_tokens: int = 64,
) -> dict[str, object]:
    """Run deterministic greedy completions and exact/token-level scoring."""
    if type(max_new_tokens) is not int or max_new_tokens < 1:
        raise ValueError("max_new_tokens must be a positive integer")
    cases = benchmark.select(split)
    was_training = model.training
    model.eval()
    records: list[dict[str, object]] = []
    by_task: dict[str, list[dict[str, object]]] = defaultdict(list)
    try:
        for case in cases:
            expected = tokenizer.encode(case.target_text, add_eos=True)
            predicted = _greedy_completion(
                model, tokenizer, case.input_text, max_new_tokens=max_new_tokens
            )
            matched = sum(
                1 for left, right in zip(predicted, expected) if left == right
            )
            token_accuracy = matched / max(len(predicted), len(expected), 1)
            record: dict[str, object] = {
                "case_id": case.case_id,
                "task": case.task,
                "exact_match": predicted == expected,
                "token_accuracy": token_accuracy,
                "predicted_tokens": len(predicted),
                "expected_tokens": len(expected),
            }
            records.append(record)
            by_task[case.task].append(record)
    finally:
        model.train(was_training)

    def summarize(items: list[dict[str, object]]) -> dict[str, float]:
        exact = sum(bool(item["exact_match"]) for item in items)
        return {
            "cases": float(len(items)),
            "exact_match_rate": exact / len(items),
            "mean_token_accuracy": sum(float(item["token_accuracy"]) for item in items) / len(items),
        }

    task_scores = {task: summarize(items) for task, items in sorted(by_task.items())}
    return {
        "split": split,
        "overall": summarize(records),
        "by_task": task_scores,
        "cases": records,
    }



@torch.inference_mode()
def compare_native_benchmark(
    baseline_model: NativeCognitiveCore,
    updated_model: NativeCognitiveCore,
    tokenizer: NativeBPETokenizer,
    benchmark: CognitiveBenchmark,
    *,
    max_new_tokens: int = 64,
) -> dict[str, object]:
    """Compare two model states on the exact same untouched held-out test cases."""
    if baseline_model.architecture_id != updated_model.architecture_id:
        raise ValueError("model architecture IDs differ")
    if baseline_model.architecture_revision != updated_model.architecture_revision:
        raise ValueError("model architecture revisions differ")
    if (
        baseline_model.vocab_size != updated_model.vocab_size
        or baseline_model.max_sequence_length != updated_model.max_sequence_length
    ):
        raise ValueError("model inference dimensions differ")
    before = evaluate_native_benchmark(
        baseline_model, tokenizer, benchmark, split="test",
        max_new_tokens=max_new_tokens,
    )
    after = evaluate_native_benchmark(
        updated_model, tokenizer, benchmark, split="test",
        max_new_tokens=max_new_tokens,
    )
    before_overall = before["overall"]
    after_overall = after["overall"]
    assert isinstance(before_overall, dict) and isinstance(after_overall, dict)
    tasks: dict[str, dict[str, float]] = {}
    before_tasks = before["by_task"]
    after_tasks = after["by_task"]
    assert isinstance(before_tasks, dict) and isinstance(after_tasks, dict)
    for task in sorted(set(before_tasks) | set(after_tasks)):
        left, right = before_tasks[task], after_tasks[task]
        tasks[task] = {
            "exact_match_rate_delta": float(right["exact_match_rate"]) - float(left["exact_match_rate"]),
            "mean_token_accuracy_delta": float(right["mean_token_accuracy"]) - float(left["mean_token_accuracy"]),
        }
    return {
        "split": "test",
        "cases_compared": int(before_overall["cases"]),
        "baseline": before_overall,
        "updated": after_overall,
        "delta": {
            "exact_match_rate": float(after_overall["exact_match_rate"]) - float(before_overall["exact_match_rate"]),
            "mean_token_accuracy": float(after_overall["mean_token_accuracy"]) - float(before_overall["mean_token_accuracy"]),
        },
        "by_task_delta": tasks,
        "improved": (
            float(after_overall["exact_match_rate"]) > float(before_overall["exact_match_rate"])
            or (
                float(after_overall["exact_match_rate"]) == float(before_overall["exact_match_rate"])
                and float(after_overall["mean_token_accuracy"]) > float(before_overall["mean_token_accuracy"])
            )
        ),
    }
