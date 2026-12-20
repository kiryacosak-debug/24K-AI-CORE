"""Held-out, provenance-aware evaluation for native 24K CTC speech recognition.

The report measures word/character error on a separately identified evaluation
corpus. It never treats training loss as recognition quality and never upgrades
a checkpoint by itself; a trusted approval process must review the report.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import unicodedata
from typing import Any, Sequence

import torch

from core24k.models.cognitive_core import NativeCognitiveCore
from core24k.models.speech_recognition import ctc_greedy_decode
from core24k.training.speech_data import SpeechTrainingRecord


@dataclass(frozen=True)
class SpeechEvaluationReport:
    report_id: str
    training_dataset_id: str
    evaluation_dataset_id: str
    sample_count: int
    word_error_rate: float
    character_error_rate: float
    word_errors: int
    reference_words: int
    character_errors: int
    reference_characters: int
    max_word_error_rate: float
    max_character_error_rate: float
    quality_gate_passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _normalize(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(normalized.split())


def _edit_distance(reference: Sequence[str], hypothesis: Sequence[str]) -> int:
    if len(reference) > 20000 or len(hypothesis) > 20000:
        raise ValueError("evaluation sequence exceeds the 20,000-unit bound")
    previous = list(range(len(hypothesis) + 1))
    for i, left in enumerate(reference, start=1):
        current = [i]
        for j, right in enumerate(hypothesis, start=1):
            current.append(min(
                current[-1] + 1,
                previous[j] + 1,
                previous[j - 1] + (left != right),
            ))
        previous = current
    return previous[-1]


def evaluate_speech_recognition(
    model: NativeCognitiveCore,
    records: Sequence[SpeechTrainingRecord],
    tokenizer: Any,
    *,
    training_dataset_id: str,
    evaluation_dataset_id: str,
    max_word_error_rate: float,
    max_character_error_rate: float,
) -> SpeechEvaluationReport:
    """Evaluate an approved-ready CTC model on a held-out rights-attested corpus."""
    if not isinstance(model, NativeCognitiveCore):
        raise TypeError("model must be NativeCognitiveCore")
    if not model.speech_recognition_ready:
        raise RuntimeError("speech evaluation requires a verified trained CTC checkpoint")
    if not callable(getattr(tokenizer, "decode", None)):
        raise TypeError("tokenizer must provide decode(token_ids)")
    if getattr(tokenizer, "TOKENIZER_ID", None) != "24k-byte-bpe-v1":
        raise ValueError("evaluation requires the native byte-BPE tokenizer")
    if getattr(tokenizer, "vocab_size", None) != model.vocab_size:
        raise ValueError("evaluation tokenizer vocabulary does not match the model")
    if (
        not isinstance(training_dataset_id, str) or not training_dataset_id.strip()
        or not isinstance(evaluation_dataset_id, str) or not evaluation_dataset_id.strip()
        or training_dataset_id == evaluation_dataset_id
    ):
        raise ValueError("training and held-out evaluation dataset IDs must be distinct and non-empty")
    for threshold in (max_word_error_rate, max_character_error_rate):
        if not isinstance(threshold, (int, float)) or not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("error-rate thresholds must be finite values from 0 to 1")
    if not records or len(records) > 10000:
        raise ValueError("evaluation corpus must contain between 1 and 10,000 records")

    audio = model.audio_encoder
    word_errors = reference_words = character_errors = reference_characters = 0
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            for record in records:
                if not isinstance(record, SpeechTrainingRecord):
                    raise TypeError("evaluation records must be SpeechTrainingRecord values")
                if record.rights_verified is not True:
                    raise PermissionError("held-out speech evaluation requires verified data rights")
                if not all(
                    isinstance(value, str) and value.strip()
                    for value in (record.source, record.license_id, record.consent_id)
                ):
                    raise ValueError("each evaluation record requires source, license and consent provenance")
                if not isinstance(record.transcript, str) or not record.transcript.strip():
                    raise ValueError("each evaluation record requires a reference transcript")
                waveform = record.waveform
                if (
                    not isinstance(waveform, torch.Tensor) or waveform.ndim != 1
                    or not waveform.is_floating_point()
                    or waveform.numel() < audio.frame_length
                    or waveform.numel() > audio.sample_rate * 40
                    or not bool(torch.isfinite(waveform).all())
                ):
                    raise ValueError("evaluation waveform is invalid or outside the 40-second bound")
                logits = model.speech_logits(waveform.to(device=device, dtype=torch.float32).unsqueeze(0))
                hypothesis = ctc_greedy_decode(logits, tokenizer, blank_id=model.vocab_size)[0]
                reference = _normalize(record.transcript)
                predicted = _normalize(hypothesis)
                ref_words = reference.split()
                hyp_words = predicted.split()
                word_errors += _edit_distance(ref_words, hyp_words)
                reference_words += len(ref_words)
                ref_chars = list(reference.replace(" ", ""))
                hyp_chars = list(predicted.replace(" ", ""))
                character_errors += _edit_distance(ref_chars, hyp_chars)
                reference_characters += len(ref_chars)
    finally:
        model.train(was_training)

    if reference_words == 0 or reference_characters == 0:
        raise ValueError("held-out evaluation corpus must contain reference words and characters")
    wer = word_errors / reference_words
    cer = character_errors / reference_characters
    gate = wer <= float(max_word_error_rate) and cer <= float(max_character_error_rate)
    payload = {
        "schema": "24k-speech-evaluation-v1",
        "training_dataset_id": training_dataset_id,
        "evaluation_dataset_id": evaluation_dataset_id,
        "sample_count": len(records),
        "word_error_rate": wer,
        "character_error_rate": cer,
        "word_errors": word_errors,
        "reference_words": reference_words,
        "character_errors": character_errors,
        "reference_characters": reference_characters,
        "max_word_error_rate": float(max_word_error_rate),
        "max_character_error_rate": float(max_character_error_rate),
        "quality_gate_passed": gate,
    }
    report_id = hashlib.sha256(json.dumps(
        payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")).hexdigest()
    return SpeechEvaluationReport(
        report_id=report_id,
        training_dataset_id=training_dataset_id,
        evaluation_dataset_id=evaluation_dataset_id,
        sample_count=len(records),
        word_error_rate=wer,
        character_error_rate=cer,
        word_errors=word_errors,
        reference_words=reference_words,
        character_errors=character_errors,
        reference_characters=reference_characters,
        max_word_error_rate=float(max_word_error_rate),
        max_character_error_rate=float(max_character_error_rate),
        quality_gate_passed=gate,
    )
