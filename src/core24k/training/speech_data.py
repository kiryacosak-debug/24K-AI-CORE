"""Rights-aware CTC speech supervision preparation for native 24K training."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Any

import torch
from torch import Tensor


@dataclass(frozen=True)
class SpeechTrainingRecord:
    """One aligned audio/transcript pair supplied by an authorized data owner."""

    waveform: Tensor
    transcript: str
    source: str
    license_id: str
    consent_id: str
    rights_verified: bool


@dataclass(frozen=True)
class SpeechTrainingBatch:
    waveforms: Tensor
    targets: Tensor
    input_lengths: Tensor
    target_lengths: Tensor
    sample_rate: int
    frame_length: int
    hop_length: int


def prepare_speech_training_batch(
    records: Sequence[SpeechTrainingRecord],
    tokenizer: Any,
    *,
    sample_rate: int = 16000,
    frame_length: int = 400,
    hop_length: int = 320,
    max_duration_seconds: float = 40.0,
) -> SpeechTrainingBatch:
    """Pad mono waveforms and encode aligned transcripts for CTC training."""
    if not records:
        raise ValueError("at least one speech training record is required")
    if not callable(getattr(tokenizer, "encode", None)):
        raise TypeError("tokenizer must provide encode(text)")
    if getattr(tokenizer, "TOKENIZER_ID", None) != "24k-byte-bpe-v1":
        raise ValueError("speech training requires the native byte-BPE tokenizer")
    if min(sample_rate, frame_length, hop_length) <= 0 or max_duration_seconds <= 0:
        raise ValueError("audio preprocessing parameters must be positive")
    waves: list[Tensor] = []
    targets: list[int] = []
    input_lengths: list[int] = []
    target_lengths: list[int] = []
    for record in records:
        if not isinstance(record, SpeechTrainingRecord):
            raise TypeError("records must contain SpeechTrainingRecord values")
        if record.rights_verified is not True:
            raise PermissionError("speech training requires explicit rights verification")
        if not all(isinstance(value, str) and value.strip() for value in (record.source, record.license_id, record.consent_id)):
            raise ValueError("each speech record requires source, license and speaker consent provenance")
        if not isinstance(record.transcript, str) or not record.transcript.strip():
            raise ValueError("each speech record requires a non-empty transcript")
        waveform = record.waveform
        if not isinstance(waveform, Tensor) or waveform.ndim != 1 or not waveform.is_floating_point():
            raise ValueError("each waveform must be a mono floating-point tensor")
        if waveform.numel() < frame_length or waveform.numel() > int(sample_rate * max_duration_seconds):
            raise ValueError("waveform is outside the configured duration bounds")
        if not bool(torch.isfinite(waveform).all()):
            raise ValueError("waveform contains non-finite samples")
        encoded = tokenizer.encode(record.transcript.strip())
        if not encoded:
            raise ValueError("transcript produced no tokenizer tokens")
        if any(type(token_id) is not int or token_id < 0 or token_id >= tokenizer.vocab_size for token_id in encoded):
            raise ValueError("transcript tokenizer IDs are outside the native vocabulary")
        frame_count = 1 + (int(waveform.numel()) - frame_length) // hop_length
        repeated_neighbors = sum(left == right for left, right in zip(encoded, encoded[1:]))
        if frame_count < len(encoded) + repeated_neighbors:
            raise ValueError("audio is too short to align with its transcript under CTC")
        waves.append(waveform.detach().to(dtype=torch.float32))
        targets.extend(encoded)
        input_lengths.append(frame_count)
        target_lengths.append(len(encoded))
    max_samples = max(int(wave.numel()) for wave in waves)
    padded = torch.zeros((len(waves), max_samples), dtype=torch.float32)
    for index, waveform in enumerate(waves):
        padded[index, :waveform.numel()] = waveform.cpu()
    return SpeechTrainingBatch(
        waveforms=padded,
        targets=torch.tensor(targets, dtype=torch.long),
        input_lengths=torch.tensor(input_lengths, dtype=torch.long),
        target_lengths=torch.tensor(target_lengths, dtype=torch.long),
        sample_rate=sample_rate, frame_length=frame_length, hop_length=hop_length,
    )
