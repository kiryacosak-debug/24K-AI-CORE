"""Guarded supervised optimizer step for the native CTC speech head."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from core24k.models.cognitive_core import NativeCognitiveCore
from core24k.training.speech_data import SpeechTrainingBatch


@dataclass(frozen=True)
class SpeechRecognitionTrainingStep:
    loss: torch.Tensor
    gradient_norm: torch.Tensor
    supervised_tokens: int


def train_speech_recognition_step(
    model: NativeCognitiveCore, optimizer: torch.optim.Optimizer,
    batch: SpeechTrainingBatch, *, gradient_clip_norm: float = 1.0,
) -> SpeechRecognitionTrainingStep:
    """Train only audio encoder + CTC head; leave the rest of CORE untouched."""
    if not isinstance(optimizer, torch.optim.Optimizer):
        raise TypeError("optimizer must be a torch optimizer")
    if not torch.isfinite(torch.tensor(gradient_clip_norm)) or gradient_clip_norm <= 0:
        raise ValueError("gradient_clip_norm must be finite and positive")
    audio_config = model.audio_encoder
    if (batch.sample_rate, batch.frame_length, batch.hop_length) != (
        audio_config.sample_rate, audio_config.frame_length, audio_config.hop_length,
    ):
        raise ValueError("speech batch framing does not match the native audio encoder")
    device = next(model.parameters()).device
    waveforms = batch.waveforms.to(device)
    targets = batch.targets.to(device)
    input_lengths = batch.input_lengths.to(device)
    target_lengths = batch.target_lengths.to(device)
    parameters = list(model.audio_encoder.parameters()) + list(model.audio_ctc_head.parameters())
    model.audio_encoder.train()
    model.audio_ctc_head.train()
    optimizer.zero_grad(set_to_none=True)
    loss = model.speech_training_loss(waveforms, targets, input_lengths, target_lengths)
    if not bool(torch.isfinite(loss)):
        raise RuntimeError("native CTC speech loss is not finite")
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(parameters, gradient_clip_norm)
    if not bool(torch.isfinite(norm)):
        optimizer.zero_grad(set_to_none=True)
        raise RuntimeError("native CTC speech gradients are not finite")
    optimizer.step()
    return SpeechRecognitionTrainingStep(
        loss.detach(), norm.detach(), int(target_lengths.sum().item()),
    )
