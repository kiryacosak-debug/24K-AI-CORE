"""Optimizer steps for the native 24K TTS acoustic and vocoder models."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from core24k.models.text_to_speech import NativeMelVocoder, NativeTextToMel
from core24k.training.tts_data import (
    TTSTrainingBatch, tts_training_loss, vocoder_training_loss,
)


@dataclass(frozen=True)
class TTSTrainingStep:
    total: Tensor
    mel: Tensor
    duration: Tensor
    pitch: Tensor
    energy: Tensor
    gradient_norm: Tensor


@dataclass(frozen=True)
class VocoderTrainingStep:
    total: Tensor
    waveform: Tensor
    multi_resolution_stft: Tensor
    gradient_norm: Tensor


def train_tts_step(
    model: NativeTextToMel, optimizer: torch.optim.Optimizer,
    batch: TTSTrainingBatch, *, gradient_clip_norm: float = 1.0,
) -> TTSTrainingStep:
    """Perform one guarded acoustic-model optimizer update."""
    if not isinstance(optimizer, torch.optim.Optimizer):
        raise TypeError("optimizer must be a torch optimizer")
    if not torch.isfinite(torch.tensor(gradient_clip_norm)) or gradient_clip_norm <= 0:
        raise ValueError("gradient_clip_norm must be finite and positive")
    device = next(model.parameters()).device
    token_ids = batch.token_ids.to(device)
    speaker_ids = batch.speaker_ids.to(device)
    durations = batch.durations.to(device)
    pitch = batch.pitch.to(device)
    energy = batch.energy.to(device)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    predictions = model(token_ids, speaker_ids, durations=durations, pitch=pitch, energy=energy)
    losses = tts_training_loss(predictions, batch)
    if not bool(torch.isfinite(losses["loss"])):
        raise RuntimeError("native TTS acoustic loss is not finite")
    losses["loss"].backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
    if not bool(torch.isfinite(norm)):
        optimizer.zero_grad(set_to_none=True)
        raise RuntimeError("native TTS acoustic gradients are not finite")
    optimizer.step()
    return TTSTrainingStep(
        losses["loss"].detach(), losses["mel"].detach(), losses["duration"].detach(),
        losses["pitch"].detach(), losses["energy"].detach(), norm.detach(),
    )


def train_vocoder_step(
    model: NativeMelVocoder, optimizer: torch.optim.Optimizer,
    mel_targets: Tensor, target_waveforms: Tensor, *,
    waveform_lengths: Tensor | None = None,
    gradient_clip_norm: float = 1.0,
) -> VocoderTrainingStep:
    """Perform one guarded waveform/vocoder optimizer update."""
    if not isinstance(optimizer, torch.optim.Optimizer):
        raise TypeError("optimizer must be a torch optimizer")
    if not torch.isfinite(torch.tensor(gradient_clip_norm)) or gradient_clip_norm <= 0:
        raise ValueError("gradient_clip_norm must be finite and positive")
    device = next(model.parameters()).device
    mel_targets = mel_targets.to(device)
    target_waveforms = target_waveforms.to(device)
    if waveform_lengths is not None:
        waveform_lengths = waveform_lengths.to(device)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    predicted = model(mel_targets)
    if predicted.shape != target_waveforms.shape:
        raise ValueError("vocoder output length must match aligned target waveform length")
    losses = vocoder_training_loss(
        predicted, target_waveforms, lengths=waveform_lengths,
    )
    if not bool(torch.isfinite(losses["loss"])):
        raise RuntimeError("native vocoder loss is not finite")
    losses["loss"].backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
    if not bool(torch.isfinite(norm)):
        optimizer.zero_grad(set_to_none=True)
        raise RuntimeError("native vocoder gradients are not finite")
    optimizer.step()
    return VocoderTrainingStep(
        losses["loss"].detach(), losses["waveform"].detach(),
        losses["multi_resolution_stft"].detach(), norm.detach(),
    )
