"""Dataset-batch training entry point for the complete native image generator."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from core24k.models.image_generator import NativeImageGenerator
from core24k.training.image_data import NativeImageTrainingBatch
from core24k.training.native_image_generation import NativeImageTrainingResult, train_native_image_step


@dataclass(frozen=True)
class NativeImageBatchStep:
    result: NativeImageTrainingResult
    record_count: int
    consent_record_ids: tuple[str, ...]


def train_native_image_batch(
    model: NativeImageGenerator, optimizer: torch.optim.Optimizer,
    batch: NativeImageTrainingBatch, *, train_autoencoder: bool = False,
    preservation_weight: float = 1.0, gradient_clip_norm: float = 1.0,
) -> NativeImageBatchStep:
    """Run one optimizer step from a validated, rights-attested dataset batch."""
    if not isinstance(batch, NativeImageTrainingBatch):
        raise TypeError("batch must come from prepare_native_image_training_batch")
    editing = batch.source_images is not None
    if editing != (batch.preserve_mask is not None):
        raise ValueError("edit batch source and preservation mask must be paired")
    if editing and preservation_weight <= 0:
        raise ValueError("edit batches require positive protected-region preservation weight")
    if not editing and preservation_weight != 1.0:
        raise ValueError("preservation weight is only configurable for edit batches")
    result = train_native_image_step(
        model, optimizer, batch.images, batch.input_ids,
        attention_mask=batch.attention_mask, visual_inputs=batch.visual_inputs,
        source_images=batch.source_images, preserve_mask=batch.preserve_mask,
        preservation_weight=preservation_weight if editing else 0.0,
        train_autoencoder=train_autoencoder,
        gradient_clip_norm=gradient_clip_norm,
    )
    return NativeImageBatchStep(result, len(batch.record_ids), batch.consent_record_ids)
