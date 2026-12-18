"""Rights-aware, deterministic batches for native text-to-image training."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import torch
from torch import Tensor

from core24k.models.image_generator import NativeImageGenerator


@dataclass(frozen=True)
class NativeImageTrainingRecord:
    image: Tensor
    record_id: str
    caption: str
    source: str
    license_id: str
    consent_record_id: str
    rights_verified: bool
    source_image: Tensor | None = None
    preserve_mask: Tensor | None = None
    visual_inputs: Mapping[str, Tensor] | None = None


@dataclass(frozen=True)
class NativeImageTrainingBatch:
    images: Tensor
    input_ids: Tensor
    attention_mask: Tensor
    source_images: Tensor | None
    preserve_mask: Tensor | None
    visual_inputs: Mapping[str, Tensor] | None
    record_ids: tuple[str, ...]
    consent_record_ids: tuple[str, ...]


def prepare_native_image_training_batch(
    records: Sequence[NativeImageTrainingRecord], *, tokenizer: object,
    model: NativeImageGenerator, max_records: int = 16,
) -> NativeImageTrainingBatch:
    """Validate ownership, dimensions, tokenizer bounds and optional edit pairs."""
    if not records or len(records) > max_records:
        raise ValueError("image batch must contain 1..max_records records")
    if getattr(tokenizer, "TOKENIZER_ID", None) != "24k-byte-bpe-v1":
        raise ValueError("native image training requires the versioned 24K byte-BPE tokenizer")
    if getattr(tokenizer, "vocab_size", None) != model.text_encoder.vocab_size:
        raise ValueError("tokenizer vocabulary does not match image text encoder")
    if getattr(tokenizer, "PAD_ID", None) != model.text_encoder.pad_token_id:
        raise ValueError("tokenizer PAD ID does not match image text encoder")
    images, token_rows, sources, masks, record_ids, consents = [], [], [], [], [], []
    visual_rows: dict[str, list[Tensor]] = {}
    configured_visual = set(model.flow.visual_context_dims)
    expected_visual_keys = set(records[0].visual_inputs or {})
    if expected_visual_keys - configured_visual:
        raise ValueError("dataset contains unconfigured visual-conditioning branches")
    has_edit = records[0].source_image is not None
    seen_record_ids: set[str] = set()
    for index, record in enumerate(records):
        if record.rights_verified is not True:
            raise PermissionError("every image training record requires an explicit rights attestation")
        for value, label in ((record.record_id, "record_id"), (record.caption, "caption"), (record.source, "source"),
                             (record.license_id, "license_id"),
                             (record.consent_record_id, "consent_record_id")):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"every image record requires {label}")
        visual = dict(record.visual_inputs or {})
        if set(visual) != expected_visual_keys:
            raise ValueError("all records in a batch must provide the same visual-conditioning branches")
        for name, value in visual.items():
            if not isinstance(value, Tensor) or value.ndim < 1 or not torch.is_floating_point(value):
                raise ValueError(f"{name} visual conditioning must be a floating tensor")
            if not bool(torch.isfinite(value).all()):
                raise ValueError(f"{name} visual conditioning must be finite")
            if name in visual_rows and value.shape != visual_rows[name][0].shape:
                raise ValueError(f"{name} visual conditioning shapes must match across records")
            visual_rows.setdefault(name, []).append(value)
        if record.record_id in seen_record_ids:
            raise ValueError("record IDs must be unique within a training batch")
        seen_record_ids.add(record.record_id)
        if (record.source_image is None) != (record.preserve_mask is None):
            raise ValueError("edit training requires both source_image and preserve_mask")
        if (record.source_image is not None) != has_edit:
            raise ValueError("a batch cannot mix edit-paired and ordinary generation records")
        image = record.image
        if image.ndim != 3 or image.shape[0] != 3 or not torch.is_floating_point(image):
            raise ValueError("each image must be a floating RGB tensor [3,H,W]")
        if not bool(torch.isfinite(image).all()) or bool(torch.any((image < -1) | (image > 1))):
            raise ValueError("training images must be finite and normalized to [-1,1]")
        height, width = image.shape[-2:]
        if height < 16 or width < 16 or height % 16 or width % 16:
            raise ValueError("image dimensions must be at least 16 and divisible by 16")
        if images and image.shape != images[0].shape:
            raise ValueError("all images in a batch must have identical dimensions")
        ids = tokenizer.encode(record.caption)
        if not ids or len(ids) > model.text_encoder.max_sequence_length:
            raise ValueError("caption token length is empty or exceeds model context")
        if any(type(token_id) is not int or token_id < 0 or token_id >= tokenizer.vocab_size for token_id in ids):
            raise ValueError("caption contains token IDs outside native vocabulary")
        if tokenizer.PAD_ID in ids:
            raise ValueError("caption token sequence cannot contain PAD internally")
        images.append(image)
        token_rows.append(torch.tensor(ids, dtype=torch.long))
        record_ids.append(record.record_id)
        consents.append(record.consent_record_id)
        if has_edit:
            source = record.source_image
            mask = record.preserve_mask
            if source.shape != image.shape or not torch.is_floating_point(source):
                raise ValueError("source_image must match target image shape and dtype")
            if not bool(torch.isfinite(source).all()) or bool(torch.any((source < -1) | (source > 1))):
                raise ValueError("source_image must be finite and normalized to [-1,1]")
            if mask.ndim != 3 or mask.shape[0] not in (1, 3) or mask.shape[-2:] != image.shape[-2:]:
                raise ValueError("preserve_mask must have shape [1|3,H,W]")
            if not bool(torch.isfinite(mask).all()) or bool(torch.any((mask < 0) | (mask > 1))):
                raise ValueError("preserve_mask must be finite and in [0,1]")
            sources.append(source)
            masks.append(mask)
    max_length = max(row.numel() for row in token_rows)
    padded = torch.full((len(records), max_length), tokenizer.PAD_ID, dtype=torch.long)
    attention = torch.zeros_like(padded, dtype=torch.bool)
    for index, row in enumerate(token_rows):
        padded[index, :row.numel()] = row
        attention[index, :row.numel()] = True
    return NativeImageTrainingBatch(
        images=torch.stack(images), input_ids=padded, attention_mask=attention,
        source_images=torch.stack(sources) if has_edit else None,
        preserve_mask=torch.stack(masks) if has_edit else None,
        visual_inputs={name: torch.stack(values) for name, values in visual_rows.items()} if visual_rows else None,
        record_ids=tuple(record_ids), consent_record_ids=tuple(consents),
    )
