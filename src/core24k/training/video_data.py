"""Rights-aware, timestamp-aligned sequence batches for native 24K video training."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import Tensor

from core24k.models.video_generator import NativeVideoGenerator


@dataclass(frozen=True)
class NativeVideoTrainingRecord:
    frames: Tensor
    frame_timestamps: Tensor
    record_id: str
    caption: str
    source: str
    license_id: str
    consent_record_id: str
    rights_verified: bool
    fps: float
    identity_features: Tensor | None = None
    identity_frame_features: Tensor | None = None
    pose_keypoints: Tensor | None = None


@dataclass(frozen=True)
class NativeVideoTrainingBatch:
    frames: Tensor
    frame_timestamps: Tensor
    input_ids: Tensor
    attention_mask: Tensor
    identity_features: Tensor | None
    identity_frame_features: Tensor | None
    pose_keypoints: Tensor | None
    fps: float
    record_ids: tuple[str, ...]
    consent_record_ids: tuple[str, ...]


def prepare_native_video_training_batch(
    records: Sequence[NativeVideoTrainingRecord], *, tokenizer: object,
    model: NativeVideoGenerator, max_records: int = 4,
) -> NativeVideoTrainingBatch:
    """Validate clip provenance, temporal alignment, and optional measured signals."""
    if not records or len(records) > max_records:
        raise ValueError("video batch must contain 1..max_records records")
    if getattr(tokenizer, "TOKENIZER_ID", None) != "24k-byte-bpe-v1":
        raise ValueError("native video training requires the versioned 24K byte-BPE tokenizer")
    if getattr(tokenizer, "vocab_size", None) != model.text_encoder.vocab_size:
        raise ValueError("tokenizer vocabulary does not match video text encoder")
    if getattr(tokenizer, "PAD_ID", None) != model.text_encoder.pad_token_id:
        raise ValueError("tokenizer PAD ID does not match video text encoder")
    frame_rows, timestamp_rows, token_rows = [], [], []
    identity_rows, frame_identity_rows, pose_rows = [], [], []
    record_ids, consent_ids = [], []
    seen: set[str] = set()
    shape = None
    fps = float(records[0].fps)
    presence = (
        records[0].identity_features is not None,
        records[0].identity_frame_features is not None,
        records[0].pose_keypoints is not None,
    )
    for record in records:
        if record.rights_verified is not True:
            raise PermissionError("every video record requires an explicit rights attestation")
        for value, name in ((record.record_id, "record_id"), (record.caption, "caption"),
                            (record.source, "source"), (record.license_id, "license_id"),
                            (record.consent_record_id, "consent_record_id")):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"every video record requires {name}")
        if record.record_id in seen:
            raise ValueError("video record IDs must be unique within a batch")
        seen.add(record.record_id)
        if isinstance(record.fps, bool) or not isinstance(record.fps, (int, float)) or not 0 < record.fps <= 120:
            raise ValueError("video fps must be in (0,120]")
        if abs(float(record.fps) - fps) > 1e-6:
            raise ValueError("all clips in a batch must use the same normalized fps")
        frames = record.frames
        if frames.ndim != 4 or frames.shape[1] != 3 or frames.shape[0] < 2:
            raise ValueError("frames must have shape [T>=2,3,H,W]")
        if not torch.is_floating_point(frames) or not bool(torch.isfinite(frames).all()):
            raise ValueError("video frames must be finite floating RGB tensors")
        if bool(torch.any((frames < -1) | (frames > 1))):
            raise ValueError("video frames must be normalized to [-1,1]")
        _, _, height, width = frames.shape
        factor = model.autoencoder.spatial_downsample_factor
        if height < 16 or width < 16 or height % factor or width % factor:
            raise ValueError("frame dimensions must align with the shared VAE downsample factor")
        if shape is None:
            shape = tuple(frames.shape)
        elif tuple(frames.shape) != shape:
            raise ValueError("all clips in a batch must have identical frame count and dimensions")
        stamps = record.frame_timestamps
        if stamps.ndim != 1 or stamps.shape[0] != frames.shape[0] or not torch.is_floating_point(stamps):
            raise ValueError("frame_timestamps must be floating [T] and align with frames")
        if not bool(torch.isfinite(stamps).all()) or bool(torch.any(stamps[1:] <= stamps[:-1])):
            raise ValueError("frame timestamps must be finite and strictly increasing")
        expected = torch.arange(frames.shape[0], dtype=stamps.dtype, device=stamps.device) / float(record.fps)
        if not torch.allclose(stamps - stamps[0], expected, atol=1e-3, rtol=1e-3):
            raise ValueError("timestamps must represent a uniformly sampled, normalized-fps clip")
        ids = tokenizer.encode(record.caption)
        if not ids or len(ids) > model.text_encoder.max_sequence_length:
            raise ValueError("caption token length is empty or exceeds model context")
        if any(type(token_id) is not int or token_id < 0 or token_id >= tokenizer.vocab_size for token_id in ids):
            raise ValueError("caption contains token IDs outside native vocabulary")
        if tokenizer.PAD_ID in ids:
            raise ValueError("caption token sequence cannot contain PAD internally")
        current = (record.identity_features is not None, record.identity_frame_features is not None,
                   record.pose_keypoints is not None)
        if current != presence:
            raise ValueError("optional identity and pose supervision must be consistent across a batch")
        if record.identity_features is not None:
            value = record.identity_features
            if value.ndim != 2 or value.shape[-1] != 512 or not torch.is_floating_point(value) or not bool(torch.isfinite(value).all()):
                raise ValueError("identity_features must be finite [N,512] conditioning embeddings")
            identity_rows.append(value)
        if record.identity_frame_features is not None:
            value = record.identity_frame_features
            if value.ndim != 2 or value.shape[0] != frames.shape[0] or value.shape[1] < 2 or not torch.is_floating_point(value) or not bool(torch.isfinite(value).all()):
                raise ValueError("identity_frame_features must be finite [T,D] measured frame embeddings")
            if frame_identity_rows and value.shape != frame_identity_rows[0].shape:
                raise ValueError("frame identity embedding dimensions must match across clips")
            frame_identity_rows.append(value)
        if record.pose_keypoints is not None:
            value = record.pose_keypoints
            if value.ndim != 3 or value.shape[0] != frames.shape[0] or value.shape[-1] != 3 or not torch.is_floating_point(value) or not bool(torch.isfinite(value).all()):
                raise ValueError("pose_keypoints must be finite [T,K,3]")
            if pose_rows and value.shape != pose_rows[0].shape:
                raise ValueError("pose keypoint shapes must match across clips")
            pose_rows.append(value)
        frame_rows.append(frames)
        timestamp_rows.append(stamps)
        token_rows.append(torch.tensor(ids, dtype=torch.long))
        record_ids.append(record.record_id)
        consent_ids.append(record.consent_record_id)
    max_length = max(row.numel() for row in token_rows)
    input_ids = torch.full((len(records), max_length), tokenizer.PAD_ID, dtype=torch.long)
    attention = torch.zeros_like(input_ids, dtype=torch.bool)
    for index, row in enumerate(token_rows):
        input_ids[index, :row.numel()] = row
        attention[index, :row.numel()] = True
    return NativeVideoTrainingBatch(
        frames=torch.stack(frame_rows), frame_timestamps=torch.stack(timestamp_rows),
        input_ids=input_ids, attention_mask=attention,
        identity_features=torch.stack(identity_rows) if identity_rows else None,
        identity_frame_features=torch.stack(frame_identity_rows) if frame_identity_rows else None,
        pose_keypoints=torch.stack(pose_rows) if pose_rows else None,
        fps=fps, record_ids=tuple(record_ids), consent_record_ids=tuple(consent_ids),
    )
