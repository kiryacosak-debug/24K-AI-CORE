"""Rights-aware dataset and batching for precomputed visual cognition features."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset
from core24k.data.cognitive_experiences import (
    ActionOntology, CognitiveTrainingExample, NativeCognitiveDataset, collate_cognitive_examples,
)
from core24k.tokenization import NativeBPETokenizer

_VISUAL_KEYS = {"image", "identity", "pose", "depth", "edit"}


@dataclass(frozen=True)
class VisualFeatureRecord:
    example_id: str
    features: Mapping[str, Tensor]
    source: str
    license_id: str
    rights_verified: bool

    def __post_init__(self) -> None:
        for name in ("example_id", "source", "license_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip() or len(value) > 512:
                raise ValueError(f"{name} must be a non-empty string")
            object.__setattr__(self, name, value.strip())
        if not isinstance(self.features, Mapping) or not self.features:
            raise ValueError("features must be a non-empty mapping")
        if set(self.features) - _VISUAL_KEYS:
            raise ValueError("features contain an unsupported visual branch")
        if type(self.rights_verified) is not bool:
            raise ValueError("rights_verified must be boolean")
        if not self.rights_verified:
            raise PermissionError("visual feature record requires verified usage rights")
        copied: dict[str, Tensor] = {}
        for name, value in self.features.items():
            if not isinstance(value, Tensor) or not value.is_floating_point():
                raise TypeError(f"{name} visual features must be a floating point tensor")
            tensor = value.detach().to(device="cpu", dtype=torch.float32).contiguous().clone()
            if tensor.numel() == 0 or tensor.numel() > 16_777_216 or not bool(torch.isfinite(tensor).all()):
                raise ValueError(f"{name} visual features must be non-empty and finite")
            if name == "image" and (tensor.ndim != 3 or tensor.shape[0] != 3):
                raise ValueError("image features must be raw RGB pixels with shape [3,H,W]")
            if name == "identity" and (tensor.ndim not in (1, 2) or tensor.shape[-1] <= 0):
                raise ValueError("identity features must have shape [D] or [N,D]")
            if name == "pose" and (tensor.ndim != 2 or tensor.shape[-1] != 3):
                raise ValueError("pose features must have shape [K,3]")
            if name in {"depth", "edit"} and (tensor.ndim != 3 or min(tensor.shape) <= 0):
                raise ValueError(f"{name} features must have shape [C,H,W]")
            copied[name] = tensor
        object.__setattr__(self, "features", copied)


@dataclass(frozen=True)
class VideoFeatureRecord:
    """Rights-cleared RGB clip linked to one canonical cognitive experience."""
    example_id: str
    clip: Tensor
    source: str
    license_id: str
    rights_verified: bool

    def __post_init__(self) -> None:
        for name in ("example_id", "source", "license_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
            object.__setattr__(self, name, value.strip())
        if type(self.rights_verified) is not bool or not self.rights_verified:
            raise PermissionError("video feature record requires verified usage rights")
        if not isinstance(self.clip, Tensor) or self.clip.ndim != 4 or self.clip.shape[0] != 3 or self.clip.shape[1] > 128 or self.clip.shape[2] * self.clip.shape[3] > 4_194_304 or self.clip.numel() > 536_870_912:
            raise ValueError("video clip must have shape [3,T,H,W]")
        clip = self.clip.detach().to(device="cpu", dtype=torch.float32).contiguous().clone()
        if clip.numel() == 0 or not bool(torch.isfinite(clip).all()):
            raise ValueError("video clip must be non-empty and finite")
        if clip.amin() < 0 or clip.amax() > 1:
            raise ValueError("video RGB clip must be normalized to [0,1]")
        object.__setattr__(self, "clip", clip)


class NativeCognitiveMultimodalDataset(Dataset[dict[str, Tensor]]):
    def __init__(self, examples: Sequence[CognitiveTrainingExample],
                 visual_records: Sequence[VisualFeatureRecord] | None,
                 tokenizer: NativeBPETokenizer, ontology: ActionOntology, *,
                 max_length: int, visual_input_dims: Mapping[str, int] | None,
                 video_records: Sequence[VideoFeatureRecord] | None = None) -> None:
        if not examples or len(examples) > 1_000_000:
            raise ValueError("multimodal dataset requires between 1 and 1,000,000 examples")
        if visual_input_dims is not None and (not visual_input_dims or set(visual_input_dims) - _VISUAL_KEYS):
            raise ValueError("visual_input_dims must configure supported visual branches")
        if visual_input_dims is not None and any(type(size) is not int or size <= 0 for size in visual_input_dims.values()):
            raise ValueError("visual input dimensions must be positive integers")
        example_map = {item.example_id: item for item in examples}
        if len(example_map) != len(examples):
            raise ValueError("example IDs must be unique")
        visual_records = tuple(visual_records or ())
        record_map = {item.example_id: item for item in visual_records}
        if len(record_map) != len(visual_records):
            raise ValueError("visual feature record IDs must be unique")
        if record_map and set(record_map) != set(example_map):
            raise ValueError("visual feature records must match every example exactly")
        if bool(record_map) != bool(visual_input_dims):
            raise ValueError("visual records and visual_input_dims must be supplied together")
        branch_shapes: dict[str, tuple[int, ...]] = {}
        for example_id, record in record_map.items():
            example = example_map[example_id]
            if record.source != example.source or record.license_id != example.license_id:
                raise PermissionError("visual feature provenance must match its training example")
            if not record.rights_verified or not example.rights_verified:
                raise PermissionError("multimodal training requires verified text and visual rights")
            if set(record.features) != set(visual_input_dims or {}):
                raise ValueError("every visual record must contain exactly the configured branches")
            for name, tensor in record.features.items():
                expected = (visual_input_dims or {})[name]
                actual = tensor.shape[-1] if name == "identity" else (
                    3 if name == "pose" else (3 if name == "image" else tensor.shape[0])
                )
                if actual != expected:
                    raise ValueError(f"{name} feature dimension does not match visual_input_dims")
                shape = tuple(tensor.shape)
                if name in branch_shapes and branch_shapes[name] != shape:
                    raise ValueError("visual feature tensor shapes must be batch-compatible")
                branch_shapes[name] = shape
        self._text = NativeCognitiveDataset(examples, tokenizer, ontology, max_length=max_length)
        video_records = tuple(video_records or ())
        video_map = {item.example_id: item for item in video_records}
        if len(video_map) != len(video_records):
            raise ValueError("video feature record IDs must be unique")
        if video_map and set(video_map) != set(example_map):
            raise ValueError("video records must match every example exactly")
        for example_id, record in video_map.items():
            example = example_map[example_id]
            if record.source != example.source or record.license_id != example.license_id:
                raise PermissionError("video provenance must match its training example")
            if not record.rights_verified or not example.rights_verified:
                raise PermissionError("video training requires verified text and clip rights")
        self._example_ids = tuple(item.example_id for item in examples)
        self._records = record_map
        self._video_records = video_map

    def __len__(self) -> int:
        return len(self._example_ids)

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        example_id = self._example_ids[index]
        row = self._text[index]
        if example_id in self._records:
            for name, tensor in self._records[example_id].features.items():
                row[f"visual_{name}"] = tensor.clone()
        if example_id in self._video_records:
            row["video_clip"] = self._video_records[example_id].clip.clone()
        return row


def collate_cognitive_multimodal(rows: Sequence[dict[str, Tensor]], *,
                                 pad_token_id: int) -> dict[str, Tensor]:
    if not rows or len(rows) > 256:
        raise ValueError("multimodal batch must contain between 1 and 256 rows")
    if any(not isinstance(row, dict) or any(not isinstance(value, Tensor) for value in row.values()) for row in rows):
        raise TypeError("multimodal rows must be dictionaries containing only tensors")
    visual_names = sorted(key for key in rows[0] if key.startswith("visual_"))
    video_present = "video_clip" in rows[0]
    expected = {
        "input_ids", "action_target", "value_target",
        "action_outcome_value_target", "action_outcome_value_mask",
        "counterfactual_action_values", "counterfactual_action_value_mask",
        "example_index", *visual_names,
    }
    if video_present:
        expected.add("video_clip")
    for row in rows:
        if set(row) != expected:
            raise ValueError("all multimodal examples in a batch must expose the same fields")
    text_rows = [{key: value for key, value in row.items() if not key.startswith("visual_") and key != "video_clip"} for row in rows]
    batch = collate_cognitive_examples(text_rows, pad_token_id=pad_token_id)
    for name in visual_names:
        tensors = [row[name] for row in rows]
        if any(item.shape != tensors[0].shape or item.dtype != tensors[0].dtype for item in tensors):
            raise ValueError("visual tensors in a batch must have identical shapes")
        batch[name] = torch.stack(tensors)
    if video_present:
        clips = [row["video_clip"] for row in rows]
        if any(item.shape != clips[0].shape or item.dtype != clips[0].dtype for item in clips):
            raise ValueError("video clips in a batch must have identical shapes")
        batch["video_clip"] = torch.stack(clips)
    return batch


def build_cognitive_multimodal_dataloader(
    examples: Sequence[CognitiveTrainingExample], visual_records: Sequence[VisualFeatureRecord] | None,
    tokenizer: NativeBPETokenizer, ontology: ActionOntology, *,
    visual_input_dims: Mapping[str, int] | None = None,
    video_records: Sequence[VideoFeatureRecord] | None = None, max_length: int = 512,
    batch_size: int = 8, seed: int = 24, shuffle: bool,
) -> DataLoader[dict[str, Tensor]]:
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if type(seed) is not int or not -(2**63) <= seed < 2**63:
        raise ValueError("seed must be a signed 64-bit integer")
    if type(shuffle) is not bool:
        raise ValueError("shuffle must be boolean")
    dataset = NativeCognitiveMultimodalDataset(
        examples, visual_records, tokenizer, ontology,
        max_length=max_length, visual_input_dims=visual_input_dims,
        video_records=video_records,
    )
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, generator=generator,
        collate_fn=lambda rows: collate_cognitive_multimodal(rows, pad_token_id=tokenizer.PAD_ID),
        drop_last=False,
    )


def build_memory_linked_multimodal_dataloader(
    examples: Sequence[CognitiveTrainingExample],
    *,
    visual_asset_refs: Mapping[str, Mapping[str, str]] | None,
    video_asset_refs: Mapping[str, Mapping[str, str]] | None,
    resolve_visual_features: Callable[[Mapping[str, str]], Mapping[str, Tensor]] | None,
    resolve_video_clip: Callable[[Mapping[str, str]], Tensor] | None,
    tokenizer: NativeBPETokenizer,
    ontology: ActionOntology,
    visual_input_dims: Mapping[str, int] | None = None,
    max_length: int = 512,
    batch_size: int = 8,
    seed: int = 24,
    shuffle: bool = True,
) -> DataLoader[dict[str, Tensor]]:
    """Resolve durable episode asset references into one provenance-checked training stream.

    Every example must have the same configured modality set. Resolvers must return
    decoded native inputs/features; they never receive arbitrary URLs or filesystem paths.
    """
    if not examples:
        raise ValueError("memory-linked training requires at least one experience")
    ids = {item.example_id for item in examples}
    if len(ids) != len(examples):
        raise ValueError("experience IDs must be unique")
    visual_refs = dict(visual_asset_refs or {})
    video_refs = dict(video_asset_refs or {})
    if set(visual_refs) - ids or set(video_refs) - ids:
        raise ValueError("asset references contain an unknown experience ID")
    if not visual_refs and not video_refs:
        raise ValueError("at least one durable visual or video reference is required")
    if visual_refs and set(visual_refs) != ids:
        raise ValueError("visual references must cover every example in this training stream")
    if video_refs and set(video_refs) != ids:
        raise ValueError("video references must cover every example in this training stream")
    if bool(visual_refs) != callable(resolve_visual_features):
        raise ValueError("visual references require a visual feature resolver")
    if bool(video_refs) != callable(resolve_video_clip):
        raise ValueError("video references require a video clip resolver")
    visual_records = None
    if visual_refs:
        if not visual_input_dims:
            raise ValueError("visual_input_dims are required for resolved visual features")
        visual_records = []
        for example in examples:
            refs = visual_refs[example.example_id]
            if not isinstance(refs, Mapping) or not refs or any(
                not isinstance(key, str) or not isinstance(value, str) or not value.strip()
                for key, value in refs.items()
            ):
                raise ValueError("visual asset references must be non-empty string mappings")
            features = resolve_visual_features(refs)  # type: ignore[misc]
            visual_records.append(VisualFeatureRecord(
                example_id=example.example_id, features=features,
                source=example.source, license_id=example.license_id,
                rights_verified=example.rights_verified,
            ))
    video_records = None
    if video_refs:
        video_records = []
        for example in examples:
            refs = video_refs[example.example_id]
            if not isinstance(refs, Mapping) or set(refs) != {"clip_reference_id"}:
                raise ValueError("video references must contain exactly clip_reference_id")
            reference_id = refs["clip_reference_id"]
            if not isinstance(reference_id, str) or not reference_id.strip():
                raise ValueError("video clip reference ID must be non-empty")
            clip = resolve_video_clip(refs)  # type: ignore[misc]
            video_records.append(VideoFeatureRecord(
                example_id=example.example_id, clip=clip,
                source=example.source, license_id=example.license_id,
                rights_verified=example.rights_verified,
            ))
    return build_cognitive_multimodal_dataloader(
        examples, visual_records, tokenizer, ontology,
        visual_input_dims=visual_input_dims if visual_records is not None else None,
        video_records=video_records, max_length=max_length,
        batch_size=batch_size, seed=seed, shuffle=shuffle,
    )
