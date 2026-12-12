"""Rights-aware dataset and batching for precomputed visual cognition features."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from core24k.data.cognitive_experiences import (
    ActionOntology, CognitiveTrainingExample, NativeCognitiveDataset,
    collate_cognitive_examples,
)
from core24k.tokenization import NativeBPETokenizer

_VISUAL_KEYS = {"identity", "pose", "depth", "edit"}


@dataclass(frozen=True)
class VisualFeatureRecord:
    """Precomputed visual tensors tied to one rights-verified training example."""

    example_id: str
    features: Mapping[str, Tensor]
    source: str
    license_id: str
    rights_verified: bool

    def __post_init__(self) -> None:
        for name in ("example_id", "source", "license_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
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
            if tensor.numel() == 0 or not bool(torch.isfinite(tensor).all()):
                raise ValueError(f"{name} visual features must be non-empty and finite")
            if name == "identity" and (tensor.ndim not in (1, 2) or tensor.shape[-1] <= 0):
                raise ValueError("identity features must have shape [D] or [N,D]")
            if name == "pose" and (tensor.ndim != 2 or tensor.shape[-1] != 3):
                raise ValueError("pose features must have shape [K,3]")
            if name in {"depth", "edit"} and (tensor.ndim != 3 or min(tensor.shape) <= 0):
                raise ValueError(f"{name} features must have shape [C,H,W]")
            copied[name] = tensor
        object.__setattr__(self, "features", copied)


class NativeCognitiveMultimodalDataset(Dataset[dict[str, Tensor]]):
    """Join text/action/value examples with provenance-matched visual features."""

    def __init__(
        self, examples: Sequence[CognitiveTrainingExample],
        visual_records: Sequence[VisualFeatureRecord],
        tokenizer: NativeBPETokenizer, ontology: ActionOntology, *,
        max_length: int, visual_input_dims: Mapping[str, int],
    ) -> None:
        if not examples:
            raise ValueError("multimodal dataset requires examples")
        if not visual_input_dims or set(visual_input_dims) - _VISUAL_KEYS:
            raise ValueError("visual_input_dims must configure supported visual branches")
        if any(type(size) is not int or size <= 0 for size in visual_input_dims.values()):
            raise ValueError("visual input dimensions must be positive integers")
        example_map = {item.example_id: item for item in examples}
        if len(example_map) != len(examples):
            raise ValueError("example IDs must be unique")
        record_map = {item.example_id: item for item in visual_records}
        if len(record_map) != len(visual_records):
            raise ValueError("visual feature record IDs must be unique")
        if set(record_map) != set(example_map):
            raise ValueError("visual feature records must match every example exactly")
        branch_shapes: dict[str, tuple[int, ...]] = {}
        for example_id, record in record_map.items():
            example = example_map[example_id]
            if record.source != example.source or record.license_id != example.license_id:
                raise PermissionError("visual feature provenance must match its training example")
            if not record.rights_verified or not example.rights_verified:
                raise PermissionError("multimodal training requires verified text and visual rights")
            if set(record.features) != set(visual_input_dims):
                raise ValueError("every visual record must contain exactly the configured branches")
            for name, tensor in record.features.items():
                expected = visual_input_dims[name]
                actual = tensor.shape[-1] if name == "identity" else (
                    3 if name == "pose" else tensor.shape[0]
                )
                if actual != expected:
                    raise ValueError(f"{name} feature dimension does not match visual_input_dims")
                shape = tuple(tensor.shape)
                if name in branch_shapes and branch_shapes[name] != shape:
                    raise ValueError("visual feature tensor shapes must be batch-compatible")
                branch_shapes[name] = shape

        self._text = NativeCognitiveDataset(
            examples, tokenizer, ontology, max_length=max_length,
        )
        self._example_ids = tuple(item.example_id for item in examples)
        self._records = record_map

    def __len__(self) -> int:
        return len(self._example_ids)

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        example_id = self._example_ids[index]
        row = self._text[index]
        for name, tensor in self._records[example_id].features.items():
            row[f"visual_{name}"] = tensor.clone()
        return row


def collate_cognitive_multimodal(
    rows: Sequence[dict[str, Tensor]], *, pad_token_id: int,
) -> dict[str, Tensor]:
    if not rows:
        raise ValueError("cannot collate an empty multimodal batch")
    visual_names = sorted(key for key in rows[0] if key.startswith("visual_"))
    expected = {"input_ids", "action_target", "value_target", *visual_names}
    for row in rows:
        if set(row) != expected:
            raise ValueError("all multimodal examples in a batch must expose the same fields")
    text_rows = [
        {key: value for key, value in row.items() if not key.startswith("visual_")}
        for row in rows
    ]
    batch = collate_cognitive_examples(text_rows, pad_token_id=pad_token_id)
    for name in visual_names:
        tensors = [row[name] for row in rows]
        if any(item.shape != tensors[0].shape for item in tensors):
            raise ValueError("visual tensors in a batch must have identical shapes")
        batch[name] = torch.stack(tensors)
    return batch


def build_cognitive_multimodal_dataloader(
    examples: Sequence[CognitiveTrainingExample],
    visual_records: Sequence[VisualFeatureRecord],
    tokenizer: NativeBPETokenizer, ontology: ActionOntology, *,
    visual_input_dims: Mapping[str, int], max_length: int = 512,
    batch_size: int = 8, seed: int = 24, shuffle: bool,
) -> DataLoader[dict[str, Tensor]]:
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    dataset = NativeCognitiveMultimodalDataset(
        examples, visual_records, tokenizer, ontology,
        max_length=max_length, visual_input_dims=visual_input_dims,
    )
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, generator=generator,
        collate_fn=lambda rows: collate_cognitive_multimodal(
            rows, pad_token_id=tokenizer.PAD_ID,
        ),
        drop_last=False,
    )
