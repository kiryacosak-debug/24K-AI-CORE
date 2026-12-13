"""Rights-aware, multi-task experiences for native 24K cognitive training."""
from __future__ import annotations

import hashlib
import json
import math
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Literal, Mapping, Sequence

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from ..tokenization import NativeBPETokenizer

SplitName = Literal["train", "validation", "test"]


@dataclass(frozen=True)
class ActionOntology:
    """Versioned, caller-defined action labels with stable integer indices."""

    ontology_id: str
    action_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.ontology_id, str) or not self.ontology_id.strip():
            raise ValueError("ontology_id must be a non-empty string")
        if not isinstance(self.action_ids, tuple) or not self.action_ids:
            raise ValueError("action_ids must be a non-empty tuple")
        if any(not isinstance(item, str) or not item.strip() for item in self.action_ids):
            raise ValueError("action_ids must contain non-empty strings")
        if len(self.action_ids) != len(set(self.action_ids)):
            raise ValueError("action_ids must be unique")

    @property
    def size(self) -> int:
        return len(self.action_ids)

    def index(self, action_id: str) -> int:
        try:
            return self.action_ids.index(action_id)
        except ValueError:
            raise KeyError(f"unknown action_id: {action_id}") from None

    def action(self, index: int) -> str:
        if type(index) is not int or not 0 <= index < len(self.action_ids):
            raise KeyError(f"unknown action index: {index}")
        return self.action_ids[index]

    def save(self, path: str | Path) -> None:
        payload = {
            "format_version": 1,
            "ontology_id": self.ontology_id,
            "action_ids": list(self.action_ids),
        }
        Path(path).write_text(
            json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "ActionOntology":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if (
            not isinstance(payload, dict)
            or payload.get("format_version") != 1
            or not isinstance(payload.get("action_ids"), list)
        ):
            raise ValueError("unsupported or malformed action ontology")
        return cls(payload.get("ontology_id"), tuple(payload["action_ids"]))


@dataclass(frozen=True)
class CognitiveTrainingExample:
    example_id: str
    group_id: str
    text: str
    action_id: str
    value_target: float
    source: str
    license_id: str
    rights_verified: bool
    observed_action_outcome_value: float | None = None
    counterfactual_action_values: Mapping[str, float] | None = None

    def __post_init__(self) -> None:
        for name in ("example_id", "group_id", "text", "action_id", "source", "license_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
            object.__setattr__(self, name, value.strip())
        if isinstance(self.value_target, bool) or not isinstance(self.value_target, (int, float)):
            raise ValueError("value_target must be a finite number")
        if not math.isfinite(float(self.value_target)):
            raise ValueError("value_target must be a finite number")
        object.__setattr__(self, "value_target", float(self.value_target))
        if not isinstance(self.rights_verified, bool):
            raise ValueError("rights_verified must be boolean")
        if self.observed_action_outcome_value is not None:
            if (isinstance(self.observed_action_outcome_value, bool)
                    or not isinstance(self.observed_action_outcome_value, (int, float))
                    or not math.isfinite(float(self.observed_action_outcome_value))):
                raise ValueError("observed_action_outcome_value must be finite when supplied")
            object.__setattr__(self, "observed_action_outcome_value", float(self.observed_action_outcome_value))
        if self.counterfactual_action_values is not None:
            if not isinstance(self.counterfactual_action_values, Mapping) or not self.counterfactual_action_values:
                raise ValueError("counterfactual_action_values must be a non-empty action-to-value mapping")
            checked: dict[str, float] = {}
            for action_id, value in self.counterfactual_action_values.items():
                if not isinstance(action_id, str) or not action_id.strip():
                    raise ValueError("counterfactual action IDs must be non-empty strings")
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or not -1.0 <= float(value) <= 1.0:
                    raise ValueError("counterfactual action values must be finite and in [-1, 1]")
                checked[action_id.strip()] = float(value)
            object.__setattr__(self, "counterfactual_action_values", checked)


class CognitiveExperienceCorpus:
    """In-memory labeled examples; rights, source, and task labels are explicit."""

    def __init__(self) -> None:
        self._examples: dict[str, CognitiveTrainingExample] = {}
        self._content: set[str] = set()

    @staticmethod
    def _canonical(text: str) -> str:
        return " ".join(unicodedata.normalize("NFC", text).split())

    def add(self, example: CognitiveTrainingExample) -> None:
        if not isinstance(example, CognitiveTrainingExample):
            raise TypeError("example must be a CognitiveTrainingExample")
        if not example.rights_verified:
            raise PermissionError("training example requires verified usage rights")
        if example.example_id in self._examples:
            raise ValueError("duplicate example_id")
        digest = hashlib.sha256(self._canonical(example.text).encode("utf-8")).hexdigest()
        if digest in self._content:
            raise ValueError("duplicate canonical training text")
        self._examples[example.example_id] = example
        self._content.add(digest)

    def examples(self) -> tuple[CognitiveTrainingExample, ...]:
        return tuple(self._examples[key] for key in sorted(self._examples))

    def split(
        self, *, seed: str = "24k-cognitive-v1",
        validation_fraction: float = 0.1, test_fraction: float = 0.1,
    ) -> dict[SplitName, tuple[CognitiveTrainingExample, ...]]:
        if not isinstance(seed, str) or not seed:
            raise ValueError("seed must be a non-empty string")
        if (
            isinstance(validation_fraction, bool) or isinstance(test_fraction, bool)
            or not isinstance(validation_fraction, (int, float))
            or not isinstance(test_fraction, (int, float))
            or not math.isfinite(float(validation_fraction))
            or not math.isfinite(float(test_fraction))
            or not 0 <= validation_fraction < 1
            or not 0 <= test_fraction < 1
            or validation_fraction + test_fraction >= 1
        ):
            raise ValueError("split fractions must be finite, non-negative, and sum to less than one")
        groups: dict[str, list[CognitiveTrainingExample]] = {}
        for example in self.examples():
            groups.setdefault(example.group_id, []).append(example)
        result: dict[SplitName, list[CognitiveTrainingExample]] = {
            "train": [], "validation": [], "test": [],
        }
        for group_id in sorted(groups):
            value = int(hashlib.sha256(
                f"{seed}:{group_id}".encode("utf-8")
            ).hexdigest()[:16], 16) / 0xFFFFFFFFFFFFFFFF
            name: SplitName = (
                "test" if value < test_fraction else
                "validation" if value < test_fraction + validation_fraction else
                "train"
            )
            result[name].extend(groups[group_id])
        return {name: tuple(sorted(items, key=lambda item: item.example_id))
                for name, items in result.items()}

    def train_tokenizer(
        self, splits: dict[SplitName, tuple[CognitiveTrainingExample, ...]],
        *, vocab_size: int = 1024,
    ) -> NativeBPETokenizer:
        if set(splits) != {"train", "validation", "test"}:
            raise ValueError("all train, validation, and test splits are required")
        if not splits["train"]:
            raise ValueError("training split is empty")
        split_names = ("train", "validation", "test")
        group_sets = {
            name: {item.group_id for item in splits[name]}
            for name in split_names
        }
        if (
            group_sets["train"] & group_sets["validation"]
            or group_sets["train"] & group_sets["test"]
            or group_sets["validation"] & group_sets["test"]
        ):
            raise ValueError("group leakage detected between dataset splits")
        id_sets = {
            name: [item.example_id for item in splits[name]]
            for name in split_names
        }
        if any(len(ids) != len(set(ids)) for ids in id_sets.values()):
            raise ValueError("duplicate example_id found within a dataset split")
        if (
            set(id_sets["train"]) & set(id_sets["validation"])
            or set(id_sets["train"]) & set(id_sets["test"])
            or set(id_sets["validation"]) & set(id_sets["test"])
        ):
            raise ValueError("example leakage detected between dataset splits")
        for example in (*splits["train"], *splits["validation"], *splits["test"]):
            if not example.rights_verified or not example.source or not example.license_id:
                raise PermissionError("unverified example found in dataset split")
        return NativeBPETokenizer.train(
            (item.text for item in splits["train"]), vocab_size=vocab_size,
        )


class NativeCognitiveDataset(Dataset[dict[str, Tensor]]):
    """Tokenized text paired with explicitly supplied action and value targets."""

    def __init__(
        self, examples: Sequence[CognitiveTrainingExample],
        tokenizer: NativeBPETokenizer, ontology: ActionOntology, *,
        max_length: int,
    ) -> None:
        if not examples:
            raise ValueError("dataset split must contain at least one example")
        if type(max_length) is not int or max_length < 2:
            raise ValueError("max_length must be an integer >= 2")
        if not isinstance(ontology, ActionOntology):
            raise TypeError("ontology must be an ActionOntology")
        self._rows: list[dict[str, Tensor]] = []
        for example in examples:
            if not example.rights_verified or not example.source or not example.license_id:
                raise PermissionError("dataset contains an example without verified rights")
            ids = tokenizer.encode(example.text, add_bos=True, add_eos=True)
            if len(ids) > max_length:
                ids = ids[:max_length - 1] + [tokenizer.EOS_ID]
            self._rows.append({
                "input_ids": torch.tensor(ids, dtype=torch.long),
                "action_target": torch.tensor(ontology.index(example.action_id), dtype=torch.long),
                "value_target": torch.tensor(example.value_target, dtype=torch.float32),
                "action_outcome_value_target": torch.tensor(
                    0.0 if example.observed_action_outcome_value is None
                    else example.observed_action_outcome_value, dtype=torch.float32,
                ),
                "action_outcome_value_mask": torch.tensor(
                    example.observed_action_outcome_value is not None, dtype=torch.bool,
                ),
                "counterfactual_action_values": torch.tensor([
                    0.0 if example.counterfactual_action_values is None
                    or action_id not in example.counterfactual_action_values
                    else example.counterfactual_action_values[action_id]
                    for action_id in ontology.action_ids
                ], dtype=torch.float32),
                "counterfactual_action_value_mask": torch.tensor([
                    example.counterfactual_action_values is not None
                    and action_id in example.counterfactual_action_values
                    for action_id in ontology.action_ids
                ], dtype=torch.bool),
                "example_index": torch.tensor(len(self._rows), dtype=torch.long),
            })

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        return {key: value.clone() for key, value in self._rows[index].items()}


def collate_cognitive_examples(rows: Sequence[dict[str, Tensor]], *, pad_token_id: int) -> dict[str, Tensor]:
    if not rows:
        raise ValueError("cannot collate an empty batch")
    sequences = [row["input_ids"] for row in rows]
    if any(item.ndim != 1 or item.numel() < 2 or item.dtype != torch.long for item in sequences):
        raise ValueError("input_ids must be one-dimensional torch.long sequences")
    lengths = torch.tensor([item.numel() for item in sequences], dtype=torch.long)
    width = int(lengths.max().item())
    input_ids = torch.full((len(rows), width), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((len(rows), width), dtype=torch.bool)
    for index, sequence in enumerate(sequences):
        input_ids[index, :sequence.numel()] = sequence
        attention_mask[index, :sequence.numel()] = True
    action_targets = torch.stack([row["action_target"] for row in rows])
    value_targets = torch.stack([row["value_target"] for row in rows])
    result = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "action_targets": action_targets,
        "value_targets": value_targets,
        "action_outcome_value_targets": torch.stack([row["action_outcome_value_target"] for row in rows]),
        "action_outcome_value_mask": torch.stack([row["action_outcome_value_mask"] for row in rows]),
        "counterfactual_action_value_targets": torch.stack([row["counterfactual_action_values"] for row in rows]),
        "counterfactual_action_value_mask": torch.stack([row["counterfactual_action_value_mask"] for row in rows]),
    }
    if all("example_index" in row for row in rows):
        result["example_indices"] = torch.stack([row["example_index"] for row in rows])
    elif any("example_index" in row for row in rows):
        raise ValueError("example_index must be present for every row or none")
    return result


def build_cognitive_dataloader(
    examples: Sequence[CognitiveTrainingExample], tokenizer: NativeBPETokenizer,
    ontology: ActionOntology, *, max_length: int = 512, batch_size: int = 8,
    seed: int = 24, shuffle: bool,
) -> DataLoader[dict[str, Tensor]]:
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    dataset = NativeCognitiveDataset(examples, tokenizer, ontology, max_length=max_length)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, generator=generator,
        collate_fn=lambda rows: collate_cognitive_examples(
            rows, pad_token_id=tokenizer.PAD_ID,
        ),
        drop_last=False,
    )
