"""Rights-aware text corpus preparation for native 24K training."""
from __future__ import annotations

import hashlib
import unicodedata
from dataclasses import dataclass
from typing import Iterable, Literal

from ..tokenization import NativeBPETokenizer

SplitName = Literal["train", "validation", "test"]


@dataclass(frozen=True)
class TextExample:
    example_id: str
    text: str
    content_sha256: str
    source: str
    license_id: str
    rights_verified: bool


class NativeTextCorpus:
    """In-memory text corpus requiring explicit source and rights for every example."""

    def __init__(self) -> None:
        self._examples: dict[str, TextExample] = {}

    @staticmethod
    def _canonical(text: str) -> str:
        return " ".join(unicodedata.normalize("NFC", text).split())

    def add(
        self,
        text: str,
        *,
        source: str,
        license_id: str,
        rights_verified: bool,
    ) -> TextExample:
        if not isinstance(text, str) or not self._canonical(text):
            raise ValueError("text example must be a non-empty string")
        if not isinstance(source, str) or not source.strip():
            raise ValueError("source is required")
        if not isinstance(license_id, str) or not license_id.strip():
            raise ValueError("license_id is required")
        if rights_verified is not True:
            raise PermissionError("text cannot enter the corpus without verified usage rights")
        canonical = self._canonical(text)
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        if digest in self._examples:
            raise ValueError("duplicate canonical text example")
        example = TextExample(
            example_id=digest[:20],
            text=text,
            content_sha256=digest,
            source=source.strip(),
            license_id=license_id.strip(),
            rights_verified=True,
        )
        self._examples[digest] = example
        return example

    def examples(self) -> tuple[TextExample, ...]:
        return tuple(self._examples[key] for key in sorted(self._examples))

    def split(
        self,
        *,
        seed: str = "24k-v1",
        validation_fraction: float = 0.1,
        test_fraction: float = 0.1,
    ) -> dict[SplitName, tuple[TextExample, ...]]:
        """Deterministic content-hash split; identical canonical text cannot leak."""
        if not isinstance(seed, str) or not seed:
            raise ValueError("seed must be a non-empty string")
        if not 0 <= validation_fraction < 1 or not 0 <= test_fraction < 1:
            raise ValueError("split fractions must be in [0, 1)")
        if validation_fraction + test_fraction >= 1:
            raise ValueError("validation and test fractions must sum to less than one")
        result: dict[SplitName, list[TextExample]] = {
            "train": [], "validation": [], "test": []
        }
        for example in self.examples():
            value = int(hashlib.sha256(
                f"{seed}:{example.content_sha256}".encode("ascii")
            ).hexdigest()[:16], 16) / 0xFFFFFFFFFFFFFFFF
            if value < test_fraction:
                result["test"].append(example)
            elif value < test_fraction + validation_fraction:
                result["validation"].append(example)
            else:
                result["train"].append(example)
        return {name: tuple(items) for name, items in result.items()}

    def train_tokenizer(
        self,
        splits: dict[SplitName, tuple[TextExample, ...]],
        *,
        vocab_size: int = 1024,
    ) -> NativeBPETokenizer:
        """Fit vocabulary on training partition only to prevent evaluation leakage."""
        if set(splits) != {"train", "validation", "test"}:
            raise ValueError("all train, validation, and test splits are required")
        train = splits["train"]
        if not train:
            raise ValueError("training split is empty")
        train_hashes = {item.content_sha256 for item in train}
        other_hashes = {
            item.content_sha256
            for name in ("validation", "test")
            for item in splits[name]
        }
        if train_hashes & other_hashes:
            raise ValueError("content leakage detected between training and evaluation splits")
        for example in (*train, *splits["validation"], *splits["test"]):
            if not example.rights_verified or not example.source or not example.license_id:
                raise PermissionError("unverified example found in dataset split")
        return NativeBPETokenizer.train(
            (example.text for example in train), vocab_size=vocab_size
        )

    @staticmethod
    def encode_examples(
        examples: Iterable[TextExample],
        tokenizer: NativeBPETokenizer,
        *,
        max_length: int,
    ) -> list[list[int]]:
        if type(max_length) is not int or max_length < 2:
            raise ValueError("max_length must be an integer >= 2")
        encoded: list[list[int]] = []
        for example in examples:
            ids = tokenizer.encode(example.text, add_bos=True, add_eos=True)
            if len(ids) > max_length:
                ids = ids[: max_length - 1] + [tokenizer.EOS_ID]
            encoded.append(ids)
        return encoded
