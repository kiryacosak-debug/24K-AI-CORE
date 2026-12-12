"""Torch dataset and deterministic batching for native 24K text pretraining."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from ..tokenization import NativeBPETokenizer
from .text_corpus import NativeTextCorpus, TextExample


@dataclass(frozen=True)
class TextBatchConfig:
    max_length: int = 512
    batch_size: int = 8
    seed: int = 24

    def __post_init__(self) -> None:
        if type(self.max_length) is not int or self.max_length < 2:
            raise ValueError("max_length must be an integer >= 2")
        if type(self.batch_size) is not int or self.batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if type(self.seed) is not int:
            raise ValueError("seed must be an integer")


class NativeTextDataset(Dataset[Tensor]):
    """Immutable token-sequence dataset built from a rights-checked corpus split."""

    def __init__(
        self,
        examples: Sequence[TextExample],
        tokenizer: NativeBPETokenizer,
        *,
        max_length: int,
    ) -> None:
        if not examples:
            raise ValueError("dataset split must contain at least one example")
        if type(max_length) is not int or max_length < 2:
            raise ValueError("max_length must be an integer >= 2")
        self.tokenizer = tokenizer
        self.max_length = max_length
        self._sequences: list[Tensor] = []
        for example in examples:
            if not example.rights_verified or not example.source or not example.license_id:
                raise PermissionError("dataset contains an example without verified rights")
            ids = tokenizer.encode(example.text, add_bos=True, add_eos=True)
            if len(ids) > max_length:
                ids = ids[: max_length - 1] + [tokenizer.EOS_ID]
            if len(ids) < 2:
                raise ValueError("each training example must contain at least two tokens")
            self._sequences.append(torch.tensor(ids, dtype=torch.long))

    def __len__(self) -> int:
        return len(self._sequences)

    def __getitem__(self, index: int) -> Tensor:
        return self._sequences[index].clone()


def collate_text_sequences(sequences: Sequence[Tensor], *, pad_token_id: int = 256) -> dict[str, Tensor]:
    """Right-pad a batch and return a boolean attention mask."""
    if not sequences:
        raise ValueError("cannot collate an empty batch")
    if type(pad_token_id) is not int or pad_token_id < 0:
        raise ValueError("pad_token_id must be a non-negative integer")
    if any(sequence.ndim != 1 or sequence.numel() < 2 for sequence in sequences):
        raise ValueError("each sequence must be one-dimensional with at least two tokens")
    if any(sequence.dtype != torch.long for sequence in sequences):
        raise ValueError("token sequences must use torch.long")
    lengths = torch.tensor([sequence.numel() for sequence in sequences], dtype=torch.long)
    width = int(lengths.max().item())
    input_ids = torch.full((len(sequences), width), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((len(sequences), width), dtype=torch.bool)
    for row, sequence in enumerate(sequences):
        length = sequence.numel()
        input_ids[row, :length] = sequence
        attention_mask[row, :length] = True
    return {"input_ids": input_ids, "attention_mask": attention_mask}


def build_text_dataloader(
    examples: Sequence[TextExample],
    tokenizer: NativeBPETokenizer,
    config: TextBatchConfig = TextBatchConfig(),
    *,
    shuffle: bool,
) -> DataLoader[dict[str, Tensor]]:
    dataset = NativeTextDataset(examples, tokenizer, max_length=config.max_length)
    generator = torch.Generator()
    generator.manual_seed(config.seed)
    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=shuffle,
        generator=generator,
        collate_fn=lambda rows: collate_text_sequences(
            rows, pad_token_id=tokenizer.PAD_ID
        ),
        drop_last=False,
    )
