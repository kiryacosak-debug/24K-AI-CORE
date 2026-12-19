"""Deterministic, corpus-trained byte-pair tokenizer owned by 24K."""
from __future__ import annotations

import json
import hashlib
from collections import Counter
from pathlib import Path
from typing import Iterable


class NativeBPETokenizer:
    """A reversible UTF-8 byte BPE tokenizer with no external vocabulary or model."""

    FORMAT_VERSION = 1
    TOKENIZER_ID = "24k-byte-bpe-v1"
    BYTE_VOCAB_SIZE = 256
    PAD_ID = 256
    BOS_ID = 257
    EOS_ID = 258
    MERGE_START_ID = 259

    def __init__(self, merges: list[tuple[int, int]] | None = None) -> None:
        self.merges = list(merges or [])
        self._validate_merges()
        self._merge_ranks = {pair: rank for rank, pair in enumerate(self.merges)}
        self._token_bytes: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        for token_id, (left, right) in enumerate(self.merges, self.MERGE_START_ID):
            if left not in self._token_bytes or right not in self._token_bytes:
                raise ValueError("merge references a token that has not been defined")
            self._token_bytes[token_id] = self._token_bytes[left] + self._token_bytes[right]

    @property
    def vocab_size(self) -> int:
        return self.MERGE_START_ID + len(self.merges)

    @property
    def fingerprint(self) -> str:
        """Stable SHA-256 identity for the exact token-to-byte mapping."""
        payload = {
            "format_version": self.FORMAT_VERSION,
            "tokenizer_id": self.TOKENIZER_ID,
            "special_tokens": {
                "pad": self.PAD_ID,
                "bos": self.BOS_ID,
                "eos": self.EOS_ID,
            },
            "merges": [list(pair) for pair in self.merges],
        }
        encoded = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def _validate_merges(self) -> None:
        known = set(range(self.BYTE_VOCAB_SIZE))
        for pair in self.merges:
            if (
                not isinstance(pair, tuple)
                or len(pair) != 2
                or any(type(token) is not int for token in pair)
                or pair[0] not in known
                or pair[1] not in known
            ):
                raise ValueError("invalid or forward-referencing BPE merge")
            known.add(self.MERGE_START_ID + len(known) - self.BYTE_VOCAB_SIZE)

    @classmethod
    def train(cls, texts: Iterable[str], *, vocab_size: int = 1024) -> "NativeBPETokenizer":
        """Learn deterministic pair merges from caller-supplied UTF-8 text."""
        if type(vocab_size) is not int or vocab_size < cls.MERGE_START_ID:
            raise ValueError(f"vocab_size must be an integer >= {cls.MERGE_START_ID}")
        sequences: list[list[int]] = []
        for text in texts:
            if not isinstance(text, str):
                raise TypeError("training corpus must contain only strings")
            if text:
                sequences.append(list(text.encode("utf-8")))
        if not sequences:
            raise ValueError("training corpus must contain at least one non-empty text")

        merges: list[tuple[int, int]] = []
        next_id = cls.MERGE_START_ID
        while next_id < vocab_size:
            counts: Counter[tuple[int, int]] = Counter()
            for sequence in sequences:
                counts.update(zip(sequence, sequence[1:]))
            if not counts:
                break
            best_pair, frequency = min(
                counts.items(), key=lambda item: (-item[1], item[0])
            )
            if frequency < 2:
                break

            left, right = best_pair
            merged_sequences: list[list[int]] = []
            for sequence in sequences:
                merged: list[int] = []
                index = 0
                while index < len(sequence):
                    if (
                        index + 1 < len(sequence)
                        and sequence[index] == left
                        and sequence[index + 1] == right
                    ):
                        merged.append(next_id)
                        index += 2
                    else:
                        merged.append(sequence[index])
                        index += 1
                merged_sequences.append(merged)
            sequences = merged_sequences
            merges.append(best_pair)
            next_id += 1
        return cls(merges)

    def encode(
        self, text: str, *, add_bos: bool = False, add_eos: bool = False
    ) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        tokens = list(text.encode("utf-8"))
        while len(tokens) > 1:
            candidates = [
                (self._merge_ranks[(tokens[i], tokens[i + 1])], i)
                for i in range(len(tokens) - 1)
                if (tokens[i], tokens[i + 1]) in self._merge_ranks
            ]
            if not candidates:
                break
            rank = min(candidates)[0]
            left, right = self.merges[rank]
            merged_id = self.MERGE_START_ID + rank
            output: list[int] = []
            index = 0
            while index < len(tokens):
                if (
                    index + 1 < len(tokens)
                    and tokens[index] == left
                    and tokens[index + 1] == right
                ):
                    output.append(merged_id)
                    index += 2
                else:
                    output.append(tokens[index])
                    index += 1
            tokens = output
        if add_bos:
            tokens.insert(0, self.BOS_ID)
        if add_eos:
            tokens.append(self.EOS_ID)
        return tokens

    def decode(
        self,
        token_ids: Iterable[int],
        *,
        skip_special_tokens: bool = True,
        errors: str = "strict",
    ) -> str:
        if errors not in {"strict", "replace", "ignore"}:
            raise ValueError("errors must be 'strict', 'replace', or 'ignore'")
        output = bytearray()
        special = {self.PAD_ID, self.BOS_ID, self.EOS_ID}
        for token_id in token_ids:
            if type(token_id) is not int:
                raise TypeError("token IDs must be integers")
            if token_id in special:
                if not skip_special_tokens:
                    raise ValueError("special tokens do not represent text bytes")
                continue
            token_bytes = self._token_bytes.get(token_id)
            if token_bytes is None:
                raise ValueError(f"unknown token ID: {token_id}")
            output.extend(token_bytes)
        return output.decode("utf-8", errors=errors)

    def save(self, path: str | Path) -> None:
        payload = {
            "format_version": self.FORMAT_VERSION,
            "tokenizer": "24k-byte-bpe",
            "merges": [list(pair) for pair in self.merges],
        }
        Path(path).write_text(
            json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "NativeBPETokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if (
            not isinstance(payload, dict)
            or payload.get("format_version") != cls.FORMAT_VERSION
            or payload.get("tokenizer") != "24k-byte-bpe"
            or not isinstance(payload.get("merges"), list)
        ):
            raise ValueError("unsupported or malformed 24K tokenizer file")
        merges: list[tuple[int, int]] = []
        for pair in payload["merges"]:
            if (
                not isinstance(pair, list)
                or len(pair) != 2
                or any(type(token) is not int for token in pair)
            ):
                raise ValueError("malformed BPE merge entry")
            merges.append((pair[0], pair[1]))
        return cls(merges)
