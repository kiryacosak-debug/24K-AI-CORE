"""Tenant-scoped storage and retrieval for differentiable associative memory reads."""
from __future__ import annotations
from dataclasses import dataclass
import torch
from torch import Tensor


@dataclass(frozen=True)
class NeuralMemoryEntry:
    entry_id: str
    tenant_id: str
    key: Tensor
    value: Tensor
    source: str
    license_id: str
    rights_verified: bool

    def __post_init__(self) -> None:
        for name in ("entry_id", "tenant_id", "source", "license_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
            object.__setattr__(self, name, value.strip())
        if self.rights_verified is not True:
            raise PermissionError("neural memory requires verified usage rights")
        if not isinstance(self.key, Tensor) or not isinstance(self.value, Tensor):
            raise TypeError("key and value must be torch tensors")
        if self.key.ndim != 1 or self.value.ndim != 1 or self.key.shape != self.value.shape:
            raise ValueError("key and value must be matching one-dimensional vectors")
        if not bool(torch.isfinite(self.key).all()) or not bool(torch.isfinite(self.value).all()):
            raise ValueError("key and value must be finite")
        object.__setattr__(self, "key", self.key.detach().to(device="cpu", dtype=torch.float32).clone())
        object.__setattr__(self, "value", self.value.detach().to(device="cpu", dtype=torch.float32).clone())


@dataclass(frozen=True)
class NeuralMemoryBatch:
    entry_ids: tuple[str, ...]
    keys: Tensor
    values: Tensor
    mask: Tensor


class TenantNeuralMemoryStore:
    """Append-only CPU store; tenant filtering precedes all similarity scoring."""
    def __init__(self, width: int) -> None:
        if type(width) is not int or width < 1:
            raise ValueError("width must be a positive integer")
        self.width = width
        self._entries: dict[tuple[str, str], NeuralMemoryEntry] = {}

    def add(self, entry: NeuralMemoryEntry) -> None:
        if not isinstance(entry, NeuralMemoryEntry):
            raise TypeError("entry must be a NeuralMemoryEntry")
        if entry.key.numel() != self.width:
            raise ValueError("entry width does not match store width")
        key = (entry.tenant_id, entry.entry_id)
        if key in self._entries:
            raise ValueError("entry_id already exists for this tenant")
        self._entries[key] = entry

    def retrieve(self, query: Tensor, *, tenant_id: str, limit: int = 8) -> NeuralMemoryBatch:
        if not isinstance(tenant_id, str) or not tenant_id.strip():
            raise ValueError("tenant_id must be a non-empty string")
        if not isinstance(query, Tensor) or query.ndim != 1 or query.numel() != self.width:
            raise ValueError("query must be a vector matching store width")
        if not bool(torch.isfinite(query).all()):
            raise ValueError("query must be finite")
        if type(limit) is not int or limit < 1:
            raise ValueError("limit must be a positive integer")
        candidates = [
            item for (tenant, _), item in self._entries.items()
            if tenant == tenant_id.strip()
        ]
        if not candidates:
            return NeuralMemoryBatch(
                (), torch.empty((1, 0, self.width), dtype=torch.float32),
                torch.empty((1, 0, self.width), dtype=torch.float32),
                torch.empty((1, 0), dtype=torch.bool),
            )
        keys = torch.stack([item.key for item in candidates])
        scores = torch.nn.functional.cosine_similarity(
            keys, query.detach().to(device="cpu", dtype=torch.float32).unsqueeze(0), dim=-1,
        )
        ranked = sorted(
            range(len(candidates)),
            key=lambda index: (-float(scores[index]), candidates[index].entry_id),
        )[:limit]
        selected = [candidates[index] for index in ranked]
        return NeuralMemoryBatch(
            tuple(item.entry_id for item in selected),
            torch.stack([item.key for item in selected]).unsqueeze(0),
            torch.stack([item.value for item in selected]).unsqueeze(0),
            torch.ones((1, len(selected)), dtype=torch.bool),
        )

    def entries_for_tenant(self, tenant_id: str) -> tuple[NeuralMemoryEntry, ...]:
        """Return a stable read-only snapshot for one tenant only."""
        if not isinstance(tenant_id, str) or not tenant_id.strip():
            raise ValueError("tenant_id must be a non-empty string")
        tenant = tenant_id.strip()
        return tuple(
            self._entries[key] for key in sorted(self._entries)
            if key[0] == tenant
        )

    def __len__(self) -> int:
        return len(self._entries)
