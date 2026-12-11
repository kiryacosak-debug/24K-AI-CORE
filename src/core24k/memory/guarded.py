"""Separated character memory with validator-gated identity updates."""
from __future__ import annotations
from dataclasses import dataclass
from collections import deque

@dataclass(frozen=True)
class MemoryItem:
    key: str
    value: str
    category: str

class GuardedMemory:
    def __init__(self, working_capacity: int = 32) -> None:
        if working_capacity < 1:
            raise ValueError("working_capacity must be positive")
        self._identity: dict[str, MemoryItem] = {}
        self._narrative: dict[str, MemoryItem] = {}
        self._working: deque[MemoryItem] = deque(maxlen=working_capacity)

    def set_identity(self, item: MemoryItem, *, validator_passed: bool) -> None:
        if item.category != "identity":
            raise ValueError("identity memory accepts identity items only")
        if not validator_passed:
            raise PermissionError("identity memory update blocked by quality gate")
        self._identity[item.key] = item

    def set_narrative(self, item: MemoryItem) -> None:
        if item.category != "narrative":
            raise ValueError("narrative memory accepts narrative items only")
        self._narrative[item.key] = item

    def push_working(self, item: MemoryItem) -> None:
        if item.category != "working":
            raise ValueError("working memory accepts working items only")
        self._working.append(item)

    def get_identity(self, key: str) -> MemoryItem | None:
        return self._identity.get(key)

    def working_items(self) -> tuple[MemoryItem, ...]:
        return tuple(self._working)
