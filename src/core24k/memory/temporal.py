"""Bounded temporal history; identity memory remains separately guarded."""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass

@dataclass(frozen=True)
class TemporalRecord:
    segment_id: str
    identity_key: str
    frame_start: int
    frame_end: int
    narrative_state: str
    latent_reference: str | None = None

    def __post_init__(self) -> None:
        if not self.segment_id.strip() or not self.identity_key.strip():
            raise ValueError("segment_id and identity_key cannot be empty")
        if self.frame_start < 0 or self.frame_end < self.frame_start:
            raise ValueError("invalid frame range")

class TemporalMemory:
    """Stores validated segment references/metadata, never raw model tensors."""
    def __init__(self, capacity: int = 64) -> None:
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self._records: deque[TemporalRecord] = deque(maxlen=capacity)
        self._segment_ids: set[str] = set()

    def append(self, record: TemporalRecord, *, validator_passed: bool) -> None:
        if not validator_passed:
            raise PermissionError("temporal memory update blocked by quality gate")
        if record.segment_id in self._segment_ids:
            raise ValueError("segment_id already exists in temporal memory")
        previous = next((item for item in reversed(self._records)
                         if item.identity_key == record.identity_key), None)
        if previous is not None and record.frame_start <= previous.frame_end:
            raise ValueError("temporal segments must advance without overlap")
        if len(self._records) == self._records.maxlen:
            self._segment_ids.remove(self._records[0].segment_id)
        self._records.append(record)
        self._segment_ids.add(record.segment_id)

    def by_identity(self, identity_key: str) -> tuple[TemporalRecord, ...]:
        return tuple(item for item in self._records if item.identity_key == identity_key)

    def recent(self, limit: int = 8) -> tuple[TemporalRecord, ...]:
        if limit < 0:
            raise ValueError("limit cannot be negative")
        return tuple(self._records)[-limit:] if limit else ()

    def __len__(self) -> int:
        return len(self._records)
