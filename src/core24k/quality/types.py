"""Typed multi-objective scores. Hard failures are never averaged away."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CandidateScore:
    candidate_id: str
    identity: float
    anatomy: float
    prompt_alignment: float
    realism: float
    composition: float
    hard_failures: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name, value in self.as_dict().items():
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")

    def as_dict(self) -> dict[str, float]:
        return {
            "identity": self.identity,
            "anatomy": self.anatomy,
            "prompt_alignment": self.prompt_alignment,
            "realism": self.realism,
            "composition": self.composition,
        }

    @property
    def eligible(self) -> bool:
        return not self.hard_failures
