"""Evidence-linked semantic graph for explicit concepts and relationships."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


def _required(value: str, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value.strip()


@dataclass(frozen=True, order=True)
class Concept:
    """A stable concept node; labels are descriptive, IDs are canonical."""

    concept_id: str
    label: str
    kind: str = "entity"

    def __post_init__(self) -> None:
        object.__setattr__(self, "concept_id", _required(self.concept_id, "concept_id"))
        object.__setattr__(self, "label", _required(self.label, "label"))
        object.__setattr__(self, "kind", _required(self.kind, "kind"))


@dataclass(frozen=True)
class SemanticRelation:
    """A sourced directed relation; contradictory assertions remain separate."""

    assertion_id: str
    subject_id: str
    predicate: str
    object_id: str
    source: str
    evidence_id: str | None = None
    polarity: bool = True
    context_ref: str | None = None

    def __post_init__(self) -> None:
        for name in ("assertion_id", "subject_id", "predicate", "object_id", "source"):
            object.__setattr__(self, name, _required(getattr(self, name), name))
        if self.evidence_id is not None:
            object.__setattr__(self, "evidence_id", _required(self.evidence_id, "evidence_id"))
        if self.context_ref is not None:
            object.__setattr__(self, "context_ref", _required(self.context_ref, "context_ref"))
        if not isinstance(self.polarity, bool):
            raise ValueError("polarity must be boolean")


class SemanticMemory:
    """Append-only graph of explicit, provenance-linked semantic assertions.

    This graph does not infer transitive facts, resolve contradictions, or
    promote assertions to truth. Consumers must consult provenance and belief
    assessments before using relations as hard reasoning constraints.
    """

    def __init__(self) -> None:
        self._concepts: dict[str, Concept] = {}
        self._relations: list[SemanticRelation] = []
        self._assertion_ids: set[str] = set()

    def add_concept(self, concept: Concept) -> None:
        if not isinstance(concept, Concept):
            raise TypeError("concept must be a Concept")
        existing = self._concepts.get(concept.concept_id)
        if existing is not None and existing != concept:
            raise ValueError(f"concept_id already maps to a different concept: {concept.concept_id}")
        self._concepts[concept.concept_id] = concept

    def add_relation(self, relation: SemanticRelation) -> None:
        if not isinstance(relation, SemanticRelation):
            raise TypeError("relation must be a SemanticRelation")
        if relation.assertion_id in self._assertion_ids:
            raise ValueError(f"duplicate assertion_id: {relation.assertion_id}")
        missing = [key for key in (relation.subject_id, relation.object_id)
                   if key not in self._concepts]
        if missing:
            raise ValueError(f"relation references unknown concepts: {', '.join(missing)}")
        self._relations.append(relation)
        self._assertion_ids.add(relation.assertion_id)

    def extend_relations(self, relations: Iterable[SemanticRelation]) -> None:
        batch = tuple(relations)
        ids = [item.assertion_id for item in batch]
        if len(ids) != len(set(ids)) or any(item in self._assertion_ids for item in ids):
            raise ValueError("relation batch contains duplicate or previously seen IDs")
        missing = sorted({key for item in batch for key in (item.subject_id, item.object_id)
                          if key not in self._concepts})
        if missing:
            raise ValueError(f"relation batch references unknown concepts: {', '.join(missing)}")
        for item in batch:
            self.add_relation(item)

    def concept(self, concept_id: str) -> Concept | None:
        return self._concepts.get(concept_id)

    def concepts(self) -> tuple[Concept, ...]:
        return tuple(self._concepts[key] for key in sorted(self._concepts))

    def relations(
        self,
        *,
        subject_id: str | None = None,
        predicate: str | None = None,
        object_id: str | None = None,
        evidence_id: str | None = None,
        polarity: bool | None = None,
        context_ref: str | None = None,
    ) -> tuple[SemanticRelation, ...]:
        """Filter directed assertions without collapsing conflicts or duplicates."""
        filters = (("subject_id", subject_id), ("predicate", predicate),
                   ("object_id", object_id), ("evidence_id", evidence_id),
                   ("context_ref", context_ref))
        for name, value in filters:
            if value is not None:
                _required(value, name)
        if polarity is not None and not isinstance(polarity, bool):
            raise ValueError("polarity must be boolean when supplied")
        return tuple(
            item for item in self._relations
            if (subject_id is None or item.subject_id == subject_id)
            and (predicate is None or item.predicate == predicate)
            and (object_id is None or item.object_id == object_id)
            and (evidence_id is None or item.evidence_id == evidence_id)
            and (polarity is None or item.polarity is polarity)
            and (context_ref is None or item.context_ref == context_ref)
        )

    def neighbors(self, concept_id: str) -> tuple[tuple[SemanticRelation, Concept], ...]:
        """Return outgoing edges and their target concepts in insertion order."""
        if concept_id not in self._concepts:
            raise KeyError(f"unknown concept_id: {concept_id}")
        return tuple(
            (relation, self._concepts[relation.object_id])
            for relation in self._relations if relation.subject_id == concept_id
        )

    def __len__(self) -> int:
        return len(self._relations)
