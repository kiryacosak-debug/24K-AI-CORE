"""Composition layer joining episodes, concepts, relations, and evidence."""
from __future__ import annotations

from dataclasses import dataclass

from core24k.cognition.beliefs import BeliefAssessment, BeliefLedger, Evidence
from .episodic import Episode, EpisodicMemory
from .semantic import Concept, SemanticMemory, SemanticRelation


@dataclass(frozen=True)
class CognitiveContext:
    """A read-only, provenance-preserving view around one semantic concept."""

    concept: Concept
    relations: tuple[SemanticRelation, ...]
    episodes: tuple[Episode, ...]
    evidence: tuple[Evidence, ...]


class CognitiveMemory:
    """Coordinate the three memory stores without silently inferring knowledge.

    Episodes record what happened, semantic relations record explicit claims,
    and the belief ledger records evidence and its polarity. A relation that
    cites evidence must reference evidence already present in this ledger.
    This facade does not infer relations from episodes or promote evidence to
    truth; reasoning code must request explicit belief assessments.
    """

    def __init__(
        self,
        *,
        episodic: EpisodicMemory | None = None,
        semantic: SemanticMemory | None = None,
        beliefs: BeliefLedger | None = None,
    ) -> None:
        self.episodic = episodic if episodic is not None else EpisodicMemory()
        self.semantic = semantic if semantic is not None else SemanticMemory()
        self.beliefs = beliefs if beliefs is not None else BeliefLedger()

    def record_episode(self, episode: Episode) -> None:
        self.episodic.add(episode)

    def add_concept(self, concept: Concept) -> None:
        self.semantic.add_concept(concept)

    def add_evidence(self, evidence: Evidence) -> None:
        self.beliefs.add(evidence)

    def add_relation(self, relation: SemanticRelation) -> None:
        if relation.evidence_id is not None:
            known_ids = {item.evidence_id for item in self.beliefs.all_evidence()}
            if relation.evidence_id not in known_ids:
                raise ValueError(
                    f"relation references evidence absent from belief ledger: {relation.evidence_id}"
                )
        self.semantic.add_relation(relation)

    def context_for(self, concept_id: str) -> CognitiveContext:
        concept = self.semantic.concept(concept_id)
        if concept is None:
            raise KeyError(f"unknown concept_id: {concept_id}")
        relations = self.semantic.relations(subject_id=concept_id)
        evidence_ids = {item.evidence_id for item in relations if item.evidence_id is not None}
        evidence = tuple(
            item for item in self.beliefs.all_evidence() if item.evidence_id in evidence_ids
        )
        episodes = self.episodic.query(subject=concept_id)
        if not episodes:
            episodes = self.episodic.query(subject=concept.label)
        return CognitiveContext(concept, relations, episodes, evidence)

    def assess_relation_evidence(self, relation: SemanticRelation) -> BeliefAssessment | None:
        """Return the ledger assessment for evidence linked to a relation."""
        if relation.evidence_id is None:
            return None
        evidence = next(
            (item for item in self.beliefs.all_evidence()
             if item.evidence_id == relation.evidence_id),
            None,
        )
        if evidence is None:
            raise ValueError("relation evidence is not present in belief ledger")
        return self.beliefs.assess(evidence.proposition)
