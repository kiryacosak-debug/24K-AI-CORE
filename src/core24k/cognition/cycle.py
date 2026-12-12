"""Integrated evidence-to-decision-to-feedback cognitive cycle.

This coordinator composes native symbolic modules. It does not invent evidence,
execute actions, or mutate beliefs/model weights from unverified observations.
"""
from __future__ import annotations

from datetime import datetime
from typing import Iterable, Mapping, Any

from core24k.cognition.beliefs import BeliefLedger, Proposition
from core24k.cognition.decision import (
    DecisionCandidate, DecisionEngine, DecisionResult,
)
from core24k.cognition.plan_feedback import PlanExecutionObserver, PlanObservation
from core24k.cognition.planning import EvidenceGroundedPlanner, GroundedPlan
from core24k.cognition.revision import (
    ReasoningErrorKind, ReasoningRevisionLedger, RevisionProposal,
)
from core24k.cognition.symbolic import ActionOperator, WorldState
from core24k.learning.feedback import LearningLedger, Prediction, PredictionOutcome
from core24k.learning.induction import (
    ConceptInductionEngine, InductionObservation, RelationProposal,
    observations_from_episodes,
)
from core24k.learning.planner_guidance import LearningGuidedPlanner


class CognitiveCycle:
    """One explicit loop from sourced knowledge to audited revision proposal."""

    def __init__(
        self,
        *,
        beliefs: BeliefLedger | None = None,
        memory: Any | None = None,
        learning_ledger: LearningLedger | None = None,
        min_verified_action_examples: int = 3,
        induction_engine: ConceptInductionEngine | None = None,
        decision_engine: DecisionEngine | None = None,
        planner: EvidenceGroundedPlanner | None = None,
        observer: PlanExecutionObserver | None = None,
        revisions: ReasoningRevisionLedger | None = None,
    ) -> None:
        if memory is not None and not isinstance(getattr(memory, "beliefs", None), BeliefLedger):
            raise TypeError("memory must expose a BeliefLedger as .beliefs")
        if beliefs is not None and memory is not None and beliefs is not memory.beliefs:
            raise ValueError("explicit beliefs must be the same ledger owned by memory")
        if observer is not None and learning_ledger is not None and observer.ledger is not learning_ledger:
            raise ValueError("observer and cycle must share the same LearningLedger")
        self.memory = memory
        self.beliefs = memory.beliefs if memory is not None else (
            beliefs if beliefs is not None else BeliefLedger()
        )
        self.learning_ledger = (
            observer.ledger if observer is not None
            else learning_ledger if learning_ledger is not None
            else LearningLedger()
        )
        self.decision_engine = decision_engine if decision_engine is not None else DecisionEngine()
        self.planner = planner if planner is not None else EvidenceGroundedPlanner()
        self.observer = observer if observer is not None else PlanExecutionObserver(self.learning_ledger)
        self.learning_planner = LearningGuidedPlanner(
            self.learning_ledger,
            self.planner.planner,
            min_verified_examples=min_verified_action_examples,
        )
        self.induction_engine = induction_engine if induction_engine is not None else ConceptInductionEngine()
        self.revisions = revisions if revisions is not None else ReasoningRevisionLedger()

    def decide(self, candidates: Iterable[DecisionCandidate]) -> DecisionResult:
        """Rank explicit choices against the cycle's current evidence ledger."""
        return self.decision_engine.decide(candidates, beliefs=self.beliefs)

    def plan(
        self,
        *,
        known_propositions: Iterable[Proposition],
        goals: Iterable[Proposition],
        actions: Iterable[ActionOperator],
        action_priorities: Mapping[str, float] | None = None,
        context_ref: str | None = None,
    ) -> GroundedPlan:
        """Plan from verified beliefs; verified local outcomes only break plan ties."""
        operators = tuple(actions)
        priorities, _ = self.learning_planner.action_priorities(
            operators, context_ref=context_ref
        )
        priorities.update(action_priorities or {})
        return self.planner.plan(
            self.beliefs,
            known_propositions=known_propositions,
            goals=goals,
            actions=operators,
            action_priorities=priorities,
        )

    def induce_relations(
        self, observations: Iterable[InductionObservation]
    ) -> tuple[RelationProposal, ...]:
        """Generate candidate relations; induction never writes semantic memory."""
        return self.induction_engine.induce(observations)

    def induce_from_episodes(
        self,
        *,
        context_ref: str,
        verified_event_ids: Iterable[str] = (),
    ) -> tuple[RelationProposal, ...]:
        """Induce candidate relations from stored episodes using an explicit verification allowlist."""
        if self.memory is None or not hasattr(self.memory, "episodic"):
            raise RuntimeError("episode induction requires CognitiveMemory")
        observations = observations_from_episodes(
            self.memory.episodic.all(),
            context_ref=context_ref,
            verified_event_ids=verified_event_ids,
        )
        return self.induce_relations(observations)

    def accept_induced_relation(
        self,
        proposal: RelationProposal,
        *,
        assertion_id: str,
        subject_concept_id: str,
        object_concept_id: str,
        evidence_id: str,
    ):
        """Require explicit memory acceptance and a matching supported belief."""
        if self.memory is None or not hasattr(self.memory, "accept_induced_relation"):
            raise RuntimeError("accepting an induced relation requires CognitiveMemory")
        return self.memory.accept_induced_relation(
            proposal,
            assertion_id=assertion_id,
            subject_concept_id=subject_concept_id,
            object_concept_id=object_concept_id,
            evidence_id=evidence_id,
        )

    def record_action_feedback(
        self,
        action_id: str,
        *,
        prediction_id: str,
        outcome_id: str,
        expected_outcome: str,
        observed_outcome: str,
        created_at: datetime,
        observed_at: datetime,
        source: str,
        verified: bool = False,
        provenance: str | None = None,
        context_ref: str | None = None,
    ) -> tuple[Prediction, PredictionOutcome]:
        """Record explicit per-action evaluation; only verified outcomes guide future ties."""
        prediction = Prediction(
            prediction_id, action_id, expected_outcome, created_at, context_ref
        )
        outcome = PredictionOutcome(
            outcome_id, prediction_id, observed_outcome, observed_at,
            source, verified, provenance,
        )
        self.learning_ledger.record_prediction(prediction)
        self.learning_ledger.record_outcome(outcome)
        return prediction, outcome

    def record_plan(
        self,
        plan_id: str,
        strategy_id: str,
        plan: GroundedPlan,
        *,
        created_at: datetime,
        context_ref: str | None = None,
    ):
        return self.observer.record_plan(
            plan_id, strategy_id, plan,
            created_at=created_at, context_ref=context_ref,
        )

    def observe_plan(
        self,
        plan_id: str,
        *,
        outcome_id: str,
        observed_actions: tuple[str, ...],
        final_state: WorldState,
        observed_at: datetime,
        source: str,
        verified: bool = False,
        provenance: str | None = None,
    ) -> PlanObservation:
        """Compare an externally observed execution with the declared goal."""
        return self.observer.observe(
            plan_id,
            outcome_id=outcome_id,
            observed_actions=observed_actions,
            final_state=final_state,
            observed_at=observed_at,
            source=source,
            verified=verified,
            provenance=provenance,
        )

    def propose_revision(
        self,
        plan_id: str,
        *,
        proposal_id: str,
        error_kind: ReasoningErrorKind,
        diagnosis: str,
        revised_conclusion: str,
        created_at: datetime,
        supporting_evidence_ids: tuple[str, ...] = (),
        contradicting_evidence_ids: tuple[str, ...] = (),
    ) -> RevisionProposal:
        """Create a reviewable correction; acceptance remains a separate step."""
        return self.observer.propose_revision(
            plan_id,
            self.revisions,
            proposal_id=proposal_id,
            error_kind=error_kind,
            diagnosis=diagnosis,
            revised_conclusion=revised_conclusion,
            created_at=created_at,
            supporting_evidence_ids=supporting_evidence_ids,
            contradicting_evidence_ids=contradicting_evidence_ids,
        )
