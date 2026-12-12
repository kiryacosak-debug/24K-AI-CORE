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


class CognitiveCycle:
    """One explicit loop from sourced knowledge to audited revision proposal."""

    def __init__(
        self,
        *,
        beliefs: BeliefLedger | None = None,
        memory: Any | None = None,
        decision_engine: DecisionEngine | None = None,
        planner: EvidenceGroundedPlanner | None = None,
        observer: PlanExecutionObserver | None = None,
        revisions: ReasoningRevisionLedger | None = None,
    ) -> None:
        if memory is not None and not isinstance(getattr(memory, "beliefs", None), BeliefLedger):
            raise TypeError("memory must expose a BeliefLedger as .beliefs")
        if beliefs is not None and memory is not None and beliefs is not memory.beliefs:
            raise ValueError("explicit beliefs must be the same ledger owned by memory")
        self.memory = memory
        self.beliefs = memory.beliefs if memory is not None else (
            beliefs if beliefs is not None else BeliefLedger()
        )
        self.decision_engine = decision_engine if decision_engine is not None else DecisionEngine()
        self.planner = planner if planner is not None else EvidenceGroundedPlanner()
        self.observer = observer if observer is not None else PlanExecutionObserver()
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
    ) -> GroundedPlan:
        """Create a bounded plan from supported, uncontested beliefs only."""
        return self.planner.plan(
            self.beliefs,
            known_propositions=known_propositions,
            goals=goals,
            actions=actions,
            action_priorities=action_priorities,
        )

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
