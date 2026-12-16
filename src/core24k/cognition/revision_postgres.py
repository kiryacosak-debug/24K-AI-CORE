"""Tenant-scoped PostgreSQL persistence for immutable reasoning revisions."""
from __future__ import annotations
import json
from typing import Any, Callable, ContextManager
from core24k.auth.session import PrincipalContext, require_same_tenant
from core24k.cognition.revision import RevisionDecision, RevisionProposal

class PostgresReasoningRevisionStore:
    """Append-only proposal/decision journal with tenant RLS and atomic final decisions."""
    def __init__(self, connection_factory: Callable[[], ContextManager[Any]]) -> None:
        if not callable(connection_factory): raise TypeError("connection_factory must be callable")
        self._connection_factory = connection_factory
    @staticmethod
    def _tenant(context: PrincipalContext) -> str:
        if not isinstance(context, PrincipalContext): raise TypeError("authenticated PrincipalContext is required")
        require_same_tenant(context.tenant.tenant_id, context); return context.tenant.tenant_id
    @staticmethod
    def _install_tenant(cursor: Any, context: PrincipalContext) -> None:
        cursor.execute("SELECT set_config('app.tenant_id', %s, true)", (context.tenant.tenant_id,))
    def load(self, *, context: PrincipalContext) -> dict[str, list[dict[str, Any]]]:
        tenant = self._tenant(context)
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._install_tenant(cursor, context)
                    cursor.execute("SELECT proposal_json FROM core_reasoning_revision_proposals WHERE tenant_id=%s ORDER BY created_at,proposal_id", (tenant,))
                    proposals = [row[0] if isinstance(row[0], dict) else json.loads(row[0]) for row in cursor.fetchall()]
                    cursor.execute("SELECT decision_json FROM core_reasoning_revision_decisions WHERE tenant_id=%s ORDER BY decided_at,decision_id", (tenant,))
                    decisions = [row[0] if isinstance(row[0], dict) else json.loads(row[0]) for row in cursor.fetchall()]
        return {"proposals": proposals, "decisions": decisions}
    def append_proposal(self, proposal: RevisionProposal, *, context: PrincipalContext) -> None:
        tenant = self._tenant(context)
        payload = {"proposal_id": proposal.proposal_id, "prediction_id": proposal.prediction_id,
            "strategy_id": proposal.strategy_id, "context_ref": proposal.context_ref,
            "error_kind": proposal.error_kind.value, "prior_conclusion": proposal.prior_conclusion,
            "observed_outcome": proposal.observed_outcome, "diagnosis": proposal.diagnosis,
            "revised_conclusion": proposal.revised_conclusion,
            "supporting_evidence_ids": list(proposal.supporting_evidence_ids),
            "contradicting_evidence_ids": list(proposal.contradicting_evidence_ids),
            "created_at": proposal.created_at.isoformat()}
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._install_tenant(cursor, context)
                    cursor.execute("INSERT INTO core_reasoning_revision_proposals(tenant_id,proposal_id,prediction_id,created_at,proposal_json) VALUES(%s,%s,%s,%s,%s::jsonb)",
                        (tenant, proposal.proposal_id, proposal.prediction_id, proposal.created_at, encoded))
    def append_decision(self, decision: RevisionDecision, *, context: PrincipalContext) -> None:
        tenant = self._tenant(context)
        payload = {"decision_id": decision.decision_id, "proposal_id": decision.proposal_id,
            "status": decision.status.value, "rationale": decision.rationale,
            "decided_at": decision.decided_at.isoformat()}
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._install_tenant(cursor, context)
                    cursor.execute("INSERT INTO core_reasoning_revision_decisions(tenant_id,decision_id,proposal_id,status,decided_at,decision_json) VALUES(%s,%s,%s,%s,%s,%s::jsonb)",
                        (tenant, decision.decision_id, decision.proposal_id, decision.status.value, decision.decided_at, encoded))
