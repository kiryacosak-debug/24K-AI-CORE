"""PostgreSQL tenant-scoped append-only prediction/outcome ledger."""
from __future__ import annotations
from datetime import datetime
from typing import Any,Callable,ContextManager
from core24k.auth.session import PrincipalContext,require_same_tenant
from core24k.learning.feedback import LearningLedger,Prediction,PredictionOutcome
class PostgresLearningLedgerStore:
    """Append-only ledger with atomic prediction/outcome writes and tenant RLS."""
    def __init__(self,connection_factory:Callable[[],ContextManager[Any]])->None:
        if not callable(connection_factory):raise TypeError("connection_factory must be callable")
        self._connection_factory=connection_factory
    @staticmethod
    def _tenant(context:PrincipalContext)->str:
        if not isinstance(context,PrincipalContext):raise TypeError("authenticated PrincipalContext is required")
        require_same_tenant(context.tenant.tenant_id,context);return context.tenant.tenant_id
    @staticmethod
    def _install_tenant(cursor:Any,context:PrincipalContext)->None:
        cursor.execute("SELECT set_config('app.tenant_id', %s, true)",(context.tenant.tenant_id,))
    @staticmethod
    def _prediction(row:Any)->Prediction:
        dt=row[3] if isinstance(row[3],datetime) else datetime.fromisoformat(str(row[3]))
        return Prediction(str(row[0]),str(row[1]),str(row[2]),dt,row[4])
    @staticmethod
    def _outcome(row:Any)->PredictionOutcome:
        dt=row[3] if isinstance(row[3],datetime) else datetime.fromisoformat(str(row[3]))
        return PredictionOutcome(str(row[0]),str(row[1]),str(row[2]),dt,str(row[4]),bool(row[5]),row[6],row[7])
    @staticmethod
    def _insert_outcome(cursor:Any,tenant:str,outcome:PredictionOutcome)->None:
        cursor.execute("""INSERT INTO core_feedback_outcomes
        (tenant_id,outcome_id,prediction_id,observed_outcome,observed_at,source,verified,provenance,observed_value)
        VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s)""",(tenant,outcome.outcome_id,outcome.prediction_id,
        outcome.observed_outcome,outcome.observed_at,outcome.source,outcome.verified,outcome.provenance,outcome.observed_value))
    def append_feedback(self,prediction:Prediction,outcome:PredictionOutcome,*,context:PrincipalContext)->None:
        if not isinstance(prediction,Prediction) or not isinstance(outcome,PredictionOutcome):raise TypeError("invalid feedback record types")
        check=LearningLedger();check.record_prediction(prediction);check.record_outcome(outcome);tenant=self._tenant(context)
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._install_tenant(cursor,context)
                    try:
                        cursor.execute("""INSERT INTO core_feedback_predictions
                        (tenant_id,prediction_id,strategy_id,expected_outcome,created_at,context_ref)
                        VALUES(%s,%s,%s,%s,%s,%s)""",(tenant,prediction.prediction_id,prediction.strategy_id,
                        prediction.expected_outcome,prediction.created_at,prediction.context_ref))
                        self._insert_outcome(cursor,tenant,outcome)
                    except Exception as exc:
                        if getattr(exc,"sqlstate",None) in {"23505","23503"}:raise ValueError("duplicate or invalid prediction/outcome in tenant feedback ledger") from exc
                        raise
    def append_prediction(self,prediction:Prediction,*,context:PrincipalContext)->None:
        if not isinstance(prediction,Prediction):raise TypeError("prediction must be a Prediction")
        tenant=self._tenant(context)
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._install_tenant(cursor,context)
                    try:
                        cursor.execute("""INSERT INTO core_feedback_predictions
                        (tenant_id,prediction_id,strategy_id,expected_outcome,created_at,context_ref)
                        VALUES(%s,%s,%s,%s,%s,%s)""",(tenant,prediction.prediction_id,prediction.strategy_id,
                        prediction.expected_outcome,prediction.created_at,prediction.context_ref))
                    except Exception as exc:
                        if getattr(exc,"sqlstate",None)=="23505":raise ValueError("duplicate prediction ID in tenant feedback ledger") from exc
                        raise
    def append_plan_observation(self,outcome:PredictionOutcome,*,payload:dict[str,Any],context:PrincipalContext)->None:
        """Atomically persist a plan outcome and its replay-safe observation journal entry."""
        import hashlib
        if not isinstance(outcome,PredictionOutcome):raise TypeError("outcome must be a PredictionOutcome")
        if not isinstance(payload,dict):raise TypeError("payload must be a dictionary")
        tenant=self._tenant(context)
        encoded=__import__("json").dumps(payload,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False)
        digest=hashlib.sha256(encoded.encode("utf-8")).hexdigest()
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._install_tenant(cursor,context)
                    cursor.execute("""SELECT payload_sha256 FROM core_cognitive_observation_journal
                    WHERE tenant_id=%s AND observation_id=%s""",(tenant,outcome.outcome_id))
                    existing=cursor.fetchone()
                    if existing is not None:
                        if str(existing[0])!=digest:raise ValueError("observation_id replay payload conflict")
                        return
                    cursor.execute("""SELECT prediction_id,strategy_id,expected_outcome,created_at,context_ref
                    FROM core_feedback_predictions WHERE tenant_id=%s AND prediction_id=%s""",(tenant,outcome.prediction_id))
                    row=cursor.fetchone()
                    if row is None:raise KeyError(f"unknown prediction_id: {outcome.prediction_id}")
                    check=LearningLedger();check.record_prediction(self._prediction(row));check.record_outcome(outcome)
                    self._insert_outcome(cursor,tenant,outcome)
                    cursor.execute("""INSERT INTO core_cognitive_observation_journal
                    (tenant_id,observation_id,prediction_id,payload_sha256,payload_json)
                    VALUES(%s,%s,%s,%s,%s::jsonb)""",(tenant,outcome.outcome_id,outcome.prediction_id,digest,encoded))

    def append_outcome(self,outcome:PredictionOutcome,*,context:PrincipalContext)->None:
        if not isinstance(outcome,PredictionOutcome):raise TypeError("outcome must be a PredictionOutcome")
        tenant=self._tenant(context)
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._install_tenant(cursor,context)
                    cursor.execute("""SELECT prediction_id,strategy_id,expected_outcome,created_at,context_ref
                    FROM core_feedback_predictions WHERE tenant_id=%s AND prediction_id=%s""",(tenant,outcome.prediction_id))
                    row=cursor.fetchone()
                    if row is None:raise KeyError(f"unknown prediction_id: {outcome.prediction_id}")
                    check=LearningLedger();check.record_prediction(self._prediction(row));check.record_outcome(outcome)
                    try:self._insert_outcome(cursor,tenant,outcome)
                    except Exception as exc:
                        if getattr(exc,"sqlstate",None) in {"23505","23503"}:raise ValueError("duplicate outcome or prediction outcome in tenant feedback ledger") from exc
                        raise
    def load(self,*,context:PrincipalContext)->LearningLedger:
        tenant=self._tenant(context);ledger=LearningLedger()
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._install_tenant(cursor,context)
                    cursor.execute("""SELECT prediction_id,strategy_id,expected_outcome,created_at,context_ref
                    FROM core_feedback_predictions WHERE tenant_id=%s ORDER BY created_at,prediction_id""",(tenant,))
                    predictions=cursor.fetchall()
                    cursor.execute("""SELECT outcome_id,prediction_id,observed_outcome,observed_at,source,verified,provenance,observed_value
                    FROM core_feedback_outcomes WHERE tenant_id=%s ORDER BY observed_at,outcome_id""",(tenant,))
                    outcomes=cursor.fetchall()
        for row in predictions:ledger.record_prediction(self._prediction(row))
        for row in outcomes:ledger.record_outcome(self._outcome(row))
        return ledger
    def count(self,*,context:PrincipalContext)->tuple[int,int]:
        tenant=self._tenant(context)
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._install_tenant(cursor,context)
                    cursor.execute("SELECT COUNT(*) FROM core_feedback_predictions WHERE tenant_id=%s",(tenant,));p=int(cursor.fetchone()[0])
                    cursor.execute("SELECT COUNT(*) FROM core_feedback_outcomes WHERE tenant_id=%s",(tenant,));o=int(cursor.fetchone()[0])
        return p,o
