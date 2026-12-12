"""Tenant-scoped durable prediction/outcome feedback."""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Iterator

from core24k.auth.session import PrincipalContext, require_same_tenant
from core24k.learning.feedback import LearningLedger, Prediction, PredictionOutcome


class SQLiteLearningLedgerStore:
    """Append-only feedback store; loaded ledgers preserve planning history across restarts."""

    def __init__(self, database_path: str | Path, *, timeout: float = 10.0) -> None:
        raw = str(database_path)
        if not raw or raw == ":memory:":
            raise ValueError("a durable feedback store requires a filesystem path")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
            raise ValueError("timeout must be positive")
        self.database_path = str(Path(raw).expanduser())
        self.timeout = float(timeout)
        Path(self.database_path).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS feedback_predictions (
                    tenant_id TEXT NOT NULL, prediction_id TEXT NOT NULL,
                    strategy_id TEXT NOT NULL, expected_outcome TEXT NOT NULL,
                    created_at TEXT NOT NULL, context_ref TEXT,
                    PRIMARY KEY (tenant_id, prediction_id)
                );
                CREATE TABLE IF NOT EXISTS feedback_outcomes (
                    tenant_id TEXT NOT NULL, outcome_id TEXT NOT NULL,
                    prediction_id TEXT NOT NULL, observed_outcome TEXT NOT NULL,
                    observed_at TEXT NOT NULL, source TEXT NOT NULL,
                    verified INTEGER NOT NULL CHECK (verified IN (0, 1)),
                    provenance TEXT, observed_value REAL,
                    PRIMARY KEY (tenant_id, outcome_id),
                    UNIQUE (tenant_id, prediction_id),
                    FOREIGN KEY (tenant_id, prediction_id)
                      REFERENCES feedback_predictions (tenant_id, prediction_id)
                );
                CREATE INDEX IF NOT EXISTS idx_feedback_strategy
                  ON feedback_predictions (tenant_id, strategy_id, context_ref);
            """)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.database_path, timeout=self.timeout)
        db.execute("PRAGMA foreign_keys = ON")
        try:
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    @staticmethod
    def _tenant(context: PrincipalContext) -> str:
        if not isinstance(context, PrincipalContext):
            raise TypeError("authenticated PrincipalContext is required")
        require_same_tenant(context.tenant.tenant_id, context)
        return context.tenant.tenant_id

    @staticmethod
    def _prediction(row) -> Prediction:
        return Prediction(str(row[0]), str(row[1]), str(row[2]),
                          datetime.fromisoformat(row[3]), row[4])

    @staticmethod
    def _outcome(row) -> PredictionOutcome:
        return PredictionOutcome(
            str(row[0]), str(row[1]), str(row[2]), datetime.fromisoformat(row[3]),
            str(row[4]), bool(row[5]), row[6], row[7],
        )

    def append_feedback(self, prediction: Prediction, outcome: PredictionOutcome, *,
                        context: PrincipalContext) -> None:
        """Atomically append a prediction and its canonical outcome."""
        if not isinstance(prediction, Prediction) or not isinstance(outcome, PredictionOutcome):
            raise TypeError("prediction and outcome must use their feedback record types")
        validator = LearningLedger()
        validator.record_prediction(prediction)
        validator.record_outcome(outcome)
        tenant = self._tenant(context)
        try:
            with self._connect() as db:
                db.execute("""
                    INSERT INTO feedback_predictions
                    VALUES (?, ?, ?, ?, ?, ?)
                """, (tenant, prediction.prediction_id, prediction.strategy_id,
                      prediction.expected_outcome, prediction.created_at.isoformat(),
                      prediction.context_ref))
                db.execute("""
                    INSERT INTO feedback_outcomes
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (tenant, outcome.outcome_id, outcome.prediction_id,
                      outcome.observed_outcome, outcome.observed_at.isoformat(),
                      outcome.source, int(outcome.verified), outcome.provenance,
                      outcome.observed_value))
        except sqlite3.IntegrityError as exc:
            raise ValueError("duplicate prediction or outcome in tenant feedback ledger") from exc

    def append_prediction(self, prediction: Prediction, *, context: PrincipalContext) -> None:
        if not isinstance(prediction, Prediction):
            raise TypeError("prediction must be a Prediction")
        tenant = self._tenant(context)
        try:
            with self._connect() as db:
                db.execute("INSERT INTO feedback_predictions VALUES (?, ?, ?, ?, ?, ?)",
                           (tenant, prediction.prediction_id, prediction.strategy_id,
                            prediction.expected_outcome, prediction.created_at.isoformat(),
                            prediction.context_ref))
        except sqlite3.IntegrityError as exc:
            raise ValueError("duplicate prediction ID in tenant feedback ledger") from exc

    def append_outcome(self, outcome: PredictionOutcome, *, context: PrincipalContext) -> None:
        if not isinstance(outcome, PredictionOutcome):
            raise TypeError("outcome must be a PredictionOutcome")
        tenant = self._tenant(context)
        try:
            with self._connect() as db:
                row = db.execute("""
                    SELECT prediction_id, strategy_id, expected_outcome, created_at, context_ref
                    FROM feedback_predictions WHERE tenant_id = ? AND prediction_id = ?
                """, (tenant, outcome.prediction_id)).fetchone()
                if row is None:
                    raise KeyError(f"unknown prediction_id: {outcome.prediction_id}")
                check = LearningLedger()
                check.record_prediction(self._prediction(row))
                check.record_outcome(outcome)
                db.execute("INSERT INTO feedback_outcomes VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                           (tenant, outcome.outcome_id, outcome.prediction_id,
                            outcome.observed_outcome, outcome.observed_at.isoformat(),
                            outcome.source, int(outcome.verified), outcome.provenance,
                            outcome.observed_value))
        except sqlite3.IntegrityError as exc:
            raise ValueError("duplicate outcome or prediction outcome in tenant feedback ledger") from exc

    def load(self, *, context: PrincipalContext) -> LearningLedger:
        tenant = self._tenant(context)
        ledger = LearningLedger()
        with self._connect() as db:
            predictions = db.execute("""
                SELECT prediction_id, strategy_id, expected_outcome, created_at, context_ref
                FROM feedback_predictions WHERE tenant_id = ? ORDER BY created_at, prediction_id
            """, (tenant,)).fetchall()
            outcomes = db.execute("""
                SELECT outcome_id, prediction_id, observed_outcome, observed_at,
                       source, verified, provenance, observed_value
                FROM feedback_outcomes WHERE tenant_id = ? ORDER BY observed_at, outcome_id
            """, (tenant,)).fetchall()
        for row in predictions:
            ledger.record_prediction(self._prediction(row))
        for row in outcomes:
            ledger.record_outcome(self._outcome(row))
        return ledger

    def count(self, *, context: PrincipalContext) -> tuple[int, int]:
        tenant = self._tenant(context)
        with self._connect() as db:
            a = db.execute("SELECT COUNT(*) FROM feedback_predictions WHERE tenant_id = ?",
                           (tenant,)).fetchone()[0]
            b = db.execute("SELECT COUNT(*) FROM feedback_outcomes WHERE tenant_id = ?",
                           (tenant,)).fetchone()[0]
        return int(a), int(b)
