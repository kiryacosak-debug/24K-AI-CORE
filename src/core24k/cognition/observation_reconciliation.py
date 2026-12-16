"""Durable reconciliation worker for PostgreSQL cognitive observations."""
from __future__ import annotations

import hashlib
import json
from typing import Any

from core24k.auth.session import PrincipalContext
from core24k.learning.feedback import LearningLedger


class InvalidCognitiveObservation(ValueError):
    """A journal entry conflicts with its canonical prediction or outcome."""


class CognitiveObservationReconciler:
    """Validate claimed observations and persist an auditable assessment.

    This worker never executes a plan or changes model weights. It verifies
    the immutable prediction, outcome, and journal payload, then records the
    resulting feedback assessment under the claim's fencing token.
    """

    def __init__(self, feedback_store: Any) -> None:
        required = ("load", "claim_observations", "complete_observation", "retry_observation")
        if any(not callable(getattr(feedback_store, name, None)) for name in required):
            raise TypeError("feedback_store does not implement the observation reconciliation contract")
        self.feedback_store = feedback_store

    @staticmethod
    def _canonical_digest(payload: dict[str, Any]) -> str:
        encoded = json.dumps(
            payload, sort_keys=True, separators=(",", ":"),
            ensure_ascii=False, allow_nan=False,
        )
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    @classmethod
    def _reconcile(
        cls, item: dict[str, Any], ledger: LearningLedger,
        forecast_calibrator: Any | None = None,
    ) -> dict[str, Any]:
        prediction_id = item["prediction_id"]
        observation_id = item["observation_id"]
        payload = item["payload"]
        if not isinstance(payload, dict):
            raise InvalidCognitiveObservation("journal payload is not an object")
        if cls._canonical_digest(payload) != item["payload_sha256"]:
            raise InvalidCognitiveObservation("journal payload digest mismatch")

        try:
            assessment = ledger.assess(prediction_id)
        except KeyError:
            raise InvalidCognitiveObservation("journal references an unknown prediction") from None
        outcome = assessment.outcome
        if outcome is None or outcome.outcome_id != observation_id:
            raise InvalidCognitiveObservation("journal does not reference the canonical prediction outcome")

        try:
            expected = json.loads(assessment.prediction.expected_outcome)
            observed = json.loads(outcome.observed_outcome)
        except (TypeError, ValueError, json.JSONDecodeError):
            raise InvalidCognitiveObservation("prediction or outcome JSON is malformed") from None
        if not isinstance(expected, dict) or not isinstance(observed, dict):
            raise InvalidCognitiveObservation("prediction and outcome payloads must be JSON objects")

        required = {
            "prediction_id", "outcome_id", "observed_actions",
            "goal_achieved", "final_state_facts", "verified", "provenance",
            "observed_value", "error_reason",
        }
        if not required.issubset(payload):
            raise InvalidCognitiveObservation("journal payload is missing required fields")
        if payload["prediction_id"] != prediction_id or payload["outcome_id"] != observation_id:
            raise InvalidCognitiveObservation("journal identity fields do not match the claimed row")
        if payload["observed_actions"] != observed.get("actions"):
            raise InvalidCognitiveObservation("journal action trace differs from canonical outcome")
        if payload["goal_achieved"] is not observed.get("achieved"):
            raise InvalidCognitiveObservation("journal goal result differs from canonical outcome")
        if payload["final_state_facts"] != observed.get("final_state"):
            raise InvalidCognitiveObservation("journal final state differs from canonical outcome")
        if (payload["verified"] is not outcome.verified
                or payload["provenance"] != outcome.provenance
                or payload["observed_value"] != outcome.observed_value):
            raise InvalidCognitiveObservation("journal verification metadata differs from canonical outcome")
        if not isinstance(payload["error_reason"], str) or not payload["error_reason"].strip():
            raise InvalidCognitiveObservation("journal error reason is invalid")

        if "goal_items" in expected:
            if observed.get("goal_items") != expected["goal_items"]:
                raise InvalidCognitiveObservation("observed goal propositions differ from the recorded plan")
        elif observed.get("goal") != expected.get("goal"):
            raise InvalidCognitiveObservation("observed goal differs from the recorded plan")

        action_match = observed.get("actions") == expected.get("actions")
        calibration_status = "not_configured"
        if not outcome.verified:
            calibration_status = "blocked_unverified"
        elif outcome.observed_value is None or not outcome.provenance:
            calibration_status = "skipped_incomplete_feedback"
        elif forecast_calibrator is not None:
            allowed_reasons = getattr(forecast_calibrator, "ERROR_REASONS", frozenset())
            if payload["error_reason"] not in allowed_reasons:
                raise InvalidCognitiveObservation("journal error reason is unsupported by forecast calibration")
            applied = forecast_calibrator.apply_verified_observation(
                prediction_id,
                observed_actions=observed.get("actions", []),
                observed_value=outcome.observed_value,
                provenance=outcome.provenance,
                error_reason=payload["error_reason"],
            )
            calibration_status = "applied" if applied else "no_matching_pending_forecast"
        return {
            "prediction_id": prediction_id,
            "outcome_id": observation_id,
            "assessment": assessment.status.value,
            "verified": outcome.verified,
            "goal_achieved": bool(observed.get("achieved")),
            "action_sequence_match": action_match,
            "observed_action_count": len(observed.get("actions", [])),
            "final_state_fact_count": len(observed.get("final_state", [])),
            "reconciled": True,
            "calibration_status": calibration_status,
        }

    def run_once(
        self, *, context: PrincipalContext, worker_id: str,
        limit: int = 16, lease_seconds: int = 60,
        max_attempts: int = 8,
        forecast_calibrator: Any | None = None,
    ) -> dict[str, int]:
        """Process one bounded batch; failures remain retryable or enter dead state."""
        ledger = self.feedback_store.load(context=context)
        claimed = self.feedback_store.claim_observations(
            context=context, worker_id=worker_id, limit=limit,
            lease_seconds=lease_seconds,
        )
        totals = {"claimed": len(claimed), "processed": 0, "retried": 0, "dead": 0}
        for item in claimed:
            try:
                result = self._reconcile(item, ledger, forecast_calibrator)
                self.feedback_store.complete_observation(
                    item["observation_id"], lease_token=item["lease_token"],
                    result=result, context=context,
                )
                totals["processed"] += 1
            except InvalidCognitiveObservation:
                status = self.feedback_store.retry_observation(
                    item["observation_id"], lease_token=item["lease_token"],
                    error_code="invalid_observation", context=context,
                    retry_delay_seconds=1, max_attempts=1,
                )
                totals["dead" if status == "dead" else "retried"] += 1
            except Exception:
                delay = min(300, 2 ** min(max(0, item["attempts"] - 1), 8))
                status = self.feedback_store.retry_observation(
                    item["observation_id"], lease_token=item["lease_token"],
                    error_code="reconciliation_failed", context=context,
                    retry_delay_seconds=delay, max_attempts=max_attempts,
                )
                totals["dead" if status == "dead" else "retried"] += 1
        return totals
