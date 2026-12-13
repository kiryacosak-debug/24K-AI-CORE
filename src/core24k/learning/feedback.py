"""Append-only prediction/outcome feedback; no silent model or policy mutation."""
from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
import math
import json

class FeedbackStatus(str, Enum):
    PENDING="pending"
    MATCH="match"
    MISMATCH="mismatch"
    UNVERIFIED="unverified"

@dataclass(frozen=True)
class Prediction:
    prediction_id: str
    strategy_id: str
    expected_outcome: str
    created_at: datetime
    context_ref: str | None = None
    def __post_init__(self):
        for name in ("prediction_id","strategy_id","expected_outcome"):
            value=getattr(self,name)
            if not isinstance(value,str) or not value.strip(): raise ValueError(f"{name} must be a non-empty string")
        if self.context_ref is not None and (not isinstance(self.context_ref,str) or not self.context_ref.strip()):
            raise ValueError("context_ref must be a non-empty string or None")
        _require_aware(self.created_at,"created_at")

@dataclass(frozen=True)
class PredictionOutcome:
    outcome_id: str
    prediction_id: str
    observed_outcome: str
    observed_at: datetime
    source: str
    verified: bool=False
    provenance: str | None=None
    observed_value: float | None = None
    def __post_init__(self):
        for name in ("outcome_id","prediction_id","observed_outcome","source"):
            value=getattr(self,name)
            if not isinstance(value,str) or not value.strip(): raise ValueError(f"{name} must be a non-empty string")
        _require_aware(self.observed_at,"observed_at")
        if self.verified and not (self.provenance and self.provenance.strip()):
            raise ValueError("verified outcomes require non-empty provenance")
        if self.observed_value is not None:
            if (isinstance(self.observed_value, bool)
                    or not isinstance(self.observed_value, (int, float))
                    or not math.isfinite(float(self.observed_value))
                    or not -1.0 <= float(self.observed_value) <= 1.0):
                raise ValueError("observed_value must be finite and in [-1, 1]")
            object.__setattr__(self, "observed_value", float(self.observed_value))

@dataclass(frozen=True)
class FeedbackAssessment:
    prediction: Prediction
    outcome: PredictionOutcome | None
    status: FeedbackStatus

@dataclass(frozen=True)
class StrategyPerformance:
    strategy_id: str
    verified_count: int
    matches: int
    mismatches: int
    context_ref: str | None=None
    numeric_count: int = 0
    mean_observed_value: float | None = None
    observed_value_stddev: float | None = None
    @property
    def accuracy(self):
        return None if self.verified_count==0 else self.matches/self.verified_count

class LearningLedger:
    """Append-only ledger. An explicit context filters to an exact match; omitted context aggregates all contexts."""
    def __init__(self):
        self._predictions={}
        self._outcomes={}
        self._outcome_by_prediction={}
    def record_prediction(self,prediction):
        if prediction.prediction_id in self._predictions: raise ValueError(f"duplicate prediction_id: {prediction.prediction_id}")
        self._predictions[prediction.prediction_id]=prediction
    def record_outcome(self,outcome):
        if outcome.outcome_id in self._outcomes: raise ValueError(f"duplicate outcome_id: {outcome.outcome_id}")
        prediction=self._predictions.get(outcome.prediction_id)
        if prediction is None: raise KeyError(f"unknown prediction_id: {outcome.prediction_id}")
        if outcome.prediction_id in self._outcome_by_prediction: raise ValueError("a prediction can have only one canonical outcome")
        if outcome.observed_at<prediction.created_at: raise ValueError("outcome cannot precede its prediction")
        self._outcomes[outcome.outcome_id]=outcome
        self._outcome_by_prediction[outcome.prediction_id]=outcome.outcome_id
    def assess(self,prediction_id):
        prediction=self._predictions.get(prediction_id)
        if prediction is None: raise KeyError(f"unknown prediction_id: {prediction_id}")
        outcome_id=self._outcome_by_prediction.get(prediction_id)
        if outcome_id is None: return FeedbackAssessment(prediction,None,FeedbackStatus.PENDING)
        outcome=self._outcomes[outcome_id]
        if not outcome.verified:
            status = FeedbackStatus.UNVERIFIED
        else:
            # Expected outcomes describe the contract; observed outcomes may
            # carry additional audit fields (for example final_state). Compare
            # the declared contract as a subset, not raw serialized strings.
            try:
                expected = json.loads(prediction.expected_outcome)
                observed = json.loads(outcome.observed_outcome)
            except (TypeError, ValueError, json.JSONDecodeError):
                matches = outcome.observed_outcome == prediction.expected_outcome
            else:
                matches = (
                    isinstance(expected, dict)
                    and isinstance(observed, dict)
                    and all(key in observed and observed[key] == value
                            for key, value in expected.items())
                )
            status = FeedbackStatus.MATCH if matches else FeedbackStatus.MISMATCH
        return FeedbackAssessment(prediction,outcome,status)
    def performance(self,strategy_id,*,context_ref=None):
        if not isinstance(strategy_id,str) or not strategy_id.strip(): raise ValueError("strategy_id must be a non-empty string")
        if context_ref is not None and (not isinstance(context_ref,str) or not context_ref.strip()):
            raise ValueError("context_ref must be a non-empty string or None")
        matches=mismatches=0
        numeric_values=[]
        for prediction in self._predictions.values():
            if prediction.strategy_id!=strategy_id: continue
            if context_ref is not None and prediction.context_ref!=context_ref: continue
            status=self.assess(prediction.prediction_id).status
            if status is FeedbackStatus.MATCH: matches+=1
            elif status is FeedbackStatus.MISMATCH: mismatches+=1
            if status in (FeedbackStatus.MATCH, FeedbackStatus.MISMATCH):
                outcome = self._outcomes[self._outcome_by_prediction[prediction.prediction_id]]
                if outcome.observed_value is not None:
                    numeric_values.append(outcome.observed_value)
        mean_value = sum(numeric_values) / len(numeric_values) if numeric_values else None
        stddev = (
            math.sqrt(sum((value - mean_value) ** 2 for value in numeric_values) / len(numeric_values))
            if numeric_values and mean_value is not None else None
        )
        return StrategyPerformance(
            strategy_id, matches + mismatches, matches, mismatches,
            context_ref, len(numeric_values), mean_value, stddev,
        )
    def predictions(self,strategy_id=None):
        items=self._predictions.values()
        if strategy_id is not None: items=(x for x in items if x.strategy_id==strategy_id)
        return tuple(sorted(items,key=lambda x:(x.created_at,x.prediction_id)))
    def outcomes(self):
        return tuple(sorted(self._outcomes.values(),key=lambda x:(x.observed_at,x.outcome_id)))

def _require_aware(value,field):
    if not isinstance(value,datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field} must be timezone-aware")


def persist_verified_feedback_example(
    ledger: LearningLedger, store, context, *, prediction_id: str,
    example_id: str, group_id: str, experience_text: str,
    license_id: str, rights_verified: bool,
):
    """Convert one verified numeric outcome into an append-only train example.

    This is the explicit bridge from the feedback ledger to the native corpus.
    It never treats unverified observations or unconfirmed data rights as labels.
    """
    if not isinstance(ledger, LearningLedger):
        raise TypeError("ledger must be a LearningLedger")
    if not isinstance(rights_verified, bool) or rights_verified is not True:
        raise PermissionError("training feedback requires explicit rights verification")
    if not isinstance(license_id, str) or not license_id.strip():
        raise PermissionError("training feedback requires a non-empty license")
    if not isinstance(experience_text, str) or not experience_text.strip():
        raise ValueError("experience_text must be non-empty")
    assessment = ledger.assess(prediction_id)
    outcome = assessment.outcome
    if outcome is None or not outcome.verified:
        raise PermissionError("only verified feedback can enter the training corpus")
    if outcome.observed_value is None:
        raise ValueError("verified feedback requires an explicit numeric observed_value")
    if not callable(getattr(store, "append", None)):
        raise TypeError("store must expose append(example, context=...)")
    from core24k.data.cognitive_experiences import CognitiveTrainingExample
    example = CognitiveTrainingExample(
        example_id=example_id, group_id=group_id, text=experience_text,
        action_id=assessment.prediction.strategy_id,
        value_target=outcome.observed_value, source=outcome.source,
        license_id=license_id, rights_verified=True,
        observed_action_outcome_value=outcome.observed_value,
    )
    store.append(example, context=context)
    return example


@dataclass(frozen=True)
class FeedbackTrainingSpec:
    """Caller-supplied, rights-cleared text and identity for one feedback label."""
    prediction_id: str
    example_id: str
    group_id: str
    experience_text: str
    license_id: str
    rights_verified: bool


def persist_verified_feedback_examples(
    ledger: LearningLedger, store, context, specs,
):
    """Atomically append a batch of verified numeric outcomes to the tenant corpus.

    All records are validated and deduplicated in memory before the store's
    append_corpus transaction runs. Unverified or unlicensed records abort the
    entire batch; no partial set of feedback labels is written.
    """
    if not isinstance(ledger, LearningLedger):
        raise TypeError("ledger must be a LearningLedger")
    if not callable(getattr(store, "append_corpus", None)):
        raise TypeError("store must expose append_corpus(corpus, context=...)")
    from core24k.data.cognitive_experiences import (
        CognitiveExperienceCorpus, CognitiveTrainingExample,
    )
    if isinstance(specs, (str, bytes)):
        raise TypeError("specs must be a non-empty iterable of FeedbackTrainingSpec")
    try:
        records = tuple(specs)
    except TypeError as exc:
        raise TypeError("specs must be a non-empty iterable") from exc
    if not records:
        raise ValueError("at least one feedback training record is required")
    if any(not isinstance(item, FeedbackTrainingSpec) for item in records):
        raise TypeError("every feedback record must be a FeedbackTrainingSpec")
    prediction_ids = [item.prediction_id for item in records]
    example_ids = [item.example_id for item in records]
    if len(set(prediction_ids)) != len(prediction_ids):
        raise ValueError("a feedback batch cannot repeat prediction IDs")
    if len(set(example_ids)) != len(example_ids):
        raise ValueError("a feedback batch cannot repeat example IDs")

    corpus = CognitiveExperienceCorpus()
    examples = []
    for item in records:
        if item.rights_verified is not True:
            raise PermissionError("training feedback requires explicit rights verification")
        if not isinstance(item.license_id, str) or not item.license_id.strip():
            raise PermissionError("training feedback requires a non-empty license")
        if not isinstance(item.experience_text, str) or not item.experience_text.strip():
            raise ValueError("experience_text must be non-empty")
        assessment = ledger.assess(item.prediction_id)
        outcome = assessment.outcome
        if outcome is None or not outcome.verified:
            raise PermissionError("only verified feedback can enter the training corpus")
        if outcome.observed_value is None:
            raise ValueError("verified feedback requires an explicit numeric observed_value")
        example = CognitiveTrainingExample(
            example_id=item.example_id, group_id=item.group_id,
            text=item.experience_text, action_id=assessment.prediction.strategy_id,
            value_target=outcome.observed_value, source=outcome.source,
            license_id=item.license_id, rights_verified=True,
            observed_action_outcome_value=outcome.observed_value,
        )
        corpus.add(example)
        examples.append(example)
    store.append_corpus(corpus, context=context)
    return tuple(examples)
