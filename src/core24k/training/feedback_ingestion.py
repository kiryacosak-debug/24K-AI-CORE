"""Gate supervised training ingestion on verified observed feedback."""
from __future__ import annotations

from core24k.data.cognitive_experiences import (
    CognitiveExperienceCorpus, CognitiveTrainingExample,
)
from core24k.learning.feedback import FeedbackStatus, LearningLedger


def ingest_verified_feedback(
    ledger: LearningLedger,
    corpus: CognitiveExperienceCorpus,
    *,
    prediction_id: str,
    example: CognitiveTrainingExample,
) -> CognitiveTrainingExample:
    """Add one explicitly labeled example only after its outcome is verified.

    The caller must provide the training text, action/value labels, and license.
    This bridge does not infer labels from free-form feedback. The example is
    tied to one prediction group to keep related examples in the same split.
    """
    if not isinstance(ledger, LearningLedger):
        raise TypeError("ledger must be a LearningLedger")
    if not isinstance(corpus, CognitiveExperienceCorpus):
        raise TypeError("corpus must be a CognitiveExperienceCorpus")
    if not isinstance(example, CognitiveTrainingExample):
        raise TypeError("example must be a CognitiveTrainingExample")
    if not isinstance(prediction_id, str) or not prediction_id.strip():
        raise ValueError("prediction_id must be a non-empty string")

    assessment = ledger.assess(prediction_id)
    if assessment.status not in (FeedbackStatus.MATCH, FeedbackStatus.MISMATCH):
        raise PermissionError("only completed, verified feedback can enter training")
    outcome = assessment.outcome
    if outcome is None or not outcome.verified or not outcome.provenance:
        raise PermissionError("verified feedback with provenance is required")
    if example.rights_verified is not True:
        raise PermissionError("training example usage rights must be verified")
    if example.source != outcome.source:
        raise ValueError("training example source must match the verified outcome source")
    if example.group_id != f"feedback:{prediction_id}":
        raise ValueError("example group_id must bind it to its source prediction")
    corpus.add(example)
    return example
