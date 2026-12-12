from datetime import datetime, timedelta, timezone

import pytest

from core24k.learning.correction import CorrectionReplayBuffer
from core24k.learning.feedback import Prediction, PredictionOutcome

NOW = datetime(2026, 12, 12, tzinfo=timezone.utc)


def records(*, predicted="4", corrected="5", verified=True, provenance="trusted-eval"):
    prediction = Prediction("pred-1", "native-core", predicted, NOW, "math-task")
    outcome = PredictionOutcome(
        "out-1", "pred-1", corrected, NOW + timedelta(seconds=1),
        "independent-evaluator", verified, provenance if verified else None,
    )
    return prediction, outcome


def test_only_verified_mismatches_with_rights_enter_replay():
    buffer = CorrectionReplayBuffer()
    prediction, outcome = records()
    item = buffer.add(
        prediction, outcome, prompt="What is 2 + 3?",
        source="24K original benchmark", license_id="24K-OWNED",
        rights_verified=True,
    )
    assert item.incorrect_output == "4"
    assert item.corrected_output == "5"
    assert len(buffer) == 1


def test_unverified_or_unlicensed_correction_is_rejected():
    prediction, outcome = records(verified=False)
    with pytest.raises(PermissionError):
        CorrectionReplayBuffer().add(
            prediction, outcome, prompt="Q", source="S",
            license_id="L", rights_verified=True,
        )
    prediction, outcome = records()
    with pytest.raises(PermissionError):
        CorrectionReplayBuffer().add(
            prediction, outcome, prompt="Q", source="S",
            license_id="L", rights_verified=False,
        )


def test_matching_prediction_is_not_replayed_as_an_error():
    prediction, outcome = records(predicted="5", corrected="5")
    with pytest.raises(ValueError, match="not an error"):
        CorrectionReplayBuffer().add(
            prediction, outcome, prompt="Q", source="S",
            license_id="L", rights_verified=True,
        )


def test_outcome_must_belong_to_prediction_and_prediction_is_unique():
    prediction, outcome = records()
    other = Prediction("other", "native-core", "4", NOW, "math-task")
    with pytest.raises(ValueError, match="does not belong"):
        CorrectionReplayBuffer().add(
            other, outcome, prompt="Q", source="S",
            license_id="L", rights_verified=True,
        )
    buffer = CorrectionReplayBuffer()
    buffer.add(
        prediction, outcome, prompt="Q", source="S",
        license_id="L", rights_verified=True,
    )
    with pytest.raises(ValueError, match="only one correction"):
        buffer.add(
            prediction, outcome, prompt="Q2", source="S",
            license_id="L", rights_verified=True,
        )


def test_export_produces_native_rights_aware_training_examples():
    prediction, outcome = records()
    buffer = CorrectionReplayBuffer()
    buffer.add(
        prediction, outcome, prompt="What is 2 + 3?",
        source="24K original benchmark", license_id="24K-OWNED",
        rights_verified=True,
    )
    examples = buffer.to_text_examples()
    assert len(examples) == 1
    assert examples[0].rights_verified
    assert examples[0].source == "24K original benchmark"
    assert "Previous answer: 4" in examples[0].text
    assert "Verified correction: 5" in examples[0].text
