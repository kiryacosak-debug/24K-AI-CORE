import pytest

torch = pytest.importorskip("torch")

from datetime import datetime, timedelta, timezone

from core24k.evaluation.benchmark import CognitiveBenchmark, CognitiveBenchmarkCase
from core24k.learning.correction import CorrectionReplayBuffer
from core24k.learning.feedback import Prediction, PredictionOutcome
from core24k.models.cognitive_core import NativeCognitiveCore
from core24k.tokenization import NativeBPETokenizer
from core24k.training.correction_experiment import run_correction_replay_experiment


def test_correction_replay_trains_copy_and_measures_same_heldout_benchmark():
    now = datetime(2026, 12, 12, tzinfo=timezone.utc)
    prediction = Prediction("p-1", "native", "4", now, "arithmetic")
    outcome = PredictionOutcome(
        "o-1", "p-1", "5", now + timedelta(seconds=1),
        "independent-test", True, "verified-benchmark",
    )
    replay = CorrectionReplayBuffer()
    replay.add(
        prediction, outcome, prompt="What is 2 + 3?",
        source="24K original synthetic example",
        license_id="24K-OWNED", rights_verified=True,
    )

    tokenizer = NativeBPETokenizer()
    torch.manual_seed(7)
    baseline = NativeCognitiveCore(
        vocab_size=280, width=32, depth=1, heads=4,
        max_sequence_length=128, num_actions=4, pad_token_id=256,
    )
    before = [parameter.detach().clone() for parameter in baseline.parameters()]
    benchmark = CognitiveBenchmark([
        CognitiveBenchmarkCase(
            case_id="heldout-1", task="arithmetic", split="test",
            input_text="Compute 1 + 1:", target_text=" 2",
            source="24K held-out synthetic test",
            license_id="24K-OWNED", rights_verified=True,
        )
    ])

    result = run_correction_replay_experiment(
        baseline, replay, tokenizer, benchmark,
        device=torch.device("cpu"), epochs=1, batch_size=1,
        learning_rate=1e-3, max_new_tokens=2,
    )

    assert len(result.training_history) == 1
    assert result.training_history[0]["loss"] > 0
    assert result.benchmark_comparison["cases_compared"] == 1
    assert all(torch.equal(old, new) for old, new in zip(before, baseline.parameters()))
    assert any(
        not torch.equal(old, new)
        for old, new in zip(before, result.updated_model.parameters())
    )


def test_correction_experiment_rejects_empty_replay():
    model = NativeCognitiveCore(
        vocab_size=280, width=32, depth=1, heads=4,
        max_sequence_length=128, num_actions=4, pad_token_id=256,
    )
    replay = CorrectionReplayBuffer()
    benchmark = CognitiveBenchmark([
        CognitiveBenchmarkCase(
            case_id="test", task="recall", split="test",
            input_text="Recall:", target_text=" A",
            source="24K test", license_id="24K-OWNED", rights_verified=True,
        )
    ])
    with pytest.raises(ValueError, match="verified correction"):
        run_correction_replay_experiment(
            model, replay, NativeBPETokenizer(),
            benchmark, device=torch.device("cpu"),
        )


def test_correction_export_does_not_train_on_incorrect_answer():
    now = datetime(2026, 12, 12, tzinfo=timezone.utc)
    prediction = Prediction("p-audit", "native", "wrong", now, "recall")
    outcome = PredictionOutcome(
        "o-audit", "p-audit", "right", now + timedelta(seconds=1),
        "independent-test", True, "verified-benchmark",
    )
    replay = CorrectionReplayBuffer()
    replay.add(
        prediction, outcome, prompt="What is the verified fact?",
        source="24K original synthetic example",
        license_id="24K-OWNED", rights_verified=True,
    )
    exported = replay.to_text_examples()[0].text
    assert "right" in exported
    assert "wrong" not in exported


def test_correction_experiment_rejects_non_finite_learning_rate():
    now = datetime(2026, 12, 12, tzinfo=timezone.utc)
    prediction = Prediction("p-nan", "native", "wrong", now, "recall")
    outcome = PredictionOutcome(
        "o-nan", "p-nan", "right", now + timedelta(seconds=1),
        "independent-test", True, "verified-benchmark",
    )
    replay = CorrectionReplayBuffer()
    replay.add(
        prediction, outcome, prompt="Question?", source="24K original",
        license_id="24K-OWNED", rights_verified=True,
    )
    model = NativeCognitiveCore(
        vocab_size=280, width=32, depth=1, heads=4,
        max_sequence_length=128, num_actions=4, pad_token_id=256,
    )
    with pytest.raises(ValueError, match="finite positive"):
        run_correction_replay_experiment(
            model, replay, NativeBPETokenizer(),
            CognitiveBenchmark([
                CognitiveBenchmarkCase(
                    case_id="test-finite", task="recall", split="test",
                    input_text="Recall:", target_text=" A",
                    source="24K test", license_id="24K-OWNED", rights_verified=True,
                )
            ]), device=torch.device("cpu"), learning_rate=float("nan"),
        )


def test_correction_experiment_reports_retention_on_separate_heldout_suite():
    now = datetime(2026, 12, 12, tzinfo=timezone.utc)
    prediction = Prediction("p-retain", "native", "wrong", now, "recall")
    outcome = PredictionOutcome(
        "o-retain", "p-retain", "correct", now + timedelta(seconds=1),
        "independent-test", True, "verified-benchmark",
    )
    replay = CorrectionReplayBuffer()
    replay.add(
        prediction, outcome, prompt="What is the fact?",
        source="24K original synthetic example",
        license_id="24K-OWNED", rights_verified=True,
    )
    tokenizer = NativeBPETokenizer()
    baseline = NativeCognitiveCore(
        vocab_size=280, width=32, depth=1, heads=4,
        max_sequence_length=128, num_actions=4, pad_token_id=256,
    )
    correction_suite = CognitiveBenchmark([
        CognitiveBenchmarkCase(
            case_id="new-skill", task="recall", split="test",
            input_text="New skill:", target_text=" correct",
            source="24K test", license_id="24K-OWNED", rights_verified=True,
        )
    ])
    retention_suite = CognitiveBenchmark([
        CognitiveBenchmarkCase(
            case_id="old-skill", task="arithmetic", split="test",
            input_text="Old skill:", target_text=" 7",
            source="24K retained test", license_id="24K-OWNED", rights_verified=True,
        )
    ])
    result = run_correction_replay_experiment(
        baseline, replay, tokenizer, correction_suite,
        device=torch.device("cpu"), epochs=1, batch_size=1,
        learning_rate=1e-3, max_new_tokens=2,
        retention_benchmark=retention_suite,
    )
    assert result.retention_comparison is not None
    assert result.retention_comparison["cases_compared"] == 1
    assert result.retention_comparison["split"] == "test"
