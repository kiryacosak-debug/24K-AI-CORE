from datetime import datetime, timedelta, timezone
import hashlib

import pytest

torch = pytest.importorskip("torch")

from core24k.data.text_corpus import TextExample
from core24k.evaluation.benchmark import CognitiveBenchmark, CognitiveBenchmarkCase
from core24k.learning.correction import CorrectionReplayBuffer
from core24k.learning.feedback import Prediction, PredictionOutcome
from core24k.models.cognitive_core import NativeCognitiveCore
from core24k.tokenization import NativeBPETokenizer
from core24k.training.correction_experiment import run_correction_replay_experiment


def _replay():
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
    return replay


def _model():
    return NativeCognitiveCore(
        vocab_size=280, width=32, depth=1, heads=4,
        max_sequence_length=128, num_actions=4, pad_token_id=256,
    )


def _benchmark(case_id="heldout-1", task="arithmetic", prompt="Compute 1 + 1:", target=" 2"):
    return CognitiveBenchmark([
        CognitiveBenchmarkCase(
            case_id=case_id, task=task, split="test",
            input_text=prompt, target_text=target,
            source="24K held-out synthetic test",
            license_id="24K-OWNED", rights_verified=True,
        )
    ])


def _text_example(text, *, rights=True):
    digest = hashlib.sha256(" ".join(text.split()).encode("utf-8")).hexdigest()
    return TextExample(
        example_id=digest[:20], text=text, content_sha256=digest,
        source="24K owned retention set", license_id="24K-OWNED",
        rights_verified=rights,
    )


def test_correction_replay_trains_copy_and_measures_heldout_benchmark():
    tokenizer = NativeBPETokenizer()
    torch.manual_seed(7)
    baseline = _model()
    before = [parameter.detach().clone() for parameter in baseline.parameters()]
    result = run_correction_replay_experiment(
        baseline, _replay(), tokenizer, _benchmark(),
        device=torch.device("cpu"), epochs=1, batch_size=1,
        learning_rate=1e-3, max_new_tokens=2,
    )
    assert len(result.training_history) == 1
    assert result.training_history[0]["loss"] > 0
    assert result.benchmark_comparison["cases_compared"] == 1
    assert all(torch.equal(old, new) for old, new in zip(before, baseline.parameters()))
    assert any(not torch.equal(old, new) for old, new in zip(before, result.updated_model.parameters()))


def test_correction_experiment_rejects_empty_replay():
    with pytest.raises(ValueError, match="verified correction"):
        run_correction_replay_experiment(
            _model(), CorrectionReplayBuffer(), NativeBPETokenizer(),
            _benchmark(), device=torch.device("cpu"),
        )


def test_correction_experiment_rejects_non_finite_learning_rate():
    with pytest.raises(ValueError, match="finite positive"):
        run_correction_replay_experiment(
            _model(), _replay(), NativeBPETokenizer(), _benchmark(),
            device=torch.device("cpu"), learning_rate=float("nan"),
        )


def test_retention_replay_mixes_old_verified_examples_and_reports_ratio():
    result = run_correction_replay_experiment(
        _model(), _replay(), NativeBPETokenizer(), _benchmark(),
        device=torch.device("cpu"), epochs=1, batch_size=1,
        retention_examples=[_text_example("Previously learned fact: Earth orbits the Sun.")],
        retention_replay_ratio=0.5,
    )
    metrics = result.training_history[0]
    assert metrics["correction_examples"] == 1
    assert metrics["retention_replay_examples"] == 1
    assert metrics["retention_replay_ratio"] == 0.5


def test_retention_replay_requires_rights_and_provenance():
    with pytest.raises(PermissionError, match="verified content rights"):
        run_correction_replay_experiment(
            _model(), _replay(), NativeBPETokenizer(), _benchmark(),
            device=torch.device("cpu"),
            retention_examples=[_text_example("old fact", rights=False)],
            retention_replay_ratio=0.5,
        )


def test_retention_replay_rejects_overlap_with_correction_examples():
    correction_text = _replay().to_text_examples()[0].text
    with pytest.raises(ValueError, match="datasets overlap"):
        run_correction_replay_experiment(
            _model(), _replay(), NativeBPETokenizer(), _benchmark(),
            device=torch.device("cpu"),
            retention_examples=[_text_example(correction_text)],
            retention_replay_ratio=0.5,
        )


def test_retention_ratio_requires_examples_and_is_bounded():
    with pytest.raises(ValueError, match="required"):
        run_correction_replay_experiment(
            _model(), _replay(), NativeBPETokenizer(), _benchmark(),
            device=torch.device("cpu"), retention_replay_ratio=0.5,
        )
    with pytest.raises(ValueError, match=r"\[0, 1\)"):
        run_correction_replay_experiment(
            _model(), _replay(), NativeBPETokenizer(), _benchmark(),
            device=torch.device("cpu"), retention_replay_ratio=1.0,
        )
