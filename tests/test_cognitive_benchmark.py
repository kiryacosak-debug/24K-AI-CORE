import pytest

torch = pytest.importorskip("torch")

from core24k.evaluation.benchmark import (
    CognitiveBenchmark,
    CognitiveBenchmarkCase,
    evaluate_native_benchmark,
    compare_native_benchmark,
)
from core24k.models.cognitive_core import NativeCognitiveCore
from core24k.tokenization import NativeBPETokenizer


def case(case_id, *, split="test", prompt="Recall: A", target=" A", task="recall"):
    return CognitiveBenchmarkCase(
        case_id=case_id, task=task, split=split,
        input_text=prompt, target_text=target,
        source="24K original synthetic benchmark",
        license_id="24K-OWNED-ORIGINAL",
        rights_verified=True,
    )


def test_benchmark_rejects_duplicate_and_cross_split_leakage():
    with pytest.raises(ValueError, match="duplicate"):
        CognitiveBenchmark([case("a"), case("a")])
    with pytest.raises(ValueError, match="leakage"):
        CognitiveBenchmark([case("a", split="validation"), case("b", split="test")])


def test_benchmark_requires_rights_and_nonempty_heldout_split():
    invalid = case("a")
    invalid = CognitiveBenchmarkCase(**{
        **invalid.__dict__, "rights_verified": False
    })
    with pytest.raises(PermissionError):
        CognitiveBenchmark([invalid])
    benchmark = CognitiveBenchmark([case("train", split="train")])
    with pytest.raises(ValueError, match="no test cases"):
        benchmark.select("test")


def test_greedy_benchmark_returns_per_task_and_overall_metrics():
    tokenizer = NativeBPETokenizer()
    torch.manual_seed(24)
    model = NativeCognitiveCore(
        vocab_size=280, width=32, depth=1, heads=4,
        max_sequence_length=128, num_actions=4, pad_token_id=256,
    )
    benchmark = CognitiveBenchmark([
        case("r1", task="recall"),
        case("s1", prompt="Next:", target=" 2", task="sequence_prediction"),
    ])
    result = evaluate_native_benchmark(
        model, tokenizer, benchmark, split="test", max_new_tokens=3
    )
    assert result["split"] == "test"
    assert result["overall"]["cases"] == 2
    assert set(result["by_task"]) == {"recall", "sequence_prediction"}
    assert len(result["cases"]) == 2
    assert 0.0 <= result["overall"]["exact_match_rate"] <= 1.0


def test_benchmark_evaluation_restores_training_mode():
    tokenizer = NativeBPETokenizer()
    model = NativeCognitiveCore(
        vocab_size=280, width=32, depth=1, heads=4,
        max_sequence_length=128, num_actions=4, pad_token_id=256,
    )
    model.train()
    evaluate_native_benchmark(
        model, tokenizer, CognitiveBenchmark([case("r1")]), max_new_tokens=2
    )
    assert model.training



def test_benchmark_rejects_completion_that_exceeds_model_context():
    tokenizer = NativeBPETokenizer()
    model = NativeCognitiveCore(
        vocab_size=280, width=32, depth=1, heads=4,
        max_sequence_length=8, num_actions=4, pad_token_id=256,
    )
    benchmark = CognitiveBenchmark([case("r1", prompt="x")])
    with pytest.raises(ValueError, match="exceeds model max_sequence_length"):
        evaluate_native_benchmark(
            model, tokenizer, benchmark, max_new_tokens=8
        )


def test_before_after_comparison_uses_same_heldout_cases_and_reports_deltas():
    tokenizer = NativeBPETokenizer()
    baseline = NativeCognitiveCore(
        vocab_size=280, width=32, depth=1, heads=4,
        max_sequence_length=128, num_actions=4, pad_token_id=256,
    )
    updated = NativeCognitiveCore(
        vocab_size=280, width=32, depth=1, heads=4,
        max_sequence_length=128, num_actions=4, pad_token_id=256,
    )
    updated.load_state_dict(baseline.state_dict())
    benchmark = CognitiveBenchmark([case("r1"), case("r2", prompt="Recall: B")])
    result = compare_native_benchmark(
        baseline, updated, tokenizer, benchmark, max_new_tokens=3
    )
    assert result["split"] == "test"
    assert result["cases_compared"] == 2
    assert result["delta"]["exact_match_rate"] == 0.0
    assert result["delta"]["mean_token_accuracy"] == 0.0
    assert result["improved"] is False
