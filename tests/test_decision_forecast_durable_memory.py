from core24k.auth.session import PrincipalContext, TenantScope
from core24k.memory.cognitive import CognitiveMemory
from core24k.memory.semantic_persistence import SQLiteSemanticMemoryStore
from core24k.profiles.access import ProfilePrincipal


def make_context(tenant_id):
    return PrincipalContext(
        principal=ProfilePrincipal(tenant_id),
        tenant=TenantScope(tenant_id),
        issuer="https://issuer.example",
        audience="24k-tests",
        expires_at=2_000_000_000,
    )


def test_decision_forecast_and_verified_calibration_survive_restart(tmp_path):
    store = SQLiteSemanticMemoryStore(tmp_path / "cognitive.sqlite3")
    context = make_context("tenant-a")
    scope = "tenant-a:model-a"

    first = CognitiveMemory()
    first.record_decision_forecast(
        forecast_id="forecast-1",
        context_ref=scope,
        candidate_id="continue",
        probabilities=(("success", 0.75), ("failure", 0.25)),
    )
    store.save(first, context=context, context_ref=scope)

    restarted = CognitiveMemory()
    assert store.restore(restarted, context=context, context_ref=scope) == 1
    pending = restarted.forecast_calibration(context_ref=scope)
    assert pending.pending_count == 1
    assert pending.resolved_count == 0

    restarted.resolve_decision_forecast(
        forecast_id="forecast-1",
        context_ref=scope,
        observed_outcome="success",
    )
    store.save(restarted, context=context, context_ref=scope)

    after_second_restart = CognitiveMemory()
    store.restore(after_second_restart, context=context, context_ref=scope)
    summary = after_second_restart.forecast_calibration(context_ref=scope)
    assert summary.resolved_count == 1
    assert summary.pending_count == 0
    assert summary.mean_brier_score == 0.125
    assert summary.per_outcome_counts == (("success", 1),)


def test_decision_forecasts_are_isolated_by_tenant_and_model_context(tmp_path):
    store = SQLiteSemanticMemoryStore(tmp_path / "isolated.sqlite3")
    context_a = make_context("tenant-a")
    context_b = make_context("tenant-b")
    memory_a = CognitiveMemory()
    memory_a.record_decision_forecast(
        forecast_id="same-id",
        context_ref="tenant-a:model-a",
        candidate_id="option",
        probabilities=(("ok", 1.0),),
    )
    store.save(memory_a, context=context_a, context_ref="tenant-a:model-a")

    memory_b = CognitiveMemory()
    store.restore(memory_b, context=context_b, context_ref="tenant-b:model-a")
    assert memory_b.forecast_calibration(
        context_ref="tenant-b:model-a"
    ).pending_count == 0
