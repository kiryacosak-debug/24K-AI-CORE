from core24k.auth.session import PrincipalContext, TenantScope
from core24k.profiles.access import ProfilePrincipal
from core24k.training.causal_memory import make_intervention_record


def test_intervention_record_captures_baseline_configuration_and_protocol():
    ctx = PrincipalContext(
        principal=ProfilePrincipal(user_id="tenant-a", is_admin=False),
        tenant=TenantScope("tenant-a"), issuer="issuer", audience="24k-tests",
        expires_at=2_000_000_000,
    )
    record = make_intervention_record(
        context=ctx, model_id="native-core", cycle_id="repro-cycle",
        benchmark_sha256="a" * 64,
        intervention_parameters={"epochs": 4, "learning_rate": 0.001},
        baseline_parameters={"epochs": 3, "learning_rate": 0.001},
        baseline_sha256="b" * 64, candidate_sha256="c" * 64,
        outcome="improved", action_accuracy_delta=0.1,
    )
    assert record.baseline_parameters == {"epochs": 3, "learning_rate": 0.001}
    assert len(record.protocol_sha256) == 64
    assert record.protocol_sha256 != "0" * 64
