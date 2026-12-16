from datetime import datetime, timezone

from core24k.memory.cognitive import CognitiveMemory
from core24k.memory.episodic import Episode


def make_episode(event_id, day, outcome):
    return Episode(
        event_id=event_id,
        occurred_at=datetime(2026, 12, day, tzinfo=timezone.utc),
        event_type="completed",
        subject="CORE training cycle",
        actors=("CORE",),
        outcome=outcome,
        source="verified-review",
    )


def test_induction_uses_only_repeated_verified_episodes_in_exact_scope():
    memory = CognitiveMemory()
    for day, event_id in enumerate(("e1", "e2", "e3"), start=1):
        memory.record_verified_episode(make_episode(event_id, day, "validation passed"), context_ref="tenant-a:model-a")
    memory.record_verified_episode(make_episode("other", 4, "validation passed"), context_ref="tenant-b:model-a")
    memory.record_episode(make_episode("unverified", 5, "validation passed"))

    proposals = memory.induce_verified_episode_patterns(context_ref="tenant-a:model-a", min_support=3)
    assert len(proposals) == 1
    proposal = proposals[0]
    assert (proposal.subject, proposal.predicate, proposal.object) == ("CORE training cycle", "completed", "validation passed")
    assert proposal.status == "supported"
    assert proposal.support_count == 3
    assert set(proposal.supporting_observation_ids) == {"e1", "e2", "e3"}


def test_induction_does_not_promote_different_outcomes_as_one_pattern():
    memory = CognitiveMemory()
    for day, event_id, outcome in ((1, "a", "passed"), (2, "b", "passed"), (3, "c", "failed")):
        memory.record_verified_episode(make_episode(event_id, day, outcome), context_ref="tenant-a:model-a")
    proposals = memory.induce_verified_episode_patterns(context_ref="tenant-a:model-a", min_support=2)
    assert len(proposals) == 1
    assert proposals[0].object == "passed"
    assert proposals[0].support_count == 2
