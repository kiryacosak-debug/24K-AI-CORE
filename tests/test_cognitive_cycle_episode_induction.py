from datetime import datetime, timezone

from core24k.cognition.cycle import CognitiveCycle
from core24k.memory.cognitive import CognitiveMemory
from core24k.memory.episodic import Episode

NOW = datetime(2026, 12, 12, 12, tzinfo=timezone.utc)


def test_cycle_induces_from_episodes_only_when_explicitly_verified():
    memory = CognitiveMemory()
    for i in range(3):
        memory.record_episode(Episode(
            f"event-{i}", NOW, "contains", "24K Core", (), "Memory",
            "audited-log", "observed",
        ))
    cycle = CognitiveCycle(memory=memory)

    assert cycle.induce_from_episodes(
        context_ref="architecture-review"
    ) == ()
    proposals = cycle.induce_from_episodes(
        context_ref="architecture-review",
        verified_event_ids=("event-0", "event-1", "event-2"),
    )
    assert len(proposals) == 1
    assert proposals[0].status == "supported"
    assert proposals[0].supporting_observation_ids == (
        "event-0", "event-1", "event-2"
    )


def test_episode_induction_does_not_treat_episode_provenance_as_verification():
    memory = CognitiveMemory()
    for i in range(3):
        memory.record_episode(Episode(
            f"event-{i}", NOW, "contains", "24K Core", (), "Memory",
            "trusted-looking-source", "verified",
        ))
    cycle = CognitiveCycle(memory=memory)
    assert cycle.induce_from_episodes(
        context_ref="architecture-review"
    ) == ()
