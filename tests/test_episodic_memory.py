from datetime import datetime, timedelta, timezone

import pytest

from core24k.memory.episodic import Episode, EpisodicMemory


T0 = datetime(2026, 12, 12, 8, tzinfo=timezone.utc)


def episode(event_id: str, *, minute: int = 0, subject: str = "task",
            actors: tuple[str, ...] = ("core",), event_type: str = "completed") -> Episode:
    return Episode(event_id, T0 + timedelta(minutes=minute), event_type,
                   subject, actors, "success", "test-suite")


def test_query_filters_by_subject_actor_type_and_time_in_order() -> None:
    memory = EpisodicMemory()
    memory.add(episode("later", minute=2, actors=("worker",)))
    memory.add(episode("earlier", minute=1))
    memory.add(episode("other", minute=3, subject="deployment"))
    result = memory.query(subject="task", actor="core", event_type="completed",
                          start=T0, end=T0 + timedelta(minutes=2))
    assert [item.event_id for item in result] == ["earlier"]


def test_query_orders_ties_stably() -> None:
    memory = EpisodicMemory()
    memory.extend((episode("first"), episode("second")))
    assert [item.event_id for item in memory.query()] == ["first", "second"]


def test_duplicate_ids_rejected_without_mutating_ledger() -> None:
    memory = EpisodicMemory()
    memory.add(episode("one"))
    with pytest.raises(ValueError):
        memory.extend((episode("two"), episode("one")))
    assert [item.event_id for item in memory.all()] == ["one"]


def test_episode_requires_timezone_aware_time_and_valid_actors() -> None:
    with pytest.raises(ValueError):
        Episode("x", datetime(2026, 12, 12), "event", "subject", (), "ok", "source")
    with pytest.raises(ValueError):
        Episode("x", T0, "event", "subject", ("",), "ok", "source")


def test_query_rejects_reversed_or_naive_time_window() -> None:
    memory = EpisodicMemory()
    with pytest.raises(ValueError):
        memory.query(start=T0 + timedelta(days=1), end=T0)
    with pytest.raises(ValueError):
        memory.query(start=datetime(2026, 12, 12))


def test_conflicting_outcomes_are_preserved_as_separate_events() -> None:
    memory = EpisodicMemory()
    memory.add(episode("run-1"))
    memory.add(Episode("run-2", T0 + timedelta(minutes=1), "completed",
                       "task", ("core",), "failure", "independent-check"))
    assert [item.outcome for item in memory.query(subject="task")] == ["success", "failure"]


def test_episode_links_multiple_modalities_without_storing_raw_media():
    item = Episode(
        "multimodal-1", T0, "verified_plan_outcome", "inspect",
        ("core",), "success", "verified-monitor", "signed-proof",
        asset_refs=(("video", "private-clip-7"), ("image", "private-image-2")),
    )
    assert item.modalities == ("image", "video")
    assert item.asset_refs == (
        ("image", "private-image-2"), ("video", "private-clip-7"),
    )


def test_episode_rejects_duplicate_or_unsupported_asset_references():
    with pytest.raises(ValueError, match="duplicate"):
        episode("bad").__class__(
            "bad", T0, "event", "subject", (), "ok", "source",
            asset_refs=(("image", "same"), ("image", "same")),
        )
    with pytest.raises(ValueError, match="supported modality"):
        Episode(
            "bad-2", T0, "event", "subject", (), "ok", "source",
            asset_refs=(("audio", "asset-1"),),
        )
