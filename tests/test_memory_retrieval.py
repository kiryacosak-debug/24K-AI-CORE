from datetime import datetime, timedelta, timezone

import pytest

from core24k.memory.retrieval import (
    ErrorObservation, MemoryRecord, ProvenanceMemory, RepeatedErrorTracker,
)

NOW = datetime(2026, 12, 12, 10, tzinfo=timezone.utc)


def record(memory_id, tenant="a", content="identity consistency across frames",
           *, tags=("identity",), confidence=1.0, minute=0):
    return MemoryRecord(memory_id, tenant, content, "lesson", "verified-source",
                        "CC-BY-4.0", True, "review:case-1",
                        NOW + timedelta(minutes=minute), tags, confidence)


def test_retrieval_is_tenant_scoped_ranked_and_deterministic():
    memory = ProvenanceMemory()
    memory.extend((record("one"), record("two", content="identity drift in video",
                                        tags=("identity", "video"), minute=1),
                   record("private", tenant="b", content="identity consistency")))
    hits = memory.retrieve("identity video", tenant_id="a")
    assert [hit.record.memory_id for hit in hits] == ["two", "one"]
    assert memory.retrieve("identity", tenant_id="b")[0].record.memory_id == "private"


def test_retrieval_filters_types_and_limits():
    memory = ProvenanceMemory()
    memory.add(record("one"))
    assert memory.retrieve("identity", tenant_id="a", memory_types=("fact",)) == ()
    assert len(memory.retrieve("identity", tenant_id="a", limit=1)) == 1
    assert memory.retrieve("identity", tenant_id="a", limit=0) == ()


def test_record_requires_rights_provenance_and_timezone():
    with pytest.raises(PermissionError):
        MemoryRecord("x", "a", "text", "fact", "source", "license", False,
                     "proof", NOW)
    with pytest.raises(ValueError):
        MemoryRecord("x", "a", "text", "fact", "source", "license", True,
                     "proof", datetime(2026, 12, 12))


def test_duplicate_ids_are_rejected_per_tenant():
    memory = ProvenanceMemory()
    memory.add(record("same"))
    with pytest.raises(ValueError):
        memory.add(record("same"))
    memory.add(record("same", tenant="b"))


def observation(oid, signature="Face drift after pose transfer", minute=0, tenant="a"):
    return ErrorObservation(oid, tenant, "identity", signature,
                            NOW + timedelta(minutes=minute), "evaluation", "run:123")


def test_repeated_error_tracker_groups_normalized_signatures_by_tenant():
    tracker = RepeatedErrorTracker()
    tracker.record(observation("one"))
    tracker.record(observation("two", " face drift   after pose transfer ", 2))
    tracker.record(observation("other", tenant="b"))
    patterns = tracker.patterns(tenant_id="a")
    assert len(patterns) == 1
    assert patterns[0].occurrences == 2
    assert patterns[0].signature == "face drift after pose transfer"
    assert patterns[0].observation_ids == ("one", "two")
    assert tracker.patterns(tenant_id="b") == ()


def test_error_tracker_does_not_promote_single_occurrence_to_pattern():
    tracker = RepeatedErrorTracker()
    tracker.record(observation("one"))
    assert tracker.patterns(tenant_id="a") == ()
    assert len(tracker.patterns(tenant_id="a", minimum_occurrences=1)) == 1


def test_invalid_limits_and_duplicate_observation_ids_fail():
    tracker = RepeatedErrorTracker()
    tracker.record(observation("one"))
    with pytest.raises(ValueError):
        tracker.record(observation("one"))
    with pytest.raises(ValueError):
        tracker.patterns(tenant_id="a", minimum_occurrences=0)
