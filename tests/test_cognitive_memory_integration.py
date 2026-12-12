from datetime import datetime, timezone

from core24k.memory.cognitive import CognitiveMemory
from core24k.memory.retrieval import ErrorObservation, MemoryRecord
from core24k.memory.semantic import Concept

NOW = datetime(2026, 12, 12, 10, tzinfo=timezone.utc)


def test_cognitive_memory_integrates_tenant_scoped_retrieval():
    memory = CognitiveMemory()
    memory.add_concept(Concept("identity", "Identity consistency", "capability"))
    memory.remember(MemoryRecord(
        "m1", "tenant-a", "Identity consistency must survive pose transfer",
        "lesson", "evaluation", "internal-cleared", True, "run:42", NOW,
        ("identity", "pose"),
    ))
    memory.remember(MemoryRecord(
        "m2", "tenant-b", "Identity consistency across frames",
        "lesson", "evaluation", "internal-cleared", True, "run:43", NOW,
        ("identity",),
    ))
    context = memory.context_for("identity", tenant_id="tenant-a")
    assert [hit.record.memory_id for hit in context.retrieved_memories] == ["m1"]
    assert memory.retrieve("identity", tenant_id="tenant-b")[0].record.memory_id == "m2"


def test_cognitive_memory_tracks_repeated_errors_without_claiming_cause():
    memory = CognitiveMemory()
    memory.record_error(ErrorObservation(
        "e1", "tenant-a", "identity", "Face drift after pose transfer",
        NOW, "benchmark", "run:1",
    ))
    memory.record_error(ErrorObservation(
        "e2", "tenant-a", "identity", " face drift   after pose transfer ",
        NOW, "benchmark", "run:2",
    ))
    assert memory.repeated_errors(tenant_id="tenant-a")[0].occurrences == 2
    assert memory.repeated_errors(tenant_id="tenant-b") == ()
