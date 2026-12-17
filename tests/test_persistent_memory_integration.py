from datetime import datetime, timezone
from types import SimpleNamespace
import pytest
import torch
from core24k.memory.consolidation import ConsolidationAction, MemoryCandidate
from core24k.memory.neural import NeuralMemoryBatch
from core24k.memory.persistent import PersistentAssociativeMemory

class FakeDurableRepository:
    def __init__(self, width):
        self.width, self.entries, self.support = width, {}, {}
        self.operations = {}
    def entries_for_tenant(self, tenant_id, context):
        assert tenant_id == context.tenant.tenant_id
        return tuple(v for (tenant, _), v in sorted(self.entries.items()) if tenant == tenant_id)
    def add(self, entry, context):
        assert entry.tenant_id == context.tenant.tenant_id
        key = (entry.tenant_id, entry.entry_id)
        if key in self.entries: raise ValueError("duplicate")
        self.entries[key] = entry
    def reinforce(self, entry_id, *, amount, context, operation_id=None):
        key = (context.tenant.tenant_id, entry_id)
        if key not in self.entries: raise KeyError(entry_id)
        if operation_id is not None:
            op_key = (context.tenant.tenant_id, operation_id)
            payload = (entry_id, amount)
            if op_key in self.operations:
                if self.operations[op_key] != payload: raise ValueError("operation id reused")
                return self.support[key]
            self.operations[op_key] = payload
        self.support[key] = self.support.get(key, 0) + amount
        return self.support[key]
    def retrieve(self, query, *, tenant_id, context, limit=8):
        entries = self.entries_for_tenant(tenant_id, context)
        if not entries:
            return NeuralMemoryBatch((), torch.empty((1,0,self.width)), torch.empty((1,0,self.width)), torch.empty((1,0),dtype=torch.bool))
        scores = torch.nn.functional.cosine_similarity(torch.stack([e.key for e in entries]), query.unsqueeze(0), dim=-1)
        selected = [entries[i] for i in sorted(range(len(entries)), key=lambda i: -float(scores[i]))[:limit]]
        return NeuralMemoryBatch(tuple(e.entry_id for e in selected), torch.stack([e.key for e in selected]).unsqueeze(0),
                                 torch.stack([e.value for e in selected]).unsqueeze(0), torch.ones((1,len(selected)),dtype=torch.bool))

def setup():
    context = SimpleNamespace(tenant=SimpleNamespace(tenant_id="tenant-a"), principal=SimpleNamespace(user_id="tenant-a"))
    return context, FakeDurableRepository(3)

def candidate(entry_id="m1", tenant="tenant-a", key=None):
    return MemoryCandidate(entry_id=entry_id, tenant_id=tenant, key=key if key is not None else torch.tensor([1.,0.,0.]),
        value=torch.tensor([0.,1.,0.]), source="verified", license_id="license:test", rights_verified=True,
        salience=.9, confidence=.9, support_count=4, occurred_at=datetime(2026,12,12,tzinfo=timezone.utc))

def test_persistent_consolidation_and_retrieval_after_service_recreation():
    context, repo = setup()
    service = PersistentAssociativeMemory(repo, width=3)
    result = service.consolidate(candidate(), context=context, now=datetime(2026,12,12,tzinfo=timezone.utc))
    assert result.action is ConsolidationAction.RETAINED
    restarted = PersistentAssociativeMemory(repo, width=3)
    batch = restarted.retrieve(torch.tensor([1.,0.,0.]), context=context)
    assert batch.entry_ids == ("m1",)
    assert torch.equal(batch.values[0,0], torch.tensor([0.,1.,0.]))

def test_duplicate_reinforcement_is_persisted_without_new_vector_row():
    context, repo = setup()
    service = PersistentAssociativeMemory(repo, width=3)
    service.consolidate(candidate(), context=context)
    result = service.consolidate(candidate("m2", key=torch.tensor([.9999,.01,0.])), context=context)
    assert result.action is ConsolidationAction.REINFORCED
    assert result.matched_entry_id == "m1"
    assert repo.support[("tenant-a","m1")] == 4
    repeated = service.consolidate(candidate("m2", key=torch.tensor([.9999,.01,0.])), context=context)
    assert repeated.action is ConsolidationAction.REINFORCED
    assert repo.support[("tenant-a","m1")] == 4
    assert len(repo.entries) == 1

def test_cross_tenant_candidate_is_rejected():
    context, repo = setup()
    with pytest.raises(PermissionError):
        PersistentAssociativeMemory(repo,width=3).consolidate(candidate(tenant="tenant-b"),context=context)

def test_empty_memory_returns_no_model_inputs():
    context, repo = setup()
    assert PersistentAssociativeMemory(repo,width=3).model_inputs(torch.tensor([1.,0.,0.]),context=context) is None



def test_replaying_same_memory_entry_is_idempotent_without_reinforcement():
    context, repo = setup()
    service = PersistentAssociativeMemory(repo, width=3)
    original = candidate(entry_id="plan:p-1")
    first = service.consolidate(original, context=context)
    second = service.consolidate(original, context=context)
    assert first.action is ConsolidationAction.RETAINED
    assert second.action is ConsolidationAction.RETAINED
    assert second.matched_entry_id == "plan:p-1"
    assert repo.support == {}


def test_replaying_memory_entry_id_with_different_vectors_fails_closed():
    context, repo = setup()
    service = PersistentAssociativeMemory(repo, width=3)
    service.consolidate(candidate(entry_id="plan:p-1"), context=context)
    changed = candidate(entry_id="plan:p-1", key=torch.tensor([0., 1., 0.]))
    with pytest.raises(ValueError, match="different immutable payload"):
        service.consolidate(changed, context=context)


def test_accept_experience_passes_audio_to_native_encoder_and_persists():
    context, repo = setup()
    service = PersistentAssociativeMemory(repo, width=3)
    audio = torch.randn(1, 1600)

    class AudioAwareModel:
        width = 3
        training = True

        def eval(self):
            self.training = False
            return self

        def train(self, value=True):
            self.training = value
            return self

        def encode_memory_experience(
            self, input_ids, attention_mask, visual_inputs, *,
            images=None, video_clips=None, audio_waveforms=None,
        ):
            assert torch.equal(audio_waveforms, audio)
            assert input_ids.shape == (1, 3)
            return torch.tensor([[1., 0., 0.]]), torch.tensor([[0., 1., 0.]])

    result = service.accept_experience(
        model=AudioAwareModel(), context=context, entry_id="audio-1",
        input_ids=torch.tensor([[257, 65, 258]]), source="signed-audio",
        license_id="license:audio", rights_verified=True, salience=0.9,
        confidence=0.9, support_count=1,
        occurred_at=datetime(2026, 12, 17, tzinfo=timezone.utc),
        audio_waveforms=audio,
    )
    assert result.action is ConsolidationAction.RETAINED
    assert ("tenant-a", "audio-1") in repo.entries
