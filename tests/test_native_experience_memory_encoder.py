from datetime import datetime, timezone
from types import SimpleNamespace
import pytest
import torch
from core24k.memory.consolidation import ConsolidationAction
from core24k.memory.neural import NeuralMemoryBatch
from core24k.memory.persistent import PersistentAssociativeMemory
from core24k.models.cognitive_core import NativeCognitiveCore

class FakeDurableRepository:
    def __init__(self, width):
        self.width, self.entries, self.support = width, {}, {}
    def entries_for_tenant(self, tenant_id, context):
        assert tenant_id == context.tenant.tenant_id
        return tuple(v for (tenant, _), v in sorted(self.entries.items()) if tenant == tenant_id)
    def add(self, entry, context):
        assert entry.tenant_id == context.tenant.tenant_id
        key = (entry.tenant_id, entry.entry_id)
        if key in self.entries: raise ValueError("duplicate")
        self.entries[key] = entry
    def reinforce(self, entry_id, *, amount, context):
        key = (context.tenant.tenant_id, entry_id)
        if key not in self.entries: raise KeyError(entry_id)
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

def context():
    return SimpleNamespace(tenant=SimpleNamespace(tenant_id="tenant-a"),
                           principal=SimpleNamespace(user_id="tenant-a"))

def model():
    return NativeCognitiveCore(vocab_size=64,width=16,depth=1,heads=4,max_sequence_length=32,num_actions=4)

def test_native_encoder_produces_finite_deterministic_key_value_vectors():
    core=model().eval()
    ids=torch.tensor([[1,4,8,2]])
    key1,value1=core.encode_memory_experience(ids)
    key2,value2=core.encode_memory_experience(ids)
    assert key1.shape==value1.shape==(1,16)
    assert torch.isfinite(key1).all() and torch.isfinite(value1).all()
    assert torch.allclose(key1,key2) and torch.allclose(value1,value2)

def test_accepted_experience_is_encoded_and_persisted_without_external_vectors():
    ctx=context(); repo=FakeDurableRepository(16)
    service=PersistentAssociativeMemory(repo,width=16)
    core=model()
    result=service.accept_experience(model=core,context=ctx,entry_id="episode-1",
        input_ids=torch.tensor([[1,7,9,2]]),source="verified-observation",
        license_id="license:owned",rights_verified=True,salience=.9,confidence=.9,
        support_count=3,occurred_at=datetime(2026,12,12,tzinfo=timezone.utc))
    assert result.action is ConsolidationAction.RETAINED
    assert ("tenant-a", "episode-1") in repo.entries
    assert repo.entries[("tenant-a","episode-1")].key.shape==(16,)

def test_current_context_uses_same_native_encoder_for_retrieval():
    ctx=context(); repo=FakeDurableRepository(16)
    service=PersistentAssociativeMemory(repo,width=16); core=model()
    service.accept_experience(model=core,context=ctx,entry_id="episode-1",
        input_ids=torch.tensor([[1,7,9,2]]),source="verified-observation",
        license_id="license:owned",rights_verified=True,salience=.9,confidence=.9,
        support_count=3,occurred_at=datetime(2026,12,12,tzinfo=timezone.utc))
    batch=service.retrieve_for_experience(core,torch.tensor([[1,7,9,2]]),context=ctx)
    assert batch.entry_ids==("episode-1",)

def test_native_encoder_restores_model_training_mode():
    core=model().train()
    service=PersistentAssociativeMemory(FakeDurableRepository(16),width=16)
    with pytest.raises(PermissionError):
        service.accept_experience(model=core,context=context(),entry_id="x",
            input_ids=torch.tensor([[1,2]]),source="s",license_id="l",
            rights_verified=False,salience=.5,confidence=.5,support_count=1,
            occurred_at=datetime.now(timezone.utc))
    assert core.training is True

def test_visual_experience_encoding_uses_configured_native_visual_branch():
    core=NativeCognitiveCore(vocab_size=64,width=16,depth=1,heads=4,max_sequence_length=32,
                             num_actions=4,visual_input_dims={"image":3},image_patch_size=4)
    key,value=core.encode_memory_experience(torch.tensor([[1,2,3]]),
        visual_inputs={"image":torch.rand(1,3,8,8)})
    assert key.shape==value.shape==(1,16)
