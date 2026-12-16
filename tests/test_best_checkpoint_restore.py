import torch
from core24k.models.cognitive_core import NativeCognitiveCore
from core24k.training.cognitive_loop import (
    CognitiveTrainingConfig, fit_cognitive_core,
)


def test_fit_restores_best_validation_checkpoint(tmp_path):
    torch.manual_seed(7)
    model = NativeCognitiveCore(vocab_size=16,width=8,depth=1,heads=2,
                                max_sequence_length=8,num_actions=2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    batch = {
        "input_ids": torch.tensor([[1,2,3],[1,4,3]]),
        "attention_mask": torch.ones((2,3),dtype=torch.bool),
        "action_targets": torch.tensor([0,1]),
        "value_targets": torch.tensor([0.2,0.8]),
    }
    path=tmp_path/"best.pt"
    fit_cognitive_core(
        model, [batch], [batch], optimizer, device=torch.device("cpu"),
        config=CognitiveTrainingConfig(epochs=2,action_weight=1.0,value_weight=1.0),
        checkpoint_path=path,
    )
    best=NativeCognitiveCore(vocab_size=16,width=8,depth=1,heads=2,
                             max_sequence_length=8,num_actions=2)
    best_opt=torch.optim.AdamW(best.parameters(),lr=1e-3)
    from core24k.training.cognitive_loop import load_cognitive_checkpoint
    load_cognitive_checkpoint(path,model=best,optimizer=best_opt)
    assert all(torch.equal(a,b) for a,b in zip(model.parameters(),best.parameters()))
