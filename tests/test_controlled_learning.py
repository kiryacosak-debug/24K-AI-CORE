import pytest
import torch
from core24k.data.cognitive_experiences import (
    ActionOntology, CognitiveExperienceCorpus, CognitiveTrainingExample,
)
from core24k.models.cognitive_core import NativeCognitiveCore
from core24k.training.controlled_learning import ControlledLearningConfig, learn_and_promote


def test_controlled_learning_fails_closed_when_group_split_is_incomplete():
    corpus = CognitiveExperienceCorpus()
    for i in range(3):
        corpus.add(CognitiveTrainingExample(
            example_id=f"e{i}", group_id=f"g{i}", text=f"example text {i}",
            action_id="observe", value_target=0.5, source="owned",
            license_id="license:owned", rights_verified=True,
        ))
    model = NativeCognitiveCore(vocab_size=512,width=16,depth=1,heads=4,
                                max_sequence_length=32,num_actions=1)
    with pytest.raises(ValueError, match="splits must all be non-empty"):
        learn_and_promote(model, corpus, ontology=ActionOntology("actions",("observe",)),
                          device=torch.device("cpu"))


def test_controlled_learning_rejects_tokenizer_larger_than_active_vocab():
    corpus = CognitiveExperienceCorpus()
    # Deterministically find a seed whose group assignments populate all splits.
    for i in range(90):
        corpus.add(CognitiveTrainingExample(
            example_id=f"e{i}", group_id=f"g{i}", text=f"unique experience sample {i}",
            action_id="observe", value_target=0.5, source="owned",
            license_id="license:owned", rights_verified=True,
        ))
    model = NativeCognitiveCore(vocab_size=259,width=16,depth=1,heads=4,
                                max_sequence_length=32,num_actions=1)
    with pytest.raises(ValueError, match="vocabulary is smaller"):
        learn_and_promote(
            model, corpus, ontology=ActionOntology("actions",("observe",)),
            device=torch.device("cpu"),
            config=ControlledLearningConfig(vocab_size=300, split_seed="seed-a"),
        )
