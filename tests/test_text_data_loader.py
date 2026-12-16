import pytest

torch = pytest.importorskip("torch")

from core24k.data.text_corpus import NativeTextCorpus
from core24k.training.text_data import (
    TextBatchConfig,
    build_text_dataloader,
    collate_text_sequences,
)


def make_data():
    corpus = NativeTextCorpus()
    for index in range(20):
        corpus.add(
            f"24K native learning sample number {index}.",
            source="owner-authored-test-data",
            license_id="OWNER-ORIGINAL",
            rights_verified=True,
        )
    splits = corpus.split(seed="loader-test", validation_fraction=0.1, test_fraction=0.1)
    tokenizer = corpus.train_tokenizer(splits, vocab_size=280)
    return splits, tokenizer


def test_collator_pads_right_and_masks_padding():
    batch = collate_text_sequences([
        torch.tensor([257, 10, 258], dtype=torch.long),
        torch.tensor([257, 11, 12, 258], dtype=torch.long),
    ])
    assert batch["input_ids"].tolist() == [
        [257, 10, 258, 256],
        [257, 11, 12, 258],
    ]
    assert batch["attention_mask"].tolist() == [
        [True, True, True, False],
        [True, True, True, True],
    ]


def test_dataloader_connects_corpus_tokenizer_and_training_batch():
    splits, tokenizer = make_data()
    loader = build_text_dataloader(
        splits["train"], tokenizer,
        TextBatchConfig(max_length=64, batch_size=4, seed=7),
        shuffle=True,
    )
    batch = next(iter(loader))
    assert batch["input_ids"].ndim == 2
    assert batch["attention_mask"].shape == batch["input_ids"].shape
    assert batch["input_ids"].dtype == torch.long
    assert batch["attention_mask"].dtype == torch.bool
    assert bool(batch["attention_mask"].any())


def test_dataloader_order_is_reproducible_for_same_seed():
    splits, tokenizer = make_data()
    config = TextBatchConfig(max_length=64, batch_size=3, seed=99)
    first = build_text_dataloader(splits["train"], tokenizer, config, shuffle=True)
    second = build_text_dataloader(splits["train"], tokenizer, config, shuffle=True)
    assert [batch["input_ids"].tolist() for batch in first] == [
        batch["input_ids"].tolist() for batch in second
    ]


def test_batch_config_rejects_invalid_values():
    with pytest.raises(ValueError):
        TextBatchConfig(batch_size=0)
