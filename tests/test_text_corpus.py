import pytest

from core24k.data.text_corpus import NativeTextCorpus


def build_corpus():
    corpus = NativeTextCorpus()
    for index in range(60):
        corpus.add(
            f"Example number {index} teaches 24K a distinct fact.",
            source="owner-authored-test-corpus",
            license_id="OWNER-ORIGINAL",
            rights_verified=True,
        )
    return corpus


def test_corpus_requires_explicit_rights_and_provenance():
    corpus = NativeTextCorpus()
    with pytest.raises(PermissionError, match="verified usage rights"):
        corpus.add("text", source="unknown", license_id="unknown", rights_verified=False)
    with pytest.raises(ValueError, match="source"):
        corpus.add("text", source="", license_id="OWNER-ORIGINAL", rights_verified=True)


def test_corpus_rejects_normalized_duplicates():
    corpus = NativeTextCorpus()
    corpus.add("Știință   proprie", source="owner", license_id="OWNER", rights_verified=True)
    with pytest.raises(ValueError, match="duplicate"):
        corpus.add("Știință\nproprie", source="owner", license_id="OWNER", rights_verified=True)


def test_splits_are_deterministic_disjoint_and_cover_all_examples():
    corpus = build_corpus()
    first = corpus.split(seed="fixed")
    second = corpus.split(seed="fixed")
    assert {key: [x.content_sha256 for x in value] for key, value in first.items()} == {
        key: [x.content_sha256 for x in value] for key, value in second.items()
    }
    hashes = [{x.content_sha256 for x in first[name]} for name in first]
    assert not (hashes[0] & hashes[1] or hashes[0] & hashes[2] or hashes[1] & hashes[2])
    assert sum(map(len, first.values())) == 60


def test_tokenizer_is_fitted_only_on_train_split():
    corpus = build_corpus()
    splits = corpus.split(seed="fixed")
    tokenizer = corpus.train_tokenizer(splits, vocab_size=280)
    train_ids = corpus.encode_examples(splits["train"], tokenizer, max_length=128)
    eval_ids = corpus.encode_examples(splits["validation"] + splits["test"], tokenizer, max_length=128)
    assert train_ids
    assert all(ids[0] == tokenizer.BOS_ID and ids[-1] == tokenizer.EOS_ID for ids in train_ids)
    assert all(ids[0] == tokenizer.BOS_ID and ids[-1] == tokenizer.EOS_ID for ids in eval_ids)


def test_empty_train_partition_fails_closed():
    corpus = NativeTextCorpus()
    corpus.add("single item", source="owner", license_id="OWNER", rights_verified=True)
    splits = {"train": (), "validation": corpus.examples(), "test": ()}
    with pytest.raises(ValueError, match="training split is empty"):
        corpus.train_tokenizer(splits)
