import pytest

from core24k.tokenization import NativeBPETokenizer


def test_native_bpe_round_trips_romanian_and_multilingual_utf8():
    corpus = [
        "24K învață limbajul de la zero.",
        "24K învață limbajul de la zero.",
        "Reasoning starts with reliable representations.",
        "你好世界",
    ]
    tokenizer = NativeBPETokenizer.train(corpus, vocab_size=300)
    for text in corpus + ["Șerpișori, café, Ελληνικά, 日本語"]:
        assert tokenizer.decode(tokenizer.encode(text)) == text


def test_native_bpe_training_is_deterministic():
    corpus = ["abc abc abc", "abc abd", "24K core"]
    first = NativeBPETokenizer.train(corpus, vocab_size=280)
    second = NativeBPETokenizer.train(corpus, vocab_size=280)
    assert first.merges == second.merges
    assert first.encode("abc abd") == second.encode("abc abd")


def test_special_tokens_are_optional_and_round_trip_text():
    tokenizer = NativeBPETokenizer.train(["hello hello"], vocab_size=270)
    encoded = tokenizer.encode("hello", add_bos=True, add_eos=True)
    assert encoded[0] == tokenizer.BOS_ID
    assert encoded[-1] == tokenizer.EOS_ID
    assert tokenizer.decode(encoded) == "hello"


def test_tokenizer_save_load_preserves_vocabulary(tmp_path):
    tokenizer = NativeBPETokenizer.train(["repeated words repeated"], vocab_size=280)
    path = tmp_path / "24k-tokenizer.json"
    tokenizer.save(path)
    restored = NativeBPETokenizer.load(path)
    assert restored.merges == tokenizer.merges
    assert restored.encode("repeated words") == tokenizer.encode("repeated words")
    assert restored.decode(restored.encode("repeated words")) == "repeated words"


def test_training_rejects_empty_corpus_and_invalid_vocabulary():
    with pytest.raises(ValueError, match="non-empty text"):
        NativeBPETokenizer.train(["", ""])
    with pytest.raises(ValueError, match="vocab_size"):
        NativeBPETokenizer.train(["abc"], vocab_size=258)


def test_loader_rejects_forward_referencing_merge(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(
        '{"format_version":1,"tokenizer":"24k-byte-bpe","merges":[[259,1]]}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="merge"):
        NativeBPETokenizer.load(path)


def test_decode_can_safely_render_a_generation_cut_mid_utf8_codepoint():
    tokenizer = NativeBPETokenizer()
    assert tokenizer.decode([0xC6], errors="replace") == "�"
    with pytest.raises(UnicodeDecodeError):
        tokenizer.decode([0xC6])
