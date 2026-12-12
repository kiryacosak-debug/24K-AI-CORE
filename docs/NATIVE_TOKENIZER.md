# Native 24K tokenizer

`NativeBPETokenizer` is a deterministic byte-pair encoding tokenizer trained only from text explicitly supplied by the caller.

- Starts from the complete UTF-8 byte alphabet, so Romanian and other Unicode text round-trip without an external vocabulary.
- Learns pair merges from the supplied corpus with deterministic frequency and tie-breaking rules.
- Uses reserved PAD/BOS/EOS IDs and a versioned JSON format.
- Has no pretrained tokenizer, network access, external vocabulary, or hidden corpus dependency.

The tokenizer is deliberately corpus-local: its vocabulary is not evidence that the model understands the language. A tokenizer trained on a small corpus is only a representation layer. The next step is a provenance-aware dataset pipeline and held-out evaluation before meaningful model training.
