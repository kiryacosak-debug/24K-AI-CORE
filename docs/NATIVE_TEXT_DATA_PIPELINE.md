# Native text corpus and data preparation

`NativeTextCorpus` is the first native data path for the cognitive Transformer.

- Every text sample requires an explicit source, license identifier, and affirmative rights-verification flag.
- Text is Unicode NFC-normalized and whitespace-canonicalized for duplicate detection.
- Splits are deterministic by content hash, keeping exact/canonical duplicates in one partition.
- The tokenizer is fitted on the training partition only; validation and test examples never influence the vocabulary.
- Encoded examples carry native BOS/EOS tokens and can be bounded to a fixed sequence length.

This code does not discover or scrape data and does not establish that a claimed license is legally valid. The dataset owner must verify rights and provenance before setting `rights_verified=True`. The current corpus is in-memory; persistent versioned manifests, streaming loaders, batching, and benchmark evaluation remain future work.

A tokenizer trained on a small corpus is a vocabulary builder, not evidence of language understanding. Evaluation must use held-out examples and task-level metrics.
