# Native multi-task cognitive experience data

The native cognitive Transformer has three output heads: next-token language prediction, scalar value estimation, and action classification. The text-only loader previously exercised only the language objective. This pipeline adds rights-aware, labeled cognitive experiences for the value and action heads.

- ActionOntology freezes a versioned action-ID ordering to integer class indices.
- CognitiveExperienceCorpus requires explicit source, license, and verified rights; duplicate text is rejected.
- Dataset splits are deterministic by group/session, preventing examples from one group crossing train, validation, and test.
- The tokenizer is fitted only on the training partition.
- NativeCognitiveDataset and build_cognitive_dataloader emit input IDs, attention masks, action labels, and value targets for the existing native training loss.

Labels are caller-supplied; this module does not fabricate action/value supervision from raw text. No corpus, training run, checkpoint, or intelligence capability is created by adding the pipeline. The owner must provide rights-cleared examples and meaningful labels, then measure held-out performance.
