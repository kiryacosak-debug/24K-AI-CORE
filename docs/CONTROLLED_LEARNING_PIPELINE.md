# Controlled Learning Pipeline

`learn_and_promote` connects the rights-aware cognitive corpus to native
training and the isolated candidate promotion gate.

1. The corpus rejects examples without verified rights and duplicate content.
2. Group-level deterministic splitting creates train, validation, and test sets.
3. The BPE tokenizer is trained only on the train split.
4. A candidate copy is trained with native AdamW training; validation selects
   the best checkpoint inside a temporary directory.
5. The untouched test split is evaluated against both active and candidate
   models. Promotion requires measurable improvement and configured
   non-regression thresholds.

The active model vocabulary must already be large enough for the train-only
tokenizer. The pipeline intentionally fails closed rather than silently
resizing or partially remapping a live model. It also fails when any split is
empty. Test examples are never passed to the optimizer or validation loop.

This pipeline is a controlled supervised-learning path, not autonomous
self-improvement or proof of general intelligence. Data quality, label quality,
coverage, scale, and independent evaluations still determine capability.
