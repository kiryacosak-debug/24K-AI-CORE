# Native cognitive pretraining loop

`cognitive_loop.py` connects the rights-aware text batches to the randomly initialized native cognitive Transformer.

- `train_cognitive_epoch`: performs full-parameter optimization over a training loader.
- `evaluate_cognitive`: evaluates held-out batches under inference mode and restores the model's previous train/eval state.
- `fit_cognitive_core`: runs epochs, records train/validation losses, and saves the best validation checkpoint.
- Checkpoints are written atomically and loaded with PyTorch `weights_only=True`; architecture ID and revision must match exactly.

The initial objective is next-token language modeling. Value and action heads remain optional and require correctly labeled data; default weights are zero. Validation data is not used for optimizer updates. This loop does not download data, provide compute, or claim useful reasoning. A successful software test is not a trained model. Actual training requires an owner-supplied rights-cleared corpus and sufficient compute. The first useful experiment should measure held-out loss against a random/untrained baseline and report dataset size, token count, hardware, runtime, and checkpoint hash.
