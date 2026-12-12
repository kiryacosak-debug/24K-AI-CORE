# Native text batches

The corpus/tokenizer path now has a PyTorch input adapter:

1. `NativeTextDataset` converts rights-verified examples to token IDs with BOS/EOS.
2. `collate_text_sequences` right-pads variable-length examples and produces an explicit boolean attention mask.
3. `build_text_dataloader` supplies deterministic seeded shuffling and batches.

The returned mapping is directly accepted by `cognitive_training_loss` and `train_cognitive_step`. Configure `NativeCognitiveCore(vocab_size=tokenizer.vocab_size, pad_token_id=tokenizer.PAD_ID)`.

This is text-only next-token pretraining. It does not yet supply value/action labels, world-state transitions, tool-use examples, or multimodal alignment. No optimizer run or trained checkpoint is created by constructing a DataLoader.
