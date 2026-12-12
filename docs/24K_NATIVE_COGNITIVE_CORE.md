# 24K Native Cognitive Core

## What exists

`NativeCognitiveCore` is an original, randomly initialized causal Transformer implemented in PyTorch. It has three trainable output paths:

- next-token prediction over a caller-supplied vocabulary;
- scalar value estimation for the final valid sequence position;
- action classification over a caller-defined action space.

The model uses causal self-attention, learned token/position embeddings, a tied token-output embedding, and full-parameter optimization. The training objective supports next-token cross-entropy plus optional supervised value and action losses. The optimization step runs on CPU and does not require LoRA or an external model/API.

## What this does not prove

This commit supplies an architecture and a tested optimization step, not a trained intelligent agent. Parameters start random. There is no bundled tokenizer, language corpus, world-interaction dataset, learned action ontology, checkpoint, or demonstrated reasoning benchmark. A model trained only on synthetic examples would prove gradient flow, not general intelligence.

## Required path to capability

1. Define and version a native 24K tokenization/data format and action ontology.
2. Build provenance/licensing-aware datasets for language, grounded state transitions, tool outcomes, and visual concepts.
3. Train on real examples and track held-out language, prediction, planning, and calibration metrics.
4. Connect accepted outcomes to controlled data curation and subsequent training runs; never silently rewrite weights from one feedback event.
5. Integrate perception and generation as modalities in the same cognitive system, then evaluate cross-modal tasks.

The existing Flow-DiT remains a separate trainable visual-generation backbone until a validated multimodal joint-training design is implemented. No external pretrained checkpoint is used by this cognitive core.
