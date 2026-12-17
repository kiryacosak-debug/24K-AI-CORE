# Persistent associative memory integration

`PersistentAssociativeMemory` binds retention and deduplication to
`PostgresNeuralMemoryRepository` and an authenticated `PrincipalContext`.
It never falls back to process-local storage.

## Automatic native ingestion

`NativeCognitiveSystem.ingest_experience(...)` is the high-level ingestion
entry point. It:

1. Authorizes the supplied principal against the active model tenant.
2. Requires non-empty text, a source, a license identifier, and an explicit
   `rights_verified=True` assertion. Rights and provenance are never inferred.
3. Tokenizes the text with the system's native 24K BPE tokenizer and adds BOS/EOS.
4. Checks that every token is supported by the active model vocabulary.
5. Uses the active native model's `encode_memory_experience` encoder.
6. Sends the resulting key/value vectors and supplied provenance metadata
   through the durable retention, deduplication, and tenant-isolation policy.

Optional `visual_inputs`, `images`, `video_clips`, and `audio_waveforms`
are passed to the same native encoder. The caller remains responsible for
decoding media, preparing tensors in the model's expected format, and providing
truthful source/license/rights metadata. The audio path creates a learned
acoustic representation; it is not, by itself, a pretrained speech recognizer.

## Persistence and retrieval

- Unique experiences are persisted only after rights verification and the
  configured retention threshold (or explicit protected status).
- Near-duplicates increment a durable support counter without overwriting
  original vectors.
- Retrieval is tenant-scoped and returns `memory_keys`, `memory_values`,
  and `memory_mask` for `NativeCognitiveCore.forward`.
- Empty memory returns `None`; callers omit all three model arguments.
- `CognitiveCycle` also exposes lower-level `accept_experience`,
  `consolidate_memory`, `retrieve_memory`, and `memory_model_inputs`
  methods for callers that already own tokenization or encoded vectors.

Migration `0005_neural_memory.sql` must be applied to a configured PostgreSQL
database before production use. CI test doubles validate code paths but do not
prove live database deployment, trained multimodal quality, or production
availability.
