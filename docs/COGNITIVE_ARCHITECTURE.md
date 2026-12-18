# 24K AI CORE — Cognitive Architecture

## Integrated runtime

The supported user-facing entry point is `NativeCognitiveSystem.orchestrate`.
It authenticates the tenant context and delegates to specialist pathways through
`CognitiveOrchestrator`.

The `cycle` task is the complete conversational cognition path:
1. Restore tenant/model-scoped semantic memory when a durable store is configured.
2. Retrieve unified semantic, evidence, episodic, and sourced memory hits.
3. Build the bounded conversation working context.
4. Route text and supplied image, video, and audio inputs through native generation.
5. Return the response together with the memory audit trail.

The `reasoning` task adds evidence-grounded planning and metacognitive deferral.
The `learning` task trains an isolated candidate, evaluates it under the promotion
policy, and stages only a promoted candidate. Model activation remains explicit
and opt-in; learning never silently mutates the active serving model.

## Capability reporting

`NativeCognitiveSystem.status()` reports whether the active runtime exposes:
central orchestration, metacognitive control, unified memory retrieval,
controlled learning, and native image, video, and audio perception modules.
These flags describe configured code paths, not trained competence or quality.

## Boundaries

- Native audio perception now has a separate CTC speech head sized to the native
  byte-BPE vocabulary plus a blank class. The training objective and deterministic
  greedy decoder are implemented in `models/speech_recognition.py`.
- Speech transcription is disabled by default. A serving checkpoint must be trained
  with aligned transcript/audio pairs and explicitly marked
  `speech_recognition_ready=True` by its verified checkpoint loader before the
  gateway will expose decoded text. Randomly initialized weights are never presented
  as a transcript. Rights-aware CTC batch preparation is provided by
  `training/speech_data.py`.
- The CTC path is not a pretrained speech recognizer, speaker identifier, speech
  synthesizer, or sound classifier; transcription quality depends on actual training.
- Native speech generation is implemented as a separate text-to-mel acoustic
  model and mel vocoder in `models/text_to_speech.py`, with consent-aware aligned
  training data and acoustic/vocoder objectives in `training/tts_data.py`.
  The authenticated `/v1/cognition/speech/generate` route and UI playback are
  wired behind an injected `NativeSpeechSynthesisService`; both model checkpoints
  must be explicitly approved and speaker IDs allowlisted. No trained voice or
  serving checkpoint is currently supplied by the source tree.
- The authenticated audio-turn route accepts bounded uncompressed PCM WAV uploads,
  stores them as private profile assets after an explicit account-holder rights
  attestation, converts them to mono 16 kHz, and passes acoustic tokens through the
  existing conversation and memory cycle. It returns a transcript only when the
  active checkpoint has been explicitly marked speech-trained; otherwise the
  transcription field remains empty and the UI reports that training is pending.
- Audio ingestion currently accepts WAV only; MP3, AAC, OGG, FLAC, and browser-recorded
  codecs are not decoded by this boundary. Rights provenance is an account-holder
  assertion and is not independently verified.
- Native image generation now includes a rights-aware dataset batch builder, a joint text/latent-autoencoder/FlowDiT optimizer entry point, and an architecture-bound approved-checkpoint loader. Inference is gated until an explicitly approved trained checkpoint is loaded. The generator and training pipeline remain untrained; no image weights, dataset, detector, pose estimator, or quality evaluator are bundled. See `NATIVE_IMAGE_GENERATION.md`.
- Image and video encoders require suitable training data and learned weights;
  their presence does not imply broad visual understanding.
- Durable memory depends on configured stores, tenant context, and migrations.
- The system does not autonomously execute external actions.
- Candidate promotion is evidence-gated; activation is a separate explicit action.
- No claim of human-level, general, infallible, or benchmark-superior intelligence
  is made by this architecture description.

This document describes code-level integration. Runtime behavior, model quality,
and deployment remain unverified until the owner authorizes validation.


## Native video sequence pipeline

The video stack now includes rights-attested sequence records, timestamp/FPS alignment checks, native tokenizer-bound batching, joint latent flow training with adjacent-frame temporal-velocity supervision, optional measured per-frame identity-consistency reporting, and architecture-bound approval-gated checkpoints. The runtime refuses native video inference until a trusted approval verifier accepts the checkpoint metadata and strict model weights load successfully. See `docs/NATIVE_VIDEO_GENERATION.md`. This is architecture and training infrastructure only; no trained video weights, approved checkpoint, or independent video-quality certification are bundled.

## Unified retrieval and source provenance

The authenticated memory search route returns a unified set of semantic
relations, linked evidence, explicitly verified episodes, and rights-checked
source records. Ranking combines corpus-aware BM25 lexical relevance with
reciprocal-rank fusion across the candidate channels. Every result retains its
epistemic status and source/evidence references; rights verification is not
treated as factual verification.

The PostgreSQL provenance adapter stores source text and metadata (tenant,
source, license, rights attestation, provenance, tags, confidence and timestamp)
and requires authenticated tenant context for writes and retrieval. The
integrated cognitive factory wires this store into the shared CognitiveMemory.

This is not yet dense semantic RAG: no trained embedding index or cross-encoder
reranker is implied. Native associative memory and the semantic graph remain
separate retrieval/reasoning mechanisms until their query and evaluation
contracts are integrated.

Authenticated source ingestion is available at `POST /v1/cognition/memory/records`.
It requires content, source, license identifier, provenance and an explicit
rights attestation. The server stamps the tenant and creation time; a rights
attestation is a user claim, not independent legal verification. Search is
available at `POST /v1/cognition/memory/search` and returns ranked records with
source/evidence metadata.
