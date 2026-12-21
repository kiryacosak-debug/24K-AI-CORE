# 24K CORE — System Completeness Map

This is the implementation truth map. Code existence does not prove trained capability, production deployment, or output quality.

## Current repository revision

The previous completeness map described the 04558cd revision. Main advanced to 6204fa085478650d8678a6d94c6f9d95ac963294 with a documentation-only commit. The architecture and acquisition register are now specified in docs/CORE_REFERENCE_ARCHITECTURE.md and docs/CORE_COMPONENT_ACQUISITION_REGISTER.yaml.

## Current engineering state

- Cognitive, memory, text, visual, image and video architecture scaffolds exist.
- Several contracts, queues, storage adapters, checkpoint verification, evaluators and training objectives exist.
- ExecutionGraph is a dependency planner/compiler, not a graph executor.
- AdaptiveMemoryPlanner is a resource admission decision module, not a tensor transfer or allocation engine.
- Image and video generator classes exist, but no production-trained compatible image/video checkpoint stack is established.
- No production language checkpoint + verified tokenizer pairing is established.
- No production multimodal perception checkpoint suite is established.
- No provisioned and measured GPU inference worker is established.
- The previous CI run for commit 04558cd860cd197c5f924bbc26e7020c1e5fc63e showed 879 passed and 13 failed. The docs-only commit 6204fa085478650d8678a6d94c6f9d95ac963294 did not establish a new green CI result. Re-run CI before treating the current branch as green.

## Major missing system capabilities

1. Typed multimodal message envelope and file/document ingestion remain incomplete. Image, PCM-WAV audio and video-byte preprocessing now have bounded entry points into native CORE memory; broader container/codec coverage, timestamped segments, audio-video synchronization and unified asset references remain open.
2. Production conversational serving: trained language checkpoint, tokenizer compatibility, streaming, context manager, structured tool calls.
3. Hybrid retrieval, reranking, document processing, source verification and freshness.
4. Safe tool execution sandbox, permission enforcement and prompt-injection isolation.
5. Trained vision-language model, OCR/ASR and robust temporal perception.
6. Compatible trained image stack: backbone, VAE, text encoder, identity/pose/depth/segmentation controls, repair and upscaling.
7. Compatible trained video stack: temporal codec/backbone, motion/reference conditioning and temporal consistency evaluation.
8. Actual hardware discovery, graph executor, allocation/transfer/cache/prefetch/eviction, batching, worker protocol and deployment composition.
9. Rights-cleared datasets, immutable manifests, deduplication, contamination checks, reproducible training and held-out benchmarks.
10. Production operations: telemetry, backup/restore, red-team, privacy deletion propagation, release/rollback.

## Build order

A0 contract freeze -> A1 acquire/review software, model assets, datasets and compute -> A2 complete infrastructure and executable runtime -> A3 integrate multimodal preprocessing and all specialist adapters -> A4 quality/safety and end-to-end gates -> A5 training readiness -> A6 train one model family at a time -> A7 system acceptance.

Training must not start for a model family until its interfaces, compatible component stack, rights-cleared data, compute, baselines and evaluation gates are ready. Synthetic fixtures for integration tests are allowed earlier; they are not production training.

## Hard constraints

- No paid API fallback by default.
- No Studio changes as a side effect.
- No claiming unlimited free GPU.
- No production use of unreviewed weights or datasets.
- No claims of completion from class existence or synthetic outputs.
- No training on data without documented rights.


## Multimodal media-ingestion increment

The `build/multimodal-media-ingestion` branch adds:
- bounded image sanitization and conversion to the native RGB tensor contract, connected through `NativeCognitiveSystem.ingest_image_experience`;
- bounded PCM-WAV decoding, mono downmix and 16 kHz resampling, connected through `ingest_audio_experience`;
- bounded video-byte decoding and evenly spaced RGB frame sampling, connected through `ingest_video_experience`;
- explicit rights/provenance checks at each public ingestion entry point, with all modalities routed through the existing tenant-scoped `ingest_experience` memory path.

These are preprocessing and routing integrations, not proof of trained semantic perception. The audio path is not ASR, and the video path currently samples visual frames without extracting or synchronizing the audio track. No tests were run for this increment, per the current build instruction.


## Shared envelope validation increment

The canonical multimodal message envelope now strictly validates image dimensions, audio sample/channel/duration metadata, video duration/FPS, timezone-aware message timestamps, segment instance types, metadata container shape and exact integer schema versions. This closes type-coercion and non-finite metadata gaps at the message boundary. It does not complete document parsing, audio/video synchronization or schema compatibility negotiation.


## Identity, pose and image engine integrity increment
Canonical character profile/reference registration, hand-pose evaluation thresholds and native image engine resource/tenant/output contracts have been hardened. These are source-level reliability controls; they do not supply pretrained weights, prove visual quality or mark the image/video engines production-ready.


## Document and synchronized-media ingestion increment
Added bounded local text/PDF/DOCX extraction and explicit synchronized audio/video timeline contracts. The parser does not OCR scanned pages or execute embedded content; the timeline establishes timestamp alignment semantics but does not decode/synchronize media tracks itself. These are source capabilities pending integration and acceptance.


## Canonical reference governance increment
Image/video conditioning now consistently gates both face and pose references on canonical-bank membership, verified rights provenance and character-profile ownership before loading private assets. This is a source governance improvement; the reference extractor checkpoints and production asset configuration remain external.
