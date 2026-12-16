# 24K CORE — Reference Architecture (complete-system target)

Status: architecture specification. This document describes the complete target system, not a claim that every subsystem is implemented or trained.

## Design rule

CORE is one coherent system with replaceable engines, not a collection of unrelated models and not an API wrapper. CORE owns the contracts, orchestration, memory policy, provenance, evaluation, security and user experience. Specialized open-source runtimes and reviewed model checkpoints may be used behind adapters. We study public designs and reproduce the useful engineering principles in CORE-owned interfaces; we do not copy projects wholesale.

**Build order is fixed:** specify interfaces -> acquire/review dependencies, datasets and compute -> implement and integrate all runtime paths -> test end-to-end with deterministic/mock fixtures -> only then train or fine-tune production model weights -> benchmark and promote. Training is not a substitute for missing infrastructure.

## 1. System map

```text
USER / CLIENTS
  Web UI · desktop · mobile · API · CLI
          |
IDENTITY, AUTH, POLICY & SESSION
  principals · tenant isolation · consent · quotas · safety policy
          |
CORE EXPERIENCE GATEWAY
  typed conversation · streaming · jobs · uploads · event stream
          |
UNIFIED MULTIMODAL MESSAGE + CONTEXT BUILDER
  text · image · video · audio · files · timestamps · provenance
          |
CORE CONTROL PLANE (the coordinator)
  intent/router · planner · execution graph · model registry
  resource scheduler · permissions · cancellation · retries
          |
  +----------------------+----------------------+----------------------+
  | COGNITIVE PLANE      | PERCEPTION PLANE     | CREATION PLANE       |
  | language/reasoning   | image/video/audio    | image/edit/video     |
  | tool selection       | OCR/ASR/vision       | conditioning/repair  |
  | verification         | temporal analysis    | temporal generation  |
  +----------------------+----------------------+----------------------+
          |                      |                       |
  +----------------------+----------------------+----------------------+
  | MEMORY & KNOWLEDGE   | EXECUTION FABRIC     | QUALITY / SAFETY     |
  | working/episodic      | CPU/GPU/accelerators | validators/evaluators|
  | semantic/procedural   | local/remote workers | policy/red-team      |
  | retrieval/provenance | cache/queues/storage | hard acceptance gates|
  +----------------------+----------------------+----------------------+
          |
ARTIFACT + EVIDENCE LEDGER
  outputs · source/model/dataset lineage · metrics · audit · retention
          |
RESPONSE / DOWNLOAD / NEXT ACTION
```

All planes communicate through versioned contracts. No model calls another model directly around the coordinator. A task may route through several specialist engines, but CORE owns the plan and verifies the result.

## 2. The complete component inventory

### A. Interface and identity boundary

Required components:
- Client adapters: web, mobile, desktop, CLI and programmatic API.
- API gateway: versioning, request validation, streaming, upload/download, rate limits.
- Identity/session: authentication, tenant and profile isolation, session expiry, revocation.
- Policy/consent: user permissions, data-use scope, retention and deletion.
- Job API: create/status/cancel/resume; idempotency keys and durable event stream.

Already present in repository: gateway, auth/session, profiles, job lifecycle, private asset storage and audit foundations.
Still required: production composition/entrypoint, hardened deployment, complete end-to-end auth and asset ownership checks, operational quotas and lifecycle tests.

### B. Unified multimodal input and output contract

One message format must represent ordered segments, not flatten everything into a prompt string:
- text: UTF-8 text, language hint, source and trust level;
- image: immutable asset ID, MIME, dimensions, colour profile, orientation and crop metadata;
- video: asset ID, duration, frame rate, timestamped frame references and audio track reference;
- audio: asset ID, sample rate, channels, duration, codec and transcript alignment;
- files: MIME, extracted text, page/slide/sheet boundaries and source locations;
- structured data: schema ID, validated JSON payload and provenance.

Every segment has tenant scope, creation time, content hash, source/provenance, sensitivity label and processor version. Media bytes are stored in the asset store; messages carry references, not giant base64 blobs. Preprocessors normalize orientation/colour, resize safely, sample frames and preserve timestamps. OCR/ASR outputs remain linked to the exact source region/time.

Missing build items: canonical typed envelope and schema versioning; image/video/audio/file preprocessors; frame sampler; OCR; ASR; optional TTS; document parsers; modality-specific token/patch packing; limits and adversarial-file handling.

### C. Cognitive / language plane ("the brain")

Required components:
1. Language model interface: tokenizer, chat template, context-window accounting, prefill/decode, sampling and constrained structured output.
2. Conversation manager: turn state, streaming, tool-result continuation, context compression and interruption.
3. Reasoning controller: task decomposition, plan generation, uncertainty tracking, evidence checks and stop conditions.
4. Tool system: typed tool schemas, parser, permission check, sandboxed execution, timeouts, output validation and audit.
5. Retrieval-augmented knowledge: parsers, chunking, lexical index, vector index, hybrid retrieval, deduplication, reranker, citations and freshness.
6. Grounding: claim-to-evidence links, source trust, contradiction detection and abstention when evidence is insufficient.
7. Model routing: task/capability/latency/memory/license-aware selection; no silent paid fallback.
8. Safety: prompt-injection isolation, untrusted-content boundaries, policy enforcement and output review.

Existing foundations: cognitive model/agent/planner, tokenizer/BPE, text encoder, belief/evidence structures, conversation persistence, semantic/episodic/temporal memory, text pretraining objective and serving interfaces.
Missing/unproven: a capable trained language checkpoint; validated tokenizer/checkpoint pairing; production inference runtime; robust multimodal chat template; streaming; tool-call grammar/parser and sandbox; complete retrieval/reranking; benchmarked reasoning and grounded answer quality. Existing native neural modules are not evidence of ChatGPT-level language ability.

### D. Memory and knowledge plane

Memory is separated by purpose and retention:
- Working memory: current task state, active plan, context budget, temporary observations.
- Episodic memory: dated events and conversation episodes, with source and access controls.
- Semantic memory: entities, relations, facts, confidence, conflicting versions and provenance.
- Procedural memory: verified workflows, tool procedures and constraints.
- User/profile memory: explicitly permitted preferences and stable facts, tenant-isolated.
- Identity/reference memory: protected face/character/reference assets and embeddings; never mixed into general retrieval.
- Temporal memory: event order, video frame/time alignment, state transitions and continuity.
- Model/experience memory: training examples and feedback, separated from personal memory.

Required storage building blocks: metadata database; blob/object store; lexical search; vector index; optional graph store; cache; migrations; backup/restore; retention/deletion worker. Retrieval must apply authorization before ranking, hybrid search, reranking, freshness and provenance filters. Memory writes require validation and deduplication; model guesses are not automatically promoted to facts.

Existing foundations: SQLite/PostgreSQL adapters, persistent/episodic/semantic/temporal stores, retrieval and consolidation interfaces.
Missing/unproven: unified retrieval orchestration, lexical+vector fusion, reranker, production indexing pipeline, tenant-scoped deletion/retention guarantees, backup/restore drills and retrieval benchmarks.

### E. Perception plane

Image understanding:
- decoder and metadata validation; orientation/colour normalization;
- visual encoder and high-resolution tiling/cropping;
- vision-language model for semantic interpretation;
- OCR and layout/document understanding;
- face detection/landmarks and identity comparison where authorized;
- object/region detection and segmentation;
- depth estimation, pose/body/hand landmarks;
- image quality, blur, exposure and artifact diagnostics.

Video understanding:
- timestamp-preserving decode; adaptive frame sampling and scene cuts;
- temporal visual encoder; tracking and identity association;
- action/motion understanding; camera-motion estimation;
- audio/video synchronization and transcript alignment;
- temporal summaries and evidence-linked frame retrieval.

Audio understanding:
- VAD, ASR, diarization where appropriate, language detection;
- audio event/speech features; timestamps and confidence;
- TTS and voice generation only through separately licensed/approved components.

Existing foundations: native vision/video encoder structures, visual tokenizers, RGB paths, pose/identity interfaces and multimodal alignment objectives.
Missing: compatible trained vision-language and specialist checkpoints; common preprocessing; OCR/ASR; timestamp-safe video path; reviewed model licenses; modality benchmarks. A text model or image encoder alone is not full multimodal understanding.

### F. Image generation and editing plane

Generation path:
1. Parse intent and build a typed generation specification.
2. Resolve prompt, negative constraints, reference assets and identity permissions.
3. Encode text and image references with compatible encoders.
4. Build structural controls: pose, depth, edges, masks, segmentation and camera/composition hints.
5. Allocate latent shape/resolution and memory plan.
6. Run trained image backbone (DiT/flow/diffusion family) with scheduler, guidance and deterministic seed.
7. Decode latents through the exact compatible VAE/decoder.
8. Run identity, anatomy, hand, geometry, texture, detail and prompt-adherence evaluators.
9. Repair only failing regions using masks/inpainting; preserve protected regions.
10. Upscale/detail pass only when measured quality improves; export and record full lineage.

Editing must explicitly separate: source scene/pose control, identity reference, editable mask, protected mask and permitted changes. The system must not silently reinterpret reference ordering or replace a subject identity.

Required components to acquire/review: compatible trained backbone; matching VAE; matching text encoder/tokenizer; image-reference encoder; face/identity encoder; pose estimator; segmentation model; depth estimator; edge/control branch; inpainting/local repair; upscaler; safety/quality evaluators. Every checkpoint needs hash, exact license, source, architecture revision, preprocessing and compatibility declaration.

Existing foundations: Flow-DiT, latent autoencoder, image generator, visual conditioning, masks/edit preservation, identity bank/evaluator, geometry and texture gates, adapters and checkpoint verification.
Missing/unproven: trained compatible weights for the full stack, robust identity/pose control weights, actual GPU worker and end-to-end image output quality. Randomly initialized Flow-DiT code is not an image generator users can rely on.

### G. Video generation plane

Video is not repeated independent image generation. It needs a temporal latent and motion model.

Required path:
1. Parse scene, subject, action, camera path, duration, frame rate and output resolution.
2. Encode text and reference image/video; preserve subject identity and scene state.
3. Encode/compress time and space into compatible spatiotemporal latents.
4. Condition on motion/camera/pose/depth and optional keyframes.
5. Generate temporally coherent latent chunks with overlap/context state.
6. Decode frames; preserve timestamps and frame ordering.
7. Evaluate identity drift, object persistence, motion smoothness, flicker, jitter, scene continuity and prompt adherence.
8. Repair/interpolate/upscale only when validated; mux audio; encode final container.
9. Record model hashes, settings, seed, frame metrics and source references.

Required components: trained video backbone; temporal VAE/codec; compatible text and visual encoders; image-to-video reference conditioning; motion/camera controls; chunk scheduler and temporal cache; frame decoder; interpolation/upscaling; audio mux; temporal quality evaluators. Define measured FPS, clip length, resolution, VRAM, latency and failure rate.

Existing foundations: VideoFlow-DiT, video generator/encoder interfaces, timeline, temporal evaluation and MP4 asset writing.
Missing/unproven: trained temporal weights and latent codec, reference/motion conditioning, real worker and temporal consistency at useful duration/resolution.

### H. Execution and compute fabric

CORE needs a backend-neutral compute layer:
- Hardware discovery: CPU model/cores, RAM, GPU vendor/model/VRAM, accelerator APIs, disk, OS, drivers and thermal/power state.
- Capability registry: backend, supported ops/dtypes, memory, model compatibility, health and measured throughput.
- Placement planner: choose local CPU/GPU or authorized remote worker based on capability, memory, queue, latency and policy.
- Graph executor: execute dependencies; stream intermediates; enforce budgets; cache by content+model+config hash; checkpoint/resume; cancellation; retries.
- Memory manager: reserve before load, transfer, offload, prefetch, eviction and cleanup; track actual allocations.
- Model runtime adapters: text LLM, vision-language, image diffusion/flow, video, audio and specialist CV.
- Scheduling: queue fairness, priorities, batching, concurrency limits, backpressure and deadlines.
- Worker protocol: mutual authentication, signed manifests, encrypted transport, capability negotiation, artifact transfer and revocation.
- Observability: per-stage timings, peak RAM/VRAM, tokens/sec, images/sec, frames/sec, queue wait, errors and cost/energy estimates.

Runtime engines are replaceable adapters, not CORE's brain. Candidate implementations to benchmark by hardware: llama.cpp/MLX for constrained local inference; vLLM or SGLang for compatible GPU server workloads; PyTorch/ONNX Runtime for specialist and custom graphs; optimized diffusion runtimes where compatible. Do not select one globally before hardware discovery and model compatibility tests.

Existing foundations: contracts, registry, resource planner, job queues, checkpoint loader, ExecutionGraph compiler and AdaptiveMemoryPlanner.
Missing: actual probes, real allocator/transfer layer, graph executor, persistent cache, prefetch/eviction, batching, multi-backend workers, remote node protocol, deployment composition and GPU node. The current graph is a planner/compiler, not an executor; adaptive memory is an admission decision, not a transfer engine.

### I. Data, acquisition and training plane

Before any production training:
- Dataset registry with origin, owner, license, permitted uses, consent, attribution, sensitivity, collection date and content hash.
- Ingestion: validation, malware scan, decoding, normalization, OCR/ASR, metadata extraction.
- Quality: corrupt/low-quality filtering, duplicate and near-duplicate detection, caption quality, identity leakage checks and safety labels.
- Splits: train/validation/test by source/entity/time to prevent leakage; immutable manifests.
- Curation: balanced coverage, language distribution, long-tail cases and hard negatives.
- Reproducibility: dataset manifest, code revision, environment lock, seeds, hyperparameters, hardware and run logs.
- Evaluation: held-out tests, baseline comparisons, ablations, robustness and regression suites.
- Promotion: signed checkpoint, hash, model card, license/provenance report, metrics and rollback path.

Training families are separate:
- language pretraining / continued pretraining / instruction tuning / preference alignment;
- vision-language alignment and specialist perception;
- image latent codec + image backbone + conditioning;
- temporal video codec + video backbone + motion conditioning;
- audio encoder/decoder and speech tasks;
- small evaluators/rerankers/classifiers.

Do not mix these into one vague "train CORE" job. Each has distinct architecture, data rights, compute and exit criteria. Existing training loops/objectives are scaffolding until trained artifacts and reproducible evaluation results exist.

### J. Safety, privacy and trust

- Authorization at every asset, memory, retrieval and worker boundary.
- Prompt injection treated as untrusted data; retrieved documents/media cannot override system policy.
- Tool allowlists, typed arguments, least privilege, sandbox, network/file restrictions and audit.
- Content safety before and after generation; specialist policies by modality.
- Secret management; no keys in clients, logs or model prompts.
- Data minimization, encryption, retention and deletion propagation across caches, indexes, backups and replicas.
- Signed model/data manifests; dependency and checkpoint scanning.
- Red-team tests for cross-tenant leakage, exfiltration, malicious files, tool abuse and identity/reference misuse.

### K. Product operations and reliability

- Reproducible install and pinned environment; optional extras per backend.
- Database migrations and schema compatibility checks.
- Worker lifecycle, health checks, liveness/readiness and graceful shutdown.
- Metrics, traces, structured logs and error budgets.
- Artifact integrity checks and object-store consistency.
- Backup/restore, disaster recovery and release rollback.
- CI: unit, integration, security, migration, type/lint and clean-install suites.
- End-to-end acceptance: user request -> authorized plan -> executed models -> validated artifact -> retrieval/download -> audit event.

## 3. Shared contracts (must be specified before integration)

1. `MultimodalMessage`: ordered typed segments, asset references, timestamps, tenant, provenance and sensitivity.
2. `ModelManifest`: architecture/revision, checkpoint hashes, component pairing, tokenizer/VAE, modalities, shapes, dtype/quantization, license, provenance, hardware requirements and benchmark.
3. `EngineCapability`: task, modalities, input/output schema, supported sizes, memory, device, throughput, license status and health.
4. `ExecutionNode`: typed inputs/outputs, dependencies, resource estimates, timeout, retry policy, cache policy, cancellation and resumable state.
5. `AssetRef`: immutable ID, hash, MIME, dimensions/duration, owner/tenant, access policy and retention.
6. `EvidenceRef`: source ID, exact location/time, quote/region, timestamp, trust, retrieval method and hash.
7. `EvaluationReport`: metric values, hard failures, test-set version, model/data hashes and reproducible run ID.
8. `TrainingRunManifest`: dataset manifests, code revision, environment, seed, hardware, hyperparameters, logs and resulting checkpoint hash.

No component may invent a field meaning or silently change units, colour space, coordinate frame, timestamps or tensor shape. Contract changes require versioning and compatibility tests.

## 4. Acquisition register — what must be obtained, not guessed

Acquire these categories only after interface requirements are frozen:
- **Software/runtime:** supported Python/PyTorch stack; CPU/GPU backend; model-serving engine(s); media decode/encode; OCR/ASR; vector and lexical retrieval; database/object store; sandbox; telemetry.
- **Model assets:** language checkpoint; VLM; image backbone + VAE + text encoder; identity/face encoder; pose/hand; segmentation; depth; OCR; ASR/TTS if needed; video backbone + temporal codec; reranker/evaluators.
- **Data rights:** text, image, video, audio and evaluation sets with explicit permitted use and provenance. Public availability is not proof of training rights.
- **Compute:** at least one measured development target and one target deployment profile; GPU/VRAM, RAM, disk, network and power budget recorded.
- **Operations:** domain/deployment target, secrets store, database, object storage, backups, monitoring and incident/rollback procedure.

Each candidate is scored for license/usage rights, architecture compatibility, quality, memory, throughput, portability, maintenance, security and reproducibility. A component that fails license or compatibility review is rejected, however impressive its demo.

## 5. Hardware-neutral design; hardware-specific selection later

No GPU model or dedicated machine is assumed. The first compute acquisition task is a hardware inventory and benchmark harness, not buying a GPU or selecting a model by popularity. CORE must support a minimum CPU/mock development path and pluggable accelerator workers. Remote compute is optional and must be explicitly authorized; no hidden paid endpoint or paid fallback.

## 6. Build gates — architecture first, training last

- **A0 — Contract freeze:** all contracts above versioned; dependency graph and threat model reviewed.
- **A1 — Acquisition complete:** candidate software, weights, datasets and compute reviewed; license/compatibility register complete; no unresolved critical dependency.
- **A2 — Infrastructure complete:** install, storage, migrations, auth, gateway, workers, scheduler, graph executor, memory manager, observability and sandbox operate end-to-end with mock engines.
- **A3 — Modality integration complete:** text, image, video, audio and file inputs flow through the envelope and asset system; specialist adapters pass contract tests.
- **A4 — Quality/safety complete:** evaluators, hard gates, red-team and provenance checks operate on synthetic fixtures and approved reference sets.
- **A5 — Training readiness:** data manifests, compute budget, reproducible recipes, baselines and held-out evaluations are approved.
- **A6 — Training and promotion:** train one model family at a time; compare to baseline; promote only if metrics and safety gates pass.
- **A7 — System acceptance:** full user-to-artifact tests across supported hardware profiles; benchmark and rollback proven.

No model-family training begins before A0–A5 are satisfied for that family. Small synthetic fixtures and integration smoke tests are allowed earlier; they are not production training.

## 7. Immediate engineering sequence

1. Correct the existing CI failures without weakening tests; restore a green baseline.
2. Freeze the shared contracts and component manifest schema.
3. Implement hardware discovery + capability registry + graph executor + real memory allocation/cache, with a CPU/mock backend first.
4. Complete production composition: gateway, durable job store, workers, storage, auth and observability.
5. Complete multimodal envelope and media preprocessing.
6. Integrate retrieval, tool sandbox and conversational serving adapter.
7. Integrate specialist perception and image/video adapters behind the same registry.
8. Run end-to-end contract and quality tests; only then enter training readiness.

## 8. Truth labels

Every component in code and status reports must be labelled one of:
- `SPECIFIED`: interface and acceptance tests defined;
- `IMPLEMENTED`: code exists and unit/integration tests pass;
- `INTEGRATED`: connected to the running system end-to-end;
- `ACQUIRED`: exact external dependency/checkpoint/data asset reviewed and pinned;
- `TRAINED`: checkpoint produced by a reproducible run;
- `BENCHMARKED`: measured against a named baseline and test set;
- `PRODUCTION`: deployed, monitored, secured and rollback-capable.

Never collapse these labels into "done".
