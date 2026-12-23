# 24K AI CORE — Master Construction Checklist

This file is the single active checklist. Completed work is checked once; obsolete repeated follow-ups are consolidated here. Work top-to-bottom. Do not reopen completed items unless source inspection finds a regression.

## A. Complete software application

### Application shell and deployment
- [x] Preserve the existing black/gold CORE UI and keep the repository separate from 24K AI STUDIO.
- [x] Add unified application composition for authenticated gateway, jobs, profiles, private assets, cognition and native worker.
- [x] Add ASGI entrypoint and strict deployment-provider contract.
- [x] Support checkpoint-free control-plane startup without pretending native inference is ready.
- [x] Add a PostgreSQL tenant-RLS profile repository for persistent user character profiles; trusted system templates remain code-owned and immutable through CRUD.
- [x] Add typed deployment-provider wiring for the PostgreSQL identity connection factory; the gateway constructs tenant-scoped reference/profile stores through its existing composition path.
- [x] Add a concrete environment provider with asymmetric OIDC/JWKS verification, PostgreSQL jobs/profiles/metadata/audit, private S3 storage, migration/RLS preflight, and optional PostgreSQL remote-worker scheduling with HMAC/replay protection and a separate BYPASSRLS outbox relay role.
- [x] Add bounded per-tenant cognitive system factory support across conversation, audio, learning, memory and tool APIs; the factory validates tenant binding and never reuses a system across tenant IDs.
- [x] Wire optional checksum-verified YuNet/AuraFace face extraction and rights-attested standardized ONNX whole-body pose extraction into canonical identity and body-geometry paths; fail closed on missing rights/model files or ambiguous multi-person inputs.
- [ ] Supply actual deployment secrets, apply migrations 0001–0039 and 0041–0042 (the repository now includes an explicit checksum-verified migration CLI; optional 0040 is enabled with `--include-pose-sequences`), apply the private-bucket template in `deploy/aws/private-assets` and run `deploy/postgres/bootstrap_roles.sql` as a database administrator and configure its passwords in the secret manager, then supply legally approved face/pose model files. Do not invent credentials or rights attestations.
- [x] Make `with_postgres_memory` default every cognitive store (associative, forecast, feedback, semantic, conversation, experience, provenance and verified episodes) to the supplied PostgreSQL connection factory; explicit SQLite paths remain an opt-in local-development fallback.
- [x] Add the built-in provider's PostgreSQL connection factory and bind it to the persistent application stores.
- [x] Add provider factories for the PostgreSQL learning-run ledger/stable worker ID, pgvector retriever bound to the encoder's exact reported fingerprint/dimension, and the audited Bubblewrap tool executor.
- [x] Implement trusted tenant cognitive source composition: `TrustedTenantCognitiveBuilder` and `CORE_TENANT_COGNITIVE_BUILDER=module:callable` load the approved checkpoint/tokenizer/ontology and compose tenant-scoped PostgreSQL stores. Add bounded provenance-aware dense/reranker training (`training/native_retrieval_runner.py`), held-out ranking evaluation (`training/native_retrieval_evaluation.py`) and atomic provenance-bound checkpoint save/load (`memory/native_retrieval_checkpoint.py`) with exact architecture/tokenizer binding, tensor/digest checks and trusted approval verification.
- [ ] Complete deployment injection for cognitive serving: supply approved cognitive checkpoint/tokenizer/ontology and trained/validated dense encoder and reranker; configure the operator runtime/tokenizer/ontology and trained retrieval factories through `CORE_COGNITIVE_DEPENDENCIES_FACTORY`; the first-party environment builder now supports optional PostgreSQL scope/approval, closed registry and audited Bubblewrap injection via `CORE_ENABLE_SAFE_TOOLS`. Configure the durable learning worker and schedule. Actual trained artifacts, signed operator approval and production injection remain external.

### Generate / Edit / Video and media lifecycle
- [x] Connect Generate/Edit/Video job contracts to the native worker operation map.
- [x] Validate canonical face/pose references at queue submission and pin the resolved immutable identity-profile version into the job payload so later profile changes cannot alter queued work.
- [x] Enforce queue guardrails: reject unserviceable queues and unsupported native model IDs.
- [x] Add lease-validated worker progress from actual sampler steps, with retry-attempt reset.
- [x] Persist job lifecycle, progress events and resource outbox state in SQLite/PostgreSQL adapters.
- [x] Recover expired/retryable jobs and atomically redispatch eligible resource-outbox work.
- [x] Add authenticated private job-result retrieval with owner/profile/asset checks.
- [x] Connect queue UI to job lifecycle, event polling, measured progress, private preview and download.
- [x] Add adaptive queue refresh, cleanup of preview object URLs, and actionable sanitized error guidance.
- [x] Preserve private gallery and audio/media surfaces in the existing UI.
- [x] Add environment-driven loading of the native image/video/VAE bundle with exact config matching, SHA-256/architecture/state-dict checks and optional mandatory Ed25519 signatures; compose the single-tenant worker only from a verified context and stable worker ID.
- [ ] Supply approved trained native image/video/VAE checkpoints, compatible inference dependencies and production GPU/worker capacity. Architecture and loaders are not trained models.
- [x] Add provider-side wiring for the checksum-verified face and rights-attested pose extractors.
- [x] Add private rights-attested MP4 pose-sequence ingestion, migration 0040, tenant/owner/profile validation at queue submission, Bubblewrap-isolated ffmpeg decoding and frame-aligned whole-body keypoint extraction; expose upload and selection in the existing Video UI.
- [ ] Supply the actual approved extractor weights and train/verify the native identity/pose projection checkpoint (architecture revision 2). A rights/provenance-aware training batch, supervised face/pose alignment objective, guarded optimizer step, bounded epoch runner with leakage rejection and held-out evaluator now exist in `training/native_reference.py`, `training/native_reference_runner.py`, and `training/native_reference_evaluation.py`. The environment provider can compose the conditioner only from a signed revision-2 checkpoint and operator-owned extractor/profile dependencies; deployment inference still requires the resulting verified checkpoint and extractor weights, loaded with the private temporal pose loader. Face/pose image conditioning and frame-aligned pose-sequence token injection are wired in source but are not runtime-ready without those artifacts.
- [ ] Complete live Generate/Edit/Video execution and result-flow acceptance after explicit user approval.

### Conversation, audio and operational status
- [x] Wire authenticated cognition turn through orchestrator, thought cycle, tenant-scoped memory, durable conversation and native generation.
- [x] Persist conversation history through configured PostgreSQL or SQLite fallback.
- [x] Expose authenticated tenant-scoped conversation history retrieval and restore the active conversation after page reload using tab-scoped session state.
- [x] Add authenticated tenant-scoped deletion for one selected working conversation and expose a clear-current-history control in the existing conversation UI.
- [x] Add a tenant-scoped conversation manager: durable PostgreSQL listing, bounded in-memory fallback, authenticated list endpoint, and UI resume controls for older conversations.
- [x] Connect rights-attested audio upload/normalization to cognitive orchestration and optional associative-memory ingestion.
- [x] Keep ASR explicitly checkpoint-gated and report untrained status honestly.
- [x] Add held-out CTC evaluation with corpus WER/CER, distinct training/evaluation dataset IDs, rights-attested records, deterministic report hashing and explicit operator thresholds; numeric pass does not replace human review or checkpoint approval.
- [x] Add checkpoint-gated WAV-to-transcript service and optional tenant/system-scoped service-factory injection into the authenticated audio-turn route; deployment must supply the factory and approved recognizer checkpoint.
- [x] Expose /health liveness separately from component readiness and list exact missing dependencies.
- [x] Display deployment mode, outbox state and each cognitive/storage/tool/checkpoint/conditioner/worker readiness item in the UI.
- [x] Add existing-surface controls for idempotent learning-cycle execution and recent run history without adding a separate app redesign.
- [ ] Supply a verified cognitive checkpoint plus matching tokenizer/ontology and confirm the model-serving runtime.
- [x] Add held-out native TTS acoustic evaluation for mel, duration, pitch and energy errors, distinct dataset IDs, deterministic report hashing, explicit objective thresholds and mandatory human review for a quality pass.
- [x] Add optional tenant/profile-scoped native speech synthesis factory injection to the authenticated WAV generation route; retain the static service only as an explicit single-tenant compatibility path.
- [ ] Configure approved ASR/TTS checkpoints and speech services; keep them native and optional until trained.
- [ ] Confirm full audio ingest, retrieval, transcription and speech-output paths after approval.
- [x] Feed the approved ASR transcript into the cognitive dialogue prompt when the caller provides no separate text message; preserve explicit caller text as the primary instruction and retain the original waveform as acoustic context.
- [x] Add context-safe long-document ingestion alongside the existing singular API: tenant/rights gate, bounded extraction, monotonic UTF-8 byte-based chunk sizing for byte-BPE, BOS/EOS context reservation, deterministic source-bound chunk IDs and a 4,096-chunk ceiling. Source-only; no tests or live ingestion.
- [x] Preflight multi-chunk document ingestion before persistence: require configured durable memory, validate active model context/vocabulary/initialized parameters, and check every chunk's token IDs and sequence length before the first write. Storage failures remain retryable and are not claimed atomic.
- [x] Harden the authenticated document upload lifecycle: early parsed-size rejection plus bounded read, finite metadata preflight, normalized provenance fields, multipart spool closure on every exit path, and thread-pool execution for synchronous extraction/encoding.
- [x] Validate multipart MIME and filename metadata, require exact parsed-size metadata types, and compare parsed size with actual bounded bytes before processing; filenames are never interpreted as paths.
- [x] Map document-memory runtime unavailability to HTTP 503 while guaranteeing one multipart cleanup path; reject unsafe DOCX ZIP member names, require core package parts, and CRC-check bounded archive members before XML extraction.

## B. Cognitive architecture integration

### Memory, retrieval and reasoning
- [x] Centralize user-facing cognitive tasks through the cognitive orchestrator.
- [x] Connect tenant/model-scoped semantic, episodic, evidence, associative and durable conversation memory paths.
- [x] Persist verified episodic events in an immutable PostgreSQL tenant/context ledger; restore scoped history on cognitive startup and before retrieval/consolidation.
- [x] Add rights-attested source ingestion and tenant-scoped durable provenance storage.
- [x] Add lexical BM25-style ranking and reciprocal-rank fusion across memory channels with epistemic/source metadata.
- [x] Frame evidence-supported semantic prompt context as JSON data with explicit untrusted-data handling; align query tokenization.
- [x] Add an explicit dense-retriever adapter contract, validate tenant-scoped rights-verified candidates, and fuse its channel into unified memory ranking without fabricating embeddings.
- [x] Connect native associative-memory similarity retrieval through the model's own multimodal memory encoder and the tenant-filtered PostgreSQL neural-memory repository; expose persistence readiness in the UI.
- [x] Add an append-only tenant/context/encoder-scoped PostgreSQL pgvector index with HNSW retrieval and rights-verified source chunk indexing; keep indexing idempotent across retries.
- [x] Add a provider helper that requires pgvector/migration 0039 and binds a supplied encoder only when its reported ID, fingerprint and dimension exactly match configuration.
- [ ] Train and promote the actual native dense text encoder. Source now includes rights/provenance-aware contrastive training, a `NativeDenseTextEncoder` inference adapter, tokenizer/vocabulary checks and SHA-256 checkpoint/promotion identities; actual trained weights, approved query/document pairs and independent held-out retrieval evidence remain external.
- [x] Add an optional reranker adapter with authenticated tenant/context binding, bounded candidate batches, complete-permutation validation and finite score checks; expose readiness in the UI.
- [ ] Train and promote the actual native memory reranker. Source now includes a native pair scorer, rights/provenance-aware relevance batches, supervised loss, guarded optimizer step and tenant/context-checked inference adapter; actual trained weights, independently judged relevance labels and evaluation evidence remain external.
- [x] Add source-aware bounded overlapping chunks with source hash, chunk index/count, character offsets and atomic tenant-scoped batch persistence.
- [x] Add an authenticated held-out retrieval evaluation harness reporting Precision@K, Recall@K, MRR and nDCG@K per query and as means.
- [ ] Build an independently judged tenant-safe benchmark and run lexical/dense/reranker comparisons after approval; add adversarial prompt-injection evaluation.
- [x] Bind the integrated cognitive runtime and newly promoted checkpoints to the exact native BPE tokenizer fingerprint; reject mismatches.
- [ ] Re-export any legacy checkpoint without tokenizer metadata and configure the matching checkpoint/tokenizer/ontology in the deployment provider.

### Safe tools
- [x] Add authenticated tool-execution route backed by closed server-side allowlist, tenant scopes and one-use explicit approval.
- [x] Bind one-use approvals to the SHA-256 digest of the exact canonical JSON arguments; migration 0042 revokes legacy approvals that were not argument-bound.
- [x] Bound raw/validated tool arguments (64 KiB default) and JSON-compatible handler results (256 KiB default).
- [x] Define a deployment-owned isolated execution contract with per-tool timeout, CPU, memory, filesystem and network budgets; fail closed for mutating/external tools when no boundary is configured.
- [x] Implement Linux Bubblewrap child-process isolation with namespace separation, deny-by-default network/workspace, cleared environment, read-only runtime/source mounts, dropped capabilities, CPU/address-space/FD/process limits, bounded JSON result and parent-enforced timeout.
- [ ] Provision Bubblewrap and user namespaces on the production worker host; exercise adversarial sandbox escapes and resource exhaustion only after approval.
- [x] Add an append-only PostgreSQL tenant-scoped audit ledger; persist started/denied/succeeded/failed phases with argument/result digests and sanitized reason codes.
- [x] Add `build_bubblewrap_postgres_tool_executor` to compose the isolated runner with the durable PostgreSQL tool audit sink.
- [ ] Complete deployment injection of the tenant-aware scope provider, argument-bound one-use approval verifier, operator-owned registry (`CORE_TOOL_REGISTRY_FACTORY=module:callable`) and audited executor into the configured cognitive runtime; provision migrations 0034, 0041 and 0042, then verify audit continuity after approval.
- [x] Add recursive finite-JSON input/output limits (depth, node count, key/string length and byte size), explicit result validators for mutating/external tools, and an `result_untrusted` marker on tool API output.
- [ ] Add adversarial prompt-injection/authorization/output validation evaluation before registering operational tools. No shell or arbitrary-code tool is allowed.

### Learning, calibration and controlled promotion
- [x] Keep candidate training isolated from active serving and require explicit promotion gates.
- [x] Connect verified outcomes, feedback records, forecast calibration and experience consolidation modules in the cognitive system.
- [x] Add one explicit cognitive learning-cycle entry point that reconciles leased verified observations, persists scoped experience consolidation, and optionally trains/evaluates/stages a candidate only with explicit corpus, train-split IDs and version; activation is opt-in.
- [x] Add a PostgreSQL tenant-scoped learning-run ledger with stable run IDs, atomic claims, expiring fenced leases, heartbeat renewal, retry/failure/success states and bounded operational history; expose the adapter through deployment composition and a run-once scheduler entry point.
- [x] Expose authenticated idempotent POST trigger and tenant/model-scoped GET status/history endpoints; require a deployment-owned learning worker ID and keep periodic scheduling deployment-owned.
- [x] Add a built-in provider helper that preflights migration 0036 and returns the PostgreSQL learning-run ledger plus stable `CORE_LEARNING_WORKER_ID`.
- [ ] Attach the run ledger to the tenant-compatible cognitive runtime and configure a bounded periodic schedule; the run-once adapter already renews fenced leases during long cycles.
- [ ] Ensure every training example has dataset rights/provenance and independent validation evidence.
- [x] Expose tenant-scoped candidate versions, baseline/candidate evaluation metrics, active version and immutable promotion history through the API and existing CORE UI.

## C. Native model training — only after the software application and cognitive wiring are closed

- [ ] Curate and validate licensed datasets for language, vision/identity/pose, image, video, audio/ASR and TTS.
- [ ] Train and evaluate the native language/cognitive model and its matching tokenizer/ontology.
- [ ] Train and evaluate vision, identity and pose encoders/conditioners.
- [ ] Train and evaluate native image generation/editing model plus VAE.
- [ ] Train and evaluate native video generation, temporal and motion-conditioning models.
- [ ] Train and evaluate native audio perception/ASR and speech synthesis models.
- [x] Add Ed25519 checkpoint-manifest signing and trusted-public-key verification across image/video/autoencoder loading; expose verified-signature readiness and a deployment gate that can require all three signatures.
- [ ] Produce signed manifests for actual trained checkpoints and verify their tokenizer, dataset provenance and quality gates.
- [ ] Integrate only approved checkpoints into the native inference bundle; never silently fall back to paid or remote APIs.

## D. Final acceptance — only with explicit user approval

- [ ] Run targeted unit/integration tests for repositories, recovery, cognitive memory, tool safety and media workers.
- [ ] Run UI/browser acceptance for conversation, memory search, Generate, Edit, Video, audio, gallery, progress, cancellation and private result delivery.
- [ ] Run multi-tenant isolation, authorization, privacy, rights/provenance and failure-recovery checks.
- [ ] Run CI, resolve failures and record evidence.
- [ ] Deploy and complete live acceptance only after the user approves.

## Current construction focus

Continue exclusively with section A until its remaining eight items are closed or explicitly identified as blocked by deployment-owned inputs. Do not start section B. The trusted tenant cognitive builder source contract is now present; actual environment secrets, migrations, approved model files, trained retrieval artifacts, tool policy, learning schedule and hardware remain deployment inputs. Do not run tests, CI or deployment until explicit approval. No tests, CI, merge or deployment have been run without explicit approval.

- [x] Align held-out reranker output validation with production adapter contract (exact candidate coverage and finite [0,1] scores).

- [x] Enforce native media output integrity and resource bounds: native video frame/FPS types and exact finite output tensor dimensions; aggregate frame-pixel budget before inference, even yuv420p dimensions, encoder FPS validation and configurable MP4 artifact-size ceiling; strict image dimension/resource-limit validation and configurable PNG artifact-size ceiling (128 MiB default) before private storage.


- [x] Bind the synchronized audio/video timeline to canonical multimodal messages: validate one-to-one track/segment ownership, audio asset references, exact video frame/timestamp correspondence and declared-duration bounds. Source contract only; live decoder synchronization remains unverified.
- [x] Harden the shared cognitive experience-ingestion boundary: validate finite consolidation metadata, positive support counts, boolean protection flags, model vocabulary/context declarations, initialized parameters, exact non-negative token IDs and attention-mask tensor shape before encoding or persistence.
- [x] Expose authenticated multipart document ingestion at `/v1/cognition/memory/documents` with a 100 MiB read cap, supported MIME allowlist, explicit rights/source/license inputs, tenant-scoped system resolution and deterministic retry identity.
- [x] Harden local text/PDF/DOCX extraction with content-signature checks, DOCX symlink/compression controls and linear-time extracted-text accounting; preflight long-document timestamp and scoring metadata before any memory writes.
