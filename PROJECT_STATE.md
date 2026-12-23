

## Final document-ingestion hardening (2026-12-23)
- Corrected the upload route's exception ordering so RuntimeError is translated to HTTP 503 before the single cleanup finally block; the multipart spool is closed exactly once on every exit path.
- DOCX ZIP entry names now reject NUL bytes and all backslashes in addition to absolute/traversal paths.
- DOCX packages must include both [Content_Types].xml and word/document.xml, and every bounded ZIP member is CRC-checked before document XML extraction.
- These checks strengthen malformed-package rejection; they do not make ingestion atomic or replace rights verification. No tests, CI, upload, inference or deployment were run.


## Document upload boundary hardening (2026-12-23)
- The authenticated document route now validates raw MIME metadata length/control characters, allowlisted normalized MIME, optional filename length/control characters, and the exact type/range of Starlette's parsed size before reading.
- It compares the bounded body length with parsed upload size when available and closes the multipart spool in a finally block on success, validation rejection, or processing failure.
- Filename metadata is validated but never used as a filesystem path. The parser still verifies PDF/DOCX signatures and applies extraction budgets. No tests, file uploads, memory writes, CI or deployment were run.
## Generation resource outbox input integrity (2026-12-21)
- The dispatcher now requires the exact persisted resource-request field set and validates field types before constructing a scheduler request. It rejects coercion of string/float limits and truthy non-boolean GPU flags.
- Dispatch batch/lease settings and clock values are bounded. Invalid envelopes enter the existing sanitized retry path.
- No tests, queue execution, database checks, CI or deployment were run.

## Generation worker boundary hardening (2026-12-21)
- Worker claims now validate identity, optional job ID, finite time and exact lease-duration type. Heartbeat and progress timestamps reject non-finite values.
- Backend result references are checked before completion and invalid references are converted into a non-retryable sanitized failure. This avoids an exception escaping after inference while the job remains leased.
- No tests, queue execution, database checks, CI or deployment were run.

## Safe-tool authorization adapter integrity (2026-12-21)
- `ToolAuthorization` now rejects non-boolean decision fields and unbounded/non-string reasons. Scope resolution accepts only a frozen set of bounded non-empty strings, and approval verification must return an exact boolean.
- This closes a trust-boundary ambiguity for custom injected authorization adapters; it does not provision scopes, approval services, audit storage or reviewed tools. No tests, CI or deployment were run.

## Native video host-memory bound (2026-12-21)
- MP4 encoding now converts one frame at a time and releases temporary CPU arrays after each append. The prior full-clip float32 conversion plus full-clip uint8 allocation has been removed.
- Explicit validation errors remain distinguishable from codec/runtime failures. This reduces encoder-side peak RAM but does not reduce the model's generated output tensor or establish production GPU capacity.
- No tests, codec execution, inference, CI or deployment run.

## Native image artifact bounds (2026-12-21)
- The native image adapter now validates integer dimensions and positive-integer resource limits, then enforces a configurable PNG byte ceiling (128 MiB default) before private artifact storage.
- The check uses the encoded buffer size without creating an additional copy. Trained image weights and live Generate/Edit acceptance remain external.
- No tests, inference, image encoding, CI or deployment were run.

## Native video resource and artifact bounds (2026-12-21)
- The video adapter now caps aggregate frame-pixels before inference, requires even dimensions for yuv420p, validates FPS at the encoder boundary and enforces a configurable MP4 artifact-size ceiling during encoding and before loading bytes into memory.
- Defaults are 67,108,864 total frame-pixels and 512 MiB encoded output. These guardrails do not provide trained checkpoints, GPU capacity or live acceptance.
- No tests, CI, inference, codec execution or deployment were run.

## Tenant cognitive deployment wiring (2026-12-21)
- Added a first-party environment builder for tenant-scoped cognitive composition. Operator factories provide runtime, tokenizer and ontology; CORE binds PostgreSQL memory, optional trained dense/reranker factories and optional audited Bubblewrap tool execution.
- Safe-tool wiring is available through `CORE_ENABLE_SAFE_TOOLS`, with server-side PostgreSQL grants/approvals and an operator-owned registry. Trained artifacts, actual factory implementations, migrations and sandbox host remain external.
- No tests or deployment were run.

## PostgreSQL migration SQL corrections (2026-12-21)
- Corrected the PL/pgSQL function delimiters in migrations 0002 and 0039. The original single-dollar delimiters were invalid PostgreSQL dollar-quoted strings and would block a clean schema installation.
- Corrections are source-only. The migration runner and database have not been executed.

## PostgreSQL role bootstrap template (2026-12-21)
- Added separate migration/runtime/outbox-relay/scheduler role definitions without passwords. Runtime grants are limited to forced-RLS tables, migration ledger access is excluded, relay access is restricted to the resource outbox and scheduler owns its schema.
- Database administrator execution and secret-manager password setup remain outstanding. No database changes were made.

## Private asset bucket infrastructure template (2026-12-21)
- Added Terraform source for a private AWS S3 bucket with public access blocked, enforced bucket ownership, versioning, server-side encryption, TLS-only access and deletion protection.
- The template is not deployed; cloud IAM role assignment and actual bucket creation remain operator actions. No Terraform apply was run.

## Speech checkpoint loading integrity (2026-12-21)
- ASR and TTS checkpoint loaders validate both paired module state dictionaries before mutating model weights: exact keys, dense tensor layout, matching shape/dtype and finite floating-point values.
- Checkpoint metadata rejects non-finite floats. This does not supply trained ASR/TTS weights, voice consent or runtime deployment. No tests or deployment were run.

## Native image output contract (2026-12-21)
- The native image adapter now checks tensor type, exact `[1,3,H,W]` output dimensions against the request, and finite pixel values before any quality evaluation or artifact write.
- Trained model weights and live Generate/Edit acceptance remain external/unverified. No tests, CI or deployment were run.

## PostgreSQL migration runner (2026-12-21)
- Added an explicit CLI that prints a plan without connecting by default and requires `--apply` plus deployment-supplied privileged migration credentials to change a database.
- Applies migrations in order under an advisory lock, records SHA-256 checksums atomically, rejects historical checksum drift and makes optional pose-sequence migration 0040 explicit.
- The runner has not been executed. Database migration, bucket provisioning, secret injection and role creation remain deployment actions.

## Native retrieval checkpoint lifecycle (2026-12-21)
- Added atomic checkpoint persistence for the native dense text encoder and optional independent reranker. Metadata binds tokenizer configuration, distinct train/evaluation dataset IDs, consent/provenance references, held-out evaluation-report digest, quality-gate result and explicit reranker presence.
- Restricted weights-only loading validates architecture, exact tensor keys/shapes/dtypes/finiteness and a combined state digest before trusted approval verification and strict model loading.
- This is a source lifecycle, not a trained or promoted model. Actual weights, independently judged held-out evidence, signed operator approval, approved dataset rights and tenant-bound provider injection remain external. No tests, CI, merge or deployment run.

## Signed native reference conditioner deployment composition (2026-12-20)
- Extended the revision-2 reference checkpoint loader to verify an operator-pinned Ed25519 manifest public key in addition to checkpoint SHA-256, architecture and exact config.
- Added an environment dependency factory contract for face/pose extractors, tenant-bound canonical identity reference loading, profile registry and optional temporal pose loader.
- Connected this path to the deployment composition root when the complete native image/video bundle is configured. The pre-existing custom conditioner provider remains supported and takes precedence.
- Updated the A checklist, module registry and training documentation. This is wiring only: no extractor files, trained projection checkpoint, private temporal loader configuration or real deployment secrets are supplied. No tests, CI, merge or deployment run.

## Native identity/pose evaluation source work (2026-12-20)
- Added held-out face/pose projection evaluation: cosine alignment for face and pose targets, pose-confidence coverage, distinct training/evaluation dataset IDs, deterministic report digest and explicit human-review gate.
- Exported and documented the evaluator. It does not replace temporal, cross-profile, demographic or adversarial acceptance and cannot promote a checkpoint.
- No trained checkpoint, extractor weights, rights-cleared dataset or production readiness is claimed. No tests, CI, merge or deployment run.

## Native speech evaluation source work (2026-12-20)
- ASR: added held-out CTC evaluation with corpus WER/CER, rights-attested records, distinct train/evaluation dataset IDs, deterministic SHA-256 report identity and operator-defined thresholds. Numeric thresholds do not replace human linguistic, privacy, bias or domain-coverage review.
- TTS: added held-out teacher-forced acoustic evaluation for mel, duration, pitch and energy errors. A quality pass requires both objective thresholds and explicit human review; this does not certify naturalness, intelligibility or speaker likeness.
- Both evaluators are source components only. No trained speech checkpoint, approved voice, evaluation corpus or production service is claimed. No tests, CI, merge or deployment run.

## Operator-owned safe tool registry composition (2026-12-20)
- Added the trusted environment setting `CORE_TOOL_REGISTRY_FACTORY=module:callable` and `build_environment_tool_registry`. It loads a non-empty closed registry from server-owned code, validates each returned spec, and rejects risky handlers that are not importable module-level functions. The environment executor factory can construct this registry when one is not supplied directly.
- Authorization preflight now fails closed unless migration 0042's argument-digest column exists alongside the 0041 permission/approval schema.
- The production registry remains an operator-owned input; no tools, permissions or approvals are auto-created. No tests, CI, merge or deployment run.

## Exact-argument tool approval hardening (2026-12-20)
- PostgreSQL approval issuance now requires the exact JSON arguments and stores their canonical SHA-256 digest. Verification recomputes and atomically matches the digest alongside tenant, principal, invocation ID, tool name, expiry and one-use consumption.
- Migration 0042 adds the digest constraint and revokes legacy approvals that lacked argument binding. Documentation and the A checklist now require migrations 0034, 0041 and 0042.
- This closes argument-substitution between approval and execution at source level. Remaining deployment work: apply migrations, provision Bubblewrap/user namespaces and DB grants, inject a reviewed closed registry plus trusted scope/approval provider, and perform security acceptance. No tests, CI, merge or deployment run.

## Latest A-track composition audit (2026-12-20)
- Confirmed the trusted tenant cognitive composition is already implemented in `src/core24k/cognition/tenant_builder.py` and loaded through `CORE_TENANT_COGNITIVE_BUILDER=module:callable` in `src/core24k/providers/environment.py`. It resolves the active approved checkpoint at construction, binds tokenizer fingerprint, builds tenant-scoped PostgreSQL stores, and accepts optional trained dense encoder, reranker and audited tool executor factories.
- Corrected the A checklist and module registry so this existing source work is not incorrectly listed as a missing builder. Remaining A work is the deployment-owned checkpoint/tokenizer/ontology, trained retrieval artifacts, production tool registry/approval provider, and durable learning worker/schedule.
- Existing environment builder also creates the durable PostgreSQL learning-run store when CORE_LEARNING_WORKER_ID is configured; the remaining dependency is an actual configured worker/schedule and its operational policy.
- No tests, CI, merge or deployment run.

## Latest native temporal pose conditioning integration (2026-12-20)
- Added revision-2 temporal pose-sequence projection to the native reference model. Each frame produces confidence-weighted motion summary tokens with deterministic temporal position encoding; output is bounded to 256 tokens and validated for finite normalized keypoints.
- LoadedNativeReferenceConditioner can now call the existing private, tenant/profile-bound PrivateVideoPoseSequenceLoader and return native context tokens. NativeVideoBackend appends those tokens to the prompt context before video sampling and fails closed if the provider, profile scope, or token contract is missing.
- This is source integration only. The revision-2 identity/pose projection checkpoint must be trained, approved and loaded; approved extractor weights, worker hardware and live acceptance remain external. No tests, CI, merge or deployment run.
- Commits: 73a5049de1b191e36fe50edda7879a6a29ddfaa4, 156bf1c97d82a36b2f24432dc99f9aa1bf689d5b.

## Latest conversation manager integration (2026-12-19)
- Added tenant-authorized conversation listing in the cognitive system. PostgreSQL summaries are grouped and filtered by the authenticated tenant; no-store mode lists only that tenant's bounded in-memory conversations.
- Added authenticated `GET /v1/cognition/conversations` and a Conversation History panel in the existing UI. Users can refresh the list and resume a prior conversation; the existing history endpoint reloads its turns.
- The list returns only conversation ID, update time, turn count and a 240-character last-message preview. This is working-context navigation, not a claim of model readiness or training.
- Commits: `212612fe22bcc40e25321b66d5c54c72d25c218a`, `1fc4fc25f82bdeb42458165504f4139c6fb9a7d0`, `f75d8e9b281d3d2d15d27e8f913ab0454541b213`, `7ffeb4c48aa8bbd5c4d072a85dbe6f61f9758470`, `fcf48c5475442dddf282b6e9e435fec825789166`.
- No tests, CI, merge or deployment run.

## Latest conversation lifecycle completion (2026-12-19)
- Added authenticated `DELETE /v1/cognition/conversations/{conversation_id}`; it delegates to the existing cognitive system clear method under the verified tenant context, which removes only that tenant's bounded working conversation from local and configured durable stores.
- Added a clear-current-history control to the existing UI. It preserves the active conversation ID so the user can continue with a fresh context.
- This is working-context deletion only; it does not delete verified semantic knowledge, episodic evidence, source assets or other conversations.
- Commits: `d704fd818ba02b530038ce74c7c748e0b9ec5388`, `1b2bbf9a2ca0c1a775a67c87fd6be25cc4bd3506`.
- No tests, CI, merge or deployment run.

## Latest conversation restoration integration (2026-12-19)
- Added bounded `NativeCognitiveSystem.conversation_history` retrieval under authenticated tenant authorization; durable reads use the existing tenant-scoped conversation store.
- Added authenticated `GET /v1/cognition/conversations/{conversation_id}` with an explicit response allow-list (role, content, timestamp).
- CORE UI restores the active conversation after reload using tab-scoped session state; conversation content is reloaded from the API and bearer credentials remain memory-only.
- This closes the missing UI-to-persistence restore path. It does not provide a conversation browser/list or change model readiness.
- Commits: `d3c811df6b1cc4763f231a61bfa97ac35d2b60fb`, `c6c4c0d4be6ae3c849db6bc9d169f655a388ce92`, `ee6c6fddc698dac00b4261a1bb086783f21e9866`.
- No tests, CI, merge or deployment run.

## Latest safe-tool adversarial payload controls (2026-12-19)
- `ToolExecutor` now rejects non-JSON/cyclic/aliased payloads, limits nesting depth, node count, key/string length and total bytes, and requires explicit output validators for mutating/external tools. `ToolExecutionResult` and the API response mark tool output as untrusted evidence. This does not replace prompt-injection review or a tenant-aware registry/approval provider.
- No tests, CI, or deployment run.

## Latest private temporal pose-sequence pipeline (2026-12-19)
- Added `AssetKind.POSE_SEQUENCE`, rights-attested private MP4 upload, audit provenance and PostgreSQL migration 0040. The gateway exposes a profile-scoped upload endpoint and validates tenant, owner, profile and asset kind at queued job submission.
- Added `PrivateVideoPoseSequenceLoader`: reads only through the private asset service, restricts ffmpeg to local file/pipe protocols, bounds input size/duration/frame count/output size/time, runs the configured ONNX pose runtime on sampled frames, rejects ambiguous people and returns finite frame-aligned `[1,T,K,3]` keypoints. The existing Video UI now supports upload and selecting the pose-sequence asset ID.
- The built-in provider wires the loader when rights-attested pose weights are configured. Actual pose weights, trained native identity projection checkpoint and live native reference-conditioner acceptance remain external. No tests, CI, or deployment run.

## Latest native bundle deployment integration (2026-12-19)
- The built-in provider can now load a real native image/video/VAE bundle from operator-supplied paths and exact JSON configs, verify SHA-256/architecture/strict state dictionaries, enforce the trusted Ed25519 public key, and compose a native worker only with a valid tenant-bound worker context, configured cognitive builder and stable worker ID.
- Added an optional native reference-conditioner provider hook receiving the verified bundle, tenant worker context, private assets and configured face/pose extractors. It does not invent the trained projection weights; without that hook, reference-conditioned native generation remains unavailable.
- No trained checkpoints, worker credentials or hardware are included. No tests, CI, or deployment run.

## Latest per-tenant cognitive gateway integration (2026-12-19)
- Added `TenantCognitiveSystemFactory`: a bounded LRU cache keyed by verified tenant ID. It validates each built system's runtime tenant, stable model identity and authorization boundary; it never shares one tenant's system with another tenant.
- The gateway's conversation, audio, learning-cycle, memory-ingest/search and tool routes now resolve the cognitive system from the authenticated `PrincipalContext`. `/health` can report factory and cached-tenant readiness without exposing tenant data. Deployment dependencies and the native composition path accept the optional factory while preserving the native worker's explicit single-tenant context.
- The built-in provider accepts `CORE_TENANT_COGNITIVE_BUILDER` and optionally attaches the PostgreSQL learning-run ledger/stable worker ID. The trusted builder must supply actual model/checkpoint/tokenizer/ontology and per-tenant stores; no model is fabricated. No tests, CI, or deployment run.

## Latest cognitive provider helper integration (2026-12-19)
- Added `build_environment_learning_run_store`, which preflights migration 0036 and returns the tenant-scoped PostgreSQL learning-run ledger plus a stable configured worker ID.
- Added `build_environment_dense_retriever`, which requires pgvector/migration 0039 and rejects an encoder unless its reported ID, SHA-256 fingerprint and dimension exactly match deployment settings.
- Added `build_environment_tool_executor`, which preflights migration 0034 and composes the durable audit store with the Bubblewrap boundary. These are integration factories only: no trained encoder/reranker, cognitive model, tenant-compatible cognitive runtime, tool registry, scope provider or approval verifier is fabricated.
- No tests, CI, or deployment run.

## Latest isolated safe-tool process runner (2026-12-19)
- Added `BubblewrapToolExecutionBoundary` and a restricted child entrypoint. Risky server-registered module-level handlers run in Linux user/PID/UTS/IPC namespaces, with network and writable workspace denied by default, cleared environment, read-only runtime/source mounts, dropped capabilities, CPU/address-space/FD/process limits, bounded JSON result and parent-enforced timeout. Bound methods, closures and client-selected code are rejected.
- Added `build_bubblewrap_postgres_tool_executor` to compose the boundary with the existing durable tenant-scoped PostgreSQL audit ledger. Production host provisioning, migration 0034, tool registry/scope/approval provider injection and adversarial escape/resource-exhaustion review remain open. No tests, CI, or deployment run.

## Latest concrete production provider and identity runtime wiring (2026-12-19)
- Added `core24k.providers.environment`: asymmetric OIDC/JWKS JWT verification with strict issuer/audience/expiry checks; PostgreSQL job/profile/asset metadata/audit composition; private S3 storage; migration/table and non-BYPASSRLS application-role preflight; S3 Block Public Access preflight; optional PostgreSQL remote-worker scheduler with per-worker base64 HMAC secrets, database nonce replay protection, and a distinct BYPASSRLS outbox relay role. `/health` and the existing UI now expose persistent job/profile/private storage, identity DB, outbox DB, remote scheduler, and extractor readiness.
- Gateway identity validation now separates durable identity reference/profile stores from optional inference extractors. The built-in provider can load checksum-verified YuNet/AuraFace face extraction and a rights-attested standardized ONNX pose runtime; a COCO body-landmark adapter feeds canonical body-geometry evaluation. No model files or rights claims were fabricated.
- Remaining external blockers: real secrets and infrastructure; migrations 0001–0039; legally approved face/pose model files; cognitive model/runtime and per-tenant serving architecture; dense encoder/reranker; sandbox; native image/video/VAE/identity checkpoints; temporal pose loader; GPU workers. No tests, CI, or deployment run.

## Latest signed-checkpoint deployment gate (2026-12-19)
- Added `CoreDeploymentDependencies.require_signed_checkpoint_manifests`. When enabled, deployment startup refuses a native model bundle unless image, video and autoencoder manifests were all verified against the trusted Ed25519 key during loading. The default remains false for local development; production providers must explicitly enable it. No tests, CI, or deployment run.

## Latest checkpoint signature readiness reporting (2026-12-19)
- Loaded checkpoint records now retain whether their manifest signature was verified. The gateway health contract and UI expose `native_checkpoint_signatures_verified`, requiring all image/video/autoencoder manifests to validate against the configured trusted public key. Unsigned local-development checkpoints remain distinguishable from production-verified artifacts. No tests, CI, or deployment run.

## Latest Ed25519 checkpoint-manifest support (2026-12-19)
- Added canonical JSON Ed25519 signing for checkpoint manifests and optional trusted-public-key verification in the native image/video/VAE loader. When a public key is configured, all manifests must carry a valid signature; signed manifests without a trusted key are rejected. The loader still verifies checkpoint SHA-256, architecture, config and strict tensor state. Actual trained artifacts, signing keys and production public-key configuration remain external. No tests, CI, or deployment run.

## Latest unified PostgreSQL cognitive-store defaults (2026-12-19)
- `NativeCognitiveSystem.with_postgres_memory` now uses its required PostgreSQL connection factory for forecast calibration, feedback, semantic memory, conversation, experience consolidation, provenance and verified episodes by default. Separate SQLite paths explicitly opt into the local-development fallback rather than silently selecting it. Associative neural memory already uses the same PostgreSQL factory. The deployment provider can therefore configure the complete cognitive persistence layer with one migrated connection factory. No tests, CI, or deployment run.

## Latest PostgreSQL migration manifest (2026-12-19)
- Added `migrations/postgres/README.md` documenting strict numeric migration order, optional module prerequisites through 0039, pgvector requirement and separation of schema/runtime roles. Deployment docs now point to the manifest. No tests, CI, or deployment run.

## Latest degraded-readiness UI correction (2026-12-19)
- The UI no longer exits its health handler on a degraded-but-live gateway response. It now renders every readiness component and keeps the gateway badge in the degraded state, so worker/outbox and model/storage blockers remain visible during partial outages. No tests, CI, or deployment run.

## Latest PostgreSQL dense-memory index integration (2026-12-19)
- Added `PostgresDenseMemoryRetriever` backed by pgvector/HNSW, tenant/context and encoder-fingerprint filters, normalized embedding validation, rights/provenance checks, immutable rows and idempotent source indexing. Rights-attested source chunks now flow into the dense index when the configured retriever exposes `index_records`; provenance batch persistence is idempotent so an indexing retry cannot duplicate source records. Migration 0039 is required and the trained embedding encoder remains deployment-supplied. No tests, CI, or deployment run.

## Latest candidate and promotion reporting integration (2026-12-19)
- Added authenticated `/v1/cognition/learning/status` reporting for the active version, approved candidate versions, baseline/candidate evaluation metrics and immutable activation/rollback history. The existing Learning operations panel now renders candidate metrics and promotion events using text-only DOM nodes. This is reporting only; candidate training and activation remain separately gated. No tests, CI, or deployment run.

## Latest learning operations UI integration (2026-12-19)
- Added a compact Learning operations panel to the existing black/gold cognitive console. It generates an idempotent run ID, triggers the authenticated non-training cycle, and renders bounded recent run history using text-only DOM nodes. It does not expose model training or activation controls. No tests, CI, or deployment run.

## Latest typed identity-store deployment wiring (2026-12-19)
- `CoreDeploymentDependencies` now accepts an identity PostgreSQL connection factory as a typed field and merges it into the gateway composition options, which construct the tenant-scoped PostgreSQL identity reference bank and canonical profile registry. The existing gateway still requires configured private assets and verified face/pose extractors before enabling the full identity generation path. No tests, CI, or deployment run.

## Latest learning-run history API (2026-12-19)
- Added bounded PostgreSQL run-history listing for the exact authenticated tenant/model context and exposed `GET /v1/cognition/learning/runs` alongside the existing trigger and per-run status endpoints. History returns sanitized bounded summaries, lease ownership and timestamps without exception payloads. No tests, CI, or deployment run.

## Latest authenticated learning-cycle operations API (2026-12-19)
- Added authenticated POST `/v1/cognition/learning/runs/{run_id}` and GET status routes. The trigger derives tenant/model context from the verified session and configured cognitive runtime, uses the durable idempotency ledger, and never accepts a corpus or implicit candidate activation. Deployment must inject both the run store and a stable worker ID. No tests, CI, or deployment run.

## Latest associative-memory readiness and retrieval reconciliation (2026-12-19)
- Confirmed the native cognitive generation path already encodes the current multimodal context with the active model and retrieves tenant-filtered PostgreSQL associative key/value memories for model conditioning. Added explicit `/health` and UI readiness for this persistent associative-memory path, separate from the optional text dense-retrieval encoder/vector index. No tests, CI, or deployment run.

## Latest validated memory reranker integration (2026-12-19)
- Unified retrieval now accepts an optional deployment-provided reranker over a bounded top candidate set. It requires authenticated tenant/context binding, scores every supplied candidate exactly once, rejects duplicate/out-of-range indices and non-finite/out-of-range scores, and blends the reranker with the existing evidence-aware hybrid rank. Readiness is visible in the existing UI. A trained/validated reranker provider is still absent. No tests, CI, or deployment run.

## Latest queued identity-version pinning (2026-12-19)
- The authenticated queue submission path now resolves the selected canonical identity profile and writes its exact immutable version into the queued job payload after validating tenant ownership, reference role, rights provenance, private asset kind and profile ownership. A profile update after enqueue can no longer silently change the identity version used by that job. Native checkpoints/extractors remain separate runtime blockers. No tests, CI, or deployment run.

## Latest durable character profile integration (2026-12-19)
- Added `PostgresProfileRepository` with forced tenant RLS, ownership checks on every operation, immutable system-template handling, and tenant-local public/private visibility. Migration 0038 creates the persistent profile table. The adapter implements the existing `ProfileRepository` contract and can be injected by the deployment provider; actual DB configuration and provider wiring remain deployment-owned. No tests, CI, or deployment run.

## Latest durable verified episodic memory integration (2026-12-19)
- Added PostgreSQL append-only verified episode storage keyed by tenant and exact model context, with RLS, immutable rows, canonical payload digests and idempotent replay checks. The integrated cognitive system now persists verified events before learning, restores scoped episodes at startup and before retrieval/consolidation, and preserves ordinary unverified episodes as non-durable/non-promoted context. Migration 0037 is required. No tests, CI, or deployment run.

## Latest durable learning scheduler integration (2026-12-19)
- Added a tenant-scoped PostgreSQL learning-run ledger with idempotent `(tenant, model, context, run_id)` identities, atomic claims, expiring fencing-token leases, heartbeat renewal, retry/success/failure transitions and bounded JSON run summaries. `run_learning_cycle_once` invokes the existing explicit learning cycle without implicitly training or activating a candidate. The deployment provider can inject the store into both native and control-plane app state.
- Migration 0036 is required. A deployment scheduler still must call the runner, renew leases while long cycles run, and expose candidate evaluation/promotion reporting. No tests, CI, or deployment run.

## Latest retrieval evaluation capability (2026-12-19)
- Added an authenticated held-out evaluation harness for unified retrieval reporting Precision@K, Recall@K, MRR and nDCG@K. It requires independently judged relevant IDs and exact tenant/context scope; no judgments or embeddings are fabricated.
- Independent benchmark execution and adversarial prompt-injection evaluation remain open. No tests, CI, or deployment run.

## Latest safe-tool resource contract (2026-12-19)
- The isolated execution boundary now receives per-tool timeout, CPU, memory, filesystem and network budgets. Network and filesystem are denied by default; the actual deployment-owned sandbox must enforce these settings. No tests, CI, or deployment run.

## Latest worker health reporting fix (2026-12-19)
- `/health` preserves an HTTP liveness response while reporting a configured but stopped worker/outbox as degraded readiness. The UI now lists the resource outbox worker separately, so a worker crash no longer hides all diagnostic detail behind a generic unavailable panel. No tests, CI, or deployment run.

## Latest learning readiness visibility (2026-12-19)
- The readiness panel now exposes observation reconciliation, forecast calibration, the unified learning trigger and controlled candidate-training availability. It reports configuration only; durable scheduling, run history and trained checkpoints remain separate blockers. No tests, CI, or deployment run.

## Latest unified learning lifecycle entry point (2026-12-19)
- `run_learning_cycle` now coordinates leased observation reconciliation, scoped durable experience consolidation and optional controlled candidate training/staging. Training cannot start without an explicit corpus, train-split example IDs and candidate version; activation is opt-in. It does not automatically treat conversation as training data.
- A durable deployment scheduler, idempotent run IDs, operational history and promotion reporting remain open. No tests, CI, or deployment run.

## Source chunk identity hardening (2026-12-19)
- Deterministic chunk IDs include the full source-document digest, preventing a repeated local fragment from colliding across different revisions of the same source/license/provenance. Commit: fa9882f43e31aa54873e76db6287172ca6258293.

## Latest provenance storage hardening (2026-12-19)
- PostgreSQL source memory now has forced tenant RLS and an immutable trigger; migration 0035 creates the table and applies both protections. The adapter initializes the same policy/trigger and atomically persists chunk batches under the authenticated tenant setting.
- Production deployment must apply migrations 0034 and 0035 and use a least-privilege database role. No tests, CI, or deployment run.

## Latest source-aware memory ingestion (2026-12-19)
- Authenticated source ingestion now creates bounded overlapping chunks with deterministic tenant-bound IDs, source digest, chunk sequence metadata and original character offsets. PostgreSQL persists a full chunk batch atomically; the API returns all generated chunk IDs.
- This closes bounded source chunking and atomic persistence at the source-code layer. Dense model/vector indexing, retrieval evaluation and adversarial prompt-injection evaluation remain open. No tests, CI, or deployment run.

## Dense retrieval scope validation (2026-12-19)
- The dense candidate contract now includes explicit tenant and exact context-reference fields, and unified memory rejects cross-tenant/cross-context results before ranking. This supplements the adapter's own tenant-filtered vector query. Commit: ad8f7a887164a72ec8a39babdcf6127e378e679b. No tests, CI, or deployment run.

## Latest gateway memory-search route fix (2026-12-19)
- Corrected the misplaced indentation of the cognitive memory-search route decorator so it registers at the gateway level rather than inside the source-ingestion handler. No tests, CI, or deployment run. Commit: b6161cb27976dc76ddbb6fcfa0fc98195de1f491.

## Latest durable tool audit integration (2026-12-19)
- PostgreSQL migration 0034 and PostgresToolAuditStore provide tenant-scoped append-only tool audit storage with immutable events. ToolExecutor now requires an audit sink before any invocation; valid invocations write started and terminal events, and authorization/argument-validation denials are recorded. Stored audit payloads are hashes and sanitized reason codes only.
- The deployment builder wires the PostgreSQL sink into ToolExecutor. `/health` and the UI expose audit-store configuration. The actual isolated execution boundary and production provider configuration remain open. No tests, CI, or deployment run.

## Latest dense retrieval integration (2026-12-19)
- Unified memory now has an explicit trained-dense-retriever injection contract. Candidate records are bounded by requested result count, validated for rights and finite similarity, tenant/context scoped by the adapter contract, and fused as a distinct channel with lexical/evidence/episode channels. Their content remains an unverified source claim, not established fact.
- Cognitive composition exposes the optional adapter; gateway readiness and the existing UI display whether it is configured. A trained embedding model/vector index is still absent and is not simulated by lexical retrieval. No tests, CI, or deployment run.

## Tokenizer fingerprint input validation (2026-12-19)
- Candidate staging uses the runtime-bound tokenizer fingerprint only when the caller omits the argument; an explicitly empty/invalid value is no longer treated as omission. Commit: `00bf7737b6b3a0c3d6824b643c8ee24700512edc`.

## Latest cognitive tokenizer compatibility contract (2026-12-19)
- The native BPE tokenizer has a stable SHA-256 fingerprint covering its exact token mapping. The integrated cognitive system binds the lifecycle runtime to this fingerprint, and promoted checkpoints persist it; checkpoint loaders reject mismatches when a fingerprint is expected.
- This closes the unsafe assumption that equal vocabulary sizes imply identical token IDs. Legacy checkpoints without the fingerprint require an explicit compatibility migration/re-export before use with the bound integrated runtime. No tests, CI, or deployment run.

## Latest gateway route reconciliation (2026-12-19)
- Removed a duplicate POST registration for the cognitive tool endpoint. The remaining handler delegates through the canonical orchestrator and fails clearly if it is unavailable.
- Static source change only; no runtime validation, tests, CI, or deployment. Commit: `0fb6928e1d16db58422e6416890ba69e5b407740`.

## Latest safe-tool isolation gate (2026-12-19)
- Mutating/external tool handlers now require an injected deployment-owned ToolExecutionBoundary; without it, execution is rejected even when a valid approval exists. Tool specs carry a bounded timeout (5s default, 300s maximum) for the boundary to enforce.
- This is a fail-closed contract, not an actual sandbox runner. Durable audit logging and a concrete isolated executor remain blockers. Commit: `f5893c992d6fef23d8b544c9c178fbdbe0126663`. No tests, CI, or deployment run.

## Checklist reconciliation (2026-12-19)
- NEXT_STEPS is now one consolidated master checklist. Completed queue/progress/result/recovery/readiness items are no longer repeated as open work; deployment dependencies, trained checkpoints, dense retrieval, safe-tool isolation/audit, and durable learning-loop integration remain open.
- This is documentation reconciliation only; no tests, CI, or deployment run.

## Latest readiness refresh (2026-12-19)
- The readiness panel now refreshes `/health` on the existing adaptive queue loop (4 seconds while jobs are active, 20 seconds while idle), keeping worker and dependency state current without a page reload.
- Commit: `4a9b8b97bd2df04747232b16221aeeb64f977a4c`. No tests, CI, or deployment run.

## Latest safe-tool execution hardening (2026-12-19)
- The closed allowlist executor now bounds raw and validated argument payloads to 64 KiB and result payloads to 256 KiB by default, using finite JSON-compatible values only. Limits are configurable at executor construction.
- Execution remains synchronous and deployment handlers remain responsible for their own isolation. Timeouts, sandbox/process isolation, and durable audit logging remain open; no tools are auto-registered.
- Commit: `f6d340e23c027b059d42160092b4d6501dba30f8`. No tests, CI, or deployment run.

## Latest cognitive retrieval hardening (2026-12-19)
- Evidence-supported semantic facts passed into native generation are now encoded as JSON data with an explicit instruction that retrieved values are untrusted reference data, not instructions. Query matching shares the Unicode-aware tokenization pattern used by unified retrieval.
- This narrows prompt-injection exposure from stored concept labels; it is not a complete prompt-injection solution. Dense embeddings, trained reranking and retrieval evaluation remain open.
- Commits: `f9e0412b963dddecd7b29e3befc93ea579289724`, `30d3fffe2fb7cf90d0def950ab7ff5c7e6a8b2f7`. No tests, CI, or deployment run.

## Latest UI integration — detailed runtime readiness (2026-12-19)
- The existing CORE UI now includes a System readiness panel driven by `/health`, with deployment mode, resource-outbox state, and each reported cognitive, persistence, tool, native checkpoint, reference-conditioner, and worker dependency.
- Missing components are named explicitly; the panel states that configuration readiness is not proof of live inference or trained model quality.
- Existing interface layout and Generate/Edit/Video/cognition/gallery flows remain intact. Commit: `e3651dfbf6283478543e86265e1d13b49c2054f8`.
- No tests, CI, or deployment run.

# 24K AI CORE — Project State

Last updated: 2026-12-19
Branch: `build/multimodal-media-ingestion`
Latest source integration: unified learning-cycle trigger, held-out retrieval metrics, tenant/context-bound dense retrieval contract, atomic source chunk ingestion, PostgreSQL provenance RLS/immutability, durable tool audit ledger with sandbox resource budgets, exact tokenizer/checkpoint binding, and detailed liveness/readiness UI. See dated entries below and the consolidated NEXT_STEPS.md checklist.

## Mission and hard boundaries
- Build the complete independent 24K AI CORE application, not only the cognitive kernel.
- CORE remains separate from 24K AI STUDIO. Never edit Studio from this project.
- No mandatory paid APIs and no paid/remote fallback.
- Preserve the existing black/gold gateway UI; improve code and wiring without redesign.
- Do not run tests, CI, merge, or deploy until the user explicitly approves.
- Never describe architecture-only modules as trained or operational models.

## Current reality
The repository contains substantial cognitive, storage, identity, media, editing, video, job, worker, evaluation, and gateway code. The new `src/core24k/application.py` composes the authenticated gateway and native Generate/Edit/Video worker around the same job repository, private asset service, profile repository, and cognitive system. `src/core24k/deployment.py` now loads a deployment-owned dependency provider from `CORE_DEPLOYMENT_PROVIDER`, validates its return type, and creates the unified app. `src/core24k/asgi.py` is the Uvicorn entrypoint. The provider contract is documented in `docs/DEPLOYMENT_COMPOSITION.md`. The native reference-conditioner dependency is now threaded from the application composition root through the worker and model bundle into both native backends.

This is source-level integration only. No tests were run for these changes. No model training, deployment, or live inference was performed.

## Progress bars — definition
1. **Software application construction** is complete only when all user-facing flows (conversation, memory/search, safe tools, Generate, Edit, Video, audio, private gallery, persistence, orchestration, worker execution, and failure/status reporting) are wired end-to-end through the application composition and their runtime dependencies are accounted for.
2. **Cognitive architecture integration** is complete only when the cognition modules are connected into one runtime and their memory, retrieval, reasoning, feedback, calibration, and controlled-learning paths have explicit persistence and execution wiring.
3. Trained weights, datasets, model quality, and production deployment are separate from the first two bars and are not counted as complete merely because model classes or training scaffolds exist.

Do not assign a new percentage unless the corresponding module registry has been reconciled against source code and dependency wiring. Percentages are estimates, not test results.

## Latest implementation
- `src/core24k/application.py`: unified single-tenant app composition root. Gateway and worker share the exact same job repository, profile repository, private asset service, and cognitive system. The factory requires a verified `NativeModelBundle` and authenticated tenant context. The native reference conditioner can now be supplied at this root.
- `src/core24k/jobs/application.py`: builds the worker application and passes the optional trained reference conditioner into the native model bundle.
- `src/core24k/jobs/native_bundle.py`: passes the optional reference conditioner into native image and video backends.
- Precision Edit source/mask loading, rights/provenance checks, profile/dimension validation, and protected-pixel compositing were integrated earlier.
- UI already exposes Generate/Edit/Video, cognition/audio surfaces, jobs, and a private media gallery. The gallery reads private asset records and job result references.
- Gateway already starts an injected native worker in its lifespan and exposes health capability reporting.

## Current blockers to the first two bars
- The ASGI entrypoint and strict provider contract exist, but no concrete deployment provider is configured in this repository. The deployment factory now supports two honest modes: a complete control-plane/UI with real auth, durable jobs, profiles and private assets before model checkpoints exist; or native execution when cognitive runtime, verified model bundle and tenant worker context are all supplied. Real auth verifier, database connections and storage still must be supplied by deployment-owned code.
- Native image/video inference cannot start until compatible verified checkpoints exist; this is a model-readiness blocker for operational functionality, not a missing Python composition contract. The gateway/control-plane can now start without fabricating weights or a worker.
- The native reference conditioner in `conditioning/native_reference.py` now resolves face/pose IDs through the tenant-scoped canonical profile registry and `PrivateAssetIdentityReferenceLoader`; it requires the selected character and profile version to match the canonical face/pose references before encoding. The gateway now validates these IDs as identity-reference IDs, not raw private asset IDs, and separately validates general image references. UI passes the canonical profile version through queued and direct media requests. No trained projection checkpoint or configured face/pose extractor is supplied by default.
- `NativeCognitiveSystem.with_postgres_memory` now always creates a durable conversation store: PostgreSQL when configured, otherwise SQLite at the explicit conversation path or shared forecast DB path. It no longer silently leaves conversation history process-local when the caller uses this composition helper.
- `/health` now distinguishes cognitive checkpoint loaded, durable conversation/semantic/feedback/experience stores, native image/video/VAE checkpoints, reference conditioner loaded, and worker running. The UI displays those states instead of equating a configured route with a ready model.
- The integrated cognitive runtime now binds the active and newly promoted checkpoint to the exact native BPE fingerprint; legacy checkpoints without that metadata must be re-exported. Remaining cognitive work is dense retrieval/reranking, source-aware adversarial evaluation, and one durable feedback/consolidation/calibration/promotion lifecycle.
- Queue contract now rejects non-default model IDs when the in-process native worker is active, and rejects job submission when neither native nor distributed workers are configured. UI no longer auto-selects an unrelated registered engine ID for queued work. Direct registry engine execution remains separate.
- Model-specific queue routing remains intentionally deferred until multiple verified native bundles are supported; the current worker correctly accepts only its loaded bundle.
- Confirm speech/audio inference and private asset ingestion paths are correctly registered in one deployment.

## Session protocol
At the start of every work session:
1. Read this file, `MODULE_REGISTRY.md`, `DECISIONS.md`, `KNOWN_ISSUES.md`, `NEXT_STEPS.md`, and the recent Git history.
2. Inspect current source before editing; do not trust a prior chat summary as proof.
3. Work only on the next item in `NEXT_STEPS.md`; avoid rebuilding existing modules.
4. After each implementation, update `CHANGELOG.md`, the affected registry entries, and this state file.
5. Never run tests/CI or deploy without explicit user approval.

- Safe tool execution is now exposed through authenticated `POST /v1/cognition/tools/execute`. It constructs a typed `ToolInvocation` and delegates to the existing closed registry, tenant scope authorizer, and one-use approval verifier; it does not add shell or arbitrary-code execution. `with_postgres_memory` accepts the deployment-owned executor, and health reports whether it is configured. No tools are auto-registered.

- Hybrid retrieval integration (2026-12-18): unified memory retrieval now ranks semantic relations, linked evidence, verified episodes and rights-checked source records with BM25-style corpus-aware lexical scoring plus reciprocal-rank fusion across memory channels. Evidence status and source provenance remain explicit; only evidence-supported semantic facts enter factual prompt context.
- Rights-checked source records now have a tenant-scoped PostgreSQL append-only store. `NativeCognitiveSystem.with_postgres_memory` wires it into `CognitiveMemory` using the provenance connection factory or the main PostgreSQL connection factory. Authenticated tenant context is propagated through the gateway retrieval path and source writes.
- `/health` reports durable provenance source-store configuration. The authenticated `/v1/cognition/memory/search` route already exposes ranked results with kind, epistemic status, source, evidence IDs and semantic links.
- RAG is not fully complete: this ranking is lexical BM25 + channel fusion over the semantic/evidence/episode/source stores, not a learned dense embedding index or trained cross-encoder reranker. The native associative neural memory remains a separate cognitive retrieval path and still needs deliberate query-to-memory integration and evaluation.
- Authenticated source ingestion is now exposed at `POST /v1/cognition/memory/records`. It requires content, source, license ID, provenance, explicit rights attestation, tags and confidence; the cognitive system stamps tenant ID/time and writes through the durable provenance adapter. This is a user-attested rights claim, not independent legal verification.


## Latest integration — audio experience memory (2026-12-18)
- Audio turn path now links the rights-attested private audio asset to native associative-memory ingestion when associative memory is configured.
- The memory entry carries the asset reference, user-attested rights/provenance marker, content digest, and normalized waveform. If associative memory is absent, audio upload and dialogue still proceed and the API reports `not_configured` rather than claiming durable experience learning.
- ASR remains checkpoint-gated; untrained audio is not represented as a transcript.
- Commit: `164a43fd20108e0dffaef9df6f022553cc92c639`. No tests, CI, or deployment run.


## Latest integration — explicit readiness reporting (2026-12-19)
- `GET /health` continues to report gateway liveness, and now independently reports `readiness.ready` plus a precise `readiness.missing_components` list using the existing checkpoint, persistent-store, tool-executor, reference-conditioner and worker signals.
- This prevents control-plane-only operation from being mistaken for a fully executable native deployment. Readiness is descriptive; no runtime validation was performed.
- Commit: `24f6c74f0b05cccd1ce9861724d8e81748e2687f`. No tests, CI, or deployment run.


## Latest integration — client-ready job lifecycle response (2026-12-19)
- Public job responses now include a normalized lifecycle object: waiting/processing/completed/failed/cancelled, terminal flag, and progress value.
- No fabricated percentages: queued/running/failed/cancelled report progress as null; succeeded reports 100%. This is honest until worker-level measured progress events are implemented.
- Added self/events/cancel links only for implemented routes. Result retrieval remains unimplemented and is not advertised.
- Commits: `8cfaaa9b4621a21bcc2b0af08468e8b97cbff63b`, `5da3666e3eacabf850fa4d4803d8b177640d780e`. No tests, CI or deployment run.


## Latest integration — private job-result delivery (2026-12-19)
- Completed jobs now expose `GET /v1/jobs/{job_id}/result`. Access is gated by authenticated job ownership, succeeded status, `private-asset://` reference scheme, asset ownership, profile match and native image/video kind.
- Output is returned inline with `Cache-Control: private, no-store` and `X-Content-Type-Options: nosniff`; no public object URL is created. The response serializer only exposes the result link for succeeded jobs.
- Commits: `12904d071d20a7bb737e0e259b3aed29ae6198e6`, `5125e1349b1a5aa2b619f8a36a3777c7f80b8a38`. No tests, CI or deployment run.


## Latest integration — job UI/result wiring (2026-12-19)
- The existing control UI now reads normalized lifecycle metadata and API links from job responses, previews succeeded outputs using the authenticated `/v1/jobs/{job_id}/result` route, and displays recent events from `/v1/jobs/{job_id}/events`.
- Fixed a concrete integration mismatch: the previous UI passed the opaque `private-asset://...` result reference to `/v1/assets/{asset_id}`. It now uses the job-scoped result endpoint, which performs ownership/profile validation.
- In-flight progress remains explicitly unknown until worker measurements exist.
- Commit: `142a06cf2be04947af6da0b9da7ba40ecb0c7bea`. No tests, CI or deployment run.


## Latest UI integration — queue rendering and live activity (2026-12-19)
- Fixed the job queue renderer's undeclared `meta` reference, which could throw while rendering any job card.
- Active queued/running cards now poll the authenticated incremental lifecycle endpoint with `after_sequence`, update the activity summary from new events, and clean up polling timers when cards are rebuilt.
- This improves queue visibility; it does not add measured worker progress. Progress remains unknown until the worker emits measured progress.
- Commits: `ef30e66d92a37a4c99e3b39f95e5a5eb59f294e6`, `1900b41b86319ca8f82573bd22e110a88bb3aa17`. No tests, CI or deployment run.


## Latest UI build — private result actions and adaptive queue refresh (2026-12-19)
- Completed-job cards now provide a private download link alongside the existing authenticated image/video preview.
- Preview object URLs are revoked on queue rerender. Queue refresh adapts to 4 seconds while jobs are active and 20 seconds while idle, and pauses when the page is hidden.
- This improves result handling and reduces unnecessary idle polling. Measured worker progress is still not implemented; do not report generated percentages.
- Commits: `09307026b1d5803facb3c715678716bac24652c9`, `fd4be5345116564d533b845966ac3a948d17d16d`, `102cc40e916ba8b7a2cb1fdc81f37c01fc4c2c30`. No tests, CI or deployment run.


## Latest UI maintenance — private gallery and error guidance (2026-12-19)
- Gallery preview object URLs are revoked when the gallery reloads, preventing resource accumulation across repeated refreshes.
- Job error cards now map common sanitized error codes to practical next-step guidance without exposing raw backend/provider exceptions.
- Commit: `c5878928140f351273aa1a5f1f79fd8e32e4537c`. No tests, CI or deployment run.


## Latest integration — measured worker progress (2026-12-19)
- Native image/edit and video inference now emit progress from actual sampler steps through `WorkerExecutionContext.report_progress`.
- Progress is recorded in SQLite lifecycle events after validating the active job lease; the same contract is present in the in-memory adapter. Heartbeats renew leases and cancellation remains checked on each sampler step.
- The UI displays measured progress events for the current attempt. Retry attempts restart progress rather than inheriting an earlier attempt's percentage. The public job lifecycle still reports unknown progress until a progress event is received; successful jobs report 100%.
- Commits: `fef28c0`, `cc9c68c`, `c28a2bd`, `ba536d1`, `09781ac`, `23950f1`, `42bc2a5`, `892b037`. No tests, CI or deployment run.


## Latest UI correctness repair (2026-12-19)
- Fixed the private gallery loader declaration after finding a duplicated `async` keyword that would break JavaScript parsing.
- The progress bar now resets visibly when a retry obtains a new worker lease, rather than retaining the previous attempt's percentage.
- Commit: `fb50acf2ecf2b1f98b9a909bac87cfaf5c703f6a`. Static source inspection only; no tests, CI or deployment run.


## Latest API/UI integration — measured progress in job summaries (2026-12-19)
- The authenticated job list and job detail endpoints now derive `lifecycle.progress` from the latest persisted progress event belonging to the current worker claim.
- The existing UI reads `lifecycle.progress`, so its initial job-card state can now display measured progress without waiting for the first event poll. Retries do not inherit the previous attempt's percentage.
- Commit: `4b363cd4dcb4e573899884936ae7f36d216a40c8`. No tests, CI or deployment run.

### 2026-12-19 — durable job recovery / resource redispatch
- Closed a recovery gap shared by SQLite and PostgreSQL repositories: when an expired worker lease or retryable execution failure returns a job to `queued`, its resource outbox row is atomically made dispatchable again.
- Recovery clears stale outbox leases/errors and resets result-sync state; terminal jobs are not requeued. Previously dispatched, in-flight, or dead outbox rows are revived only when the generation job itself is eligible for retry.
- This is source-level integration only. No tests, CI, deployment, or live worker recovery were run.

## Latest trusted tenant cognitive builder (2026-12-20)
- Added `TrustedTenantCognitiveBuilder` and `TenantCognitiveBuilderConfig` in `cognition/tenant_builder.py`. It composes a tenant-bound `CognitiveModelRuntime`, exact native BPE tokenizer and action ontology, resolves the approved active checkpoint at system construction, and closes PostgreSQL cognitive-store factories over the authenticated principal.
- Optional dense retrieval requires an explicitly supplied encoder, dimension, encoder ID and fingerprint. Optional reranking and tool execution require deployment-supplied adapters; tool execution additionally requires a durable audit sink. The builder wraps the existing bounded `TenantCognitiveSystemFactory`.
- This is a reusable source-level deployment contract, not an installed provider. Actual checkpoint/tokenizer/ontology artifacts, trained retrieval models, tool registry/scope/approval services and learning schedule remain deployment inputs.
- Commits: `96b642c32e5b2ea7c7d6e8b7198a5356ccfe1a61`, `e8942042e30029acf8b5531a9951a22130692358`, `196803bfdbed6ce4c84187d56b8332fe1b57df98`, `eef68c3a3046e02f520dd9fdc96ed3da36195aa7`, `b03eff984d09b0921dcecd1282617e598d3a10da`.
- No tests, CI, merge or deployment run.


## Native identity/pose training implementation — 2026-12-20
- Added `training/native_reference.py`: rights/provenance-aware records, bounded batch validation, supervised face/pose alignment into the native context space, pose-spread regularization, and a guarded optimizer step.
- Exported the training contract through `core24k.training` and documented the dataset, evaluation, manifest and promotion requirements in `docs/NATIVE_REFERENCE_TRAINING.md`.
- This advances the source training path only. No approved face/pose dataset, extractor weights, trained revision-2 projection checkpoint, signed manifest, or live inference acceptance is present or claimed. Those remain external prerequisites.
- No tests, CI, merge, or deployment were run.


## Native dense retrieval and reranker source — 2026-12-20
- Added `memory/native_retrieval_models.py`: native text encoder adapter for pgvector indexing/query, native pairwise memory reranker adapter, contrastive dense training batches/loss/optimizer step, and supervised reranker batches/loss/optimizer step.
- Both training paths require explicit rights/provenance metadata. Runtime adapters enforce exact tokenizer/model vocabulary and bounded tenant/context constraints; adapters require checkpoint and promotion-report SHA-256 identities.
- This is source-level training/inference integration only. No trained weights, approved corpus, independent relevance judgments, evaluation report, or production readiness are claimed. Builder factories must load approved checkpoints and provide the adapters.
- No tests, CI, merge, or deployment were run.


## Native WAV-to-transcript serving integration (2026-12-21)
- Added a checkpoint/approval-gated speech recognition facade joining the existing bounded WAV normalizer and native CTC decoder.
- The service reports source digest and audio metadata with the transcript and fails closed unless the recognizer explicitly advertises approved readiness. Upload ownership, rights attestation, durable private storage and actual trained ASR weights remain external requirements.
- Source-only construction; no tests, CI, merge or deployment run.


## Authenticated native ASR route integration (2026-12-21)
- The audio-turn gateway now accepts an optional tenant/system-scoped speech recognition service factory and delegates transcription to its checkpoint-gated WAV facade when configured.
- The existing active-model CTC route remains available as fallback. Deployment must supply a tenant-bound factory and approved trained checkpoint; no trained weights or runtime readiness are claimed.
- No tests, CI, merge or deployment run.


## Native speech synthesis isolation update
The authenticated native speech generation route now supports a deployment-owned factory receiving the authenticated principal and resolved private profile. Multi-tenant deployments can construct a separate approved native voice service per tenant/profile rather than sharing a process-global service. The static service remains only as an explicit single-tenant compatibility option. This is source-level wiring; approved acoustic/vocoder weights and deployment factory remain external dependencies. No tests, CI, or deployment were run.


The audio-turn gateway now routes an approved ASR transcript into the cognitive dialogue prompt when no separate text message is supplied. Explicit caller text remains primary, and the original waveform continues through the acoustic perception path. This closes a source-level transcript-to-dialogue wiring gap; it does not validate trained ASR quality or replace live acceptance.


### Native retrieval lifecycle (source implemented)

Native dense encoder/reranker training now has a bounded epoch runner, best-state restoration and reproducible state digests. Held-out evaluator reports Recall@1/5, MRR and NDCG@5 with dataset separation and rights/provenance checks. This is source architecture only: trained artifacts, signed promotion, production vector storage and runtime injection remain unprovisioned. No tests, CI or deployment have been run.


### Retrieval integration hardening

Unified memory reranking now respects the native adapter's 128-candidate maximum. Native retrieval training validates optimizer ownership even in dense-only mode and rejects overlapping dense/reranker datasets or shared trainable parameters in a joint run. Source changes only; not validated by tests or production execution.

The held-out retrieval evaluator's Recall@1 now uses item-level recall semantics, matching Recall@5; it no longer reports binary hit rate under a recall label.


Held-out reranker evaluation now validates the adapter result as a bounded sequence, requires exactly one score per candidate, and rejects non-finite or out-of-range scores before ranking. This keeps evaluation behavior aligned with the production reranker contract.

- Native video execution now rejects boolean/non-integer frame and FPS values, and verifies the generated tensor exactly matches `[1, frames, 3, height, width]` with finite values before temporal evaluation or MP4 encoding.


### Native image encoder memory bound

PNG preprocessing now performs normalization, clipping, scaling and rounding in the CPU float32 image buffer in place, followed by one RGB uint8 conversion. This reduces transient full-resolution allocations during encoding; it does not reduce model-output tensor memory or prove production inference readiness. No tests, CI or deployment were run.


### Native image conditioning input gate

The shared image pipeline now validates finite floating-point values across visual context tokens, masks and visual input tensors before inference, and strictly validates integer dimensions, seed and steps even for direct callers. This is a source-level integrity gate, not a semantic conditioning evaluator or live acceptance. No tests, CI or deployment were run.


### Identity and pose reference input gates

Image and video conditioning now reject malformed asset metadata, invalid rights flags, non-tensor or non-floating feature outputs, incorrect feature shapes and non-finite face/pose values before model inference. Video pose-sequence frame counts are strictly typed. These checks do not prove source-rights claims, extractor accuracy, or runtime readiness. No tests, CI or deployment were run.

## Native media and speech boundary hardening (2026-12-21)
- Audio and video decoders now enforce exact resource-limit types and finite positive duration limits; upload data must be exact bytes.
- TTS rejects non-finite/out-of-range synthesis controls, malformed token IDs, and invalid or non-finite vocoder output before WAV serialization.
- No trained checkpoints were added and no tests, inference, CI, or deployment were run.

## Native speech recognition output integrity (2026-12-21)
- The recognition facade now validates bounded approval/checkpoint identifiers, floating-point CTC logits with non-empty temporal dimensions, and exactly one decoded transcript string per input.
- No trained speech checkpoint or live transcription validation was added. No tests, CI, or deployment were run.

## Native media decoder hard ceilings (2026-12-21)
- Audio preprocessing now enforces absolute upload, duration, and sample-rate limits.
- Video preprocessing enforces absolute upload, duration, frame-count, output-size, and source-pixel limits, checking both metadata and decoded frames.
- No tests, media decoding, CI, or deployment were run.

## Native speech synthesis model-output integrity (2026-12-21)
- The TTS service now validates module parameter/device readiness, tokenizer vocabulary bounds, mel tensor shape and finiteness, and a ten-minute maximum waveform duration.
- This improves failure containment but does not provide trained speech weights or prove voice quality. No tests, inference, CI, or deployment were run.

## Native media absolute duration ceilings (2026-12-21)
- Audio and video decoding now enforce a hard ten-minute duration ceiling independent of configuration; audio verifies the resampled sample budget before interpolation allocation.
- No tests, decoding, CI, or deployment were run.

## Native video engine contract hardening (2026-12-21)
- The video engine now bounds configurable limits to absolute ceilings and validates tenant scope, tokenizer tensor/mask types, and model output shape, finiteness and normalized RGB range before evaluation/encoding.
- No generation, tests, CI or deployment were run.

## Canonical multimodal envelope validation (2026-12-22)
- Hardened shared message contracts against boolean-as-integer media metadata, non-finite video FPS, malformed timestamps, unsupported segment objects, invalid metadata containers and non-exact schema version types.
- Remaining envelope scope includes document parser integration, timestamped audio segments, synchronized audio/video and schema compatibility negotiation.
- Source-only. No tests, CI or deployment were run.

## Identity/edit/training boundary hardening (2026-12-22)
- Added strict tenant/principal checks and bounded feature/reference inputs to image/video conditioning; tightened edit source/mask rights, private profile and tensor contracts; strengthened protected-region and temporal signal validation.
- Rights-cleared multimodal training records and collation now have explicit sample, tensor, frame, pixel, batch, seed and shuffle limits.
- No tests, inference, CI or deployment were run.

## Canonical identity and native image engine hardening (2026-12-22)
- Character profiles and canonical references now validate bounded identifiers, immutable version sequence inputs, metadata shape, view-angle enum, quality score and rights provenance.
- Native image generation now enforces absolute resource ceilings, authenticated tenant/principal agreement, stride-aligned dimensions and finite supported-range decoded output. Hand-pose evaluation rejects boolean threshold values.
- No tests, model inference, CI or deployment were run.

## Safe tool sandbox boundary hardening (2026-12-22)
- Hardened sandbox worker request schema/resource parsing, Bubblewrap timeout and argument bounds, and tool registry/executor policy types and absolute byte ceilings.
- No sandbox execution, tests, CI or deployment were run.

## Private media storage boundary hardening (2026-12-22)
- Hardened image decoder resource configuration and native artifact storage input validation. No real uploads, tests, CI or deployment were run.

## Bounded document text extraction (2026-12-22)
- Added local in-memory extraction for text/Markdown, PDF and DOCX with strict upload, page, ZIP archive, XML and text budgets; no URL/path resolution or document execution. PDF requires optional pypdf.
- Scanned-document OCR and semantic parsing remain separate capabilities. No tests, OCR, CI or deployment were run.

## Document extraction and synchronized media contracts (2026-12-22)
- Added bounded local text/PDF/DOCX extraction and timestamped audio/video timeline records with strict ordering, overlap, duration and sync-tolerance validation.
- OCR, actual AV decoding/synchronization and semantic perception remain open. No tests, OCR, decoding, CI or deployment were run.

## Document ingestion connected to CORE memory (2026-12-22)
- `NativeCognitiveSystem.ingest_document_experience` now extracts bounded text/PDF/DOCX input and submits it to the existing authorized, rights-verified tenant memory pipeline with explicit source/license provenance.
- Scanned-PDF OCR and long-document chunking against model context limits remain open. No tests, inference, CI or deployment were run.

## Canonical face/pose rights gate (2026-12-22)
- Both image and video reference conditioning now enforce canonical-bank membership, rights provenance and character ownership for face and pose references.
- No tests, inference, CI or deployment were run.

## Multimodal envelope tool/media metadata hardening (2026-12-22)
- Tightened video/audio/document segment metadata and required tool-call proposal arguments to be finite JSON objects; proposal records remain non-executable and untrusted.
- No tests, tool execution, CI or deployment were run.


## Canonical message-bound audio/video timeline (2026-12-23)
- Multimodal messages can now carry the synchronized timeline directly; audio chunks must reference the message audio asset, video frames must match the exact video segment frame IDs/timestamps, and track duration cannot exceed declared media duration.
- This is a contract integration only; no media decoding, synchronization measurement, tests, CI or deployment were run.

## Context-safe long-document ingestion (2026-12-23)
- Added `NativeCognitiveSystem.ingest_document_experiences` without changing the existing singular document-ingestion API.
- Long documents are split into ordered, context-safe chunks using a monotonic UTF-8 byte upper bound for byte-level BPE; BOS/EOS capacity is reserved and the final tokenized chunk length is checked.
- Each chunk receives a deterministic ID bound to the parent entry, document SHA-256 and character offsets. Tenant authorization, explicit rights/provenance and a hard 4,096-chunk ceiling are enforced.
- Source-only implementation. No tests, document ingestion, OCR, CI or deployment were run.

## Document-ingestion preflight hardening (2026-12-23)
- Multi-chunk ingestion now checks durable-memory availability, active model context/vocabulary metadata and initialized parameters before writes.
- All chunks are tokenized and checked for context-window and vocabulary bounds before the first persistence call, reducing partial writes caused by predictable input/configuration errors. Storage failures are not claimed atomic; deterministic IDs support retry handling.
- No tests, document ingestion, CI or deployment were run.


## Shared cognitive experience-ingestion preflight (2026-12-23)
- Hardened the common `ingest_experience` method used by direct text and multimodal memory callers, not just long-document ingestion.
- Five trust-boundary areas are now checked before encoding/persistence: (1) finite salience/confidence and positive support count, (2) exact boolean protection flag, (3) valid active-model vocabulary/context declarations, (4) initialized model parameters and exact integer token IDs within vocabulary, and (5) attention-mask tensor type and exact shape.
- This is source-level validation only. No tests, inference, memory writes, CI or deployment were run.


## Authenticated document memory ingestion (2026-12-23)
- Added multipart `POST /v1/cognition/memory/documents`, bound to the authenticated tenant's cognitive-system resolver.
- Uploads are read with a strict 100 MiB cap; supported MIME types, explicit rights attestation, source and license metadata are required. Stable tenant/source/license/content-digest parent IDs make same-input retries deterministic.
- Hardened text/PDF/DOCX extraction with content-signature checks, binary NUL rejection for text, DOCX symlink and compression-method/ratio checks, and incremental character accounting for PDF/DOCX.
- Long-document ingestion prevalidates timezone-aware timestamps and finite salience/confidence before the first persistence call, then reuses one normalized timestamp across all chunks.
- Source-only implementation. No file uploads, inference, memory writes, tests, CI or deployment were run.


## Document gateway resource and event-loop hardening (2026-12-23)
- The authenticated document route now performs early size rejection when multipart size metadata is available but still enforces the bounded read; validates finite salience/confidence and normalized control-character-free provenance metadata; and releases the temporary upload file before ingestion.
- Synchronous extraction, tokenization and memory writes are dispatched to the Starlette worker thread pool to avoid blocking the asynchronous gateway event loop. This does not make storage writes atomic or establish live runtime readiness.
- No uploads, inference, memory writes, tests, CI, merge or deployment were run.
