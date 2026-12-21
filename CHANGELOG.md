## 2026-12-21 — Strict generation resource outbox decoding
- Added exact-schema decoding for persisted resource dispatch payloads. Integer limits and GPU flags are no longer permissively coerced; identifiers, finite timestamps, list contents and parameter-object shape are validated before scheduler submission.
- Bounded dispatcher batch/lease settings and clock values. Invalid dispatch envelopes follow the sanitized retry path.
- Source-only. No tests, scheduler execution, CI or deployment were run.

## 2026-12-21 — Generation worker contract hardening
- Validate worker identity, targeted job identifiers, finite clock values and exact integer lease duration before claiming work. Heartbeat/progress timestamps are also checked.
- Validate backend result references before the success transition; malformed or URL-like references now become a sanitized non-retryable job failure instead of leaving a claimed job running after a completion exception.
- Source-only. No tests, worker execution, CI or deployment were run.

## 2026-12-21 — Safe-tool authorization contract hardening
- Enforced exact boolean authorization and approval decisions, bounded reason strings, and validated scope-provider output. Non-boolean truthy values can no longer be interpreted as permission or approval at the injected adapter boundary.
- Source-only hardening. No tests, CI, merge or deployment were run.

## 2026-12-21 — Streaming native video frame encoding
- Reworked MP4 encoding to transfer, validate, convert and release one frame at a time rather than allocating full-clip CPU float and uint8 copies. This reduces peak host-memory overhead for long/high-resolution clips while retaining total-pixel and artifact-byte ceilings.
- Preserve explicit validation errors instead of masking them as generic FFmpeg failures.
- Source change only; no tests, codec execution, inference, CI or deployment run.

## 2026-12-21 — Built-in tenant cognitive deployment wiring
- Added `build_environment_tenant_cognitive_builder` to compose the trusted tenant cognitive system from an operator-owned runtime/tokenizer/ontology factory, PostgreSQL persistence, optional trained dense/reranker factories and optional audited tool executor.
- `CORE_ENABLE_SAFE_TOOLS=true` now has a first-party wiring path for the PostgreSQL scope/approval provider, operator-owned registry and Bubblewrap audit executor. Actual model factories, artifacts, DB schema and sandbox remain deployment-owned.
- No tests, CI, merge or deployment were run.

## 2026-12-21 — PostgreSQL migration SQL corrections
- Corrected malformed PL/pgSQL dollar-quote delimiters in migrations 0002 and 0039. These migrations define append-only audit and dense-memory triggers; without the fixes, a clean ordered migration run would stop on SQL syntax errors.
- No migration was executed and no database was changed.

## 2026-12-21 — PostgreSQL role bootstrap template
- Added a no-secret role bootstrap for migration, runtime, outbox relay and scheduler identities. Runtime DML grants are limited to tables with both enabled and forced RLS; the cross-tenant relay is limited to the resource outbox; scheduler owns a separate schema.
- The script has not been executed. Passwords and database role creation remain operator-owned.

## 2026-12-21 — Private asset storage infrastructure template
- Added a Terraform AWS S3 bucket module with all public-access blocks, bucket-owner-enforced ownership, versioning, AES256 server-side encryption, TLS-only bucket policy and deletion protection.
- The module creates no IAM users or static credentials and has not been applied to any cloud account.

## 2026-12-21 — ASR/TTS checkpoint load integrity
- ASR and TTS loaders now validate complete state-dictionary key coverage, tensor layout, exact shape/dtype and finite floating-point values before loading; both paired module states are validated before model mutation.
- Checkpoint metadata rejects non-finite numeric values. No tests, CI, merge or deployment were run.

## 2026-12-21 — Native image output integrity
- Native image execution now rejects non-tensor outputs, incorrect batch/channel/spatial dimensions and non-finite pixel values before quality evaluation, encoding or storage.
- No tests, CI, merge or deployment were run.

## 2026-12-21 — Explicit PostgreSQL migration runner
- Added `core24k.migrations` and the `24k-core-migrate` command. Plan mode opens no database connection; applying requires explicit `--apply` and a deployment-supplied privileged migration DSN.
- Applies numbered SQL migrations in order under a PostgreSQL advisory lock, writes a SHA-256 ledger record atomically with each migration, refuses checksum drift, and supports optional migration 0040 via `--include-pose-sequences`.
- No migration was executed and no tests, CI, merge or deployment were run.

## 2026-12-21 — Native retrieval checkpoint persistence
- Added atomic save/load for dense retrieval and optional independent reranker states, with exact architecture/tokenizer binding, distinct training/evaluation dataset IDs, provenance/consent references, held-out report digest and explicit quality-gate metadata.
- Restricted weights-only loading validates tensor keys, shapes, dtypes, finiteness and a combined state digest before invoking the trusted operator approval verifier and strict model loading. Reranker presence is explicitly bound in metadata.
- This does not create trained weights, sign or attest operator approvals, certify rights, or configure tenant serving. No tests, CI, merge or deployment run.

## 2026-12-21 — Authenticated native ASR route integration
- Added optional `speech_recognition_service_factory(context, system)` injection to the authenticated audio-turn route. When configured, the route delegates WAV transcription to the checkpoint-gated service and marks the result approved only after a transcript is returned; the existing checkpoint-gated in-runtime path remains the fallback.
- Deployment must provide a tenant-bound factory that selects the active approved checkpoint; no cross-tenant service reuse or trained weights are supplied by this change.
- Source-only. No tests, CI, merge or deployment run.

## 2026-12-21 — Checkpoint-gated native WAV transcription facade
- Added `models/speech_recognition_service.py` to connect bounded PCM-WAV normalization with the native CTC greedy decoder.
- Serving requires an explicitly ready recognizer, tokenizer, blank ID, checkpoint ID and approval record; output includes audio digest, duration, sample-rate/channel metadata and checkpoint provenance. Invalid or non-finite logits fail closed.
- This is source integration only: no trained ASR checkpoint, API ownership enforcement, private persistence or live acceptance is claimed. No tests, CI, merge or deployment run.

## 2026-12-20 — Bounded native identity/pose training runner
- Added `training/native_reference_runner.py` to compose validated rights-attested batches, guarded optimizer steps, bounded epochs, gradient clipping, patience-based stopping, best-training-loss state restore and held-out evaluation.
- Returns epoch/component-loss history, held-out report and selected in-memory state digest. It explicitly does not create a checkpoint, sign weights, promote a model or mark runtime inference ready.
- Exported the runner and updated the training contract and A checklist note. No tests, CI, merge or deployment run.

## 2026-12-20 — Held-out native identity/pose evaluation
- Added `training/native_reference_evaluation.py` for rights/provenance-validated held-out face/pose projection batches. It measures face and pose cosine alignment plus pose-confidence coverage, requires distinct training/evaluation dataset IDs, emits a deterministic SHA-256 report ID, and requires explicit human review for a quality pass.
- Exported the evaluator, documented its limits and updated the A checklist/module registry. It does not certify temporal pose fidelity, cross-profile isolation or checkpoint readiness; no checkpoint is promoted.
- Source-only work. No tests, CI, merge or deployment run.

## 2026-12-20 — Held-out native TTS acoustic evaluation
- Added `training/tts_evaluation.py` for rights/provenance-validated held-out aligned batches. It reports masked mel MAE, duration MAE in frames, pitch MAE and energy MAE, with distinct training/evaluation dataset IDs and a deterministic SHA-256 report ID.
- A TTS quality pass requires both operator-defined objective thresholds and an explicit human-review pass. The evaluator cannot certify naturalness, intelligibility or speaker likeness and does not promote or enable a voice checkpoint.
- Exported the evaluator and documented its acceptance contract. No tests, CI, merge or deployment run.

## 2026-12-20 — Held-out native ASR evaluation
- Added `training/speech_evaluation.py`: evaluates a verified native CTC recognizer on rights-attested held-out records, calculates corpus WER/CER and denominators, enforces distinct training/evaluation dataset IDs, and produces a deterministic SHA-256 report ID.
- The explicit threshold result is only a numeric gate. It does not promote or ready a checkpoint and does not replace human linguistic, privacy, bias, domain-coverage or registry approval.
- Exported the report/evaluator and documented the workflow; added the completed source task to the A checklist. No tests, CI, merge or deployment run.

## 2026-12-20 — Operator-owned safe tool registry composition
- Added `build_environment_tool_registry` and the trusted `CORE_TOOL_REGISTRY_FACTORY=module:callable` deployment contract. The factory must return a non-empty closed `ToolRegistry` of reviewed `ToolSpec` entries; risky handlers must be importable module-level server functions. The executor helper can now load this registry when one is not passed explicitly.
- Environment authorization preflight now requires migration 0042's exact-argument digest column in addition to the 0041 grants/approval tables. No tools are auto-created or selected by the model.
- This is source composition only; production still needs the operator's reviewed registry factory, grants, migrations and sandbox host. No tests, CI, merge or deployment run.

## 2026-12-20 — Exact-argument tool approvals
- PostgreSQL one-use approvals now bind the authenticated tenant/principal, invocation ID, tool name and SHA-256 digest of canonical finite JSON arguments. The digest is recomputed at execution and matched atomically during token consumption, so an approved invocation cannot be modified before execution.
- Added migration 0042. Existing tokens created without an argument digest are consumed during migration rather than grandfathered into the stronger approval contract. Updated safe-tool and migration documentation plus the A construction checklist.
- Source integration only. The operator must apply migrations 0034, 0041 and 0042, provision Bubblewrap, inject reviewed server-owned tool handlers and policy providers, and perform security acceptance after approval. No tests, CI, merge or deployment run.

## 2026-12-20 — A-track composition audit
- Verified that the tenant cognitive builder and environment module:callable loader already exist; corrected NEXT_STEPS and MODULE_REGISTRY to distinguish source completion from deployment-owned trained artifacts and operational configuration.
- The environment can construct the durable PostgreSQL learning-run store when a learning worker identity is supplied. This does not itself start a scheduler or prove that a worker is running.
- No tests, CI, merge or deployment run.

## 2026-12-20
- Native video now accepts private frame-aligned pose-sequence conditioning through the verified reference conditioner. The revision-2 projection creates bounded ordered temporal tokens from confidence-weighted per-frame pose features; the video backend validates and appends them to text/reference context before sampling.
- The conditioner requires the already-authenticated principal, matching profile scope, configured private pose-sequence loader and a verified trained projection checkpoint. No weights or runtime readiness are fabricated.
- No tests, CI, merge or deployment run.

## 2026-12-20 — Trusted tenant cognitive builder
- Added `core24k.cognition.tenant_builder.TrustedTenantCognitiveBuilder` and immutable configuration for composing one verified native cognitive system per authenticated tenant.
- The builder binds and resolves the exact tokenizer/checkpoint pair before serving, closes PostgreSQL store factories over the authenticated tenant context, and can inject only deployment-supplied trained dense retrieval, validated reranking, and audited tool execution.
- Exposes `as_tenant_factory()` through the existing bounded tenant-isolated cache. It does not create checkpoints, encoders, tools, credentials, or schedules.
- Documented the trusted deployment-provider integration and remaining external dependencies. No tests, CI, merge or deployment run.

## 2026-12-19 — Tenant-scoped conversation manager
- Added bounded PostgreSQL conversation summaries scoped to the verified tenant, plus a bounded in-memory fallback when no durable store is configured.
- Added authenticated `GET /v1/cognition/conversations` and an existing-UI history panel with refresh and resume actions. The list exposes only conversation ID, last-update time, turn count and a short last-message preview.
- No tests, CI, merge or deployment run.

## 2026-12-19 — Tenant-scoped conversation deletion
- Added authenticated `DELETE /v1/cognition/conversations/{conversation_id}`, delegating to the selected tenant cognitive system's existing bounded conversation clear operation. Durable deletion remains scoped by the authenticated principal and conversation ID.
- Added a clear-current-history control to the existing conversation UI; it clears only the active conversation and keeps the current conversation ID available for continued use.
- No tests, CI, merge or deployment run.

## 2026-12-19 — Tenant-scoped conversation restoration
- Added `NativeCognitiveSystem.conversation_history`, which returns bounded dialogue turns only after authorizing the supplied tenant context and loads durable history through the tenant-scoped conversation store.
- Added authenticated `GET /v1/cognition/conversations/{conversation_id}`; it returns only role, content and timestamp fields for the authenticated tenant.
- Updated the existing CORE conversation surface to keep the active conversation ID in tab-scoped session state and restore its saved turns after account connection. The bearer token remains memory-only; conversation content is fetched again through the authenticated API.
- No tests, CI, merge or deployment run.

## 2026-12-19 — Tool argument audit coverage
- Non-JSON or otherwise invalid validated arguments now generate a sanitized denied audit event before the validation error is returned; raw arguments are still never persisted. Commit: f80170d64f00c9ce1a1843f1a9158afed0f789ef. No tests, CI, or deployment run.

## 2026-12-19 — Retrieval metric ranking correction
- Retrieval evaluation now scores each returned memory hit as one ranked result, using its linked evidence/source IDs to determine relevance. Multiple evidence links on one hit no longer inflate Precision@K, Recall@K or nDCG@K. Commit: 4a475559dc407744eed555913ba1c81f99286714. No tests, CI, or deployment run.

## 2026-12-19 — Held-out retrieval evaluation harness
- Added authenticated offline evaluation for unified retrieval with per-query and aggregate Precision@K, Recall@K, MRR and nDCG@K. The harness requires independent relevant-ID judgments and exact tenant/model context; it does not fabricate labels or embeddings.
- Added evaluation methodology documentation. An independently judged benchmark, actual lexical/dense/reranker comparisons and adversarial prompt-injection evaluation remain open. Commits: 16b780a2e00c0accc0cd600f57b379a5ee37764a, 335c3ffa225623e02ad3ce4ca469b54c6416621a, 61f92c071f26c6b0c81bb2c94f91e8105f5104e8, bc37bcab71678ed52bdc4a048da8fe43c62b95a4, 8c75c21fe68f625d1e7be5066545e8f15d02da70. No tests, CI, or deployment run.

## 2026-12-19 — Explicit isolated-tool resource budgets
- Each registered tool now declares bounded timeout, CPU seconds and memory MiB plus explicit network/filesystem permissions (both denied by default). The isolated execution boundary receives these values and the result-size cap; it remains responsible for enforcing them in a real sandbox.
- Commits: 134c67bf9de46895edc729c69965bef72df190d2, fb45071a8e7e362f356ddf035ce6082dc10a1c95, df9940d455e4b131b484ecafec089390f0216c3a, c8e6f7df36123d9d50a223177c1839cf5fee92bf. No tests, CI, or deployment run.

## 2026-12-19 — Liveness/readiness separation for worker failures
- `/health` no longer aborts with HTTP 503 before returning diagnostics when a configured worker or resource-outbox thread is down. It now reports liveness separately, returns a degraded status and includes exact worker/outbox readiness states; the UI displays the outbox worker as its own readiness item.
- This keeps the control plane observable during worker failure without claiming the worker is healthy. Commits: c2e6b87c8496f3d8539722269063a2e3fc620a61, c74d42e697aa942c60e92153d4daebb52e145bfd. No tests, CI, or deployment run.

## 2026-12-19 — Learning pipeline readiness visibility
- Gateway `/health` and the existing UI readiness panel now report whether leased observation reconciliation, forecast calibration, the unified learning-cycle trigger, and controlled candidate training are configured. This is configuration visibility, not proof that scheduled learning runs have executed or that any model is trained.
- Commits: c0d47b044dda082830ae1c69631d5689d7f7430f, 571c478953bfede89d629c1c0e15329e9ac4190d. No tests, CI, or deployment run.

## 2026-12-19 — Tool identity bounds
- Registered tool names/versions/scopes and invocation IDs/names now have explicit length bounds compatible with the immutable audit schema. Unknown tools and authorization-provider exceptions are also recorded as denied audit events. Commits: 568f1e63f51a47023b408e3ca3a5517f05b6611f, 76f6c73f8cb97f4b6be896d31e543e3fcb0f8a7b. No tests, CI, or deployment run.

## 2026-12-19 — Unified cognitive learning trigger
- Added `NativeCognitiveSystem.run_learning_cycle` as one explicit trigger for leased observation reconciliation, scoped durable experience consolidation and optional held-out candidate training/staging. Training requires a caller-supplied corpus, non-empty train-split example IDs and candidate version; candidate activation remains opt-in. The method never turns dialogue into training data.
- Exported the cycle result type and documented the deployment scheduler contract. Durable scheduling, idempotent run IDs/history and operational promotion reporting remain deployment integration work. Commits: 3dee3c0bc3a9555ea6ef01c0c4e55fae04e6053f, 8f427fcabe6e56f755bc0201b804c075f141747d, 27f3e6c8ab7448aebc5a0133f69868c00c189e0f, 75d277131bfd2cd16d631ee7750d1f7d6a4a2708, d18872ba3f277e6570982c37f2ec6439ea84ec2d. No tests, CI, or deployment run.

## 2026-12-19 — Source chunk identity collision guard
- Deterministic chunk IDs now include the full source-document SHA-256 in addition to tenant, source/license/provenance, chunk index and chunk digest. Identical overlapping fragments from distinct document revisions therefore cannot collide merely because their local chunk text matches. Commit: fa9882f43e31aa54873e76db6287172ca6258293. No tests, CI, or deployment run.

## 2026-12-19 — Provenance memory tenant isolation
- Added migration 0035 to create/secure the PostgreSQL provenance memory table with forced row-level tenant security and an immutable update/delete trigger. The runtime adapter also ensures these protections when it initializes the table, and atomic chunk-batch writes use the same tenant-scoped transaction.
- Deployment documentation now lists migrations 0034 and 0035 as prerequisites for safe tool execution and source ingestion. Commits: d35907bdab3900413a25323f42799248c5013fdf, 7b4a5c92ba1b5efd25563aec1e87125c21a0772e, 96a98bcf07b14d999438bf2a9bac609b456f7a38, 42cd4823de92eba96df5e4a77caefcd40ce4c642. No tests, CI, or deployment run.

## 2026-12-19 — Source-aware chunked memory ingestion
- Added bounded overlapping source chunking (default 1,800 characters with 180-character overlap), preferring paragraph/sentence boundaries. Each chunk retains source SHA-256, chunk index/count, original character offsets and a deterministic tenant-bound ID.
- Added atomic batch writes to PostgreSQL provenance memory and the unified cognitive memory layer. The authenticated memory-record API now returns the first chunk ID, all chunk IDs and the chunk count; existing single-ID system callers retain a compatibility wrapper.
- Commits: c8eebce1572d10e2444ea4c7b832af5f79223071, d460152eebaa6f60b0ac450e1395426f1ffd81dd, c39392c56f913e172320a8cecd618052c1bd8699, 325f61632d46578dd485d7fa94a88a2af8876d33, 4ae8f31ec73fca541a890dd7f45815ee3f23a73c, 67fcae07265e35dd5fcc192a41dc13a76955937c, 42866c4d3cc95d666137d2ac1adc44abb1ebfadc, 079bfab26801195a6e9300f0af463023da89b63f, 3dd2dafa51e14afc3f0f90c8c30f5bcff0951654. No tests, CI, or deployment run.

## 2026-12-19 — Dense retrieval tenant/context binding
- Dense candidate records now carry both tenant ID and exact memory context reference; unified memory rejects any result that does not match the authenticated tenant and current model scope. Deployment docs require the provider to echo these values. Commit: ad8f7a887164a72ec8a39babdcf6127e378e679b. No tests, CI, or deployment run.

## 2026-12-19 — Cognitive memory search route registration fix
- Corrected an indentation defect on the authenticated `/v1/cognition/memory/search` decorator that prevented the route from being registered as a top-level gateway endpoint. The memory-record ingestion route and search route are now sibling routes in the app factory.
- Static source inspection only; no tests, CI, or deployment run. Commit: b6161cb27976dc76ddbb6fcfa0fc98195de1f491.

## 2026-12-19 — Durable tool audit ledger
- Added PostgreSQL migration 0034 for a tenant-scoped append-only tool audit table with RLS, immutable trigger, indexed invocation history, and strict phase/risk/digest constraints.
- Added PostgresToolAuditStore and a builder that wires it into ToolExecutor. Tool invocation now fails closed if no durable audit sink is configured; accepted calls emit started + terminal outcome events, while authorization/argument validation denials are recorded. Audit data contains digests and sanitized reason codes, not raw tool arguments or results.
- Gateway /health and the readiness UI now show whether the durable tool audit ledger is configured. Deployment docs describe migration and safe executor wiring. Commits: af431836cebccaf1def224194f4c9c1d65b0a410, 70abcb751b9c2f193d232c01d81d1017be62f4c0, ac79964ddbe501d4b6d6e4143c1fe1752b9d6a7a, e8fbfc9e3f874c6d253189f1afcdeb6a83f09b87, 48c456a5f468a465525e7dab25038b068f960643, 5d4076da6a32cb491be473ac4ab0d9c93e95616a, 24133dcd0a443fee28e6d82b8ff933a4e4de8a1d, c6501b6e2b8bc1bc6a5738ec39a9650dab245d1e, 14db5c5e8fae4b831d36f4fdd598efe03feb8f83, 23996bd45d7066b73355450d4b9fefa6ac41facb, 128bc92d27e619ea6640e71c44ffcd9798da7c26. No tests, CI, or deployment run.

## 2026-12-19 — Dense retrieval integration contract
- Added a typed deployment adapter for trained dense retrieval. Unified memory now accepts tenant/context-scoped candidates only when the adapter returns bounded, rights-verified records with finite similarity scores; dense results enter the existing reciprocal-rank fusion as a separate channel and remain epistemically labeled as unverified source claims.
- Wired the adapter through the cognitive system, including PostgreSQL composition. Gateway /health and the existing UI readiness panel now expose whether trained dense retrieval is configured.
- No embeddings are fabricated and no default lexical path is mislabeled dense. The trained encoder/vector index and associative similarity provider remain deployment blockers. Commits: cb9852c46df5cb3b07f37e6872bbdf9a8d59ea7e, 4b1f3fee4e8093a5bedf5e51c5a57e4ae48ace52, b8d463056c08052ac067b7d423adcb53202848dc, 2877790d8117c02ac067b7d423adcb53202848dc, dffc5eef1902fe9714a3953172bc18548ecae666, ca4a9565989d06bfc416172aa21c144e0fe0418d, b8f65e8a1ca68f123b2199501a88c5a7230678f2, ec0c00894325b8263e81d3d44df9607379fce1e4. No tests, CI, or deployment run.

## 2026-12-19 — Strict tokenizer fingerprint override
- Candidate staging now distinguishes an omitted tokenizer fingerprint from an explicitly empty one; invalid supplied values cannot silently fall back to the runtime's expected fingerprint.
- Commit: `00bf7737b6b3a0c3d6824b643c8ee24700512edc`. No tests, CI, or deployment run.

## 2026-12-19 — Cognitive compatibility registry reconciliation
- Integrated tokenizer/checkpoint fingerprint binding into the single module registry and updated project blockers to reflect that source-level work as complete, while retaining legacy checkpoint migration and deployment verification as open items.
- Removed stale statements that still described tokenizer reconciliation and generic model routing as unfinished after those contracts had been addressed.
- Commits: `fca4b0e8000a8b6e30bf1d416650e6b99d76de1a`, `e52caa700aa9df5109334dd5b1eb01b2dd4929b6`.

## 2026-12-19 — Cognitive tokenizer/checkpoint binding
- Native BPE tokenizers now expose a deterministic SHA-256 fingerprint over format, special-token IDs and exact merge table.
- The integrated cognitive system binds its lifecycle runtime to that fingerprint; promoted checkpoints record it, and both lifecycle and direct checkpoint loaders can reject a checkpoint whose tokenizer fingerprint differs. Candidate training writes the same fingerprint into the checkpoint.
- Legacy checkpoints without tokenizer metadata are not accepted by a runtime that has bound an expected fingerprint. This is deliberate: matching vocabulary size alone cannot prove token-ID semantics. Existing legacy direct-loader callers remain compatible when no expected fingerprint is supplied.
- Commits: `9f299a6891a56842f1bc671b81b00b31b35ecc60`, `a4645a8c94753f3ca5e1f7fff9da504ede9e1a58`, `d8965922a6f2666a0fea76d52bee2af1b5fbfaae`, `91ff959459ef879ada6109f1bef32de6e6cf6d0c`, `ddd75252bd1fa219137b6ca4fa61639b369b3de4`. No tests, CI, or deployment run.

## 2026-12-19 — Module registry reconciliation
- Replaced accumulated historical registry addenda with one current table covering app composition, UI, jobs/outbox, private media, identity, native engines, cognition, retrieval, tools, audio, learning and training.
- The registry now distinguishes source integration from missing deployment dependencies and trained checkpoints; no feature is marked runtime-ready or trained without evidence.
- Commits: `16e1a93d05f4c697f1b8d090648fc390b7b68742`, `cca78aa647e2fe0f64566e4207c0cda2da3ccf3a`.

## 2026-12-19 — Duplicate tool route removal
- Source inspection found two POST handlers registered for the same authenticated cognitive tool endpoint, with separate direct-system and orchestrator dispatch paths. Removed the duplicate and kept one canonical orchestrator route with an explicit unavailable response when the orchestrator is absent.
- This avoids route-order ambiguity and keeps tool execution under the central cognitive lifecycle. Commit: `0fb6928e1d16db58422e6416890ba69e5b407740`. Static source inspection only; no tests, CI, or deployment run.

## 2026-12-19 — Fail-closed risky tool execution
- Added a deployment-owned ToolExecutionBoundary contract carrying a hard timeout and result-size budget. Mutating/external tools now fail closed unless this isolated boundary is configured; they cannot silently execute inline after approval.
- Tool specs now declare a bounded timeout (default 5 seconds, maximum 300 seconds). Read-only allowlisted tools retain the direct handler path; argument/result JSON size limits remain enforced.
- This adds the contract and fail-closed gate, not a sandbox implementation. A real deployment-owned isolated runner and durable audit ledger are still required. Commit: `f5893c992d6fef23d8b544c9c178fbdbe0126663`. No tests, CI, or deployment run.

## 2026-12-19 — Master checklist reconciliation
- Replaced repeated historical follow-up lists in NEXT_STEPS with one master checklist split into software application, cognitive integration, native training, and user-approved final acceptance.
- Previously completed job progress/result/UI/recovery work is checked once; outstanding deployment, checkpoint, retrieval, safe-tool isolation/audit and learning-loop blockers remain open.
- Commit: `ff468f2cd867be9cb74a534523a7fa2fbd711f14`.

## 2026-12-19 — Live readiness refresh
- The CORE UI now refreshes `/health` readiness on the same adaptive 4s-active / 20s-idle loop as the queue, so worker/checkpoint/store changes are reflected without reloading the page.
- Commit: `4a9b8b97bd2df04747232b16221aeeb64f977a4c`. No tests, CI, or deployment run.

## 2026-12-19 — Safe tool payload bounds
- `ToolExecutor` now enforces configurable UTF-8 JSON size limits on raw arguments, validated arguments, and handler results. Non-JSON values, non-finite numbers, and oversized payloads are rejected before results are returned to the caller.
- Defaults are 64 KiB for arguments and 256 KiB for results. This does not yet provide execution timeouts, process isolation, or a durable audit ledger; no operational tools are auto-registered.
- Commit: `f6d340e23c027b059d42160092b4d6501dba30f8`. No tests, CI, or deployment run.

## 2026-12-19 — Semantic retrieval prompt-injection boundary
- Semantic facts inserted into native generation context are now serialized as bounded JSON records with explicit data-only/untrusted-context instructions. Concept labels and relation values are source-controlled strings and are no longer interpolated as free-form prompt prose.
- Query matching now uses the same Unicode-aware token pattern as unified retrieval, avoiding punctuation-sensitive misses (for example, a query term followed by a comma).
- This is a prompt-framing defense, not a guarantee against prompt injection or a substitute for model-level safety training. Source-record content remains retrieval-only and is not injected into factual prompt context.
- Commits: `f9e0412b963dddecd7b29e3befc93ea579289724`, `30d3fffe2fb7cf90d0def950ab7ff5c7e6a8b2f7`. No tests, CI, or deployment run.

## 2026-12-19 — Detailed native readiness console
- Added a dedicated System readiness panel to the existing black/gold CORE UI. It displays deployment mode, resource-outbox state, and each reported cognitive checkpoint, durable memory/provenance/feedback/experience store, safe tool executor, native model bundle, image/video/autoencoder checkpoint, identity conditioner, and worker state.
- The panel renders missing dependencies from `/health` without treating configured routes as trained models or proof of live inference. Existing queue, cognition, Generate/Edit/Video, and gallery surfaces remain unchanged.
- Commit: `e3651dfbf6283478543e86265e1d13b49c2054f8`. No tests, CI, or deployment run.

# 24K AI CORE — Change Log

## 2026-12-18 — Native speech inference hardening
- Updated `src/core24k/gateway/app.py` so the optional native CTC speech-recognition path switches the active model to evaluation mode and runs logits + greedy decoding under `torch.inference_mode()`.
- Audio perception remains available without transcription; transcription is still correctly marked `not_trained` unless the active checkpoint explicitly advertises speech-recognition readiness.
- Commit: `a0310bc604e41c934396c1d964085e09966ad2cd`.
- No tests, CI, or deployment run.


## 2026-12-18 — Native conversation inference hardening
- Updated `src/core24k/cognition/agent.py` so native text generation explicitly switches the active model to evaluation mode and runs under `torch.inference_mode()`.
- This prevents autograd graph construction during ordinary conversation/generation and reduces avoidable inference memory retention. It does not create trained weights or prove runtime performance.
- Commit: `847dc95b2f00bfbe76a7e8bb8fa6b033819ce380`.
- No tests, CI, or deployment run, per project instruction.


## 2026-12-18
- Added `src/core24k/application.py` (commit `d9f294a7712ee1a75d76ed866d931561cfd46c0a`).
  - Composes the authenticated gateway and native Generate/Edit/Video worker.
  - Shares the same generation repository, private asset service, profile repository, and cognitive system.
  - Requires verified native checkpoints and an authenticated tenant context; no random weights or remote fallback.
  - Documents single-tenant worker scope; multi-tenant deployment must isolate workers or use the authenticated remote-worker transport.
- Threaded the optional `NativeReferenceConditioner` through:
  - `jobs/native_bundle.py` (commit `b9ecc52c9948693f0f1b5d4b448912eae334e3a1`)
  - `jobs/application.py` (commit `a347966f4c91683beb5f8f30cb5c949e38311887`)
  - `application.py` (commit `638724005c7a8e6e545a62fb421b518bc24a7b9f`)
  This makes a real trained face/pose conditioner injectable into both native image and video execution paths. No dummy conditioner or random projection was added.
- Added durable project state documents: `PROJECT_STATE.md`, `MODULE_REGISTRY.md`, `DECISIONS.md`, `KNOWN_ISSUES.md`, `NEXT_STEPS.md`.
- No tests, CI, or deployment run, per project instruction.

- Added `src/core24k/deployment.py` (commit `06b2ee9b2c86151c0e90754c7c4acc3826dc9201`): environment-driven provider loader and validated dependency contract; no embedded secrets/default providers.
- Added `src/core24k/asgi.py` (commit `6dcb16afcb5c7ec2cf2ea5296781838ebd1f572c`): Uvicorn ASGI entrypoint.
- Added `docs/DEPLOYMENT_COMPOSITION.md` (commit `44eedcd044bc3b9ce238bab600b0ef9f59371485`): exact provider requirements, startup command, and fail-closed boundaries.

- Queue contract integration (2026-12-18):
  - `gateway/app.py` rejects queued submissions if neither native nor distributed workers are configured; when the in-process native worker is active, queued requests must target its verified bundle (`model_id=default`).
  - `jobs/native_backend.py` independently rejects unsupported model IDs for both image and video execution.
  - `gateway/ui.html` no longer auto-selects a registry engine ID for the native queue; it keeps `default` selected and explains the separation between queued native-bundle jobs and direct registry-engine execution.
  - Commits: `6a2d6cb9973920871e6884c609f207a9acc9e246`, `9dc09114af1a9ea974c8730f9c072280d486b843`, `92e56959358454d0040840268f4b43ebbd0491f5`.
  - No tests, CI, or deployment run.

- Added `src/core24k/conditioning/native_reference.py` (commit `09953f78baeb29057aab4d2efaa1c4876e286023`), then refined in `1520bcade3dfebfc2afe3ee6183a6aa30b896542` and `0151ecfa02b674ef326d36f948d351a82fc26217`:
  - Trainable native visual token projection for general image, 512-D face identity, and full-body pose keypoints.
  - Tenant-authorized private asset reads and role-specific asset-kind enforcement.
  - Strict checkpoint/manifest/digest/architecture loading through the existing verified checkpoint loader.
  - Requires already-loaded face and pose extractors; no dummy extractors or untrained inference fallback.
- Updated `jobs/native_runtime.py` (commit `3e9fb2053f6cb07ed9c1f7a88cc7f20568b5bdf1`) to enforce the conditioner context dimension matches both native image and video models.
- Updated native reference token bounds to accommodate whole-body keypoint sets (commits `21b92842ef60a58f47bc9d9456c932dffd41e207` and `0151ecfa02b674ef326d36f948d351a82fc26217`).
- No tests, CI, or deployment run.

- Canonical identity path correction (2026-12-18):
  - Native visual conditioning now resolves face/pose reference IDs through the tenant-bound canonical identity profile and private asset loader; it rejects mismatched character/profile versions and raw face/pose asset IDs.
  - The gateway distinguishes general private asset references from canonical identity-reference IDs and validates profile ownership, reference role, rights attestation, and canonical profile match before enqueueing.
  - The UI now passes `identity_profile_version` through both queued and direct media requests and refuses to use unregistered face/pose uploads as canonical references.
  - Fixed malformed `source_rights_verified` mapping in the native image-generation route.
  - Commits: `7aabb7cd3e384f42120e754d7f327643b27b88d1`, `c4f9f759085457ad3640ac0f5d6894c8d86cda6a`, `087b94c96522a7eb8bcf9d022c702c8c5b1ca690`, `6455bfd12b6ec90c2710cda46a3dcfa9263bef73`, `8955b47a2088df22a384f31abfffa5c414a0fb10`, `bb7974fe2a262e6696d65434a6c3eb2ab8fd3631`, `05ba0bfa2e9c0e015845c65782dd645417960065`.
  - No tests, CI, or deployment run.

- Cognitive persistence and readiness integration (2026-12-18):
  - `NativeCognitiveSystem.with_postgres_memory` now always configures durable conversation history using PostgreSQL when supplied, or SQLite using the explicit conversation path / shared forecast database path as a local persistent fallback.
  - Unified app composition exposes the loaded native reference conditioner on app state.
  - `/health` now reports cognitive checkpoint, durable conversation/semantic/feedback/experience stores, native bundle/image/video/autoencoder checkpoints, native reference conditioner, and worker status independently of route capability flags.
  - CORE UI now displays checkpoint, memory, worker, image and video readiness rather than implying configured routes mean inference is ready.
  - Commits: `8729e32d1b074644a5e3e25694d1e35ef500718d`, `d3b7b3d9e9700eebbac21d485307972f11f5a9e3`, `9b97260a26c534489559e2d3753855c281a200b0`, `28160751f9aaf7ee41b097b04914d32a5a8e154a`.
  - No tests, CI, or deployment run.

- Pre-training application startup mode (2026-12-18):
  - `CoreDeploymentDependencies` now allows cognitive runtime, native model bundle and tenant worker context to be absent as a group.
  - `create_deployment_app` now starts the complete authenticated gateway/UI, durable job repository, profile service and private asset service in control-plane mode without random weights or mock workers. Inference and cognition endpoints remain unavailable until their real dependencies are supplied; job submission fails closed without a worker.
  - Native mode still requires cognitive runtime, verified image/video/autoencoder bundle, worker context and worker ID together.
  - `/health` exposes deployment mode.
  - Commits: `5f94d23595d6e48606ae8e2ff83a71d225387bfd`, `e1d1c09445a384ee65b9d383743915c2e1b84485`, `0665e323d53a28048935c11ec1a65e2f6398b633`.
  - No tests, CI, or deployment run.

- Safe tool execution gateway integration (2026-12-18):
  - Added authenticated `POST /v1/cognition/tools/execute` using the existing `CognitiveToolCallBody` and typed `ToolInvocation`.
  - The route delegates only to the injected server-side executor; closed registry, tenant scopes, explicit approval tokens and argument validation remain enforced by the existing safety runtime. No shell, eval, arbitrary code, or default tools were added.
  - `NativeCognitiveSystem.with_postgres_memory` now accepts a deployment-owned `tool_executor` and passes it into the integrated cognitive system.
  - Health readiness reports whether a safe tool executor is configured.
  - Commits: `7362bbecfa9a7bfb293052e280a839b252f28b91`, `28df61083dd7aa79d20446dcfaa0f099127c0fe4`, `de5f3ac2e88e8a52d4457cc5484d9fa2de9c1b64`.
  - No tests, CI, or deployment run.

- Hybrid retrieval and durable source provenance (2026-12-18):
  - Unified retrieval now computes corpus-aware BM25 lexical scores across candidate memories and fuses independent semantic-relation, evidence, verified-episode and source-record channel ranks using reciprocal-rank fusion.
  - Added `PostgresProvenanceMemory`: append-only tenant-scoped records with rights/license/provenance metadata, tags, confidence, and tenant-authenticated retrieval.
  - Integrated provenance storage into `NativeCognitiveSystem.with_postgres_memory`; it uses the supplied provenance connection factory or the primary PostgreSQL connection factory.
  - Propagated authenticated tenant context from `NativeCognitiveSystem.retrieve_unified_memory` through `CognitiveMemory.retrieve_unified` to persistent provenance retrieval.
  - Health readiness reports persistent provenance source-store configuration.
  - Commits: `15d3dd2aa8dfc9f88d87339f2c505fb8a5d3c4cb`, `4273dbdd713d7f54f11287e2c10638c751f7c76d`, `417cd6b1961f9031b36fc82ad3af8a2b3ea43c16`, `2e4670c74a243486b388f9f801914dfe7ea88a36`, `d21a3090e6d99b01cf313136d45c9d4e655e494b`, `db3697ea3bcb8257620db221b7529ba334661cdc`, `701443e97fdb7391abd4961fa171321206434ae8`, `fcb02d8e4a20600a6eae4a7b6a51d08cd12bfd61`, `9a66576f2f7e0ae0eb9bd30c147b99135f04d37a`, `29cd37d7b83677795971e4f3e6a5597fcf7a4c2a`, `292faafdfe4ab6dcc89fb302d9bb1813dd631a1b`.
  - No tests, CI, or deployment run.

- Authenticated source ingestion (2026-12-18):
  - Added `NativeCognitiveSystem.remember_source_record`, which stamps the authenticated tenant and timestamp and persists rights-attested source material through the configured provenance store.
  - Added `POST /v1/cognition/memory/records` with bounded content and metadata fields, explicit rights attestation, license/provenance fields, tags and confidence.
  - This records a user's rights attestation; it does not claim independent legal verification.
  - Commit: `43a4d4d22bce0f5280f77c547eada5fdcad765e9`, `4c279eb4a045b9d476cfa8465222936a4956de7c`.
  - No tests, CI, or deployment run.


## 2026-12-18 — Durable audio experience ingestion
- Updated `src/core24k/gateway/app.py` so rights-attested audio turns are ingested into the existing native associative memory when that store is configured.
- The experience is linked to the private audio asset by asset ID, uses the user's explicit rights attestation and content digest as provenance metadata, and includes the normalized waveform. The response explicitly reports whether associative-memory persistence occurred or was not configured.
- Audio remains privately stored when associative memory is not configured; no transcript is invented when ASR is untrained.
- Commit: `164a43fd20108e0dffaef9df6f022553cc92c639`.
- No tests, CI, or deployment run.


## 2026-12-19 — Explicit application readiness contract
- Updated `GET /health` in `src/core24k/gateway/app.py` to preserve liveness status while separately calculating `readiness.ready` and `readiness.missing_components` from the existing checkpoint, persistence, tool-executor and worker signals.
- This distinguishes a reachable control-plane gateway from a deployment ready for full native execution; it does not mark untrained/missing models as ready.
- Commit: `24f6c74f0b05cccd1ce9861724d8e81748e2687f`.
- No tests, CI, or deployment run.


## 2026-12-19 — Incremental job-event polling
- Extended `GET /v1/jobs/{job_id}/events` with validated `after_sequence` and bounded `limit` parameters, plus `next_after_sequence` and `has_more` response fields. Clients can poll only new lifecycle events instead of retrieving the full timeline each time.
- Existing tenant/owner authorization and event-field allow-list remain in force.
- Commit: `617bec7c36cca7c548902916004429af72073938`.
- No tests, CI or deployment run.


## 2026-12-19 — Client-ready job lifecycle contract
- Extended the public job serializer in `src/core24k/gateway/app.py` with truthful lifecycle metadata (`phase`, `terminal`, and `progress`). Progress is intentionally `null` while queued/running because the worker currently exposes no measured step-level progress; only successful completion reports 100%.
- Added self/events/cancel navigation links pointing only to endpoints that exist. No speculative result URL is exposed.
- Commits: `8cfaaa9b4621a21bcc2b0af08468e8b97cbff63b`, `5da3666e3eacabf850fa4d4803d8b177640d780e`.
- No tests, CI or deployment run.


## 2026-12-19 — Authenticated private job-result retrieval
- Added `GET /v1/jobs/{job_id}/result` to `src/core24k/gateway/app.py`. It first resolves the job through the authenticated owner's repository scope, requires a succeeded job, accepts only opaque `private-asset://` result references, reads through `PrivateAssetService`, and verifies the result asset belongs to the job's profile and is a native image/video.
- Responses are streamed with private/no-store and nosniff headers. The job serializer advertises the result link only after success.
- Commits: `12904d071d20a7bb737e0e259b3aed29ae6198e6`, `5125e1349b1a5aa2b619f8a36a3777c7f80b8a38`.
- No tests, CI or deployment run.


## 2026-12-19 — UI wired to job result and activity APIs
- Updated `src/core24k/gateway/ui.html` job cards to consume the authenticated job response's lifecycle metadata and navigation links.
- Completed jobs now preview media through `/v1/jobs/{job_id}/result` rather than incorrectly treating the `private-asset://` result URI as an asset ID. Image and video MIME types are handled explicitly.
- Job cards also show the latest lifecycle activity from the existing events endpoint. The UI continues to show progress as unreported until a worker supplies measured progress; it does not fabricate percentages.
- Commit: `142a06cf2be04947af6da0b9da7ba40ecb0c7bea`.
- No tests, CI or deployment run.


## 2026-12-19 — Queue UI repair and incremental activity updates
- Fixed a runtime reference error in `src/core24k/gateway/ui.html` job rendering: the renderer appended an undeclared `meta` element, which could stop the queue from rendering. It now creates the metadata node before appending it.
- Connected active queued/running job cards to the existing cursor-based `/events` endpoint, polling only new events every four seconds and clearing old pollers when the job list is re-rendered.
- Commits: `ef30e66d92a37a4c99e3b39f95e5a5eb59f294e6`, `1900b41b86319ca8f82573bd22e110a88bb3aa17`.
- No tests, CI or deployment run.


## 2026-12-19 — Private result UX and adaptive queue refresh
- Added a download action beside authenticated private image/video previews in the job queue. Blob URLs are tracked and revoked when the queue is re-rendered, preventing repeated refreshes from leaking object URLs.
- Queue refresh now adapts: 4-second polling while queued/running jobs exist, 20-second refresh while idle, and pauses while the document is hidden.
- Commits: `09307026b1d5803facb3c715678716bac24652c9`, `fd4be5345116564d533b845966ac3a948d17d16d`, `102cc40e916ba8b7a2cb1fdc81f37c01fc4c2c30`.
- No tests, CI or deployment run.


## 2026-12-19 — Gallery lifecycle and actionable job errors
- Private gallery preview object URLs are now tracked and revoked before gallery refresh, avoiding accumulated browser resources during repeated navigation/refresh.
- Job error cards now provide concise operation-specific guidance for known backend-unavailable, native image/video inference, reference-conditioning, profile, and cancellation codes; unknown codes retain a safe generic instruction.
- Commit: `c5878928140f351273aa1a5f1f79fd8e32e4537c`.
- No tests, CI or deployment run.


## 2026-12-19 — Measured native inference progress
- Added lease-validated `report_progress` to the job repository contract, in-memory adapter and SQLite repository. Progress is persisted as ordered `job.progress` lifecycle events, scoped to the current worker attempt and owner/tenant lease.
- Added `WorkerExecutionContext.report_progress(step,total,now)`: it renews the lease, checks cancellation through the heartbeat path, and emits monotonic measured percentages. Native image/edit and video samplers now report each completed denoising step; completion remains 100% only after successful result storage.
- Queue cards now parse authenticated progress events and display the current attempt's measured percentage. Retries reset their progress baseline.
- Commits: `fef28c0`, `cc9c68c`, `c28a2bd`, `ba536d1`, `09781ac`, `23950f1`, `42bc2a5`, `892b037`.
- No tests, CI or deployment run.


## 2026-12-19 — Gallery declaration repair and retry progress reset
- Repaired an invalid duplicated `async` token in the private gallery loader declaration that would have prevented the UI script from parsing.
- When a new `job.claimed` event arrives, the job card now resets the visible progress indicator to 0% until the new attempt emits its first measured sampler step.
- Commit: `fb50acf2ecf2b1f98b9a909bac87cfaf5c703f6a`.
- No tests, CI or deployment run.


## 2026-12-19 — Job API now exposes measured progress
- Added `_public_job_with_progress`, which derives the public lifecycle percentage from the latest `job.progress` event after the most recent `job.claimed` event. This prevents a retry from inheriting stale progress.
- Both `GET /v1/jobs` and `GET /v1/jobs/{job_id}` now expose the measured percentage in `lifecycle.progress`; successful jobs remain 100%, and queued jobs without an active attempt remain unknown.
- Commit: `4b363cd4dcb4e573899884936ae7f36d216a40c8`.
- No tests, CI or deployment run.

## 2026-12-19 — crash recovery and resource redispatch
- SQLite and PostgreSQL now reset stale resource-outbox dispatch state when a worker lease expires and the generation job is requeued.
- Retryable worker failures now reset the same outbox row to pending at the job's retry availability time.
- Recovery clears stale outbox lease/error metadata and revives dead dispatch rows only for jobs that remain eligible for retry.
- No tests, CI, or deployment run.

## 2026-12-19 — Durable cognitive learning scheduler
- Added `PostgresLearningRunStore` with tenant RLS, idempotent run identity, atomic claims, fencing tokens, lease heartbeat, retry/terminal state and bounded run summaries.
- Added `run_learning_cycle_once` and optional deployment-provider injection; periodic runs never train or activate candidates implicitly.
- Added PostgreSQL migration `0036_learning_run_scheduler.sql`.
- Source integration only; no tests, CI, or deployment run.

## 2026-12-19 — Durable verified episodic memory
- Added append-only PostgreSQL storage for verified episodes, tenant RLS, exact context scoping, payload digests and idempotent replay validation.
- Integrated persistence and scoped restoration into the cognitive system and retrieval/consolidation paths. Added migration `0037_verified_episodic_memory.sql`.
- Source integration only; no tests, CI, or deployment run.

## 2026-12-19 — Durable character profile repository
- Added PostgreSQL-backed profile CRUD with forced tenant RLS, owner checks, and trusted code-owned system templates.
- Added migration `0038_character_profiles.sql`; deployment provider can inject the adapter through the existing profile repository contract.
- Source integration only; no tests, CI, or deployment run.

## 2026-12-19 — Queue-time canonical identity pinning
- Queued jobs with face/pose references now persist the exact canonical identity profile version resolved at submission, preventing latest-version drift while a job waits in the queue.
- Source integration only; no tests, CI, or deployment run.

## 2026-12-19 — Validated memory reranker contract
- Added optional bounded reranking to unified retrieval with tenant/context checks, full candidate coverage, duplicate/index validation and finite normalized scores.
- Added health/UI readiness visibility; trained provider and benchmark remain open.
- Source integration only; no tests, CI, or deployment run.

## 2026-12-19 — Associative memory readiness
- Added explicit readiness reporting for the native multimodal associative-memory path backed by the PostgreSQL neural-memory repository.
- Clarified that this is distinct from the optional trained text-embedding/vector-index provider.
- No tests, CI, or deployment run.

## 2026-12-19 — Authenticated learning-cycle operations API
- Added tenant/model-scoped learning-cycle trigger and run-status endpoints backed by the PostgreSQL run ledger.
- Deployment must provide a stable learning worker ID; API-triggered cycles reconcile and consolidate only, with no implicit training.
- No tests, CI, or deployment run.

## 2026-12-19 — Learning run history API
- Added bounded tenant/model-scoped PostgreSQL run history and an authenticated list endpoint; per-run status now includes lease owner and expiry.
- No tests, CI, or deployment run.

## 2026-12-19 — Typed identity-store deployment wiring
- Added `identity_connection_factory` to the deployment dependency contract and pass it through the unified gateway composition so PostgreSQL identity reference/profile adapters can be constructed centrally.
- Face/pose extractors, private assets and identity model readiness remain deployment-owned. No tests, CI, or deployment run.

## 2026-12-19 — Learning operations UI
- Added a compact panel to the existing CORE cognitive console for idempotent learning-cycle triggers, run-ID renewal and recent run history.
- The UI triggers reconciliation/consolidation only; no model training or activation control was added. No tests, CI, or deployment run.

## 2026-12-19 — Candidate and promotion reporting
- Added tenant-scoped candidate/active-version status and promotion-history API, including baseline and candidate evaluation metrics.
- Added candidate and promotion history display to the existing Learning operations panel. No training or activation control was exposed. No tests, CI, or deployment run.

## 2026-12-19 — PostgreSQL dense memory index
- Added a tenant/context/encoder-fingerprint scoped pgvector adapter with HNSW retrieval and append-only rows.
- Source chunks are indexed after durable provenance writes; both provenance and dense indexing validate idempotent retries and rights metadata. Added migration `0039_dense_memory_vectors.sql`.
- The trained embedding encoder remains deployment-supplied. No tests, CI, or deployment run.

## 2026-12-19 — Degraded readiness diagnostics
- The UI now keeps rendering component readiness on degraded-but-live health responses and preserves the degraded gateway indicator instead of hiding diagnostics. No tests, CI, or deployment run.

## 2026-12-19 — PostgreSQL migration manifest
- Added the ordered migration manifest through 0039, including module prerequisites, pgvector requirements and deployment role guidance.
- No tests, CI, or deployment run.
\n## 2026-12-19 — Unified PostgreSQL cognitive-store defaults
- The integrated cognitive system now defaults forecast, feedback, semantic, conversation and experience stores to the supplied PostgreSQL connection factory.
- Explicit SQLite paths remain an opt-in local-development fallback; provenance, verified episodic and associative memory continue using PostgreSQL.
- No tests, CI, or deployment run.
\n## 2026-12-19 — Ed25519 checkpoint manifest support
- Added canonical Ed25519 manifest signing and optional trusted public-key verification for native image, video and autoencoder checkpoints.
- Exported signing helpers and documented training-side key handling. No trained artifacts or keys were added. No tests, CI, or deployment run.
\n## 2026-12-19 — Checkpoint signature readiness
- Added per-checkpoint manifest-signature verification state and `/health` + UI reporting for the complete native image/video/autoencoder bundle.
- No tests, CI, or deployment run.
\n## 2026-12-19 — Signed checkpoint deployment gate
- Added an explicit deployment setting that fails startup unless all native image/video/autoencoder checkpoint manifests were verified against the trusted Ed25519 public key.
- Local-development default remains opt-in; production provider must enable it. No tests, CI, or deployment run.

## 2026-12-19 — Concrete production provider and identity runtime wiring
- Added a built-in OIDC/JWKS + PostgreSQL + private S3 environment provider with migration/RLS preflight and S3 Block Public Access enforcement.
- Added optional PostgreSQL remote-worker scheduling with per-worker HMAC secrets, durable nonce replay protection and a separate BYPASSRLS outbox relay role.
- Added provider-side checksum-verified YuNet/AuraFace and rights-attested ONNX whole-body pose wiring, including canonical body-geometry landmark extraction; durable identity storage can now be configured without pretending extractors are trained/available.
- Expanded health/readiness and the existing UI to expose deployment storage, scheduler and identity-extractor readiness. Updated the master checklist and known-issues register.
- No tests, CI, merge or deployment run.

## 2026-12-19 — Bubblewrap safe-tool process isolation
- Implemented Linux Bubblewrap child execution with user/PID/UTS/IPC namespaces, deny-by-default network and writable workspace, cleared environment, read-only runtime/source mounts, dropped capabilities, resource limits and a parent-enforced timeout.
- Added a factory that composes the isolated runner with the durable PostgreSQL tool audit sink. Tool registry, scopes and one-use approvals remain deployment-provided; no operational tools are registered by default.
- No tests, CI, or deployment run.

## 2026-12-19 — Cognitive provider helper factories
- Added environment-backed factories for the PostgreSQL learning-run ledger/stable worker ID, fingerprint-bound pgvector dense retriever and PostgreSQL-audited Bubblewrap tool executor.
- Factories preflight required schema/privileges and fail closed when prerequisites are missing; they do not fabricate models, encoders, rerankers, tenant runtime or operational tools.
- No tests, CI, or deployment run.

## 2026-12-19 — Per-tenant cognitive gateway factory
- Added bounded tenant-keyed cognitive system caching and tenant-binding validation.
- Routed conversation, audio, learning, memory and tool APIs through the authenticated tenant's cognitive system; added health readiness snapshots for cached tenant runtimes.
- Added deployment-provider support for a trusted tenant cognitive builder and optional durable learning-run ledger. Native worker context remains explicitly single-tenant.
- No tests, CI, or deployment run.

## 2026-12-19 — Native bundle deployment provider
- Added environment-driven loading of the native image/video/VAE bundle with exact architecture config matching, checkpoint digest/state validation and optional mandatory Ed25519 signature verification.
- Added a verified tenant worker-context provider hook, stable worker identity and an optional native reference-conditioner provider hook.
- Native worker composition remains disabled until actual trained artifacts, trusted worker context and compatible runtime dependencies are supplied. No tests, CI, or deployment run.

## 2026-12-19 — Private temporal pose-sequence pipeline
- Added migration 0040 and rights-attested tenant-private MP4 pose-sequence ingestion.
- Added queue-time asset ownership/profile checks and bounded local ffmpeg decoding to frame-aligned ONNX pose keypoints.
- Connected upload and selection to the existing Video UI; no native projection weights were fabricated. No tests, CI, or deployment run.

## 2026-12-19 — Pose decoder sandbox and profile binding
- Moved untrusted MP4 decoding into a Bubblewrap user/PID/network namespace with only the private input directory mounted read-only.
- Added profile ID propagation through queued inference and profile-scoped pose-sequence loading; ambiguous subject tracking fails closed.
- No tests, CI, or deployment run.

## 2026-12-19 — Safe-tool payload controls
- Added bounded recursive JSON validation for tool inputs and outputs, mandatory result validators for mutating/external tools, and an explicit untrusted-result marker in tool execution responses.
- No tests, CI, or deployment run.

- Added a rights/provenance-aware native identity/pose projection training batch, supervised alignment objective, guarded optimizer step, and checkpoint promotion contract. This is training infrastructure only; no trained weights or dataset rights are claimed.

- Added native text dense-encoder and memory-reranker adapters, rights/provenance-aware contrastive and supervised training batches, guarded optimizer steps, and checkpoint/evaluation promotion requirements.


## Native retrieval lifecycle

- Added bounded dense-encoder and optional reranker training orchestration with train/held-out record separation, best in-memory state restoration and state digests.
- Added held-out ranking metrics (Recall@1/5, MRR, NDCG@5) with rights/provenance checks and tenant-scoped reranker evaluation.
- Exported both APIs from `core24k.training`. No checkpoint was written or promoted; no tests, CI or deployment were run.


## Retrieval integration hardening

- Capped unified cognitive reranking batches at 128, matching the native adapter's accepted candidate bound and preventing an integration-time rejection.
- Hardened native retrieval training so optimizer parameter ownership is checked for dense-only and joint runs, dense/reranker training records cannot overlap, and dense/reranker models cannot share trainable parameters in one run.
- No tests, CI or deployment were run.

- Corrected Recall@1 to use item-level recall (relevant items retrieved divided by all relevant items), consistent with Recall@5 rather than hit-rate semantics.

- Hardened held-out reranker evaluation: exact score coverage, sequence shape, and finite [0,1] score bounds are checked before metrics are computed.

## Native video output contract hardening

- Reject invalid frame/FPS types and enforce exact generated batch/channel/spatial dimensions plus finite frame values before evaluation and artifact encoding.
- No tests, CI or deployment were run.


## 2026-12-21 — Native video resource and artifact bounds

- Added a total frame-pixel budget in addition to the per-frame limit, checked before model inference.
- Required even frame dimensions for yuv420p MP4 output and validated FPS at the encoder boundary.
- Added a configurable encoded-artifact byte ceiling checked during frame writing and before reading the completed temporary file into memory.
- No tests, CI, model inference, codec execution or deployment were run.


## 2026-12-21 — Native image artifact bounds

- Added strict positive-integer validation for image pixel, encoded-byte and inference-step limits.
- Added integer request-dimension checks and a configurable PNG artifact-size ceiling (128 MiB by default), checked before private storage without copying the buffer to measure it.
- No tests, model inference, image encoding or deployment were run.


## 2026-12-21 — Native image encoder memory reduction

- Changed PNG preprocessing to normalize and quantize the CPU float32 image buffer in place before a single RGB uint8 conversion, avoiding multiple full-resolution float intermediates.
- No tests, CI, model inference, image encoding or deployment were run.


## 2026-12-21 — Native image conditioning validation

- Reject non-finite floating-point values in visual context, visual masks and visual input tensors before model inference.
- Enforce strict integer types for direct pipeline calls' dimensions, seed and sampling steps.
- No tests, CI, model inference or deployment were run.


## 2026-12-21 — Identity and pose reference input hardening

- Validate canonical image-reference asset field types, rights flag and provenance before extraction.
- Require finite floating-point face embeddings and pose tensors with exact shapes for image and video conditioning.
- Require strict integer frame counts in the video reference resolver.
- No tests, CI, extractor inference or deployment were run.

## 2026-12-21 — Native audio/video and speech synthesis boundary hardening
- Audio/video preprocessing now rejects invalid resource-limit types and non-finite duration bounds; upload payloads require exact byte buffers.
- Native TTS validates finite bounded synthesis controls, tokenizer token IDs, and finite non-empty mono vocoder output before WAV encoding.
- Source-only changes. No tests, model inference, CI, or deployment were run.

## 2026-12-21 — Native speech recognition output contract
- Recognition now rejects malformed/non-floating logits, empty time dimensions, unbounded checkpoint/approval identifiers, and decoder outputs that do not contain exactly one transcript string.
- Source-only hardening; no checkpoint inference, tests, CI, or deployment were run.

## 2026-12-21 — Native media decoder hard ceilings
- Audio: cap configurable upload size, duration, and sample-rate range to explicit hard limits.
- Video: cap upload size, duration, frame count, output frame size, and source pixel budget; validate dimensions from metadata and decoded frames.
- Source-only changes. No tests, decoding runs, CI, or deployment were performed.

## 2026-12-21 — Native speech synthesis model-output integrity
- Require parameterized acoustic and vocoder modules on the same device; validate token IDs against the acoustic vocabulary.
- Validate finite, non-empty mel features and finite waveform output, with a ten-minute hard output duration cap before WAV serialization.
- Source-only hardening. No tests, model inference, CI, or deployment were run.

## 2026-12-21 — Native media absolute duration ceilings
- Audio and video decoders now enforce an absolute ten-minute duration ceiling independent of caller-supplied settings. Audio also checks the resampled sample budget before interpolation allocation.
- Source-only changes. No tests, media decoding, CI, or deployment were run.

## 2026-12-21 — Native video engine contract hardening
- Enforced absolute native engine ceilings for frames, per-frame/total pixels, encoded bytes and inference steps. Validated tenant identity, tokenizer tensors/masks, and exact finite normalized RGB model output before evaluation and artifact encoding.
- Source-only. No tests, generation, CI, or deployment were run.

## 2026-12-22 — Identity, edit, temporal and dataset boundary hardening
- Hardened tenant-scoped image/video reference conditioning, private edit asset validation, protected-pixel preservation contracts, temporal signal input validation and rights-cleared multimodal training record/batch budgets.
- Source-only changes. No tests, model inference, CI or deployment were run.

## 2026-12-22 — Canonical identity and native image engine hardening
- Tightened immutable character profile and reference registration validation, including bounded IDs, exact version types, view enums, quality scores and rights provenance.
- Added native image engine absolute resource ceilings, principal/tenant binding, stride-aligned dimensions and decoded VAE output range validation; hand-pose evaluator thresholds reject non-numeric coercions.
- Source-only. No tests, model inference, CI or deployment were run.

## 2026-12-22 — Safe tool sandbox boundary hardening
- Removed coercive sandbox resource and principal parsing; enforce exact request schema and bounded argument count. Bubblewrap now rejects non-finite timeout values and malformed argument mappings.
- Tool specs require tuple scopes and exact approval booleans; executor byte limits have absolute ceilings and malformed authorization responses are recorded as denials.
- Source-only. No sandbox execution, tests, CI or deployment were run.

## 2026-12-22 — Private media storage boundary hardening
- Image sanitizer now enforces exact integer resource limits within absolute ceilings and exact byte input. Native artifact storage validates payload bytes, media type and bounded string metadata before persistence.
- Source-only. No uploads, tests, CI or deployment were run.

## 2026-12-22 — Bounded document text extraction
- Added local-only UTF-8 text/Markdown, PDF and DOCX extraction with upload/page/archive/XML/text budgets and malformed/encrypted/unsafe container rejection. Exported the extraction contract from the data package.
- No OCR, tests, document execution, CI or deployment were run.

## 2026-12-22 — Document extraction and synchronized media contracts
- Added bounded local document extraction for UTF-8 text/Markdown, PDF and DOCX; exported its API.
- Added immutable timestamped audio/video track contracts, overlap/order validation, bounded synchronization tolerance and lookup helpers; exported the API.
- No OCR, media decoding, tests, CI or deployment were run.

## 2026-12-22 — Document ingestion connected to CORE memory
- Added `NativeCognitiveSystem.ingest_document_experience`: bounded local text/PDF/DOCX extraction is routed through existing tenant authorization, provenance/rights validation, tokenizer and durable experience memory flow.
- No OCR, tests, inference, CI or deployment were run.

## 2026-12-22 — Canonical face/pose rights gate
- Image and video conditioning now require canonical-bank membership, verified rights provenance and matching character ownership for both face and pose references before private asset loading.
- Source-only. No tests, model inference, CI or deployment were run.

## 2026-12-22 — Multimodal envelope tool and media type validation
- Enforced immutable typed video frame tuples, explicit audio task enums, bounded document metadata and finite JSON-object validation for untrusted assistant tool-call proposals.
- Source-only. No tests, tool execution, CI or deployment were run.
