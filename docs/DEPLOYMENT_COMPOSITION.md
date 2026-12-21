# 24K AI CORE — Deployment Composition

## ASGI start point

The application now has one supported ASGI entrypoint:

```bash
CORE_DEPLOYMENT_PROVIDER=your_package.deployment:build_core_dependencies \
  uvicorn core24k.asgi:app --host 0.0.0.0 --port 8000
```

Install the project with its API, training, PostgreSQL, image, audio and storage
extras appropriate to the selected deployment. Do not expose the service
publicly until TLS, reverse-proxy limits, authentication, and storage policies
are configured.

## Deployment provider contract

The provider is deployment-owned code. Its zero-argument factory must return
`core24k.deployment.CoreDeploymentDependencies` and construct:

1. A real `IdentityVerifier` backed by the selected identity provider, with
   issuer and audience values matching the token verifier.
2. One durable `GenerationJobRepository` shared by the gateway and worker.
3. A tenant-aware `ProfileRepository` and `PrivateAssetService`.
4. A loaded `NativeCognitiveSystem` whose active cognitive checkpoint has been
   verified and whose tokenizer/ontology match that checkpoint.
5. A `NativeModelBundle` loaded with `load_native_model_bundle`; image, video,
   and autoencoder checkpoints must pass manifest, digest, architecture and
   config validation.
6. A tenant-authenticated `PrincipalContext` for the worker. The current
   in-process worker is single-tenant. Do not reuse one tenant context across
   multiple users.
7. A stable worker identifier and, when available, the trained
   `NativeReferenceConditioner` implementation.

Use the same database configuration and repository instance for gateway
submission and worker consumption. A deployment that uses PostgreSQL should
use the PostgreSQL job, profile/identity, metadata and audit adapters plus
private object storage. SQLite is single-host only.

## Fail-closed behavior

- Missing provider configuration raises a startup error.
- Missing or invalid credentials/checkpoints must prevent startup.
- No development token verifier, random weights, mock image generator, public
  object bucket, or remote paid provider is silently selected.
- The worker context must be tenant-bound and isolated.
- The deployment provider must not return a mock or in-memory repository for
  production.

## Current limitation

This entrypoint standardizes how the application is assembled; it does not
supply an identity vendor, database credentials, GPU, datasets, or trained
model weights. Those are deployment-owned resources and must be provided
before native inference can run. The first-party gateway and worker are now
composed by CORE itself; no tests or deployment are performed as part of this
construction change.

## Job queue contract

The first-party queued native worker uses the verified model bundle loaded at
application startup. Until multiple native bundles are explicitly registered
and routed, queued Generate/Edit/Video jobs must use `model_id=default`.
Registered direct-engine IDs are not silently treated as aliases for the
native bundle. If neither an in-process native worker nor a distributed worker
scheduler is configured, the gateway rejects job submission instead of
creating work that can never be claimed.

## Native visual reference conditioner

The optional `reference_conditioner` can be created with
`load_native_reference_conditioner` from
`core24k.conditioning.native_reference`. The loader requires:
- a `NativeReferenceConfig` whose context dimension matches both image and
  video DiT text-context dimensions;
- a checkpoint and JSON manifest for architecture
  `24k-native-reference-projection`, revision `1`, with SHA-256 digest and
  at least one completed training step;
- a configured, verified face identity extractor and whole-body pose extractor.

The adapter enforces tenant-authorized private asset reads and expected asset
roles. It is not inference-ready without the trained projection checkpoint and
the face/pose extractor dependencies. The queued native UI currently passes
private asset references; canonical character profile/version resolution must
still be connected to the queued job contract before identity locks can be
claimed as active in that path.

## Canonical identity dependencies for native reference conditioning

When constructing `load_native_reference_conditioner`, supply:
- `PrivateAssetIdentityReferenceLoader(assets=private_asset_service, reference_bank=identity_reference_bank)`;
- the same tenant-scoped-capable identity profile registry used by the gateway;
- verified face and pose extractors;
- the trained reference projection checkpoint and manifest.

The native worker accepts canonical reference IDs, not the underlying asset IDs,
for `face_reference_id` and `pose_reference_id`. Each request must include
`character_id`; it may include `identity_profile_version` to pin an immutable
profile version. The gateway and worker independently confirm that the selected
IDs are the canonical references for that character/version. General image
references remain private asset IDs and cannot be face/pose/audio assets.

## Cognitive learning trigger

`NativeCognitiveSystem.run_learning_cycle(...)` is the single source-level trigger for a bounded learning pass. A deployment scheduler may supply a stable worker ID to reconcile the PostgreSQL observation journal, persist verified experience consolidation for the exact tenant/model context, and optionally pass a corpus plus explicit train-split example IDs and candidate version for held-out training/promotion gating. Candidate activation is opt-in. The method does not infer training data from conversations. A production deployment must provide a durable scheduler with idempotent run IDs, lease ownership, retry policy and run history; the CORE source does not start an unconfigured background trainer.

## Safe tool audit and execution dependencies

Apply PostgreSQL migrations `0034_tool_audit_ledger.sql` and `0035_provenance_memory_rls_immutability.sql` before enabling tool execution or source ingestion. Migration 0035 creates/locks down the provenance table with tenant RLS and an immutable trigger. Construct the allowlisted registry and server-side authorizer, then use `build_postgres_tool_executor(registry, authorizer, connection_factory=..., execution_boundary=...)` from `core24k.tools`. This factory installs the tenant-scoped append-only audit sink. Every accepted invocation writes a `started` event and a terminal `succeeded` or `failed` event; authorization and argument-validation denials are also recorded. Only payload digests and bounded metadata are stored, never raw arguments or tool results.

The tool executor refuses all invocation when the durable audit sink is absent. Mutating and external tools additionally fail closed unless a deployment-owned isolated execution boundary is injected. That boundary receives and must enforce each tool's declared timeout (5s default, max 300s), CPU budget (5s default, max 300s), memory budget (256 MiB default, 16–4096 MiB), explicit network/filesystem booleans (both false by default), and result-size cap. Do not register shell or arbitrary-code tools.

## Dense retrieval provider

Source ingestion at `/v1/cognition/memory/records` splits rights-attested text into bounded overlapping chunks, preserves source SHA-256, chunk index/count and original character offsets, and writes the batch atomically through the configured provenance store. The response includes the first chunk ID, all chunk IDs and the chunk count. The PostgreSQL provenance adapter implements the batch transaction; local in-memory development uses the same batch contract.


The cognitive memory API accepts an optional deployment-owned `DenseMemoryRetriever`. The provider must use a trained/validated encoder and tenant-filtered vector index, and return bounded `DenseMemoryCandidate` records that explicitly echo the authenticated tenant ID and exact memory context reference, with rights-verified source metadata and finite similarity scores. CORE rejects cross-tenant or cross-context results. The CORE validates the candidate contract and fuses dense results as a distinct retrieval channel while retaining their unverified-claim epistemic status. No untrained or synthetic embeddings are substituted. The readiness API and UI report whether the provider is configured.

## Cognitive persistence and readiness

When using `NativeCognitiveSystem.with_postgres_memory`, supply
`conversation_connection_factory` for multi-host PostgreSQL conversation
history. For a local single-host composition, the method now always creates a
durable SQLite conversation store using `conversation_database_path` or the
configured forecast database path. It no longer silently defaults to only
process-local conversation history.

`GET /health` reports route capabilities separately from readiness:
- cognitive checkpoint resolved from the active model runtime;
- durable conversation, semantic, feedback, experience and tool-audit stores;
- trained dense memory retrieval provider presence;
- native model bundle and image/video/autoencoder checkpoint presence;
- native reference conditioner presence;
- native worker running state.

A route being present or a dependency being configured is not equivalent to a
trained checkpoint being loaded or a worker running.

## Starting the complete app before training

The deployment provider may omit the native model bundle, cognitive runtime,
worker context and worker ID together. In this case `create_deployment_app`
starts the authenticated CORE control plane: UI, job repository, profiles and
private asset APIs. It does not create mock models or a fake worker. Cognitive
and media inference routes report unavailable, and queued generation is
rejected unless a real distributed worker scheduler is configured.

To enable in-process native execution, supply all four together:
`cognitive_system`, a verified `model_bundle`, tenant-bound
`worker_context`, and stable `worker_id`. Partial native configuration is a
startup error. This permits the software application shell to be deployed and
prepared before training, while inference remains explicitly not ready.


## Durable learning-cycle scheduling

For PostgreSQL deployments, apply migration `0036_learning_run_scheduler.sql`
and construct `PostgresLearningRunStore(connection_factory)` in the trusted
deployment provider. Pass it as `learning_run_store` in
`CoreDeploymentDependencies`; the composition root exposes it at
`app.state.cognitive_learning_run_store` for the deployment's scheduler or
operator service.

Use `core24k.learning.run_learning_cycle_once` with a stable caller-generated
`run_id`, the authenticated `PrincipalContext`, exact model/context scope,
and a stable worker ID. The runner atomically claims the run, renews its
fencing-token lease while the cycle executes, and persists only a bounded
summary. Repeating the same run ID returns the existing state rather than
re-running a completed cycle. Expired leases can be reclaimed; stale workers
cannot commit after a newer claim. Inspect history/state with
`PostgresLearningRunStore.get(...)`.

This scheduled path deliberately does not accept a training corpus, train-split
IDs, or activation request. Candidate training and promotion remain a separate
explicitly reviewed operation. The deployment still owns schedule cadence,
authenticated tenant selection, database credentials, retention, alerting and
operator-facing status. Migration 0036 and a configured store are required;
the source does not start an autonomous scheduler.
 
## Durable verified episodic memory

`NativeCognitiveSystem.with_postgres_memory` now constructs `PostgresEpisodicMemoryStore` from `episodic_connection_factory` (or the main PostgreSQL connection factory). Apply migration `0037_verified_episodic_memory.sql` before startup. Verified episodes are appended under the authenticated tenant and exact model context, then restored at startup and before unified retrieval/consolidation. The table is forced through tenant RLS and immutable after insertion. Ordinary dialogue and unverified episodes are not silently promoted into this ledger.

## Durable character profiles

Use `PostgresProfileRepository(connection_factory, system_templates=...)` as the `profiles` dependency in `CoreDeploymentDependencies` after applying migration `0038_character_profiles.sql`. User profile rows are forced through tenant RLS; private/public visibility is evaluated within the authenticated tenant, and owner checks apply to create/update/delete. System templates remain trusted code-owned `ProfileRecord` values and cannot be mutated through ordinary CRUD. This adapter does not replace the identity verifier or private asset authorization layer.

## Queue-time identity version pinning

When a queued job includes canonical face/pose references, the gateway validates the selected character profile and private reference ownership, then writes the resolved immutable profile version into the job payload. The worker therefore uses the same canonical profile snapshot that was validated when the job was accepted, even if a newer profile is registered before execution. The deployment must still provide the tenant-bound identity profile registry, reference bank, private asset service and trained extractors/conditioner.

## Learning-cycle operations API

When `learning_run_store` is configured, also supply a stable `learning_worker_id` in `CoreDeploymentDependencies`. The authenticated `POST /v1/cognition/learning/runs/{run_id}` endpoint triggers one idempotent reconciliation/consolidation cycle; the authenticated `GET` endpoint at the same path returns its tenant/model-scoped status. The API does not accept a corpus or candidate activation. External periodic scheduling remains deployment-owned and should use the same stable run IDs and store contract.

## Typed identity persistence wiring

`CoreDeploymentDependencies.identity_connection_factory` is the typed PostgreSQL connection-factory hook for the gateway's identity persistence. When configured, the gateway constructs `PostgresIdentityReferenceBank` and `PostgresCharacterIdentityProfileRegistry` and binds them to the authenticated tenant. The full identity-generation path still requires private asset storage plus verified face and pose extractors; supply those through the existing gateway adapter options. Apply migrations `0029_character_identity_profiles.sql`, `0030_identity_references.sql` and `0031_identity_reference_rights.sql`.

## Dense memory indexing

Apply migration `0039_dense_memory_vectors.sql` on a PostgreSQL deployment with the pgvector extension available. Construct `PostgresDenseMemoryRetriever(connection_factory, encoder, dimension=..., encoder_id=..., encoder_fingerprint=...)` and pass it as `dense_retriever` to `NativeCognitiveSystem` / `with_postgres_memory`. When the same adapter is configured, rights-attested source chunks are indexed automatically after their provenance records persist. The encoder must be a deployment-supplied trained/validated model whose fingerprint remains stable for that model version.

## PostgreSQL migration sequence

Use `migrations/postgres/README.md` as the migration manifest. Apply migrations in numeric order and only enable adapters after their required schema objects and RLS policies are present. Migration `0039_dense_memory_vectors.sql` additionally requires pgvector; the application does not run migrations automatically.
\n## Unified PostgreSQL cognitive persistence defaults

`NativeCognitiveSystem.with_postgres_memory` now uses the required `connection_factory` for all cognitive persistence by default: associative neural memory, forecast calibration, feedback ledger, semantic graph, conversation history, experience consolidation, provenance records and verified episodes. A local SQLite fallback is selected only when explicit SQLite database paths are supplied. A deployment provider can therefore configure the durable cognitive stores with one PostgreSQL connection factory, after applying the corresponding migrations in `migrations/postgres/README.md`.
\n## Signed native checkpoint manifests

`load_native_model_bundle(..., manifest_public_key=raw_ed25519_public_key)` enforces valid Ed25519 signatures for image, video and autoencoder manifests when a trusted key is configured. The training pipeline can use `sign_checkpoint_manifest` after computing each checkpoint digest. Production deployment should configure the trusted public key; the private signing key must remain outside the repository and runtime containers. See `docs/CHECKPOINT_MANIFESTS.md`.
\nFor production, set `CoreDeploymentDependencies.require_signed_checkpoint_manifests=True`. Startup fails if any image, video or autoencoder checkpoint was loaded without successful Ed25519 manifest verification. Local-development defaults remain unsigned-compatible until this gate is explicitly enabled.\n
## Built-in environment provider

Install the production bundle with `pip install -e '.[deployment]'`. The repository now includes `core24k.providers.environment:build_environment_dependencies`, which supplies:

- OIDC JWT verification through a pinned HTTPS JWKS URL, exact issuer/audience checks, asymmetric RS256/ES256 allowlisting, expiry validation and an optional boolean admin claim.
- PostgreSQL-backed generation jobs and character profiles, plus PostgreSQL asset metadata and append-only audit events.
- Private S3-compatible object storage using the standard AWS credential chain, SigV4 and server-side AES256 encryption. The bucket must have Block Public Access enabled and a policy denying public reads/writes.
- Optional PostgreSQL remote-worker scheduling with HMAC worker authentication, database-backed nonce replay protection, fenced leases and transactional resource-outbox dispatch.

Example control-plane settings (inject values through the hosting platform's secret manager; do not commit them):

```bash
CORE_DEPLOYMENT_PROVIDER=core24k.providers.environment:build_environment_dependencies
CORE_DATABASE_URL=postgresql://...
CORE_OIDC_ISSUER=https://identity.example/
CORE_OIDC_AUDIENCE=24k-core
CORE_OIDC_JWKS_URL=https://identity.example/.well-known/jwks.json
CORE_PRIVATE_ASSET_BUCKET=24k-private-assets
uvicorn core24k.asgi:app --host 0.0.0.0 --port 8000
```

To enable distributed workers, additionally configure `CORE_SCHEDULER_DATABASE_URL`, `CORE_OUTBOX_DATABASE_URL` and `CORE_WORKER_SECRETS_JSON`. The outbox DSN must use a dedicated least-privilege relay role that can read/claim cross-tenant outbox records; it must not be the normal tenant-scoped application role. `CORE_WORKER_SECRETS_JSON` maps worker IDs to base64-encoded random secrets of at least 32 bytes. Optional tuning: `CORE_SCHEDULER_SCHEMA`, `CORE_WORKER_LEASE_SECONDS`, `CORE_WORKER_TTL_SECONDS` and `CORE_MAX_ACTIVE_JOBS_PER_TENANT`.

Database application roles must not own tenant tables or bypass RLS. Apply all required migrations in numeric order using `migrations/postgres/README.md` before starting the provider. The scheduler creates its own isolated schema/tables on startup and therefore needs schema/table creation privileges in its configured database/schema.

The built-in provider intentionally starts the durable control plane only. It does not fabricate a cognitive runtime, identity/pose extractors, trained encoders, image/video/VAE checkpoints or a GPU worker. Until those are supplied, health/readiness reports the missing components and native generation remains unavailable.

### Optional face and pose model wiring

The built-in provider can load the existing checksum-pinned YuNet + AuraFace face pipeline and the rights-attested standardized ONNX whole-body pose runtime. Install the vision/training/image extras when enabling these extractors. Set both `CORE_YUNET_MODEL_PATH` and `CORE_AURAFACE_MODEL_PATH`, plus `CORE_POSE_MODEL_PATH`; partial configuration is rejected.

Face model settings: `CORE_FACE_MODELS_RIGHTS_VERIFIED=true`, `CORE_FACE_MODELS_COMMERCIAL_USE_ALLOWED=true`, `CORE_FACE_MODELS_LICENSES` (document both model licenses), and `CORE_FACE_MODELS_PROVENANCE_URL` (HTTPS). The optional `CORE_EDIFFIQA_MODEL_PATH` enables the checksum-pinned face-quality estimator.

Pose model settings: `CORE_POSE_MODEL_ID`, `CORE_POSE_MODEL_SHA256`, `CORE_POSE_INPUT_WIDTH`, `CORE_POSE_INPUT_HEIGHT`, `CORE_POSE_KEYPOINT_COUNT` (17 or 133), `CORE_POSE_CODE_LICENSE`, `CORE_POSE_WEIGHTS_LICENSE`, `CORE_POSE_TRAINING_DATA_RIGHTS`, `CORE_POSE_RIGHTS_VERIFIED=true`, `CORE_POSE_COMMERCIAL_USE_ALLOWED=true`, and `CORE_POSE_PROVENANCE_URL` (HTTPS). Optional settings are `CORE_POSE_NORMALIZATION` and `CORE_POSE_OUTPUT_NAME`.

The provider wires the face identity extractor, pose-reference extractor and body-landmark evaluator into the existing canonical identity pipeline. Ambiguous multiple-face/person inputs fail closed unless a dedicated selection policy is added. A temporal pose-sequence loader and trained native identity projection checkpoint remain separate blockers; static pose anchors do not constitute motion-sequence conditioning.

### Isolated tool execution

CORE now includes `BubblewrapToolExecutionBoundary` and `build_bubblewrap_postgres_tool_executor(...)`. The factory combines the existing tenant-scoped append-only PostgreSQL audit ledger with a Linux Bubblewrap child process. The child uses user/PID/UTS/IPC namespaces, an isolated network namespace unless the tool explicitly permits networking, read-only runtime/source mounts, an ephemeral workspace, cleared environment, dropped capabilities, CPU/address-space/file-descriptor/process limits and a parent-enforced wall-clock timeout. Only importable module-level server-registered handlers can cross the boundary; closures, bound methods and client-selected code are rejected.

Install Bubblewrap on the Linux worker host and ensure unprivileged user namespaces are enabled. Use `build_bubblewrap_postgres_tool_executor` or the built-in `build_environment_tool_executor(registry, authorizer, environ)` helper only after migration 0034 is applied and the deployment supplies its trusted tool registry and authorizer. Optional paths are `CORE_BUBBLEWRAP_PATH`, `CORE_SANDBOX_PYTHON` and `CORE_SANDBOX_SOURCE_ROOT`. Network and isolated-workspace access remain denied by default. This is a process/container boundary, not a substitute for tool-specific authorization, output validation or adversarial review; do not register shell or arbitrary-code tools.

### Cognitive persistence helper factories

Custom cognitive providers can use `build_environment_learning_run_store(environ)` to obtain the migrated PostgreSQL run ledger plus the stable `CORE_LEARNING_WORKER_ID`. The helper checks migration 0036 and the required table privileges. Attach both to `CoreDeploymentDependencies` only when a tenant-bound cognitive system is actually configured.

After a trained embedding encoder is loaded, `build_environment_dense_retriever(encoder, environ)` binds it to the PostgreSQL pgvector index. The helper requires migration 0039 and the vector extension, and the supplied encoder must report the exact configured `dimension`, `encoder_id` and SHA-256 `fingerprint` (`CORE_DENSE_EMBEDDING_DIMENSION`, `CORE_DENSE_ENCODER_ID`, `CORE_DENSE_ENCODER_SHA256`). It never creates or substitutes an encoder.

### Per-tenant cognitive runtime builder

Set `CORE_TENANT_COGNITIVE_BUILDER=python.module:build_for_tenant` to enable the gateway's per-tenant cognitive factory. The callable receives the verified `PrincipalContext` and must return a fully composed `NativeCognitiveSystem` whose `runtime.context.tenant.tenant_id` matches that context, with a stable `model_id` and `_authorize(context)` boundary. The factory caches a bounded number of tenant systems (default 4; tune with `CORE_COGNITIVE_MAX_CACHED_TENANTS`) and never reuses a system across tenant IDs. The builder should share immutable loaded model weights where safe while keeping every tenant's memory, conversation, provenance, feedback and retrieval stores separately scoped.

Set `CORE_LEARNING_WORKER_ID` alongside the builder to attach the migrated PostgreSQL learning-run ledger. The provider then supplies both to the gateway. The builder may use `build_environment_dense_retriever` after loading a trained encoder and `build_environment_tool_executor` after constructing a tenant-aware registry/authorizer. The built-in provider does not fabricate the cognitive model, tokenizer, ontology, encoder, reranker, tool registry or approval provider.

Without this builder, the provider still starts the durable checkpoint-free control plane; cognitive routes correctly return unavailable rather than sharing a single-tenant runtime across users.

### Optional native Generate/Edit/Video worker composition

The built-in provider can load a real native image/video/VAE bundle when all of these are supplied: `CORE_NATIVE_BUNDLE_CONFIG_JSON`, `CORE_NATIVE_IMAGE_CHECKPOINT`, `CORE_NATIVE_IMAGE_MANIFEST`, `CORE_NATIVE_VIDEO_CHECKPOINT`, `CORE_NATIVE_VIDEO_MANIFEST`, `CORE_NATIVE_AUTOENCODER_CHECKPOINT`, `CORE_NATIVE_AUTOENCODER_MANIFEST`, `CORE_NATIVE_WORKER_CONTEXT_PROVIDER` and `CORE_NATIVE_WORKER_ID`. The config JSON must contain exact `image`, `video` and `autoencoder` constructor objects matching each signed manifest. `CORE_NATIVE_DEVICE` selects the explicit PyTorch device (default `cpu`).

`CORE_NATIVE_WORKER_CONTEXT_PROVIDER` is a trusted deployment module callable with no arguments that returns a currently valid `PrincipalContext` for the worker's service tenant and the configured OIDC issuer/audience. It must not derive tenant identity from client input. The worker remains single-tenant; use isolated workers or the authenticated remote-worker scheduler for multi-tenant generation.

For production, set `CORE_REQUIRE_SIGNED_CHECKPOINTS=true` and provide `CORE_CHECKPOINT_MANIFEST_PUBLIC_KEY_B64` as the base64 encoding of the trusted 32-byte Ed25519 public key. The private signing key remains in the training pipeline only. The provider verifies all three manifests before composing the worker.

An optional `CORE_NATIVE_REFERENCE_CONDITIONER_PROVIDER=python.module:factory` supplies the trained native reference projection conditioner. Its callable receives keyword arguments `model_bundle`, `worker_context`, `assets`, `identity_feature_extractor`, `pose_feature_extractor` and `pose_sequence_loader`, and must return a compatible `NativeReferenceConditioner`. Without this trained conditioner, native text-only generation may be configured but canonical face/pose/image reference conditioning is not ready. Install the native PyTorch/vision/image extras on the worker host; no checkpoint or model weight is downloaded implicitly.

### Private temporal pose-sequence inputs

Migration `0040_pose_sequence_assets.sql` adds the dedicated `pose_sequence` asset kind. The existing UI now exposes MP4 motion-reference upload in the Video controls; the upload endpoint is `/v1/profiles/{profile_id}/pose-sequences` and requires explicit rights confirmation plus provenance. Queue submission verifies tenant, owner, profile and asset kind before a job can reference the sequence.

When the rights-attested pose model is configured, the provider constructs `PrivateVideoPoseSequenceLoader`. It retrieves the MP4 only through `PrivateAssetService.read_private_asset`, checks the authenticated tenant/owner, decodes inside a Bubblewrap user/PID/network namespace with only the read-only input directory mounted; ffmpeg is restricted to file/pipe protocols, the first 30 seconds, 120 sampled source frames, a bounded output size and a hard timeout, then returns finite frame-aligned `[1,T,K,3]` keypoints. The loader fails closed on missing/multiple people unless an explicit `CORE_POSE_SEQUENCE_PERSON_INDEX` is configured. Optional decoder paths: `CORE_POSE_SEQUENCE_FFMPEG` and `CORE_POSE_SEQUENCE_BWRAP`. Bubblewrap and unprivileged user namespaces must be installed/enabled on the application host when pose-sequence extraction is configured.

Tool arguments and results are now recursively constrained to finite JSON trees with bounded depth, node count, key/string length and total byte size. Mutating/external `ToolSpec` registrations must supply an explicit `validate_result`; tool API responses mark returned data as `result_untrusted=true`. These controls reduce malformed/oversized payload risk but do not neutralize prompt injection embedded in otherwise valid tool output; the cognitive builder must keep tool output in an untrusted evidence channel and operational tools remain disabled until adversarial evaluation.


## Trusted tenant cognitive builder

`TrustedTenantCognitiveBuilder` in
`core24k.cognition.tenant_builder` now provides the source-level composition
contract for `CORE_TENANT_COGNITIVE_BUILDER`. Construct it only in trusted
deployment code and pass its `as_tenant_factory()` result as
`cognitive_system_factory` to `CoreDeploymentDependencies`.

The builder requires tenant-aware factories for:
- the `CognitiveModelRuntime` backed by the approved PostgreSQL model registry
  and private checkpoint store;
- the exact `NativeBPETokenizer` and `ActionOntology` paired with the
  active cognitive checkpoint;
- the PostgreSQL connection factory used by durable cognitive stores.

At tenant construction it binds the tokenizer fingerprint and resolves the active
checkpoint immediately. Missing, unapproved, corrupt, or mismatched checkpoints
therefore fail closed before a conversation request is served. Each database
factory is closed over the authenticated `PrincipalContext`; the existing
bounded `TenantCognitiveSystemFactory` never shares a cognitive system
between tenant IDs.

Dense retrieval is optional but cannot be enabled without an explicit trained
encoder factory, dimension, encoder ID, and SHA-256 fingerprint. A reranker is
accepted only through a deployment-supplied adapter. Tool execution is accepted
only when the supplied executor exposes `execute()` and a durable audit
sink; the deployment remains responsible for constructing its closed registry,
tenant scope authorizer, one-use approval verifier, and Bubblewrap boundary.
No encoder, reranker, tool, tokenizer, ontology, or checkpoint is fabricated.

This closes the reusable CORE-side builder contract. It does not supply the
deployment's actual secrets, approved checkpoint artifacts, trained retrieval
models, tool policy, or learning scheduler; those remain explicit deployment
inputs and are not represented as runtime-ready here.


## Ordered PostgreSQL schema installation

The repository includes an explicit migration CLI, `24k-core-migrate`.
Running it without arguments prints the migration plan and opens no database
connection. Applying requires the operator to set `CORE_DATABASE_URL` to a
dedicated privileged migration-role DSN and pass `--apply`. The runner uses a
PostgreSQL advisory lock, applies each SQL migration with its checksum ledger
record in one transaction, detects historical checksum drift, and excludes
optional migration 0040 unless `--include-pose-sequences` is requested.
Never use the web application's non-BYPASSRLS runtime role for migrations.


## Built-in tenant cognitive composition

Set `CORE_TENANT_COGNITIVE_BUILDER=core24k.providers.environment:build_environment_tenant_cognitive_builder` to use CORE's built-in PostgreSQL/tenant composition path. Supply
`CORE_COGNITIVE_DEPENDENCIES_FACTORY=your_package.cognitive:build_dependencies`
and `CORE_COGNITIVE_MODEL_ID`. The operator-owned zero-argument factory
returns a mapping containing `runtime_factory`, `tokenizer_factory` and
`ontology_factory`, plus optional tenant-aware factories for trained dense
encoders, rerankers and individual persistence stores. CORE constructs the
tenant-bound PostgreSQL cognitive system and verifies the active checkpoint
and tokenizer before serving a turn.

Set `CORE_ENABLE_SAFE_TOOLS=true` to inject the built-in PostgreSQL scope and
one-use approval authorizer, the operator-owned closed registry from
`CORE_TOOL_REGISTRY_FACTORY`, and the audited Bubblewrap executor. This
requires migrations 0034, 0041 and 0042, a reviewed tool registry and the
sandbox runtime. Dense retrieval additionally requires exact encoder ID,
fingerprint and dimension configuration plus an operator-supplied trained
encoder factory. The operator factory still owns actual model artifacts and
architecture-specific loading; no synthetic checkpoint or encoder is created.
