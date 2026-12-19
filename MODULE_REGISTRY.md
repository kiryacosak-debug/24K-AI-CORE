# 24K AI CORE — Module Registry

Status meanings:
- **Present**: source module exists.
- **Integrated in code**: explicit adapter or call path connects it to another module.
- **Runtime-ready**: required runtime resources/configuration are available. This is not implied by source code.
- **Trained**: approved trained weights/checkpoint exist and have been loaded. Architecture alone is not trained.

| Area | Existing implementation | Integration status | Remaining to close software bar |
|---|---|---|---|
| Gateway/UI | `gateway/app.py`, `gateway/ui.html` | Present; routes and UI connected | One deployment composition with real dependencies; align model selector and queue contract |
| Application composition | `application.py`, `deployment.py`, `asgi.py`, `jobs/application.py` | Provider-driven ASGI entrypoint supports a checkpoint-free control-plane mode and a strict verified native mode | Concrete deployment provider and actual auth/database/storage dependencies |
| Job lifecycle | `jobs/engine.py`, `jobs/postgres.py`, `jobs/sqlite.py` | Gateway queue and worker abstractions exist; unserviceable queues and unsupported native model IDs are rejected | Select and supply durable DB repository in deployment; add model routing when multiple bundles exist |
| Native worker | `jobs/worker.py`, `jobs/native_runtime.py` | Generate/Edit/Video operation mapping exists | Runtime checkpoints, trained identity conditioner, worker deployment |
| Private media | `storage/private_assets.py`, `jobs/private_tensor_assets.py` | Native outputs can be stored; gateway lists/reads assets | Production storage configuration and lifecycle policies |
| Gallery | `gateway/ui.html`, `/v1/assets` | Private gallery previews images/video/audio; job result preview exists | Confirm end-to-end in a live runtime |
| Precision Edit | `editing/private_asset_loader.py`, `jobs/native_backend.py` | Source/mask load, rights/provenance checks, protected-pixel compositing integrated | Trained edit/generation model and operational runtime |
| Identity/profile | `identity/`, `conditioning/image_references.py`, `conditioning/video_references.py`, `conditioning/native_reference.py` | Native face/pose/general-image token adapter now exists; strict trained-checkpoint loader and worker injection path are connected | Supply trained projection checkpoint and verified face/pose extractors; connect canonical character profile/version resolution to queued native jobs |
| Native image | `models/flow_dit.py`, `engines/native_image.py`, `jobs/native_backend.py` | Architecture and verified-checkpoint loader exist | Approved trained weights, VAE, inference host |
| Native video | `models/video_flow_dit.py`, `engines/native_video.py`, `jobs/native_backend.py` | Architecture, export, and temporal evaluation gate exist | Trained temporal weights, motion conditioning, inference host |
| Conversation/language | `cognition/`, `conditioning/cognitive.py`, gateway turn route | Authenticated orchestrator → thought → conversation → native generation path exists; generation explicitly uses eval + inference mode | Supply verified cognitive checkpoint, tokenizer/ontology matching the checkpoint, and concrete deployment runtime; verify end-to-end after approval |
| Memory/retrieval | cognitive memory and persistence modules | Multiple memory paths exist | Reconcile hybrid index/search/reranker and durable runtime wiring |
| Safe tools | cognition/tool policy and gateway execution route | Policy/approval route exists | Production allowlisted tool registry and isolated executor hardening |
| Audio ingest | `data/audio_preprocessing.py`, audio turn route | Private upload, rights/provenance checks, normalized waveform and cognitive orchestration are connected; optional CTC decoding runs inference-only when checkpoint is marked ready | Approved trained audio encoder/ASR checkpoint, durable audio-experience ingestion and live-runtime confirmation |
| Speech output | TTS architecture/service route | Route is dependency-injected | Trained TTS checkpoint and configured service |
| Learning/calibration | `learning/`, cognition feedback/consolidation modules | Architecture and feedback paths exist | One connected durable learning loop; controlled promotion pipeline |
| Search/RAG | semantic/episodic retrieval modules | Retrieval exists in parts | Unified hybrid search/index/rerank and source-aware retrieval |
| Training pipeline | training/checkpoint/evaluation modules | Scaffolding and gates exist | Curated licensed datasets, trainers, compute, approved checkpoints |


| Audio experience memory | `gateway/app.py`, `cognition/system.py` | Rights-attested audio turns call the existing associative-memory ingestion path when configured; API reports persistence state | Configure durable associative memory in deployment; confirm end-to-end after approval. ASR remains untrained until an approved checkpoint is loaded |

No row should be promoted to Runtime-ready or Trained without explicit evidence recorded in this repository.

| Deployment readiness | `gateway/app.py`, `deployment.py` | `/health` distinguishes gateway liveness from full readiness and lists each missing checkpoint, persistence store, tool executor, reference conditioner and worker signal | Configure provider-owned dependencies and validate the resulting readiness report after approval |


| Client-facing job lifecycle contract | `gateway/app.py`, `jobs/engine.py` | Job API returns normalized phase, terminal state, truthful progress (`null` until measured), and implemented self/events/cancel links | Implement measured worker progress and private result retrieval; then connect UI client |


| Private native result delivery | `gateway/app.py`, `storage/private_assets.py`, `jobs/native_backend.py` | Authenticated result endpoint streams only succeeded job outputs after owner, private-asset, profile and native-media checks | Connect Generate/Edit/Video UI to result link; verify actual worker result URI compatibility after approval |


| Job console result/activity integration | `gateway/ui.html`, `gateway/app.py` | UI consumes lifecycle metadata, displays recent events, and previews completed image/video via the authenticated job-result route | Add measured worker progress and verify browser playback/download after approval |


| Queue UI lifecycle integration | `gateway/ui.html`, `gateway/app.py` | Fixed queue rendering and wired active job cards to incremental authenticated lifecycle-event polling | Add measured worker progress and verify browser interaction after approval |


| Private result UX + adaptive queue refresh | `gateway/ui.html`, authenticated `/v1/jobs/{id}/result` | Job cards preview and download private media; object URLs are cleaned up; queue refresh cadence adapts to active work and page visibility | Add measured progress events from worker; perform browser validation after approval |


| Gallery resource lifecycle + job error guidance | `gateway/ui.html` | Revoke private preview object URLs on gallery reload and show actionable guidance for known sanitized job errors | Continue worker-measured progress contract and end-to-end UI integration |


| Measured native inference progress | `jobs/engine.py`, `jobs/sqlite.py`, `jobs/worker.py`, `jobs/native_backend.py`, `gateway/ui.html` | Sampler step callbacks persist monotonic, lease-validated progress events for image/edit/video; UI displays current-attempt progress | Verify event behavior and UI rendering after user approval; add progress to API summary if needed |


| Gallery loader parse repair + retry progress reset | `gateway/ui.html` | Restore valid async loader declaration and reset progress indicator on each new worker claim | Validate full browser flow after approval |


| Job API measured progress summary | `gateway/app.py` | Authenticated job list/detail responses expose latest lease-attempt progress in `lifecycle.progress`; retry attempts reset naturally | Validate API response and frontend display after approval |

| Crash recovery / resource redispatch | `jobs/sqlite.py`, `jobs/postgres.py`, `jobs/outbox.py` | Expired leases and retryable failures now reset eligible jobs' outbox dispatch state atomically with the job transition, allowing redispatch after interruption | Verify process-crash recovery and scheduler idempotency after approval; no runtime validation yet |

| Runtime readiness console | `gateway/ui.html`, `gateway/app.py` | Existing `/health` readiness fields are now displayed individually in the CORE UI, including missing dependency names and deployment/outbox state | Configure missing deployment-owned dependencies and validate live readiness after user approval; UI status is not runtime validation |


| Semantic retrieval prompt boundary | `memory/cognitive.py`, `cognition/system.py` | Evidence-supported semantic context is serialized as JSON data and explicitly framed as untrusted reference content; query tokenization is aligned with unified retrieval | Add trained dense retrieval/reranking and adversarial retrieval evaluation; framing is defense-in-depth, not a complete prompt-injection guarantee |


| Safe tool payload limits | `tools/runtime.py` | Closed allowlist execution rejects non-JSON, non-finite, or oversized raw/validated arguments and handler results | Add deployment-owned timeout/isolation boundary and durable audit trail; verify adversarial tool inputs after approval |


| Live readiness refresh | `gateway/ui.html` | System readiness panel refreshes on the existing adaptive queue polling loop | Confirm browser behavior after user approval |


| Risky tool execution boundary | `tools/runtime.py` | Mutating/external tools fail closed unless an injected deployment-owned isolated runner is present; per-tool timeout contract is bounded to 300 seconds | Implement and configure actual sandbox/process isolation and durable audit logging |


| Cognitive tool route deduplication | `gateway/app.py` | One canonical authenticated POST route remains and delegates through the central orchestrator | Confirm route registration and tool behavior after user approval |

