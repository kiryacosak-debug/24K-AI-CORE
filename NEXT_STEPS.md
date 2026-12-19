# 24K AI CORE — Next Construction Steps

Work top-to-bottom. Do not reopen completed items unless source inspection shows a regression.

## First progress bar — complete software application
1. **Supply concrete deployment provider:** the ASGI entrypoint now supports checkpoint-free control-plane mode and verified native mode. Remaining: provide deployment-owned verified auth, durable job repository, profiles and private storage. Native model bundle and worker context can be added later without blocking the control-plane app shell.
2. **Queue contract guardrails implemented:** no-worker submissions are rejected, native worker requests must use its loaded bundle, and the UI no longer auto-selects an unrelated registry engine. Remaining: expose model readiness/checkpoint status in the UI and implement multi-bundle routing only when it exists.
3. **Native visual conditioner and canonical identity path implemented:** verified-checkpoint adapter, tenant-bound profile/reference resolution, UI profile version propagation, and gateway validation are connected. Remaining: provide trained projection checkpoint and verified face/pose extractors through the deployment provider. Do not mark runtime-ready before these exist.
4. **Cognitive request path source-wired:** gateway `/v1/cognition/turn` routes through `CognitiveOrchestrator.execute('cycle')` → `NativeCognitiveSystem.think()` → tenant-scoped unified memory + durable conversation → `NativeCognitiveAgent.generate()` → verified active checkpoint. Text generation now runs in eval/inference mode. Remaining: supply a real verified cognitive checkpoint and matching tokenizer/ontology via deployment provider, then reconcile/verify end-to-end after user approval.
5. **Audio source path partially connected:** private rights-attested upload → bounded WAV normalization → native acoustic tokens → cognitive orchestration; optional CTC decode is inference-only and remains `not_trained` without an approved checkpoint. Remaining: connect durable audio experience/transcript persistence and verify the ASR/TTS runtime dependencies after user approval.
6. **Close operational status:** expose capability/readiness states that distinguish configured, checkpoint-ready, worker-running, and trained. The UI must not imply a feature is ready when only a route exists.

## Second progress bar — cognitive architecture integration
7. Reconcile all cognitive modules into one lifecycle and persistence map.
8. Partially completed: authenticated source ingestion/search, tenant-scoped PostgreSQL provenance, BM25 + reciprocal-rank fusion, and epistemic/source metadata are integrated. Remaining: dense embedding retrieval from the native encoder/associative memory, trained or validated reranker, injection-safe source chunking, and retrieval quality evaluation.
9. Safe tool route and existing scope/approval gate are now connected. Remaining: add bounded isolated execution, timeout/resource limits, durable audit trail, and injection-resistant input/output handling before registering operational tools.
10. Connect feedback, consolidation, calibration, experiment registration, evaluation, and gated model promotion into one durable learning loop.

## Only after both bars
- Dataset curation and license/provenance validation.
- Training runs for language, vision/identity/pose, image, video, ASR/audio, and TTS as separate model tracks.
- Checkpoint validation and inference integration.
- User-approved tests, CI, deployment, and live acceptance.

Current next coding target: step 4, cognitive runtime reconciliation. Durable conversation persistence, checkpoint-free app startup, and truthful checkpoint/worker readiness are now wired. Next inspect the tokenizer/model/runtime contract and semantic retrieval path, then close any remaining mismatches without rebuilding existing cognitive modules.


## Latest audio integration
- [x] Link rights-attested private audio turns to existing associative-memory ingestion when configured; expose `persisted_in_associative_memory` or `not_configured` in the response.
- [ ] Configure the durable associative-memory backend in the deployment provider and verify real persisted audio retrieval after user approval.
- [ ] Continue ASR/TTS training and checkpoint integration as separate model tracks.


## Latest application integration
- [x] Add an explicit readiness contract to `/health`: `readiness.ready` and `readiness.missing_components`, separate from gateway liveness.
- [ ] Use the readiness report to finish wiring the deployment provider's durable stores, trained checkpoint bundle, identity conditioner and worker process.
- [ ] Validate full Generate/Edit/Video execution only after user approval; no tests, CI or deployment have been run.


## Latest job lifecycle contract
- [x] Add normalized job lifecycle metadata and only advertise existing navigation endpoints.
- [x] Keep in-flight progress unknown rather than inventing percentages.
- [ ] Add measured worker progress events and authenticated private result retrieval.
- [ ] Build/connect the application client to submit, monitor, cancel and display Generate/Edit/Video jobs.


## Latest result-delivery integration
- [x] Add authenticated private result retrieval for completed jobs, restricted to native image/video assets owned by the caller and matching the job profile.
- [x] Expose result navigation only when the job has succeeded.
- [ ] Connect client result preview/download for Generate/Edit/Video.
- [ ] Verify worker output references and full end-to-end execution after user approval.


## Latest UI integration
- [x] Wire job cards to normalized lifecycle metadata and authenticated event history.
- [x] Correct private result preview to use `/v1/jobs/{job_id}/result` instead of treating a URI as an asset ID.
- [ ] Add measured worker progress and verify result playback in the browser after approval.
- [ ] Continue closing Generate/Edit/Video execution and deployment wiring.


## Latest UI construction
- [x] Repair queue-card rendering so job metadata is created before append.
- [x] Poll incremental lifecycle events for active jobs and clean up timers on queue refresh.
- [ ] Add measured worker progress; current UI correctly shows unknown rather than fabricated percentages.
- [ ] Complete UI interaction verification after user approval.


## Latest frontend build
- [x] Add private result download next to authenticated previews.
- [x] Revoke generated object URLs on queue rerender.
- [x] Adaptive queue refresh: 4s active / 20s idle; pause when page hidden.
- [ ] Implement measured worker progress and connect it to job cards.
- [ ] Complete end-to-end UI verification after user approval.


## Latest UI maintenance
- [x] Revoke gallery preview object URLs on reload.
- [x] Add actionable guidance for known job error codes.
- [ ] Persist measured worker progress through repository and expose it to UI.
- [ ] Complete remaining Generate/Edit/Video workflow integration and verify after approval.


## Latest worker integration
- [x] Persist lease-validated progress events in SQLite and the in-memory repository.
- [x] Report actual completed sampler steps from native image/edit/video inference.
- [x] Display measured current-attempt progress in job cards; reset baseline on retries.
- [ ] After approval, run targeted repository/worker/UI tests and resolve any integration failures.
- [ ] Finish complete app-flow verification and training readiness review.


## UI correctness follow-up
- [x] Repair duplicated `async` declaration in private gallery loader.
- [x] Reset displayed progress on new worker claim.
- [ ] Run browser and end-to-end checks after approval.


## Latest API integration
- [x] Expose measured current-attempt progress in `GET /v1/jobs` and `GET /v1/jobs/{job_id}`.
- [ ] Verify list/detail API and UI behavior after approval.
- [ ] Continue closing remaining app orchestration and native runtime integration gaps.

### Latest crash-recovery integration
- [x] On expired worker lease, atomically restore eligible queued jobs and make their resource outbox intent dispatchable again in SQLite and PostgreSQL.
- [x] On retryable worker failure, atomically reset the resource outbox row to pending with the retry availability time.
- [x] Clear stale dispatch lease/error metadata and revive dead outbox records only when the generation job is actually being retried.
- [ ] After user approval, exercise process interruption, lease expiry, retry, and duplicate-dispatch idempotency against both repositories and the resource scheduler.
- [ ] Continue connecting conversation/memory orchestration to the primary UI and closing native Generate/Edit/Video execution.

## Latest readiness console
- [x] Display the `/health` deployment mode, outbox state, and each reported native/cognitive/persistence/tool dependency in the existing UI.
- [x] Show exact missing component names without implying trained/live inference readiness.
- [ ] Configure the deployment provider's actual durable stores, auth, model checkpoints, identity conditioner and worker.
- [ ] Validate the full application only after user approval.


### Cognitive retrieval hardening
- [x] Frame evidence-supported semantic prompt context as JSON data with explicit untrusted-data handling.
- [x] Align semantic context query tokenization with unified retrieval to avoid punctuation-sensitive misses.
- [ ] Add native dense retrieval and a validated reranker; do not simulate embeddings with lexical scores.
- [ ] Add adversarial retrieval/prompt-injection evaluation and source-aware bounded chunking.
- [ ] Reconcile tokenizer/checkpoint compatibility metadata and deployment runtime before declaring the cognitive path complete.


### Safe tool execution
- [x] Bound raw and validated tool arguments (64 KiB default) and JSON-compatible handler results (256 KiB default).
- [ ] Add a deployment-owned isolated execution boundary with hard timeout and resource limits.
- [ ] Persist an append-only tenant-scoped tool audit trail with invocation, authorization, approval, outcome and error metadata.
- [ ] Add injection-resistant tool input/output handling before registering operational tools.

