# 24K AI CORE — Next Construction Steps

Work top-to-bottom. Do not reopen completed items unless source inspection shows a regression.

## First progress bar — complete software application
1. **Supply concrete deployment provider:** the environment-driven ASGI entrypoint and strict provider contract are now implemented. The remaining piece is deployment-owned code that constructs verified auth, durable database repositories, private storage, cognitive runtime, model bundle, and worker context from actual secrets/checkpoints. Do not invent these values.
2. **Queue contract guardrails implemented:** no-worker submissions are rejected, native worker requests must use its loaded bundle, and the UI no longer auto-selects an unrelated registry engine. Remaining: expose model readiness/checkpoint status in the UI and implement multi-bundle routing only when it exists.
3. **Native visual conditioner architecture implemented:** a verified-checkpoint adapter now converts general images, face embeddings and pose keypoints into native context tokens. Remaining: provide trained projection checkpoint and verified face/pose extractors; connect canonical character profile/version resolution to queued job payloads. Do not mark runtime-ready before these exist.
4. **Close cognitive runtime assembly:** trace one user conversation through language serving, memory retrieval, reasoning, feedback, persistence, and response. Build only missing adapters.
5. **Close audio path:** connect audio ingestion, recognition/encoding, durable memory, cognition, and speech response. Preserve honest not-trained status until checkpoints exist.
6. **Close operational status:** expose capability/readiness states that distinguish configured, checkpoint-ready, worker-running, and trained. The UI must not imply a feature is ready when only a route exists.

## Second progress bar — cognitive architecture integration
7. Reconcile all cognitive modules into one lifecycle and persistence map.
8. Complete hybrid search/RAG (lexical + semantic retrieval, source metadata, ranking/reranking) using existing stores and encoders where available.
9. Complete safe tool execution with isolated execution boundaries, timeout/resource limits, audit trail, approval flow, and injection-resistant input/output handling.
10. Connect feedback, consolidation, calibration, experiment registration, evaluation, and gated model promotion into one durable learning loop.

## Only after both bars
- Dataset curation and license/provenance validation.
- Training runs for language, vision/identity/pose, image, video, ASR/audio, and TTS as separate model tracks.
- Checkpoint validation and inference integration.
- User-approved tests, CI, deployment, and live acceptance.

Current next coding target: step 4, cognitive persistence and readiness contract. Make durable conversation, semantic, episodic, feedback and forecast stores explicit for production composition; expose a truthful readiness report that distinguishes architecture present, checkpoint loaded, and worker running. Do not create another cognitive core.
