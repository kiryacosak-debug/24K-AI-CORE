# 24K AI CORE — Known Issues and Open Integration Risks

Updated: 2026-12-18

1. **No approved native image/video checkpoint bundle is evidenced as available.** The loader requires image, video, and autoencoder checkpoints plus manifests and strict integrity/config validation.
2. **No complete deployment composition is evidenced.** The new application factory joins the gateway and worker, but production auth, DB, storage, cognition runtime, checkpoint bundle, and environment configuration still must be supplied by a deployment entrypoint.
3. **Single-tenant native worker context.** The worker loop holds one authenticated tenant context. Do not deploy it as a cross-tenant worker. Use isolated per-tenant workers or the existing authenticated remote-worker design.
4. **Native identity conditioning gap.** Native model bundle currently builds native backends without a trained identity/pose reference conditioner. Gateway-side identity integration exists for the other registered engine path, but must not be assumed to cover native worker inference.
5. **Cognitive runtime assembly needs reconciliation.** Several cognition/memory/learning modules and gateway routes exist; a complete model-serving runtime and hybrid search pipeline are not yet evidenced as a single deployment composition.
6. **Model selection / queue contract needs reconciliation.** Verify that UI-selected model identifiers and submitted parameters map to the native worker's request contract. Do not assume registered model discovery and native queue execution are interchangeable.
7. **Audio readiness is partial.** Audio preprocessing and turn route exist; real ASR/TTS depends on approved trained checkpoints and configured services.
8. **Verification deliberately pending.** No tests/CI were run for the latest source changes because the user has not approved testing.
