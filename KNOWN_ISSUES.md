# 24K AI CORE — Known Issues and Open Integration Risks

Updated: 2026-12-19

1. **No approved native image/video checkpoint bundle is evidenced as available.** The loader requires image, video, and autoencoder checkpoints plus manifests and strict integrity/config validation.
2. **Built-in control-plane provider exists; production environment is not provisioned.** The environment provider now wires OIDC/JWKS, PostgreSQL jobs/profiles/metadata/audit, private S3 and optional PostgreSQL remote-worker scheduling. Real issuer/JWKS, database, private bucket, secrets, migrations, role grants and remote worker infrastructure still must be supplied and validated in the target environment.
3. **Single-tenant native worker context.** The worker loop holds one authenticated tenant context. Do not deploy it as a cross-tenant worker. Use isolated per-tenant workers or the existing authenticated remote-worker design.
4. **Native identity conditioning remains incomplete.** The built-in provider can load checksum-verified YuNet/AuraFace and rights-attested whole-body ONNX pose extractors for the gateway's canonical identity path. The trained native identity projection checkpoint, temporal pose-sequence loader and proof that native worker inference uses this conditioning path remain open.
5. **Cognitive runtime is not provisioned by the built-in provider.** The source has a tenant-bound cognitive system and durable PostgreSQL stores, but no approved active cognitive checkpoint/tokenizer/ontology, dense embedding encoder, validated reranker or compatible per-tenant runtime factory is supplied. The current cognitive serving runtime is bound to one tenant context.
6. **Model selection / queue contract needs reconciliation.** Verify that UI-selected model identifiers and submitted parameters map to the native worker's request contract. Do not assume registered model discovery and native queue execution are interchangeable.
7. **Audio readiness is partial.** Audio preprocessing and turn route exist; real ASR/TTS depends on approved trained checkpoints and configured services.
8. **Verification deliberately pending.** No tests/CI were run for the latest source changes because the user has not approved testing.
9. **Production storage prerequisites are strict.** The built-in provider requires all four S3 Block Public Access settings and a separate BYPASSRLS outbox relay role when distributed workers are enabled. S3-compatible vendors must implement the required public-access-block API or use a reviewed custom provider.
10. **Pose-sequence conditioning is not wired by the built-in provider.** Static face/pose references and body geometry can be extracted, but frame-aligned video pose sequences still need a private tenant-bound loader.

11. **Sandbox source is implemented but not provisioned or adversarially reviewed.** Risky tool execution now has a Linux Bubblewrap boundary and PostgreSQL-audited factory. Production requires Bubblewrap/user namespaces, a trusted registry/authorizer, and adversarial escape/resource-exhaustion evaluation before operational tools are registered.
