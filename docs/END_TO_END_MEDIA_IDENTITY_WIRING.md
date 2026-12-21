# End-to-end canonical identity and media conditioning

This integration connects the previously separate identity, private asset,
image-edit and video-conditioning paths at the gateway boundary.

## Gateway composition

`create_app` accepts:
- `identity_connection_factory`: PostgreSQL connection/context-manager factory;
- `identity_feature_extractor`: approved face-identity feature extractor;
- `pose_feature_extractor`: approved body-pose feature extractor;
- optional `pose_sequence_loader`: tenant-authorized frame-aligned motion loader;
- optional `body_landmark_extractor`: normalized landmark extractor required
  for profiles that contain body geometry;
- optional `face_quality_extractor`: calibrated face-quality scorer.

When configured, the gateway creates the PostgreSQL identity reference bank,
the versioned profile registry, and the private asset loader. It builds one
request-context-aware image conditioning resolver and one video conditioning
resolver, then attaches them to registered native engines that do not already
have explicit resolvers. Each generation request passes the verified
`PrincipalContext` through RuntimeManager to the engine and resolver. The
resolver binds durable stores to that context before reading identity data.

For image engines, the gateway composes canonical face/pose conditioning with
`PrecisionEditConditioning`. Each engine's VAE input range is read from its
loaded pipeline manifest and used to normalize the private source image.
For video engines, canonical identity, static pose anchors, and optional
frame-aligned pose sequences remain separate conditioning inputs.

## Identity setup endpoints

1. Upload face and pose assets through `POST /v1/profiles/{profile_id}/assets`
   using `face_reference` or `pose_reference`.
2. Register each asset through
   `POST /v1/characters/{character_id}/identity-references`.
   The caller must explicitly attest rights and provide a rights basis. This is an
account-holder attestation recorded with provenance, not an external legal
verification service.
3. Create the immutable canonical version through
   `POST /v1/characters/{character_id}/identity-profiles`.
4. Generate with `character_id` and optional
   `identity_profile_version` at the native image or video endpoint.

A profile cannot be persisted unless its face and optional pose references
exist in the same tenant and carry explicit rights attestations. Generated
outputs never become canonical automatically.

## Precision editing

Upload source and mask as private assets of kind `other`. The mask must be
pure black/white: black protects, white is editable. Submit source first and
mask second through the image-edit request. The request must also include
`source_rights_verified=true` and a non-empty `source_rights_provenance`.
This is an explicit account-holder attestation; private ownership alone is not
treated as proof of usage rights.
The loader checks both assets belong to the same private profile and tenant.
The pipeline's final protected-pixel composite preserves the source exactly
outside the editable mask.

## Database and production boundaries

Apply PostgreSQL migrations `0029`, `0030`, and `0031` after `0028`.
The database role must obey tenant RLS and must not own the tables or have
`BYPASSRLS`. Configure a durable private asset service in production;
the default SQLite-backed asset service is a development adapter.

Feature extractors, pose estimators, pose-sequence loaders, VAE/model weights,
and calibrated quality thresholds remain deployment-supplied. The gateway
does not invent model weights, train extractors, or treat an untrained encoder
as a reliable identity verifier. The existing profile quality evaluator can
be attached to the native image engine; automatic per-character geometry
quality-evaluator construction is still a separate deployment composition
step. Video temporal quality remains optional and reports
`not_configured` when no evaluator is supplied.

No migrations are applied automatically. No tests, CI, merge, or deployment
are performed by this integration change.

## Native queued-job reference conditioning

The native image and video job backends now accept an injected
`NativeReferenceConditioner` through `create_native_backends(...,
reference_conditioner=...)`. The same conditioner instance is passed to both
modalities so face, pose, and general visual references share one model-context
contract.

For each queued job, the backend resolves `reference_ids` as role
`reference`, `face_reference_id` as `face`, and `pose_reference_id` as
`pose`. The conditioner receives the opaque asset ID, role, private asset-store
boundary, authenticated principal context, and target device. It must load the
asset through the private store and enforce tenant/profile ownership itself.
Returned tokens must be finite, have batch size one, match the active text
context dimension, and include a correctly shaped attention mask. Per-reference
tokens are bounded and the combined context is capped at 512 tokens.

If a job contains visual references but no trained conditioner is injected,
the backend fails closed with `reference_conditioner_unavailable`; it never
silently ignores the references or pretends identity/pose control occurred.
This is an integration contract, not a trained vision encoder: a compatible
checkpoint-backed reference encoder and its quality/identity evaluation remain
required before production identity fidelity can be claimed.



## Reference and edit boundary hardening
Tenant-bound image/video conditioning now bounds tenant and reference payload identifiers, detaches validated features before model handoff, and caps extracted pose keypoints. Precision editing verifies principal/tenant agreement, explicit rights-bearing source assets, matching private profile scope, tensor types and bounded dimensions. Protected-region validation now requires immutable byte buffers, exact integer dimensions/tolerance and bounded channel counts. Temporal evaluation rejects malformed frame records and non-integer frame indices.


## Canonical identity and native image engine hardening
Character identity profiles now enforce bounded identifiers, exact version types and bounded string attributes. Canonical reference registration validates reference types, canonical versions, view-angle enums, quality scores and rights provenance before immutable insertion. The native image engine enforces absolute pixel/byte/step ceilings, authenticated tenant/principal agreement, bounded dimensions aligned to model stride and finite decoded output within the supported VAE range.


## Canonical reference rights enforcement
Image and video conditioning now require both face and pose references to exist in the canonical reference bank, carry explicit verified rights provenance and belong to the selected character profile before tenant-bound asset loading. Previously only the face reference was guaranteed to be checked against the canonical bank; pose references now pass the same governance gate.
