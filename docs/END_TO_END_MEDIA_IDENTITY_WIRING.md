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
