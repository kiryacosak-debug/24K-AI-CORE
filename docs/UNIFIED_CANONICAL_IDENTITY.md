# Unified Canonical Character Identity

The identity profile is the versioned source of truth shared by image generation,
image editing, and video generation.

## Profile contents

`CharacterIdentityProfile` binds:
- a stable character ID and monotonically increasing profile version;
- one approved canonical face reference;
- an optional canonical pose anchor;
- an optional canonical body-geometry profile;
- optional descriptive attributes.

Registration validates that all referenced assets belong to the same character
in the canonical `IdentityReferenceBank`. Profile versions are immutable.
Updating a canonical face, pose, or body profile requires registering a new
version. Generated outputs cannot promote themselves into canonical references.

## Request resolution

Generation requests may specify `character_id` and an optional
`identity_profile_version`. Image and video conditioning resolvers can receive
the same `CharacterIdentityProfileRegistry`. When configured, they resolve the
canonical face reference from the profile. A caller-supplied face reference
must match the selected profile. A canonical pose anchor is used when present;
otherwise a request may provide a separate pose reference or, for video, a
frame-aligned pose sequence.

Image and video API request contracts carry the same character/profile fields.
The image request also carries pose-sequence fields only so validation can
reject their use on image tasks consistently; pose sequences are video-only.

## Security and deployment boundaries

The registry is currently an in-memory immutable registry. Production
persistence, tenant-specific registry construction, and profile authorization
must be supplied by deployment composition. The reference asset loader remains
responsible for tenant ownership, rights verification, and provenance.

The profile can carry a canonical body-geometry profile, but automatic
per-character selection of image/video geometry evaluators is not yet wired.
Existing evaluators remain explicitly injected into engine composition.
This module does not train identity embeddings or guarantee visual likeness;
the configured feature extractors and model weights determine that quality.
