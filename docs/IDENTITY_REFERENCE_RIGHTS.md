# Identity reference rights attestation

Migration `0031_identity_reference_rights.sql` adds an explicit rights
attestation and provenance field. Existing rows remain unverified by default
and therefore cannot be loaded for generation until an authorized owner
re-registers or otherwise attests to the underlying rights. Ownership of an
uploaded file is not treated as proof of copyright or license permission.
