# Private asset identity loader

`PrivateAssetIdentityReferenceLoader` is the production bridge from canonical
identity reference metadata to the private asset store. It requires the
verified principal context propagated by the gateway and checks that its
tenant matches the generation tenant. It resolves only `private-asset://`
references, then delegates ownership, tenant, media validation and checksum
verification to `PrivateAssetService.read_private_asset`.

Only assets uploaded as `FACE_REFERENCE` or `POSE_REFERENCE` can be used.
The returned conditioning asset includes provenance derived from the verified
stored content checksum. Do not expose private asset object keys or signed URLs
to model prompts or public responses.
