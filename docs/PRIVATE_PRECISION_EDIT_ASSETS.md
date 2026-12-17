# Private precision-edit asset loader

`PrivateAssetEditLoader` connects the existing mask-aware edit pipeline to
private tenant assets. Upload the source image and black/white mask as
`AssetKind.OTHER`; the request then assigns their roles by ordering the
source ID first and mask ID second. The mask must be pure black/white:
black (0) protects pixels, white (1) marks editable pixels.

The loader requires the verified principal context passed by the gateway,
checks tenant equality, and delegates owner, media and checksum validation to
`PrivateAssetService`. It returns normalized RGB tensors and binary mask
tensors in the exact shapes required by `PrecisionEditConditioning`.
