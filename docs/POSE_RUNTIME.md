# 24K Pose Runtime and model rights gate

## Why this adapter exists

MMPose's source repository is Apache-2.0, but that does not by itself establish
the rights for every checkpoint, training dataset, or derived model. In
particular, checkpoint provenance and dataset terms must be reviewed separately.
24K therefore does not bundle or silently download a third-party pose model.

## Standardized ONNX contract

The runtime accepts a locally supplied ONNX model with:
- one NCHW float32 input: [1, 3, input_height, input_width];
- one output named by the manifest (or the first ONNX output);
- output [1, K, 3] or [1, P, K, 3], where K is 17 or 133;
- each output point is normalized (x, y, confidence) in the letterboxed input;
- confidence is in [0,1].

The adapter performs aspect-preserving letterboxing, RGB conversion and
manifest-selected [0,1] or [-1,1] normalization, then maps keypoints back to
normalized source-image coordinates.

## Rights gate

Every model manifest must identify code license, weight license, training-data
rights, provenance URL, commercial-use permission, and a reviewer-verified
rights flag. Commercial inference is refused unless both
commercial_use_allowed and rights_verified are true. This is an auditable
operator attestation, not automated legal advice or a guarantee that a
third-party licensor's terms have been interpreted correctly.

## Deployment

Install the optional `vision` dependencies. Supply a compatible ONNX model
and its SHA-256 manifest. The model must already expose the 24K output
contract; raw RTMPose/DWPose checkpoints are not plug-compatible and require
a separately reviewed export/decoder. No weights are included or downloaded.
CI tests the contract, checksums and fail-closed rights policy with synthetic
outputs; it does not validate accuracy on real photographs.
