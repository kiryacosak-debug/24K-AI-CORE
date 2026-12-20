# Native reference projection training contract

The runtime adapter is checkpoint-gated. Its current architecture identity is
`24k-native-reference-projection`, revision `2`. A usable deployment must
load a strict, SHA-256 verified checkpoint and must also configure rights-cleared
YuNet/AuraFace and whole-body pose extractor weights. Source code alone is not
a trained identity model.

## Training implementation

`core24k.training.native_reference` now provides a supervised training path:

- Each record carries a face embedding, pose keypoints, paired native-context
  targets, source/license identifiers, a consent record, and an explicit
  rights-verification attestation.
- Batch preparation enforces fixed face width (512), model context width,
  bounded pose keypoints, normalized coordinates/confidence, finite tensors,
  unique record IDs, and per-record provenance.
- The objective aligns face and confidence-weighted pose projections to
  corresponding native-context targets, with a pose-spread regularizer.
- `train_native_reference_step` performs finite-loss/gradient checks and
  gradient clipping. The caller owns the approved dataset, optimizer, training
  schedule, held-out evaluation, and checkpoint signing.

## Promotion gate

Do not publish or load a checkpoint merely because training completed. Before
runtime use, the deployment owner must provide:

1. A documented, legally approved dataset and consent/provenance records.
2. A held-out evaluation report covering identity consistency, pose fidelity,
   temporal ordering, and cross-profile isolation.
3. A checkpoint manifest with the exact architecture ID/revision, model config,
   training step count, SHA-256 digest, and trusted signature when signed
   manifests are required.
4. Matching extractor model files, licenses, provenance URLs, and commercial
   rights attestations.
5. The migration and private-asset infrastructure required by the configured
   pose-sequence loader.

No weights, data rights, evaluation results, or production readiness are
fabricated by this implementation.


## Held-out projection evaluation

`core24k.training.native_reference_evaluation` evaluates face and pose
projection alignment on a validated batch whose dataset ID must differ from
the training dataset ID. It reports mean face/pose cosine similarity and
pose-confidence coverage, hashes the report payload, and requires explicit
human review for a quality-gate pass.

This objective report does not establish identity consistency across sessions,
pose fidelity under motion, temporal ordering, demographic robustness or
cross-profile isolation. Those require a separate adversarial and human
acceptance suite. The evaluator never promotes a checkpoint. Production use
still requires legally approved training data, matching extractor weights,
a signed architecture-revision-2 checkpoint and registry approval.


## Bounded training runner

`core24k.training.native_reference_runner.train_native_reference` now
composes validated training batches, guarded optimizer steps, bounded epochs,
gradient clipping, patience-based stopping, best-training-loss state restore,
and the held-out evaluator. It returns per-epoch component losses, the
held-out report and a digest of the selected in-memory state.

The runner deliberately returns `checkpoint_created=false` and
`runtime_ready=false`. It does not persist or sign weights, does not update
the private model registry, and does not enable the inference conditioner.
The deployment owner must still supply a real rights-cleared dataset,
validated extractor/target generation, independent temporal and
cross-profile acceptance, signed checkpoint packaging and explicit registry
promotion. A low training loss or numeric held-out gate alone is not approval.


## Deployment composition

The environment provider can now construct the signed reference conditioner
directly when a complete native image/video bundle is configured and
`CORE_NATIVE_REFERENCE_DEPENDENCIES_FACTORY=module:callable` is supplied.
The trusted factory returns a mapping containing `face_extractor`,
`pose_extractor`, `identity_reference_loader`, and
`identity_profile_registry`; an optional `config` must be a
`NativeReferenceConfig`, and `pose_sequence_loader` may be supplied.

The deployment must also set `CORE_NATIVE_REFERENCE_CHECKPOINT`,
`CORE_NATIVE_REFERENCE_MANIFEST`, and
`CORE_NATIVE_REFERENCE_MANIFEST_PUBLIC_KEY` (base64-encoded 32-byte
Ed25519 public key). `CORE_NATIVE_REFERENCE_DEVICE` defaults to CPU.
The loader verifies the manifest signature, checkpoint digest, architecture,
revision and exact model config before returning the conditioner. The
conditioner remains unavailable if any trusted component or checkpoint is
missing. An existing `CORE_NATIVE_REFERENCE_CONDITIONER_PROVIDER` remains
supported and takes precedence.
