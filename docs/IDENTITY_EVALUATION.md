# 24K Face Identity Evaluation

The evaluator accepts embeddings from an independently selected and licensed
face detector, aligner, and recognition encoder. It does **not** process RGB
images, detect faces, align crops, or claim biometric accuracy by itself.

## Flow

1. A face pipeline detects and aligns the subject in each reference and output frame.
2. The recognition encoder emits one feature vector per aligned face.
3. `build_reference_template` L2-normalizes each reference and forms a normalized centroid.
4. `evaluate_identity` compares a candidate embedding using cosine similarity.
5. The caller supplies thresholds calibrated for the exact encoder, preprocessing,
   reference-view distribution, and target false-accept / false-reject trade-off.
6. `evaluate_identity_sequence` returns frame-ordered similarity scores. These can
   populate `FrameSignal.identity_score` for temporal hard gates.

## Safety and calibration

- No universal cosine threshold is correct across all encoders.
- Use multiple clean reference views; do not mix identities in one template.
- Reject low-quality face crops before trusting their similarity.
- Similarity is a signal, not proof of identity.
- Keep the recognition model, detector, alignment model, and weights as separate
  manifest entries with independent provenance and license checks.
- The module is pure Python and adds no runtime dependency or model download.
