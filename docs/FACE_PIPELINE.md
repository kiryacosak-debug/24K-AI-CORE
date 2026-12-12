# Face detection, alignment and embedding runtime

## Selected stack

| Component | Selected artifact | License | Purpose |
|---|---|---|---|
| Detector | OpenCV Zoo YuNet `face_detection_yunet_2023mar.onnx` | MIT | Face box + five landmarks |
| Aligner | 5-point ArcFace similarity transform | Core implementation | 112x112 aligned crop |
| Encoder | AuraFace-v1 `glintr100.onnx` | Apache-2.0 | 512-dimensional identity embedding |
| Quality | OpenCV Zoo eDifFIQA-T `ediffiqa_tiny_jun2024.onnx` | CC-BY-4.0 | Aligned face quality score |

Model weights are not committed and are never downloaded automatically. The operator
must obtain them from the pinned upstream sources and verify SHA-256 before use.

## Pinned model provenance

- YuNet: OpenCV Zoo, revision `d4938dfc9d4ec5d098bfa33e98b3f3345a236586`,
  file `models/face_detection_yunet/face_detection_yunet_2023mar.onnx`,
  SHA-256 `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`.
- eDifFIQA-T: `opencv/face_image_quality_assessment_ediffiqa/ediffiqa_tiny_jun2024.onnx`,
  SHA-256 `9426c899cc0f01665240cb7d9e7f98e18e24e456c178326c771a43da289bfc6a`,
  112x112 aligned-face input and scalar quality output. License CC-BY-4.0.
- AuraFace-v1: `fal/AuraFace-v1/glintr100.onnx`,
  SHA-256 `a7933ea5330113b01c9b60351d8f4c33003f145d8470ac5f0e52ee2effe25c60`,
  512-dimensional output. The recognition weight is Apache-2.0; do not assume the
  other detection/landmark weights in the same model repository share that license.

## Runtime contract

Install the optional extra: `pip install -e ".[vision]"`.

Pass local model paths to `YuNetAuraFacePipeline`. It uses OpenCV FaceDetectorYN,
five-point landmark alignment, RGB conversion, 112x112 normalization
`(pixel - 127.5) / 127.5`, NCHW ONNX input, and L2-normalized 512D output.

The detector returns a confidence score, not a face-image quality score. When the
optional eDifFIQA-T model path is supplied, the pipeline returns a separate
`face_quality` score for `evaluate_identity`. Multiple faces fail
closed unless the caller explicitly selects a detected face index. No automatic
largest-face assumption is made.

## Limitations

This runtime has not been validated against a real face dataset or real model files
inside CI. CI tests parser contracts and selection safety. Production acceptance still
requires model-file hash verification, runtime smoke tests, identity-threshold
calibration, pose/lighting/occlusion evaluation, and demographic bias review.


## Face image quality assessment

The optional eDifFIQA-T model is a MobileFaceNet-based quality regressor. It
scores aligned face crops; higher values indicate higher predicted sample quality.
The pipeline returns this separately from detector confidence and identity
similarity. Its score threshold must be calibrated for the target data and
recognition operating point; the model card reports distributional behavior on
LFW and XQLFW, not a universal accept/reject threshold.
