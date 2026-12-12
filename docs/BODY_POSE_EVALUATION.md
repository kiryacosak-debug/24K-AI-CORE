# 24K Body & Pose Evaluator

## Input contract

Accepts normalized `(x, y, confidence)` keypoints from COCO-17 or the first 17
body points in a COCO-WholeBody-133 output. The current module evaluates the
body skeleton only; face and hand points remain available for separate evaluators.

## Signals

- Pose shape: shared visible joints are centered and normalized by the bounding
  diagonal; mean joint displacement measures pose deviation independently of
  image translation and uniform scale.
- Apparent body geometry: shoulder width, hip width, upper/lower arm lengths and
  upper/lower leg lengths are divided by shoulder-midpoint-to-hip-midpoint torso
  length, then compared with a reference.
- Visibility: confidence-gated shared-joint fraction.
- Hard gates: minimum visibility, maximum pose displacement and maximum relative
  ratio deviation.

## Important limits

This is reference-relative 2D screening, not 3D body measurement, a medical
anatomy diagnosis, or a universal anatomy detector. Camera angle, foreshortening,
clothing, occlusion, detector bias and different poses change apparent ratios.
Use matched camera/pose conditions or a pose-conditioned geometry model before
treating body-ratio deviations as anatomical errors. Thresholds are calibration
parameters, not universal constants.

The evaluator does not estimate keypoints. A separately licensed and pinned
pose detector must produce them. CI uses synthetic keypoint fixtures; no real
detector weights or human dataset are included.
