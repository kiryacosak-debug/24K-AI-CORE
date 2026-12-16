# 24K Hand Pose Evaluator

Uses the COCO-WholeBody-133 convention: left hand keypoints 91–111 and right
hand keypoints 112–132. Within each 21-point hand, point 0 is wrist/root,
then thumb 1–4, index 5–8, middle 9–12, ring 13–16, and pinky 17–20.

The evaluator:
- transforms points into a wrist-centred local coordinate frame;
- normalizes scale by wrist-to-middle-finger MCP palm length;
- compares visible joint positions and finger-segment lengths;
- fails closed when visibility or reference coverage is insufficient.

This is a 2D reference-relative quality signal, not a medical or 3D anatomy
assessment. Hand rotation is normalized; perspective, foreshortening, object
occlusion, hand side and camera angle can still alter measured ratios. Compare
left-to-left and right-to-right under similar capture conditions.

The model-agnostic pose runtime must provide COCO-WholeBody-133 output to use
this evaluator. No hand detector weights are bundled.
