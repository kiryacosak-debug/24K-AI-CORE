"""License-gated, checksum-verified ONNX whole-body pose runtime.

The model must export the 24K standardized output contract:
[B, people, keypoints, 3] or [B, keypoints, 3], where each point is
(x, y, confidence), x/y are normalized coordinates in the letterboxed
network input, and confidence is in [0, 1]. No weights are downloaded.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from pathlib import Path
from typing import Any, Literal, Sequence


@dataclass(frozen=True)
class PoseModelManifest:
    model_id: str
    sha256: str
    input_width: int
    input_height: int
    keypoint_count: int
    code_license: str
    weights_license: str
    training_data_rights: str
    commercial_use_allowed: bool
    rights_verified: bool
    provenance_url: str
    normalization: Literal["zero_one", "minus_one_one"] = "zero_one"
    output_name: str | None = None

    def __post_init__(self) -> None:
        if not self.model_id.strip():
            raise ValueError("model_id is required")
        if len(self.sha256) != 64 or any(c not in "0123456789abcdef" for c in self.sha256):
            raise ValueError("sha256 must be a lowercase SHA-256 digest")
        if min(self.input_width, self.input_height) < 32:
            raise ValueError("pose model input dimensions must be at least 32")
        if self.keypoint_count not in (17, 133):
            raise ValueError("24K currently supports COCO-17 or COCO-WholeBody-133")
        for name in ("code_license", "weights_license", "training_data_rights", "provenance_url"):
            if not getattr(self, name).strip():
                raise ValueError(f"{name} must be explicitly documented")
        if self.normalization not in ("zero_one", "minus_one_one"):
            raise ValueError("unsupported input normalization")
        if self.commercial_use_allowed and not self.rights_verified:
            raise ValueError("commercial inference is blocked until rights are verified")
        if not self.rights_verified and self.commercial_use_allowed:
            raise ValueError("unverified model rights cannot be marked commercially allowed")


@dataclass(frozen=True)
class PoseObservation:
    person_index: int
    keypoints: tuple[tuple[float, float, float], ...]
    detector_model_id: str


def verify_pose_model(path: str | Path, expected_sha256: str) -> None:
    if len(expected_sha256) != 64 or any(c not in "0123456789abcdef" for c in expected_sha256):
        raise ValueError("expected_sha256 must be a lowercase SHA-256 digest")
    digest = sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected_sha256:
        raise ValueError(f"pose model checksum mismatch: {path}")


def parse_pose_output(
    raw: Any, *, keypoint_count: int, model_id: str
) -> tuple[PoseObservation, ...]:
    """Validate standardized ONNX output and return per-person keypoints."""
    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("install the optional 'vision' dependencies") from exc
    values = np.asarray(raw, dtype=np.float32)
    if values.ndim == 3 and values.shape[0] == 1:
        values = values[0:1, ...]
    elif values.ndim == 4 and values.shape[0] == 1:
        values = values[0]
    else:
        raise ValueError("pose output must have shape [1,K,3] or [1,P,K,3]")
    if values.ndim == 2:
        values = values[None, ...]
    if values.ndim != 3 or values.shape[1:] != (keypoint_count, 3):
        raise ValueError("pose output keypoint shape does not match model manifest")
    if values.shape[0] < 1 or not np.isfinite(values).all():
        raise ValueError("pose output must contain finite keypoints")
    if np.any(values[..., :2] < 0) or np.any(values[..., :2] > 1):
        raise ValueError("pose coordinates must be normalized to [0,1]")
    if np.any(values[..., 2] < 0) or np.any(values[..., 2] > 1):
        raise ValueError("pose confidence must be in [0,1]")
    return tuple(
        PoseObservation(
            person_index=index,
            keypoints=tuple(tuple(float(v) for v in point) for point in person),
            detector_model_id=model_id,
        )
        for index, person in enumerate(values)
    )


class OnnxWholeBodyPoseRuntime:
    """Runs a locally supplied, rights-cleared standardized ONNX pose model."""

    def __init__(
        self,
        model_path: str | Path,
        manifest: PoseModelManifest,
        *,
        ort_module: Any | None = None,
        cv2_module: Any | None = None,
        numpy_module: Any | None = None,
    ) -> None:
        if not manifest.rights_verified:
            raise PermissionError("pose model rights are not verified; inference is blocked")
        if not manifest.commercial_use_allowed:
            raise PermissionError("pose model is not approved for commercial use")
        if not Path(model_path).is_file():
            raise FileNotFoundError(f"pose model file not found: {model_path}")
        verify_pose_model(model_path, manifest.sha256)
        try:
            if ort_module is None:
                import onnxruntime as ort_module
            if cv2_module is None:
                import cv2 as cv2_module
            if numpy_module is None:
                import numpy as numpy_module
        except ImportError as exc:
            raise RuntimeError(
                "install the optional 'vision' dependencies: opencv-python-headless, "
                "onnxruntime, numpy"
            ) from exc
        self.manifest = manifest
        self.cv2, self.np = cv2_module, numpy_module
        self.session = ort_module.InferenceSession(
            str(model_path), providers=["CPUExecutionProvider"]
        )
        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()
        if len(inputs) != 1 or not outputs:
            raise ValueError("pose ONNX must expose one input and at least one output")
        shape = inputs[0].shape
        expected = [1, 3, manifest.input_height, manifest.input_width]
        if len(shape) != 4 or any(
            isinstance(actual, int) and actual != wanted
            for actual, wanted in zip(shape, expected)
        ):
            raise ValueError(f"expected NCHW pose input compatible with {expected}, received {shape}")
        self.input_name = inputs[0].name
        output_names = [item.name for item in outputs]
        self.output_name = manifest.output_name or output_names[0]
        if self.output_name not in output_names:
            raise ValueError("manifest output_name is not exposed by the ONNX model")

    def _preprocess(self, image_bgr: Any) -> tuple[Any, tuple[float, int, int]]:
        np, cv2 = self.np, self.cv2
        image = np.asarray(image_bgr)
        if image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
            raise ValueError("image must be a non-empty HxWx3 BGR array")
        source_h, source_w = image.shape[:2]
        scale = min(
            self.manifest.input_width / source_w,
            self.manifest.input_height / source_h,
        )
        resized_w = max(1, round(source_w * scale))
        resized_h = max(1, round(source_h * scale))
        resized = cv2.resize(image, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)
        canvas = np.zeros(
            (self.manifest.input_height, self.manifest.input_width, 3), dtype=np.uint8
        )
        pad_x = (self.manifest.input_width - resized_w) // 2
        pad_y = (self.manifest.input_height - resized_h) // 2
        canvas[pad_y:pad_y + resized_h, pad_x:pad_x + resized_w] = resized
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        tensor = rgb.astype(np.float32) / 255.0
        if self.manifest.normalization == "minus_one_one":
            tensor = tensor * 2.0 - 1.0
        tensor = np.transpose(tensor, (2, 0, 1))[None, ...]
        return tensor, (scale, pad_x, pad_y)

    def estimate(self, image_bgr: Any) -> tuple[PoseObservation, ...]:
        tensor, (scale, pad_x, pad_y) = self._preprocess(image_bgr)
        raw = self.session.run(
            [self.output_name], {self.input_name: tensor}
        )[0]
        observations = parse_pose_output(
            raw, keypoint_count=self.manifest.keypoint_count,
            model_id=self.manifest.model_id,
        )
        source_h, source_w = image_bgr.shape[:2]
        result = []
        for observation in observations:
            restored = []
            for x, y, confidence in observation.keypoints:
                pixel_x = (x * self.manifest.input_width - pad_x) / scale
                pixel_y = (y * self.manifest.input_height - pad_y) / scale
                restored.append((
                    min(1.0, max(0.0, pixel_x / source_w)),
                    min(1.0, max(0.0, pixel_y / source_h)),
                    confidence,
                ))
            result.append(PoseObservation(
                observation.person_index, tuple(restored), observation.detector_model_id
            ))
        return tuple(result)
