"""Adapters from authorized image bytes to native identity and pose features.

The adapters reuse already-loaded, checksum-verified vision runtimes. They do
not download model weights or silently select among multiple detected people.
"""
from __future__ import annotations

from typing import Any


class AuraFaceIdentityFeatureExtractor:
    """Bridge YuNetAuraFacePipeline to the image resolver's feature protocol."""

    def __init__(
        self,
        pipeline: Any,
        *,
        cv2_module: Any | None = None,
        numpy_module: Any | None = None,
        face_index: int | None = None,
        min_confidence: float = 0.8,
    ) -> None:
        if cv2_module is None:
            try:
                import cv2 as cv2_module
            except ImportError as exc:
                raise RuntimeError("install the optional vision dependencies") from exc
        if numpy_module is None:
            try:
                import numpy as numpy_module
            except ImportError as exc:
                raise RuntimeError("install the optional vision dependencies") from exc
        if not 0.0 <= min_confidence <= 1.0:
            raise ValueError("min_confidence must be in [0, 1]")
        self._pipeline = pipeline
        self._cv2 = cv2_module
        self._np = numpy_module
        self._face_index = face_index
        self._min_confidence = min_confidence

    def extract_identity_features(self, image_bytes: bytes) -> Any:
        if not isinstance(image_bytes, bytes) or not image_bytes:
            raise ValueError("identity reference must contain image bytes")
        encoded = self._np.frombuffer(image_bytes, dtype=self._np.uint8)
        image = self._cv2.imdecode(encoded, self._cv2.IMREAD_COLOR)
        if image is None or image.size == 0:
            raise ValueError("identity reference could not be decoded")
        observation = self._pipeline.extract(
            image, face_index=self._face_index,
            min_confidence=self._min_confidence,
        )
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("PyTorch is required to create native identity tensors") from exc
        return torch.tensor(
            observation.embedding, dtype=torch.float32
        ).reshape(1, 512)


class WholeBodyPoseFeatureExtractor:
    """Bridge an already-loaded standardized ONNX pose runtime to native tensors."""

    def __init__(
        self,
        runtime: Any,
        *,
        cv2_module: Any | None = None,
        numpy_module: Any | None = None,
        person_index: int | None = None,
    ) -> None:
        if cv2_module is None:
            try:
                import cv2 as cv2_module
            except ImportError as exc:
                raise RuntimeError("install the optional vision dependencies") from exc
        if numpy_module is None:
            try:
                import numpy as numpy_module
            except ImportError as exc:
                raise RuntimeError("install the optional vision dependencies") from exc
        if person_index is not None and person_index < 0:
            raise ValueError("person_index must be non-negative")
        self._runtime = runtime
        self._cv2 = cv2_module
        self._np = numpy_module
        self._person_index = person_index

    def extract_pose_keypoints(self, image_bytes: bytes) -> Any:
        if not isinstance(image_bytes, bytes) or not image_bytes:
            raise ValueError("pose reference must contain image bytes")
        encoded = self._np.frombuffer(image_bytes, dtype=self._np.uint8)
        image = self._cv2.imdecode(encoded, self._cv2.IMREAD_COLOR)
        if image is None or image.size == 0:
            raise ValueError("pose reference could not be decoded")
        observations = self._runtime.estimate(image)
        if not observations:
            raise ValueError("no person detected in pose reference")
        if self._person_index is None:
            if len(observations) != 1:
                raise ValueError("multiple people detected; provide an explicit person_index")
            selected = observations[0]
        else:
            if self._person_index >= len(observations):
                raise IndexError("person_index is outside the detected people")
            selected = observations[self._person_index]
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("PyTorch is required to create native pose tensors") from exc
        values = self._np.asarray(selected.keypoints, dtype=self._np.float32)
        if values.ndim != 2 or values.shape[1] != 3 or not self._np.isfinite(values).all():
            raise ValueError("pose runtime returned malformed keypoints")
        return torch.from_numpy(values.copy()).unsqueeze(0)



class WholeBodyPoseLandmarkExtractor:
    """Adapt native image tensors to normalized COCO body landmarks."""

    _COCO17 = {
        "left_shoulder": 5,
        "right_shoulder": 6,
        "left_hip": 11,
        "right_hip": 12,
        "left_knee": 13,
        "right_knee": 14,
        "left_ankle": 15,
        "right_ankle": 16,
    }

    def __init__(
        self,
        runtime: Any,
        *,
        cv2_module: Any | None = None,
        numpy_module: Any | None = None,
        person_index: int | None = None,
    ) -> None:
        if cv2_module is None:
            try:
                import cv2 as cv2_module
            except ImportError as exc:
                raise RuntimeError("install the optional vision dependencies") from exc
        if numpy_module is None:
            try:
                import numpy as numpy_module
            except ImportError as exc:
                raise RuntimeError("install the optional vision dependencies") from exc
        if person_index is not None and (type(person_index) is not int or person_index < 0):
            raise ValueError("person_index must be a non-negative integer")
        self._runtime = runtime
        self._cv2 = cv2_module
        self._np = numpy_module
        self._person_index = person_index

    def extract_landmarks(self, image: Any) -> dict[str, tuple[float, float, float]]:
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("PyTorch is required for native body landmarks") from exc
        if not isinstance(image, torch.Tensor) or image.ndim != 3 or image.shape[0] != 3:
            raise ValueError("body landmark input must be an RGB [3,H,W] tensor")
        values = image.detach().to(device="cpu", dtype=torch.float32).numpy()
        if not self._np.isfinite(values).all():
            raise ValueError("body landmark image contains non-finite values")
        rgb = self._np.rint(self._np.clip(self._np.transpose(values, (1, 2, 0)), 0, 1) * 255).astype(self._np.uint8)
        bgr = self._cv2.cvtColor(rgb, self._cv2.COLOR_RGB2BGR)
        observations = self._runtime.estimate(bgr)
        if not observations:
            raise ValueError("no person detected for body geometry")
        if self._person_index is None:
            if len(observations) != 1:
                raise ValueError("multiple people detected; explicit person_index is required")
            selected = observations[0]
        else:
            if self._person_index >= len(observations):
                raise IndexError("person_index is outside the detected people")
            selected = observations[self._person_index]
        points = selected.keypoints
        if len(points) < 17:
            raise ValueError("body geometry requires at least 17 COCO body keypoints")
        result = {
            name: tuple(float(value) for value in points[index])
            for name, index in self._COCO17.items()
        }
        left_shoulder = points[5]
        right_shoulder = points[6]
        left_hip = points[11]
        right_hip = points[12]
        result["neck"] = (
            (float(left_shoulder[0]) + float(right_shoulder[0])) / 2,
            (float(left_shoulder[1]) + float(right_shoulder[1])) / 2,
            min(float(left_shoulder[2]), float(right_shoulder[2])),
        )
        result["pelvis"] = (
            (float(left_hip[0]) + float(right_hip[0])) / 2,
            (float(left_hip[1]) + float(right_hip[1])) / 2,
            min(float(left_hip[2]), float(right_hip[2])),
        )
        return result
