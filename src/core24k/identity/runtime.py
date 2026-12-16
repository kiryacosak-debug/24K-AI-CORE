"""Optional YuNet + AuraFace ONNX runtime.

Model files are supplied by the operator and are never downloaded implicitly.
YuNet detects faces and provides five landmarks; AuraFace embeds an ArcFace-
aligned 112x112 RGB crop. Detection confidence is deliberately not mislabeled
as face-image quality: a separate FIQA evaluator must supply that signal.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from pathlib import Path
from typing import Any, Sequence

from .evaluator import Vector


YUNET_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
AURAFACE_SHA256 = "a7933ea5330113b01c9b60351d8f4c33003f145d8470ac5f0e52ee2effe25c60"
EDIFFIQA_SHA256 = "9426c899cc0f01665240cb7d9e7f98e18e24e456c178326c771a43da289bfc6a"


def verify_model_file(path: str | Path, expected_sha256: str) -> None:
    """Verify a locally supplied model file against its pinned SHA-256 digest."""
    if len(expected_sha256) != 64 or any(c not in "0123456789abcdef" for c in expected_sha256):
        raise ValueError("expected_sha256 must be a lowercase SHA-256 hex digest")
    digest = sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected_sha256:
        raise ValueError(f"model checksum mismatch: {path}")


ARCFACE_TEMPLATE_112: tuple[tuple[float, float], ...] = (
    (38.2946, 51.6963),
    (73.5318, 51.5014),
    (56.0252, 71.7366),
    (41.5493, 92.3655),
    (70.7299, 92.2041),
)


@dataclass(frozen=True)
class FaceDetection:
    bbox: tuple[float, float, float, float]
    landmarks: tuple[tuple[float, float], ...]
    confidence: float


@dataclass(frozen=True)
class FaceEmbeddingObservation:
    bbox: tuple[float, float, float, float]
    landmarks: tuple[tuple[float, float], ...]
    detection_confidence: float
    embedding: tuple[float, ...]
    face_quality: float | None = None


def parse_yunet_detections(rows: Sequence[Sequence[float]],
                           min_confidence: float = 0.8) -> tuple[FaceDetection, ...]:
    """Parse OpenCV FaceDetectorYN rows: bbox, five (x,y) landmarks, confidence."""
    if not isfinite(min_confidence) or not 0 <= min_confidence <= 1:
        raise ValueError("min_confidence must be in [0, 1]")
    parsed: list[FaceDetection] = []
    for row in rows:
        if len(row) != 15:
            raise ValueError("YuNet detection rows must contain 15 values")
        values = tuple(float(value) for value in row)
        if any(not isfinite(value) for value in values):
            raise ValueError("YuNet detection values must be finite")
        x, y, width, height = values[:4]
        confidence = values[14]
        if width <= 0 or height <= 0:
            raise ValueError("face bounding box dimensions must be positive")
        if not 0 <= confidence <= 1:
            raise ValueError("detection confidence must be in [0, 1]")
        if confidence < min_confidence:
            continue
        landmarks = tuple((values[i], values[i + 1]) for i in range(4, 14, 2))
        parsed.append(FaceDetection((x, y, width, height), landmarks, confidence))
    return tuple(parsed)


def choose_face(detections: Sequence[FaceDetection],
                face_index: int | None = None) -> FaceDetection:
    """Fail closed on no face or ambiguous multi-face input unless index is explicit."""
    if not detections:
        raise ValueError("no face passed the detector confidence threshold")
    if face_index is None:
        if len(detections) != 1:
            raise ValueError("multiple faces detected; provide an explicit face_index")
        return detections[0]
    if face_index < 0 or face_index >= len(detections):
        raise IndexError("face_index is outside the detected face list")
    return detections[face_index]


class EDifFIQAOnnx:
    """OpenCV Zoo eDifFIQA-T quality estimator for aligned 112x112 face crops."""

    def __init__(self, model_path: str | Path, *, cv2_module: Any | None = None,
                 ort_module: Any | None = None, numpy_module: Any | None = None,
                 verify_checksum: bool = True) -> None:
        if not Path(model_path).is_file():
            raise FileNotFoundError(f"eDifFIQA model file not found: {model_path}")
        if verify_checksum:
            verify_model_file(model_path, EDIFFIQA_SHA256)
        try:
            if cv2_module is None:
                import cv2 as cv2_module
            if ort_module is None:
                import onnxruntime as ort_module
            if numpy_module is None:
                import numpy as numpy_module
        except ImportError as exc:
            raise RuntimeError(
                "install the optional 'vision' dependencies: opencv-python-headless, "
                "onnxruntime, numpy"
            ) from exc
        self.cv2, self.np = cv2_module, numpy_module
        self.session = ort_module.InferenceSession(
            str(model_path), providers=["CPUExecutionProvider"]
        )
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if len(inputs) != 1 or not outputs:
            raise ValueError("eDifFIQA ONNX must expose one input and at least one output")
        shape = inputs[0].shape
        if len(shape) != 4 or shape[1:] != [3, 112, 112]:
            raise ValueError(f"expected eDifFIQA input [N,3,112,112], received {shape}")
        self.input_name, self.output_name = inputs[0].name, outputs[0].name

    def score_aligned_bgr(self, aligned_bgr: Any) -> float:
        if aligned_bgr.shape[:2] != (112, 112) or aligned_bgr.shape[2] != 3:
            raise ValueError("eDifFIQA requires an aligned 112x112 three-channel crop")
        np, cv2 = self.np, self.cv2
        rgb = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB)
        tensor = (rgb.astype(np.float32) / 255.0 - 0.5) / 0.5
        tensor = np.transpose(tensor, (2, 0, 1))[None, ...]
        raw = self.session.run([self.output_name], {self.input_name: tensor})[0]
        values = np.asarray(raw, dtype=np.float32).reshape(-1)
        if values.size != 1 or not np.isfinite(values).all():
            raise ValueError("eDifFIQA must return one finite quality score")
        score = float(values[0])
        if not 0.0 <= score <= 1.0:
            raise ValueError("eDifFIQA score is outside the documented [0, 1] range")
        return score


class YuNetAuraFacePipeline:
    """CPU-capable OpenCV YuNet detector + ONNX Runtime AuraFace embedder."""

    def __init__(
        self,
        yunet_model_path: str | Path,
        auraface_model_path: str | Path,
        *,
        detection_threshold: float = 0.8,
        nms_threshold: float = 0.3,
        top_k: int = 5000,
        cv2_module: Any | None = None,
        ort_module: Any | None = None,
        numpy_module: Any | None = None,
        quality_model_path: str | Path | None = None,
        verify_checksums: bool = True,
    ) -> None:
        for label, path in (("YuNet", yunet_model_path), ("AuraFace", auraface_model_path)):
            if not Path(path).is_file():
                raise FileNotFoundError(f"{label} model file not found: {path}")
        if verify_checksums:
            verify_model_file(yunet_model_path, YUNET_SHA256)
            verify_model_file(auraface_model_path, AURAFACE_SHA256)
        try:
            if cv2_module is None:
                import cv2 as cv2_module
            if ort_module is None:
                import onnxruntime as ort_module
            if numpy_module is None:
                import numpy as numpy_module
        except ImportError as exc:
            raise RuntimeError(
                "install the optional 'vision' dependencies: opencv-python-headless, "
                "onnxruntime, numpy"
            ) from exc
        self.cv2 = cv2_module
        self.np = numpy_module
        self.detector = self.cv2.FaceDetectorYN_create(
            str(yunet_model_path), "", (320, 320),
            detection_threshold, nms_threshold, top_k,
        )
        self.encoder = ort_module.InferenceSession(
            str(auraface_model_path), providers=["CPUExecutionProvider"]
        )
        inputs = self.encoder.get_inputs()
        outputs = self.encoder.get_outputs()
        if len(inputs) != 1 or not outputs:
            raise ValueError("AuraFace ONNX must expose one input and at least one output")
        shape = inputs[0].shape
        if len(shape) != 4 or shape[1:] != [3, 112, 112]:
            raise ValueError(f"expected AuraFace input [N,3,112,112], received {shape}")
        self.input_name = inputs[0].name
        self.output_name = outputs[0].name
        self.quality_evaluator = (
            EDifFIQAOnnx(quality_model_path, cv2_module=self.cv2,
                         ort_module=ort_module, numpy_module=self.np,
                         verify_checksum=verify_checksums)
            if quality_model_path is not None else None
        )

    def detect(self, image_bgr: Any, *, min_confidence: float = 0.8) -> tuple[FaceDetection, ...]:
        if getattr(image_bgr, "ndim", None) != 3 or image_bgr.shape[2] != 3:
            raise ValueError("image must be an HxWx3 BGR array")
        height, width = image_bgr.shape[:2]
        if height < 1 or width < 1:
            raise ValueError("image dimensions must be positive")
        self.detector.setInputSize((width, height))
        _, rows = self.detector.detect(image_bgr)
        if rows is None:
            return ()
        return parse_yunet_detections(rows.tolist(), min_confidence)

    def align(self, image_bgr: Any, detection: FaceDetection) -> Any:
        np, cv2 = self.np, self.cv2
        source = np.asarray(detection.landmarks, dtype=np.float32)
        target = np.asarray(ARCFACE_TEMPLATE_112, dtype=np.float32)
        transform, inliers = cv2.estimateAffinePartial2D(source, target, method=cv2.LMEDS)
        if transform is None or inliers is None or int(inliers.sum()) < 3:
            raise ValueError("five-point face alignment failed")
        return cv2.warpAffine(
            image_bgr, transform, (112, 112),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
        )

    def embed_aligned_bgr(self, aligned_bgr: Any) -> tuple[float, ...]:
        np, cv2 = self.np, self.cv2
        if aligned_bgr.shape[:2] != (112, 112) or aligned_bgr.shape[2] != 3:
            raise ValueError("AuraFace requires a 112x112 three-channel aligned crop")
        rgb = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB)
        tensor = ((rgb.astype(np.float32) - 127.5) / 127.5)
        tensor = np.transpose(tensor, (2, 0, 1))[None, ...]
        output = self.encoder.run([self.output_name], {self.input_name: tensor})[0]
        vector = np.asarray(output, dtype=np.float32).reshape(-1)
        if vector.shape != (512,) or not np.isfinite(vector).all():
            raise ValueError("AuraFace must return one finite 512-dimensional embedding")
        norm = float(np.linalg.norm(vector))
        if norm <= 1e-12:
            raise ValueError("AuraFace returned a zero-norm embedding")
        return tuple(float(value) for value in vector / norm)

    def extract(self, image_bgr: Any, *, face_index: int | None = None,
                min_confidence: float = 0.8) -> FaceEmbeddingObservation:
        detections = self.detect(image_bgr, min_confidence=min_confidence)
        selected = choose_face(detections, face_index)
        aligned = self.align(image_bgr, selected)
        embedding = self.embed_aligned_bgr(aligned)
        quality = (self.quality_evaluator.score_aligned_bgr(aligned)
                   if self.quality_evaluator is not None else None)
        return FaceEmbeddingObservation(
            selected.bbox, selected.landmarks, selected.confidence, embedding, quality
        )
