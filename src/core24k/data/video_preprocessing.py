"""Bounded video frame sampling for the native CORE video encoder.

Video decoding is optional and requires OpenCV. Only caller-supplied bytes are
written to a short-lived temporary file; no URLs or external sources are read.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import math
import os
import tempfile

import numpy as np


@dataclass(frozen=True)
class NormalizedVideo:
    frames: np.ndarray
    source_fps: float
    source_frame_count: int
    sampled_frame_count: int
    width: int
    height: int
    sha256: str


class VideoPreprocessingError(ValueError):
    """Raised when a video upload is invalid or exceeds configured limits."""


class VideoPreprocessor:
    """Sample a fixed number of RGB frames into [3,T,H,W] float32 in [0,1]."""

    def __init__(
        self,
        *,
        frame_count: int = 16,
        frame_size: int = 256,
        max_bytes: int = 100 * 1024 * 1024,
        max_duration_seconds: float = 120.0,
        max_source_pixels: int = 40_000_000,
    ) -> None:
        if type(frame_count) is not int or frame_count <= 0 or frame_count > 128 or frame_count % 2:
            raise ValueError("frame_count must be a positive even integer")
        if type(frame_size) is not int or frame_size <= 0 or frame_size > 1024 or frame_size % 16:
            raise ValueError("frame_size must be a positive multiple of 16")
        if type(max_bytes) is not int or max_bytes <= 0 or max_bytes > 500 * 1024 * 1024:
            raise ValueError("max_bytes must be an integer within the 500 MiB hard limit")
        if type(max_source_pixels) is not int or max_source_pixels <= 0 or max_source_pixels > 100_000_000:
            raise ValueError("max_source_pixels must be an integer within the 100 MP hard limit")
        if (type(max_duration_seconds) not in (int, float)
                or not math.isfinite(max_duration_seconds) or not 0 < max_duration_seconds <= 600):
            raise ValueError("max_duration_seconds must be finite and at most ten minutes")
        self.frame_count = frame_count
        self.frame_size = frame_size
        self.max_bytes = max_bytes
        self.max_source_pixels = max_source_pixels
        self.max_duration_seconds = float(max_duration_seconds)

    def normalize(self, data: bytes) -> NormalizedVideo:
        if type(data) is not bytes or not data:
            raise VideoPreprocessingError("video upload must contain bytes")
        if len(data) > self.max_bytes:
            raise VideoPreprocessingError("video upload exceeds the byte limit")
        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError("install the optional vision dependencies to decode video") from exc

        path = ""
        capture = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".video", delete=False) as handle:
                handle.write(data)
                path = handle.name
            capture = cv2.VideoCapture(path)
            if not capture.isOpened():
                raise VideoPreprocessingError("video container could not be opened")
            fps = float(capture.get(cv2.CAP_PROP_FPS))
            total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            source_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            source_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if not np.isfinite(fps) or fps <= 0 or total <= 0:
                raise VideoPreprocessingError("video has invalid frame timing metadata")
            if (source_width <= 0 or source_height <= 0
                    or source_width * source_height > self.max_source_pixels):
                raise VideoPreprocessingError("video dimensions exceed the source pixel budget")
            duration = total / fps
            if duration > self.max_duration_seconds or duration > 600:
                raise VideoPreprocessingError("video duration exceeds the configured limit")

            # Evenly spaced indices retain the clip's temporal coverage.
            indices = np.linspace(0, total - 1, self.frame_count, dtype=np.int64)
            sampled: list[np.ndarray] = []
            for index in indices:
                capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
                ok, frame = capture.read()
                if not ok or frame is None:
                    raise VideoPreprocessingError("video frame decoding failed")
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                height, width = rgb.shape[:2]
                if (height <= 0 or width <= 0
                        or height * width > self.max_source_pixels
                        or rgb.ndim != 3 or rgb.shape[2] != 3):
                    raise VideoPreprocessingError("video contains an invalid or oversized frame")
                scale = self.frame_size / max(height, width)
                resized_w = max(1, round(width * scale))
                resized_h = max(1, round(height * scale))
                resized = cv2.resize(rgb, (resized_w, resized_h), interpolation=cv2.INTER_AREA)
                canvas = np.zeros((self.frame_size, self.frame_size, 3), dtype=np.uint8)
                top = (self.frame_size - resized_h) // 2
                left = (self.frame_size - resized_w) // 2
                canvas[top:top + resized_h, left:left + resized_w] = resized
                sampled.append(canvas.astype(np.float32) / 255.0)
            frames = np.stack(sampled, axis=0).transpose(3, 0, 1, 2)
            frames = np.ascontiguousarray(frames, dtype=np.float32)
            if not np.isfinite(frames).all():
                raise VideoPreprocessingError("decoded video contains non-finite pixels")
            return NormalizedVideo(
                frames=frames,
                source_fps=fps,
                source_frame_count=total,
                sampled_frame_count=len(sampled),
                width=self.frame_size,
                height=self.frame_size,
                sha256=sha256(data).hexdigest(),
            )
        except VideoPreprocessingError:
            raise
        except (OSError, ValueError, cv2.error) as exc:
            raise VideoPreprocessingError("video is malformed or could not be decoded") from exc
        finally:
            if capture is not None:
                capture.release()
            if path:
                try:
                    os.unlink(path)
                except FileNotFoundError:
                    pass
