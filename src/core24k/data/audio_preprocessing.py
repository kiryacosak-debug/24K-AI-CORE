"""Bounded PCM-WAV decoding for the native CORE audio input contract.

This module accepts caller-supplied WAV bytes only. It performs no network
access and does not infer speech content, speaker identity, or usage rights.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import math
import wave

import numpy as np


@dataclass(frozen=True)
class NormalizedAudio:
    waveform: np.ndarray
    sample_rate: int
    original_sample_rate: int
    channels: int
    duration_seconds: float
    sha256: str


class AudioPreprocessingError(ValueError):
    """Raised when audio bytes are invalid or exceed configured limits."""


class AudioPreprocessor:
    """Decode PCM WAV, downmix to mono, and resample to the CORE 16 kHz contract."""

    def __init__(
        self,
        *,
        target_sample_rate: int = 16_000,
        max_bytes: int = 32 * 1024 * 1024,
        max_duration_seconds: float = 300.0,
    ) -> None:
        if type(target_sample_rate) is not int or not 8_000 <= target_sample_rate <= 48_000:
            raise ValueError("target_sample_rate must be a positive integer")
        if type(max_bytes) is not int or max_bytes <= 0 or max_bytes > 256 * 1024 * 1024:
            raise ValueError("max_bytes must be an integer within the 256 MiB hard limit")
        if (type(max_duration_seconds) not in (int, float)
                or not math.isfinite(max_duration_seconds) or not 0 < max_duration_seconds <= 600):
            raise ValueError("max_duration_seconds must be finite and at most ten minutes")
        self.target_sample_rate = target_sample_rate
        self.max_bytes = max_bytes
        self.max_duration_seconds = float(max_duration_seconds)

    def normalize(self, data: bytes) -> NormalizedAudio:
        if type(data) is not bytes or not data:
            raise AudioPreprocessingError("audio upload must contain bytes")
        if len(data) > self.max_bytes:
            raise AudioPreprocessingError("audio upload exceeds the byte limit")
        try:
            with wave.open(BytesIO(data), "rb") as reader:
                channels = reader.getnchannels()
                sample_width = reader.getsampwidth()
                source_rate = reader.getframerate()
                frame_count = reader.getnframes()
                compression = reader.getcomptype()
                if channels < 1 or channels > 8:
                    raise AudioPreprocessingError("unsupported channel count")
                if sample_width not in (1, 2, 3, 4):
                    raise AudioPreprocessingError("unsupported PCM sample width")
                if source_rate < 8_000 or source_rate > 192_000:
                    raise AudioPreprocessingError("unsupported source sample rate")
                if compression != "NONE":
                    raise AudioPreprocessingError("only uncompressed PCM WAV is accepted")
                duration = frame_count / source_rate if source_rate else 0.0
                if frame_count <= 0 or duration > self.max_duration_seconds or duration > 600:
                    raise AudioPreprocessingError("audio duration is empty or exceeds the limit")
                raw = reader.readframes(frame_count)
                if len(raw) != frame_count * channels * sample_width:
                    raise AudioPreprocessingError("audio payload is truncated")
        except AudioPreprocessingError:
            raise
        except (wave.Error, EOFError, OSError) as exc:
            raise AudioPreprocessingError("audio is not a valid PCM WAV file") from exc

        if sample_width == 1:
            samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        elif sample_width == 2:
            samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        elif sample_width == 3:
            packed = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
            values = (packed[:, 0].astype(np.int32)
                      | (packed[:, 1].astype(np.int32) << 8)
                      | (packed[:, 2].astype(np.int32) << 16))
            values = np.where(values & 0x800000, values - 0x1000000, values)
            samples = values.astype(np.float32) / 8388608.0
        else:
            samples = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0

        mono = samples.reshape(-1, channels).mean(axis=1, dtype=np.float32)
        if source_rate != self.target_sample_rate:
            target_count = max(1, round(len(mono) * self.target_sample_rate / source_rate))
            if target_count > self.target_sample_rate * 600:
                raise AudioPreprocessingError("resampled audio exceeds the ten-minute sample budget")
            old_positions = np.arange(len(mono), dtype=np.float64)
            new_positions = np.arange(target_count, dtype=np.float64) * source_rate / self.target_sample_rate
            mono = np.interp(new_positions, old_positions, mono).astype(np.float32)
        mono = np.clip(mono, -1.0, 1.0)
        if not np.isfinite(mono).all():
            raise AudioPreprocessingError("decoded audio contains non-finite samples")
        mono = np.ascontiguousarray(mono, dtype=np.float32)
        return NormalizedAudio(
            waveform=mono,
            sample_rate=self.target_sample_rate,
            original_sample_rate=source_rate,
            channels=channels,
            duration_seconds=duration,
            sha256=sha256(data).hexdigest(),
        )
