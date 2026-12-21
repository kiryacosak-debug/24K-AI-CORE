"""Timestamped audio/video alignment contracts for synchronized media ingestion."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Sequence

MAX_TRACK_DURATION_MS = 600_000
MAX_AUDIO_CHUNKS = 20_000
MAX_VIDEO_FRAMES = 10_000


@dataclass(frozen=True)
class AudioChunk:
    asset_id: str
    start_ms: int
    end_ms: int
    sample_rate_hz: int
    channels: int

    def __post_init__(self) -> None:
        if not isinstance(self.asset_id, str) or not self.asset_id.strip() or len(self.asset_id) > 128:
            raise ValueError("audio chunk asset ID must be bounded and non-empty")
        if type(self.start_ms) is not int or type(self.end_ms) is not int:
            raise ValueError("audio chunk timestamps must be exact integers")
        if not 0 <= self.start_ms < self.end_ms <= MAX_TRACK_DURATION_MS:
            raise ValueError("audio chunk interval is outside the ten-minute timeline")
        if type(self.sample_rate_hz) is not int or not 8_000 <= self.sample_rate_hz <= 48_000:
            raise ValueError("audio sample rate must be in [8 kHz, 48 kHz]")
        if type(self.channels) is not int or self.channels not in {1, 2}:
            raise ValueError("audio chunks must be mono or stereo")


@dataclass(frozen=True)
class VideoFrameStamp:
    asset_id: str
    timestamp_ms: int
    frame_index: int

    def __post_init__(self) -> None:
        if not isinstance(self.asset_id, str) or not self.asset_id.strip() or len(self.asset_id) > 128:
            raise ValueError("video frame asset ID must be bounded and non-empty")
        if type(self.timestamp_ms) is not int or not 0 <= self.timestamp_ms <= MAX_TRACK_DURATION_MS:
            raise ValueError("video frame timestamp is outside the ten-minute timeline")
        if type(self.frame_index) is not int or self.frame_index < 0:
            raise ValueError("video frame index must be a non-negative integer")


@dataclass(frozen=True)
class SynchronizedMediaTimeline:
    audio: tuple[AudioChunk, ...]
    video: tuple[VideoFrameStamp, ...]
    duration_ms: int
    sync_tolerance_ms: int = 80

    def __post_init__(self) -> None:
        if not isinstance(self.audio, tuple) or not isinstance(self.video, tuple):
            raise TypeError("audio and video tracks must be immutable tuples")
        if len(self.audio) > MAX_AUDIO_CHUNKS or len(self.video) > MAX_VIDEO_FRAMES:
            raise ValueError("media timeline exceeds track item limits")
        if not self.audio and not self.video:
            raise ValueError("at least one media track is required")
        if type(self.duration_ms) is not int or not 1 <= self.duration_ms <= MAX_TRACK_DURATION_MS:
            raise ValueError("timeline duration must be in [1 ms, 10 minutes]")
        if type(self.sync_tolerance_ms) is not int or not 0 <= self.sync_tolerance_ms <= 1000:
            raise ValueError("sync tolerance must be in [0, 1000] milliseconds")
        if any(not isinstance(item, AudioChunk) for item in self.audio):
            raise TypeError("audio track contains an unsupported item")
        if any(not isinstance(item, VideoFrameStamp) for item in self.video):
            raise TypeError("video track contains an unsupported item")
        audio_order = sorted(self.audio, key=lambda item: item.start_ms)
        if tuple(audio_order) != self.audio:
            raise ValueError("audio chunks must be ordered by start time")
        for previous, current in zip(audio_order, audio_order[1:]):
            if current.start_ms < previous.end_ms:
                raise ValueError("audio chunks must not overlap")
        video_order = sorted(self.video, key=lambda item: (item.timestamp_ms, item.frame_index))
        if tuple(video_order) != self.video:
            raise ValueError("video frames must be ordered by timestamp and frame index")
        if len({item.frame_index for item in self.video}) != len(self.video):
            raise ValueError("video frame indices must be unique")
        if self.audio and self.audio[-1].end_ms > self.duration_ms:
            raise ValueError("audio track exceeds declared timeline duration")
        if self.video and self.video[-1].timestamp_ms > self.duration_ms:
            raise ValueError("video track exceeds declared timeline duration")

    def nearest_video_frame(self, timestamp_ms: int) -> VideoFrameStamp | None:
        """Return the closest frame only when within the configured sync tolerance."""
        if type(timestamp_ms) is not int or not 0 <= timestamp_ms <= self.duration_ms:
            raise ValueError("lookup timestamp must be inside the media timeline")
        if not self.video:
            return None
        nearest = min(self.video, key=lambda item: abs(item.timestamp_ms - timestamp_ms))
        return nearest if abs(nearest.timestamp_ms - timestamp_ms) <= self.sync_tolerance_ms else None

    def audio_at(self, timestamp_ms: int) -> AudioChunk | None:
        """Return the chunk covering a timestamp; gaps remain explicit as None."""
        if type(timestamp_ms) is not int or not 0 <= timestamp_ms <= self.duration_ms:
            raise ValueError("lookup timestamp must be inside the media timeline")
        for chunk in self.audio:
            if chunk.start_ms <= timestamp_ms < chunk.end_ms:
                return chunk
        return None
