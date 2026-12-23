"""Typed, validated multimodal conversation envelopes for 24K CORE.

This module defines the stable message boundary. It deliberately stores private
asset identifiers rather than fetching URLs or interpreting untrusted media.
Actual decoding belongs to modality-specific processors.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
import re
import json
from typing import Mapping, TypeAlias

from core24k.data.media_timeline import SynchronizedMediaTimeline


_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_SHA256 = re.compile(r"^[a-f0-9]{64}$")
_MAX_TEXT_CHARS = 100_000
_MAX_SEGMENTS = 256
_MAX_VIDEO_FRAMES = 10_000
_MAX_DOCUMENT_BYTES = 100 * 1024 * 1024


class MessageRole(str, Enum):
    SYSTEM = "system"
    DEVELOPER = "developer"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class AudioTask(str, Enum):
    TRANSCRIBE = "transcribe"
    PERCEIVE = "perceive"
    GENERATE = "generate"


def _required_id(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise ValueError(f"{field_name} must be a valid opaque identifier")


def _mime(value: str, allowed_prefix: str, field_name: str) -> None:
    if not isinstance(value, str) or not value.startswith(allowed_prefix):
        raise ValueError(f"{field_name} must use {allowed_prefix} MIME type")


@dataclass(frozen=True)
class TextSegment:
    text: str

    def __post_init__(self) -> None:
        if not isinstance(self.text, str) or not self.text.strip():
            raise ValueError("text segment must not be empty")
        if len(self.text) > _MAX_TEXT_CHARS:
            raise ValueError("text segment exceeds character limit")


@dataclass(frozen=True)
class ImageSegment:
    asset_id: str
    mime_type: str
    sha256: str
    width: int | None = None
    height: int | None = None
    detail: str = "auto"

    def __post_init__(self) -> None:
        _required_id(self.asset_id, "asset_id")
        _mime(self.mime_type, "image/", "mime_type")
        if not _SHA256.fullmatch(self.sha256):
            raise ValueError("image sha256 must be a lowercase SHA-256 digest")
        if (self.width is None) != (self.height is None):
            raise ValueError("image width and height must be supplied together")
        if self.width is not None and (
            type(self.width) is not int or type(self.height) is not int
            or self.width <= 0 or self.height <= 0
        ):
            raise ValueError("image dimensions must be positive integers")
        if not isinstance(self.detail, str) or self.detail not in {"auto", "low", "high"}:
            raise ValueError("image detail must be auto, low, or high")


@dataclass(frozen=True)
class VideoFrame:
    asset_id: str
    timestamp_ms: int

    def __post_init__(self) -> None:
        _required_id(self.asset_id, "frame asset_id")
        if type(self.timestamp_ms) is not int or self.timestamp_ms < 0:
            raise ValueError("video frame timestamp must be a non-negative integer")


@dataclass(frozen=True)
class VideoSegment:
    frames: tuple[VideoFrame, ...]
    mime_type: str = "video/mp4"
    duration_ms: int | None = None
    fps: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.frames, tuple) or not self.frames or len(self.frames) > _MAX_VIDEO_FRAMES:
            raise ValueError("video must contain between 1 and 10000 sampled frames")
        if not isinstance(self.mime_type, str) or self.mime_type not in {"video/mp4", "video/webm", "video/quicktime"}:
            raise ValueError("unsupported video MIME type")
        if any(not isinstance(frame, VideoFrame) for frame in self.frames):
            raise TypeError("video frames must be VideoFrame instances")
        timestamps = [frame.timestamp_ms for frame in self.frames]
        if timestamps != sorted(set(timestamps)):
            raise ValueError("video frame timestamps must be strictly increasing")
        if self.duration_ms is not None:
            if type(self.duration_ms) is not int or self.duration_ms <= 0 or timestamps[-1] > self.duration_ms:
                raise ValueError("video duration must cover all frame timestamps")
        if self.fps is not None and (
            type(self.fps) not in (int, float) or not __import__("math").isfinite(self.fps) or self.fps <= 0
        ):
            raise ValueError("video fps must be finite and positive")


@dataclass(frozen=True)
class AudioSegment:
    asset_id: str
    mime_type: str
    sha256: str
    task: AudioTask = AudioTask.PERCEIVE
    sample_rate_hz: int | None = None
    channels: int | None = None
    duration_ms: int | None = None

    def __post_init__(self) -> None:
        _required_id(self.asset_id, "asset_id")
        _mime(self.mime_type, "audio/", "mime_type")
        if not _SHA256.fullmatch(self.sha256):
            raise ValueError("audio sha256 must be a lowercase SHA-256 digest")
        if not isinstance(self.task, AudioTask):
            raise ValueError("audio task must be an AudioTask")
        if self.sample_rate_hz is not None and (type(self.sample_rate_hz) is not int or self.sample_rate_hz <= 0):
            raise ValueError("audio sample rate must be positive")
        if self.channels is not None and (type(self.channels) is not int or self.channels not in {1, 2, 4, 6, 8}):
            raise ValueError("unsupported audio channel count")
        if self.duration_ms is not None and (type(self.duration_ms) is not int or self.duration_ms <= 0):
            raise ValueError("audio duration must be positive")


@dataclass(frozen=True)
class DocumentSegment:
    asset_id: str
    mime_type: str
    sha256: str
    size_bytes: int
    filename: str | None = None

    def __post_init__(self) -> None:
        _required_id(self.asset_id, "asset_id")
        if not isinstance(self.mime_type, str) or self.mime_type not in {
            "application/pdf", "text/plain", "text/markdown",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        }:
            raise ValueError("unsupported document MIME type")
        if not _SHA256.fullmatch(self.sha256):
            raise ValueError("document sha256 must be a lowercase SHA-256 digest")
        if type(self.size_bytes) is not int or not 0 < self.size_bytes <= _MAX_DOCUMENT_BYTES:
            raise ValueError("document size must be between 1 byte and 100 MiB")
        if self.filename is not None:
            if not isinstance(self.filename, str) or not self.filename.strip() or len(self.filename) > 255:
                raise ValueError("filename must be a non-empty display name")
            if "/" in self.filename or "\\" in self.filename:
                raise ValueError("filename must not contain path separators")


ContentSegment: TypeAlias = (
    TextSegment | ImageSegment | VideoSegment | AudioSegment | DocumentSegment
)


@dataclass(frozen=True)
class ToolCallProposal:
    """Untrusted model proposal; it is not authorization and is never executed here."""
    call_id: str
    tool_name: str
    arguments_json: str

    def __post_init__(self) -> None:
        _required_id(self.call_id, "call_id")
        _required_id(self.tool_name, "tool_name")
        if not isinstance(self.arguments_json, str) or len(self.arguments_json.encode("utf-8")) > 64_000:
            raise ValueError("tool arguments must be JSON text up to 64 KiB")
        try:
            arguments = json.loads(self.arguments_json, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
        except (json.JSONDecodeError, ValueError) as exc:
            raise ValueError("tool arguments must be valid finite JSON") from exc
        if not isinstance(arguments, dict):
            raise ValueError("tool call arguments must decode to a JSON object")


@dataclass(frozen=True)
class ToolResultSegment:
    call_id: str
    tool_name: str
    result_text: str
    success: bool

    def __post_init__(self) -> None:
        _required_id(self.call_id, "call_id")
        _required_id(self.tool_name, "tool_name")
        if not isinstance(self.result_text, str) or len(self.result_text) > _MAX_TEXT_CHARS:
            raise ValueError("tool result must be text within the character limit")
        if type(self.success) is not bool:
            raise ValueError("tool result success must be boolean")


@dataclass(frozen=True)
class MultimodalMessage:
    message_id: str
    conversation_id: str
    tenant_id: str
    role: MessageRole
    segments: tuple[ContentSegment, ...]
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    tool_call_proposals: tuple[ToolCallProposal, ...] = ()
    tool_results: tuple[ToolResultSegment, ...] = ()
    metadata: Mapping[str, str] = field(default_factory=dict)
    timeline: SynchronizedMediaTimeline | None = None

    def __post_init__(self) -> None:
        _required_id(self.message_id, "message_id")
        _required_id(self.conversation_id, "conversation_id")
        _required_id(self.tenant_id, "tenant_id")
        if not isinstance(self.role, MessageRole):
            raise ValueError("role must be a MessageRole")
        if not isinstance(self.tool_call_proposals, tuple) or any(not isinstance(item, ToolCallProposal) for item in self.tool_call_proposals):
            raise TypeError("tool_call_proposals must be a tuple of ToolCallProposal instances")
        if not isinstance(self.tool_results, tuple) or any(not isinstance(item, ToolResultSegment) for item in self.tool_results):
            raise TypeError("tool_results must be a tuple of ToolResultSegment instances")
        if not self.segments and not self.tool_call_proposals and not self.tool_results:
            raise ValueError("message must contain content or a tool exchange")
        if not isinstance(self.segments, tuple) or any(not isinstance(segment, (TextSegment, ImageSegment, VideoSegment, AudioSegment, DocumentSegment)) for segment in self.segments):
            raise ValueError("segments must be a tuple of supported content segments")
        if len(self.segments) > _MAX_SEGMENTS:
            raise ValueError("message contains too many content segments")
        if not isinstance(self.created_at, datetime) or self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError("created_at must be timezone-aware")
        if self.role is not MessageRole.ASSISTANT and self.tool_call_proposals:
            raise ValueError("only assistant messages may propose tool calls")
        if self.role is not MessageRole.TOOL and self.tool_results:
            raise ValueError("tool results must use the tool role")
        if self.timeline is not None:
            if not isinstance(self.timeline, SynchronizedMediaTimeline):
                raise TypeError("timeline must be a SynchronizedMediaTimeline")
            audio_segments = [item for item in self.segments if isinstance(item, AudioSegment)]
            video_segments = [item for item in self.segments if isinstance(item, VideoSegment)]
            if self.timeline.audio and len(audio_segments) != 1:
                raise ValueError("a timeline audio track requires exactly one matching audio segment")
            if self.timeline.video and len(video_segments) != 1:
                raise ValueError("a timeline video track requires exactly one matching video segment")
            if self.timeline.audio:
                audio_asset_id = audio_segments[0].asset_id
                if any(chunk.asset_id != audio_asset_id for chunk in self.timeline.audio):
                    raise ValueError("timeline audio chunks must reference the message audio asset")
                declared_duration = audio_segments[0].duration_ms
                if declared_duration is not None and any(
                    chunk.end_ms > declared_duration for chunk in self.timeline.audio
                ):
                    raise ValueError("audio timeline chunk exceeds the declared audio duration")
            if self.timeline.video:
                video_segment = video_segments[0]
                frame_refs = {(frame.asset_id, frame.timestamp_ms) for frame in video_segment.frames}
                if any((frame.asset_id, frame.timestamp_ms) not in frame_refs for frame in self.timeline.video):
                    raise ValueError("timeline video frames must match the message video segment")
                if video_segment.duration_ms is not None and any(
                    frame.timestamp_ms > video_segment.duration_ms for frame in self.timeline.video
                ):
                    raise ValueError("video timeline frame exceeds the declared video duration")
        if not isinstance(self.metadata, Mapping):
            raise ValueError("metadata must be a mapping")
        if len(self.metadata) > 32:
            raise ValueError("message metadata exceeds 32 entries")
        for key, value in self.metadata.items():
            if not isinstance(key, str) or not isinstance(value, str):
                raise ValueError("metadata keys and values must be strings")
            if len(key) > 64 or len(value) > 1024:
                raise ValueError("metadata field exceeds size limit")


@dataclass(frozen=True)
class ConversationEnvelope:
    conversation_id: str
    tenant_id: str
    messages: tuple[MultimodalMessage, ...]
    schema_version: int = 1

    def __post_init__(self) -> None:
        _required_id(self.conversation_id, "conversation_id")
        _required_id(self.tenant_id, "tenant_id")
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise ValueError("unsupported conversation envelope schema version")
        if not self.messages:
            raise ValueError("conversation must contain at least one message")
        if any(message.conversation_id != self.conversation_id for message in self.messages):
            raise ValueError("all messages must belong to the envelope conversation")
        if any(message.tenant_id != self.tenant_id for message in self.messages):
            raise ValueError("cross-tenant messages are forbidden")
        ids = [message.message_id for message in self.messages]
        if len(ids) != len(set(ids)):
            raise ValueError("message IDs must be unique within a conversation")
