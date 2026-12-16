from datetime import datetime, timezone

import pytest

from core24k.data.multimodal_envelope import (
    AudioSegment,
    AudioTask,
    ConversationEnvelope,
    ImageSegment,
    MessageRole,
    MultimodalMessage,
    TextSegment,
    ToolCallProposal,
    ToolResultSegment,
    VideoFrame,
    VideoSegment,
    DocumentSegment,
)

HASH = "a" * 64


def message(*segments, role=MessageRole.USER, tenant="tenant-a", **kwargs):
    return MultimodalMessage(
        message_id="msg-1", conversation_id="conv-1", tenant_id=tenant,
        role=role, segments=tuple(segments), **kwargs,
    )


def test_text_and_image_share_one_ordered_multimodal_message():
    msg = message(
        TextSegment("Describe this reference."),
        ImageSegment("asset-face", "image/png", HASH, 1024, 1024, "high"),
    )
    assert [type(part) for part in msg.segments] == [TextSegment, ImageSegment]


def test_video_frames_require_monotonic_timestamps():
    valid = VideoSegment((
        VideoFrame("frame-0", 0), VideoFrame("frame-1", 500),
    ), duration_ms=1000, fps=2)
    assert valid.frames[1].timestamp_ms == 500
    with pytest.raises(ValueError, match="strictly increasing"):
        VideoSegment((VideoFrame("f1", 500), VideoFrame("f0", 0)))


def test_audio_has_explicit_task_and_sample_metadata():
    audio = AudioSegment(
        "audio-1", "audio/wav", HASH, AudioTask.TRANSCRIBE,
        sample_rate_hz=16000, channels=1, duration_ms=2000,
    )
    assert audio.task is AudioTask.TRANSCRIBE


def test_document_rejects_path_traversal_filename():
    with pytest.raises(ValueError, match="path separators"):
        DocumentSegment("doc-1", "application/pdf", HASH, 500, "../secret.pdf")


def test_tool_calls_are_proposals_not_execution_and_roles_are_checked():
    proposal = ToolCallProposal("call-1", "search", '{"query":"test"}')
    assistant = message(
        TextSegment("I will search."),
        role=MessageRole.ASSISTANT, tool_call_proposals=(proposal,),
    )
    assert assistant.tool_call_proposals == (proposal,)
    with pytest.raises(ValueError, match="only assistant"):
        message(TextSegment("hello"), tool_call_proposals=(proposal,))


def test_tool_result_requires_tool_role():
    result = ToolResultSegment("call-1", "search", "found", True)
    tool_message = message(
        role=MessageRole.TOOL, tool_results=(result,),
    )
    assert tool_message.tool_results[0].success
    with pytest.raises(ValueError, match="tool role"):
        message(TextSegment("x"), tool_results=(result,))


def test_conversation_envelope_enforces_tenant_and_conversation_scope():
    user = message(TextSegment("hello"))
    assistant = MultimodalMessage(
        "msg-2", "conv-1", "tenant-a", MessageRole.ASSISTANT,
        (TextSegment("hi"),),
    )
    envelope = ConversationEnvelope("conv-1", "tenant-a", (user, assistant))
    assert len(envelope.messages) == 2
    cross_tenant = message(TextSegment("leak"), tenant="tenant-b")
    with pytest.raises(ValueError, match="cross-tenant"):
        ConversationEnvelope("conv-1", "tenant-a", (user, cross_tenant))


def test_envelope_rejects_duplicate_message_ids_and_naive_timestamps():
    first = message(TextSegment("one"))
    duplicate = message(TextSegment("two"))
    with pytest.raises(ValueError, match="unique"):
        ConversationEnvelope("conv-1", "tenant-a", (first, duplicate))
    with pytest.raises(ValueError, match="timezone-aware"):
        MultimodalMessage(
            "msg-naive", "conv-1", "tenant-a", MessageRole.USER,
            (TextSegment("hello"),), datetime(2026, 1, 1),
        )


def test_image_audio_and_document_metadata_are_strictly_validated():
    with pytest.raises(ValueError, match="SHA-256"):
        ImageSegment("image-1", "image/png", "not-a-hash")
    with pytest.raises(ValueError, match="MIME"):
        AudioSegment("audio-1", "video/mp4", HASH)
    with pytest.raises(ValueError, match="100 MiB"):
        DocumentSegment("doc-1", "application/pdf", HASH, 101 * 1024 * 1024)
